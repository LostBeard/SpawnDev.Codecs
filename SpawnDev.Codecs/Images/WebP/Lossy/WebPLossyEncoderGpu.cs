// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Lossy WebP encoder on the accelerator, a port of libwebp 1.6.0's VP8 encoder (every method, 0..6) whose output
// is BYTE-IDENTICAL to libwebp's for the same pixels and settings (checked against libwebp files and against the CPU port
// Vp8LossyEncoderReference in SpawnDev.Codecs.References). The host is a pure coordinator: it uploads the RGBA picture, a few
// hundred ints of config / layout and the constant tables, dispatches the kernel chain and reads back scalars:
//
//   WebPRgbaToYuvGpu          RGBA -> YUV 4:2:0 + alpha, libwebp's import + transparent-area cleanup (unless Exact)
//   WebPLossyAnalysisKernel   one thread per macroblock: susceptibility histogram, I16 / UV mode guesses
//   WebPLossySetupKernel      one thread: k-means segmentation; before each pass quantizers / matrices / lambdas, segment
//                             probabilities, level costs
//   WebPLossyEncodeRowKernel  the RD token loop as five stage kernels (prepare, I16, I4, UV, record; each fits a browser
//                             shader compiler), launched once per diagonal x + 2y of each probability window with a
//                             work-group per macroblock (the wavefront), plus the refresh and window passes
//                             (WebPLossyEncodeRowKernel.Window.cs) - the same bytes as libwebp's serial walk
//   WebPLossyTokenPartitionKernels  the token partition as one big number, in parallel (byte-identical with the walk)
//   WebPLossyFinishKernel     one thread, a chain of bounded launches: final probabilities, the end of the token
//                             partition, filter strength, partition 0
//
// No launch does work that grows with the picture (a long launch stalls the desktop and trips the OS GPU watchdog): the
// serial stages resume from state kept in meta[WebPLossyEncMeta.Step ..] and the device buffers.
//   AssembleKernel            one thread per output byte: RIFF / VP8 chunk / frame tag / partitions
//
// A picture with transparency is written in libwebp's extended layout: RIFF + VP8X (alpha flag) + ALPH + VP8. The alpha
// plane (the one WebPRgbaToYuvGpu imported) is coded by WebPLosslessEncoderGpu.EncodeAlphaAsync on the accelerator, exactly
// (libwebp's alpha_quality 100: no level reduction), and AssembleExtendedKernel writes the file, one thread per byte. The
// VP8 chunk is the same as libwebp's; the ALPH bytes are ours (our VP8L coder is not libwebp's), they decode to the same plane.
//
// Methods: 3 and 4 (RD_OPT_BASIC) are the stages above. 6 (RD_OPT_TRELLIS_ALL) runs the same stages with trellis
// quantization in every I16 / I4 scoring (a specialization constant of the Intra16 / Intra4 stages); 5 (RD_OPT_TRELLIS)
// adds SimpleQuantizeStage after the UV stage. 0..2 (RD_OPT_NONE, libwebp's VP8EncLoop) replace the three RD stages by
// RefineStage (distortion-only decisions, WebPLossyEncodeRowKernel.Refine.cs), count the token statistics of StatLoop's
// sample only (and in VP8RecordCoeffs' slots), and may code skip flags (the skipped macroblocks' tokens are dropped).
//
// Settings: every field of WebPConfig (WebPLossyEncodeOptions.cs). Passes, target size and PSNR, the low-memory loop, several token
// partitions and the search of the filter strength are in WebPLossyEncoderGpu.Passes.cs, WebPLossyPassKernels.cs and
// WebPLossyFilterSearchKernels.cs.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using M = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncMeta;

namespace SpawnDev.Codecs.Images.WebP.Lossy;

/// <summary>Lossy (VP8) WebP encoder running on an ILGPU accelerator, byte-identical with libwebp.</summary>
/// <remarks>Not thread-safe: one in-flight encode per instance.</remarks>
public sealed partial class WebPLossyEncoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly WebPRgbaToYuvGpu _toYuv;
    // Loaded lazily (EnsureKernelsAsync, awaited by every encode): the constructor compiles nothing.
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>> _analysis = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _setup = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _pass = null!;   // before each pass
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>[] _stages = null!;
    // the Intra4 stage: one explicit group, a lane per mode (WebPLossyEncodeRowKernel.I4Lanes)
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _intra4 = null!, _intra4Trellis = null!;
    // the Intra16 stage: one explicit group, a lane per mode (WebPLossyEncodeRowKernel.I16Lanes)
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _intra16 = null!, _intra16Trellis = null!;
    // the prepare stage: one explicit group (WebPLossyEncodeRowKernel.PrepareLanes)
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _prepare = null!;
    // the UV stage: one explicit group, a lane per mode (WebPLossyEncodeRowKernel.UVLanes)
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _uv = null!;
    // the probability windows of the wavefront: the refresh before a window, the token / statistics pass after it
    private Action<KernelConfig, ArrayView<int>, ArrayView<int>, ArrayView<int>> _refresh = null!;
    private Action<KernelConfig, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _window = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _windowApply = null!;
    // the token partition in parallel (WebPLossyTokenPartitionKernels)
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _tpMap = null!, _tpCompose = null!, _tpAdd = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> _tpDigits = null!, _tpTail = null!;

    /// <summary>Names of <see cref="_stages"/>, in launch order (diagnostics: <see cref="Trace"/>).</summary>
    // no digits: webp-anim-bench folds digits into '#' when it groups trace names
    private static readonly string[] StageNames = { "rd prepare", "rd intra-whole-mb", "rd intra-subblocks", "rd uv", "rd record" };

    /// <summary>
    /// Diagnostics (webp-anim-bench --mode lossy --stages 1): when set, the encoder waits for the accelerator after every
    /// launch of the RD loop and after the analysis / setup and the finish, and calls this with the step's name, so the
    /// caller can attribute the time since its previous call. The waits add their own cost. Null in normal encoding.
    /// </summary>
    internal static Action<string>? Trace;

    /// <summary>Tests only: launch a diagonal's macroblocks one at a time (in row order) instead of all at once - the
    /// wavefront's dependency order without its concurrency (the red-check of the parallel launches).</summary>
    internal static bool SerialWavefront;

    /// <summary>
    /// Tests only (measurements): the last encode's RD-loop host time (from its first launch to the last one queued, the
    /// pacer's waits included) and the wait for the GPU after it, in ms.
    /// </summary>
    internal static double LastRdLoopHostMs, LastRdLoopDrainMs;

    /// <summary>
    /// Tests only (measurements): the RD-loop stages launched (bit s = <see cref="StageNames"/>[s]); the others are skipped,
    /// so the file is garbage, but the GPU time of each stage can be told apart. -1 = all (encoding).
    /// </summary>
    internal static int RdStageMask = -1;

    /// <summary>Tests only (measurements): the last encode's phases (name, ms from the previous mark), host clock.</summary>
    internal static readonly List<(string Name, double Ms)> LastPhases = new();

    /// <summary>Tests only (measurements): ALPH payload encodes since the last reset, and their time.</summary>
    internal static int StatAlphaEncodes;
    internal static double StatAlphaMs;
    private static readonly System.Diagnostics.Stopwatch PhaseClock = new();
    private static void Phase(string name)
    {
        LastPhases.Add((name, PhaseClock.Elapsed.TotalMilliseconds));
        PhaseClock.Restart();
    }

    /// <summary>
    /// Tests only: called after every traced step (analysis + setup, each RD stage launch, refresh, window, token
    /// partition) once the accelerator is idle - for <see cref="HashWorkingBuffersAsync"/> dumps that find the first step
    /// where two GPUs part ways.
    /// </summary>
    internal static Func<WebPLossyEncoderGpu, string, Task>? StageDump;

    /// <summary>Tests only: FNV-1a hashes of meta, the macroblock records, the state and the work buffer, as one line.</summary>
    internal async Task<string> HashWorkingBuffersAsync()
    {
        static string H(int[] a) { ulong x = 14695981039346656037UL; foreach (int v in a) { x ^= (uint)v; x *= 1099511628211UL; } return x.ToString("x16"); }
        static string HB(byte[] a) { ulong x = 14695981039346656037UL; foreach (byte v in a) { x ^= v; x *= 1099511628211UL; } return x.ToString("x16"); }
        var meta = await _meta.View.CopyToHostAsync();
        var recs = await _mbRecs.View.CopyToHostAsync();
        var state = await _state.View.CopyToHostAsync();
        var work = await _work.View.CopyToHostAsync();
        string line = $"meta {H(meta)} recs {H(recs)} state {H(state)} work {HB(work)}";
        if (_dumpLayout is not { } l) return line;
        // state by region, and the probability / level-cost tables by (type, band): 32 short hashes each
        string R(int from, int to) => H(state[from..to]);
        string Groups(int from, int count)
        {
            var sb = new System.Text.StringBuilder();
            int per = count / 32;
            for (int g = 0; g < 32; g++) sb.Append(H(state[(from + g * per)..(from + (g + 1) * per)]).AsSpan(0, 4)).Append(g % 8 == 7 ? "|" : ".");
            return sb.ToString();
        }
        return line + $" | nz {R(l.StNz, l.StTopDerr)} topDerr {R(l.StTopDerr, l.StCoeffs)} coeffs {R(l.StCoeffs, l.StCoeffs + WebPLossySetupKernel.ProbaCount)}" +
            $" stats {R(l.StStats, l.StStats + WebPLossySetupKernel.ProbaCount)} levelCost {R(l.StLevelCost, l.StLevelCost + WebPLossySetupKernel.LevelCostCount)}" +
            $" win {R(l.StWin, l.StWin + 2 * WebPLossySetupKernel.ProbaCount)} scratch {R(l.StScratch, l.StateSize)}" +
            $" | coeffs by type/band {Groups(l.StCoeffs, WebPLossySetupKernel.ProbaCount)} levelCost by type/band {Groups(l.StLevelCost, WebPLossySetupKernel.LevelCostCount)}";
    }

    private Layout? _dumpLayout;

    /// <summary>Tests only: fill the working buffers with this byte before each encode (see EncodePlanesToScratchAsync).</summary>
    internal static byte? PoisonScratch;

    /// <summary>The RD loop's pacing (see LaunchPacer): a submit every 64 launches, a wait for the GPU every 256.</summary>
    private const int RdFlushEvery = 64, RdWaitEvery = 256;

    /// <summary>Tests only: the first size of a macroblock row's token buffer, in tokens per macroblock of the row (a
    /// small value makes the encode grow it: the retry path).</summary>
    internal static int RowTokensPerMacroblock = 512;

    /// <summary>Tests only: the window pass replays every probability's statistics in raster order (the path a counter
    /// that saturates inside a window takes) instead of adding the window's counts.</summary>
    internal static bool ReplayAllStatistics;

    /// <summary>Tests only: write the token partition with the one-thread walk (FinishTokensKernel) instead of the
    /// parallel big-number kernels - the reference the parallel bytes are compared with.</summary>
    internal static bool SerialTokenPartition;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>>
        _finishProbas = null!, _finishTokens = null!, _finishHeader = null!, _finishModes = null!, _finishEnd = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<byte>> _assemble = null!;
    // methods 0..2 (RD_OPT_NONE): the distortion-only decision, the row-buffer reset between the statistics sample and the rest.
    // VP8EncLoop (these methods and LowMemory): the token stream without skipped macroblocks. Loaded on the first such encode.
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _refine = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _clearRows = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _compactPlan = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _compactCopy = null!;
    private Task? _rdNoneLoad, _sortLoad;
    // method 5 (RD_OPT_TRELLIS): SimpleQuantize with the trellis after the RD stages; loaded on the first method 5 encode
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _simpleQuantize = null!;
    private Task? _trellisLoad;
    // method 6 (RD_OPT_TRELLIS_ALL): the I16 / I4 stages with the trellis in every scoring; loaded on the first method 6 encode
    private Task? _trellisAllLoad;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, int> _assembleExtended = null!;
    private Task? _kernelsLoad;
    private WebPLosslessEncoderGpu? _alphaEncoder;   // created on the first picture with transparency
    private readonly StageBuffer<byte> _alphaPayload;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _meta;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _qTable;
    private readonly StageBuffer<byte> _yuv, _work, _scratch, _stageIn, _stageOut;
    private readonly StageBuffer<int> _mbRecs, _state, _tokens, _rowTokens, _tp, _tokensKept;
    private long _tokenCapacity;
    private int _rowTokenCapacity;   // tokens one macroblock row may record in one probability window

    private const ulong Partition0SizeLimit = ((1UL << 19) - 2048UL) << 11;

    /// <summary>Upload the constant tables. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public WebPLossyEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _toYuv = new WebPRgbaToYuvGpu(accelerator);
        _alphaPayload = new StageBuffer<byte>(accelerator);
        _tables = accelerator.Allocate1D<int>(WebPLossyEncTables.Size);
        _tables.View.CopyFromCPU(WebPLossyEncTables.Build());
        _meta = accelerator.Allocate1D<int>(M.Size);
        _qTable = accelerator.Allocate1D<int>(255);
        _yuv = new StageBuffer<byte>(accelerator);
        _work = new StageBuffer<byte>(accelerator);
        _scratch = new StageBuffer<byte>(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _mbRecs = new StageBuffer<int>(accelerator);
        _state = new StageBuffer<int>(accelerator);
        _tokens = new StageBuffer<int>(accelerator);
        _rowTokens = new StageBuffer<int>(accelerator);
        _tp = new StageBuffer<int>(accelerator);
        _tokensKept = new StageBuffer<int>(accelerator);
        _recon = new StageBuffer<byte>(accelerator);
        _filterScores = new StageBuffer<double>(accelerator);
        _filterSums = new StageBuffer<double>(accelerator);
    }

    /// <summary>Load every kernel this encoder uses, once (awaited loads: each compile yields to the browser's event loop first).</summary>
    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private Task EnsureRdNoneKernelsAsync() => KernelLoadBatch.Once(ref _rdNoneLoad, _accelerator,
        async () => _refine = await LoadStage(_accelerator, WebPLossyEncodeRowKernel.RefineStage),
        async () => _clearRows = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(WebPLossyEncodeRowKernel.ClearRowTokensKernel));

    private Task EnsureSortKernelsAsync() => KernelLoadBatch.Once(ref _sortLoad, _accelerator,
        async () => _compactPlan = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(WebPLossyFinishKernel.CompactPlanKernel),
        async () => _compactCopy = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(WebPLossyFinishKernel.CompactCopyKernel));

    private Task EnsureTrellisAllKernelsAsync()
    {
        if (_trellisAllLoad == null || _trellisAllLoad.IsFaulted || _trellisAllLoad.IsCanceled)
            _trellisAllLoad = KernelLoadBatch.TogetherAsync(_accelerator,   // started together: the browser builds their pipelines side by side
                async () => _intra16Trellis = await _accelerator.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>,
                    ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(WebPLossyEncodeRowKernel.Intra16StageTrellis),
                async () => _intra4Trellis = await _accelerator.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>,
                    ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(WebPLossyEncodeRowKernel.Intra4StageTrellis));
        return _trellisAllLoad;
    }

    private Task EnsureSimpleQuantizeKernelAsync()
    {
        if (_trellisLoad == null || _trellisLoad.IsFaulted || _trellisLoad.IsCanceled)
            _trellisLoad = KernelLoadBatch.RunAsync(_accelerator, async () =>
                _simpleQuantize = await LoadStage(_accelerator, WebPLossyEncodeRowKernel.SimpleQuantizeStage));
        return _trellisLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            _toYuv.EnsureKernelsAsync,
            async () => _analysis = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>>(WebPLossyAnalysisKernel.AnalysisKernel),
            async () => _setup = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(WebPLossySetupKernel.SetupKernel),
            async () => _pass = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(WebPLossySetupKernel.PassKernel),
            // the RD loop, one macroblock at a time as five stage kernels (each small enough for a browser shader compiler)
            async () => _stages = new[]
            {
                null!,   // PrepareStage: grouped, _prepare
                null!,   // Intra16Stage: grouped, _intra16
                null!,   // Intra4Stage: grouped, _intra4
                null!,   // UVStage: grouped, _uv
                await LoadStage(a, WebPLossyEncodeRowKernel.RecordStage),
            },
            async () => _prepare = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, int, int>(WebPLossyEncodeRowKernel.PrepareStage),
            async () => _uv = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, int, int>(WebPLossyEncodeRowKernel.UVStage),
            async () => _intra16 = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, int, int>(WebPLossyEncodeRowKernel.Intra16Stage),
            async () => _intra4 = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, int, int>(WebPLossyEncodeRowKernel.Intra4Stage),
            async () => _refresh = await a.LoadStreamKernelAsync<ArrayView<int>, ArrayView<int>, ArrayView<int>>(WebPLossyEncodeRowKernel.RefreshKernel),
            async () => _window = await a.LoadStreamKernelAsync<ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
                WebPLossyEncodeRowKernel.WindowKernel),
            async () => _windowApply = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
                WebPLossyEncodeRowKernel.WindowApplyKernel),
            async () => _tpMap = await LoadTp(a, WebPLossyTokenPartitionKernels.MapKernel),
            async () => _tpCompose = await LoadTp(a, WebPLossyTokenPartitionKernels.ComposeKernel),
            async () => _tpAdd = await LoadTp(a, WebPLossyTokenPartitionKernels.AddKernel),
            async () => _tpDigits = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(
                WebPLossyTokenPartitionKernels.DigitsKernel),
            async () => _tpTail = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(
                WebPLossyTokenPartitionKernels.TailKernel),
            async () => _finishProbas = await LoadFinish(a, WebPLossyFinishKernel.FinishProbasKernel),
            async () => _finishTokens = await LoadFinish(a, WebPLossyFinishKernel.FinishTokensKernel),
            async () => _finishHeader = await LoadFinish(a, WebPLossyFinishKernel.FinishHeaderKernel),
            async () => _finishModes = await LoadFinish(a, WebPLossyFinishKernel.FinishModesKernel),
            async () => _finishEnd = await LoadFinish(a, WebPLossyFinishKernel.FinishEndKernel),
            async () => _assemble = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<byte>>(WebPLossyFinishKernel.AssembleKernel),
            async () => _assembleExtended = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, int>(
                WebPLossyFinishKernel.AssembleExtendedKernel));
    }

    /// <summary>
    /// Compile and load every kernel the encoder uses (the RGBA to YUV import, the VP8 encode, the lossless ALPH coder and
    /// the container writer), so the first encode does not wait for them. The loads start together (a browser builds their
    /// pipelines side by side) and yield to the browser's event loop before each compile.
    /// </summary>
    public async Task WarmUpAsync()
    {
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);   // one release for the whole warm-up
        await EnsureKernelsAsync();
        _alphaEncoder ??= new WebPLosslessEncoderGpu(_accelerator);
        await _alphaEncoder.EnsureStreamKernelsAsync();
        await Anim.EnsureKernelsAsync();
    }

    /// <summary>
    /// Everything a first encode with <paramref name="options"/> would wait for, so it does not: <see cref="WarmUpAsync()"/>'s
    /// kernel loads; when the options select libwebp's own alpha coding (<see cref="WebPAlphaEncodeOptions.Method"/> or
    /// <see cref="WebPAlphaEncodeOptions.AlphaQuality"/> below 100) that path's encoder at its method
    /// (<see cref="WebPLosslessEncoderGpu.WarmUpLibwebpAsync"/>); then one 16x16 encode with transparency and these options,
    /// whose launches take each pipeline's first-use cost. A browser pays that at a pipeline's first dispatch even when its
    /// shader is compiled (Chrome, RTX 4070: a 1x1 encode after the loads took 6.8 s, the next 0.2 s). Pass the options the
    /// app will encode with; call it while the page is idle.
    /// </summary>
    public async Task WarmUpAsync(WebPLossyEncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        await WarmUpAsync();
        var alpha = options.Alpha;
        if (alpha != null && (alpha.Method != null || alpha.AlphaQuality < 100))
            await _alphaEncoder!.WarmUpLibwebpAsync(alpha.Method ?? 4);
        // a small picture with structure, opaque, translucent and transparent pixels (the alpha plane gets coded)
        const int w = 16, h = 16;
        var rgba = new byte[w * h * 4];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int i = (y * w + x) * 4;
                rgba[i] = (byte)(x * 16); rgba[i + 1] = (byte)(y * 16); rgba[i + 2] = (byte)((x ^ y) * 16);
                rgba[i + 3] = (byte)(x < 4 ? 0 : x < 8 ? 128 + y * 4 : 255);
            }
        await EncodeAsync(rgba, w, h, options);
    }

    private static async Task<Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>> LoadStage(
        Accelerator accelerator, Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> kernel)
        => await accelerator.LoadAutoGroupedStreamKernelAsync(kernel);

    private static async Task<Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>> LoadTp(
        Accelerator accelerator, Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> kernel)
        => await accelerator.LoadAutoGroupedStreamKernelAsync(kernel);

    private static async Task<Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>>> LoadFinish(
        Accelerator accelerator, Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>> kernel)
        => await accelerator.LoadAutoGroupedStreamKernelAsync(kernel);

    private static int Align4(int v) => (v + 3) & ~3;

    /// <summary>
    /// Plane offsets inside the one YUV buffer: WebGPU binds a sub-view from a 256-byte-aligned offset
    /// (minStorageBufferOffsetAlignment), so planes a kernel writes together must start 256 bytes apart or their bindings
    /// overlap (the RGBA-to-YUV convert writes Y, U, V and alpha in one launch).
    /// </summary>
    private static int AlignPlane(int v) => (v + 255) & ~255;

    /// <summary>The same 256-byte rule for int offsets (the state areas the setup kernel writes together).</summary>
    private static int AlignInts(int v) => (v + 63) & ~63;

    private sealed class Layout
    {
        public int Width, Height, MbW, MbH, MbCount, PredsSize, Cw, Ch;
        public int YuvU, YuvV, YuvA, YuvSize;
        public int WorkYTop, WorkScratch, WorkSize;
        public int StNz, StTopDerr, StCoeffs, StStats, StLevelCost, StWin, StScratch, StateSize;
        public int P0Cap, T1Cap;
    }

    private static Layout MakeLayout(int width, int height, long tokenCapacity)
    {
        var l = new Layout { Width = width, Height = height, MbW = (width + 15) >> 4, MbH = (height + 15) >> 4 };
        l.MbCount = l.MbW * l.MbH;
        l.Cw = (width + 1) >> 1; l.Ch = (height + 1) >> 1;
        int n = width * height, c = l.Cw * l.Ch;
        l.YuvU = AlignPlane(n); l.YuvV = AlignPlane(l.YuvU + c); l.YuvA = AlignPlane(l.YuvV + c); l.YuvSize = l.YuvA + n;
        int predsW = WebPLossyEncodeRowKernel.PredsStride(l.MbW);
        l.PredsSize = predsW * (4 * l.MbH + 1);
        l.WorkYTop = Align4(l.PredsSize); l.WorkScratch = Align4(l.WorkYTop + 2 * l.MbW * 16);
        l.WorkSize = l.WorkScratch + l.MbH * WebPLossyEncodeRowKernel.ByteScratchSize;   // a scratch per macroblock row
        l.StNz = 0; l.StTopDerr = l.MbW + 1; l.StCoeffs = AlignInts(l.StTopDerr + l.MbW * 4);
        l.StStats = AlignInts(l.StCoeffs + WebPLossySetupKernel.ProbaCount); l.StLevelCost = AlignInts(l.StStats + WebPLossySetupKernel.ProbaCount);
        l.StWin = AlignInts(l.StLevelCost + WebPLossySetupKernel.LevelCostCount);
        l.StScratch = AlignInts(l.StWin + 2 * WebPLossySetupKernel.ProbaCount);
        l.StateSize = l.StScratch + l.MbH * WebPLossyEncodeRowKernel.IntScratchSize;   // a scratch per macroblock row
        l.P0Cap = 4096 + l.MbCount * 64;
        // A token codes at most one bit; at worst a bit costs 8 bits (probability 1/256): tokens bytes + slack for each partition.
        l.T1Cap = (int)Math.Min(int.MaxValue / 2, tokenCapacity + 8 * 1024 + 64);
        return l;
    }

    /// <summary>What the kernels know of the picture and the settings (libwebp: InitVP8Encoder, MapConfigToTools).</summary>
    private static int[] HostMeta(Layout l, WebPLossyEncodeOptions o, long tokenCapacity)
    {
        var m = new int[M.Size];
        m[M.Width] = l.Width; m[M.Height] = l.Height; m[M.MbW] = l.MbW; m[M.MbH] = l.MbH;
        m[M.Method] = o.Method;
        m[M.QualityX100] = (int)(o.Quality * 100f);
        m[M.SnsStrength] = o.SnsStrength; m[M.SegmentsCfg] = o.Segments; m[M.SmoothSegments] = o.SmoothSegments ? 1 : 0;
        m[M.FilterStrength] = o.FilterStrength; m[M.FilterSharpnessCfg] = o.FilterSharpness; m[M.FilterType] = o.StrongFilter ? 1 : 0;
        m[M.AutoFilter] = o.AutoFilter ? 1 : 0;
        m[M.EmulateJpegSize] = o.EmulateJpegSize ? 1 : 0;
        m[M.Partitions] = o.WrittenPartitions;
        m[M.ErrorDiffusion] = o.Quality <= 98f || o.Passes > 1 ? 1 : 0;   // ERROR_DIFFUSION_QUALITY
        long mbHeaderLimit = (long)256 * 510 * 8 * 1024 / l.MbCount;
        m[M.MbHeaderLimitLo] = (int)mbHeaderLimit; m[M.MbHeaderLimitHi] = (int)(mbHeaderLimit >> 32);
        m[M.TokenCapacity] = (int)tokenCapacity;
        m[M.Partition0Capacity] = l.P0Cap;
        m[M.Token1Capacity] = l.T1Cap;
        // InitVP8Encoder: use_filter = filter_strength > 0 || autofilter; the strong filter is profile 0, the simple one 1, none 2
        m[M.Profile] = o.FilterStrength > 0 || o.AutoFilter ? (o.StrongFilter ? 0 : 1) : 2;
        int maxCount = l.MbCount >> 3;
        if (maxCount < 96) maxCount = 96;
        m[M.MaxCount] = maxCount;
        m[M.MbCountDown] = maxCount;
        m[M.YuvUOff] = l.YuvU; m[M.YuvVOff] = l.YuvV;
        m[M.WorkYTopOff] = l.WorkYTop; m[M.WorkScratchOff] = l.WorkScratch;
        m[M.StNzOff] = l.StNz; m[M.StTopDerrOff] = l.StTopDerr; m[M.StCoeffsOff] = l.StCoeffs;
        m[M.StStatsOff] = l.StStats; m[M.StLevelCostOff] = l.StLevelCost; m[M.StScratchOff] = l.StScratch;
        m[M.StWinOff] = l.StWin;
        return m;
    }

    private static void Validate(int width, int height, WebPLossyEncodeOptions o)
    {
        if (width <= 0 || width > 16383) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0 || height > 16383) throw new ArgumentOutOfRangeException(nameof(height));
        o.Validate();
    }

    /// <summary>
    /// Encode tightly packed RGBA8 that is on the accelerator; the file is written to <paramref name="output"/>. Returns its
    /// length. Throws <see cref="ArgumentException"/> naming the needed size when <paramref name="output"/> is too small.
    /// </summary>
    public async Task<int> EncodeAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height,
        ArrayView1D<byte, Stride1D.Dense> output, WebPLossyEncodeOptions? options = null)
    {
        var o = options ?? new WebPLossyEncodeOptions();
        if (HasMetadata(o))
        {
            return await EncodeStillWithMetadataAsync(rgba, width, height, o, need =>
                need <= output.Length ? new ValueTask<ArrayView1D<byte, Stride1D.Dense>>(output)
                    : throw new ArgumentException($"output must hold {need} bytes.", nameof(output)));
        }
        var (simpleLength, alphaLength) = await EncodeToScratchAsync(rgba, width, height, o);
        int length = FileLength(simpleLength, alphaLength);
        if (output.Length < length) throw new ArgumentException($"output must hold {length} bytes.", nameof(output));
        Assemble(output, length, alphaLength);
        await _accelerator.SynchronizeAsync();
        return length;
    }

    /// <summary>Length of the file: the simple layout, or the extended one when the picture has an ALPH payload (alphaLength &gt;= 0).</summary>
    private static int FileLength(int simpleLength, int alphaLength) =>
        alphaLength < 0 ? simpleLength : WebPLossyFinishKernel.ExtendedFileLength(simpleLength, alphaLength);

    /// <summary>Writes the file (<paramref name="length"/> bytes) into <paramref name="output"/>, one thread per byte.</summary>
    private void Assemble(ArrayView1D<byte, Stride1D.Dense> output, int length, int alphaLength)
    {
        if (alphaLength < 0) _assemble(length, _meta.View, _scratch.View, output);
        else _assembleExtended(length, _meta.View, _scratch.View, _alphaPayload.View, output, alphaLength);
    }

    /// <summary>
    /// The ALPH payload of the imported alpha plane, into <see cref="_alphaPayload"/> (lossless: the plane is reproduced exactly).
    /// </summary>
    private async Task<int> EncodeAlphaPlaneAsync(int width, int height, WebPLossyEncodeOptions o)
    {
        _alphaEncoder ??= new WebPLosslessEncoderGpu(_accelerator);
        var l = MakeLayout(width, height, _tokenCapacity);
        var payload = _alphaPayload.Ensure(WebPLosslessEncoderGpu.GetMaxAlphaEncodedSize(width, height));
        return await _alphaEncoder.EncodeAlphaAsync(_yuv.View.SubView(l.YuvA, (long)width * height), width, height, payload, o.Alpha);
    }

    private Layout PrepareBuffers(int width, int height, WebPLossyEncodeOptions o)
    {
        Validate(width, height, o);
        if (_tokenCapacity == 0) _tokenCapacity = 1 << 16;
        var l0 = MakeLayout(width, height, _tokenCapacity);
        _tokenCapacity = Math.Max(_tokenCapacity, (long)l0.MbCount * 256);
        _yuv.Ensure(l0.YuvSize);
        _work.Ensure(l0.WorkSize);
        _mbRecs.Ensure((long)l0.MbCount * M.MbStride);
        _state.Ensure(l0.StateSize);
        return l0;
    }

    /// <summary>
    /// Run every stage up to the partitions from RGBA8 (and the ALPH payload when the picture has transparency); returns the
    /// length of the simple-layout file and of the ALPH payload (-1: opaque picture). The assemble step is the caller's.
    /// </summary>
    private async Task<(int SimpleLength, int AlphaLength)> EncodeToScratchAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, WebPLossyEncodeOptions o)
    {
        if (rgba.Length < (long)width * height * 4) throw new ArgumentException("rgba too short.", nameof(rgba));
        await EnsureKernelsAsync();
        var l0 = PrepareBuffers(width, height, o);
        var yuv = _yuv.View;
        await _toYuv.ConvertAsync(rgba, width, height, yuv.SubView(0, (long)width * height), yuv.SubView(l0.YuvU, (long)l0.Cw * l0.Ch),
            yuv.SubView(l0.YuvV, (long)l0.Cw * l0.Ch), yuv.SubView(l0.YuvA, (long)width * height), cleanupTransparent: !o.Exact, o.DitheringAmplitude, o.SharpYuv);
        var (simpleLength, hasAlpha) = await EncodePlanesToScratchAsync(width, height, o, alphaPlanePresent: true);
        var alphaClock = System.Diagnostics.Stopwatch.StartNew();
        int alphaLength = hasAlpha ? await EncodeAlphaPlaneAsync(width, height, o) : -1;
        if (hasAlpha) { StatAlphaEncodes++; StatAlphaMs += alphaClock.Elapsed.TotalMilliseconds; }
        return (simpleLength, alphaLength);
    }

    /// <summary>
    /// Encode YUV 4:2:0 planes (Y then U then V, tightly packed, as libwebp's WebPPicture holds them after its import) - the
    /// entry the byte-identity tests use with libwebp's own planes, and the one a video pipeline that already has YUV wants.
    /// </summary>
    internal async Task<byte[]> EncodeYuvAsync(ReadOnlyMemory<byte> yuvPlanes, int width, int height, WebPLossyEncodeOptions? options = null)
    {
        var o = options ?? new WebPLossyEncodeOptions();
        var l0 = PrepareBuffers(width, height, o);
        int n = width * height, c = l0.Cw * l0.Ch;
        if (yuvPlanes.Length < n + 2 * c) throw new ArgumentException("yuvPlanes too short.", nameof(yuvPlanes));
        DeviceTransfer.Upload(_yuv.View.SubView(0, n), yuvPlanes.Span.Slice(0, n));
        DeviceTransfer.Upload(_yuv.View.SubView(l0.YuvU, c), yuvPlanes.Span.Slice(n, c));
        DeviceTransfer.Upload(_yuv.View.SubView(l0.YuvV, c), yuvPlanes.Span.Slice(n + c, c));
        var (length, _) = await EncodePlanesToScratchAsync(width, height, o, alphaPlanePresent: false);
        _stageOut.Ensure(length);
        _assemble(length, _meta.View, _scratch.View, _stageOut.View);
        await _accelerator.SynchronizeAsync();
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    /// <summary>Encode managed RGBA8; returns the file (a terminal CPU sink; in a browser prefer the TypedArray overload).</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, WebPLossyEncodeOptions? options = null)
    {
        _stageIn.Ensure(rgba.Length);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span);
        var o = options ?? new WebPLossyEncodeOptions();
        if (HasMetadata(o))
        {
            int mlength = await EncodeStillWithMetadataAsync(_stageIn.View, width, height, o, need => _stageOut.EnsureDrainedAsync(need));
            return await DeviceTransfer.DownloadAsync(_stageOut.View, mlength);
        }
        var (simpleLength, alphaLength) = await EncodeToScratchAsync(_stageIn.View, width, height, o);
        int length = FileLength(simpleLength, alphaLength);
        Assemble(_stageOut.Ensure(length), length, alphaLength);
        await _accelerator.SynchronizeAsync();
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    /// <summary>Encode RGBA8 held in a JS typed array (browser accelerators only); the file comes back as a JS Uint8Array.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, WebPLossyEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(rgba);
        _stageIn.Ensure(rgba.ByteLength);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        var o = options ?? new WebPLossyEncodeOptions();
        if (HasMetadata(o))
        {
            int mlength = await EncodeStillWithMetadataAsync(_stageIn.View, width, height, o, need => _stageOut.EnsureDrainedAsync(need));
            return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, mlength);
        }
        var (simpleLength, alphaLength) = await EncodeToScratchAsync(_stageIn.View, width, height, o);
        int length = FileLength(simpleLength, alphaLength);
        Assemble(_stageOut.Ensure(length), length, alphaLength);
        await _accelerator.SynchronizeAsync();
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, length);
    }

    /// <summary>Release the kernels' buffers.</summary>
    public void Dispose()
    {
        _toYuv.Dispose();
        _tables.Dispose(); _meta.Dispose(); _qTable.Dispose();
        _yuv.Dispose(); _work.Dispose(); _scratch.Dispose(); _stageIn.Dispose(); _stageOut.Dispose();
        _mbRecs.Dispose(); _state.Dispose(); _tokens.Dispose(); _rowTokens.Dispose(); _tp.Dispose(); _tokensKept.Dispose();
        _recon.Dispose(); _filterScores.Dispose(); _filterSums.Dispose();
        _alphaEncoder?.Dispose(); _alphaPayload.Dispose();
        _animEncoder?.Dispose();
    }
}

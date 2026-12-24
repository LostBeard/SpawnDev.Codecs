// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// JPEG encoder, 100% accelerator-resident. The host is a pure coordinator: it builds the tiny header blob (SOI, JFIF, metadata,
// DQT, SOF, and for the plain kind of file DHT, DRI, SOS), uploads the per-call constants (quantization divisors, Huffman code
// tables, scan descriptions, some KB), dispatches the kernels, and reads back ONE scalar (the file length; one more for each scan
// that is coded by many threads). Pixels, planes, coefficients and entropy-coded bytes never touch the host unless the caller asks for managed output.
// JpegEncoderGpu.Plan.cs has the host's part.
//
// API shape (same as PngDecoderGpu / the video codecs): three overloads, all funnelling into the ArrayView1D one.
//   - ArrayView1D : pixels already on the accelerator, file written into a caller-owned view (at least
//                   GetMaxEncodedSize bytes), returns the length.
//   - TypedArray  : browser. JS bytes in via CopyFromJS, JS Uint8Array out; nothing enters the .NET heap.
//   - ReadOnlyMemory<byte> : managed. Desktop and small inputs; the file comes back as byte[].
//
// The output is byte-identical to libjpeg-turbo (cjpeg, TurboJPEG, Pillow) for the same pixels and options: libjpeg quality scaling
// of the Annex K quantization tables, the standard Annex K Huffman tables or optimal ones, jccolor.c's fixed point, jcsample.c's
// downsampling with its alternating bias, jfdctint.c's ISLOW forward DCT, arithmetic coding, and the lossless process.
// Alpha is ignored (JPEG has none).

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>JPEG encoder running on an ILGPU accelerator: baseline, extended (12 bits), progressive and lossless files, Huffman or arithmetic coding.</summary>
/// <remarks>Not thread-safe: one in-flight encode per instance.</remarks>
public sealed partial class JpegEncoderGpu : IDisposable
{
    /// <summary>Blocks one entropy dispatch advances per restart segment: bounds a launch (8192 was a 37 ms launch on CUDA).</summary>
    internal const int BlocksPerDispatch = 1024;

    /// <summary>The same for arithmetic coding, which takes many more steps a block.</summary>
    private const int ArithmeticBlocksPerDispatch = 256;

    /// <summary>
    /// Blocks of a restart segment (of the whole scan when there are no restart markers) from which on many threads code it (JpegParallelEncoderKernels), not one. The file
    /// is the same. One thread takes some 5 microseconds a block, many need some launches more and one number read back.
    /// </summary>
    internal int ParallelFromBlocks = 512;

    /// <summary>Tests: blocks of a thread, instead of the usual number.</summary>
    internal int? ParallelChunkBlocks;

    /// <summary>Tests: scans coded by many threads, and those of them that were left to one because of runs of blocks that are too long.</summary>
    internal (int Scans, int LongRuns) ParallelFacts;

    private readonly Accelerator _accelerator;
    private readonly JpegEncoderKernels _kernels;
    private readonly JpegScanEncoderKernels _scanKernels;
    private readonly JpegWideEncoderKernels _wideKernels;
    private readonly JpegArithmeticEncoderKernels _arithmeticKernels;
    private readonly JpegLosslessEncoderKernels _losslessKernels;
    private readonly JpegParallelEncoderKernels _parallelKernels;
    private readonly JpegBitPackerKernels _packer;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _hist;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tabs;
    private readonly StageBuffer<byte> _bitbuf;
    private readonly StageBuffer<byte> _sos;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _meta;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _consts;
    private readonly StageBuffer<byte> _planes;
    private readonly StageBuffer<short> _widePlanes;
    private readonly StageBuffer<short> _coefs;
    private readonly StageBuffer<byte> _scratch;
    private readonly StageBuffer<int> _state;
    private readonly StageBuffer<int> _stats;
    private readonly StageBuffer<int> _info, _chunks, _chunkGroups, _segments, _blocks, _blockGroups;
    private readonly StageBuffer<uint> _words;
    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _stageOut;

    /// <summary>An encoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public JpegEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new JpegEncoderKernels(accelerator);
        _scanKernels = new JpegScanEncoderKernels(accelerator);
        _wideKernels = new JpegWideEncoderKernels(accelerator);
        _arithmeticKernels = new JpegArithmeticEncoderKernels(accelerator);
        _losslessKernels = new JpegLosslessEncoderKernels(accelerator);
        _parallelKernels = new JpegParallelEncoderKernels(accelerator);
        _packer = new JpegBitPackerKernels(accelerator);
        _hist = accelerator.Allocate1D<int>(4L * JpegEncMeta.HistStride);
        _tabs = accelerator.Allocate1D<int>(4L * JpegEncMeta.TabStride);
        _bitbuf = new StageBuffer<byte>(accelerator);
        _sos = new StageBuffer<byte>(accelerator);
        _meta = accelerator.Allocate1D<int>(JpegEncMeta.Size);
        _consts = accelerator.Allocate1D<int>(JpegEncMeta.KSize);
        _planes = new StageBuffer<byte>(accelerator);
        _widePlanes = new StageBuffer<short>(accelerator);
        _coefs = new StageBuffer<short>(accelerator);
        _scratch = new StageBuffer<byte>(accelerator);
        _state = new StageBuffer<int>(accelerator);
        _stats = new StageBuffer<int>(accelerator);
        _info = new StageBuffer<int>(accelerator);
        _chunks = new StageBuffer<int>(accelerator);
        _chunkGroups = new StageBuffer<int>(accelerator);
        _segments = new StageBuffer<int>(accelerator);
        _blocks = new StageBuffer<int>(accelerator);
        _blockGroups = new StageBuffer<int>(accelerator);
        _words = new StageBuffer<uint>(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
    }

    // Kernels load lazily (awaited by EncodeAsync, where every overload ends up): the constructor compiles nothing, and a picture loads what it needs.
    [Flags]
    private enum KernelSet
    {
        /// <summary>From pixels to coefficients: the usual pictures; the planes of all others, and their coefficients.</summary>
        Plain = 1, Wide = 2, Transform = 4,
        /// <summary>Huffman tables, headers, the end of the file.</summary>
        Tables = 8,
        /// <summary>One thread a restart segment: with the usual tables, with all others, arithmetic coding; putting the segments together.</summary>
        Baseline = 16, Coder = 32, Arithmetic = 64, Assemble = 128,
        /// <summary>Many threads: lossless files, sequential scans (counting the symbols for tables of their own), progressive scans of AC coefficients; what all of them need.</summary>
        Lossless = 256, Sequential = 512, Count = 1024, Runs = 2048, Packer = 4096,
    }

    private KernelSet _loaded;

    /// <summary>Whether many threads code each restart segment of a scan.</summary>
    private bool ManyThreads(Plan g, ScanPlan sc) => !g.Arithmetic && !g.Lossless && (long)sc.PerSegmentMcus * sc.BlocksPerMcu >= ParallelFromBlocks;

    /// <summary>The kernels for a picture, or (<paramref name="anySize"/>) for pictures of all sizes with its options.</summary>
    private KernelSet KernelsOf(Plan g, bool anySize = false)
    {
        var need = g.Lossless ? KernelSet.Wide : g.Wide ? KernelSet.Wide | KernelSet.Transform : KernelSet.Plain;
        if (!g.OneScan) need |= KernelSet.Tables;
        if (g.Lossless) return need | KernelSet.Lossless | KernelSet.Packer;
        foreach (var sc in g.Scans)
        {
            bool many = ManyThreads(g, sc);
            if (many || (anySize && !g.Arithmetic))
            {
                need |= KernelSet.Packer | (JpegParallelEncoderKernels.HasRuns(sc.Kind) ? KernelSet.Runs : KernelSet.Sequential);
                if (g.Optimized && sc.Kind < 2) need |= KernelSet.Count;
            }
            if (!many || anySize)
            {
                need |= g.Arithmetic ? KernelSet.Arithmetic : g.OneScan ? KernelSet.Baseline : KernelSet.Coder;
                if (sc.SegmentCount > 1) need |= KernelSet.Assemble;
            }
        }
        return need;
    }

    /// <summary>Load kernels once, as one batch: one compiler-cache release for all of them (see KernelLoadBatch).</summary>
    private async Task EnsureKernelsAsync(KernelSet need)
    {
        if ((need & ~_loaded) == 0) return;
        var loads = new List<Func<Task>>();
        if (need.HasFlag(KernelSet.Plain)) loads.Add(_kernels.EnsureTransformAsync);
        if (need.HasFlag(KernelSet.Wide)) loads.Add(() => _wideKernels.EnsureKernelsAsync(need.HasFlag(KernelSet.Transform)));
        if (need.HasFlag(KernelSet.Tables)) loads.Add(_scanKernels.EnsureTablesAsync);
        if (need.HasFlag(KernelSet.Baseline)) loads.Add(_kernels.EnsureCoderAsync);
        if (need.HasFlag(KernelSet.Coder)) loads.Add(_scanKernels.EnsureCoderAsync);
        if (need.HasFlag(KernelSet.Arithmetic)) loads.Add(_arithmeticKernels.EnsureKernelsAsync);
        if (need.HasFlag(KernelSet.Assemble)) loads.Add(_kernels.EnsureAssembleAsync);
        if (need.HasFlag(KernelSet.Lossless)) loads.Add(_losslessKernels.EnsureKernelsAsync);
        if (need.HasFlag(KernelSet.Sequential)) loads.Add(_parallelKernels.EnsureSequentialAsync);
        if (need.HasFlag(KernelSet.Count)) loads.Add(_parallelKernels.EnsureCountAsync);
        if (need.HasFlag(KernelSet.Runs)) loads.Add(_parallelKernels.EnsureRunsAsync);
        if (need.HasFlag(KernelSet.Packer)) loads.Add(_packer.EnsureKernelsAsync);
        await KernelLoadBatch.TogetherAsync(_accelerator, loads.ToArray());
        _loaded |= need;
    }

    /// <summary>
    /// Compile and load the kernels for 8-bit YCbCr and gray files (baseline, optimized, progressive), so the first encode does not wait for them. The loads start
    /// together (a browser builds their pipelines side by side) and yield to the browser's event loop before each compile.
    /// </summary>
    public Task WarmUpAsync() => EnsureKernelsAsync(KernelSet.Plain | KernelSet.Tables | KernelSet.Baseline | KernelSet.Coder | KernelSet.Sequential | KernelSet.Count
        | KernelSet.Runs | KernelSet.Packer);

    /// <summary>Compile and load the kernels that pictures with these options need, small and large ones.</summary>
    public Task WarmUpAsync(JpegEncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        // (a restart interval of a lossless file goes with the picture's width)
        return EnsureKernelsAsync(KernelsOf(MakePlan(64, 64, options with { RestartInterval = 0 }), anySize: true)
            | (options.RestartInterval > 0 && !options.Lossless ? KernelSet.Assemble : 0));
    }

    // ------------------------------------------------------------------
    // Pipeline
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode pixels that are already on the accelerator into a caller-owned output view. Only the header blob
    /// and some KB of constants go up, and the length comes back.
    /// </summary>
    /// <param name="rgba">Tightly packed pixels, rows top to bottom, in <see cref="JpegEncodeOptions.InputFormat"/> (RGBA8: <c>width * height * 4</c> bytes) and
    /// <see cref="JpegEncodeOptions.InputColors"/>. Alpha is ignored.</param>
    /// <param name="width">Width in pixels (1..65535).</param>
    /// <param name="height">Height in pixels (1..65535).</param>
    /// <param name="output">Receives the JPEG file; at least <see cref="GetMaxEncodedSize"/> bytes for the same options.</param>
    /// <param name="options">Encode options, or null for the defaults (quality 90, 4:2:0).</param>
    /// <returns>The length of the JPEG file in bytes.</returns>
    public async Task<int> EncodeAsync(
        ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height,
        ArrayView1D<byte, Stride1D.Dense> output, JpegEncodeOptions? options = null)
    {
        options ??= new JpegEncodeOptions();
        var g = MakePlan(width, height, options);
        long pixelBytes = (long)width * height * BytesPerPixel(options);
        if (rgba.Length < pixelBytes)
            throw new ArgumentException($"rgba must hold {pixelBytes} bytes for {width}x{height}.", nameof(rgba));
        long needed = MaxEncodedSize(g);
        if (output.Length < needed)
            throw new ArgumentException($"output must hold {needed} bytes (GetMaxEncodedSize) for {width}x{height}.", nameof(output));
        await EnsureKernelsAsync(KernelsOf(g));

        // in a lossless file _coefs has the differences of one scan
        _coefs.Ensure(g.Lossless ? g.Scans.Max(sc => (long)sc.TotalMcus * sc.Comps.Length) : g.TotalBlocks * 64);
        if (!g.Lossless) EnsureSegmentBuffers(g, g.Scans.Where(sc => !ManyThreads(g, sc)).ToArray());

        _meta.View.CopyFromCPU(BuildMeta(g, options, output.Length));
        _consts.View.CopyFromCPU(BuildConstants(g, options));
        DeviceTransfer.Upload(output, g.Header);

        if (g.Wide)
        {
            _widePlanes.Ensure(g.TotalSamples);
            _wideKernels.Prep(rgba, _widePlanes.View, _meta.View, (int)g.TotalSamples);
            if (!g.Lossless) _wideKernels.Fdct(_widePlanes.View, _coefs.View, _meta.View, _consts.View, (int)g.TotalBlocks);
        }
        else
        {
            _planes.Ensure(g.TotalSamples);
            _kernels.Prep(rgba, _planes.View, _meta.View, (int)g.TotalSamples);
            _kernels.FdctQuant(_planes.View, _coefs.View, _meta.View, _consts.View, (int)g.TotalBlocks);
        }

        if (g.OneScan && !ManyThreads(g, g.Scans[0])) await EncodeOneScanAsync(g, output);
        else await EncodeScansAsync(g, output);
        await _accelerator.SynchronizeAsync();

        var status = await _meta.View.SubView(JpegEncMeta.TotalLen, 2).CopyToHostAsync();     // TotalLen, Error
        if (status[1] != 0)
            throw new InvalidOperationException($"JPEG encoder internal error {status[1]} (output slot overflow or invalid coefficient).");
        return status[0];
    }

    /// <summary>The buffers for scans that are coded with one thread a restart segment.</summary>
    private void EnsureSegmentBuffers(Plan g, params ScanPlan[] scans)
    {
        if (scans.Length == 0) return;
        long segments = scans.Max(sc => sc.SegmentCount), scratch = scans.Max(sc => sc.SegmentCount > 1 ? (long)sc.SegmentCount * sc.Slot : 0);
        _state.Ensure(segments * JpegEncMeta.StateStride);
        if (scratch > 0) _scratch.Ensure(scratch);
        if (g.Arithmetic) _stats.Ensure(Math.Min(segments, JpegArithmeticEncoderKernels.SegmentsPerBatch) * JpegArithmeticEncoderKernels.StatsStride);
        else if (!g.OneScan) _bitbuf.Ensure(segments * 1024);
    }

    /// <summary>One sequential scan with the Annex K tables and one thread a restart segment: header, tables and scan header are in place already.</summary>
    private async Task EncodeOneScanAsync(Plan g, ArrayView1D<byte, Stride1D.Dense> output)
    {
        var sc = g.Scans[0];
        int budget = Math.Max(1, BlocksPerDispatch / sc.BlocksPerMcu);
        int rounds = CeilDiv(sc.PerSegmentMcus, budget);
        var dst = sc.SegmentCount == 1 ? output : _scratch.View;
        var pacer = new LaunchPacer(_accelerator);
        for (int r = 0; r < rounds; r++)
        {
            _kernels.Entropy(_coefs.View, dst, _meta.View, _consts.View, _state.View, sc.SegmentCount, budget, r);
            await pacer.LaunchedAsync();
        }
        _kernels.Prefix(output, _meta.View, _state.View);
        if (sc.SegmentCount > 1)
            _kernels.Assemble(_scratch.View, output, _meta.View, _state.View, (long)sc.SegmentCount * sc.Slot);
    }

    /// <summary>All other files, scan by scan: a statistics pass and tables made from it (unless the scan has none), the scan's header, the coded data.</summary>
    private async Task EncodeScansAsync(Plan g, ArrayView1D<byte, Stride1D.Dense> output)
    {
        if (!g.OneScan)
        {
            var blob = g.Scans.SelectMany(sc => sc.Sos).ToArray();
            DeviceTransfer.Upload(_sos.Ensure(blob.Length), blob);
        }
        if (!g.Optimized && !g.Arithmetic) _tabs.View.CopyFromCPU(BuildAnnexKTables());

        var many = g.Scans.Select((sc, s) => ManyThreads(g, sc) ? ParallelScanOf(g, sc, s) : default).ToArray();
        // segments, chunks and groups of each scan that is coded by many threads
        var parts = g.Lossless
            ? g.Scans.Select(sc => (sc.Lossless.Segments, sc.Lossless.ChunksPerSegment, sc.Lossless.GroupsPerSegment)).ToArray()
            : many.Where(p => p.Segments > 0).Select(p => (p.Segments, p.ChunksPerSegment, p.GroupsPerSegment)).ToArray();
        if (parts.Length > 0)
        {
            _chunks.Ensure(parts.Max(p => (long)p.Segments * p.ChunksPerSegment));
            _chunkGroups.Ensure(parts.Max(p => (long)p.Segments * p.GroupsPerSegment * JpegBitPackerKernels.GroupStride));
            _segments.Ensure(parts.Max(p => (long)p.Segments * JpegBitPackerKernels.SegmentStride));
            _info.Ensure(many.Max(p => JpegParallelEncoderKernels.HasRuns(p.Kind) ? JpegParallelEncoderKernels.InfoInts(p) : 1));
        }

        for (int s = 0; s < g.Scans.Count; s++)
        {
            if (g.Lossless)
            {
                await EncodeLosslessScanAsync(g.Scans[s].Lossless, output);
                continue;
            }
            if (many[s].Segments > 0)
            {
                if (await EncodeParallelScanAsync(g, many[s], output)) continue;
                // everything before has ended, so the buffers may grow
                EnsureSegmentBuffers(g, g.Scans[s]);
                await EnsureKernelsAsync(KernelSet.Coder | KernelSet.Assemble);
            }
            await EncodeSerialScanAsync(g, g.Scans[s], s, output);
        }
        if (g.OneScan) _packer.End(output, _meta.View);
        else _scanKernels.Eoi(output, _meta.View);
    }

    /// <summary>One scan with one thread a restart segment.</summary>
    private async Task EncodeSerialScanAsync(Plan g, ScanPlan sc, int s, ArrayView1D<byte, Stride1D.Dense> output)
    {
        int budget = Math.Max(1, (g.Arithmetic ? ArithmeticBlocksPerDispatch : BlocksPerDispatch) / sc.BlocksPerMcu);
        int rounds = CeilDiv(sc.PerSegmentMcus, budget);
        var pacer = new LaunchPacer(_accelerator);
        if (g.Optimized)
        {
            _scanKernels.ClearHist(_hist.View);
            for (int r = 0; r < rounds; r++)
            {
                _scanKernels.Scan(_coefs.View, output, _meta.View, _tabs.View, _hist.View, _state.View, _bitbuf.View,
                    sc.SegmentCount, s, true, budget, r);
                await pacer.LaunchedAsync();
            }
            _scanKernels.GenTables(_hist.View, _tabs.View);
        }
        _scanKernels.Place(output, _sos.View, _meta.View, _tabs.View, s);
        var dst = sc.SegmentCount == 1 ? output : _scratch.View;
        if (g.Arithmetic)
        {
            for (int first = 0; first < sc.SegmentCount; first += JpegArithmeticEncoderKernels.SegmentsPerBatch)
            {
                int count = Math.Min(JpegArithmeticEncoderKernels.SegmentsPerBatch, sc.SegmentCount - first);
                for (int r = 0; r < rounds; r++)
                {
                    _arithmeticKernels.Scan(_coefs.View, dst, _meta.View, _consts.View, _state.View, _stats.View, s, first, count, budget, r);
                    await pacer.LaunchedAsync();
                }
            }
        }
        else
        {
            for (int r = 0; r < rounds; r++)
            {
                _scanKernels.Scan(_coefs.View, dst, _meta.View, _tabs.View, _hist.View, _state.View, _bitbuf.View,
                    sc.SegmentCount, s, false, budget, r);
                await pacer.LaunchedAsync();
            }
        }
        _scanKernels.Finish(_meta.View, _state.View, s);
        if (sc.SegmentCount > 1)
            _kernels.Assemble(_scratch.View, output, _meta.View, _state.View, (long)sc.SegmentCount * sc.Slot);
    }

    private JpegParallelScan ParallelScanOf(Plan g, ScanPlan sc, int s)
    {
        // a scan of DC values has some bits a block, all others up to some hundreds
        int chunkMcus = Math.Max(1, (ParallelChunkBlocks ?? (sc.Kind is 1 or 2 ? 64 : 16)) / sc.BlocksPerMcu), chunks = CeilDiv(sc.PerSegmentMcus, chunkMcus);
        return new JpegParallelScan
        {
            Scan = s, Kind = sc.Kind, Components = sc.Comps.Length, McusX = sc.McusX, Mcus = sc.TotalMcus, Interval = sc.PerSegmentMcus, Segments = sc.SegmentCount,
            ChunkMcus = chunkMcus, ChunksPerSegment = chunks, GroupsPerSegment = JpegBitPackerKernels.GroupsOf(chunks), Ss = sc.Ss, Se = sc.Se, Al = sc.Al,
            Coefs = (int)g.CoefOffset[sc.Comps[0]], Table = 2 + g.Table[sc.Comps[0]],
        };
    }

    /// <summary>One scan with many threads (see JpegParallelEncoderKernels). False, with nothing written to the file, when it has runs of blocks that are too long.</summary>
    private async Task<bool> EncodeParallelScanAsync(Plan g, JpegParallelScan p, ArrayView1D<byte, Stride1D.Dense> output)
    {
        var k = _parallelKernels;
        bool runs = JpegParallelEncoderKernels.HasRuns(p.Kind);
        if (runs) k.Classify(_coefs.View, _info.View, _meta.View, p);
        if (g.Optimized && p.Kind != 2)
        {
            _scanKernels.ClearHist(_hist.View);
            k.Count(_coefs.View, _meta.View, _info.View, _hist.View, p);
            _scanKernels.GenTables(_hist.View, _tabs.View);
        }
        k.Lengths(_coefs.View, _meta.View, _info.View, _tabs.View, _chunks.View, p);
        var (words, longRuns) = await PlaceChunksAsync(p.Segments, p.ChunksPerSegment, p.GroupsPerSegment);
        ParallelFacts.Scans++;
        if (runs && longRuns)
        {
            ParallelFacts.LongRuns++;
            return false;
        }
        if (!g.OneScan) _scanKernels.Place(output, _sos.View, _meta.View, _tabs.View, p.Scan);
        k.Emit(_coefs.View, _meta.View, _info.View, _tabs.View, _chunks.View, _chunkGroups.View, _words.View, p);
        PackWords(output, p.Segments, words);
        return true;
    }

    /// <summary>Where the codes of each chunk go. Returns how many 32-bit words the scan has, and whether its kernels gave up.</summary>
    private async Task<(int Words, bool LongRuns)> PlaceChunksAsync(int segments, int chunksPerSegment, int groupsPerSegment)
    {
        _packer.Group(_chunks.View, _chunkGroups.View, segments, chunksPerSegment);
        _packer.Segments(_chunkGroups.View, _segments.View, _meta.View, segments, groupsPerSegment);
        // the size of what follows is known now; nothing of the scan before is still running, so the buffers may grow
        var found = await _meta.View.SubView(JpegEncMeta.ScanWords, 2).CopyToHostAsync();      // ScanWords, LongRuns
        int blocks = CeilDiv(found[0], JpegBitPackerKernels.BlockWords);
        _words.Ensure(found[0]);
        _blocks.Ensure(blocks);
        _blockGroups.Ensure((long)JpegBitPackerKernels.GroupsOf(blocks) * JpegBitPackerKernels.GroupStride);
        return (found[0], found[1] != 0);
    }

    /// <summary>The words into the file.</summary>
    private void PackWords(ArrayView1D<byte, Stride1D.Dense> output, int segments, int words)
    {
        int blocks = CeilDiv(words, JpegBitPackerKernels.BlockWords);
        _packer.Pack(_words.View, _segments.View, _blocks.View, _blockGroups.View, output, _meta.View, segments, words, write: false);
        _packer.Group(_blocks.View, _blockGroups.View, 1, blocks);
        _packer.Total(_blockGroups.View, _meta.View, JpegBitPackerKernels.GroupsOf(blocks));
        _packer.Pack(_words.View, _segments.View, _blocks.View, _blockGroups.View, output, _meta.View, segments, words, write: true);
    }

    /// <summary>One scan of a lossless file: every sample at once (see JpegLosslessEncoderKernels).</summary>
    private async Task EncodeLosslessScanAsync(JpegLosslessScan p, ArrayView1D<byte, Stride1D.Dense> output)
    {
        var k = _losslessKernels;
        _scanKernels.ClearHist(_hist.View);
        k.Difference(_widePlanes.View, _coefs.View, _meta.View, p);
        k.Histogram(_coefs.View, _hist.View, p);
        _scanKernels.GenTables(_hist.View, _tabs.View);
        _scanKernels.Place(output, _sos.View, _meta.View, _tabs.View, p.Scan);
        k.Lengths(_coefs.View, _tabs.View, _chunks.View, p);
        int words = (await PlaceChunksAsync(p.Segments, p.ChunksPerSegment, p.GroupsPerSegment)).Words;
        k.Emit(_coefs.View, _tabs.View, _chunks.View, _chunkGroups.View, _words.View, p);
        PackWords(output, p.Segments, words);
    }

    // ------------------------------------------------------------------
    // Managed overload
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode managed pixels. Returns the JPEG file as a managed array (a terminal CPU sink; in a browser prefer
    /// the <see cref="TypedArray"/> overload).
    /// </summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, JpegEncodeOptions? options = null)
    {
        options ??= new JpegEncodeOptions();
        int most = GetMaxEncodedSize(width, height, options);
        long need = (long)width * height * BytesPerPixel(options);
        if (rgba.Length < need)
            throw new ArgumentException($"rgba must hold {need} bytes for {width}x{height}.", nameof(rgba));
        _stageIn.Ensure(need);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span.Slice(0, (int)need));
        _stageOut.Ensure(most);
        int length = await EncodeAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    // ------------------------------------------------------------------
    // TypedArray overload (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode pixels held in a JS typed array (browser accelerators only). The pixels go to the GPU with
    /// <c>CopyFromJS</c> and the file comes back as a JS <see cref="Uint8Array"/>; none of it enters the .NET heap.
    /// The caller disposes the result.
    /// </summary>
    /// <exception cref="NotSupportedException">The accelerator is not a browser accelerator.</exception>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, JpegEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(rgba);
        options ??= new JpegEncodeOptions();
        int most = GetMaxEncodedSize(width, height, options);
        long need = (long)width * height * BytesPerPixel(options);
        if (rgba.ByteLength < need)
            throw new ArgumentException($"rgba must hold {need} bytes for {width}x{height}.", nameof(rgba));
        _stageIn.Ensure(need);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        _stageOut.Ensure(most);
        int length = await EncodeAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, length);
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _kernels.Dispose();
        _scanKernels.Dispose();
        _hist.Dispose();
        _tabs.Dispose();
        _bitbuf.Dispose();
        _sos.Dispose();
        _meta.Dispose();
        _consts.Dispose();
        _planes.Dispose();
        _widePlanes.Dispose();
        _coefs.Dispose();
        _scratch.Dispose();
        _state.Dispose();
        _stats.Dispose();
        _info.Dispose();
        _chunks.Dispose();
        _chunkGroups.Dispose();
        _segments.Dispose();
        _blocks.Dispose();
        _blockGroups.Dispose();
        _words.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
    }
}

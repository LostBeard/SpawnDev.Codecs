// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// JPEG encoder, 100% accelerator-resident. The host is a pure coordinator: it builds the tiny header blob (SOI, JFIF, metadata,
// DQT, SOF, and for the plain kind of file DHT, DRI, SOS), uploads the per-call constants (quantization divisors, Huffman code
// tables, scan descriptions, some KB), dispatches the kernels, and reads back ONE scalar (the file length; one more for a lossless
// scan). Pixels, planes, coefficients and entropy-coded bytes never touch the host unless the caller asks for managed output.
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

    private readonly Accelerator _accelerator;
    private readonly JpegEncoderKernels _kernels;
    private readonly JpegScanEncoderKernels _scanKernels;
    private readonly JpegWideEncoderKernels _wideKernels;
    private readonly JpegArithmeticEncoderKernels _arithmeticKernels;
    private readonly JpegLosslessEncoderKernels _losslessKernels;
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
    private readonly StageBuffer<int> _chunks, _chunkGroups, _segments, _blocks, _blockGroups;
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
    private enum KernelSet { Plain = 1, Scans = 2, Wide = 4, Transform = 8, Arithmetic = 16, Lossless = 32 }

    private KernelSet _loaded;

    private static KernelSet KernelsOf(Plan g)
    {
        var need = g.Lossless ? KernelSet.Lossless : KernelSet.Plain;
        if (g.Wide) need |= g.Lossless ? KernelSet.Wide : KernelSet.Wide | KernelSet.Transform;
        if (!g.OneScan) need |= KernelSet.Scans;
        if (g.Arithmetic) need |= KernelSet.Arithmetic;
        return need;
    }

    /// <summary>Load kernels once, as one batch: one compiler-cache release for all of them (see KernelLoadBatch).</summary>
    private async Task EnsureKernelsAsync(KernelSet need)
    {
        if ((need & ~_loaded) == 0) return;
        var loads = new List<Func<Task>>();
        if (need.HasFlag(KernelSet.Plain)) loads.Add(_kernels.EnsureKernelsAsync);
        if (need.HasFlag(KernelSet.Scans)) loads.Add(_scanKernels.EnsureKernelsAsync);
        if (need.HasFlag(KernelSet.Wide)) loads.Add(() => _wideKernels.EnsureKernelsAsync(need.HasFlag(KernelSet.Transform)));
        if (need.HasFlag(KernelSet.Arithmetic)) loads.Add(_arithmeticKernels.EnsureKernelsAsync);
        if (need.HasFlag(KernelSet.Lossless)) loads.Add(_losslessKernels.EnsureKernelsAsync);
        await KernelLoadBatch.TogetherAsync(_accelerator, loads.ToArray());
        _loaded |= need;
    }

    /// <summary>
    /// Compile and load the kernels for 8-bit YCbCr and gray files (baseline, optimized, progressive), so the first encode does not wait for them. The loads start
    /// together (a browser builds their pipelines side by side) and yield to the browser's event loop before each compile.
    /// </summary>
    public Task WarmUpAsync() => EnsureKernelsAsync(KernelSet.Plain | KernelSet.Scans);

    /// <summary>Compile and load the kernels a picture with these options needs.</summary>
    public Task WarmUpAsync(JpegEncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        // (a restart interval of a lossless file goes with the picture's width)
        return EnsureKernelsAsync(KernelsOf(MakePlan(64, 64, options with { RestartInterval = 0 })));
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
        int maxSegments = g.Scans.Max(sc => sc.SegmentCount);
        long maxScratch = g.Scans.Max(sc => sc.SegmentCount > 1 ? (long)sc.SegmentCount * sc.Slot : 0);
        if (!g.Lossless)
        {
            _state.Ensure((long)maxSegments * JpegEncMeta.StateStride);
            if (maxScratch > 0) _scratch.Ensure(maxScratch);
        }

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

        if (g.OneScan) await EncodeOneScanAsync(g, output);
        else await EncodeScansAsync(g, output, maxSegments);
        await _accelerator.SynchronizeAsync();

        var status = await _meta.View.SubView(JpegEncMeta.TotalLen, 2).CopyToHostAsync();     // TotalLen, Error
        if (status[1] != 0)
            throw new InvalidOperationException($"JPEG encoder internal error {status[1]} (output slot overflow or invalid coefficient).");
        return status[0];
    }

    /// <summary>One sequential scan with the Annex K tables: header, tables and scan header are in place already.</summary>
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
    private async Task EncodeScansAsync(Plan g, ArrayView1D<byte, Stride1D.Dense> output, int maxSegments)
    {
        var blob = g.Scans.SelectMany(sc => sc.Sos).ToArray();
        DeviceTransfer.Upload(_sos.Ensure(blob.Length), blob);
        if (g.Arithmetic)
        {
            _stats.Ensure((long)Math.Min(maxSegments, JpegArithmeticEncoderKernels.SegmentsPerBatch) * JpegArithmeticEncoderKernels.StatsStride);
        }
        else if (g.Lossless)
        {
            _chunks.Ensure(g.Scans.Max(sc => (long)sc.Lossless.Segments * sc.Lossless.ChunksPerSegment));
            _chunkGroups.Ensure(g.Scans.Max(sc => (long)sc.Lossless.Segments * sc.Lossless.GroupsPerSegment * JpegLosslessEncoderKernels.GroupStride));
            _segments.Ensure((long)maxSegments * JpegLosslessEncoderKernels.SegmentStride);
        }
        else
        {
            _bitbuf.Ensure((long)maxSegments * 1024);
            if (!g.Optimized) _tabs.View.CopyFromCPU(BuildAnnexKTables());
        }

        for (int s = 0; s < g.Scans.Count; s++)
        {
            var sc = g.Scans[s];
            if (g.Lossless)
            {
                await EncodeLosslessScanAsync(sc, s, output);
                continue;
            }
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
        _scanKernels.Eoi(output, _meta.View);
    }

    /// <summary>One scan of a lossless file: every sample at once (see JpegLosslessEncoderKernels).</summary>
    private async Task EncodeLosslessScanAsync(ScanPlan sc, int s, ArrayView1D<byte, Stride1D.Dense> output)
    {
        var p = sc.Lossless;
        var k = _losslessKernels;
        _scanKernels.ClearHist(_hist.View);
        k.Difference(_widePlanes.View, _coefs.View, _meta.View, p);
        k.Histogram(_coefs.View, _hist.View, p);
        _scanKernels.GenTables(_hist.View, _tabs.View);
        _scanKernels.Place(output, _sos.View, _meta.View, _tabs.View, s);
        k.Lengths(_coefs.View, _tabs.View, _chunks.View, p);
        k.Group(_chunks.View, _chunkGroups.View, p.Segments, p.ChunksPerSegment);
        k.Segments(_chunkGroups.View, _segments.View, _meta.View, p);
        // the size of what follows is known now; nothing of the scan before is still running, so the buffers may grow
        int words = (await _meta.View.SubView(JpegEncMeta.ScanWords, 1).CopyToHostAsync())[0];
        int blocks = CeilDiv(words, JpegLosslessEncoderKernels.BlockWords), groups = JpegLosslessEncoderKernels.GroupsOf(blocks);
        _words.Ensure(words);
        _blocks.Ensure(blocks);
        _blockGroups.Ensure((long)groups * JpegLosslessEncoderKernels.GroupStride);
        k.Emit(_coefs.View, _tabs.View, _chunks.View, _chunkGroups.View, _segments.View, _words.View, p);
        k.Pack(_words.View, _segments.View, _blocks.View, _blockGroups.View, output, _meta.View, p.Segments, words, write: false);
        k.Group(_blocks.View, _blockGroups.View, 1, blocks);
        k.Total(_blockGroups.View, _meta.View, groups);
        k.Pack(_words.View, _segments.View, _blocks.View, _blockGroups.View, output, _meta.View, p.Segments, words, write: true);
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

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels, constant tables and frame pipeline shared by the full-syntax VP8 decoders: Vp8FullKeyframeDecoderGpu (one
// key frame at a time, e.g. the colour half of a lossy WebP) and Vp8DecoderGpu (a stream: inter frames, reference frames).
//
// Pipeline of one frame (host = pure coordinator: allocate, dispatch, read back the 128-int meta block once):
//   1. header         one thread: frame header -> meta block, entropy context, dequantizers, partition table
//   2. modes          one thread per launch, one macroblock row per launch: segment / skip / modes / motion vectors
//   3. tokens         one thread per launch, a chunk of a macroblock row per launch: DCT tokens -> raw coefficients
//   4. inter          (inter frames) one thread per pixel: motion-compensated prediction of every inter macroblock,
//                     then one thread per macroblock: their residual
//   5. intra          one thread per macroblock, one launch per wavefront diagonal: intra prediction + residual
//   6. loop filter    one thread per macroblock, one launch per wavefront diagonal
// Entropy decoding is sequential by nature (a single GPU thread, chunked so no launch runs long); the pixel stages are
// parallel. A key frame resets all inherited state, so the key-frame decoder runs the same pipeline with its own state.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>What a VP8 stream carries from frame to frame on the accelerator, plus the per-picture-size work buffers.</summary>
internal sealed class Vp8FullStreamState : IDisposable
{
    private readonly Accelerator _accelerator;
    public readonly MemoryBuffer1D<int, Stride1D.Dense> Meta;
    public readonly MemoryBuffer1D<int, Stride1D.Dense> Bd;
    public readonly MemoryBuffer1D<byte, Stride1D.Dense> Ctx;
    public readonly MemoryBuffer1D<int, Stride1D.Dense> Persist;
    public MemoryBuffer1D<byte, Stride1D.Dense>? Recs { get; private set; }
    public MemoryBuffer1D<int, Stride1D.Dense>? Mvs { get; private set; }
    public MemoryBuffer1D<short, Stride1D.Dense>? Coeffs { get; private set; }
    public MemoryBuffer1D<byte, Stride1D.Dense>? Above { get; private set; }
    public int MbCols { get; private set; }
    public int MbRows { get; private set; }

    public Vp8FullStreamState(Accelerator accelerator)
    {
        _accelerator = accelerator;
        Meta = accelerator.Allocate1D<int>(Vp8FullMeta.Size);
        Bd = accelerator.Allocate1D<int>(Vp8FullMeta.BdCount * Vp8FullMeta.BdStateInts);
        Ctx = accelerator.Allocate1D<byte>(2 * Vp8FullContext.Size);
        Persist = accelerator.Allocate1D<int>(Vp8FullPersist.Size);
        Ctx.View.MemSetToZero();
        Persist.View.MemSetToZero();
    }

    /// <summary>
    /// Size the macroblock buffers for a picture (called at the START of a frame: growing disposes the old buffers, which must
    /// not happen while kernels using them are queued). A new size starts from cleared mode info, as libvpx's reallocation.
    /// </summary>
    public void EnsureSize(int mbCols, int mbRows)
    {
        if (Recs != null && mbCols == MbCols && mbRows == MbRows) return;
        Recs?.Dispose(); Mvs?.Dispose(); Coeffs?.Dispose(); Above?.Dispose();
        long mbCount = (long)mbCols * mbRows;
        Recs = _accelerator.Allocate1D<byte>(mbCount * Vp8MbRecord.Size);
        Mvs = _accelerator.Allocate1D<int>(mbCount * Vp8MvRecord.Stride);
        Coeffs = _accelerator.Allocate1D<short>(mbCount * Vp8FullTokenKernel.CoeffsPerMb);
        Above = _accelerator.Allocate1D<byte>((long)mbCols * 9 + 9);   // above context + the left context of the token kernel
        Recs.View.MemSetToZero();
        Mvs.View.MemSetToZero();
        MbCols = mbCols;
        MbRows = mbRows;
    }

    public void Dispose()
    {
        Meta.Dispose(); Bd.Dispose(); Ctx.Dispose(); Persist.Dispose();
        Recs?.Dispose(); Mvs?.Dispose(); Coeffs?.Dispose(); Above?.Dispose();
    }
}

/// <summary>One frame to decode: where its bytes are, what its uncompressed header said, where its pixels go.</summary>
internal readonly record struct Vp8FullFrameJob(
    ArrayView1D<byte, Stride1D.Dense> Encoded, int EncodedLength, bool KeyFrame, int Version, int FirstPartitionSize,
    int Width, int Height);

/// <summary>The full-syntax VP8 kernels and constant tables on one accelerator.</summary>
internal sealed class Vp8FullKernels : IDisposable
{
    private readonly Accelerator _accelerator;

    // Loaded lazily (EnsureKernelsAsync): the constructor compiles nothing.
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>,
        ArrayView<int>> _header = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<int>, int> _modes = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<short>,
        ArrayView<byte>, ArrayView<byte>, int, int, int> _tokens = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        int, int, int, int> _inter = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<int>,
        int, int, int> _recon = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>,
        int, int> _loopFilter = null!;
    private Task? _kernelsLoad;

    public readonly Vp8StridedPlanePackKernel Crop;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _tables;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _itab;

    public Vp8FullKernels(Accelerator accelerator)
    {
        _accelerator = accelerator;
        Crop = new Vp8StridedPlanePackKernel(accelerator);
        _tables = accelerator.Allocate1D<byte>(Vp8FullTables.Total);
        _itab = accelerator.Allocate1D<int>(Vp8FullIntTables.Total);
        _tables.View.CopyFromCPU(Vp8FullTables.Build());
        _itab.View.CopyFromCPU(Vp8FullIntTables.Build());
    }

    /// <summary>Load every kernel once (awaited loads: each compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _header = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
                ArrayView<byte>, ArrayView<int>, ArrayView<int>>(Vp8FullHeaderKernel.HeaderKernel),
            async () => _modes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
                ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int>(Vp8FullModeKernel.ModeKernel),
            async () => _tokens = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
                ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<byte>, int, int, int>(Vp8FullTokenKernel.TokenKernel),
            async () => _inter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, int, int, int, int>(Vp8FullInterKernel.InterPredictKernel),
            async () => _recon = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
                ArrayView<short>, ArrayView<int>, int, int, int>(Vp8FullReconKernel.ReconKernel),
            async () => _loopFilter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
                ArrayView<int>, int, int>(Vp8FullLoopFilterKernel.LoopFilterKernel),
            Crop.EnsureKernelsAsync);
    }

    /// <summary>
    /// Decode one frame into the macroblock-aligned target planes <paramref name="yT"/> / <paramref name="uT"/> /
    /// <paramref name="vT"/> (mbCols*16 x mbRows*16 luma, half that chroma). An inter frame predicts from the frame buffers at
    /// <paramref name="lastBase"/> / <paramref name="goldenBase"/> / <paramref name="altBase"/> in <paramref name="frames"/>,
    /// and its target planes must be the frame at <paramref name="dstBase"/> there. Synchronizes once and returns the meta
    /// block (error, refresh / copy flags); the caller checks <see cref="Vp8FullMeta.Error"/>.
    /// </summary>
    public async Task<int[]> DecodeFrameAsync(
        Vp8FullStreamState st, Vp8FullFrameJob job,
        ArrayView1D<byte, Stride1D.Dense> yT, ArrayView1D<byte, Stride1D.Dense> uT, ArrayView1D<byte, Stride1D.Dense> vT,
        ArrayView1D<byte, Stride1D.Dense> frames = default, int dstBase = 0, int lastBase = 0, int goldenBase = 0, int altBase = 0)
    {
        await EnsureKernelsAsync();
        int mbCols = (job.Width + 15) / 16;
        int mbRows = (job.Height + 15) / 16;
        st.EnsureSize(mbCols, mbRows);
        long mbCount = (long)mbCols * mbRows;

        // Host-known metadata: the tiny blob the header kernel starts from.
        var hostMeta = new int[Vp8FullMeta.Size];
        hostMeta[Vp8FullMeta.Width] = job.Width;
        hostMeta[Vp8FullMeta.Height] = job.Height;
        hostMeta[Vp8FullMeta.MbCols] = mbCols;
        hostMeta[Vp8FullMeta.MbRows] = mbRows;
        hostMeta[Vp8FullMeta.FrameLength] = job.EncodedLength;
        hostMeta[Vp8FullMeta.FirstPartLen] = job.FirstPartitionSize;
        hostMeta[Vp8FullMeta.HeaderStart] = job.KeyFrame ? 10 : 3;
        hostMeta[Vp8FullMeta.KeyFrame] = job.KeyFrame ? 1 : 0;
        // libvpx vp8_setup_version: versions 1..3 use the bilinear filter, 3 full-pixel chroma; 0 and 4..7 the six-tap
        hostMeta[Vp8FullMeta.McFilter] = job.Version is >= 1 and <= 3 ? 1 : 0;
        hostMeta[Vp8FullMeta.FullPixel] = job.Version == 3 ? 1 : 0;
        st.Meta.View.CopyFromCPU(hostMeta);
        st.Bd.View.MemSetToZero();
        st.Coeffs!.View.MemSetToZero();
        st.Above!.View.MemSetToZero();

        ArrayView<byte> enc = job.Encoded;
        var meta = st.Meta.View;
        var recs = st.Recs!.View;
        var mvs = st.Mvs!.View;
        var ctx = st.Ctx.View;
        _header(1, enc, meta, st.Bd.View, ctx, _tables.View, _itab.View, st.Persist.View);
        // Every launch is bounded; the pacer keeps the GPU work in flight short (see LaunchPacer).
        var pacer = new LaunchPacer(_accelerator);
        for (int row = 0; row < mbRows; row++)
        {
            _modes(1, enc, meta, st.Bd.View, recs, _tables.View, ctx, mvs, row);
            await pacer.LaunchedAsync();
        }
        for (int row = 0; row < mbRows; row++)
            for (int col = 0; col < mbCols; col += Vp8FullTokenKernel.MbsPerLaunch)
            {
                _tokens(1, enc, meta, st.Bd.View, recs, ctx, st.Coeffs.View, st.Above.View, _tables.View, row, col, col + Vp8FullTokenKernel.MbsPerLaunch);
                await pacer.LaunchedAsync();
            }

        if (!job.KeyFrame)
        {
            long pixels = mbCount * 256 + 2 * mbCount * 64;
            _inter((int)pixels, frames, recs, mvs, meta, _itab.View, dstBase, lastBase, goldenBase, altBase);
            await pacer.LaunchedAsync();
            _recon((int)mbCount, yT, uT, vT, recs, st.Coeffs.View, meta, 0, 0, 1);
            await pacer.LaunchedAsync();
        }

        int diagonals = mbCols + Vp8FullMeta.WaveRowWeight * (mbRows - 1);
        for (int d = 0; d < diagonals; d++)
        {
            Vp8FullKeyframeDecoderGpu.GetWaveRows(d, mbCols, mbRows, out int rowLo, out int count);
            if (count <= 0) continue;                // a single-column picture has no macroblock on odd diagonals
            _recon(count, yT, uT, vT, recs, st.Coeffs.View, meta, d, rowLo, 0);
            await pacer.LaunchedAsync();
        }
        for (int d = 0; d < diagonals; d++)
        {
            Vp8FullKeyframeDecoderGpu.GetWaveRows(d, mbCols, mbRows, out int rowLo, out int count);
            if (count <= 0) continue;
            _loopFilter(count, yT, uT, vT, recs, meta, d, rowLo);
            await pacer.LaunchedAsync();
        }

        // Drain before anything is reused or freed: on the browser backends a dispatch that still references a freed buffer
        // reads freed memory.
        await _accelerator.SynchronizeAsync();
        return await meta.CopyToHostAsync();
    }

    public void Dispose()
    {
        Crop.Dispose();
        _tables.Dispose();
        _itab.Dispose();
    }
}

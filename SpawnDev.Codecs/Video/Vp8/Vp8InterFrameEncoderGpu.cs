// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP8 inter frame encoder (Plans/PLAN-Encoders-Full-Coverage.md, Step 3, V1), 100% GPU-resident: the host allocates,
// dispatches and reads back one length. It keeps the decoder's per-macroblock state (Vp8MbRecord / Vp8MvRecord) and the
// decoder's frame layout (Vp8FrameLayout), writes the bitstream from that state with the decoder's tables and near-vector
// rule, and makes its reconstruction with the decoder's own prediction kernel, so a decoder shows what the encoder holds.
//
//   V1a  EncodeRepeatFrameAsync: a frame that repeats its reference (every macroblock ZEROMV on LAST, no coefficients)
//   V1b  EncodeFrameAsync: motion search (Vp9MotionSearchKernels' pyramid on the macroblock grid, then half / quarter pixels
//        on the decoder's prediction)
//   V1c  the residual: the decoder's prediction, then the DCT / Walsh transform and quantizer of the key frame encoder
//        (ResidualKernel), the tokens, and the reconstruction by the decoder's own inter pass (Vp8FullReconKernel)
//   V2a  intra macroblocks in inter frames: after the inter macroblocks' reconstruction, wavefront diagonal by diagonal,
//        each macroblock's four 16x16 and four chroma modes are scored (D + lambda R of the quantized residual) against its
//        inter cost; the cheaper is kept (IntraKernel), the decoder's intra pass reconstructs the diagonal
//   V2b  B_PRED: the sixteen 4x4 sub-blocks, each in the best of the ten modes, reconstructed in order on the frame (the
//        decoder's BuildEdges / Predict4x4 / IdctAdd), against the best 16x16 mode
//   V2c  EncodeKeyFrameAsync: key frames from this encoder (every macroblock intra by the same search, the key frame syntax)
//   V3   the loop filter: each candidate level filters a copy of the reconstruction with the decoder's own filter
//        (Vp8FullLoopFilterKernel), the one closest to the source (squared error, luma and chroma) is signalled and
//        applied: the next frame predicts from the filtered picture, as the decoder's does
//
// Buffers: _frames holds two Vp8FrameLayout frames (the reference and the frame being made; they swap per frame), _source the
// macroblock-aligned source in the same layout.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>VP8 inter frames on the accelerator (see the file header). Internal while the encoder grows (V1 .. V5).</summary>
internal sealed class Vp8InterFrameEncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<int>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int> _frame;
    private readonly Action<Index1D, ArrayView<long>> _allIntra;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int> _loopFilter;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int> _rowSse;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _pick;
    /// <summary>The loop filter levels tried per frame (0: off).</summary>
    private static readonly int[] FilterLevels = { 0, 4, 8, 12, 16, 20, 28, 36, 48, 63 };
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, int, int, int> _residual;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<long>, ArrayView<int>,
        int, int, int, int, int> _intra;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<int>, int, int, int> _recon;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>> _zeroMv;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>,
        int, int, int, int> _refine;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _predict;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int> _downsample;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _fullPel;
    private readonly PlanePadKernel _pad;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _tables;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _itab, _outLen, _levels;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _recs, _scratch, _out, _frames, _source, _stage, _half, _quarter;
    private int _p1At;
    private MemoryBuffer1D<int, Stride1D.Dense>? _mvs, _fullMvs, _meta, _searchArgs;
    private MemoryBuffer1D<short, Stride1D.Dense>? _coeffs;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _trial;
    private MemoryBuffer1D<long, Stride1D.Dense>? _costs;
    private MemoryBuffer1D<int, Stride1D.Dense>? _q;
    private MemoryBuffer1D<int, Stride1D.Dense>? _lfMeta, _sums;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _ctxs;
    private int _metaQ = -1;   // the quantizer index whose dequantizers _meta holds
    private int _width, _height, _mbCols, _mbRows, _halfW, _halfH, _quarterW, _quarterH;
    private long _frameBytes;
    private int _refSlot;          // 0 or 1: which of the two frames in _frames is the reference
    private bool _hasReference;

    /// <summary>Intra macroblocks in inter frames (V2a; on by default).</summary>
    internal bool IntraMacroblocks = true;

    /// <summary>B_PRED among the intra choices (V2b; on by default). Read when the quantizer's factors are uploaded: set it before a frame of a new quantizer.</summary>
    internal bool BPredMacroblocks
    {
        get => _bPred;
        set { if (_bPred != value) { _bPred = value; _metaQ = -1; } }
    }
    private bool _bPred = true;

    /// <summary>The intra decision's lambda in inter frames as a divisor of the squared luma AC step (lambda = y1Ac^2 / IntraLambdaDivisor).</summary>
    internal int IntraLambdaDivisor = 16;

    /// <summary>
    /// Key frames' lambda divisor (every macroblock intra: lambda only picks the modes). Measured 2026-12-21 (CUDA, the V2c test):
    /// 16 cost 834x470 q70 striped 0.19 luma MAE against the DC-only key encoder for 40 % fewer bytes; 32 is fewer bytes AND less
    /// error everywhere (93179 B / MAE 5.55 vs 142296 / 5.89). Inter frames stay at 16: 32 there turns too many macroblocks intra
    /// (834x470: 350 intra, 9005 B vs 7449 inter only).
    /// </summary>
    internal int KeyLambdaDivisor = 32;
    private int _y1Ac;

    /// <summary>The intra macroblocks the last <see cref="EncodeFrameAsync"/> coded.</summary>
    public int LastIntraMacroblocks { get; private set; }

    /// <summary>The loop filter level the last <see cref="EncodeFrameAsync"/> chose (0: none).</summary>
    public int LastFilterLevel { get; private set; }

    /// <summary>An encoder on <paramref name="accelerator"/>.</summary>
    public Vp8InterFrameEncoderGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _frame = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>,
            ArrayView<byte>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int>(Vp8InterEncodeKernels.FrameKernel);
        _allIntra = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>>(Vp8InterEncodeKernels.AllIntraKernel);
        _loopFilter = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<int>, int, int>(Vp8FullLoopFilterKernel.LoopFilterKernel);
        _rowSse = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int>(
            Vp8InterEncodeKernels.RowSseKernel);
        _pick = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8InterEncodeKernels.PickLevelKernel);
        _levels = accelerator.Allocate1D(FilterLevels);
        _residual = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>,
            ArrayView<long>, ArrayView<int>, int, int, int>(Vp8InterEncodeKernels.ResidualKernel);
        _intra = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>,
            ArrayView<long>, ArrayView<int>, int, int, int, int, int>(Vp8InterEncodeKernels.IntraKernel);
        _recon = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<short>,
            ArrayView<int>, int, int, int>(Vp8FullReconKernel.ReconKernel);
        _zeroMv = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(Vp8InterEncodeKernels.ZeroMvKernel);
        _refine = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>,
            ArrayView<int>, int, int, int, int>(Vp8InterEncodeKernels.RefineKernel);
        _predict = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            int, int, int, int>(Vp8FullInterKernel.InterPredictKernel);
        _downsample = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int>(
            Vp9MotionSearchKernels.DownsampleKernel);
        _fullPel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<int>, ArrayView<int>>(Vp9MotionSearchKernels.FullPelKernel);
        _pad = new PlanePadKernel(accelerator);
        // the decoder's tables, then the block coder's constants (one buffer: FrameKernel stays at eight storage buffers)
        _tables = accelerator.Allocate1D(Vp8FullTables.Build().Concat(Vp8CoefBlockEncoderGpu.BuildConstsBuffer()).ToArray());
        _itab = accelerator.Allocate1D(Vp8FullIntTables.Build());
        _outLen = accelerator.Allocate1D<int>(1);
    }

    /// <summary>
    /// The largest inter frame this encoder writes for a <paramref name="width"/> x <paramref name="height"/> picture: the frame
    /// tag, the header (its 1056 coefficient update flags and the rest), every macroblock's mode info at its longest (two 11-bit
    /// vector components and the mode bits), the token partition.
    /// </summary>
    public static int GetMaxEncodedSize(int width, int height)
    {
        int mbs = ((width + 15) >> 4) * ((height + 15) >> 4);
        return 3 + FirstPartitionCapacity(mbs) + TokenCapacity(mbs);
    }

    private static int FirstPartitionCapacity(int mbs) => 1024 + mbs * 8;
    // a coded macroblock: 25 blocks of 16 tokens, the longest (DCT_CAT6) under 3 bytes each
    private static int TokenCapacity(int mbs) => 256 + mbs * 25 * 16 * 3;

    /// <summary>
    /// The reference for the next inter frame: the reconstruction of the key frame <paramref name="key"/> encoded last (before
    /// cropping), which is what a decoder holds after it.
    /// </summary>
    public void SetReference(Vp8KeyframeEncoderGpu key)
    {
        int workW = key.ReconWorkWidth, workH = key.ReconWorkHeight;
        if (workW <= 0) throw new InvalidOperationException("The key frame encoder has not encoded a frame.");
        if (_frames == null || workW != _mbCols * 16 || workH != _mbRows * 16)
            throw new InvalidOperationException("Call SetReference after Prepare: encode the inter frames at the key frame's size (EncodeFrameAsync prepares).");
        long refAt = _refSlot * _frameBytes;
        var f = _frames.View;
        _pad.Run(key.ReconYView, 0, workW, workW, workH, f.SubView(refAt, (long)workW * workH), workW, workH);
        _pad.Run(key.ReconUView, 0, workW / 2, workW / 2, workH / 2, f.SubView(refAt + Vp8FrameLayout.UOffset(_mbCols, _mbRows), (long)workW / 2 * (workH / 2)), workW / 2, workH / 2);
        _pad.Run(key.ReconVView, 0, workW / 2, workW / 2, workH / 2, f.SubView(refAt + Vp8FrameLayout.VOffset(_mbCols, _mbRows), (long)workW / 2 * (workH / 2)), workW / 2, workH / 2);
        _hasReference = true;
    }

    /// <summary>
    /// Readies the encoder for <paramref name="width"/> x <paramref name="height"/> frames (buffers kept while the size stays).
    /// Call before <see cref="SetReference"/>.
    /// </summary>
    public void Prepare(int width, int height)
    {
        if (width < 1 || height < 1 || width > 16383 || height > 16383) throw new ArgumentOutOfRangeException(nameof(width), "VP8 pictures are 1 .. 16383 pixels a side.");
        if (_recs != null && width == _width && height == _height) return;
        Release();
        _width = width; _height = height;
        _mbCols = (width + 15) >> 4; _mbRows = (height + 15) >> 4;
        int mbs = _mbCols * _mbRows, w = _mbCols * 16, h = _mbRows * 16;
        _frameBytes = Vp8FrameLayout.FrameBytes(_mbCols, _mbRows);
        _recs = _acc.Allocate1D<byte>((long)mbs * Vp8MbRecord.Size);
        _mvs = _acc.Allocate1D<int>((long)mbs * Vp8MvRecord.Stride);
        _fullMvs = _acc.Allocate1D<int>(mbs);
        // the frame's levels, then one macroblock of trial levels per thread of an intra diagonal (at most a row count of them)
        _coeffs = _acc.Allocate1D<short>((long)mbs * Vp8FullTokenKernel.CoeffsPerMb + (_mbRows + 1L) * Vp8InterEncodeKernels.IntraScratch);
        _costs = _acc.Allocate1D<long>(mbs);
        _q = _acc.Allocate1D<int>(Vp8InterEncodeKernels.QArg.Count);
        _trial = _acc.Allocate1D<byte>(_frameBytes);
        _sums = _acc.Allocate1D<int>((long)FilterLevels.Length * SseRows);
        _ctxs = _acc.Allocate1D<byte>((long)_mbCols * 9 + 9);
        _p1At = (FirstPartitionCapacity(mbs) + 255) & ~255;
        _scratch = _acc.Allocate1D<byte>((long)_p1At + TokenCapacity(mbs));
        _out = _acc.Allocate1D<byte>(GetMaxEncodedSize(width, height));
        _frames = _acc.Allocate1D<byte>(2 * _frameBytes);
        _frames.View.MemSetToZero();
        _source = _acc.Allocate1D<byte>(_frameBytes);
        _stage = _acc.Allocate1D<byte>((long)width * height + 2L * ((width + 1) >> 1) * ((height + 1) >> 1));
        _halfW = (w + 1) >> 1; _halfH = (h + 1) >> 1;
        _quarterW = (_halfW + 1) >> 1; _quarterH = (_halfH + 1) >> 1;
        _half = _acc.Allocate1D<byte>(2L * _halfW * _halfH);
        _quarter = _acc.Allocate1D<byte>(2L * _quarterW * _quarterH);
        // the prediction kernel's meta block: the macroblock grid, six-tap filter (version 0), no error
        var meta = new int[Vp8FullMeta.Size];
        meta[Vp8FullMeta.MbCols] = _mbCols; meta[Vp8FullMeta.MbRows] = _mbRows;
        _meta = _acc.Allocate1D(meta);
        _lfMeta = _acc.Allocate1D(meta);   // the trial filter's: inter frame, normal filter, sharpness 0, its level per candidate
        _metaQ = -1;
        _refSlot = 0;
        _hasReference = false;
    }

    /// <summary>
    /// An inter frame that shows its reference again (every macroblock ZEROMV on the last frame, no coefficients), for a
    /// <paramref name="width"/> x <paramref name="height"/> stream at quantizer index <paramref name="qIndex"/> (0 .. 127; it
    /// only sets the frame's quantizer: nothing is quantized).
    /// </summary>
    public async Task<byte[]> EncodeRepeatFrameAsync(int width, int height, int qIndex)
    {
        if (qIndex < 0 || qIndex > 127) throw new ArgumentOutOfRangeException(nameof(qIndex), "VP8 quantizer indices are 0 .. 127.");
        Prepare(width, height);
        _zeroMv(new Index1D(_mbCols * _mbRows), _recs!.View, _mvs!.View);
        // no loop filter: the decoder must show the reference as it is (filtering it again would change it)
        _meta!.View.SubView(Vp8FullMeta.FilterLevel, 1).CopyFromCPU(new[] { 0 });
        return await WriteFrameAsync(qIndex);
    }

    /// <summary>
    /// An inter frame of the host planes <paramref name="y"/>, <paramref name="u"/>, <paramref name="v"/> (tight, I420) predicted
    /// from the reference (<see cref="SetReference"/> or <see cref="EncodeKeyFrameAsync"/>, then each frame this encoder made). Its
    /// reconstruction becomes the next frame's reference.
    /// </summary>
    public async Task<byte[]> EncodeFrameAsync(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int qIndex)
    {
        CheckFrame(width, height, qIndex, inter: true);
        int length = await EncodeInterAsync(UploadSource(y, u, v, width, height), qIndex, _out!.View);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// <see cref="EncodeFrameAsync(ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, int, int, int)"/> of planes on the
    /// accelerator (tight I420: width x height luma, half-size chroma) into <paramref name="output"/> (at least
    /// <see cref="GetMaxEncodedSize"/> bytes); returns the frame's length. No picture data crosses to the host.
    /// </summary>
    public async Task<int> EncodeFrameAsync(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        CheckFrame(width, height, qIndex, inter: true);
        if (output.Length < GetMaxEncodedSize(width, height)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        return await EncodeInterAsync(PadSource(y, u, v, width, height), qIndex, output);
    }

    /// <summary>The checks of every entry point; prepares the buffers for the size.</summary>
    private void CheckFrame(int width, int height, int qIndex, bool inter)
    {
        if (qIndex < 0 || qIndex > 127) throw new ArgumentOutOfRangeException(nameof(qIndex), "VP8 quantizer indices are 0 .. 127.");
        Prepare(width, height);
        if (inter && !_hasReference) throw new InvalidOperationException("No reference: call SetReference with the key frame encoder, or EncodeKeyFrameAsync, first.");
    }

    /// <summary>The inter frame of the padded source <paramref name="src"/> into <paramref name="output"/>; its length.</summary>
    private async Task<int> EncodeInterAsync(ArrayView1D<byte, Stride1D.Dense> src, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        int w = _mbCols * 16, h = _mbRows * 16;

        // motion search: the pyramid of source and reference luma (each level: source, then reference), coarse to fine
        EnsureSearchArgs(qIndex);
        long refAt = _refSlot * _frameBytes;
        var refLuma = _frames!.View.SubView(refAt, (long)w * h);
        int half = _halfW * _halfH, quarter = _quarterW * _quarterH;
        _downsample(new Index1D(half), src, _half!.View, 0, w, w, h, 0, _halfW);
        _downsample(new Index1D(half), refLuma, _half.View, 0, w, w, h, half, _halfW);
        _downsample(new Index1D(quarter), _half.View, _quarter!.View, 0, _halfW, _halfW, _halfH, 0, _quarterW);
        _downsample(new Index1D(quarter), _half.View, _quarter.View, half, _halfW, _halfW, _halfH, quarter, _quarterW);
        _fullPel(new Index1D(_mbCols * _mbRows), _quarter.View, _half.View, src, refLuma, _searchArgs!.View, _fullMvs!.View);
        // half / quarter pixels on the decoder's prediction; the records (inter, LAST, skipped)
        int lengthCost = 1 + Vp8Quantizer.Y1Ac(qIndex) / 32;
        _refine(new Index1D(_mbCols * _mbRows), _frames.View, _itab.View, src, _fullMvs.View, _recs!.View, _mvs!.View, (int)refAt, _mbCols, _mbRows, lengthCost);

        // the decoder's prediction into the other frame (it becomes the reference), then the residual against it
        EnsureDequantizers(qIndex);
        SetKeyFrame(false);
        int curSlot = 1 - _refSlot;
        int curAt = (int)(curSlot * _frameBytes);
        _predict(new Index1D((int)(Vp8FrameLayout.LumaSize(_mbCols, _mbRows) + 2 * Vp8FrameLayout.ChromaSize(_mbCols, _mbRows))),
            _frames.View, _recs.View, _mvs.View, _meta!.View, _itab.View, curAt, (int)refAt, (int)refAt, (int)refAt);
        _residual(new Index1D(_mbCols * _mbRows), _frames.View, src, _coeffs!.View, _recs.View, _costs!.View, _q!.View, curAt, _mbCols, _mbRows);
        // the reconstruction: the decoder's own inter pass adds the dequantized residual to the prediction
        var cur = _frames.View.SubView(curAt, _frameBytes);
        long lumaBytes = Vp8FrameLayout.LumaSize(_mbCols, _mbRows), chromaBytes = Vp8FrameLayout.ChromaSize(_mbCols, _mbRows);
        long uAt = Vp8FrameLayout.UOffset(_mbCols, _mbRows), vAt = Vp8FrameLayout.VOffset(_mbCols, _mbRows);
        _recon(new Index1D(_mbCols * _mbRows), cur.SubView(0, lumaBytes), cur.SubView(uAt, chromaBytes), cur.SubView(vAt, chromaBytes),
            _recs.View, _coeffs.View, _meta.View, 0, 0, 1);
        if (IntraMacroblocks) IntraPasses(src, cur, curAt);
        return await FinishFrameAsync(src, cur, curSlot, qIndex, keyFrame: false, output);
    }

    /// <summary>
    /// A key frame of the host planes (tight, I420): every macroblock intra, each in its best 16x16 or B_PRED and chroma mode by
    /// rate-distortion on the decoder's own predictors (IntraKernel, every inter cost "infinite"), the loop filter, the key frame
    /// syntax (start code, size, kf mode trees with the sub-block mode contexts). Its reconstruction is the next inter frame's
    /// reference: no Vp8KeyframeEncoderGpu needed.
    /// </summary>
    public async Task<byte[]> EncodeKeyFrameAsync(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int qIndex)
    {
        CheckFrame(width, height, qIndex, inter: false);
        int length = await EncodeKeyAsync(UploadSource(y, u, v, width, height), qIndex, _out!.View);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// <see cref="EncodeKeyFrameAsync(ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, int, int, int)"/> of planes on
    /// the accelerator (tight I420) into <paramref name="output"/> (at least <see cref="GetMaxEncodedSize"/> bytes); returns its length.
    /// </summary>
    public async Task<int> EncodeKeyFrameAsync(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        CheckFrame(width, height, qIndex, inter: false);
        if (output.Length < GetMaxEncodedSize(width, height)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        return await EncodeKeyAsync(PadSource(y, u, v, width, height), qIndex, output);
    }

    /// <summary>The key frame of the padded source <paramref name="src"/> into <paramref name="output"/>; its length.</summary>
    private async Task<int> EncodeKeyAsync(ArrayView1D<byte, Stride1D.Dense> src, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        EnsureDequantizers(qIndex);
        SetKeyFrame(true);
        int curSlot = 1 - _refSlot;
        int curAt = (int)(curSlot * _frameBytes);
        var cur = _frames!.View.SubView(curAt, _frameBytes);
        _recs!.View.MemSetToZero();
        _mvs!.View.MemSetToZero();
        _allIntra(new Index1D(_mbCols * _mbRows), _costs!.View);
        IntraPasses(src, cur, curAt);
        int length = await FinishFrameAsync(src, cur, curSlot, qIndex, keyFrame: true, output);
        _hasReference = true;
        return length;
    }

    /// <summary>The host planes uploaded once each (a terminal host source) and padded to the macroblock grid in _source.</summary>
    private ArrayView1D<byte, Stride1D.Dense> UploadSource(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height)
    {
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        if (y.Length < width * height || u.Length < cw * ch || v.Length < cw * ch) throw new ArgumentException("A plane is too short.");
        int yLen = width * height, cLen = cw * ch;
        var stage = _stage!.View;
        DeviceTransfer.Upload(stage.SubView(0, yLen), y.Span.Slice(0, yLen));
        DeviceTransfer.Upload(stage.SubView(yLen, cLen), u.Span.Slice(0, cLen));
        DeviceTransfer.Upload(stage.SubView(yLen + cLen, cLen), v.Span.Slice(0, cLen));
        return PadSource(stage.SubView(0, yLen), stage.SubView(yLen, cLen), stage.SubView(yLen + cLen, cLen), width, height);
    }

    /// <summary>Tight I420 planes on the accelerator padded to the macroblock grid in _source (Vp8FrameLayout); returns it.</summary>
    private ArrayView1D<byte, Stride1D.Dense> PadSource(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height)
    {
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        if (y.Length < (long)width * height || u.Length < (long)cw * ch || v.Length < (long)cw * ch) throw new ArgumentException("A plane is too short.");
        int w = _mbCols * 16, h = _mbRows * 16;
        var src = _source!.View;
        _pad.Run(y, 0, width, width, height, src.SubView(0, (long)w * h), w, h);
        _pad.Run(u, 0, cw, cw, ch, src.SubView(Vp8FrameLayout.UOffset(_mbCols, _mbRows), (long)w / 2 * (h / 2)), w / 2, h / 2);
        _pad.Run(v, 0, cw, cw, ch, src.SubView(Vp8FrameLayout.VOffset(_mbCols, _mbRows), (long)w / 2 * (h / 2)), w / 2, h / 2);
        return src;
    }

    /// <summary>
    /// The intra macroblocks: diagonal by diagonal (each sees its left, above and above-right neighbours finished), IntraKernel's
    /// choice against the inter cost, then the decoder's intra pass on that diagonal.
    /// </summary>
    private void IntraPasses(ArrayView1D<byte, Stride1D.Dense> src, ArrayView1D<byte, Stride1D.Dense> cur, int curAt)
    {
        long lumaBytes = Vp8FrameLayout.LumaSize(_mbCols, _mbRows), chromaBytes = Vp8FrameLayout.ChromaSize(_mbCols, _mbRows);
        long uAt = Vp8FrameLayout.UOffset(_mbCols, _mbRows), vAt = Vp8FrameLayout.VOffset(_mbCols, _mbRows);
        int diagonals = _mbCols + Vp8FullMeta.WaveRowWeight * (_mbRows - 1);
        for (int d = 0; d < diagonals; d++)
        {
            Vp8FullKeyframeDecoderGpu.GetWaveRows(d, _mbCols, _mbRows, out int rowLo, out int count);
            if (count <= 0) continue;
            _intra(new Index1D(count), _frames!.View, src, _coeffs!.View, _recs!.View, _mvs!.View, _costs!.View, _q!.View, curAt, _mbCols, _mbRows, d, rowLo);
            _recon(new Index1D(count), cur.SubView(0, lumaBytes), cur.SubView(uAt, chromaBytes), cur.SubView(vAt, chromaBytes),
                _recs.View, _coeffs.View, _meta!.View, d, rowLo, 0);
        }
    }

    /// <summary>The loop filter search and application, the bitstream, the frame's diagnostics; the frame becomes the reference.</summary>
    private async Task<int> FinishFrameAsync(ArrayView1D<byte, Stride1D.Dense> src, ArrayView1D<byte, Stride1D.Dense> cur, int curSlot, int qIndex, bool keyFrame,
        ArrayView1D<byte, Stride1D.Dense> output)
    {
        // every candidate level on a copy, the closest to the source chosen (into _meta), then applied
        var trial = _trial!.View;
        for (int c = 0; c < FilterLevels.Length; c++)
        {
            cur.CopyTo(trial);
            _lfMeta!.View.SubView(Vp8FullMeta.FilterLevel, 1).CopyFromCPU(new[] { FilterLevels[c] });
            Filter(trial, _lfMeta.View);
            _rowSse(new Index1D(SseRows), trial, src, _sums!.View, 0, c * SseRows, _mbCols, _mbRows, _width, _height);
        }
        _pick(new Index1D(1), _sums!.View, _levels.View, _meta!.View, FilterLevels.Length, SseRows);
        Filter(cur, _meta.View);
        int packet = await WriteFrameIntoAsync(qIndex, keyFrame, output);
        var levelAndIntra = await _meta.View.CopyToHostAsync();
        LastFilterLevel = levelAndIntra[Vp8FullMeta.FilterLevel];
        LastIntraMacroblocks = levelAndIntra[Vp8InterEncodeKernels.MetaIntraCount];
        _refSlot = curSlot;
        return packet;
    }

    /// <summary>The frame type: the loop filter's thresholds (both meta blocks) and the intra decision's lambda depend on it.</summary>
    private void SetKeyFrame(bool key)
    {
        var v = new[] { key ? 1 : 0 };
        _meta!.View.SubView(Vp8FullMeta.KeyFrame, 1).CopyFromCPU(v);
        _lfMeta!.View.SubView(Vp8FullMeta.KeyFrame, 1).CopyFromCPU(v);
        _q!.View.SubView(Vp8InterEncodeKernels.QArg.Lambda, 1).CopyFromCPU(new[] { Math.Max(1, _y1Ac * _y1Ac / (key ? KeyLambdaDivisor : IntraLambdaDivisor)) });
    }

    /// <summary>The last frame's reconstruction (the reference now), cropped to the picture: Y, U, V tightly packed (diagnostics / tests).</summary>
    public async Task<byte[]> ReadReconAsync()
    {
        if (_frames == null) throw new InvalidOperationException("No frame has been encoded.");
        var all = await _frames.View.SubView(_refSlot * _frameBytes, _frameBytes).CopyToHostAsync();
        int w = _mbCols * 16, cwAligned = _mbCols * 8;
        int cw = (_width + 1) >> 1, ch = (_height + 1) >> 1;
        var outp = new byte[_width * _height + 2 * cw * ch];
        for (int r = 0; r < _height; r++) Array.Copy(all, r * w, outp, r * _width, _width);
        long uAt = Vp8FrameLayout.UOffset(_mbCols, _mbRows), vAt = Vp8FrameLayout.VOffset(_mbCols, _mbRows);
        for (int r = 0; r < ch; r++)
        {
            Array.Copy(all, uAt + r * cwAligned, outp, _width * _height + r * cw, cw);
            Array.Copy(all, vAt + r * cwAligned, outp, _width * _height + cw * ch + r * cw, cw);
        }
        return outp;
    }

    /// <summary>The motion search's arguments (Vp9MArg: its mode-info units are 8x8 blocks; the macroblock-aligned picture).</summary>
    private void EnsureSearchArgs(int qIndex)
    {
        int w = _mbCols * 16, h = _mbRows * 16;
        var a = new int[Vp9MArg.Count];
        a[Vp9RArg.MiCols] = w >> 3; a[Vp9RArg.MiRows] = h >> 3;
        a[Vp9MArg.Width] = w; a[Vp9MArg.Height] = h; a[Vp9MArg.Stride] = w;
        a[Vp9MArg.HalfW] = _halfW; a[Vp9MArg.HalfH] = _halfH; a[Vp9MArg.QuarterW] = _quarterW; a[Vp9MArg.QuarterH] = _quarterH;
        a[Vp9MArg.LengthCost] = 1 + Vp8Quantizer.Y1Ac(qIndex) / 32;   // as the VP9 encoder: a bit is worth about one step
        _searchArgs?.Dispose();
        _searchArgs = _acc.Allocate1D(a);
    }

    /// <summary>The rows RowSseKernel scores: the picture's luma rows, then its U and V rows.</summary>
    private int SseRows => _height + 2 * ((_height + 1) >> 1);

    /// <summary>The decoder's loop filter on the Vp8FrameLayout frame <paramref name="frame"/> at the level in <paramref name="meta"/> (0: nothing), diagonal by diagonal.</summary>
    private void Filter(ArrayView1D<byte, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> meta)
    {
        long lumaBytes = Vp8FrameLayout.LumaSize(_mbCols, _mbRows), chromaBytes = Vp8FrameLayout.ChromaSize(_mbCols, _mbRows);
        var y = frame.SubView(0, lumaBytes);
        var u = frame.SubView(Vp8FrameLayout.UOffset(_mbCols, _mbRows), chromaBytes);
        var v = frame.SubView(Vp8FrameLayout.VOffset(_mbCols, _mbRows), chromaBytes);
        int diagonals = _mbCols + Vp8FullMeta.WaveRowWeight * (_mbRows - 1);
        for (int d = 0; d < diagonals; d++)
        {
            Vp8FullKeyframeDecoderGpu.GetWaveRows(d, _mbCols, _mbRows, out int rowLo, out int count);
            if (count <= 0) continue;   // a single-column picture has no macroblock on odd diagonals
            _loopFilter(new Index1D(count), y, u, v, _recs!.View, meta, d, rowLo);
        }
    }

    /// <summary>The decoder's dequantizers of <paramref name="qIndex"/> (segment 0) in the meta block its reconstruction reads.</summary>
    private void EnsureDequantizers(int qIndex)
    {
        if (_metaQ == qIndex) return;
        var meta = new int[Vp8FullMeta.Size];
        meta[Vp8FullMeta.MbCols] = _mbCols; meta[Vp8FullMeta.MbRows] = _mbRows;
        meta[Vp8InterEncodeKernels.MetaWidth] = _width; meta[Vp8InterEncodeKernels.MetaHeight] = _height;
        int d = Vp8FullMeta.Dequant;
        meta[d + 0] = Vp8Quantizer.Y1Dc(qIndex); meta[d + 1] = Vp8Quantizer.Y1Ac(qIndex);
        meta[d + 2] = Vp8Quantizer.Y2Dc(qIndex); meta[d + 3] = Vp8Quantizer.Y2Ac(qIndex);
        meta[d + 4] = Vp8Quantizer.UvDc(qIndex); meta[d + 5] = Vp8Quantizer.UvAc(qIndex);
        _meta!.View.CopyFromCPU(meta);
        _lfMeta!.View.CopyFromCPU(meta);
        int y1Ac = Vp8Quantizer.Y1Ac(qIndex);
        var q = new int[Vp8InterEncodeKernels.QArg.Count];
        q[Vp8InterEncodeKernels.QArg.Y1Ac] = y1Ac; q[Vp8InterEncodeKernels.QArg.Y2Dc] = Vp8Quantizer.Y2Dc(qIndex);
        q[Vp8InterEncodeKernels.QArg.Y2Ac] = Vp8Quantizer.Y2Ac(qIndex); q[Vp8InterEncodeKernels.QArg.UvDc] = Vp8Quantizer.UvDc(qIndex);
        q[Vp8InterEncodeKernels.QArg.UvAc] = Vp8Quantizer.UvAc(qIndex);
        q[Vp8InterEncodeKernels.QArg.Y1Dc] = Vp8Quantizer.Y1Dc(qIndex);
        q[Vp8InterEncodeKernels.QArg.BPred] = BPredMacroblocks ? 1 : 0;
        q[Vp8InterEncodeKernels.QArg.Lambda] = Math.Max(1, y1Ac * y1Ac / IntraLambdaDivisor);   // SetKeyFrame sets it per frame type
        _y1Ac = y1Ac;
        _q!.View.CopyFromCPU(q);
        _metaQ = qIndex;
    }

    /// <summary>The frame of the records in _recs / _mvs, read back as the packet.</summary>
    private async Task<byte[]> WriteFrameAsync(int qIndex, bool keyFrame = false)
    {
        int length = await WriteFrameIntoAsync(qIndex, keyFrame, _out!.View);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>The frame of the records in _recs / _mvs into <paramref name="output"/>; its length (the one scalar read back).</summary>
    private async Task<int> WriteFrameIntoAsync(int qIndex, bool keyFrame, ArrayView1D<byte, Stride1D.Dense> output)
    {
        // the flags' probabilities: in the kernel (is_inter_mb, LAST) or counted by it (mb_skip_coeff)
        _frame(new Index1D(1), _tables.View, _recs!.View, _mvs!.View, _scratch!.View, output, _outLen.View,
            _coeffs!.View, _ctxs!.View, _meta!.View, _mbCols, _mbRows, qIndex, _p1At, keyFrame ? 1 : 0);
        return (await _outLen.CopyToHostAsync())[0];
    }

    private void Release()
    {
        _recs?.Dispose(); _mvs?.Dispose(); _fullMvs?.Dispose(); _scratch?.Dispose(); _out?.Dispose();
        _coeffs?.Dispose(); _ctxs?.Dispose(); _trial?.Dispose(); _lfMeta?.Dispose(); _sums?.Dispose(); _costs?.Dispose(); _q?.Dispose();
        _coeffs = null; _ctxs = null; _trial = null; _lfMeta = null; _sums = null; _costs = null; _q = null;
        _frames?.Dispose(); _source?.Dispose(); _stage?.Dispose(); _half?.Dispose(); _quarter?.Dispose(); _meta?.Dispose(); _searchArgs?.Dispose();
        _recs = _scratch = _out = _frames = _source = _stage = _half = _quarter = null;
        _mvs = _fullMvs = _meta = _searchArgs = null;
    }

    /// <summary>Frees the accelerator buffers.</summary>
    public void Dispose()
    {
        Release();
        _pad.Dispose();
        _tables.Dispose();
        _itab.Dispose();
        _levels.Dispose();
        _outLen.Dispose();
    }
}

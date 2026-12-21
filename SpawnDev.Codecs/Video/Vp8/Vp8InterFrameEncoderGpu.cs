// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP8 inter frame encoder (Plans/PLAN-Encoders-Full-Coverage.md, Step 3, V1), 100% GPU-resident: the host allocates,
// dispatches and reads back one length. It keeps the decoder's per-macroblock state (Vp8MbRecord / Vp8MvRecord) and the
// decoder's frame layout (Vp8FrameLayout), writes the bitstream from that state with the decoder's tables and near-vector
// rule, and makes its reconstruction with the decoder's own prediction kernel, so a decoder shows what the encoder holds.
//
//   V1a  EncodeRepeatFrameAsync: a frame that repeats its reference (every macroblock ZEROMV on LAST, no coefficients)
//   V1b  EncodeFrameAsync: motion search (Vp9MotionSearchKernels' pyramid on the macroblock grid, then half / quarter pixels
//        on the decoder's prediction), every macroblock skipped (no residual yet): the picture is the prediction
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
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<int>, int, int, int, int, int, int, int> _frame;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>> _zeroMv;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>,
        int, int, int, int> _refine;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _predict;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int> _downsample;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _fullPel;
    private readonly PlanePadKernel _pad;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _tables;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _itab, _outLen;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _recs, _p0, _p1, _out, _frames, _source, _stage, _half, _quarter;
    private MemoryBuffer1D<int, Stride1D.Dense>? _mvs, _fullMvs, _meta, _searchArgs;
    private int _width, _height, _mbCols, _mbRows, _halfW, _halfH, _quarterW, _quarterH;
    private long _frameBytes;
    private int _refSlot;          // 0 or 1: which of the two frames in _frames is the reference
    private bool _hasReference;

    /// <summary>An encoder on <paramref name="accelerator"/>.</summary>
    public Vp8InterFrameEncoderGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _frame = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int, int>(Vp8InterEncodeKernels.FrameKernel);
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
        _tables = accelerator.Allocate1D(Vp8FullTables.Build());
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
    private static int TokenCapacity(int mbs) => 64;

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
        _p0 = _acc.Allocate1D<byte>(FirstPartitionCapacity(mbs));
        _p1 = _acc.Allocate1D<byte>(TokenCapacity(mbs));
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
        return await WriteFrameAsync(qIndex);
    }

    /// <summary>
    /// An inter frame of the host planes <paramref name="y"/>, <paramref name="u"/>, <paramref name="v"/> (tight, I420) predicted
    /// from the reference (<see cref="SetReference"/>, then each frame this encoder made): the motion vectors, every macroblock
    /// skipped. Its reconstruction (the prediction) becomes the next frame's reference.
    /// </summary>
    public async Task<byte[]> EncodeFrameAsync(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int qIndex)
    {
        if (qIndex < 0 || qIndex > 127) throw new ArgumentOutOfRangeException(nameof(qIndex), "VP8 quantizer indices are 0 .. 127.");
        Prepare(width, height);
        if (!_hasReference) throw new InvalidOperationException("No reference: call SetReference with the key frame encoder first.");
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        if (y.Length < width * height || u.Length < cw * ch || v.Length < cw * ch) throw new ArgumentException("A plane is too short.");
        // one staged upload per plane (a terminal host source), then padded to the macroblock grid on the accelerator
        int yLen = width * height, cLen = cw * ch;
        var stage = _stage!.View;
        DeviceTransfer.Upload(stage.SubView(0, yLen), y.Span.Slice(0, yLen));
        DeviceTransfer.Upload(stage.SubView(yLen, cLen), u.Span.Slice(0, cLen));
        DeviceTransfer.Upload(stage.SubView(yLen + cLen, cLen), v.Span.Slice(0, cLen));
        int w = _mbCols * 16, h = _mbRows * 16;
        var src = _source!.View;
        _pad.Run(stage, 0, width, width, height, src.SubView(0, (long)w * h), w, h);
        _pad.Run(stage, yLen, cw, cw, ch, src.SubView(Vp8FrameLayout.UOffset(_mbCols, _mbRows), (long)w / 2 * (h / 2)), w / 2, h / 2);
        _pad.Run(stage, yLen + cLen, cw, cw, ch, src.SubView(Vp8FrameLayout.VOffset(_mbCols, _mbRows), (long)w / 2 * (h / 2)), w / 2, h / 2);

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

        byte[] packet = await WriteFrameAsync(qIndex);
        // the reconstruction: the decoder's prediction into the other frame, which becomes the reference
        int curSlot = 1 - _refSlot;
        _predict(new Index1D((int)(Vp8FrameLayout.LumaSize(_mbCols, _mbRows) + 2 * Vp8FrameLayout.ChromaSize(_mbCols, _mbRows))),
            _frames.View, _recs.View, _mvs.View, _meta!.View, _itab.View, (int)(curSlot * _frameBytes), (int)refAt, (int)refAt, (int)refAt);
        _refSlot = curSlot;
        return packet;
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

    /// <summary>The frame of the records in _recs / _mvs, read back as the packet.</summary>
    private async Task<byte[]> WriteFrameAsync(int qIndex)
    {
        // probabilities of the flags: mb_skip_coeff is always 1, is_inter_mb 1, the reference LAST
        _frame(new Index1D(1), _tables.View, _recs!.View, _mvs!.View, _p0!.View, _p1!.View, _out!.View, _outLen.View,
            _mbCols, _mbRows, qIndex, 1, 1, 255, 128);
        int length = (await _outLen.CopyToHostAsync())[0];
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    private void Release()
    {
        _recs?.Dispose(); _mvs?.Dispose(); _fullMvs?.Dispose(); _p0?.Dispose(); _p1?.Dispose(); _out?.Dispose();
        _frames?.Dispose(); _source?.Dispose(); _stage?.Dispose(); _half?.Dispose(); _quarter?.Dispose(); _meta?.Dispose(); _searchArgs?.Dispose();
        _recs = _p0 = _p1 = _out = _frames = _source = _stage = _half = _quarter = null;
        _mvs = _fullMvs = _meta = _searchArgs = null;
    }

    /// <summary>Frees the accelerator buffers.</summary>
    public void Dispose()
    {
        Release();
        _pad.Dispose();
        _tables.Dispose();
        _itab.Dispose();
        _outLen.Dispose();
    }
}

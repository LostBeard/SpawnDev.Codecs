// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP8 inter frame encoder (Plans/PLAN-Encoders-Full-Coverage.md, Step 3, V1), 100% GPU-resident: the host allocates,
// dispatches and reads back one length. It keeps the decoder's per-macroblock state (Vp8MbRecord / Vp8MvRecord) and writes the
// bitstream from it with the decoder's tables and near-vector rule (Vp8InterEncodeKernels).
//
// V1a (this file so far): a frame that repeats its reference (every macroblock ZEROMV on LAST, no coefficients).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>VP8 inter frames on the accelerator (see the file header). Internal while the encoder grows (V1 .. V5).</summary>
internal sealed class Vp8InterFrameEncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<int>, int, int, int, int, int, int, int> _frame;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>> _zeroMv;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _tables;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _outLen;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _recs, _p0, _p1, _out;
    private MemoryBuffer1D<int, Stride1D.Dense>? _mvs;
    private int _mbCols, _mbRows;

    /// <summary>An encoder on <paramref name="accelerator"/>.</summary>
    public Vp8InterFrameEncoderGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        _frame = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int, int>(Vp8InterEncodeKernels.FrameKernel);
        _zeroMv = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(Vp8InterEncodeKernels.ZeroMvKernel);
        _tables = accelerator.Allocate1D(Vp8FullTables.Build());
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
    /// An inter frame that shows its reference again (every macroblock ZEROMV on the last frame, no coefficients), for a
    /// <paramref name="width"/> x <paramref name="height"/> stream at quantizer index <paramref name="qIndex"/> (0 .. 127; it
    /// only sets the frame's quantizer: nothing is quantized).
    /// </summary>
    public async Task<byte[]> EncodeRepeatFrameAsync(int width, int height, int qIndex)
    {
        if (width < 1 || height < 1 || width > 16383 || height > 16383) throw new ArgumentOutOfRangeException(nameof(width), "VP8 pictures are 1 .. 16383 pixels a side.");
        if (qIndex < 0 || qIndex > 127) throw new ArgumentOutOfRangeException(nameof(qIndex), "VP8 quantizer indices are 0 .. 127.");
        Prepare(width, height);
        int mbs = _mbCols * _mbRows;
        _zeroMv(new Index1D(mbs), _recs!.View, _mvs!.View);
        // probabilities of the flags as this frame has them: mb_skip_coeff is always 1, is_inter_mb 1, the reference LAST
        _frame(new Index1D(1), _tables.View, _recs.View, _mvs.View, _p0!.View, _p1!.View, _out!.View, _outLen.View,
            _mbCols, _mbRows, qIndex, 1, 1, 255, 128);
        int length = (await _outLen.CopyToHostAsync())[0];
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>The buffers for a picture of this size (kept while the size stays).</summary>
    private void Prepare(int width, int height)
    {
        int mbCols = (width + 15) >> 4, mbRows = (height + 15) >> 4;
        if (_recs != null && mbCols == _mbCols && mbRows == _mbRows) return;
        Release();
        _mbCols = mbCols; _mbRows = mbRows;
        int mbs = mbCols * mbRows;
        _recs = _acc.Allocate1D<byte>((long)mbs * Vp8MbRecord.Size);
        _mvs = _acc.Allocate1D<int>((long)mbs * Vp8MvRecord.Stride);
        _p0 = _acc.Allocate1D<byte>(FirstPartitionCapacity(mbs));
        _p1 = _acc.Allocate1D<byte>(TokenCapacity(mbs));
        _out = _acc.Allocate1D<byte>(GetMaxEncodedSize(width, height));
    }

    private void Release()
    {
        _recs?.Dispose(); _mvs?.Dispose(); _p0?.Dispose(); _p1?.Dispose(); _out?.Dispose();
        _recs = _p0 = _p1 = _out = null;
        _mvs = null;
    }

    /// <summary>Frees the accelerator buffers.</summary>
    public void Dispose()
    {
        Release();
        _tables.Dispose();
        _outLen.Dispose();
    }
}

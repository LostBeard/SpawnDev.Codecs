// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder, super-resolution (AV1 spec 5.9.8, 7.16): a picture is coded with 8/9 to 8/16 of its width, and what it decodes to is made as wide as the picture again, by a filter that every
// decoder has. Fewer blocks for the same picture: at low bitrates better than coarser quantizers.
//
//   source, as wide as the picture --shrink--> what is coded --deblocking, CDEF--> upscale --loop restoration--> the reconstruction, as wide as the picture: shown, and the reference
//
// The references of a frame that is coded narrower are wider than it is (Av1SizedReferencesGpu).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The buffers and kernels of an encoder whose pictures are coded narrower than they are.</summary>
internal sealed class Av1SuperResolutionGpu : IDisposable
{
    /// <summary>The coded width is <see cref="Eighths"/>/n of the picture's: n is this for all of it, up to <see cref="Most"/> for half.</summary>
    public const int Eighths = 8, Most = 16;

    /// <summary>What <paramref name="denominator"/> makes of a picture's width (or, for a frame that is coded smaller in both directions, of its height too); 0: nothing.</summary>
    public static int CodedWidth(int width, int denominator) => denominator == 0 ? width : (width * Eighths + denominator / 2) / denominator;

    private readonly Accelerator _acc;
    private readonly Av1FrameSeqEncodeParams _coded;
    private readonly int _unitsAt, _unitInts;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _constants, _source, _frame;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>? _upscale;

    /// <summary>The layout of the wide planes; blocks and tiles are those of the coded frame.</summary>
    public readonly Av1FrameSeqEncodeParams P;

    /// <summary>The picture (Y, U, V, tightly packed), as wide as it is.</summary>
    public ArrayView1D<int, Stride1D.Dense> Source => _source.View;

    /// <summary>The last frame's reconstruction, as wide as the picture.</summary>
    public ArrayView1D<int, Stride1D.Dense> Frame => _frame.View;

    /// <summary>The frame's meta for the wide planes, with their restoration units behind it.</summary>
    public ArrayView1D<int, Stride1D.Dense> Constants => _constants.View;

    /// <summary>
    /// The buffers for a frame of <paramref name="coded"/>'s size that is shown <paramref name="wide"/> (<see cref="Av1SizedReferencesGpu.Layout"/>).
    /// <paramref name="constants"/>: the encoder's, with the restoration units of the wide planes from <paramref name="unitsAt"/> to <paramref name="unitsEnd"/>.
    /// </summary>
    public Av1SuperResolutionGpu(Accelerator accelerator, Av1FrameSeqEncodeParams coded, Av1FrameSeqEncodeParams wide, int[] constants, int unitsAt, int unitsEnd)
    {
        (_acc, _coded, P) = (accelerator, coded, wide);
        (_unitsAt, _unitInts) = (unitsAt, unitsEnd - unitsAt);

        // the frame's meta, then the units
        int[] all = constants.AsSpan(Av1InterEncodeKernels.MetaAt, Av1FrameMeta.Size).ToArray().Concat(constants[unitsAt..unitsEnd]).ToArray();
        for (int plane = 0; plane < 3; plane++)
        {
            all[Av1FrameMeta.PlaneAt + plane] = plane == 0 ? 0 : plane == 1 ? P.ReconUOff : P.ReconVOff;
            all[Av1FrameMeta.PlaneStride + plane] = P.ReconWidth >> Av1InterEncodeKernels.SsX(P, plane);
            all[Av1FrameMeta.LrUnitsAt + plane] += Av1FrameMeta.Size - unitsAt;
        }
        _constants = _acc.Allocate1D(all);
        _source = _acc.Allocate1D<int>(P.VPlaneOff + P.ChromaWidth * P.ChromaHeight);
        _frame = _acc.Allocate1D<int>(Av1SizedReferencesGpu.Ints(P));
    }

    /// <summary>Loads the kernel.</summary>
    public async Task LoadAsync()
        => _upscale ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(UpscaleKernel);

    /// <summary>A decoder's upscaling of <paramref name="narrow"/>, the coded frame's reconstruction, to <see cref="Frame"/>. <paramref name="tables"/>: Av1Tables.</summary>
    public void Upscale(ArrayView1D<int, Stride1D.Dense> narrow, ArrayView1D<int, Stride1D.Dense> tables)
    {
        for (int plane = 0; plane < 3; plane++)
            _upscale!(new Index1D(plane == 0 ? P.Width * P.Height : P.ChromaWidth * P.ChromaHeight), _frame.View, narrow, _constants.View, tables,
                plane == 0 ? 0 : plane == 1 ? _coded.ReconUOff : _coded.ReconVOff, _coded.ReconWidth >> Av1InterEncodeKernels.SsX(P, plane), plane);
    }

    /// <summary>The filters of the restoration units that <see cref="Constants"/> has now, to <paramref name="constants"/>, where the symbols are coded from.</summary>
    public void TakeUnits(ArrayView1D<int, Stride1D.Dense> constants)
    {
        constants.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.LrType, 3).CopyFrom(_constants.View.SubView(Av1FrameMeta.LrType, 3));
        constants.SubView(_unitsAt, _unitInts).CopyFrom(_constants.View.SubView(Av1FrameMeta.Size, _unitInts));
    }

    /// <summary>Thread = a sample of a wide plane (<see cref="Av1Superres.UpscaleKernel"/>, with planes that are laid out apart).</summary>
    public static void UpscaleKernel(Index1D i, ArrayView<int> to, ArrayView<int> from, ArrayView<int> st, ArrayView<int> tab, int fromAt, int fromStride, int plane)
    {
        int width = (st[Av1FrameMeta.UpscaledWidth] + (plane > 0 ? st[Av1FrameMeta.SsX] : 0)) >> (plane > 0 ? st[Av1FrameMeta.SsX] : 0);
        int y = i / width, x = i - y * width;
        to[st[Av1FrameMeta.PlaneAt + plane] + y * st[Av1FrameMeta.PlaneStride + plane] + x] = Av1Superres.Sample(from, fromAt + y * fromStride, st, tab, plane, x);
    }

    public void Dispose()
    {
        _constants.Dispose(); _source.Dispose(); _frame.Dispose();
    }
}

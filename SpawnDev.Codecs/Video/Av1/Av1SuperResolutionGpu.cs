// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder, super-resolution (AV1 spec 5.9.8, 7.16): a picture is coded with 8/9 to 8/16 of its width, and what it decodes to is made as wide as the picture again, by a filter that every
// decoder has. Fewer blocks for the same picture: at low bitrates better than coarser quantizers.
//
//   source, as wide as the picture --shrink--> what is coded --deblocking, CDEF--> upscale --loop restoration--> the reconstruction, as wide as the picture: shown, and the reference
//
// The references of a frame that is coded narrower are wider than it is: a decoder predicts from them scaled. Here everything that chooses (motion search, shapes, filters) looks at a copy of each
// reference that is shrunk as the source is, and the prediction itself then is the decoder's own, from the wide reference (Av1InterPred).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>One plane made narrower: where it is, and where the narrow one goes, in samples.</summary>
public struct Av1ShrinkArgs
{
    /// <summary>The first sample of each, and the samples from a row to the next.</summary>
    public int FromAt, FromStride, ToAt, ToStride;
    /// <summary>The narrow plane's width and the wide one's, where its columns' weights are, and the largest sample.</summary>
    public int Width, FromWidth, WeightsAt, Most;
}

/// <summary>The buffers and kernels of an encoder whose pictures are coded narrower than they are.</summary>
internal sealed class Av1SuperResolutionGpu : IDisposable
{
    /// <summary>The coded width is <see cref="Eighths"/>/n of the picture's: n is this for all of it, up to <see cref="Most"/> for half.</summary>
    public const int Eighths = 8, Most = 16;

    /// <summary>What <paramref name="denominator"/> makes of a picture's width; 0: nothing.</summary>
    public static int CodedWidth(int width, int denominator) => denominator == 0 ? width : (width * Eighths + denominator / 2) / denominator;

    private const int Taps = 12, WeightBits = 12, Keep = int.MinValue;

    private readonly Accelerator _acc;
    private readonly Av1FrameSeqEncodeParams _coded;
    private readonly int _planes, _slotInts, _unitsAt, _unitInts, _chromaWeightsAt;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _weights, _changes, _constants, _meta, _source, _frame, _references;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ShrinkArgs>? _shrink;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>? _upscale;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>? _place;

    /// <summary>The layout of the wide planes; blocks and tiles are those of the coded frame.</summary>
    public readonly Av1FrameSeqEncodeParams P;

    /// <summary>The picture (Y, U, V, tightly packed), as wide as it is.</summary>
    public ArrayView1D<int, Stride1D.Dense> Source => _source.View;

    /// <summary>The last frame's reconstruction, as wide as the picture.</summary>
    public ArrayView1D<int, Stride1D.Dense> Frame => _frame.View;

    /// <summary>The frame's meta for the wide planes, with their restoration units behind it.</summary>
    public ArrayView1D<int, Stride1D.Dense> Constants => _constants.View;

    /// <summary>The wide references, one behind the other, and the frame's meta that says where they are and how they are scaled (<see cref="PlaceReferences"/>).</summary>
    public ArrayView1D<int, Stride1D.Dense> References => _references.View;
    /// <summary>See <see cref="References"/>.</summary>
    public ArrayView1D<int, Stride1D.Dense> Meta => _meta.View;

    /// <summary>The layout of a picture that is <paramref name="width"/> wide and coded as <paramref name="coded"/> has it.</summary>
    public static Av1FrameSeqEncodeParams Wide(Av1FrameSeqEncodeParams coded, int width)
    {
        var p = coded;
        int ssx = Av1InterEncodeKernels.SsX(coded, 1), ssy = Av1InterEncodeKernels.SsY(coded, 1);
        p.Width = width;
        p.ChromaWidth = (width + ssx) >> ssx;
        p.UPlaneOff = width * p.Height;
        p.VPlaneOff = p.UPlaneOff + p.ChromaWidth * p.ChromaHeight;
        p.ReconWidth = (width + 7) & ~7;
        p.ReconUOff = p.ReconWidth * p.ReconHeight;
        p.ReconVOff = p.ReconUOff + (p.ReconWidth >> ssx) * (p.ReconHeight >> ssy);
        return p;
    }

    /// <summary>
    /// The buffers for a frame of <paramref name="coded"/>'s size that is shown <paramref name="wide"/> (<see cref="Wide"/>), with <paramref name="slots"/> references.
    /// <paramref name="constants"/>: the encoder's, with the restoration units of the wide planes from <paramref name="unitsAt"/> to <paramref name="unitsEnd"/>.
    /// </summary>
    public Av1SuperResolutionGpu(Accelerator accelerator, Av1FrameSeqEncodeParams coded, Av1FrameSeqEncodeParams wide, int[] constants, int unitsAt, int unitsEnd, int slots)
    {
        (_acc, _coded, P) = (accelerator, coded, wide);
        _planes = Av1InterEncodeKernels.Planes(coded);
        (_unitsAt, _unitInts) = (unitsAt, unitsEnd - unitsAt);
        const int meta = Av1InterEncodeKernels.MetaAt;
        int ssx = Av1InterEncodeKernels.SsX(P, 1), ssy = Av1InterEncodeKernels.SsY(P, 1);
        int frameInts = checked(P.ReconVOff + (P.ReconWidth >> ssx) * (P.ReconHeight >> ssy));
        _slotInts = (frameInts + 63) & ~63;   // where WebGPU can bind a view

        // the frame's meta, then the units
        int[] all = constants.AsSpan(meta, Av1FrameMeta.Size).ToArray().Concat(constants[unitsAt..unitsEnd]).ToArray();
        var changes = new int[Av1FrameMeta.Size];
        System.Array.Fill(changes, Keep);
        for (int plane = 0; plane < 3; plane++)
        {
            all[Av1FrameMeta.PlaneAt + plane] = plane == 0 ? 0 : plane == 1 ? P.ReconUOff : P.ReconVOff;
            all[Av1FrameMeta.PlaneStride + plane] = plane == 0 ? P.ReconWidth : P.ReconWidth >> ssx;
            all[Av1FrameMeta.LrUnitsAt + plane] += Av1FrameMeta.Size - unitsAt;
            for (int rf = 1; rf < 8; rf++)
            {
                changes[Av1FrameMeta.RefPlaneStride + rf * 3 + plane] = plane == 0 ? P.ReconWidth : P.ReconWidth >> ssx;
                changes[Av1FrameMeta.RefPlaneW + rf * 3 + plane] = plane == 0 ? P.Width : P.ChromaWidth;
            }
        }
        int scale = (int)((((long)P.Width << 14) + coded.Width / 2) / coded.Width);   // av1_setup_scale_factors_for_frame
        for (int rf = 1; rf < 8; rf++)
        {
            changes[Av1FrameMeta.RefScaleX + rf] = scale;
            changes[Av1FrameMeta.RefStepX + rf] = (scale + 8) >> 4;
            changes[Av1FrameMeta.RefScaled + rf] = scale != 1 << 14 ? 1 : 0;
        }
        int[] luma = Weights(P.Width, coded.Width), chroma = Weights(P.ChromaWidth, coded.ChromaWidth);
        _chromaWeightsAt = luma.Length;

        _weights = _acc.Allocate1D(luma.Concat(chroma).ToArray());
        _changes = _acc.Allocate1D(changes);
        _constants = _acc.Allocate1D(all);
        _meta = _acc.Allocate1D<int>(Av1FrameMeta.Size);
        _source = _acc.Allocate1D<int>(P.VPlaneOff + P.ChromaWidth * P.ChromaHeight);
        _frame = _acc.Allocate1D<int>(frameInts);
        _references = _acc.Allocate1D<int>((long)_slotInts * slots);
    }

    /// <summary>
    /// For each column of a plane <paramref name="to"/> samples wide: the first sample of one <paramref name="from"/> wide that it is made of, and the weights of that and the next eleven: a sinc
    /// that lets pass what the narrow plane can hold, in a Lanczos window of three lobes.
    /// </summary>
    private static int[] Weights(int from, int to)
    {
        var all = new int[to * (Taps + 1)];
        double ratio = (double)from / to;
        static double Sinc(double t) => Math.Abs(t) < 1e-9 ? 1 : Math.Sin(Math.PI * t) / (Math.PI * t);
        for (int x = 0; x < to; x++)
        {
            double centre = (x + 0.5) * ratio - 0.5;
            int first = (int)Math.Floor(centre) - Taps / 2 + 1;
            var weights = Enumerable.Range(0, Taps).Select(k => (first + k - centre) / ratio).Select(t => Math.Abs(t) >= 3 ? 0 : Sinc(t) * Sinc(t / 3)).ToArray();
            double sum = weights.Sum();
            int left = 1 << WeightBits, largest = 0;
            all[x * (Taps + 1)] = first;
            for (int k = 0; k < Taps; k++)
            {
                int w = (int)Math.Round(weights[k] / sum * (1 << WeightBits));
                all[x * (Taps + 1) + 1 + k] = w;
                left -= w;
                if (w > all[x * (Taps + 1) + 1 + largest]) largest = k;
            }
            all[x * (Taps + 1) + 1 + largest] += left;   // an even plane stays as it is
        }
        return all;
    }

    /// <summary>Loads the kernels.</summary>
    public async Task LoadAsync()
    {
        if (_place != null) return;
        var a = _acc;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _shrink = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ShrinkArgs>(ShrinkKernel),
            async () => _upscale = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(UpscaleKernel),
            async () => _place = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(PlaceKernel));
    }

    private ArrayView1D<int, Stride1D.Dense> Slot(int slot) => _references.View.SubView((long)slot * _slotInts, _frame.Length);

    /// <summary>The last reconstruction becomes the reference in <paramref name="slot"/>, and <paramref name="narrow"/> (as the coded frame's reconstruction is laid out) it shrunk.</summary>
    public void KeepFrame(int slot, ArrayView1D<int, Stride1D.Dense>? narrow)
    {
        Slot(slot).CopyFrom(_frame.View);
        if (narrow is not { } to) return;
        for (int plane = 0; plane < 3; plane++)   // also the even chroma of a stream that has none
        {
            int ssx = Av1InterEncodeKernels.SsX(P, plane);
            Shrink(_frame.View, to, plane, plane == 0 ? 0 : plane == 1 ? P.ReconUOff : P.ReconVOff, P.ReconWidth >> ssx, plane == 0 ? 0 : plane == 1 ? _coded.ReconUOff : _coded.ReconVOff, _coded.ReconWidth >> ssx);
        }
    }

    /// <summary>The reconstruction in <paramref name="slot"/>.</summary>
    public ArrayView1D<int, Stride1D.Dense> Reconstruction(int slot) => Slot(slot);

    /// <summary><see cref="Source"/> as it is coded, to <paramref name="narrow"/>.</summary>
    public void ShrinkSource(ArrayView1D<int, Stride1D.Dense> narrow)
    {
        for (int plane = 0; plane < _planes; plane++)
            Shrink(_source.View, narrow, plane, plane == 0 ? P.YPlaneOff : plane == 1 ? P.UPlaneOff : P.VPlaneOff, plane == 0 ? P.Width : P.ChromaWidth,
                plane == 0 ? _coded.YPlaneOff : plane == 1 ? _coded.UPlaneOff : _coded.VPlaneOff, plane == 0 ? _coded.Width : _coded.ChromaWidth);
    }

    private void Shrink(ArrayView1D<int, Stride1D.Dense> from, ArrayView1D<int, Stride1D.Dense> to, int plane, int fromAt, int fromStride, int toAt, int toStride)
    {
        int width = plane == 0 ? _coded.Width : _coded.ChromaWidth, height = plane == 0 ? P.Height : P.ChromaHeight;
        _shrink!(new Index1D(width * height), from, to, _weights.View, new Av1ShrinkArgs
        {
            FromAt = fromAt, FromStride = fromStride, ToAt = toAt, ToStride = toStride, Width = width, WeightsAt = plane == 0 ? 0 : _chromaWeightsAt, Most = (1 << P.BitDepth) - 1,
            FromWidth = plane == 0 ? P.Width : P.ChromaWidth,
        });
    }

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

    /// <summary>The frame's <paramref name="meta"/> as it is now, whose references are <paramref name="slotInts"/> apart, to <see cref="Meta"/>, for the wide ones.</summary>
    public void PlaceReferences(ArrayView1D<int, Stride1D.Dense> meta, int slotInts)
        => _place!(new Index1D(Av1FrameMeta.Size), meta.SubView(0, Av1FrameMeta.Size), _meta.View, _changes.View, slotInts, _slotInts, P.ReconUOff, P.ReconVOff);

    /// <summary>Thread = a sample of a narrow plane.</summary>
    public static void ShrinkKernel(Index1D i, ArrayView<int> from, ArrayView<int> to, ArrayView<int> weights, Av1ShrinkArgs a)
    {
        int y = i / a.Width, x = i - y * a.Width, w = a.WeightsAt + x * (Taps + 1), first = weights[w], row = a.FromAt + y * a.FromStride, sum = 1 << (WeightBits - 1);
        for (int k = 0; k < Taps; k++)
        {
            int at = first + k;
            at = at < 0 ? 0 : at < a.FromWidth ? at : a.FromWidth - 1;
            sum += from[row + at] * weights[w + 1 + k];
        }
        int v = sum >> WeightBits;
        to[a.ToAt + y * a.ToStride + x] = v < 0 ? 0 : v > a.Most ? a.Most : v;
    }

    /// <summary>Thread = a sample of a wide plane (<see cref="Av1Superres.UpscaleKernel"/>, with planes that are laid out apart).</summary>
    public static void UpscaleKernel(Index1D i, ArrayView<int> to, ArrayView<int> from, ArrayView<int> st, ArrayView<int> tab, int fromAt, int fromStride, int plane)
    {
        int width = (st[Av1FrameMeta.UpscaledWidth] + (plane > 0 ? st[Av1FrameMeta.SsX] : 0)) >> (plane > 0 ? st[Av1FrameMeta.SsX] : 0);
        int y = i / width, x = i - y * width;
        to[st[Av1FrameMeta.PlaneAt + plane] + y * st[Av1FrameMeta.PlaneStride + plane] + x] = Av1Superres.Sample(from, fromAt + y * fromStride, st, tab, plane, x);
    }

    /// <summary>Thread = an int of the frame's meta.</summary>
    public static void PlaceKernel(Index1D i, ArrayView<int> from, ArrayView<int> to, ArrayView<int> changes, int slotInts, int wideSlotInts, int uAt, int vAt)
    {
        int value = changes[i] != Keep ? changes[i] : from[i], k = i - Av1FrameMeta.RefPlaneAt;
        if (k >= 0 & k < 24)
        {
            int plane = k % 3;
            value = value / slotInts * wideSlotInts + (plane == 0 ? 0 : plane == 1 ? uAt : vAt);
        }
        to[i] = value;
    }

    public void Dispose()
    {
        _weights.Dispose(); _changes.Dispose(); _constants.Dispose(); _meta.Dispose(); _source.Dispose(); _frame.Dispose(); _references.Dispose();
    }
}

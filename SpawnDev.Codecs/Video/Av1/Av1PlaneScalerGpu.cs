// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder: planes made smaller or larger, for frames that are coded in another size than their picture or than their references (Av1SuperResolutionGpu, Av1SizedReferencesGpu). No part of
// the format: a decoder has filters of its own. This is for what an encoder starts from, and for what it searches in.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>One plane made narrower or wider (or, with rows for columns, lower or higher): where it is, and where the result goes, in samples.</summary>
public struct Av1ScaleArgs
{
    /// <summary>The first sample of each, the samples from a line to the next, and those from one of a line to the next.</summary>
    public int FromAt, FromStride, FromStep, ToAt, ToStride, ToStep;
    /// <summary>The samples of a line of the result and of what it is made of, where the result's weights are, and the largest sample.</summary>
    public int Length, FromLength, WeightsAt, Most;
}

/// <summary>Planes in other sizes: a sinc in a Lanczos window of three lobes, in each direction.</summary>
internal sealed class Av1PlaneScalerGpu : IDisposable
{
    internal const int Taps = 12, WeightBits = 12;

    private readonly Accelerator _acc;
    private readonly Dictionary<(int From, int To), MemoryBuffer1D<int, Stride1D.Dense>> _weights = new();
    private MemoryBuffer1D<int, Stride1D.Dense>? _between;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ScaleArgs>? _scale;

    public Av1PlaneScalerGpu(Accelerator accelerator) => _acc = accelerator;

    /// <summary>Loads the kernel.</summary>
    public async Task LoadAsync()
        => _scale ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ScaleArgs>(ScaleKernel);

    /// <summary>Forgets the sizes so far, and makes room for planes of up to <paramref name="samples"/> samples that change in both directions. Nothing that was launched may still run.</summary>
    public void Restart(int samples)
    {
        foreach (var w in _weights.Values) w.Dispose();
        _weights.Clear();
        if (_between != null && _between.Length >= samples) return;
        _between?.Dispose();
        _between = samples > 0 ? _acc.Allocate1D<int>(samples) : null;
    }

    /// <summary>
    /// The planes of a picture laid out as <paramref name="a"/> says, to <paramref name="to"/> in the size and layout of <paramref name="b"/>: as pictures are, tightly packed, or as
    /// reconstructions (<paramref name="fromRecon"/>, <paramref name="toRecon"/>).
    /// </summary>
    public void Planes(ArrayView1D<int, Stride1D.Dense> from, Av1FrameSeqEncodeParams a, bool fromRecon, ArrayView1D<int, Stride1D.Dense> to, Av1FrameSeqEncodeParams b, bool toRecon, int planes = 3)
    {
        static (int At, int Stride) Place(Av1FrameSeqEncodeParams p, int plane, bool recon) => recon
            ? (plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff, p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane))
            : (plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff, plane == 0 ? p.Width : p.ChromaWidth);
        for (int plane = 0; plane < planes; plane++)
        {
            var (fromAt, fromStride) = Place(a, plane, fromRecon);
            var (toAt, toStride) = Place(b, plane, toRecon);
            Plane(from, fromAt, fromStride, plane == 0 ? a.Width : a.ChromaWidth, plane == 0 ? a.Height : a.ChromaHeight, to, toAt, toStride, plane == 0 ? b.Width : b.ChromaWidth,
                plane == 0 ? b.Height : b.ChromaHeight, (1 << b.BitDepth) - 1);
        }
    }

    private void Plane(ArrayView1D<int, Stride1D.Dense> from, int fromAt, int fromStride, int fromWidth, int fromHeight, ArrayView1D<int, Stride1D.Dense> to, int toAt, int toStride, int width, int height,
        int most)
    {
        if (fromHeight == height) Lines(from, fromAt, fromStride, 1, fromWidth, to, toAt, toStride, 1, width, height, most);
        else if (fromWidth == width) Lines(from, fromAt, 1, fromStride, fromHeight, to, toAt, 1, toStride, height, width, most);
        else
        {
            Lines(from, fromAt, fromStride, 1, fromWidth, _between!.View, 0, width, 1, width, fromHeight, most);
            Lines(_between.View, 0, 1, width, fromHeight, to, toAt, 1, toStride, height, width, most);
        }
    }

    private void Lines(ArrayView1D<int, Stride1D.Dense> from, int fromAt, int fromStride, int fromStep, int fromLength, ArrayView1D<int, Stride1D.Dense> to, int toAt, int toStride, int toStep, int length,
        int lines, int most)
    {
        if (!_weights.TryGetValue((fromLength, length), out var weights)) _weights[(fromLength, length)] = weights = _acc.Allocate1D(Weights(fromLength, length));
        _scale!(new Index1D(checked(length * lines)), from, to, weights.View, new Av1ScaleArgs
        {
            FromAt = fromAt, FromStride = fromStride, FromStep = fromStep, ToAt = toAt, ToStride = toStride, ToStep = toStep, Length = length, FromLength = fromLength, Most = most,
        });
    }

    /// <summary>
    /// For each sample of a line of <paramref name="to"/>: the first of one of <paramref name="from"/> samples that it is made of, and the weights of that and the next eleven. A shorter line gets
    /// what it can hold: enough for half the length.
    /// </summary>
    internal static int[] Weights(int from, int to)
    {
        var all = new int[to * (Taps + 1)];
        double ratio = (double)from / to, reach = Math.Max(1, ratio);
        static double Sinc(double t) => Math.Abs(t) < 1e-9 ? 1 : Math.Sin(Math.PI * t) / (Math.PI * t);
        for (int x = 0; x < to; x++)
        {
            double centre = (x + 0.5) * ratio - 0.5;
            int first = (int)Math.Floor(centre) - Taps / 2 + 1;
            var weights = Enumerable.Range(0, Taps).Select(k => (first + k - centre) / reach).Select(t => Math.Abs(t) >= 3 ? 0 : Sinc(t) * Sinc(t / 3)).ToArray();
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

    /// <summary>Thread = a sample of the result.</summary>
    public static void ScaleKernel(Index1D i, ArrayView<int> from, ArrayView<int> to, ArrayView<int> weights, Av1ScaleArgs a)
    {
        int y = i / a.Length, x = i - y * a.Length, w = a.WeightsAt + x * (Taps + 1), first = weights[w], line = a.FromAt + y * a.FromStride, sum = 1 << (WeightBits - 1);
        for (int k = 0; k < Taps; k++)
        {
            int at = first + k;
            at = at < 0 ? 0 : at < a.FromLength ? at : a.FromLength - 1;
            sum += from[line + at * a.FromStep] * weights[w + 1 + k];
        }
        int v = sum >> WeightBits;
        to[a.ToAt + y * a.ToStride + x * a.ToStep] = v < 0 ? 0 : v > a.Most ? a.Most : v;
    }

    public void Dispose()
    {
        foreach (var w in _weights.Values) w.Dispose();
        _weights.Clear();
        _between?.Dispose();
        _between = null;
    }
}

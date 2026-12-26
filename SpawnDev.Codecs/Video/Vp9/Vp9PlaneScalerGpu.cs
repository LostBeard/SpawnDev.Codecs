// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The VP9 encoder's planes in another size: a picture that is coded smaller than it is (Vp9EncoderGpu.Resize), and a reference of another size as large as the frame, for the search in whole
// pixels. What a frame is predicted from is the reference itself: the decoder's kernels scale it.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>A plane, where it begins and how it is laid out, in samples; <see cref="Vp9PlaneScalerGpu"/>'s.</summary>
public struct Vp9ScaleArgs
{
    /// <summary>The first sample, the samples between two rows, and the size.</summary>
    public int At, Stride, Width, Height;
    /// <summary>The width of the rows between the two passes, log2 of the bytes a sample, and the largest one.</summary>
    public int Across, Shift, Most;
}

/// <summary>Planes of one or two bytes a sample in other sizes, with the weights of <see cref="Av1PlaneScalerGpu"/>.</summary>
internal sealed class Vp9PlaneScalerGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Dictionary<(int From, int To), MemoryBuffer1D<int, Stride1D.Dense>> _weights = new();
    private MemoryBuffer1D<int, Stride1D.Dense>? _between;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, Vp9ScaleArgs>? _across, _down;

    public Vp9PlaneScalerGpu(Accelerator accelerator) => _acc = accelerator;

    /// <summary>Loads the kernels.</summary>
    public async Task LoadAsync()
    {
        if (_down != null) return;
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => _across = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, Vp9ScaleArgs>(AcrossKernel),
            async () => _down = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, Vp9ScaleArgs>(DownKernel));
    }

    /// <summary>Makes room for planes of up to <paramref name="samples"/> samples. When it is not there yet, nothing that was launched may still run.</summary>
    public void Room(int samples)
    {
        if (_between != null && _between.Length >= samples) return;
        _between?.Dispose();
        _between = _acc.Allocate1D<int>(samples);
    }

    /// <summary>The plane of <paramref name="width"/> x <paramref name="height"/> samples at <paramref name="at"/> to one of <paramref name="toWidth"/> x <paramref name="toHeight"/>.</summary>
    public void Plane(ArrayView<byte> from, int at, int stride, int width, int height, ArrayView<byte> to, int toAt, int toStride, int toWidth, int toHeight, int bitDepth)
    {
        int shift = bitDepth > 8 ? 1 : 0, most = (1 << bitDepth) - 1;
        _across!(new Index1D(checked(toWidth * height)), from, _between!.View, Weights(width, toWidth), new Vp9ScaleArgs { At = at, Stride = stride, Width = width, Height = height, Across = toWidth, Shift = shift, Most = most });
        _down!(new Index1D(checked(toWidth * toHeight)), to, _between.View, Weights(height, toHeight), new Vp9ScaleArgs { At = toAt, Stride = toStride, Width = toWidth, Height = height, Across = toWidth, Shift = shift, Most = most });
    }

    private ArrayView<int> Weights(int from, int to)
    {
        if (!_weights.TryGetValue((from, to), out var w)) _weights[(from, to)] = w = _acc.Allocate1D(Av1PlaneScalerGpu.Weights(from, to));
        return w.View;
    }

    /// <summary>Thread = a sample of the plane's rows in their new width.</summary>
    public static void AcrossKernel(Index1D i, ArrayView<byte> from, ArrayView<int> between, ArrayView<int> weights, Vp9ScaleArgs a)
    {
        int y = i / a.Across, x = i - y * a.Across, w = x * (Av1PlaneScalerGpu.Taps + 1), first = weights[w], row = a.At + y * a.Stride, sum = 1 << (Av1PlaneScalerGpu.WeightBits - 1);
        for (int k = 0; k < Av1PlaneScalerGpu.Taps; k++)
        {
            int at = first + k;
            at = at < 0 ? 0 : at < a.Width ? at : a.Width - 1;
            sum += Vp9Px.Get(from, row + at, a.Shift) * weights[w + 1 + k];
        }
        between[i] = Within(sum >> Av1PlaneScalerGpu.WeightBits, a.Most);
    }

    /// <summary>Thread = a sample of the result; <see cref="Vp9ScaleArgs.Height"/>: of the rows before.</summary>
    public static void DownKernel(Index1D i, ArrayView<byte> to, ArrayView<int> between, ArrayView<int> weights, Vp9ScaleArgs a)
    {
        int y = i / a.Across, x = i - y * a.Across, w = y * (Av1PlaneScalerGpu.Taps + 1), first = weights[w], sum = 1 << (Av1PlaneScalerGpu.WeightBits - 1);
        for (int k = 0; k < Av1PlaneScalerGpu.Taps; k++)
        {
            int at = first + k;
            at = at < 0 ? 0 : at < a.Height ? at : a.Height - 1;
            sum += between[at * a.Across + x] * weights[w + 1 + k];
        }
        Vp9Px.Set(to, a.At + y * a.Stride + x, a.Shift, Within(sum >> Av1PlaneScalerGpu.WeightBits, a.Most));
    }

    private static int Within(int v, int most) => v < 0 ? 0 : v > most ? most : v;

    public void Dispose()
    {
        foreach (var w in _weights.Values) w.Dispose();
        _weights.Clear();
        _between?.Dispose();
        _between = null;
    }
}

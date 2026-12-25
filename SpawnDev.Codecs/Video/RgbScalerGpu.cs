// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Float RGB pictures in another size: the loader's, for films whose pictures do not all have one. A stream may change the size of its pictures at any key frame, and in VP9 and AV1 at any frame;
// players show all of them as large.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video;

/// <summary>Where <see cref="RgbScalerGpu"/>'s kernel reads a line of pixels and writes one, in pixels.</summary>
public struct RgbScaleArgs
{
    public int FromStride, FromStep, FromLength, ToStride, ToStep, Length, Taps;
}

/// <summary>Scales interleaved float RGB, in each direction with Catmull-Rom's cubic; for a smaller picture it is as much wider, so that nothing is skipped.</summary>
internal sealed class RgbScalerGpu : IDisposable
{
    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, RgbScaleArgs>? _scale;
    private MemoryBuffer1D<float, Stride1D.Dense>? _from, _between, _to;
    private readonly Dictionary<(int From, int To), (MemoryBuffer1D<float, Stride1D.Dense> Weights, int Taps)> _weights = new();

    public RgbScalerGpu(Accelerator accelerator) => _acc = accelerator;

    /// <summary>The picture, <c>height * width * 3</c> values, as <c>toHeight * toWidth * 3</c> of them.</summary>
    public async Task<float[]> ScaleAsync(float[] rgb, int width, int height, int toWidth, int toHeight)
    {
        _scale ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, RgbScaleArgs>(ScaleKernel);
        var from = Room(ref _from, 3L * width * height);
        var between = Room(ref _between, 3L * toWidth * height);
        var to = Room(ref _to, 3L * toWidth * toHeight);
        from.CopyFromCPU(rgb);
        var (across, acrossTaps) = Of(width, toWidth);
        var (down, downTaps) = Of(height, toHeight);
        _scale(new Index1D(checked(toWidth * height)), from, between, across, new RgbScaleArgs { FromStride = width, FromStep = 1, FromLength = width, ToStride = toWidth, ToStep = 1, Length = toWidth, Taps = acrossTaps });
        _scale(new Index1D(checked(toWidth * toHeight)), between, to, down, new RgbScaleArgs { FromStride = 1, FromStep = toWidth, FromLength = height, ToStride = 1, ToStep = toWidth, Length = toHeight, Taps = downTaps });
        return await to.CopyToHostAsync();   // (also the wait before the next picture comes into the same buffers)
    }

    private ArrayView1D<float, Stride1D.Dense> Room(ref MemoryBuffer1D<float, Stride1D.Dense>? buffer, long length)
    {
        if (buffer == null || buffer.Length < length)
        {
            buffer?.Dispose();
            buffer = _acc.Allocate1D<float>(length);
        }
        return buffer.View.SubView(0, length);
    }

    private (ArrayView1D<float, Stride1D.Dense> Weights, int Taps) Of(int from, int to)
    {
        if (!_weights.TryGetValue((from, to), out var w))
        {
            var (weights, taps) = Weights(from, to);
            _weights[(from, to)] = w = (_acc.Allocate1D(weights), taps);
        }
        return (w.Weights.View, w.Taps);
    }

    /// <summary>For each value of a line of <paramref name="to"/>: the first of the <paramref name="from"/> values that it is made of (it can lie before the line), then the weights of the next ones.</summary>
    internal static (float[] Weights, int Taps) Weights(int from, int to)
    {
        double ratio = (double)from / to, wide = Math.Max(1, ratio);
        int taps = 2 * (int)Math.Ceiling(2 * wide);
        var all = new float[checked(to * (taps + 1))];
        static double Cubic(double t)
        {
            t = Math.Abs(t);
            return t < 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-0.5 * t + 2.5) * t - 4) * t + 2 : 0;
        }
        for (int x = 0; x < to; x++)
        {
            double centre = (x + 0.5) * ratio - 0.5;
            int first = (int)Math.Floor(centre) - taps / 2 + 1;
            var weights = Enumerable.Range(0, taps).Select(k => Cubic((first + k - centre) / wide)).ToArray();
            double sum = weights.Sum();
            all[x * (taps + 1)] = first;
            for (int k = 0; k < taps; k++) all[x * (taps + 1) + 1 + k] = (float)(weights[k] / sum);
        }
        return (all, taps);
    }

    /// <summary>Thread = a pixel of the result.</summary>
    public static void ScaleKernel(Index1D i, ArrayView<float> from, ArrayView<float> to, ArrayView<float> weights, RgbScaleArgs a)
    {
        int line = i / a.Length, x = i - line * a.Length;   // a line is a row, or a column
        int w = x * (a.Taps + 1), first = (int)weights[w], start = line * a.FromStride;
        float r = 0, g = 0, b = 0;
        for (int k = 0; k < a.Taps; k++)
        {
            int at = first + k;
            at = at < 0 ? 0 : at < a.FromLength ? at : a.FromLength - 1;
            int p = 3 * (start + at * a.FromStep);
            float weight = weights[w + 1 + k];
            r += from[p] * weight;
            g += from[p + 1] * weight;
            b += from[p + 2] * weight;
        }
        int o = 3 * (line * a.ToStride + x * a.ToStep);
        to[o] = Within(r);
        to[o + 1] = Within(g);
        to[o + 2] = Within(b);
    }

    private static float Within(float v) => v < 0f ? 0f : v > 1f ? 1f : v;

    public void Dispose()
    {
        foreach (var (weights, _) in _weights.Values) weights.Dispose();
        _weights.Clear();
        _from?.Dispose(); _between?.Dispose(); _to?.Dispose();
        _from = _between = _to = null;
    }
}

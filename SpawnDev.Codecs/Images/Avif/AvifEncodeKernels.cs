// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels between an RGBA picture and the AV1 planes of an AVIF file:
//   - Planes: RGBA with 8 bits to Y, U and V (4:2:0) and alpha, all in the full range, every value the exact one rounded to the nearest. A chroma sample is made
//     of the mean of its four pixels, where AVIF readers take it to lie. Of pixels that cannot be seen (alpha 0) beside others that can, it takes nothing: their
//     colour, often black, would show in the pixels next to them;
//   - Copy: bytes into the file.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>What the Planes kernel needs to know.</summary>
public struct AvifPlanesArg
{
    /// <summary>The picture's first pixel, its size, and where the planes begin (luma: 0).</summary>
    public int First, Width, Height, UAt, VAt, AlphaAt;
    /// <summary>What red, green and blue add to luma, in 2^-22.</summary>
    public int YR, YG, YB;
    /// <summary>What they add to the two chroma samples, in 2^-22 of a twelfth.</summary>
    public int UR, UG, UB, VR, VG, VB;
}

internal sealed class AvifEncodeKernels
{
    /// <summary>What <see cref="Planes"/> finds: a pixel that is not opaque, one that is not grey.</summary>
    public const int Transparent = 1, Coloured = 2;

    private const int Bits = 22;

    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, AvifPlanesArg> _planes = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int> _copy = null!;
    private Task? _kernelsLoad;

    public AvifEncodeKernels(Accelerator accelerator) => _accelerator = accelerator;

    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, () => KernelLoadBatch.TogetherAsync(_accelerator,
                async () => _planes = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, AvifPlanesArg>(PlanesKernel),
                async () => _copy = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int>(CopyKernel)));
        return _kernelsLoad;
    }

    /// <summary>The numbers for a picture: BT.601's matrix, what libavif writes and readers without a colour description take.</summary>
    /// <param name="width">Picture width.</param>
    /// <param name="height">Picture height.</param>
    /// <param name="length">The bytes the planes take.</param>
    public static AvifPlanesArg Arguments(int width, int height, out long length)
    {
        static long Align(long at) => (at + 255) & ~255L;   // (WebGPU binds views from there on only)
        long luma = (long)width * height, chroma = (long)((width + 1) >> 1) * ((height + 1) >> 1);
        long u = Align(luma), v = u + Align(chroma), alpha = v + Align(chroma);
        length = alpha + luma;
        if (length > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "picture too large");
        const double kr = 0.299, kb = 0.114, one = 1 << Bits, twelfth = one / 12;
        static int Round(double x) => (int)Math.Round(x);
        int yr = Round(kr * one), yb = Round(kb * one);
        int half = Round(0.5 * twelfth), ur = Round(-kr / (2 * (1 - kb)) * twelfth), vb = Round(-kb / (2 * (1 - kr)) * twelfth);
        // white is 255 and grey has no colour, exactly: green takes what rounding leaves
        return new AvifPlanesArg
        {
            Width = width, Height = height, UAt = (int)u, VAt = (int)v, AlphaAt = (int)alpha,
            YR = yr, YG = (1 << Bits) - yr - yb, YB = yb, UR = ur, UG = -half - ur, UB = half, VR = half, VG = -half - vb, VB = vb,
        };
    }

    /// <summary>Queue the conversion of the picture that starts at pixel <see cref="AvifPlanesArg.First"/> of <paramref name="rgba"/>; what is found is added to <paramref name="found"/>[0].</summary>
    public void Planes(ArrayView<byte> rgba, ArrayView<byte> planes, ArrayView<int> found, AvifPlanesArg a)
        => _planes(((a.Width + 1) >> 1) * ((a.Height + 1) >> 1), rgba, planes, found, a);

    /// <summary>Queue the copy of <paramref name="length"/> bytes.</summary>
    public void Copy(ArrayView<byte> source, ArrayView<byte> target, int from, int to, int length)
    {
        if (length > 0) _copy(length, source, target, from, to);
    }

    /// <summary>One thread for each chroma sample: it writes the luma and alpha of its four pixels, then its own two samples.</summary>
    private static void PlanesKernel(Index1D index, ArrayView<byte> rgba, ArrayView<byte> planes, ArrayView<int> found, AvifPlanesArg a)
    {
        int i = index.X, across = (a.Width + 1) >> 1, row = i / across, x0 = (i - row * across) * 2, y0 = row * 2;
        int r = 0, g = 0, b = 0, seen = 0, hiddenR = 0, hiddenG = 0, hiddenB = 0, facts = 0;
        for (int k = 0; k < 4; k++)
        {
            // past an odd edge: its last pixels again
            int x = x0 + (k & 1), y = y0 + (k >> 1);
            x = x < a.Width ? x : a.Width - 1;
            y = y < a.Height ? y : a.Height - 1;
            int pixel = y * a.Width + x, at = (a.First + pixel) * 4;
            int red = rgba[at], green = rgba[at + 1], blue = rgba[at + 2], alpha = rgba[at + 3];
            planes[pixel] = (byte)((red * a.YR + green * a.YG + blue * a.YB + (1 << (Bits - 1))) >> Bits);
            planes[a.AlphaAt + pixel] = (byte)alpha;
            int visible = alpha > 0 ? 1 : 0, hidden = 1 - visible;
            r += visible * red;
            g += visible * green;
            b += visible * blue;
            seen += visible;
            hiddenR += hidden * red;
            hiddenG += hidden * green;
            hiddenB += hidden * blue;
            facts |= alpha == 255 ? 0 : Transparent;
            facts |= (red == green) & (green == blue) ? 0 : Coloured;
        }
        if (seen == 0)
        {
            r = hiddenR;
            g = hiddenG;
            b = hiddenB;
            seen = 4;
        }
        int each = 12 / seen;   // sums of one to four pixels as sums of twelve
        r *= each;
        g *= each;
        b *= each;
        const int grey = (128 << Bits) + (1 << (Bits - 1));
        int u = (r * a.UR + g * a.UG + b * a.UB + grey) >> Bits, v = (r * a.VR + g * a.VG + b * a.VB + grey) >> Bits;
        planes[a.UAt + i] = (byte)(u < 255 ? u : 255);
        planes[a.VAt + i] = (byte)(v < 255 ? v : 255);
        if (facts != 0) Atomic.Or(ref found[0], facts);
    }

    private static void CopyKernel(Index1D index, ArrayView<byte> source, ArrayView<byte> target, int from, int to)
    {
        int i = index.X;
        target[to + i] = source[from + i];
    }
}

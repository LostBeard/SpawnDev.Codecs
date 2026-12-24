// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels between an RGBA picture and the AV1 planes of an AVIF file:
//   - Planes: RGBA with 8 or 16 bits to Y, U and V (4:2:0, 4:2:2 or 4:4:4; 8, 10 or 12 bits) and alpha, all in the full range, every value the exact one rounded to the
//     nearest. A chroma sample is made of the mean of its pixels, where AVIF readers take it to lie. Of pixels that cannot be seen (alpha 0) beside others that can, it
//     takes nothing: their colour, often black, would show in the pixels next to them. Matrix 0 is one like the others (its planes are G, B and R); YCgCo-R's integers can be
//     taken apart again without a loss;
//   - Copy: bytes into the file.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>What the Planes kernel needs to know. A factor is High * 2^24 + Low, in 2^-40.</summary>
public struct AvifPlanesArg
{
    /// <summary>The first pixel in the view, the size of the planes, the pixels from one row to the next, and the last column and row there are pixels for (further ones repeat them).</summary>
    public int First, Width, Height, Stride, LastX, LastY;
    /// <summary>Where the planes begin (luma: 0), in bytes; their length is counted in samples.</summary>
    public int UAt, VAt, AlphaAt;
    /// <summary>1: a chroma sample has two pixels across, down.</summary>
    public int SubsamplingX, SubsamplingY;
    /// <summary>1: two bytes a value, of the pixels and of the planes.</summary>
    public int WidePixels, WidePlanes;
    /// <summary>Of a value of the pixels counts (value >> Shift) and Mask; Rest: the bits that are left out below, which a value that is all ones has too.</summary>
    public int Shift, Mask, Rest;
    /// <summary>1: YCgCo-R. <see cref="YRHigh"/> then takes a colour to its integer.</summary>
    public int Reversible;
    /// <summary>The largest sample, and what chroma counts from.</summary>
    public int Max, Middle;
    /// <summary>From the pixels' alpha to the planes'.</summary>
    public int AHigh, ALow;
    /// <summary>What red, green and blue add to luma.</summary>
    public int YRHigh, YRLow, YGHigh, YGLow, YBHigh, YBLow;
    /// <summary>What a twelfth of them adds to the two chroma samples.</summary>
    public int URHigh, URLow, UGHigh, UGLow, UBHigh, UBLow, VRHigh, VRLow, VGHigh, VGLow, VBHigh, VBLow;
}

/// <summary>The bits of a 16-bit value that a picture holds.</summary>
internal enum AvifPart
{
    /// <summary>All, in as many steps as the picture has.</summary>
    Whole,
    /// <summary>The upper 12, for samples of 12.</summary>
    Upper12,
    /// <summary>The lower 4, for samples of 8.</summary>
    Lower4,
}

/// <summary>The planes to make, and of what.</summary>
/// <param name="Input">The pixels.</param>
/// <param name="BitDepth">Bits a sample: 8, 10 or 12.</param>
/// <param name="Matrix">H.273's matrix code: 0, 8, 16 or one <see cref="AvifPixelKernels.LumaWeights"/> knows.</param>
/// <param name="Primaries">H.273's primaries code (matrix 12 needs it).</param>
/// <param name="Chroma">4:2:0, 4:2:2 or 4:4:4.</param>
/// <param name="Part">Of 16-bit pixels: the whole values, or some of their bits as they are.</param>
internal readonly record struct AvifPlanesFormat(PixelFormat Input = PixelFormat.Rgba8, int BitDepth = 8, int Matrix = AvifEncoderGpu.DefaultMatrix, int Primaries = 1, ChromaSampling Chroma = ChromaSampling.Yuv420,
    AvifPart Part = AvifPart.Whole)
{
    /// <summary>Bytes a sample.</summary>
    public int SampleBytes => BitDepth > 8 ? 2 : 1;
    public int SubsamplingX => Chroma == ChromaSampling.Yuv444 ? 0 : 1;
    public int SubsamplingY => Chroma == ChromaSampling.Yuv420 ? 1 : 0;
}

internal sealed class AvifEncodeKernels
{
    /// <summary>What <see cref="Planes"/> finds: a pixel that is not opaque, one that is not grey.</summary>
    public const int Transparent = 1, Coloured = 2;

    private const int Bits = 40, LowBits = 24;
    // (a little more than a half: where the exact value lies in the middle, the factors' own rounding must not decide)
    private const long Half = (1L << (Bits - 1)) + (1L << 21);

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

    /// <summary>The numbers for a picture of its own size: <see cref="AvifPlanesArg.First"/>, <see cref="AvifPlanesArg.Stride"/> and the last pixels are for the caller to change when it is a part of one.</summary>
    /// <param name="width">Picture width.</param>
    /// <param name="height">Picture height.</param>
    /// <param name="format">The pixels and the planes.</param>
    /// <param name="length">The bytes the planes take.</param>
    public static AvifPlanesArg Arguments(int width, int height, AvifPlanesFormat format, out long length)
    {
        static long Align(long at) => (at + 255) & ~255L;   // (WebGPU binds views from there on only)
        int subX = format.SubsamplingX, subY = format.SubsamplingY, size = format.SampleBytes;
        long luma = (long)width * height * size, chroma = (long)((width + subX) >> subX) * ((height + subY) >> subY) * size;
        long u = Align(luma), v = u + Align(chroma), alpha = v + Align(chroma);
        length = alpha + luma;
        if (length > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "picture too large");
        int top = (1 << format.BitDepth) - 1, most = format.Part != AvifPart.Whole ? top : format.Input == PixelFormat.Rgba16 ? 65535 : 255;
        var a = new AvifPlanesArg
        {
            Width = width, Height = height, Stride = width, LastX = width - 1, LastY = height - 1, UAt = (int)u, VAt = (int)v, AlphaAt = (int)alpha, SubsamplingX = subX, SubsamplingY = subY,
            WidePixels = format.Input == PixelFormat.Rgba16 ? 1 : 0, WidePlanes = size - 1,
            Shift = format.Part == AvifPart.Upper12 ? 4 : 0, Mask = format.Part == AvifPart.Lower4 ? 15 : 65535, Rest = format.Part == AvifPart.Upper12 ? 15 : 0, Reversible = format.Matrix == 16 ? 1 : 0,
            Max = top, Middle = format.Matrix == 0 ? 0 : 1 << (format.BitDepth - 1),
        };
        const double one = 1L << Bits;
        static long Round(double x) => (long)Math.Round(x);
        static (int High, int Low) Split(long factor) => ((int)(factor >> LowBits), (int)(factor & ((1 << LowBits) - 1)));
        long whole = Round(one * top / most), twelfth = Round(one * top / most / 12), half = Round(one * top / most / 24);
        (a.AHigh, a.ALow) = Split(whole);
        long yr, yg, yb, ur, ug, ub, vr, vg, vb;
        switch (format.Matrix)
        {
            case 0: (yr, yg, yb, ur, ug, ub, vr, vg, vb) = (0, whole, 0, 0, 0, twelfth, twelfth, 0, 0); break;
            case 16: (yr, yg, yb, ur, ug, ub, vr, vg, vb) = (Round(one * (top >> 2) / most), 0, 0, 0, 0, 0, 0, 0, 0); break;   // (RGB has two bits less)
            case 8:   // Cg and Co
                long quarter = Round(one * top / most / 4), eighth = Round(one * top / most / 48);
                (yr, yg, yb, ur, ug, ub, vr, vg, vb) = (quarter, whole - 2 * quarter, quarter, -eighth, 2 * eighth, -eighth, half, 0, -half);
                break;
            default:
                var (kr, kb) = AvifPixelKernels.LumaWeights(format.Matrix, format.Primaries) ?? throw new ArgumentOutOfRangeException(nameof(format), $"no weights for matrix {format.Matrix}");
                // white is the largest value and grey has no colour, exactly: green takes what rounding leaves
                yr = Round(kr * whole);
                yb = Round(kb * whole);
                yg = whole - yr - yb;
                ub = vr = half;
                ur = Round(-kr / (1 - kb) * half);
                ug = -half - ur;
                vb = Round(-kb / (1 - kr) * half);
                vg = -half - vb;
                break;
        }
        (a.YRHigh, a.YRLow) = Split(yr);
        (a.YGHigh, a.YGLow) = Split(yg);
        (a.YBHigh, a.YBLow) = Split(yb);
        (a.URHigh, a.URLow) = Split(ur);
        (a.UGHigh, a.UGLow) = Split(ug);
        (a.UBHigh, a.UBLow) = Split(ub);
        (a.VRHigh, a.VRLow) = Split(vr);
        (a.VGHigh, a.VGLow) = Split(vg);
        (a.VBHigh, a.VBLow) = Split(vb);
        return a;
    }

    /// <summary>Queue the conversion of the picture that starts at pixel <see cref="AvifPlanesArg.First"/> of <paramref name="rgba"/>; what is found is added to <paramref name="found"/>[0].</summary>
    public void Planes(ArrayView<byte> rgba, ArrayView<byte> planes, ArrayView<int> found, AvifPlanesArg a)
        => _planes(((a.Width + a.SubsamplingX) >> a.SubsamplingX) * ((a.Height + a.SubsamplingY) >> a.SubsamplingY), rgba, planes, found, a);

    /// <summary>Queue the copy of <paramref name="length"/> bytes.</summary>
    public void Copy(ArrayView<byte> source, ArrayView<byte> target, int from, int to, int length)
    {
        if (length > 0) _copy(length, source, target, from, to);
    }

    private static int Value(ArrayView<byte> rgba, int at, int wide) => wide == 0 ? rgba[at] : rgba[2 * at] | rgba[2 * at + 1] << 8;

    private static void Put(ArrayView<byte> planes, int start, int i, int value, int wide)
    {
        if (wide == 0) planes[start + i] = (byte)value;
        else
        {
            planes[start + 2 * i] = (byte)value;
            planes[start + 2 * i + 1] = (byte)(value >> 8);
        }
    }

    private static long Times(int value, int high, int low) => value * (((long)high << LowBits) + low);

    /// <summary>The nearest integer.</summary>
    private static int Nearest(long value) => (int)((value + Half) >> Bits);

    /// <summary>One thread for each chroma sample: it writes the luma and alpha of its pixels, then its own two samples.</summary>
    private static void PlanesKernel(Index1D index, ArrayView<byte> rgba, ArrayView<byte> planes, ArrayView<int> found, AvifPlanesArg a)
    {
        int i = index.X, across = (a.Width + a.SubsamplingX) >> a.SubsamplingX, row = i / across, x0 = (i - row * across) << a.SubsamplingX, y0 = row << a.SubsamplingY;
        int r = 0, g = 0, b = 0, seen = 0, hiddenR = 0, hiddenG = 0, hiddenB = 0, facts = 0, cells = 1 << (a.SubsamplingX + a.SubsamplingY), u, v;
        for (int k = 0; k < cells; k++)
        {
            // past an odd edge: its last pixels again
            int x = IntrinsicMath.Min(x0 + (k & a.SubsamplingX), a.Width - 1), y = IntrinsicMath.Min(y0 + (k >> a.SubsamplingX), a.Height - 1);
            int pixel = y * a.Width + x, at = (a.First + IntrinsicMath.Min(y, a.LastY) * a.Stride + IntrinsicMath.Min(x, a.LastX)) * 4;
            int red = Value(rgba, at, a.WidePixels), green = Value(rgba, at + 1, a.WidePixels), blue = Value(rgba, at + 2, a.WidePixels);
            int opaque = Value(rgba, at + 3, a.WidePixels), alpha = Nearest(Times((opaque >> a.Shift) & a.Mask, a.AHigh, a.ALow));
            facts |= (alpha == a.Max) & ((opaque & a.Rest) == a.Rest) ? 0 : Transparent;
            facts |= (red == green) & (green == blue) ? 0 : Coloured;
            red = (red >> a.Shift) & a.Mask;
            green = (green >> a.Shift) & a.Mask;
            blue = (blue >> a.Shift) & a.Mask;
            Put(planes, a.AlphaAt, pixel, alpha, a.WidePlanes);
            if (a.Reversible == 0)
                Put(planes, 0, pixel, Nearest(Times(red, a.YRHigh, a.YRLow) + Times(green, a.YGHigh, a.YGLow) + Times(blue, a.YBHigh, a.YBLow)), a.WidePlanes);
            int visible = alpha > 0 ? 1 : 0, hidden = 1 - visible;
            r += visible * red;
            g += visible * green;
            b += visible * blue;
            seen += visible;
            hiddenR += hidden * red;
            hiddenG += hidden * green;
            hiddenB += hidden * blue;
        }
        if (seen == 0)
        {
            r = hiddenR;
            g = hiddenG;
            b = hiddenB;
            seen = cells;
        }
        if (a.Reversible == 0)
        {
            int each = 12 / seen;   // sums of one to four pixels as sums of twelve
            r *= each;
            g *= each;
            b *= each;
            u = Nearest(Times(r, a.URHigh, a.URLow) + Times(g, a.UGHigh, a.UGLow) + Times(b, a.UBHigh, a.UBLow));
            v = Nearest(Times(r, a.VRHigh, a.VRLow) + Times(g, a.VGHigh, a.VGLow) + Times(b, a.VBHigh, a.VBLow));
        }
        else
        {
            // one pixel, in the integers of RGB's depth
            r = Nearest(Times(r, a.YRHigh, a.YRLow));
            g = Nearest(Times(g, a.YRHigh, a.YRLow));
            b = Nearest(Times(b, a.YRHigh, a.YRLow));
            v = r - b;
            int middle = b + (v >> 1);
            u = g - middle;
            Put(planes, 0, i, middle + (u >> 1), a.WidePlanes);
        }
        Put(planes, a.UAt, i, IntrinsicMath.Clamp(u + a.Middle, 0, a.Max), a.WidePlanes);
        Put(planes, a.VAt, i, IntrinsicMath.Clamp(v + a.Middle, 0, a.Max), a.WidePlanes);
        if (facts != 0) Atomic.Or(ref found[0], facts);
    }

    private static void CopyKernel(Index1D index, ArrayView<byte> source, ArrayView<byte> target, int from, int to)
    {
        int i = index.X;
        target[to + i] = source[from + i];
    }
}

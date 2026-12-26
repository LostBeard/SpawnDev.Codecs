// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels between AV1 planes and an AVIF picture:
//   - Copy: a grid's cell into the planes of the whole picture (so that chroma is interpolated across the cells' seams);
//   - Convert: planes of any chroma format, 8, 10 or 12 bits, any matrix (ITU-T H.273) and range, with the alpha picture, to RGBA with 8 or 16 bits: the exact
//     value rounded to the nearest one. Chroma samples lie in the middle of their pixels and are interpolated linearly (9, 3, 3 and 1 sixteenth), as libavif and
//     the browsers take them whatever the stream says;
//   - Place: the clean aperture, rotation and mirroring.
//
// The sum of the matrix has 26 bits behind the point and does not fit an int, so each factor is split: its high part counts in 2^-13, its low 13 bits in 2^-26.
// floor((low sum) / 2^13) added to the high sum loses nothing, because the rest is less than what is cut afterwards.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>What the Convert kernel needs to know.</summary>
public struct AvifConvertArg
{
    /// <summary>The picture, a chroma plane, and log2 of the luma samples a chroma sample has.</summary>
    public int Width, Height, ChromaWidth, ChromaHeight, SubsamplingX, SubsamplingY;
    /// <summary>1: planes of two bytes a sample.</summary>
    public int Wide;
    /// <summary>0: a matrix (monochrome: with zeros), 1: the planes are G, B and R, 2: YCgCo-R, whose integers are taken apart exactly.</summary>
    public int Mode;
    /// <summary>Black's luma, the middle of chroma.</summary>
    public int Black, Middle;
    /// <summary>The factors of luma, and of U and V for each colour: high and low part.</summary>
    public int YHigh, YLow, RuHigh, RuLow, RvHigh, RvLow, GuHigh, GuLow, GvHigh, GvLow, BuHigh, BuLow, BvHigh, BvLow;
    /// <summary>YCgCo-R: the largest RGB value.</summary>
    public int RgbMax;
    /// <summary>The largest output value: 255, or 65535 (then 8 bytes a pixel).</summary>
    public int Max;
    /// <summary>0: no alpha picture, 1: straight alpha, 2: the colours are multiplied with it and are divided again.</summary>
    public int Alpha;
    /// <summary>The alpha picture: 1 = two bytes a sample, its black and the steps from there to opaque.</summary>
    public int AlphaWide, AlphaBlack, AlphaRange;
    /// <summary>Bits behind the point colours keep until alpha has been divided out.</summary>
    public int Extra;
}

/// <summary>What the Place kernel needs to know: pixel (x, y) comes from pixel From + x * StepX + y * StepY.</summary>
public struct AvifPlaceArg
{
    /// <summary>See above; Width is the output's, BytesPerPixel 4 or 8.</summary>
    public int From, StepX, StepY, Width, BytesPerPixel;
}

internal sealed class AvifPixelKernels
{
    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, AvifConvertArg> _convert = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int> _copy = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, AvifPlaceArg> _place = null!;
    private Task? _kernelsLoad;

    public AvifPixelKernels(Accelerator accelerator) => _accelerator = accelerator;

    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, () => KernelLoadBatch.TogetherAsync(_accelerator,
                async () => _convert = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, AvifConvertArg>(ConvertKernel),
                async () => _copy = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int>(CopyKernel),
                async () => _place = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, AvifPlaceArg>(PlaceKernel)));
        return _kernelsLoad;
    }

    // ------------------------------------------------------------------
    // Copy
    // ------------------------------------------------------------------

    /// <summary>Copy <paramref name="height"/> rows of <paramref name="width"/> bytes.</summary>
    public void Copy(ArrayView<byte> source, int sourceAt, int sourceStride, ArrayView<byte> target, int targetAt, int targetStride, int width, int height)
    {
        if (width > 0 && height > 0) _copy(width * height, source, target, sourceAt, sourceStride, targetAt, targetStride, width);
    }

    private static void CopyKernel(Index1D index, ArrayView<byte> source, ArrayView<byte> target, int sourceAt, int sourceStride, int targetAt, int targetStride, int width)
    {
        int y = index / width, x = index - y * width;
        target[targetAt + y * targetStride + x] = source[sourceAt + y * sourceStride + x];
    }

    // ------------------------------------------------------------------
    // Convert
    // ------------------------------------------------------------------

    /// <summary>
    /// Queue the conversion of tight planes (Y, U, V; above 8 bits two bytes a sample) to RGBA. <paramref name="alpha"/> is the luma plane of the alpha picture, or
    /// any view when <see cref="AvifConvertArg.Alpha"/> is 0.
    /// </summary>
    public void Convert(ArrayView<byte> planes, ArrayView<byte> alpha, ArrayView<byte> rgba, AvifConvertArg arg)
        => _convert(arg.Width * arg.Height, planes, alpha, rgba, arg);

    /// <summary>The luma weights of red and blue a matrix has (H.273's code; for 12 those of the primaries), or null.</summary>
    internal static (double Red, double Blue)? LumaWeights(int matrix, int primaries) => matrix switch
    {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        2 or 5 or 6 => (0.299, 0.114),   // (2: the file does not say; everybody takes BT.601)
        7 => (0.212, 0.087),
        9 => (0.2627, 0.0593),
        12 => WeightsOf(primaries),
        _ => null,
    };

    /// <summary>The luma weights that follow from the primaries' and the white point's chromaticities (H.273, equations 39 to 44).</summary>
    private static (double Red, double Blue)? WeightsOf(int primaries)
    {
        if (Chromaticities(primaries) is not { } c) return null;
        // the colours' amounts that make white: R + G + B = W for x, y and z = 1 - x - y; a colour's luma weight is its amount times its y over white's
        double Det(int a, int b, int d) => c[a].X * (c[b].Y - c[d].Y) + c[b].X * (c[d].Y - c[a].Y) + c[d].X * (c[a].Y - c[b].Y);
        double all = Det(0, 1, 2);
        double red = Det(3, 1, 2) / all * c[0].Y / c[3].Y, blue = Det(0, 1, 3) / all * c[2].Y / c[3].Y;
        return (red, blue);
    }

    /// <summary>The chromaticities of red, green, blue and white of H.273's primaries, or null.</summary>
    internal static (double X, double Y)[]? Chromaticities(int primaries) => primaries switch
    {
        1 or 2 => new[] { (0.640, 0.330), (0.300, 0.600), (0.150, 0.060), (0.3127, 0.3290) },
        4 => new[] { (0.67, 0.33), (0.21, 0.71), (0.14, 0.08), (0.310, 0.316) },
        5 => new[] { (0.64, 0.33), (0.29, 0.60), (0.15, 0.06), (0.3127, 0.3290) },
        6 or 7 => new[] { (0.630, 0.340), (0.310, 0.595), (0.155, 0.070), (0.3127, 0.3290) },
        8 => new[] { (0.681, 0.319), (0.243, 0.692), (0.145, 0.049), (0.310, 0.316) },
        9 => new[] { (0.708, 0.292), (0.170, 0.797), (0.131, 0.046), (0.3127, 0.3290) },
        10 => new[] { (1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (1.0 / 3, 1.0 / 3) },
        11 => new[] { (0.680, 0.320), (0.265, 0.690), (0.150, 0.060), (0.314, 0.351) },
        12 => new[] { (0.680, 0.320), (0.265, 0.690), (0.150, 0.060), (0.3127, 0.3290) },
        22 => new[] { (0.630, 0.340), (0.295, 0.605), (0.155, 0.077), (0.3127, 0.3290) },
        _ => null,
    };

    /// <summary>The kernel's numbers for a picture; null for a matrix that is not known. (For those of <see cref="AvifCurvedKernel"/> all but the factors.)</summary>
    /// <param name="format">The planes.</param>
    /// <param name="matrix">H.273's matrix code, the container's before the stream's.</param>
    /// <param name="primaries">H.273's primaries code (matrix 12 needs it).</param>
    /// <param name="fullRange">Black is 0.</param>
    /// <param name="alpha">The alpha picture's planes, or null.</param>
    /// <param name="premultiplied">The colours are multiplied with alpha.</param>
    /// <param name="output">The pixels to write.</param>
    internal static AvifConvertArg? Arguments(Video.Av1.Decoder.Av1PictureFormat format, int matrix, int primaries, bool fullRange, Video.Av1.Decoder.Av1PictureFormat? alpha,
        bool premultiplied, PixelFormat output)
    {
        int d = format.BitDepth, top = (1 << d) - 1;
        double lumaRange = fullRange ? top : 219 << (d - 8), chromaRange = fullRange ? top : 224 << (d - 8);
        var arg = new AvifConvertArg
        {
            Width = format.Width, Height = format.Height, ChromaWidth = format.ChromaWidth, ChromaHeight = format.ChromaHeight,
            SubsamplingX = format.SubsamplingX, SubsamplingY = format.SubsamplingY, Wide = d > 8 ? 1 : 0,
            Black = fullRange ? 0 : 16 << (d - 8), Middle = 1 << (d - 1),
            Max = output == PixelFormat.Rgba16 ? 65535 : 255,
        };
        static (int High, int Low) Split(double factor)
        {
            long v = (long)Math.Round(factor * (1 << 26));
            return ((int)(v >> 13), (int)(v & 8191));
        }
        (arg.YHigh, arg.YLow) = Split(arg.Max / lumaRange);
        if (!format.Monochrome)
        {
            if (matrix == 0)
            {
                if ((format.SubsamplingX | format.SubsamplingY) != 0) return null;
                arg.Mode = 1;
            }
            else if (matrix == 8) chromaRange = lumaRange;   // (YCgCo is made of the RGB integers, so its differences have their scale, also in the limited range)
            else if (matrix is 16 or 17)
            {
                if ((format.SubsamplingX | format.SubsamplingY) != 0 || !fullRange) return null;
                arg.Mode = 2;
                arg.RgbMax = (1 << (d - (matrix == 16 ? 2 : 1))) - 1;
            }
            else if (LumaWeights(matrix, primaries) == null && !AvifCurvedKernel.Takes(matrix)) return null;
            var (ru, rv, gu, gv, bu, bv) = Factors(matrix, primaries);
            double each = arg.Max / (16 * chromaRange);   // (the kernel's chroma counts in sixteenths)
            (arg.RuHigh, arg.RuLow) = Split(ru * each);
            (arg.RvHigh, arg.RvLow) = Split(rv * each);
            (arg.GuHigh, arg.GuLow) = Split(gu * each);
            (arg.GvHigh, arg.GvLow) = Split(gv * each);
            (arg.BuHigh, arg.BuLow) = Split(bu * each);
            (arg.BvHigh, arg.BvLow) = Split(bv * each);
        }
        if (alpha is { } a)
        {
            arg.Alpha = premultiplied ? 2 : 1;
            arg.Extra = premultiplied && output == PixelFormat.Rgba8 ? 10 : 0;   // (16 bits fill the division's 32 as they are)
            arg.AlphaWide = a.BitDepth > 8 ? 1 : 0;
            arg.AlphaBlack = a.FullRange ? 0 : 16 << (a.BitDepth - 8);
            arg.AlphaRange = a.FullRange ? (1 << a.BitDepth) - 1 : 219 << (a.BitDepth - 8);
        }
        return arg;
    }

    /// <summary>What U and V, as parts of 1 around 0, add to each colour; zeros for matrices that are not made of such factors.</summary>
    internal static (double Ru, double Rv, double Gu, double Gv, double Bu, double Bv) Factors(int matrix, int primaries)
    {
        if (matrix == 8) return (-1, 1, 1, 0, -1, -1);
        if (LumaWeights(matrix, primaries) is not { } w) return default;
        double green = 1 - w.Red - w.Blue, rv = 2 * (1 - w.Red), bu = 2 * (1 - w.Blue);
        return (0, rv, -bu * w.Blue / green, -rv * w.Red / green, bu, 0);
    }

    private static int Sample(ArrayView<byte> planes, int at, int wide) => wide == 0 ? planes[at] : planes[2 * at] | planes[2 * at + 1] << 8;

    /// <summary>The chroma sample beside the nearest one, on the side the pixel lies; the nearest itself without subsampling and at the edge.</summary>
    private static int Beside(int near, int pixel, int subsampling, int count)
    {
        int step = subsampling == 0 ? 0 : (pixel & 1) == 0 ? -1 : 1;
        return IntrinsicMath.Clamp(near + step, 0, count - 1);
    }

    /// <summary>16 times the interpolated chroma.</summary>
    private static int Chroma(ArrayView<byte> planes, int nearRow, int farRow, int nearColumn, int farColumn, int wide)
        => 9 * Sample(planes, nearRow + nearColumn, wide) + 3 * (Sample(planes, nearRow + farColumn, wide) + Sample(planes, farRow + nearColumn, wide)) + Sample(planes, farRow + farColumn, wide);

    /// <summary>One colour, rounded to 2^-extra of an output step and clamped.</summary>
    private static int Colour(int y, int u, int v, int yHigh, int yLow, int uHigh, int uLow, int vHigh, int vLow, int extra, int max)
    {
        int low = y * yLow + u * uLow + v * vLow;
        int high = y * yHigh + u * uHigh + v * vHigh + (low >> 13);
        int value = (high + (4096 >> extra)) >> (13 - extra);
        return IntrinsicMath.Clamp(value, 0, max << extra);
    }

    /// <summary>A colour multiplied with alpha, divided by it and rounded.</summary>
    private static int Divide(int colour, int alpha, int max, int extra)
    {
        int c = IntrinsicMath.Min(colour, alpha << extra);
        uint divisor = (uint)(alpha << extra);
        return divisor == 0 ? 0 : (int)(((uint)c * (uint)max + (divisor >> 1)) / divisor);
    }

    /// <summary>Luma of pixel <paramref name="i"/>, and 16 times its chroma, interpolated.</summary>
    internal static void Samples(int i, ArrayView<byte> planes, AvifConvertArg a, out int y, out int u, out int v)
    {
        int py = i / a.Width, px = i - py * a.Width;
        int cx = px >> a.SubsamplingX, cy = py >> a.SubsamplingY;
        int farX = Beside(cx, px, a.SubsamplingX, a.ChromaWidth), farY = Beside(cy, py, a.SubsamplingY, a.ChromaHeight);
        int uPlane = a.Width * a.Height, vPlane = uPlane + a.ChromaWidth * a.ChromaHeight;
        int near = cy * a.ChromaWidth, far = farY * a.ChromaWidth;
        y = Sample(planes, i, a.Wide);
        u = Chroma(planes, uPlane + near, uPlane + far, cx, farX, a.Wide);
        v = Chroma(planes, vPlane + near, vPlane + far, cx, farX, a.Wide);
    }

    /// <summary>The alpha picture's value for pixel <paramref name="i"/>, 0 to <see cref="AvifConvertArg.Max"/>; that when there is none.</summary>
    internal static int Opaque(int i, ArrayView<byte> alpha, AvifConvertArg a)
    {
        int opaque = a.Max;
        if (a.Alpha != 0)
        {
            int s = Sample(alpha, i, a.AlphaWide) - a.AlphaBlack;
            opaque = (int)(((uint)IntrinsicMath.Clamp(s, 0, a.AlphaRange) * (uint)a.Max + (uint)(a.AlphaRange >> 1)) / (uint)a.AlphaRange);   // (16 bits times 16 bits, and a half of them, are below 2^32)
        }
        return opaque;
    }

    internal static void Write(ArrayView<byte> rgba, int i, int r, int g, int b, int opaque, int max)
    {
        if (max == 255)
        {
            int o = i * 4;
            rgba[o] = (byte)r;
            rgba[o + 1] = (byte)g;
            rgba[o + 2] = (byte)b;
            rgba[o + 3] = (byte)opaque;
        }
        else
        {
            int o = i * 8;
            rgba[o] = (byte)r;
            rgba[o + 1] = (byte)(r >> 8);
            rgba[o + 2] = (byte)g;
            rgba[o + 3] = (byte)(g >> 8);
            rgba[o + 4] = (byte)b;
            rgba[o + 5] = (byte)(b >> 8);
            rgba[o + 6] = (byte)opaque;
            rgba[o + 7] = (byte)(opaque >> 8);
        }
    }

    private static void ConvertKernel(Index1D index, ArrayView<byte> planes, ArrayView<byte> alpha, ArrayView<byte> rgba, AvifConvertArg a)
    {
        int i = index.X;
        Samples(i, planes, a, out int y, out int u, out int v);
        int r, g, b;
        if (a.Mode == 0)
        {
            int l = y - a.Black, cu = u - 16 * a.Middle, cv = v - 16 * a.Middle;
            r = Colour(l, cu, cv, a.YHigh, a.YLow, a.RuHigh, a.RuLow, a.RvHigh, a.RvLow, a.Extra, a.Max);
            g = Colour(l, cu, cv, a.YHigh, a.YLow, a.GuHigh, a.GuLow, a.GvHigh, a.GvLow, a.Extra, a.Max);
            b = Colour(l, cu, cv, a.YHigh, a.YLow, a.BuHigh, a.BuLow, a.BvHigh, a.BvLow, a.Extra, a.Max);
        }
        else if (a.Mode == 1)
        {
            r = Colour((v >> 4) - a.Black, 0, 0, a.YHigh, a.YLow, 0, 0, 0, 0, a.Extra, a.Max);
            g = Colour(y - a.Black, 0, 0, a.YHigh, a.YLow, 0, 0, 0, 0, a.Extra, a.Max);
            b = Colour((u >> 4) - a.Black, 0, 0, a.YHigh, a.YLow, 0, 0, 0, 0, a.Extra, a.Max);
        }
        else
        {
            int cg = (u >> 4) - a.Middle, co = (v >> 4) - a.Middle;
            int t = y - (cg >> 1);
            int blue = t - (co >> 1);
            int scale = (2 * a.Max) << a.Extra;
            r = (IntrinsicMath.Clamp(blue + co, 0, a.RgbMax) * scale + a.RgbMax) / (2 * a.RgbMax);
            g = (IntrinsicMath.Clamp(t + cg, 0, a.RgbMax) * scale + a.RgbMax) / (2 * a.RgbMax);
            b = (IntrinsicMath.Clamp(blue, 0, a.RgbMax) * scale + a.RgbMax) / (2 * a.RgbMax);
        }

        int opaque = Opaque(i, alpha, a);
        if (a.Alpha == 2)
        {
            r = Divide(r, opaque, a.Max, a.Extra);
            g = Divide(g, opaque, a.Max, a.Extra);
            b = Divide(b, opaque, a.Max, a.Extra);
        }

        Write(rgba, i, r, g, b, opaque, a.Max);
    }

    // ------------------------------------------------------------------
    // Place
    // ------------------------------------------------------------------

    /// <summary>The size a part of <paramref name="width"/> x <paramref name="height"/> has after turning it by an EXIF orientation.</summary>
    internal static (int Width, int Height) Turned(int width, int height, int orientation) => orientation >= 5 ? (height, width) : (width, height);

    /// <summary>
    /// Queue the copy of the part (<paramref name="x"/>, <paramref name="y"/>, <paramref name="width"/>, <paramref name="height"/>) of a picture whose rows have
    /// <paramref name="stride"/> pixels, turned as the EXIF orientation says (1 to 8).
    /// </summary>
    public void Place(ArrayView<byte> source, int stride, int x, int y, int width, int height, int orientation, ArrayView<byte> target, int bytesPerPixel)
    {
        // the source's pixel for the target's (0, 0), and the steps for a pixel to the right and one down
        bool right = orientation is 2 or 3 or 7 or 8, bottom = orientation is 3 or 4 or 6 or 7;
        int dx = right ? -1 : 1, dy = bottom ? -stride : stride;
        var (w, h) = Turned(width, height, orientation);
        _place(w * h, source, target, new AvifPlaceArg
        {
            From = (y + (bottom ? height - 1 : 0)) * stride + x + (right ? width - 1 : 0),
            StepX = orientation >= 5 ? dy : dx, StepY = orientation >= 5 ? dx : dy, Width = w, BytesPerPixel = bytesPerPixel,
        });
    }

    private static void PlaceKernel(Index1D index, ArrayView<byte> source, ArrayView<byte> target, AvifPlaceArg a)
    {
        int i = index.X;
        int y = i / a.Width, x = i - y * a.Width;
        int from = (a.From + x * a.StepX + y * a.StepY) * a.BytesPerPixel, to = i * a.BytesPerPixel;
        target[to] = source[from];
        target[to + 1] = source[from + 1];
        target[to + 2] = source[from + 2];
        target[to + 3] = source[from + 3];
        if (a.BytesPerPixel == 8)
        {
            target[to + 4] = source[from + 4];
            target[to + 5] = source[from + 5];
            target[to + 6] = source[from + 6];
            target[to + 7] = source[from + 7];
        }
    }
}

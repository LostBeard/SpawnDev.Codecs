// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The matrices of H.273 that cannot be undone without the transfer curve:
//   - 10 and 13, constant luminance: Y is the curve of the luminance itself, U and V are what blue and red have over it; green follows in linear light;
//   - 14, ICtCp, and 15, IPT-C2: the curves of L, M and S; red, green and blue follow in linear light.
// And 11, Y'D'zD'x (SMPTE ST 2085): it needs no curve, but red and blue take luma with factors of their own, which the usual kernel does not have.
//
// As with gain maps no kernel computes a power or a logarithm (see AvifToneMapper): the host makes a table of the light for 65536 values of the curve, between which the kernel goes on a
// line, and one of the light each output value begins at. Products and sums are rounded one by one, so that every backend writes the same picture.
//
// Pictures of 16 bits a sample (which sample transforms make) go through here with every matrix, without the curves: the integers of the usual kernel hold 12 bits.
//
// Values outside of 0 to 1, for which the curves are not defined, are cut off before a curve is used. For HLG the light is the scene's, as BT.2100 and H.273 have it (zimg takes the
// display's there, and BT.709's curve for constant luminance whatever the file says).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>What the Curved kernel needs to know beyond the planes.</summary>
public struct AvifCurvedArg
{
    /// <summary>0: constant luminance, 1: ICtCp and IPT-C2, 2: factors of luma, U and V, 3: YCgCo-R, whose integers are taken apart exactly.</summary>
    public int Kind;
    /// <summary>Where the table of the light output values begin at starts, and the largest of them: 65535 also for 8 bits when alpha is divided out.</summary>
    public int BeginAt, Top;
    /// <summary>One step of luma, and of sixteenths of chroma, as parts of 1.</summary>
    public float Luma, Chroma;
    /// <summary>Constant luminance: what U and V stand for below and above 0, and green's light from those of luma, red and blue.</summary>
    public float BlueBelow, BlueAbove, RedBelow, RedAbove, GreenOfLuma, GreenOfRed, GreenOfBlue;
    /// <summary>ICtCp: L, M and S from Ct and Cp (and all of I). IPT-C2: from P and T.</summary>
    public float Lt, Lp, Mt, Mp, St, Sp;
    /// <summary>The light of red, green and blue from those of L, M and S; with <see cref="Kind"/> 2 the factors of luma, U and V.</summary>
    public float Rl, Rm, Rs, Gl, Gm, Gs, Bl, Bm, Bs;
}

internal sealed class AvifCurvedKernel : IDisposable
{
    private const int Values = 65536;
    private readonly Accelerator _accelerator;
    private readonly StageBuffer<float> _tables;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<byte>, AvifConvertArg, AvifCurvedArg> _curved = null!;
    private Task? _kernelsLoad;
    private (int, int) _tablesOf;

    public AvifCurvedKernel(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _tables = new StageBuffer<float>(accelerator);
    }

    /// <summary>Whether a matrix needs the curves.</summary>
    private static bool NeedsCurve(int matrix) => matrix is 10 or 13 or 14 or 15;

    /// <summary>Whether a matrix is undone here at every depth.</summary>
    public static bool Takes(int matrix) => matrix == 11 || NeedsCurve(matrix);

    /// <summary>Whether a picture is converted here: for its matrix, or for its 16 bits. (Without chroma, and with planes that are red, green and blue, the usual kernel does it.)</summary>
    public static bool Takes(int matrix, Video.Av1.Decoder.Av1PictureFormat picture) => !picture.Monochrome && matrix != 0 && (Takes(matrix) || picture.BitDepth > 12);

    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, async () => _curved = await _accelerator.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<byte>, AvifConvertArg, AvifCurvedArg>(CurvedKernel));
        return _kernelsLoad;
    }

    /// <summary>The curve a matrix goes with when the file does not say: BT.2020's for its constant luminance, PQ for ICtCp and IPT-C2, else sRGB's.</summary>
    private static int CurveOf(int matrix, int transfer) => transfer != 2 ? transfer : matrix == 10 ? 14 : matrix is 14 or 15 ? 16 : 13;

    /// <summary>Queue the conversion of tight planes to RGBA, like <see cref="AvifPixelKernels.Convert"/>. The kernel is loaded.</summary>
    /// <param name="planes">Y, U and V.</param>
    /// <param name="alpha">The luma plane of the alpha picture, or any view.</param>
    /// <param name="rgba">The output.</param>
    /// <param name="arg">What <see cref="AvifPixelKernels.Arguments"/> gives.</param>
    /// <param name="format">The planes.</param>
    /// <param name="fullRange">Black is 0.</param>
    /// <param name="matrix">H.273's matrix, not 0.</param>
    /// <param name="primaries">H.273's primaries.</param>
    /// <param name="transfer">H.273's transfer curve.</param>
    public void Convert(ArrayView<byte> planes, ArrayView<byte> alpha, ArrayView<byte> rgba, AvifConvertArg arg, Video.Av1.Decoder.Av1PictureFormat format, bool fullRange, int matrix, int primaries, int transfer)
    {
        int curve = CurveOf(matrix, transfer);
        if (NeedsCurve(matrix) && AvifCurves.Signal(curve, 1) is null) throw new NotSupportedException($"AVIF: the transfer curve {curve} of H.273 is not known here, and the matrix {matrix} needs it.");
        int d = format.BitDepth, top = (1 << d) - 1;
        var c = new AvifCurvedArg
        {
            Kind = matrix is 14 or 15 ? 1 : matrix is 10 or 13 ? 0 : matrix is 16 or 17 ? 3 : 2, BeginAt = Values, Top = arg.Alpha == 2 ? 65535 : arg.Max,
            Luma = (float)(1.0 / (fullRange ? top : 219 << (d - 8))), Chroma = (float)(1.0 / (16.0 * (fullRange ? top : 224 << (d - 8)))),
        };
        if (matrix == 8) c.Chroma = c.Luma / 16;
        if (matrix == 11)
        {
            // H.273, equations 76 to 78: Y is green, U = (0.986566 blue - Y) / 2, V = (red - 0.991902 Y) / 2
            (c.Rl, c.Rs, c.Gl, c.Bl, c.Bm) = (0.991902f, 2, 1, (float)(1 / 0.986566), (float)(2 / 0.986566));
        }
        else if (c.Kind == 2)
        {
            (c.Rl, c.Gl, c.Bl) = (1, 1, 1);
            var (ru, rv, gu, gv, bu, bv) = AvifPixelKernels.Factors(matrix, primaries);
            (c.Rm, c.Rs, c.Gm, c.Gs, c.Bm, c.Bs) = ((float)ru, (float)rv, (float)gu, (float)gv, (float)bu, (float)bv);
        }
        else if (c.Kind == 3) c.Luma = (float)(1.0 / arg.RgbMax);
        else if (c.Kind == 1)
        {
            // H.273, over 4096: equations 14 to 16 and 79 to 84 for ICtCp (BT.2100, tables 6 and 7), 17 to 19 and 85 to 87 for IPT-C2
            double[] m = AvifCurves.Inverse(matrix == 15 ? new double[] { 1638, 1638, 820, 18248, -19870, 1622, 3300, 1463, -4763 } : curve == 18 ? new double[] { 2048, 2048, 0, 3625, -7465, 3840, 9500, -9212, -288 } : new double[] { 2048, 2048, 0, 6610, -13613, 7003, 17933, -17390, -543 });
            double[] rgb = AvifCurves.Inverse(matrix == 15 ? new double[] { 1747, 2169, 180, 673, 3029, 394, 50, 207, 3839 } : new double[] { 1688, 2146, 262, 683, 2951, 462, 99, 309, 3688 });
            (c.Lt, c.Lp, c.Mt, c.Mp, c.St, c.Sp) = ((float)(4096 * m[1]), (float)(4096 * m[2]), (float)(4096 * m[4]), (float)(4096 * m[5]), (float)(4096 * m[7]), (float)(4096 * m[8]));
            (c.Rl, c.Rm, c.Rs) = ((float)(4096 * rgb[0]), (float)(4096 * rgb[1]), (float)(4096 * rgb[2]));
            (c.Gl, c.Gm, c.Gs) = ((float)(4096 * rgb[3]), (float)(4096 * rgb[4]), (float)(4096 * rgb[5]));
            (c.Bl, c.Bm, c.Bs) = ((float)(4096 * rgb[6]), (float)(4096 * rgb[7]), (float)(4096 * rgb[8]));
        }
        else
        {
            var (red, blue) = (matrix == 10 ? AvifPixelKernels.LumaWeights(9, 9) : AvifPixelKernels.LumaWeights(12, primaries))
                ?? throw new NotSupportedException($"AVIF: the primaries {primaries} of H.273 are not known here, and the matrix {matrix} needs them.");
            double Curve(double light) => AvifCurves.Stored(curve, light);
            c.BlueBelow = (float)(2 * Curve(1 - blue));
            c.BlueAbove = (float)(2 * (1 - Curve(blue)));
            c.RedBelow = (float)(2 * Curve(1 - red));
            c.RedAbove = (float)(2 * (1 - Curve(red)));
            double green = 1 - red - blue;
            (c.GreenOfLuma, c.GreenOfRed, c.GreenOfBlue) = ((float)(1 / green), (float)(-red / green), (float)(-blue / green));
        }
        if (!NeedsCurve(matrix)) _tables.Ensure(1);
        else if (_tablesOf != (curve, c.Top))
        {
            _tablesOf = default;
            var host = new float[2 * Values];
            for (int k = 0; k < Values; k++) host[k] = (float)AvifCurves.Signal(curve, k / 65535.0)!.Value;
            for (int k = 1; k <= c.Top; k++) host[Values + k] = (float)AvifCurves.Signal(curve, (k - 0.5) / c.Top)!.Value;
            _tables.Ensure(host.Length).CopyFromCPU(host);
            _tablesOf = (curve, c.Top);
        }
        _curved(arg.Width * arg.Height, planes, alpha, _tables.View, rgba, arg, c);
    }

    private static float Inside(float v) => IntrinsicMath.Max(0f, IntrinsicMath.Min(v, 1f));

    /// <summary>The light of a value from 0 to 1.</summary>
    private static float Light(ArrayView<float> tables, float value, uint zero)
    {
        float at = ExactFloat.Mul(value, 65535f, zero);
        int whole = IntrinsicMath.Min((int)at, Values - 2);
        return AvifToneMapper.Between(tables[whole], tables[whole + 1], ExactFloat.Sub(at, whole, zero), zero);
    }

    private static int Rounded(float value, int top, uint zero) => (int)ExactFloat.Add(ExactFloat.Mul(value, top, zero), 0.5f, zero);

    /// <summary>A colour of 16 bits multiplied with alpha, divided by it.</summary>
    private static int Divide(int colour, int alpha, int max)
    {
        uint divisor = (uint)(max == 255 ? 257 * alpha : alpha), c = IntrinsicMath.Min((uint)colour, divisor);
        return divisor == 0 ? 0 : (int)((c * (uint)max + (divisor >> 1)) / divisor);
    }

    private static void CurvedKernel(Index1D index, ArrayView<byte> planes, ArrayView<byte> alpha, ArrayView<float> tables, ArrayView<byte> rgba, AvifConvertArg a, AvifCurvedArg c)
    {
        int i = index.X;
        uint zero = (uint)(a.Width >> 31);
        AvifPixelKernels.Samples(i, planes, a, out int y, out int u, out int v);
        float luma = ExactFloat.Mul(y - a.Black, c.Luma, zero), cu = ExactFloat.Mul(u - 16 * a.Middle, c.Chroma, zero), cv = ExactFloat.Mul(v - 16 * a.Middle, c.Chroma, zero);
        int r, g, b;
        if (c.Kind == 2)
        {
            r = Rounded(Inside(AvifToneMapper.Row(c.Rl, c.Rm, c.Rs, luma, cu, cv, zero)), c.Top, zero);
            g = Rounded(Inside(AvifToneMapper.Row(c.Gl, c.Gm, c.Gs, luma, cu, cv, zero)), c.Top, zero);
            b = Rounded(Inside(AvifToneMapper.Row(c.Bl, c.Bm, c.Bs, luma, cu, cv, zero)), c.Top, zero);
        }
        else if (c.Kind == 3)
        {
            int cg = (u >> 4) - a.Middle, co = (v >> 4) - a.Middle, t = y - (cg >> 1), low = t - (co >> 1);
            r = Rounded(Inside(ExactFloat.Mul(low + co, c.Luma, zero)), c.Top, zero);
            g = Rounded(Inside(ExactFloat.Mul(t + cg, c.Luma, zero)), c.Top, zero);
            b = Rounded(Inside(ExactFloat.Mul(low, c.Luma, zero)), c.Top, zero);
        }
        else if (c.Kind == 1)
        {
            float l = Light(tables, Inside(AvifToneMapper.Row(1f, c.Lt, c.Lp, luma, cu, cv, zero)), zero);
            float m = Light(tables, Inside(AvifToneMapper.Row(1f, c.Mt, c.Mp, luma, cu, cv, zero)), zero);
            float s = Light(tables, Inside(AvifToneMapper.Row(1f, c.St, c.Sp, luma, cu, cv, zero)), zero);
            r = AvifToneMapper.Stored(tables, c.BeginAt, AvifToneMapper.Row(c.Rl, c.Rm, c.Rs, l, m, s, zero), c.Top);
            g = AvifToneMapper.Stored(tables, c.BeginAt, AvifToneMapper.Row(c.Gl, c.Gm, c.Gs, l, m, s, zero), c.Top);
            b = AvifToneMapper.Stored(tables, c.BeginAt, AvifToneMapper.Row(c.Bl, c.Bm, c.Bs, l, m, s, zero), c.Top);
        }
        else
        {
            float blue = Inside(ExactFloat.Add(luma, ExactFloat.Mul(cu, cu <= 0f ? c.BlueBelow : c.BlueAbove, zero), zero));
            float red = Inside(ExactFloat.Add(luma, ExactFloat.Mul(cv, cv <= 0f ? c.RedBelow : c.RedAbove, zero), zero));
            r = Rounded(red, c.Top, zero);
            b = Rounded(blue, c.Top, zero);
            float light = AvifToneMapper.Row(c.GreenOfLuma, c.GreenOfRed, c.GreenOfBlue, Light(tables, Inside(luma), zero), Light(tables, red, zero), Light(tables, blue, zero), zero);
            g = AvifToneMapper.Stored(tables, c.BeginAt, light, c.Top);
        }

        int opaque = AvifPixelKernels.Opaque(i, alpha, a);
        if (a.Alpha == 2)
        {
            r = Divide(r, opaque, a.Max);
            g = Divide(g, opaque, a.Max);
            b = Divide(b, opaque, a.Max);
        }
        AvifPixelKernels.Write(rgba, i, r, g, b, opaque, a.Max);
    }

    public void Dispose() => _tables.Dispose();
}

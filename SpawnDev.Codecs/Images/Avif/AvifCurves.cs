// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The transfer curves and primaries of ITU-T H.273, in double precision, for the tables and matrices kernels work with. (The numbers with many digits make the two parts of a curve meet, as in
// libavif's colr.c, BSD 2-Clause, see NOTICE.md; H.273 gives them rounded.)

namespace SpawnDev.Codecs.Images.Avif;

internal static class AvifCurves
{
    private const double SdrWhite = 203, Alpha = 1.09929682680944, Beta = 0.018053968510807, SrgbAlpha = 1.0550107189475866, SrgbBeta = 0.0030412825601275209;

    /// <summary>The light a stored value (0 to 1) stands for by H.273's curve, 1 being the most it can (for PQ 10000 nits, for HLG the scene's light); null for a curve that is not known.</summary>
    public static double? Signal(int transfer, double v)
    {
        // (a curve is asked in the middle between two values too, so also just outside of 0 to 1)
        if (v <= 0) return transfer switch { 9 => 0.01 / 2, 10 => 0.00316227766 / 2, >= 1 and <= 18 and not 3 => 0, _ => null };   // (the logarithmic ones: the middle of what black stands for)
        switch (transfer)
        {
            case 1 or 6 or 11 or 12 or 14 or 15:   // BT.709 and those with its numbers
                return v < 4.5 * Beta ? v / 4.5 : Math.Pow((v + Alpha - 1) / Alpha, 1 / 0.45);
            case 2 or 13:   // sRGB; and what nobody has said, as browsers take it
                return v < 12.92 * SrgbBeta ? v / 12.92 : Math.Pow((v + SrgbAlpha - 1) / SrgbAlpha, 2.4);
            case 4: return Math.Pow(v, 2.2);
            case 5: return Math.Pow(v, 2.8);
            case 7: return v < 4 * 0.022821585529445 ? v / 4 : Math.Pow((v + 0.111572195921731) / 1.111572195921731, 1 / 0.45);
            case 8: return v;
            case 9: return Math.Pow(10, 2 * (v - 1));
            case 10: return Math.Pow(10, 2.5 * (v - 1));
            case 16:
            {
                double p = Math.Pow(v, 1 / 78.84375);
                return Math.Pow(Math.Max(p - 0.8359375, 0) / Math.Max(18.8515625 - 18.6875 * p, double.Epsilon), 1 / 0.1593017578125);
            }
            case 17: return Math.Pow(v, 2.6) * 52.37 / 48;
            case 18: return v <= 0.5 ? v * v / 3 : (Math.Exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12;
            default: return null;
        }
    }

    /// <summary>The value (0 to 1) whose <see cref="Signal"/> a light is.</summary>
    public static double Stored(int transfer, double light)
    {
        double low = 0, high = 1;
        for (int k = 0; k < 60; k++)
        {
            double middle = (low + high) / 2;
            if (Signal(transfer, middle) <= light) low = middle; else high = middle;
        }
        return low;
    }

    /// <summary>The light on the display, white of an SDR picture = 1 (203 nits, ITU-R BT.2408): PQ to 10000 nits, HLG on a display of 1000 nits (BT.2100, colour by colour).</summary>
    public static double? Light(int transfer, double v) => Signal(transfer, v) is not { } light ? null : transfer switch
    {
        16 => light * 10000 / SdrWhite,
        18 => Math.Pow(light, 1.2) * 1000 / SdrWhite,
        _ => light,
    };

    /// <summary>The matrix from linear light in one set of primaries to another, by way of XYZ with the white points adapted (Bradford), row by row; null for primaries that are not known.</summary>
    public static double[]? Primaries(int from, int to)
    {
        if (ToXyz(from) is not { } a || ToXyz(to) is not { } b) return null;
        return Times(Inverse(b), a);
    }

    private static double[]? ToXyz(int primaries)
    {
        if (AvifPixelKernels.Chromaticities(primaries) is not { } c) return null;
        var rgb = new[] { c[0].X, c[1].X, c[2].X, c[0].Y, c[1].Y, c[2].Y, 1 - c[0].X - c[0].Y, 1 - c[1].X - c[1].Y, 1 - c[2].X - c[2].Y };
        double[] white = { c[3].X / c[3].Y, 1, (1 - c[3].X - c[3].Y) / c[3].Y };
        double[] amounts = Times(Inverse(rgb), white);
        var xyz = new double[9];
        for (int k = 0; k < 9; k++) xyz[k] = rgb[k] * amounts[k % 3];
        double[] bradford = { 0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296 };
        double[] seen = Times(bradford, white), wanted = Times(bradford, new[] { 0.9642, 1.0, 0.8249 });
        var adapt = new double[9];
        for (int k = 0; k < 9; k++) adapt[k] = bradford[k] * wanted[k / 3] / seen[k / 3];
        return Times(Times(Inverse(bradford), adapt), xyz);
    }

    public static double[] Times(double[] a, double[] b)
    {
        int columns = b.Length / 3;
        var r = new double[3 * columns];
        for (int y = 0; y < 3; y++)
            for (int x = 0; x < columns; x++)
                for (int k = 0; k < 3; k++) r[y * columns + x] += a[3 * y + k] * b[k * columns + x];
        return r;
    }

    /// <summary>Of a matrix of 3x3, row by row.</summary>
    public static double[] Inverse(double[] m)
    {
        double Minor(int a, int b, int c, int d) => m[a] * m[d] - m[b] * m[c];
        var r = new[]
        {
            Minor(4, 5, 7, 8), -Minor(1, 2, 7, 8), Minor(1, 2, 4, 5), -Minor(3, 5, 6, 8), Minor(0, 2, 6, 8), -Minor(0, 2, 3, 5), Minor(3, 4, 6, 7), -Minor(0, 1, 6, 7), Minor(0, 1, 3, 4),
        };
        double all = m[0] * r[0] + m[1] * r[3] + m[2] * r[6];
        for (int k = 0; k < 9; k++) r[k] /= all;
        return r;
    }
}

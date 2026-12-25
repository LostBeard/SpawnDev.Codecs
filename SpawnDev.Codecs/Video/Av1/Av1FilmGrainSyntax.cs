// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// film_grain_params() of a frame header (AV1 specification 5.9.30), written; the reader is Av1FrameHeaderReader.ReadFilmGrainParams.

using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Film grain parameters as a frame header has them: what can be written, and when two frames have the same.</summary>
internal static class Av1FilmGrainSyntax
{
    public const int MostLumaPoints = 14, MostChromaPoints = 10;

    /// <summary>Parameters without an effect: no points, coefficients of 0.</summary>
    public static Av1FilmGrainParams NoGrain()
    {
        var g = new Av1FilmGrainParams { UpdateGrain = true };
        Array.Fill(g.ArCoeffsYPlus128, 128);
        Array.Fill(g.ArCoeffsCbPlus128, 128);
        Array.Fill(g.ArCoeffsCrPlus128, 128);
        return g;
    }

    /// <summary>Refuses what no header can say.</summary>
    public static void Check(Av1FilmGrainParams g)
    {
        ArgumentNullException.ThrowIfNull(g);
        Points("luma", g.NumYPoints, MostLumaPoints, g.PointYValue, g.PointYScaling);
        Points("Cb", g.NumCbPoints, MostChromaPoints, g.PointCbValue, g.PointCbScaling);
        Points("Cr", g.NumCrPoints, MostChromaPoints, g.PointCrValue, g.PointCrScaling);
        if (g.ChromaScalingFromLuma && g.NumCbPoints + g.NumCrPoints != 0) throw new ArgumentException("Film grain whose chroma goes by luma's points (ChromaScalingFromLuma) has none for chroma.");
        Range("GrainSeed", g.GrainSeed, 65535);
        Range("GrainScalingMinus8", g.GrainScalingMinus8, 3);
        Range("ArCoeffLag", g.ArCoeffLag, 3);
        Range("ArCoeffShiftMinus6", g.ArCoeffShiftMinus6, 3);
        Range("GrainScaleShift", g.GrainScaleShift, 3);
        foreach (int value in new[] { g.CbMult, g.CbLumaMult, g.CrMult, g.CrLumaMult }) Range("a factor of chroma", value, 255);
        foreach (int value in new[] { g.CbOffset, g.CrOffset }) Range("an offset of chroma", value, 511);
        int n = LumaCoefficients(g);
        foreach (var (plus128, count) in new[] { (g.ArCoeffsYPlus128, n), (g.ArCoeffsCbPlus128, n + 1), (g.ArCoeffsCrPlus128, n + 1) })
        {
            if (plus128.Length < count) throw new ArgumentException($"Film grain with an ArCoeffLag of {g.ArCoeffLag} needs {count} coefficients.");
            for (int k = 0; k < count; k++) Range("a coefficient plus 128", plus128[k], 255);
        }

        static void Range(string what, int value, int most)
        {
            if (value < 0 || value > most) throw new ArgumentException($"Film grain: {what} is 0 to {most}, not {value}.");
        }
        static void Points(string what, int count, int most, int[] values, int[] scalings)
        {
            Range($"the number of {what} points", count, Math.Min(most, Math.Min(values.Length, scalings.Length)));
            for (int k = 0; k < count; k++)
            {
                Range($"a {what} point", values[k], 255);
                Range($"a {what} point's scaling", scalings[k], 255);
                if (k > 0 && values[k] <= values[k - 1]) throw new ArgumentException($"Film grain: the {what} points go up, and {values[k]} follows {values[k - 1]}.");
            }
        }
    }

    /// <summary>Refuses what pictures of a chroma format cannot have. (Without chroma, what is said of it is left out.)</summary>
    public static void CheckFor(Av1FilmGrainParams g, bool monochrome, ChromaSampling chroma)
    {
        if (!g.ApplyGrain || monochrome || chroma != ChromaSampling.Yuv420) return;
        if (g.NumYPoints == 0 && g.NumCbPoints + g.NumCrPoints != 0) throw new ArgumentException("Film grain of 4:2:0 pictures has none in chroma alone: it needs points for luma.");
        if (g.NumCbPoints == 0 != (g.NumCrPoints == 0)) throw new ArgumentException("Film grain of 4:2:0 pictures is in both chroma planes or in none.");
    }

    /// <summary>Everything but the seed is the same: a frame can take the parameters over from the other.</summary>
    public static bool Same(Av1FilmGrainParams a, Av1FilmGrainParams b)
    {
        int n = LumaCoefficients(a);
        return a.ApplyGrain == b.ApplyGrain && a.ChromaScalingFromLuma == b.ChromaScalingFromLuma && a.OverlapFlag == b.OverlapFlag && a.ClipToRestrictedRange == b.ClipToRestrictedRange
            && (a.NumYPoints, a.NumCbPoints, a.NumCrPoints) == (b.NumYPoints, b.NumCbPoints, b.NumCrPoints)
            && (a.GrainScalingMinus8, a.ArCoeffLag, a.ArCoeffShiftMinus6, a.GrainScaleShift) == (b.GrainScalingMinus8, b.ArCoeffLag, b.ArCoeffShiftMinus6, b.GrainScaleShift)
            && (a.CbMult, a.CbLumaMult, a.CbOffset) == (b.CbMult, b.CbLumaMult, b.CbOffset) && (a.CrMult, a.CrLumaMult, a.CrOffset) == (b.CrMult, b.CrLumaMult, b.CrOffset)
            && First(a.PointYValue, b.PointYValue, a.NumYPoints) && First(a.PointYScaling, b.PointYScaling, a.NumYPoints)
            && First(a.PointCbValue, b.PointCbValue, a.NumCbPoints) && First(a.PointCbScaling, b.PointCbScaling, a.NumCbPoints)
            && First(a.PointCrValue, b.PointCrValue, a.NumCrPoints) && First(a.PointCrScaling, b.PointCrScaling, a.NumCrPoints)
            && First(a.ArCoeffsYPlus128, b.ArCoeffsYPlus128, n) && First(a.ArCoeffsCbPlus128, b.ArCoeffsCbPlus128, n + 1) && First(a.ArCoeffsCrPlus128, b.ArCoeffsCrPlus128, n + 1);

        static bool First(int[] x, int[] y, int count) => x.AsSpan(0, count).SequenceEqual(y.AsSpan(0, count));
    }

    private static int LumaCoefficients(Av1FilmGrainParams g) => 2 * g.ArCoeffLag * (g.ArCoeffLag + 1);

    /// <summary>
    /// film_grain_params() of a frame that is shown now or later; null: it has no grain. <paramref name="from"/>: a slot among the frame's references with the
    /// <see cref="Same"/> parameters, which an inter frame then takes from there (-1: none).
    /// </summary>
    public static void Write(Av1BitWriter bw, Av1FilmGrainParams? grain, Av1SequenceHeader sh, bool interFrame, int from)
    {
        bw.WriteFlag(grain is { ApplyGrain: true });     // apply_grain
        if (grain is not { ApplyGrain: true } g) return;
        bw.WriteBits(g.GrainSeed, 16);                   // grain_seed
        if (interFrame) bw.WriteFlag(from < 0);          // update_grain
        if (interFrame && from >= 0)
        {
            bw.WriteBits(from, 3);                       // film_grain_params_ref_idx
            return;
        }
        Points(g.NumYPoints, g.PointYValue, g.PointYScaling);
        bool fromLuma = !sh.Monochrome && g.ChromaScalingFromLuma;
        if (!sh.Monochrome) bw.WriteFlag(fromLuma);      // chroma_scaling_from_luma
        bool chroma = !(sh.Monochrome || fromLuma || sh.SubsamplingX == 1 && sh.SubsamplingY == 1 && g.NumYPoints == 0);
        if (chroma)
        {
            Points(g.NumCbPoints, g.PointCbValue, g.PointCbScaling);
            Points(g.NumCrPoints, g.PointCrValue, g.PointCrScaling);
        }
        bool cb = chroma && g.NumCbPoints != 0, cr = chroma && g.NumCrPoints != 0;
        bw.WriteBits(g.GrainScalingMinus8, 2);
        bw.WriteBits(g.ArCoeffLag, 2);
        int n = LumaCoefficients(g), ofChroma = g.NumYPoints != 0 ? n + 1 : n;
        if (g.NumYPoints != 0) Coefficients(g.ArCoeffsYPlus128, n);
        if (fromLuma || cb) Coefficients(g.ArCoeffsCbPlus128, ofChroma);
        if (fromLuma || cr) Coefficients(g.ArCoeffsCrPlus128, ofChroma);
        bw.WriteBits(g.ArCoeffShiftMinus6, 2);
        bw.WriteBits(g.GrainScaleShift, 2);
        if (cb) Factors(g.CbMult, g.CbLumaMult, g.CbOffset);
        if (cr) Factors(g.CrMult, g.CrLumaMult, g.CrOffset);
        bw.WriteFlag(g.OverlapFlag);
        bw.WriteFlag(g.ClipToRestrictedRange);

        void Points(int count, int[] values, int[] scalings)
        {
            bw.WriteBits(count, 4);
            for (int k = 0; k < count; k++)
            {
                bw.WriteBits(values[k], 8);
                bw.WriteBits(scalings[k], 8);
            }
        }
        void Coefficients(int[] plus128, int count)
        {
            for (int k = 0; k < count; k++) bw.WriteBits(plus128[k], 8);
        }
        void Factors(int own, int luma, int offset)
        {
            bw.WriteBits(own, 8);
            bw.WriteBits(luma, 8);
            bw.WriteBits(offset, 9);
        }
    }
}

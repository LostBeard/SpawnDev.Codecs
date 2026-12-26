// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// The film grain an AV1 encoder's files ask players to add: libaom's grain table files (aom_dsp/grain_table.c, "filmgrn1") and its model of a camera's noise
// (examples/photon_noise_table.c), port of libaom v3.15.3, with the studio range, R, G and B as planes and the BT.1886 curve beside what that tool has.

using System.Globalization;
using System.Text;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Film grain of a stretch of time.</summary>
/// <param name="Start">Where it begins.</param>
/// <param name="End">Where it ends: a picture shown then has it no more.</param>
/// <param name="Grain">What it looks like. Its seed is that of a film's first picture; every other has one of its own.</param>
public sealed record Av1FilmGrainSegment(TimeSpan Start, TimeSpan End, Av1FilmGrainParams Grain);

/// <summary>
/// The film grain that players add to an AV1 film's pictures (<see cref="VideoFileEncodeOptions.Av1FilmGrain"/>), as libaom's tools write it into tables: one or several stretches of
/// time, each with its grain. The files hold only its description, a few bytes a picture; the grain itself is made by the decoder.
/// </summary>
public sealed class Av1FilmGrainTable
{
    private const string Magic = "filmgrn1";

    /// <summary>The stretches of time, in the order they are looked through: the first that has a picture's time gives its grain. A picture in none has no grain.</summary>
    public IReadOnlyList<Av1FilmGrainSegment> Segments { get; }

    /// <summary>A table of <paramref name="segments"/>.</summary>
    public Av1FilmGrainTable(IEnumerable<Av1FilmGrainSegment> segments)
    {
        Segments = segments.ToArray();
        foreach (var s in Segments) Av1FilmGrainSyntax.Check(s.Grain);
    }

    /// <summary>One grain for the whole film.</summary>
    public Av1FilmGrainTable(Av1FilmGrainParams grain) : this(new[] { new Av1FilmGrainSegment(TimeSpan.Zero, TimeSpan.MaxValue, grain) }) { }

    /// <summary>The grain of picture <paramref name="picture"/> of a film, shown at <paramref name="time"/>, with a seed of its own; null: none.</summary>
    internal Av1FilmGrainParams? At(TimeSpan time, long picture)
    {
        foreach (var s in Segments)
        {
            if (time < s.Start || time >= s.End) continue;
            if (!s.Grain.ApplyGrain) return null;
            var grain = s.Grain.Clone();
            grain.GrainSeed = Seed(grain.GrainSeed, picture);
            return grain;
        }
        return null;
    }

    /// <summary>libaom's seeds: 3381 more for every picture, and 7391 instead of 0.</summary>
    internal static int Seed(int first, long picture)
    {
        int seed = (int)((first + 3381 * picture) & 0xFFFF);
        return seed != 0 ? seed : 7391;
    }

    // ------------------------------------------------------------------
    // libaom's table files
    // ------------------------------------------------------------------

    /// <summary>
    /// Reads a grain table: the text of a file as aomenc's <c>--film-grain-table</c> takes it, and as libaom's <c>photon_noise_table</c> and <c>noise_model</c> and other tools write it.
    /// </summary>
    /// <exception cref="InvalidDataException">The text is none, or says something no stream can hold.</exception>
    public static Av1FilmGrainTable Parse(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        string[] words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        int at = 0;
        if (words.Length == 0 || words[at++] != Magic) throw new InvalidDataException($"A film grain table begins with \"{Magic}\".");
        var segments = new List<Av1FilmGrainSegment>();
        while (at < words.Length)
        {
            Expect("E");
            long start = Number(long.MinValue, long.MaxValue), end = Number(long.MinValue, long.MaxValue);
            bool apply = Number(0, 1) != 0;
            int seed = (int)Number(short.MinValue, ushort.MaxValue) & 0xFFFF;
            Av1FilmGrainParams grain;
            if (Number(0, 1) != 0)
            {
                grain = Av1FilmGrainSyntax.NoGrain();
                Expect("p");
                grain.ArCoeffLag = Int(0, 3); grain.ArCoeffShiftMinus6 = Int(6, 9) - 6; grain.GrainScaleShift = Int(0, 3); grain.GrainScalingMinus8 = Int(8, 11) - 8;
                grain.ChromaScalingFromLuma = Int(0, 1) != 0; grain.OverlapFlag = Int(0, 1) != 0;
                grain.CbMult = Int(0, 255); grain.CbLumaMult = Int(0, 255); grain.CbOffset = Int(0, 511);
                grain.CrMult = Int(0, 255); grain.CrLumaMult = Int(0, 255); grain.CrOffset = Int(0, 511);
                grain.NumYPoints = Points("sY", Av1FilmGrainSyntax.MostLumaPoints, grain.PointYValue, grain.PointYScaling);
                grain.NumCbPoints = Points("sCb", Av1FilmGrainSyntax.MostChromaPoints, grain.PointCbValue, grain.PointCbScaling);
                grain.NumCrPoints = Points("sCr", Av1FilmGrainSyntax.MostChromaPoints, grain.PointCrValue, grain.PointCrScaling);
                int n = 2 * grain.ArCoeffLag * (grain.ArCoeffLag + 1);
                Coefficients("cY", n, grain.ArCoeffsYPlus128);
                Coefficients("cCb", n + 1, grain.ArCoeffsCbPlus128);
                Coefficients("cCr", n + 1, grain.ArCoeffsCrPlus128);
            }
            else if (segments.Count > 0) grain = segments[^1].Grain.Clone();   // as in the stretch before
            else if (!apply) grain = Av1FilmGrainSyntax.NoGrain();
            else throw new InvalidDataException("A film grain table's first entry has no parameters.");
            grain.ApplyGrain = apply;
            grain.GrainSeed = seed;
            try { Av1FilmGrainSyntax.Check(grain); }
            catch (ArgumentException e) { throw new InvalidDataException($"Film grain table, entry {segments.Count + 1}: {e.Message}", e); }
            segments.Add(new(TimeSpan.FromTicks(start), TimeSpan.FromTicks(end), grain));   // (both count 10,000,000 a second)
        }
        return new(segments);

        void Expect(string word)
        {
            string found = at < words.Length ? words[at++] : "the end";
            if (found != word) throw new InvalidDataException($"Film grain table: \"{word}\" expected, {found} found (word {at}).");
        }
        long Number(long least, long most)
        {
            string found = at < words.Length ? words[at++] : "the end";
            return long.TryParse(found, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long value) && value >= least && value <= most ? value
                : throw new InvalidDataException($"Film grain table: a number from {least} to {most} expected, {found} found (word {at}).");
        }
        int Int(int least, int most) => (int)Number(least, most);
        int Points(string word, int most, int[] values, int[] scalings)
        {
            Expect(word);
            int n = Int(0, most);
            for (int k = 0; k < n; k++) (values[k], scalings[k]) = (Int(0, 255), Int(0, 255));
            return n;
        }
        void Coefficients(string word, int n, int[] plus128)
        {
            Expect(word);
            for (int k = 0; k < n; k++) plus128[k] = Int(-128, 127) + 128;
        }
    }

    /// <summary>The table as libaom's tools write it, for <see cref="Parse"/> and aomenc's <c>--film-grain-table</c>.</summary>
    public override string ToString()
    {
        var text = new StringBuilder(Magic).Append('\n');
        foreach (var (start, end, g) in Segments)
        {
            int n = 2 * g.ArCoeffLag * (g.ArCoeffLag + 1);
            text.Append(CultureInfo.InvariantCulture, $"E {start.Ticks} {end.Ticks} {(g.ApplyGrain ? 1 : 0)} {g.GrainSeed} 1\n");
            text.Append(CultureInfo.InvariantCulture, $"\tp {g.ArCoeffLag} {g.ArCoeffShiftMinus6 + 6} {g.GrainScaleShift} {g.GrainScalingMinus8 + 8} {(g.ChromaScalingFromLuma ? 1 : 0)} {(g.OverlapFlag ? 1 : 0)}");
            text.Append(CultureInfo.InvariantCulture, $" {g.CbMult} {g.CbLumaMult} {g.CbOffset} {g.CrMult} {g.CrLumaMult} {g.CrOffset}\n");
            Points("sY", g.NumYPoints, g.PointYValue, g.PointYScaling, " ");
            Points("sCb", g.NumCbPoints, g.PointCbValue, g.PointCbScaling, "");
            Points("sCr", g.NumCrPoints, g.PointCrValue, g.PointCrScaling, "");
            Coefficients("cY", n, g.ArCoeffsYPlus128);
            Coefficients("cCb", n + 1, g.ArCoeffsCbPlus128);
            Coefficients("cCr", n + 1, g.ArCoeffsCrPlus128);
        }
        return text.ToString();

        void Points(string word, int count, int[] values, int[] scalings, string gap)
        {
            text.Append(CultureInfo.InvariantCulture, $"\t{word} {count}{gap}");
            for (int k = 0; k < count; k++) text.Append(CultureInfo.InvariantCulture, $" {values[k]} {scalings[k]}");
            text.Append('\n');
        }
        void Coefficients(string word, int count, int[] plus128)
        {
            text.Append('\t').Append(word);
            for (int k = 0; k < count; k++) text.Append(CultureInfo.InvariantCulture, $" {plus128[k] - 128}");
            text.Append('\n');
        }
    }

    // ------------------------------------------------------------------
    // A camera's noise
    // ------------------------------------------------------------------

    /// <summary>
    /// The noise of a camera with a 35 mm sensor at a sensitivity of ISO <paramref name="iso"/>, exposed as its meter says: what the light itself, the sensor's unevenness and its reading add,
    /// each brightness as much as it would have. It goes by the whole picture, so that a film looks as noisy in every size. libaom's <c>photon_noise_table</c> gives the same table for
    /// the curves it knows and the full range.
    /// </summary>
    /// <param name="iso">100 to 400 is hardly seen, 1600 plainly, 6400 and more is strong.</param>
    /// <param name="width">The picture's width in pixels.</param>
    /// <param name="height">And its height.</param>
    /// <param name="transferCharacteristics">
    /// The samples' curve in ITU-T H.273's count: 13 sRGB, 16 PQ, 18 HLG, 4 and 5 gamma 2.2 and 2.8, 8 linear; 1, 6, 14, 15 and 2 (not named) count as BT.1886, gamma 2.4, as displays show them.
    /// </param>
    /// <param name="fullRange">The samples go from 0 to 255 and not from 16 to 235.</param>
    /// <param name="rgb">The planes are G, B and R (H.273's matrix 0): each gets noise of its own. With YUV only luma has it.</param>
    public static Av1FilmGrainTable PhotonNoise(int iso, int width, int height, int transferCharacteristics = 13, bool fullRange = true, bool rgb = false)
    {
        if (iso < 1) throw new ArgumentOutOfRangeException(nameof(iso), iso, "An ISO sensitivity is positive.");
        if (width < 1) throw new ArgumentOutOfRangeException(nameof(width), width, "1 or more.");
        if (height < 1) throw new ArgumentOutOfRangeException(nameof(height), height, "1 or more.");
        var curve = CurveOf(transferCharacteristics) ?? throw new ArgumentOutOfRangeException(nameof(transferCharacteristics), transferCharacteristics, "There is no noise model for this curve.");
        // photons a lx s and square micrometre of a light as the day's; what of them a sensor of the 2010s counts, colour filters included; how uneven its pixels are; electrons its reading adds
        const float photons = 11260, efficiency = 0.20f, unevenness = 0.005f, reading = 1.5f;
        float exposure = 10f / iso, area = 36000 * 24000f / ((float)width * height);   // lx s of a middle tone; square micrometres a pixel
        float most = efficiency * photons * exposure * area / curve.MidTone;           // electrons in a pixel of the brightest white

        var grain = Av1FilmGrainSyntax.NoGrain();
        grain.ApplyGrain = true;
        grain.GrainSeed = 7391;
        grain.OverlapFlag = true;
        grain.ClipToRestrictedRange = !fullRange;
        grain.NumYPoints = Points(Av1FilmGrainSyntax.MostLumaPoints, grain.PointYValue, grain.PointYScaling);
        if (rgb)
        {
            grain.NumCbPoints = Points(Av1FilmGrainSyntax.MostChromaPoints, grain.PointCbValue, grain.PointCbScaling);
            grain.NumCrPoints = Points(Av1FilmGrainSyntax.MostChromaPoints, grain.PointCrValue, grain.PointCrScaling);
            grain.CbMult = grain.CrMult = 128 + 64;            // each by its own value: a factor of 1, nothing of the first plane's
            grain.CbLumaMult = grain.CrLumaMult = 128;
            grain.CbOffset = grain.CrOffset = 256;
        }
        return new(grain);

        int Points(int count, int[] values, int[] scalings)
        {
            for (int k = 0; k < count; k++)
            {
                float x = k / (count - 1f), linear = curve.ToLinear(x), electrons = most * linear;
                float noise = MathF.Sqrt(reading * reading + electrons + unevenness * unevenness * electrons * electrons) / most;
                float from = MathF.Max(0f, linear - 2 * noise), to = MathF.Min(1f, linear + 2 * noise);
                float coded = noise * ((curve.FromLinear(to) - curve.FromLinear(from)) / (to - from));
                float range = fullRange ? 255 : 219;
                values[k] = (int)MathF.Round((fullRange ? 0 : 16) + range * x, MidpointRounding.AwayFromZero);
                scalings[k] = (int)MathF.Min(255f, MathF.Round(range * 7.88f * coded, MidpointRounding.AwayFromZero));   // (the generator's numbers have a deviation of 1 / 7.88 in this unit)
            }
            return count;
        }
    }

    private sealed record Curve(Func<float, float> ToLinear, Func<float, float> FromLinear, float MidTone);

    private static Curve? CurveOf(int transfer) => transfer switch
    {
        1 or 2 or 6 or 14 or 15 => Gamma(2.4f),
        4 => Gamma(2.2f),
        5 => Gamma(2.8f),
        8 => new(x => x, x => x, 0.18f),
        13 => new(x => x <= 0.04045f ? x / 12.92f : MathF.Pow((x + 0.055f) / 1.055f, 2.4f), x => x <= 0.0031308f ? 12.92f * x : 1.055f * MathF.Pow(x, 1 / 2.4f) - 0.055f, 0.18f),
        16 => new(FromPq, ToPq, 26f / 10000),     // ITU-R BT.2408: 26 cd/m2 for a grey card
        18 => new(FromHlg, ToHlg, 26f / 1000),    // the light of a display of 1000 cd/m2
        _ => null,
    };

    private static Curve Gamma(float gamma) => new(x => MathF.Pow(x, gamma), x => MathF.Pow(x, 1 / gamma), 0.18f);

    private const float PqM1 = 2610f / 16384, PqM2 = 128 * 2523f / 4096, PqC1 = 3424f / 4096, PqC2 = 32 * 2413f / 4096, PqC3 = 32 * 2392f / 4096;
    private static float FromPq(float x)
    {
        float p = MathF.Pow(x, 1f / PqM2);
        return MathF.Pow(MathF.Max(0, p - PqC1) / (PqC2 - PqC3 * p), 1f / PqM1);
    }
    private static float ToPq(float x)
    {
        float p = MathF.Pow(x, PqM1);
        return MathF.Pow((PqC1 + PqC2 * p) / (1 + PqC3 * p), PqM2);
    }

    private const float HlgA = 0.17883277f, HlgB = 0.28466892f, HlgC = 0.55991073f;
    private static float FromHlg(float x) => MathF.Pow(x <= 0.5f ? x * x / 3 : (MathF.Exp((x - HlgC) / HlgA) + HlgB) / 12, 1.2f);
    private static float ToHlg(float x)
    {
        x = MathF.Pow(x, 1f / 1.2f);
        return x <= 1f / 12 ? MathF.Sqrt(3 * x) : HlgA * MathF.Log(12 * x - HlgB) + HlgC;
    }

    // ------------------------------------------------------------------
    // The encoders' options
    // ------------------------------------------------------------------

    /// <summary>The table an encoder's options ask for, checked against what its pictures are; null: no grain.</summary>
    internal static Av1FilmGrainTable? Of(int? iso, Av1FilmGrainTable? table, string isoName, string tableName, bool lossless, int width, int height, int transfer, bool fullRange, bool rgb,
        bool monochrome, ChromaSampling chroma)
    {
        if (iso == null && table == null) return null;
        if (iso != null && table != null) throw new ArgumentException($"{isoName} and {tableName} both say what the film grain is: set one of them.");
        if (lossless) throw new ArgumentException($"Lossless pictures come back exactly, film grain changes them: no {(iso != null ? isoName : tableName)} with them.");
        if (iso is < 1) throw new ArgumentOutOfRangeException(isoName, iso, "An ISO sensitivity is positive.");
        if (iso != null && CurveOf(transfer) == null) throw new ArgumentException($"There is no noise model for the transfer characteristics {transfer}: {tableName} takes any grain.");
        table ??= PhotonNoise(iso!.Value, width, height, transfer, fullRange, rgb);
        foreach (var s in table.Segments) Av1FilmGrainSyntax.CheckFor(s.Grain, monochrome, chroma);
        return table;
    }
}

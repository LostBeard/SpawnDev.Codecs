// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The windows the FLAC encoder analyses a block under before linear prediction (FlacEncodeOptions.Windows): every one libFLAC
// knows, with the same names, parameters and defaults. The host only turns them into rows of numbers; the window values are
// computed by FlacEncodeKernels.WindowKernel (pieces with cosine tapers) and ShapeKernel (the formulas).
//
// A window that covers a part of the block only (partial, subdivided) finds predictors that suit this part; the predictor
// that codes the whole block in the fewest bits is taken.

using System.Globalization;
using K = SpawnDev.Codecs.Audio.Flac.FlacEncodeKernels;

namespace SpawnDev.Codecs.Audio.Flac;

/// <summary>The kinds of <see cref="FlacWindow"/>.</summary>
public enum FlacWindowKind
{
    /// <summary>Flat with cosine tapers at both ends; the parameter is the tapered share of the block (0 to 1).</summary>
    Tukey,
    /// <summary>One flat window with tapers per part of the block, the parts overlapping.</summary>
    PartialTukey,
    /// <summary>One window per part: the whole block without this part.</summary>
    PunchoutTukey,
    /// <summary>The whole block, then the block in 2, 3, ... parts, each part alone and (from 3 parts on) everything but this part.</summary>
    SubdivideTukey,
    /// <summary>A Gaussian curve; the parameter is its standard deviation as a share of half the block (above 0, at most 0.5).</summary>
    Gauss,
    /// <summary>Two straight lines, 0 at the ends.</summary>
    Bartlett,
    /// <summary>Bartlett-Hann.</summary>
    BartlettHann,
    /// <summary>Blackman (0.42, 0.5, 0.08).</summary>
    Blackman,
    /// <summary>Blackman-Harris with 4 terms, side lobes of -92 dB.</summary>
    BlackmanHarris4Term92Db,
    /// <summary>Connes: the square of the Welch window.</summary>
    Connes,
    /// <summary>Flat top.</summary>
    Flattop,
    /// <summary>Hamming.</summary>
    Hamming,
    /// <summary>Hann.</summary>
    Hann,
    /// <summary>Kaiser-Bessel.</summary>
    KaiserBessel,
    /// <summary>Nuttall.</summary>
    Nuttall,
    /// <summary>No window.</summary>
    Rectangle,
    /// <summary>Two straight lines, not 0 at the ends.</summary>
    Triangle,
    /// <summary>A parabola.</summary>
    Welch,
}

/// <summary>A window for <see cref="FlacEncodeOptions.Windows"/>. <see cref="Parse"/> reads them as the flac tool's option -A writes them.</summary>
public sealed record FlacWindow
{
    /// <summary>Most rows of window values the windows of an encode may need together (a subdivided one needs several).</summary>
    public const int MaxRows = 200;

    /// <summary>The kind.</summary>
    public FlacWindowKind Kind { get; private init; }
    /// <summary>The tapered share (0 to 1) of the Tukey kinds, the standard deviation of <see cref="FlacWindowKind.Gauss"/>.</summary>
    public double Parameter { get; private init; }
    /// <summary>The parts of <see cref="FlacWindowKind.PartialTukey"/>, <see cref="FlacWindowKind.PunchoutTukey"/> and <see cref="FlacWindowKind.SubdivideTukey"/>.</summary>
    public int Parts { get; private init; } = 1;
    /// <summary>How far neighbouring parts overlap (0 to 0.99), for <see cref="FlacWindowKind.PartialTukey"/> and <see cref="FlacWindowKind.PunchoutTukey"/>.</summary>
    public double Overlap { get; private init; }

    private FlacWindow() { }

    /// <summary>A window without parameters.</summary>
    public static FlacWindow Of(FlacWindowKind kind) => kind switch
    {
        FlacWindowKind.Tukey => Tukey(),
        FlacWindowKind.Gauss or FlacWindowKind.PartialTukey or FlacWindowKind.PunchoutTukey or FlacWindowKind.SubdivideTukey =>
            throw new ArgumentException($"The window {kind} has parameters: use its own method.", nameof(kind)),
        _ when Enum.IsDefined(kind) => new FlacWindow { Kind = kind },
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    /// <summary>Flat with cosine tapers that take up <paramref name="taper"/> (0 to 1) of the block together.</summary>
    public static FlacWindow Tukey(double taper = 0.5) => new() { Kind = FlacWindowKind.Tukey, Parameter = Share(taper, nameof(taper)) };

    /// <summary>A Gaussian curve with this standard deviation, as a share of half the block (above 0, at most 0.5).</summary>
    public static FlacWindow Gauss(double deviation)
    {
        if (!(deviation > 0 && deviation <= 0.5)) throw new ArgumentOutOfRangeException(nameof(deviation), "The standard deviation is above 0 and at most 0.5.");
        return new FlacWindow { Kind = FlacWindowKind.Gauss, Parameter = deviation };
    }

    /// <summary>One window per part of the block. <paramref name="overlap"/> (0 to 0.99): of neighbouring parts; <paramref name="taper"/>: of each window.</summary>
    public static FlacWindow PartialTukey(int parts, double overlap = 0.1, double taper = 0.2) => InParts(FlacWindowKind.PartialTukey, parts, overlap, taper);

    /// <summary>One window per part of the block, over everything but this part. <paramref name="overlap"/> (0 to 0.99): of neighbouring parts; <paramref name="taper"/>: of each piece.</summary>
    public static FlacWindow PunchoutTukey(int parts, double overlap = 0.2, double taper = 0.2) => InParts(FlacWindowKind.PunchoutTukey, parts, overlap, taper);

    /// <summary>
    /// The whole block, then the block in 2, 3, ... <paramref name="parts"/> parts: each part alone, and from 3 parts on also everything but
    /// this part. The tapers take up <paramref name="taper"/> / <paramref name="parts"/> of each window.
    /// </summary>
    public static FlacWindow SubdivideTukey(int parts, double taper = 0.5)
    {
        if (parts is < 1 or > 13) throw new ArgumentOutOfRangeException(nameof(parts), "A subdivided window has 1 to 13 parts.");
        return new FlacWindow { Kind = FlacWindowKind.SubdivideTukey, Parts = parts, Parameter = Share(taper, nameof(taper)) };
    }

    private static FlacWindow InParts(FlacWindowKind kind, int parts, double overlap, double taper)
    {
        if (parts is < 1 or > MaxRows) throw new ArgumentOutOfRangeException(nameof(parts), $"A window has 1 to {MaxRows} parts.");
        if (!(overlap >= 0 && overlap <= 0.99)) throw new ArgumentOutOfRangeException(nameof(overlap), "The overlap is 0 to 0.99.");
        return new FlacWindow { Kind = kind, Parts = parts, Overlap = overlap, Parameter = Share(taper, nameof(taper)) };
    }

    private static double Share(double taper, string name) =>
        taper >= 0 && taper <= 1 ? taper : throw new ArgumentOutOfRangeException(name, "The tapered share is 0 to 1.");

    private static readonly Dictionary<string, FlacWindowKind> Names = new()
    {
        ["bartlett"] = FlacWindowKind.Bartlett, ["bartlett_hann"] = FlacWindowKind.BartlettHann, ["blackman"] = FlacWindowKind.Blackman,
        ["blackman_harris_4term_92db"] = FlacWindowKind.BlackmanHarris4Term92Db, ["connes"] = FlacWindowKind.Connes, ["flattop"] = FlacWindowKind.Flattop,
        ["gauss"] = FlacWindowKind.Gauss, ["hamming"] = FlacWindowKind.Hamming, ["hann"] = FlacWindowKind.Hann, ["kaiser_bessel"] = FlacWindowKind.KaiserBessel,
        ["nuttall"] = FlacWindowKind.Nuttall, ["rectangle"] = FlacWindowKind.Rectangle, ["triangle"] = FlacWindowKind.Triangle, ["tukey"] = FlacWindowKind.Tukey,
        ["partial_tukey"] = FlacWindowKind.PartialTukey, ["punchout_tukey"] = FlacWindowKind.PunchoutTukey, ["subdivide_tukey"] = FlacWindowKind.SubdivideTukey,
        ["welch"] = FlacWindowKind.Welch,
    };

    /// <summary>
    /// Windows from the text the flac tool's option -A takes: names separated by semicolons, parameters in parentheses separated by slashes, for
    /// example "tukey(0.5);partial_tukey(2);punchout_tukey(3/0.2/0.2);subdivide_tukey(3);gauss(0.2);welch".
    /// </summary>
    /// <exception cref="FormatException">A name or parameter is not one of a window's.</exception>
    public static IReadOnlyList<FlacWindow> Parse(string specification)
    {
        ArgumentNullException.ThrowIfNull(specification);
        var windows = new List<FlacWindow>();
        foreach (string text in specification.Split(';', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            int open = text.IndexOf('(');
            string name = open < 0 ? text : text[..open];
            if (!Names.TryGetValue(name, out var kind) || (open >= 0 && text[^1] != ')')) throw new FormatException($"\"{text}\" is not a window.");
            double[] p = [];
            if (open >= 0)
                p = text[(open + 1)..^1].Split('/').Select(v => double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) ? d
                    : throw new FormatException($"\"{v}\" in \"{text}\" is not a number.")).ToArray();
            int Parts() => p[0] >= 0 && p[0] <= MaxRows && p[0] == Math.Floor(p[0]) ? Math.Max(1, (int)p[0]) : throw new FormatException($"\"{text}\": {p[0]} parts.");
            try
            {
                windows.Add((kind, p.Length) switch
                {
                    (FlacWindowKind.Tukey, 1) => Tukey(p[0]),
                    (FlacWindowKind.Gauss, 1) => Gauss(p[0]),
                    (FlacWindowKind.PartialTukey, >= 1 and <= 3) => PartialTukey(Parts(), p.Length > 1 ? p[1] : 0.1, p.Length > 2 ? p[2] : 0.2),
                    (FlacWindowKind.PunchoutTukey, >= 1 and <= 3) => PunchoutTukey(Parts(), p.Length > 1 ? p[1] : 0.2, p.Length > 2 ? p[2] : 0.2),
                    (FlacWindowKind.SubdivideTukey, 1 or 2) => SubdivideTukey(Parts(), p.Length > 1 ? p[1] : 0.5),
                    (FlacWindowKind.Tukey or FlacWindowKind.Gauss or FlacWindowKind.PartialTukey or FlacWindowKind.PunchoutTukey or FlacWindowKind.SubdivideTukey, _) or (_, > 0) =>
                        throw new FormatException($"\"{text}\" has the wrong number of parameters."),
                    _ => Of(kind),
                });
            }
            catch (ArgumentException ex) { throw new FormatException($"\"{text}\": {ex.Message}", ex); }
        }
        if (windows.Count == 0) throw new FormatException("No window given.");
        return windows;
    }

    // ------------------------------------------------------------------ rows for the kernels

    /// <summary>A row of window values: one or two pieces (as shares of the block), a formula, or the difference of two rows.</summary>
    internal sealed record Row(int Kind, double Taper = 0, (double From, double To)[]? Pieces = null, double[]? Shape = null, int A = 0, int B = 0);

    /// <summary>The rows of all <paramref name="windows"/>, one per set of predictors.</summary>
    internal static List<Row> Rows(IReadOnlyList<FlacWindow> windows)
    {
        var rows = new List<Row>();
        foreach (var w in windows)
        {
            if (w is null) throw new ArgumentException("A window is null.", nameof(windows));
            switch (w.Kind)
            {
                case FlacWindowKind.Tukey:
                    rows.Add(new Row(K.KTaper, w.Parameter, [(0, 1)]));
                    break;
                case FlacWindowKind.PartialTukey or FlacWindowKind.PunchoutTukey:
                    if (w.Parts == 1) rows.Add(new Row(K.KTaper, w.Parameter, [(0, 1)]));
                    else
                    {
                        double extra = 1 / (1 - w.Overlap) - 1, units = w.Parts + extra;
                        for (int m = 0; m < w.Parts; m++)
                        {
                            double from = m / units, to = (m + 1 + extra) / units;
                            rows.Add(new Row(K.KTaper, w.Parameter, w.Kind == FlacWindowKind.PartialTukey ? [(from, to)] : [(0, from), (to, 1)]));
                        }
                    }
                    break;
                case FlacWindowKind.SubdivideTukey:
                    int root = rows.Count;
                    double taper = w.Parameter / w.Parts;
                    rows.Add(new Row(K.KTaper, taper, [(0, 1)]));
                    for (int depth = 2; depth <= w.Parts; depth++)
                        for (int m = 0; m < depth; m++)
                        {
                            rows.Add(new Row(K.KTaper, taper, [((double)m / depth, (double)(m + 1) / depth)]));
                            // everything but the part: the block's autocorrelation less the part's
                            if (depth > 2) rows.Add(new Row(K.KDifference, A: root, B: rows.Count - 1));
                        }
                    break;
                default:
                    rows.Add(new Row(K.KShape, Shape: Formula(w)));
                    break;
            }
        }
        if (rows.Count == 0) throw new ArgumentException("No window given.", nameof(windows));
        if (rows.Count > MaxRows) throw new ArgumentException($"The windows need {rows.Count} rows of values, more than {MaxRows}.", nameof(windows));
        return rows;
    }

    /// <summary>The numbers of <see cref="K.ShapeKernel"/>: cosine terms 0 to 4, factors of u and u^2 (u: distance from the middle, 1/2 at the ends), grid offset, form.</summary>
    private static double[] Formula(FlacWindow w) => w.Kind switch
    {
        FlacWindowKind.Bartlett => [1, 0, 0, 0, 0, -2, 0, 0, 0],
        FlacWindowKind.BartlettHann => [0.62, -0.38, 0, 0, 0, -0.48, 0, 0, 0],
        FlacWindowKind.Blackman => [0.42, -0.5, 0.08, 0, 0, 0, 0, 0, 0],
        FlacWindowKind.BlackmanHarris4Term92Db => [0.35875, -0.48829, 0.14128, -0.01168, 0, 0, 0, 0, 0],
        FlacWindowKind.Connes => [1, 0, 0, 0, 0, 0, -4, 0, 1],
        FlacWindowKind.Flattop => [0.21557895, -0.41663158, 0.277263158, -0.083578947, 0.006947368, 0, 0, 0, 0],
        FlacWindowKind.Gauss => [0, 0, 0, 0, 0, 0, -2 / (w.Parameter * w.Parameter), 0, 2],
        FlacWindowKind.Hamming => [0.54, -0.46, 0, 0, 0, 0, 0, 0, 0],
        FlacWindowKind.Hann => [0.5, -0.5, 0, 0, 0, 0, 0, 0, 0],
        FlacWindowKind.KaiserBessel => [0.402, -0.498, 0.098, -0.001, 0, 0, 0, 0, 0],
        FlacWindowKind.Nuttall => [0.3635819, -0.4891775, 0.1365995, -0.0106411, 0, 0, 0, 0, 0],
        FlacWindowKind.Rectangle => [1, 0, 0, 0, 0, 0, 0, 0, 0],
        FlacWindowKind.Triangle => [1, 0, 0, 0, 0, -2, 0, 1, 0],
        FlacWindowKind.Welch => [1, 0, 0, 0, 0, 0, -4, 0, 0],
        _ => throw new ArgumentOutOfRangeException(nameof(w)),
    };

    /// <summary>The rows as <see cref="K"/> reads them, for blocks of <paramref name="block"/> samples and a last one of <paramref name="last"/>; behind them the rows that are not differences.</summary>
    internal static (int[] Rows, double[] Shapes, int Direct) Tables(List<Row> rows, int block, int last)
    {
        var direct = Enumerable.Range(0, rows.Count).Where(r => rows[r].Kind != K.KDifference).ToArray();
        var ints = new int[rows.Count * K.RowInts + direct.Length];
        var shapes = new double[rows.Count * K.ShapeDoubles];
        for (int r = 0; r < rows.Count; r++)
        {
            var row = rows[r];
            int at = r * K.RowInts;
            ints[at + K.RKind] = row.Kind;
            ints[at + K.RA] = row.Kind == K.KDifference ? row.A : r;
            ints[at + K.RB] = row.B;
            row.Shape?.CopyTo(shapes, r * K.ShapeDoubles);
            foreach (var (n, to) in new[] { (block, at + K.RBlock), (last, at + K.RLast) })
            {
                ints[to + K.RangeEnd] = n;
                if (row.Pieces is not { } pieces) continue;
                int start = n, end = 0;
                for (int p = 0; p < 2; p++)
                {
                    // a second piece that is not there starts behind the block
                    int from = p < pieces.Length ? (int)(pieces[p].From * n) : n, until = p < pieces.Length ? (int)(pieces[p].To * n) : n;
                    int piece = to + (p == 0 ? K.Piece0 : K.Piece1);
                    ints[piece] = from;
                    ints[piece + 1] = until;
                    ints[piece + 2] = (int)(row.Taper / 2 * (until - from));
                    if (until <= from) continue;
                    start = Math.Min(start, from);
                    end = Math.Max(end, until);
                }
                ints[to + K.RangeStart] = Math.Min(start, end);
                ints[to + K.RangeEnd] = end;
            }
        }
        direct.CopyTo(ints, rows.Count * K.RowInts);
        return (ints, shapes, direct.Length);
    }
}

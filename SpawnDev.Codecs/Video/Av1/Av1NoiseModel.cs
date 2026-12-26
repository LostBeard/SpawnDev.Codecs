// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// What the noise of a film looks like, as AV1's film grain says it: libaom's noise model (aom_dsp/noise_model.c, port of libaom v3.15.3). The noise is an autoregressive process (each sample
// from its 24 neighbours above and before, chroma from luma too) whose strength goes by the brightness. The sums over the samples come from Av1DenoiseKernels, as exact integers; here are the
// small systems of equations over them, 25 unknowns at most, a few of them for a picture.

using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The noise model of a film, better known with every picture.</summary>
internal sealed class Av1NoiseModel
{
    /// <summary>How far the autoregression looks: 3 samples up, to the left and to the right.</summary>
    public const int Lag = 3;
    /// <summary>The neighbours that makes.</summary>
    public const int Neighbours = 24;
    /// <summary>Luma blocks of so many samples across and down are measured.</summary>
    public const int BlockSize = 32;
    /// <summary>A sample with everything it is compared with: its neighbours in reading order, itself, and the luma samples at its place (chroma only).</summary>
    public const int Entries = Neighbours + 2;
    /// <summary>The products of any two of them.</summary>
    public const int Products = Entries * (Entries + 1) / 2;

    /// <summary>Where the product of entries <paramref name="i"/> and <paramref name="j"/> is (<paramref name="i"/> not below <paramref name="j"/>).</summary>
    public static int ProductAt(int i, int j) => i * (i + 1) / 2 + j;

    /// <summary>The numbers of a block that tell whether it is flat (<see cref="Av1DenoiseKernels.FlatKernel"/>).</summary>
    public const int Features = 16;

    private const int Bins = 20;

    /// <summary>The noise of a block: how bright its luma is, and the variance of the noise in each plane (negative: too few samples).</summary>
    public readonly record struct BlockNoise(double Mean, double Y, double Cb, double Cr)
    {
        public double Of(int plane) => plane == 0 ? Y : plane == 1 ? Cb : Cr;
    }

    /// <summary>What a picture's noise was found to be.</summary>
    public enum Finding
    {
        /// <summary>Too little of the picture is flat, or it has no noise.</summary>
        Nothing,
        /// <summary>That of the pictures before, which is now known better.</summary>
        AsBefore,
        /// <summary>Another than before: the model begins again with it.</summary>
        Another,
    }

    /// <summary>Another noise is told as libaom tells it, by coefficients and strengths that differ by fixed amounts: so also by what chance does to weak noise. False: by what the difference means.</summary>
    public bool AsLibaom { get; init; }

    private readonly int _planes, _bitDepth, _chromaSamples;
    private readonly double _most;
    private readonly State[] _latest, _combined;

    /// <summary>A model of <paramref name="planes"/> planes (1: no chroma); <paramref name="chromaSamples"/> luma samples lie at one of chroma's.</summary>
    public Av1NoiseModel(int planes, int bitDepth, int chromaSamples)
    {
        (_planes, _bitDepth, _chromaSamples) = (planes, bitDepth, chromaSamples);
        _most = (1 << bitDepth) - 1;
        _latest = Enumerable.Range(0, planes).Select(c => new State(c > 0)).ToArray();
        _combined = Enumerable.Range(0, planes).Select(c => new State(c > 0)).ToArray();
    }

    /// <summary>The noise is known.</summary>
    public bool Known => _combined[0].Strength.Measurements > 0;

    /// <summary>The pictures it is known from.</summary>
    public int Pictures { get; private set; }

    // ------------------------------------------------------------------
    // Flat blocks
    // ------------------------------------------------------------------

    /// <summary>
    /// The blocks whose noise can be told from what the picture shows (aom_flat_block_finder_run): those with little gradient in any direction, and the tenth that looks flattest. Without the
    /// blocks that have no noise at all, which say nothing. <paramref name="features"/> are <see cref="Av1DenoiseKernels.FlatKernel"/>'s.
    /// </summary>
    public static bool[] FlatBlocks(ReadOnlySpan<int> features, int bitDepth)
    {
        int blocks = features.Length / Features;
        const int size = BlockSize, inner = (size - 2) * (size - 2);
        double most = (1 << bitDepth) - 1, unit = 1 / (most * most);
        const double least = 0.005 / (size * size);
        var flat = new bool[blocks];
        var scores = new float[blocks];
        for (int b = 0; b < blocks; b++)
        {
            var f = features.Slice(b * Features, Features);
            // the plane through the block's samples, by the distances from its middle in half samples: these are orthogonal to each other
            double middle = f[0] / (double)(size * size), acrossX = f[1] / (double)Spread(size), acrossY = f[2] / (double)Spread(size);
            // a gradient is half the difference of the samples on both sides, less what the plane has of it
            double stepX = 4 * acrossX, stepY = 4 * acrossY;
            double gxx = (Wide(f[10], f[11]) - 2 * stepX * f[8] + stepX * stepX * inner) / (4.0 * inner) * unit;
            double gyy = (Wide(f[12], f[13]) - 2 * stepY * f[9] + stepY * stepY * inner) / (4.0 * inner) * unit;
            double gxy = (Wide(f[14], f[15]) - stepY * f[8] - stepX * f[9] + stepX * stepY * inner) / (4.0 * inner) * unit;
            double mean = f[3] / (double)inner - middle;
            double squares = Wide(f[6], f[7]) - 2 * middle * f[3] - 2 * acrossX * f[4] - 2 * acrossY * f[5] + middle * middle * inner
                + (acrossX * acrossX + acrossY * acrossY) * (size - 2) * Odd(size - 2);
            double variance = (squares / inner - mean * mean) * unit;
            double trace = gxx + gyy, root = Math.Sqrt(Math.Max(0, trace * trace - 4 * (gxx * gyy - gxy * gxy)));
            double strongest = (trace + root) / 2, weakest = (trace - root) / 2, ratio = strongest / Math.Max(weakest, 1e-6);
            if (variance <= least) continue;
            flat[b] = trace < 0.15 / (32 * 32) && ratio < 1.25 && strongest < 0.08 / (32 * 32);
            double score = -6682 * variance - 0.2056 * ratio + 13087 * trace - 12434 * strongest + 2.5694;
            scores[b] = (float)(1 / (1 + Math.Exp(-Math.Clamp(score, -25, 100))));
        }
        var sorted = (float[])scores.Clone();
        Array.Sort(sorted);
        float bar = sorted[blocks * 90 / 100];
        for (int b = 0; b < blocks; b++) flat[b] |= scores[b] > 0 && scores[b] >= bar;
        return flat;
    }

    /// <summary>The sum of the squared odd numbers -(<paramref name="n"/> - 1) to <paramref name="n"/> - 1: distances from the middle of a row of <paramref name="n"/> samples, in half samples.</summary>
    private static double Odd(int n) => n * ((double)n * n - 1) / 3;

    /// <summary>The same over a square block.</summary>
    private static double Spread(int n) => n * Odd(n);

    /// <summary>A sum that the kernels keep in two ints: the lower 16 bits of all that was added, and what is above them.</summary>
    public static double Wide(int low, int high) => 65536.0 * high + low;

    // ------------------------------------------------------------------
    // A picture more
    // ------------------------------------------------------------------

    /// <summary>
    /// Takes the noise of a picture in (aom_noise_model_update). <paramref name="products"/>: for each plane the sums of <see cref="Products"/> products over the
    /// <paramref name="observations"/> samples that were looked at; <paramref name="blocks"/>: every flat block's noise.
    /// </summary>
    public Finding Add(double[][] products, long[] observations, IReadOnlyList<BlockNoise> blocks)
    {
        if (blocks.Count <= 1) return Finding.Nothing;
        bool another = false;
        for (int c = 0; c < _planes; c++)
        {
            State latest = _latest[c], combined = _combined[c];
            latest.Clear();
            latest.Observations = observations[c];
            Fill(latest, products[c], c > 0);
            if (!latest.Solve())
            {
                if (c == 0) return Finding.Nothing;
                latest.OnlyFromLuma();
            }
            foreach (var block in blocks)
            {
                double variance = block.Of(c);
                if (variance < 0) continue;
                // what comes with luma's noise is not chroma's own; some of its own it always has, the grain's makers cannot do without
                double fromLuma = c == 0 ? 0 : latest.Equations.X[Neighbours] * _latest[0].Gain * _latest[0].Strength.At(block.Mean, _most);
                double own = Math.Sqrt(Math.Max(variance / 16, variance - fromLuma * fromLuma));
                latest.Strength.Add(block.Mean, own / latest.Gain, _most);      // (the autoregression makes the noise stronger by the gain)
            }
            if (!latest.Strength.Solve()) return Finding.Nothing;
            if (c == 0 && Known) another = AsLibaom ? DiffersAsLibaomSays() : Differs();
            if (another) continue;
            combined.Observations += latest.Observations;
            combined.Equations.Add(latest.Equations);
            combined.Energy += latest.Energy;
            if (!combined.Solve() && c > 0) combined.OnlyFromLuma();
            combined.Strength.Add(latest.Strength);
            combined.Strength.Solve();
        }
        if (another)
            for (int c = 0; c < _planes; c++) _combined[c].CopyFrom(_latest[c]);
        Pictures = another ? 1 : Pictures + 1;
        return another ? Finding.Another : Finding.AsBefore;
    }

    private void Fill(State state, double[] products, bool chroma)
    {
        double unit = 1 / (_most * _most);
        var eq = state.Equations;
        for (int i = 0; i < eq.N; i++)
        {
            int row = i < Neighbours ? i : Neighbours + 1;
            double scale = i < Neighbours ? unit : unit / _chromaSamples;                       // (luma's sum and not its mean is what was multiplied)
            for (int j = 0; j <= i; j++)
                eq.A[i * eq.N + j] = eq.A[j * eq.N + i] = products[ProductAt(row, j < Neighbours ? j : Neighbours + 1)] * (j < Neighbours ? scale : scale / _chromaSamples);
            eq.B[i] = products[row > Neighbours ? ProductAt(row, Neighbours) : ProductAt(Neighbours, row)] * scale;
        }
        state.Energy = products[ProductAt(Neighbours, Neighbours)] * unit;
    }

    /// <summary>is_noise_model_different.</summary>
    private bool DiffersAsLibaomSays()
    {
        State latest = _latest[0], combined = _combined[0];
        double product = 0, first = 0, second = 0;
        for (int i = 0; i < Neighbours; i++)
        {
            double a = latest.Equations.X[i], b = combined.Equations.X[i];
            product += a * b;
            first += a * a;
            second += b * b;
        }
        if (product / (Math.Sqrt(first) * Math.Sqrt(second)) < 0.9) return true;
        var (difference, _, weight) = StrengthDifference();
        return difference * (1.0 / Bins) / weight > 0.005 * (1 << (_bitDepth - 8));
    }

    /// <summary>
    /// Whether the picture's noise is another than that of the pictures before: their autoregression leaves a twentieth more of its energy over than its own, or it is stronger or weaker by a fifth
    /// and more than can be seen, at brightnesses that both have. (Coefficients that come from few samples fit those best by chance: so many more may be left over.)
    /// </summary>
    private bool Differs()
    {
        State latest = _latest[0], combined = _combined[0];
        double chance = 3.0 * Neighbours * (1.0 / latest.Observations + 1.0 / combined.Observations);
        if (latest.LeftOver(combined.Equations.X) > (1.05 + chance) * latest.LeftOver(latest.Equations.X)) return true;
        var (difference, strength, weight) = StrengthDifference();
        return difference > strength / 5 + 0.1 * (1 << (_bitDepth - 8)) * weight;
    }

    /// <summary>How far the picture's strengths are from those before, those strengths, and the weights, all summed up over the brightnesses by how much of each there is.</summary>
    private (double Difference, double Strength, double Weight) StrengthDifference()
    {
        const int near = 2;      // a tenth of the range: how far a strength holds that was measured
        Equations latest = _latest[0].Strength.Equations, combined = _combined[0].Strength.Equations;
        double difference = 0, strength = 0, sum = 0;
        for (int j = 0; j < Bins; j++)
        {
            double there = latest.ColumnSum(j);
            if (!AsLibaom)
            {
                double before = 0;
                for (int k = Math.Max(0, j - near); k <= Math.Min(Bins - 1, j + near); k++) before += combined.ColumnSum(k);
                there = Math.Min(there, before);
            }
            double weight = Math.Sqrt(there);
            difference += weight * Math.Abs(latest.X[j] - combined.X[j]);
            strength += weight * combined.X[j];
            sum += weight;
        }
        return (difference, strength, sum);
    }

    // ------------------------------------------------------------------
    // As film grain
    // ------------------------------------------------------------------

    /// <summary>The model as film grain parameters (aom_noise_model_get_grain_parameters), with a seed of 7391. Null: it is not <see cref="Known"/>, or the noise is too weak for any.</summary>
    public Av1FilmGrainParams? Grain(bool fullRange = true)
    {
        if (!Known) return null;
        var g = Av1FilmGrainSyntax.NoGrain();
        g.ApplyGrain = true;
        g.GrainSeed = 7391;
        g.OverlapFlag = true;
        g.ClipToRestrictedRange = !fullRange;
        g.ArCoeffLag = Lag;

        // the strength by brightness: a few points with straight lines between them, in 8-bit samples
        var points = new List<(double X, double Y)>[_planes];
        double depth = 1 << (_bitDepth - 8), strongest = 1e-4;
        for (int c = 0; c < _planes; c++)
        {
            points[c] = _combined[c].Strength.Points(c == 0 ? Av1FilmGrainSyntax.MostLumaPoints : Av1FilmGrainSyntax.MostChromaPoints, _most)
                .Select(p => (Math.Min(255, p.X / depth), Math.Min(255, p.Y / depth))).ToList();
            foreach (var (_, y) in points[c]) strongest = Math.Max(strongest, y);
        }
        int bits = Math.Clamp((int)Math.Floor(Math.Log2(strongest) + 1), 2, 5);
        g.GrainScalingMinus8 = 5 + (8 - bits) - 8;
        bool any = false;
        g.NumYPoints = Take(0, g.PointYValue, g.PointYScaling);
        if (_planes > 1)
        {
            g.NumCbPoints = Take(1, g.PointCbValue, g.PointCbScaling);
            g.NumCrPoints = Take(2, g.PointCrValue, g.PointCrScaling);
        }
        if (!any) return null;

        // the autoregression's coefficients. How much of luma's noise is in chroma's is known between the noises as they are; here it is one between noises of strength 1
        double most = 1e-4, least = -1e-4, luma = _combined[0].Strength.Average();
        var fromLuma = new double[_planes];
        for (int c = 0; c < _planes; c++)
        {
            var x = _combined[c].Equations.X;
            for (int i = 0; i < Neighbours; i++) (most, least) = (Math.Max(most, x[i]), Math.Min(least, x[i]));
            if (c == 0) continue;
            double own = _combined[c].Strength.Average();
            fromLuma[c] = own > 1e-6 ? luma * x[Neighbours] / own : 0;
            (most, least) = (Math.Max(most, fromLuma[c]), Math.Min(least, fromLuma[c]));
        }
        int shift = Math.Clamp(7 - (int)Math.Max(1 + Math.Floor(Math.Log2(most)), Math.Ceiling(Math.Log2(-least))), 6, 9);
        g.ArCoeffShiftMinus6 = shift - 6;
        for (int c = 0; c < _planes; c++)
        {
            int[] plus128 = c == 0 ? g.ArCoeffsYPlus128 : c == 1 ? g.ArCoeffsCbPlus128 : g.ArCoeffsCrPlus128;
            for (int i = 0; i < Neighbours; i++) plus128[i] = Coefficient(_combined[c].Equations.X[i]);
            if (c > 0) plus128[Neighbours] = Coefficient(fromLuma[c]);
        }

        // chroma's strength goes by the luma at its place
        (g.CbMult, g.CbLumaMult, g.CbOffset) = (g.CrMult, g.CrLumaMult, g.CrOffset) = (128, 192, 256);
        return g;

        int Take(int c, int[] values, int[] scalings)
        {
            for (int k = 0; k < points[c].Count; k++)
            {
                values[k] = (int)(points[c][k].X + 0.5);
                scalings[k] = Math.Clamp((int)((1 << (8 - bits)) * points[c][k].Y + 0.5), 0, 255);
                any |= scalings[k] > 0;
            }
            return points[c].Count;
        }
        int Coefficient(double value) => Math.Clamp((int)Math.Round((1 << shift) * value, MidpointRounding.AwayFromZero), -128, 127) + 128;
    }

    // ------------------------------------------------------------------

    /// <summary>A x = b.</summary>
    private sealed class Equations(int unknowns)
    {
        public readonly int N = unknowns;
        public readonly double[] A = new double[unknowns * unknowns], B = new double[unknowns], X = new double[unknowns];

        public void Clear()
        {
            Array.Clear(A);
            Array.Clear(B);
            Array.Clear(X);
        }

        public void Add(Equations other)
        {
            for (int i = 0; i < A.Length; i++) A[i] += other.A[i];
            for (int i = 0; i < N; i++) B[i] += other.B[i];
        }

        public void CopyFrom(Equations other)
        {
            other.A.CopyTo(A, 0);
            other.B.CopyTo(B, 0);
            other.X.CopyTo(X, 0);
        }

        public double ColumnSum(int j)
        {
            double sum = 0;
            for (int i = 0; i < N; i++) sum += A[i * N + j];
            return sum;
        }

        public bool Solve() => Solve(A);

        /// <summary>linsolve (aom_dsp/mathutils.h): elimination with <paramref name="matrix"/> in the place of A; false: there is no one solution.</summary>
        public bool Solve(double[] matrix)
        {
            double[] a = (double[])matrix.Clone(), b = (double[])B.Clone();
            int n = N;
            for (int k = 0; k < n - 1; k++)
            {
                for (int i = n - 1; i > k; i--)      // the largest comes up to the diagonal
                {
                    if (!(Math.Abs(a[(i - 1) * n + k]) < Math.Abs(a[i * n + k]))) continue;
                    for (int j = 0; j < n; j++) (a[i * n + j], a[(i - 1) * n + j]) = (a[(i - 1) * n + j], a[i * n + j]);
                    (b[i], b[i - 1]) = (b[i - 1], b[i]);
                }
                for (int i = k; i < n - 1; i++)
                {
                    if (Math.Abs(a[k * n + k]) < 1e-16) return false;
                    double c = a[(i + 1) * n + k] / a[k * n + k];
                    for (int j = 0; j < n; j++) a[(i + 1) * n + j] -= c * a[k * n + j];
                    b[i + 1] -= c * b[k];
                }
            }
            for (int i = n - 1; i >= 0; i--)
            {
                if (Math.Abs(a[i * n + i]) < 1e-16) return false;
                double c = 0;
                for (int j = i + 1; j < n; j++) c += a[i * n + j] * X[j];
                X[i] = (b[i] - c) / a[i * n + i];
            }
            return X.All(double.IsFinite);
        }
    }

    /// <summary>How strong the noise is by the brightness (aom_noise_strength_solver): the deviation at 20 brightnesses, between which it goes straight, with as few bends as the blocks allow.</summary>
    private sealed class Strengths
    {
        public readonly Equations Equations = new(Bins);
        public int Measurements;
        private double _total;

        public void Clear()
        {
            Equations.Clear();
            (Measurements, _total) = (0, 0);
        }

        public void Add(Strengths other)
        {
            Equations.Add(other.Equations);
            Measurements += other.Measurements;
            _total += other._total;
        }

        public void CopyFrom(Strengths other)
        {
            Equations.CopyFrom(other.Equations);
            Measurements = other.Measurements;       // (as in aom_noise_model_save_latest, the total stays what it was: it only weighs an 8192nd)
        }

        private static (int Low, int High, double Part) Bin(double value, double most)
        {
            double bin = (Bins - 1) * Math.Clamp(value, 0, most) / most;
            int low = (int)Math.Floor(bin);
            return (low, Math.Min(Bins - 1, low + 1), bin - low);
        }

        public double At(double brightness, double most)
        {
            var (low, high, part) = Bin(brightness, most);
            return (1 - part) * Equations.X[low] + part * Equations.X[high];
        }

        public void Add(double brightness, double deviation, double most)
        {
            var (low, high, part) = Bin(brightness, most);
            var a = Equations.A;
            a[low * Bins + low] += (1 - part) * (1 - part);
            a[high * Bins + low] += part * (1 - part);
            a[high * Bins + high] += part * part;
            a[low * Bins + high] += part * (1 - part);
            Equations.B[low] += (1 - part) * deviation;
            Equations.B[high] += part * deviation;
            _total += deviation;
            Measurements++;
        }

        public bool Solve()
        {
            if (Measurements == 0) return false;
            double[] a = (double[])Equations.A.Clone();
            double alpha = 2.0 * Measurements / Bins, mean = _total / Measurements;
            for (int i = 0; i < Bins; i++)
            {
                a[i * Bins + Math.Max(0, i - 1)] -= alpha;
                a[i * Bins + i] += 2 * alpha;
                a[i * Bins + Math.Min(Bins - 1, i + 1)] -= alpha;
            }
            for (int i = 0; i < Bins; i++)
            {
                a[i * Bins + i] += 1.0 / 8192;
                Equations.B[i] += mean / 8192;
            }
            return Equations.Solve(a);
        }

        /// <summary>The mean deviation over what the film shows.</summary>
        public double Average()
        {
            double sum = 0, weights = 0;
            for (int i = 0; i < Bins; i++)
            {
                double weight = Math.Sqrt(Equations.ColumnSum(i));       // (the matrix is symmetric)
                sum += Equations.X[i] * weight;
                weights += weight;
            }
            return weights == 0 ? 1 : sum / weights;
        }

        /// <summary>The curve in at most <paramref name="count"/> points (aom_noise_strength_solver_fit_piecewise): those that it needs least go first.</summary>
        public List<(double X, double Y)> Points(int count, double most)
        {
            double tolerance = most * 0.00625 / 255.0;
            var points = new List<(double X, double Y)>();
            for (int i = 0; i < Bins; i++) points.Add((Center(i), Equations.X[i]));
            var lost = new double[Bins];
            Renew(0, Bins);
            while (points.Count > 2)
            {
                int least = 1;
                for (int j = 1; j < points.Count - 1; j++)
                    if (lost[j] < lost[least]) least = j;
                if (points.Count <= count && lost[least] / (points[least + 1].X - points[least - 1].X) > tolerance) break;
                points.RemoveAt(least);                                    // (libaom leaves the other points' numbers where they were: they are one place off from here on, and so are its tables)
                Renew(least - 1, least + 1);
            }
            return points;

            double Center(int i) => (double)i / (Bins - 1) * most;

            // the area between the curve and the line that would be there without the point
            void Renew(int from, int to)
            {
                for (int i = Math.Max(from, 1); i < Math.Min(to, points.Count - 1); i++)
                {
                    var (x0, y0) = points[i - 1];
                    var (x1, y1) = points[i + 1];
                    int lower = Math.Max(0, (int)Math.Floor((Bins - 1) * Math.Clamp(x0, 0, most) / most)), upper = Math.Min(Bins - 1, (int)Math.Ceiling((Bins - 1) * Math.Clamp(x1, 0, most) / most));
                    double area = 0;
                    for (int j = lower; j <= upper; j++)
                    {
                        double x = Center(j);
                        if (x < x0 || x >= x1) continue;
                        double part = (x - x0) / (x1 - x0);
                        area += Math.Abs(Equations.X[j] - (y0 * (1 - part) + y1 * part));
                    }
                    lost[i] = area * (255.0 / Bins);
                }
            }
        }
    }

    /// <summary>A plane's noise.</summary>
    private sealed class State(bool chroma)
    {
        public readonly Equations Equations = new(chroma ? Neighbours + 1 : Neighbours);
        public readonly Strengths Strength = new();
        public long Observations;
        /// <summary>The sum of the squared noise.</summary>
        public double Energy;
        /// <summary>By how much the autoregression makes the noise stronger that it is fed with.</summary>
        public double Gain = 1;

        public void Clear()
        {
            Equations.Clear();
            Strength.Clear();
            (Observations, Energy) = (0, 0);
        }

        public void CopyFrom(State other)
        {
            Equations.CopyFrom(other.Equations);
            Strength.CopyFrom(other.Strength);
            (Observations, Energy, Gain) = (other.Observations, other.Energy, other.Gain);
        }

        /// <summary>The noise's energy that <paramref name="x"/> does not explain.</summary>
        public double LeftOver(double[] x)
        {
            var eq = Equations;
            double sum = Energy;
            for (int i = 0; i < eq.N; i++)
            {
                double row = 0;
                for (int j = 0; j < eq.N; j++) row += eq.A[i * eq.N + j] * x[j];
                sum += x[i] * (row - 2 * eq.B[i]);
            }
            return sum;
        }

        /// <summary>ar_equation_system_solve: the coefficients, and the gain from what they leave over.</summary>
        public bool Solve()
        {
            Gain = 1;
            var eq = Equations;
            if (Observations == 0 || !eq.Solve()) return false;
            int n = eq.N, own = Neighbours;
            double variance = 0, explained = 0;
            for (int i = 0; i < own; i++) variance += eq.A[i * n + i] / Observations;
            variance /= own;
            for (int i = 0; i < own; i++)
            {
                double b = eq.B[i];
                if (n > own) b -= eq.A[i * n + own] * eq.X[own];       // without what comes from luma
                explained += b * eq.X[i] / Observations;
            }
            double rest = Math.Max(variance - explained, 1e-6);
            Gain = Math.Max(1, Math.Sqrt(Math.Max(variance / rest, 1e-6)));
            return true;
        }

        /// <summary>set_chroma_coefficient_fallback_soln: nothing but luma's share.</summary>
        public void OnlyFromLuma()
        {
            var eq = Equations;
            int last = eq.N - 1;
            Array.Clear(eq.X);
            if (Math.Abs(eq.A[last * eq.N + last]) > 1e-6) eq.X[last] = eq.B[last] / eq.A[last * eq.N + last];
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Kernels of the FLAC stream encoder (FlacEncoderGpu.EncodeAsync), written from RFC 9639 (the FLAC format) and the
// textbook linear prediction method (windowed autocorrelation, Levinson-Durbin recursion, coefficient quantization with
// error feedback) and Rice / Golomb coding. Every stage that touches samples or bits runs here; the host only uploads,
// dispatches and reads back. A chunk of frames goes through:
//   * Prep: one thread per (frame, candidate channel): constant detection, wasted low bits, sample range check;
//   * Windowed + Autocorr: the samples under each window (one thread per sample), autocorrelation lags (one thread per
//     lag), both in integers, so exact and the same on every backend;
//   * Lpc: one thread per (subframe, window): Levinson-Durbin up to the highest order, the estimated bits of every order;
//   * Quant: one thread per LPC predictor (a window's best orders by that estimate): its coefficients, quantized to the
//     precision whose estimated bits (coefficients and residual) are fewest;
//   * PartSum: one thread per (subframe, predictor, finest Rice partition): sum of zigzag-mapped residuals;
//   * PredCost: one thread per (subframe, predictor): the cheapest partition order by estimated Rice bits;
//   * Choose: one thread per subframe: the cheapest predictor; Residual: one thread per sample: its residuals;
//   * Rice: one thread per (subframe, partition): the exact Rice parameter and bits (or an escape-coded partition of raw
//     residuals when that is smaller, e.g. 0 bits for an all-zero run); Subframe: their sum, verbatim when that is smaller;
//   * FrameSize: one thread per frame: the stereo decorrelation (independent / left-side / right-side / mid-side) with
//     the fewest bits, the frame's byte count; Offsets: one thread, where each frame of the chunk starts;
//   * WriteFrame: one thread per frame: header (CRC-8), subframes, padding, CRC-16, written at the frame's offset.
// A "candidate" is a signal a subframe can code: the channels, plus mid and side for stereo (candidates 0 L, 1 R,
// 2 mid = (L + R) >> 1, 3 side = L - R, which carries one extra bit).

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Audio.Flac;

/// <summary>Kernels of the FLAC stream encoder (see the file header).</summary>
public static class FlacEncodeKernels
{
    /// <summary>Parameter ints (the prm view).</summary>
    public const int PChannels = 0, PBps = 1, PCands = 2, PBlock = 3, PLastN = 4, PFrames = 5, PMaxFixed = 6, PMaxLpc = 7,
        PMaxPo = 8, PMinPo = 9, PRateCode = 10, PRate = 11, PBpsCode = 12, PStereo = 13, PHeaderLen = 14, PPreds = 15,
        PMinPrecision = 16, PMaxPrecision = 17, PRows = 18, PPerRow = 19, PParts = 20, PLimit = 21, PrmInts = 22;

    /// <summary>Candidates per frame; fixed predictors (orders 0..4), which come before the LPC predictors.</summary>
    public const int MaxCands = 8, Fixed = 5;

    /// <summary>
    /// Subframe record ints: constant flag, wasted bits, the coding chosen, LPC coefficients (as many as the highest order),
    /// then the Rice parameters (<see cref="KAt"/>).
    /// </summary>
    public const int SConst = 0, SWasted = 1, SType = 2, SOrder = 3, SPo = 4, SMethod = 5, SShift = 6, SPrecision = 7, SCoef = 8;

    /// <summary>Subframe types (SType).</summary>
    public const int TConstant = 0, TVerbatim = 1, TFixed = 2, TLpc = 3;

    /// <summary>Per-frame ints: channel assignment code, frame bytes, the candidate coded as each channel.</summary>
    public const int FCode = 0, FBytes = 1, FCand = 2, FrameInts = FCand + MaxCands;

    /// <summary>Meta longs: running byte offset, smallest and largest frame, out-of-range sample flag.</summary>
    public const int MRun = 0, MMinFrame = 1, MMaxFrame = 2, MRangeError = 3, MetaLongs = 4;

    /// <summary>
    /// Window rows, ints per row: the kind; for a difference the two rows whose autocorrelations are subtracted; then for a full block and
    /// again for the last one the range where the window is not zero and its two pieces (start, end, samples of each taper).
    /// The rows that are not differences are listed again behind them.
    /// </summary>
    public const int RKind = 0, RA = 1, RB = 2, RBlock = 3, RLast = 11, RowInts = 19, RangeStart = 0, RangeEnd = 1, Piece0 = 2, Piece1 = 5;

    /// <summary>Kinds of window rows: pieces with cosine tapers, a formula (<see cref="ShapeKernel"/>), the difference of two rows.</summary>
    public const int KTaper = 0, KShape = 1, KDifference = 2;

    /// <summary>Doubles of a window formula: cosine terms 0..4, factors of u and u^2, the offset of the grid, the form (0 plain, 1 squared, 2 e^(u^2 term)).</summary>
    public const int HCos = 0, HLinear = 5, HSquare = 6, HOffset = 7, HForm = 8, ShapeDoubles = 9;

    /// <summary>One in the window's integers, as a shift.</summary>
    public const int WindowBits = 16;

    /// <summary>Behind the coefficients of a quantized LPC predictor: its order (0: none), shift, precision.</summary>
    public const int QOrder = 0, QShift = 1, QPrecision = 2, QExtra = 3;

    /// <summary>The precision taken for the coefficients while a window's orders are compared.</summary>
    private const int TypicalPrecision = 13;

    /// <summary>Where the Rice parameters start in a subframe record.</summary>
    private static int KAt(ArrayView<int> prm) => SCoef + prm[PMaxLpc];

    /// <summary>Ints of a subframe record.</summary>
    private static int SubInts(ArrayView<int> prm) => SCoef + prm[PMaxLpc] + prm[PParts];

    /// <summary>The CRC tables view: CRC-16 (polynomial 0x8005) at [0, 256), CRC-8 (polynomial 0x07) at [256, 512).</summary>
    public static int[] BuildCrcTables()
    {
        var t = new int[512];
        for (int i = 0; i < 256; i++)
        {
            int c = i << 8;
            for (int k = 0; k < 8; k++) c = (c & 0x8000) != 0 ? ((c << 1) ^ 0x8005) & 0xFFFF : (c << 1) & 0xFFFF;
            t[i] = c;
            int d = i;
            for (int k = 0; k < 8; k++) d = (d & 0x80) != 0 ? ((d << 1) ^ 0x07) & 0xFF : (d << 1) & 0xFF;
            t[256 + i] = d;
        }
        return t;
    }

    // ------------------------------------------------------------------ shared helpers

    /// <summary>Samples per channel of frame <paramref name="f"/>.</summary>
    private static int FrameN(ArrayView<int> prm, int f)
    {
        int n = prm[PBlock];
        if (f == prm[PFrames] - 1) n = prm[PLastN];
        return n;
    }

    /// <summary>Sample <paramref name="i"/> of candidate <paramref name="cand"/> in the frame starting at <paramref name="frameStart"/>.</summary>
    private static long Cand(ArrayView<int> input, int channels, int stereo, long frameStart, int i, int cand)
    {
        long at = (frameStart + i) * channels;
        if (stereo < 0) return input[at + cand];
        long l = input[at];
        long r = input[at + 1];
        long v = l - r;
        if (cand == 0) v = l;
        else if (cand == 1) v = r;
        else if (cand == 2) v = (l + r) >> 1;
        return v;
    }

    /// <summary>Bits per sample of a candidate (the side signal needs one more).</summary>
    private static int CandBps(ArrayView<int> prm, int cand)
    {
        int b = prm[PBps];
        if (prm[PStereo] >= 0 && cand == 3) b++;
        return b;
    }

    /// <summary>The finest Rice partition order for a block of <paramref name="n"/> samples (n divisible by 2^order).</summary>
    private static int FinestPo(int n, int maxPo)
    {
        int po = 0;
        bool go = po < maxPo && (n % (2 << po)) == 0;
        while (go)
        {
            po++;
            go = po < maxPo && (n % (2 << po)) == 0;
        }
        return po;
    }

    /// <summary>
    /// Residual of sample <paramref name="i"/> (>= order) under the fixed polynomial predictor of <paramref name="order"/>
    /// 0..4, or (<paramref name="lpc"/> not 0) the quantized LPC of that order whose coefficients start at coefs[coefBase].
    /// </summary>
    private static long Residual(ArrayView<int> input, int channels, int stereo, long frameStart, int cand, int wasted, int i,
        int order, int lpc, ArrayView<int> coefs, long coefBase, int shift)
    {
        long x0 = Cand(input, channels, stereo, frameStart, i, cand) >> wasted;
        long sum = 0;
        for (int j = 0; j < order; j++)
        {
            int c;
            if (lpc != 0) c = coefs[coefBase + j];
            else c = FixedCoefficient(order, j);
            sum += c * (Cand(input, channels, stereo, frameStart, i - 1 - j, cand) >> wasted);
        }
        return x0 - (sum >> shift);
    }

    /// <summary>Coefficient <paramref name="j"/> of the fixed predictor of <paramref name="order"/> 1..4 (RFC 9639 section 9.2.5).</summary>
    private static int FixedCoefficient(int order, int j)
    {
        int c = order;                          // 1; 2, -1; 3, -3, 1; 4, -6, 4, -1
        if (j == 1)
        {
            c = -1;
            if (order == 3) c = -3;
            if (order == 4) c = -6;
        }
        if (j == 2)
        {
            c = 1;
            if (order == 4) c = 4;
        }
        if (j == 3) c = -1;
        return c;
    }

    private static long ZigZag(long e)
    {
        long u = 2 * e;
        if (e < 0) u = -2 * e - 1;
        return u;
    }

    /// <summary>Estimated Rice bits of m residuals whose zigzag values sum to s, parameter k (low k bits taken as uniform).</summary>
    private static long EstBits(long s, long m, int k)
    {
        long q = (2 * s - m * ((1L << k) - 1)) >> (k + 1);
        if (q < 0) q = 0;
        return m * (k + 1) + q;
    }

    /// <summary>The Rice parameter (0..30) with the fewest estimated bits for m residuals summing to s.</summary>
    private static int EstK(long s, long m)
    {
        if (m <= 0) return 0;
        int k = 0;
        bool go = (m << (k + 1)) <= s;
        while (go)
        {
            k++;
            go = k < 30 && (m << (k + 1)) <= s;
        }
        int best = k;
        long bestBits = EstBits(s, m, k);
        if (k > 0)
        {
            long b = EstBits(s, m, k - 1);
            if (b < bestBits) { bestBits = b; best = k - 1; }
        }
        if (k < 30)
        {
            long b = EstBits(s, m, k + 1);
            if (b < bestBits) { best = k + 1; }
        }
        return best;
    }

    /// <summary>Order of predictor <paramref name="pred"/> of a subframe whose LPC predictors start at lpcQ[qBase]; -1 when it may not code <paramref name="n"/> samples.</summary>
    private static int PredOrder(ArrayView<int> prm, ArrayView<int> lpcQ, long qBase, int pred, int n)
    {
        int order = pred;
        if (pred < Fixed)
        {
            if (pred > prm[PMaxFixed]) order = -1;
        }
        else
        {
            order = lpcQ[qBase + prm[PMaxLpc] + QOrder];
            if (order == 0) order = -1;
        }
        if (order >= n) order = -1;
        return order;
    }

    /// <summary>Where the quantized LPC of predictor <paramref name="pred"/> starts (0 for a fixed one, which has none).</summary>
    private static long QuantAt(ArrayView<int> prm, long sc, int pred)
    {
        long at = 0;
        if (pred >= Fixed) at = (sc * (prm[PPreds] - Fixed) + (pred - Fixed)) * (prm[PMaxLpc] + QExtra);
        return at;
    }

    /// <summary>Header bits of a subframe beyond its residual: type byte, wasted bits, warm-up, LPC precision/shift/coefficients (precision 0: a fixed predictor), residual method + order.</summary>
    private static long Overhead(int order, int wasted, int ebps, int precision)
    {
        long bits = 8 + wasted + (long)order * ebps + 6;
        if (precision > 0) bits += 4 + 5 + (long)order * precision;
        return bits;
    }

    /// <summary>log2 of a positive value in 1/4096, by integers from the float's bits, so equal on every backend.</summary>
    private static long Log2(double value)
    {
        double v = value;
        if (v < 1e-30) v = 1e-30;
        uint bits = Interop.FloatAsInt((float)v);
        int log = ((int)(bits >> 23) - 127) << 12;
        uint x = ((bits & 0x7FFFFF) | 0x800000) >> 8;      // 1 to 2, in 1/32768
        for (int b = 11; b >= 0; b--)
        {
            x = (x * x) >> 15;
            if (x >= 65536)
            {
                x >>= 1;
                log += 1 << b;
            }
        }
        return log;
    }

    // ------------------------------------------------------------------ analysis

    /// <summary>
    /// One thread per (window row, sample): the rows made of pieces with cosine tapers, over the block size at [0, block) of
    /// the row, over the last block behind it.
    /// </summary>
    public static void WindowKernel(Index1D index, ArrayView<int> win, ArrayView<int> prm, ArrayView<int> rows)
    {
        int block = prm[PBlock];
        int per = block + prm[PLastN];
        int row = index / per;
        int i = index - row * per;
        long at = (long)row * RowInts;
        if (rows[at + RKind] != KTaper) return;
        at += RBlock;
        if (i >= block)
        {
            i -= block;
            at += RLast - RBlock;
        }
        if (i >= rows[at + Piece1]) at += Piece1 - Piece0;
        int start = rows[at + Piece0], end = rows[at + Piece0 + 1], taper = rows[at + Piece0 + 2];
        int w = 0;
        if (Inside(i, start, end))
        {
            w = 1 << WindowBits;
            int edge = IntrinsicMath.Min(i - start, end - 1 - i);
            if (edge < taper) w = (int)((0.5 - 0.5 * CosZeroToPi(Math.PI * (2 * edge + 1) / (2 * taper))) * (1 << WindowBits) + 0.5);
        }
        win[index] = w;
    }

    private static bool Inside(int i, int start, int end)
    {
        bool inside = i >= start;
        if (i >= end) inside = false;
        return inside;
    }

    /// <summary>
    /// One thread per (window row, sample): the rows given by a formula. With t from 0 to 1 over the block and u = |t - 1/2|:
    /// a sum of cosines of multiples of 2 pi t, a term in u and one in u^2.
    /// </summary>
    public static void ShapeKernel(Index1D index, ArrayView<int> win, ArrayView<int> prm, ArrayView<int> rows, ArrayView<double> shapes)
    {
        int block = prm[PBlock];
        int per = block + prm[PLastN];
        int row = index / per;
        int i = index - row * per;
        if (rows[(long)row * RowInts + RKind] != KShape) return;
        int n = block;
        if (i >= block)
        {
            i -= block;
            n = prm[PLastN];
        }
        long at = (long)row * ShapeDoubles;
        double u = 0;
        double span = n - 1 + 2 * shapes[at + HOffset];
        if (span > 0) u = XMath.Abs((i + shapes[at + HOffset]) / span - 0.5);
        double square = shapes[at + HSquare] * u * u;
        double form = shapes[at + HForm];
        double w;
        if (form > 1) w = ExpOfNegative(square);
        else
        {
            double c1 = CosZeroToPi(Math.PI * (1 - 2 * u));     // cos(2 pi t)
            double c2 = 2 * c1 * c1 - 1;
            double c3 = 2 * c1 * c2 - c1;
            double c4 = 2 * c2 * c2 - 1;
            w = shapes[at] + shapes[at + 1] * c1 + shapes[at + 2] * c2 + shapes[at + 3] * c3 + shapes[at + 4] * c4 + shapes[at + HLinear] * u + square;
            if (form > 0) w *= w;
        }
        win[index] = (int)XMath.Floor(w * (1 << WindowBits) + 0.5);
    }

    /// <summary>e^x for x of 0 and below, from IEEE-754 double + - * only: the Taylor series of e^(x / 64), squared six times.</summary>
    private static double ExpOfNegative(double x)
    {
        if (x < -40) return 0;
        double y = x * (1.0 / 64);
        double r = 1.0;
        for (int k = 13; k >= 1; k--) r = 1.0 + r * y * Reciprocal(k);
        for (int k = 0; k < 6; k++) r *= r;
        return r;
    }

    private static double Reciprocal(int k) => 1.0 / k;

    /// <summary>
    /// cos(x) for x in [0, pi] from IEEE-754 double + - * only, so every backend computes the same bits: hardware and
    /// library cos differ in the last ulps between backends (CUDA cos.approx, .NET MathF.Cos, browser libm) and between
    /// platforms, and a window ulp can change the LPC coefficients the encoder picks (a different, still lossless, file).
    /// Folds x to [0, pi/2] (cos(x) = -cos(pi - x)), then the Taylor series to x^20 by Horner: truncation below 2e-17,
    /// far under the 1/65536 the window is stored in.
    /// </summary>
    private static double CosZeroToPi(double x)
    {
        double sign = 1.0;
        if (x > Math.PI / 2) { x = Math.PI - x; sign = -1.0; }
        double y = x * x;
        double r = 1.0 / 2432902008176640000.0;          // +1/20!
        r = r * y - 1.0 / 6402373705728000.0;            // -1/18!
        r = r * y + 1.0 / 20922789888000.0;              // +1/16!
        r = r * y - 1.0 / 87178291200.0;                 // -1/14!
        r = r * y + 1.0 / 479001600.0;                   // +1/12!
        r = r * y - 1.0 / 3628800.0;                     // -1/10!
        r = r * y + 1.0 / 40320.0;                       // +1/8!
        r = r * y - 1.0 / 720.0;                         // -1/6!
        r = r * y + 1.0 / 24.0;                          // +1/4!
        r = r * y - 0.5;                                 // -1/2!
        r = r * y + 1.0;
        return sign * r;
    }

    /// <summary>One thread per (frame, candidate): constant flag, wasted bits, range check of the input channels.</summary>
    public static void PrepKernel(Index1D index, ArrayView<int> input, ArrayView<int> prm, ArrayView<int> sub, ArrayView<long> meta,
        int firstFrame)
    {
        int cands = prm[PCands];
        int lf = index / cands;
        int cand = index - lf * cands;
        int f = firstFrame + lf;
        int n = FrameN(prm, f);
        int channels = prm[PChannels], stereo = prm[PStereo], bps = prm[PBps];
        long frameStart = (long)f * prm[PBlock];
        long first = Cand(input, channels, stereo, frameStart, 0, cand);
        long or = 0;
        bool same = true;
        bool check = stereo < 0 || cand < 2;
        long lo = -(1L << (bps - 1)), hi = (1L << (bps - 1)) - 1;
        bool bad = false;
        for (int i = 0; i < n; i++)
        {
            long v = Cand(input, channels, stereo, frameStart, i, cand);
            or |= v;
            if (v != first) same = false;
            if (v < lo) bad = true;
            if (v > hi) bad = true;
        }
        if (bad && check) meta[MRangeError] = 1;
        int wasted = 0;
        if (!same && or != 0)
        {
            bool go = ((or >> wasted) & 1) == 0;
            while (go)
            {
                wasted++;
                go = wasted < 32 && ((or >> wasted) & 1) == 0;
            }
        }
        long sb = (long)index.X * SubInts(prm);
        sub[sb + SConst] = same ? 1 : 0;
        sub[sb + SWasted] = wasted;
    }

    /// <summary>One thread per (window row, 0: a full block, 1: the last block): the sum of the window's squares.</summary>
    public static void WindowEnergyKernel(Index1D index, ArrayView<int> win, ArrayView<int> prm, ArrayView<long> energy)
    {
        int block = prm[PBlock], lastN = prm[PLastN];
        int row = index / 2;
        bool last = index - row * 2 == 1;
        long at = (long)row * (block + lastN);
        int n = block;
        if (last)
        {
            at += block;
            n = lastN;
        }
        long sum = 0;
        for (int i = 0; i < n; i++) sum += (long)win[at + i] * win[at + i];
        energy[index] = sum;
    }

    /// <summary>By how many bits <see cref="WindowedKernel"/> shifts a windowed sample down.</summary>
    private static int WindowedShift(ArrayView<int> prm, int cand, int wasted) => IntrinsicMath.Max(0, CandBps(prm, cand) - wasted - 8);

    /// <summary>
    /// One thread per (frame, candidate, window, sample): the sample under the window, scaled to at most 23 bits and a sign
    /// so that the autocorrelation of the longest block fits 64 bits. <paramref name="firstWindow"/>: the first of the
    /// <paramref name="windows"/> windows of this pass, counted without the differences.
    /// </summary>
    public static void WindowedKernel(Index1D index, ArrayView<int> input, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> win, ArrayView<int> rows,
        ArrayView<int> windowed, int firstFrame, int firstWindow, int windows)
    {
        int cands = prm[PCands], block = prm[PBlock];
        int t = index / block;
        int i = index - t * block;
        int sc = t / windows;
        int row = rows[(long)prm[PRows] * RowInts + firstWindow + (t - sc * windows)];
        int lf = sc / cands;
        int cand = sc - lf * cands;
        int f = firstFrame + lf;
        int n = FrameN(prm, f);
        long sb = (long)sc * SubInts(prm);
        int y = 0;
        bool inside = i < n;
        if (sub[sb + SConst] != 0) inside = false;
        if (inside)
        {
            int wasted = sub[sb + SWasted];
            long wb = (long)row * (block + prm[PLastN]);
            if (f == prm[PFrames] - 1) wb += block;
            int shift = WindowedShift(prm, cand, wasted);
            long v = (Cand(input, prm[PChannels], prm[PStereo], (long)f * block, i, cand) >> wasted) * win[wb + i];
            y = (int)((v + ((1L << shift) >> 1)) >> shift);
        }
        windowed[index] = y;
    }

    /// <summary>One thread per (frame, candidate, window, lag): autocorrelation of the windowed samples, exact.</summary>
    public static void AutocorrKernel(Index1D index, ArrayView<int> prm, ArrayView<int> rows, ArrayView<int> windowed, ArrayView<long> acf, int firstFrame,
        int firstWindow, int windows)
    {
        int lags = prm[PMaxLpc] + 1;
        int t = index / lags;
        int lag = index - t * lags;
        int sc = t / windows;
        int row = rows[(long)prm[PRows] * RowInts + firstWindow + (t - sc * windows)];
        long range = (long)row * RowInts + RBlock;
        if (firstFrame + sc / prm[PCands] == prm[PFrames] - 1) range += RLast - RBlock;
        long at = (long)t * prm[PBlock];
        int end = rows[range + RangeEnd];
        long sum = 0;
        for (int i = rows[range + RangeStart] + lag; i < end; i++) sum += (long)windowed[at + i] * windowed[at + i - lag];
        acf[((long)sc * prm[PRows] + row) * lags + lag] = sum;
    }

    /// <summary>The autocorrelation of a window row at a lag: its own, or the difference of the two rows it is made of.</summary>
    private static double Lag(ArrayView<long> acf, ArrayView<int> rows, long rowAt, long subAt, int lags, int lag)
    {
        long r = acf[(subAt + rows[rowAt + RA]) * lags + lag];
        if (rows[rowAt + RKind] == KDifference) r -= acf[(subAt + rows[rowAt + RB]) * lags + lag];
        return r;
    }

    /// <summary>The recursion's step to order <paramref name="m"/>: the coefficients a[0 .. m - 1) of the order below and the reflection coefficient k give the new ones.</summary>
    private static void StepUp(ArrayView<double> work, long a, int m, double k)
    {
        for (int j = 0; j < m / 2; j++)
        {
            double x = work[a + j], y = work[a + m - 2 - j];
            work[a + j] = x - k * y;
            if (j != m - 2 - j) work[a + m - 2 - j] = y - k * x;
        }
        work[a + m - 1] = k;
    }

    /// <summary>The power of two above every one of <paramref name="order"/> coefficients: |a| &lt; 2^top.</summary>
    private static int CoefficientTop(ArrayView<double> work, long a, int order)
    {
        double most = 1e-9;
        for (int j = 0; j < order; j++) most = XMath.Max(most, XMath.Abs(work[a + j]));
        return (int)(Interop.FloatAsInt((float)most) >> 23) - 126;
    }

    /// <summary>The largest shift (at most 15) at which coefficients below 2^<paramref name="top"/> fit <paramref name="precision"/> bits; below 0: none.</summary>
    private static int CoefficientShift(int precision, int top) => IntrinsicMath.Min(15, precision - 1 - top);

    /// <summary>
    /// One thread per (frame, candidate, window): Levinson-Durbin recursion on the autocorrelation up to the highest order;
    /// for every order its reflection coefficient and the estimated bits of the subframe (long.MaxValue: not usable). Two
    /// things keep the bits of very regular sounds from falling with the error: rounding the coefficients adds to it (an even
    /// spread of 1 / 12 of a unit's square per coefficient), and FLAC rounds a prediction down, so that the residuals of even a
    /// perfect predictor are 0 and 1 by turns, two bits each in a Rice code. With 3 / 4 added to the error's mean square, half
    /// its logarithm follows the bits of the best Rice code to within 0.1 at every error.
    /// reflection holds that part, in the autocorrelation's scale, behind the highest order's coefficient.
    /// work holds (highest order + 1) doubles per thread here.
    /// </summary>
    public static void LpcKernel(Index1D index, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> rows, ArrayView<long> energy, ArrayView<long> acf,
        ArrayView<double> work, ArrayView<double> reflection, ArrayView<long> estimate, int firstFrame)
    {
        int maxLpc = prm[PMaxLpc], rowCount = prm[PRows], cands = prm[PCands];
        long at = (long)index.X * maxLpc, reflectionAt = (long)index.X * (maxLpc + 1);
        for (int o = 0; o < maxLpc; o++) estimate[at + o] = long.MaxValue;
        int sc = index / rowCount;
        long rowAt = (index.X - (long)sc * rowCount) * RowInts;
        long subAt = (long)sc * rowCount;
        long sb = (long)sc * SubInts(prm);
        if (sub[sb + SConst] != 0) return;
        int lags = maxLpc + 1;
        double r0 = Lag(acf, rows, rowAt, subAt, lags, 0);
        if (!(r0 > 0)) return;
        int lf = sc / cands;
        int n = FrameN(prm, firstFrame + lf);
        int last = firstFrame + lf == prm[PFrames] - 1 ? 1 : 0;
        long squares = energy[(long)rows[rowAt + RA] * 2 + last];
        if (rows[rowAt + RKind] == KDifference) squares -= energy[(long)rows[rowAt + RB] * 2 + last];
        double sample = 1.0 / (1 << WindowedShift(prm, sc - lf * cands, sub[sb + SWasted]));
        double floor = squares * sample * sample * 0.75;
        reflection[reflectionAt + maxLpc] = floor;
        long perOrder = ((long)CandBps(prm, sc - lf * cands) - sub[sb + SWasted] + IntrinsicMath.Min(TypicalPrecision, prm[PMaxPrecision])) << 12;
        long all = Log2(r0);
        long a = (long)index.X * lags;
        double err = r0;
        int m = 1;
        int top = maxLpc;
        if (top > n - 1) top = n - 1;
        bool go = m <= top;
        while (go)
        {
            double acc = Lag(acf, rows, rowAt, subAt, lags, m);
            for (int j = 0; j < m - 1; j++) acc -= work[a + j] * Lag(acf, rows, rowAt, subAt, lags, m - 1 - j);
            double k = acc / err;
            StepUp(work, a, m, k);
            err *= 1.0 - k * k;
            reflection[reflectionAt + m - 1] = k;
            int shift = CoefficientShift(prm[PMaxPrecision], CoefficientTop(work, a, m));
            if (shift >= 0)
            {
                double unit = 1.0 / (1 << shift);
                estimate[at + m - 1] = (((n - m) * (Log2(err + floor + r0 * m * unit * unit * (1.0 / 12)) - all)) >> 1) + m * perOrder;
            }
            m++;
            // stop once the prediction error vanishes or the recursion leaves the stable region
            go = m <= top && err > 0 && XMath.Abs(k) < 1.0;
        }
    }

    /// <summary>
    /// One thread per LPC predictor (frame, candidate, window, rank): the window's order with that rank by estimated bits, its coefficients
    /// quantized with the largest shift (at most 15) that fits, rounding with error feedback, to the precision with the
    /// fewest estimated bits. The error of the quantized predictor over the windowed samples is that of the exact one plus
    /// d'Rd, d what the rounding changed and R the autocorrelation matrix; the floor is <see cref="LpcKernel"/>'s. work holds 3 * (highest order + 1) doubles per thread.
    /// </summary>
    public static void QuantKernel(Index1D index, ArrayView<int> prm, ArrayView<int> rows, ArrayView<long> acf, ArrayView<double> work, ArrayView<double> reflection,
        ArrayView<long> estimate, ArrayView<int> lpcQ, int firstFrame)
    {
        int maxLpc = prm[PMaxLpc], rowCount = prm[PRows], perRow = prm[PPerRow];
        int lags = maxLpc + 1;
        int t = index / perRow;
        int rank = index - t * perRow;
        int sc = t / rowCount;
        long at = (long)t * maxLpc;
        long q = (long)index.X * (maxLpc + QExtra);
        int order = 0;
        for (int o = 0; o < maxLpc; o++)
        {
            long e = estimate[at + o];
            int before = 0;
            for (int j = 0; j < maxLpc; j++)
            {
                long other = estimate[at + j];
                if (other < e) before++;
                else if (other == e && j < o) before++;
            }
            if (before == rank && e != long.MaxValue) order = o + 1;
        }
        lpcQ[q + maxLpc + QOrder] = 0;
        lpcQ[q + maxLpc + QShift] = 0;
        lpcQ[q + maxLpc + QPrecision] = 0;
        if (order == 0) return;

        long a = (long)index.X * 3 * lags;
        long d = a + lags, r = d + lags;
        long rowAt = (long)(t - sc * rowCount) * RowInts;
        long subAt = (long)sc * rowCount;
        for (int j = 0; j <= order; j++) work[r + j] = Lag(acf, rows, rowAt, subAt, lags, j);
        double err = work[r];
        for (int m = 1; m <= order; m++)
        {
            double k = reflection[(long)t * lags + m - 1];
            StepUp(work, a, m, k);
            err *= 1.0 - k * k;
        }
        if (!(err > 0)) err = 0;
        err += reflection[(long)t * lags + maxLpc];
        int top = CoefficientTop(work, a, order);
        int n = FrameN(prm, firstFrame + sc / prm[PCands]);
        int lowest = prm[PMinPrecision];
        int tries = prm[PMaxPrecision] - lowest + 1;
        long best = long.MaxValue;
        int bestPrecision = 0;
        // each precision, then the best one again, whose coefficients stay
        for (int p = 0; p <= tries; p++)
        {
            int precision = lowest + p;
            if (p == tries) precision = bestPrecision;
            int shift = CoefficientShift(precision, top);
            if (shift >= 0 && precision > 0)
            {
                double scale = 1 << shift, unit = 1.0 / (1 << shift);
                double hi = (1 << (precision - 1)) - 1, lo = -(1 << (precision - 1));
                double carry = 0, total = err;
                for (int j = 0; j < order; j++)
                {
                    double v = work[a + j] * scale + carry;
                    double c = XMath.Floor(v + 0.5);
                    if (c > hi) c = hi;
                    if (c < lo) c = lo;
                    carry = v - c;
                    lpcQ[q + j] = (int)c;
                    double off = work[a + j] - c * unit;
                    work[d + j] = off;
                    double cross = 0;
                    for (int i = 0; i < j; i++) cross += work[d + i] * work[r + j - i];
                    total += off * (off * work[r] + 2 * cross);
                }
                long bits = (((n - order) * Log2(total)) >> 1) + (((long)order * precision) << 12);
                if (bits < best)
                {
                    best = bits;
                    bestPrecision = precision;
                }
                lpcQ[q + maxLpc + QOrder] = order;
                lpcQ[q + maxLpc + QShift] = shift;
                lpcQ[q + maxLpc + QPrecision] = precision;
            }
        }
    }

    /// <summary>
    /// One thread per (frame, candidate, predictor, finest partition): the sum of the zigzag-mapped residuals of the
    /// partition (samples below the predictor order excluded); -1 when the predictor cannot code the subframe (not allowed
    /// at these settings, order too high, or a residual outside the 32-bit range RFC 9639 allows).
    /// <paramref name="firstPred"/>: the first of the <paramref name="preds"/> predictors of this pass.
    /// </summary>
    public static void PartSumKernel(Index1D index, ArrayView<int> input, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> lpcQ,
        ArrayView<long> sums, int firstFrame, int firstPred, int preds)
    {
        int cands = prm[PCands], maxParts = prm[PParts];
        int t = index / maxParts;
        int part = index - t * maxParts;
        int sc = t / preds;
        int pred = firstPred + (t - sc * preds);
        int lf = sc / cands;
        int cand = sc - lf * cands;
        int f = firstFrame + lf;
        int n = FrameN(prm, f);
        int poF = FinestPo(n, prm[PMaxPo]);
        if (part >= (1 << poF)) return;
        long sb = (long)sc * SubInts(prm);
        if (sub[sb + SConst] != 0) { sums[index] = 0; return; }
        long coefBase = QuantAt(prm, sc, pred);
        int order = PredOrder(prm, lpcQ, coefBase, pred, n);
        if (order < 0) { sums[index] = -1; return; }
        int lpc = 0, shift = 0;
        if (pred >= Fixed)
        {
            lpc = 1;
            shift = lpcQ[coefBase + prm[PMaxLpc] + QShift];
        }
        int channels = prm[PChannels], stereo = prm[PStereo];
        int wasted = sub[sb + SWasted];
        long frameStart = (long)f * prm[PBlock];
        int len = n >> poF;
        int start = part * len;
        int end = start + len;
        if (start < order) start = order;
        long sum = 0;
        bool overflow = false;
        for (int i = start; i < end; i++)
        {
            long e = Residual(input, channels, stereo, frameStart, cand, wasted, i, order, lpc, lpcQ, coefBase, shift);
            if (e >= 2147483647L) overflow = true;
            if (e <= -2147483647L) overflow = true;
            sum += ZigZag(e);
        }
        if (overflow) sum = -1;
        sums[index] = sum;
    }

    /// <summary>
    /// One thread per (frame, candidate, predictor): the partition order with the fewest estimated bits and that bit
    /// count (overhead included); long.MaxValue when the predictor is unusable. <paramref name="sums"/> holds the pass's
    /// predictors, <paramref name="cost"/> and <paramref name="costPo"/> all.
    /// </summary>
    public static void PredCostKernel(Index1D index, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> lpcQ, ArrayView<long> sums, ArrayView<long> cost,
        ArrayView<int> costPo, int firstFrame, int firstPred, int preds)
    {
        int cands = prm[PCands], maxParts = prm[PParts];
        int sc = index / preds;
        int pred = firstPred + (index - sc * preds);
        int lf = sc / cands;
        int cand = sc - lf * cands;
        int n = FrameN(prm, firstFrame + lf);
        long sb = (long)sc * SubInts(prm);
        long cb = (long)sc * prm[PPreds] + pred;
        cost[cb] = long.MaxValue;
        costPo[cb] = 0;
        if (sub[sb + SConst] != 0) return;
        int poF = FinestPo(n, prm[PMaxPo]);
        int fine = 1 << poF;
        long pb = (long)index.X * maxParts;
        bool usable = true;
        for (int p = 0; p < fine; p++)
            if (sums[pb + p] < 0) usable = false;
        if (!usable) return;
        long qb = QuantAt(prm, sc, pred);
        int order = PredOrder(prm, lpcQ, qb, pred, n);
        int precision = 0;
        if (pred >= Fixed) precision = lpcQ[qb + prm[PMaxLpc] + QPrecision];
        int wasted = sub[sb + SWasted];
        int ebps = CandBps(prm, cand) - wasted;
        int minPo = prm[PMinPo], limit = prm[PLimit];
        long best = long.MaxValue;
        int bestPo = 0;
        for (int po = poF; po >= 0; po--)
        {
            bool allowed = (n >> po) > order;
            // an order below the least one only where the block or the predictor allows no other
            if (po < minPo && best != long.MaxValue) allowed = false;
            if (allowed)
            {
                int parts = 1 << po;
                int per = 1 << (poF - po);
                long bits = 0;
                bool wide = false;
                for (int p = 0; p < parts; p++)
                {
                    long s = 0;
                    for (int q = 0; q < per; q++) s += sums[pb + p * per + q];
                    long m = n >> po;
                    if (p == 0) m -= order;
                    int k = EstK(s, m);
                    long eb = EstBits(s, m, k);
                    // an all-zero partition: escape code + a 5-bit width of 0, no residual bits
                    if (s == 0 && eb > 5 && limit == 0) eb = 5;
                    else if (k > 14) wide = true;
                    bits += eb;
                }
                int paramBits = 4;
                if (wide) paramBits = 5;
                bits += (long)parts * paramBits;
                if (bits < best) { best = bits; bestPo = po; }
            }
        }
        if (best == long.MaxValue) return;
        cost[cb] = best + Overhead(order, wasted, ebps, precision);
        costPo[cb] = bestPo;
    }

    /// <summary>
    /// One thread per (frame, candidate): the predictor with the fewest estimated bits into the subframe record (constant
    /// when every sample is equal, verbatim when no predictor can code it).
    /// </summary>
    public static void ChooseKernel(Index1D index, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> lpcQ, ArrayView<long> cost, ArrayView<int> costPo, int firstFrame)
    {
        int preds = prm[PPreds], maxLpc = prm[PMaxLpc];
        int n = FrameN(prm, firstFrame + index / prm[PCands]);
        long sb = (long)index.X * SubInts(prm);
        long cb = (long)index.X * preds;
        int bestPred = -1;
        long bestCost = long.MaxValue;
        for (int p = 0; p < preds; p++)
        {
            long c = cost[cb + p];
            if (c < bestCost) { bestCost = c; bestPred = p; }
        }
        int type = TVerbatim;
        if (sub[sb + SConst] != 0) type = TConstant;
        else if (bestPred >= Fixed) type = TLpc;
        else if (bestPred >= 0) type = TFixed;
        sub[sb + SType] = type;
        int order = 0, po = 0;
        long qb = QuantAt(prm, index.X, bestPred);
        if (type >= TFixed)
        {
            order = PredOrder(prm, lpcQ, qb, bestPred, n);
            po = costPo[cb + bestPred];
        }
        sub[sb + SOrder] = order;
        sub[sb + SPo] = po;
        int shift = 0, precision = 0;
        if (type == TLpc)
        {
            shift = lpcQ[qb + maxLpc + QShift];
            precision = lpcQ[qb + maxLpc + QPrecision];
            for (int j = 0; j < order; j++) sub[sb + SCoef + j] = lpcQ[qb + j];
        }
        sub[sb + SShift] = shift;
        sub[sb + SPrecision] = precision;
    }

    /// <summary>One thread per (frame, candidate, sample): the residual of the subframe's predictor (0 for the samples stored as they are).</summary>
    public static void ResidualKernel(Index1D index, ArrayView<int> input, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> residual, int firstFrame)
    {
        int cands = prm[PCands], block = prm[PBlock];
        int sc = index / block;
        int i = index - sc * block;
        int lf = sc / cands;
        int f = firstFrame + lf;
        long sb = (long)sc * SubInts(prm);
        int type = sub[sb + SType], order = sub[sb + SOrder];
        int e = 0;
        bool coded = i >= order;
        if (i >= FrameN(prm, f)) coded = false;
        if (type < TFixed) coded = false;
        if (coded)
        {
            int lpc = 0;
            if (type == TLpc) lpc = 1;
            e = (int)Residual(input, prm[PChannels], prm[PStereo], (long)f * block, sc - lf * cands, sub[sb + SWasted], i, order, lpc, sub, sb + SCoef, sub[sb + SShift]);
        }
        residual[index] = e;
    }

    /// <summary>
    /// One thread per (frame, candidate, partition): the exact Rice parameter (around the estimate) and the partition's bits
    /// without the parameter's own.
    /// </summary>
    public static void RiceKernel(Index1D index, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> residual, ArrayView<long> partBits, int firstFrame)
    {
        int maxParts = prm[PParts];
        int sc = index / maxParts;
        int p = index - sc * maxParts;
        long sb = (long)sc * SubInts(prm);
        partBits[index] = 0;
        int po = sub[sb + SPo];
        if (sub[sb + SType] < TFixed) return;
        if (p >= (1 << po)) return;
        int n = FrameN(prm, firstFrame + sc / prm[PCands]);
        int len = n >> po;
        int start = p * len;
        int end = start + len;
        if (p == 0) start = sub[sb + SOrder];
        long at = (long)sc * prm[PBlock];
        long m = end - start;
        long s = 0;
        int lo = 0, hi = 0;
        for (int i = start; i < end; i++)
        {
            int e = residual[at + i];
            s += ZigZag(e);
            if (e < lo) lo = e;
            if (e > hi) hi = e;
        }
        int k0 = EstK(s, m);
        // exact bits for k0 - 1, k0, k0 + 1
        int kLo = k0 - 1;
        if (kLo < 0) kLo = 0;
        int kHi = k0 + 1;
        if (kHi > 30) kHi = 30;
        long q0 = 0, q1 = 0, q2 = 0;
        for (int i = start; i < end; i++)
        {
            long u = ZigZag(residual[at + i]);
            q0 += u >> kLo;
            q1 += u >> (kLo + 1);
            q2 += u >> (kLo + 2);
        }
        int k = kLo;
        long kb = q0 + m * (kLo + 1);
        if (kLo + 1 <= kHi)
        {
            long b1 = q1 + m * (kLo + 2);
            if (b1 < kb) { kb = b1; k = kLo + 1; }
        }
        if (kLo + 2 <= kHi)
        {
            long b2 = q2 + m * (kLo + 3);
            if (b2 < kb) { kb = b2; k = kLo + 2; }
        }
        // escape-coded partition (RFC 9639 section 9.2.7.1): a 5-bit width w, then each residual as a w-bit signed
        // value (w = 0: all zero); stored as -1 - w
        int w = 0;
        bool fits = hi > 0 || lo < 0;
        while (fits)
        {
            w++;
            fits = w < 32 && (lo < -(1L << (w - 1)) || hi > (1L << (w - 1)) - 1);
        }
        long escBits = 5 + m * w;
        if (w <= 31 && escBits < kb && prm[PLimit] == 0)
        {
            k = -1 - w;
            kb = escBits;
        }
        sub[sb + KAt(prm) + p] = k;
        partBits[index] = kb;
    }

    /// <summary>One thread per (frame, candidate): the subframe's exact bits; verbatim when that is smaller. Completes the subframe record.</summary>
    public static void SubframeKernel(Index1D index, ArrayView<int> prm, ArrayView<int> sub, ArrayView<long> partBits, ArrayView<long> subBits, int firstFrame)
    {
        int cands = prm[PCands];
        int lf = index / cands;
        int n = FrameN(prm, firstFrame + lf);
        int sbps = CandBps(prm, index - lf * cands);
        long sb = (long)index.X * SubInts(prm);
        int type = sub[sb + SType];
        if (type == TConstant)
        {
            subBits[index] = 8 + sbps;
            return;
        }
        int wasted = sub[sb + SWasted];
        int ebps = sbps - wasted;
        long best = 8 + wasted + (long)n * ebps;
        if (type != TVerbatim)
        {
            int parts = 1 << sub[sb + SPo];
            long at = (long)index.X * prm[PParts];
            int ks = KAt(prm);
            long bits = 0;
            int method = 0;
            for (int p = 0; p < parts; p++)
            {
                bits += partBits[at + p];
                if (sub[sb + ks + p] > 14) method = 1;
            }
            bits += (long)parts * (4 + method) + Overhead(sub[sb + SOrder], wasted, ebps, sub[sb + SPrecision]);
            sub[sb + SMethod] = method;
            if (bits < best) best = bits;
            else sub[sb + SType] = TVerbatim;
        }
        subBits[index] = best;
    }

    // ------------------------------------------------------------------ frame layout and writing

    /// <summary>RFC 9639 block size code of a block of <paramref name="n"/> samples (6 / 7: explicit 8 / 16-bit value).</summary>
    private static int BlockCode(int n)
    {
        int code = 7;
        if (n == 192) code = 1;
        else if (n == 576) code = 2;
        else if (n == 1152) code = 3;
        else if (n == 2304) code = 4;
        else if (n == 4608) code = 5;
        else if (n == 256) code = 8;
        else if (n == 512) code = 9;
        else if (n == 1024) code = 10;
        else if (n == 2048) code = 11;
        else if (n == 4096) code = 12;
        else if (n == 8192) code = 13;
        else if (n == 16384) code = 14;
        else if (n == 32768) code = 15;
        else if (n <= 256) code = 6;
        return code;
    }

    /// <summary>Bytes of the UTF-8-style coded frame number.</summary>
    private static int Utf8Bytes(long v)
    {
        int b = 7;
        if (v < 0x80) b = 1;
        else if (v < 0x800) b = 2;
        else if (v < 0x10000) b = 3;
        else if (v < 0x200000) b = 4;
        else if (v < 0x4000000) b = 5;
        else if (v < 0x80000000L) b = 6;
        return b;
    }

    /// <summary>Bits of a frame header (CRC-8 included).</summary>
    private static long HeaderBits(ArrayView<int> prm, int f, int n)
    {
        long bits = 32 + 8L * Utf8Bytes(f) + 8;
        int bc = BlockCode(n);
        if (bc == 6) bits += 8;
        if (bc == 7) bits += 16;
        int rc = prm[PRateCode];
        if (rc == 12) bits += 8;
        if (rc == 13) bits += 16;
        if (rc == 14) bits += 16;
        return bits;
    }

    /// <summary>
    /// One thread per frame: the channel assignment (for stereo the decorrelation with the fewest bits, or the one the
    /// options force) and the frame's byte count. With a least bit rate asked for, a frame of constant subframes only gets
    /// its last one coded with the fixed predictor of order 1, a bit a sample.
    /// </summary>
    public static void FrameSizeKernel(Index1D index, ArrayView<int> prm, ArrayView<int> sub, ArrayView<long> subBits, ArrayView<int> frameInfo, int firstFrame)
    {
        int lf = index;
        int f = firstFrame + lf;
        int n = FrameN(prm, f);
        int cands = prm[PCands], channels = prm[PChannels], stereo = prm[PStereo];
        long sb = (long)lf * cands;
        long fb = (long)lf * FrameInts;
        long bits = 0;
        int code = channels - 1;
        int c0 = 0, c1 = 1;
        if (stereo < 0)
        {
            for (int c = 0; c < channels; c++)
            {
                bits += subBits[sb + c];
                frameInfo[fb + FCand + c] = c;
            }
        }
        else
        {
            long b0 = subBits[sb], b1 = subBits[sb + 1], b2 = subBits[sb + 2], b3 = subBits[sb + 3];
            long indep = b0 + b1, leftSide = b0 + b3, rightSide = b3 + b1, midSide = b2 + b3;
            int mode = stereo;
            if (mode == 0)
            {
                mode = 4;
                long best = indep;
                if (leftSide < best) { best = leftSide; mode = 1; }
                if (rightSide < best) { best = rightSide; mode = 2; }
                if (midSide < best) { mode = 3; }
            }
            code = 1;
            bits = indep;
            if (mode == 1) { code = 8; c0 = 0; c1 = 3; bits = leftSide; }
            if (mode == 2) { code = 9; c0 = 3; c1 = 1; bits = rightSide; }
            if (mode == 3) { code = 10; c0 = 2; c1 = 3; bits = midSide; }
            frameInfo[fb + FCand] = c0;
            frameInfo[fb + FCand + 1] = c1;
        }
        if (prm[PLimit] != 0)
        {
            bool constant = true;
            long at = 0;
            int subInts = SubInts(prm);
            for (int c = 0; c < channels; c++)
            {
                at = (sb + frameInfo[fb + FCand + c]) * subInts;
                if (sub[at + SType] != TConstant) constant = false;
            }
            if (constant)
            {
                int type = TFixed;
                if (n == 1) type = TVerbatim;
                else bits += 6 + 4 + n - 1;
                sub[at + SType] = type;
                sub[at + SOrder] = 1;
                sub[at + SPo] = 0;
                sub[at + SMethod] = 0;
                sub[at + KAt(prm)] = 0;
            }
        }
        bits += HeaderBits(prm, f, n);
        frameInfo[fb + FCode] = code;
        frameInfo[fb + FBytes] = (int)((bits + 7) / 8 + 2);
    }

    /// <summary>One thread: each frame's byte offset (frames after the stream header), the running total, the smallest and largest frame.</summary>
    public static void OffsetsKernel(Index1D _, ArrayView<int> frameInfo, ArrayView<long> offsets, ArrayView<long> meta, int count)
    {
        long run = meta[MRun], mn = meta[MMinFrame], mx = meta[MMaxFrame];
        for (int lf = 0; lf < count; lf++)
        {
            long bytes = frameInfo[(long)lf * FrameInts + FBytes];
            offsets[lf] = run;
            run += bytes;
            if (bytes < mn) mn = bytes;
            if (bytes > mx) mx = bytes;
        }
        meta[MRun] = run;
        meta[MMinFrame] = mn;
        meta[MMaxFrame] = mx;
    }

    /// <summary>Bit writer state of one frame: output position, pending bits, running CRC-8 and CRC-16.</summary>
    private struct BitSink
    {
        public long Pos;
        public ulong Acc;
        public int Bits;
        public int Crc8;
        public int Crc16;
    }

    /// <summary>Append the low <paramref name="n"/> (0..33) bits of <paramref name="value"/>, MSB first.</summary>
    private static void Put(ArrayView<byte> output, ArrayView<int> crc, ref BitSink s, long value, int n)
    {
        ulong mask = (1UL << n) - 1;
        s.Acc = (s.Acc << n) | ((ulong)value & mask);
        s.Bits += n;
        bool go = s.Bits >= 8;
        while (go)
        {
            s.Bits -= 8;
            int b = (int)((s.Acc >> s.Bits) & 0xFF);
            output[s.Pos] = (byte)b;
            s.Pos++;
            s.Crc8 = crc[256 + (s.Crc8 ^ b)];
            s.Crc16 = ((s.Crc16 << 8) & 0xFFFF) ^ crc[((s.Crc16 >> 8) ^ b) & 0xFF];
            go = s.Bits >= 8;
        }
    }

    private static void PutZeros(ArrayView<byte> output, ArrayView<int> crc, ref BitSink s, long count)
    {
        long left = count;
        bool go = left >= 32;
        while (go)
        {
            Put(output, crc, ref s, 0, 32);
            left -= 32;
            go = left >= 32;
        }
        Put(output, crc, ref s, 0, (int)left);
    }

    /// <summary>One thread per frame: the frame's bytes at its offset (see the file header).</summary>
    public static void WriteFrameKernel(Index1D index, ArrayView<int> input, ArrayView<int> prm, ArrayView<int> sub, ArrayView<int> residual, ArrayView<int> frameInfo,
        ArrayView<long> offsets, ArrayView<int> crc, ArrayView<byte> output, int firstFrame)
    {
        int lf = index;
        int f = firstFrame + lf;
        int n = FrameN(prm, f);
        int cands = prm[PCands], channels = prm[PChannels], stereo = prm[PStereo];
        long fb = (long)lf * FrameInts;
        long frameStart = (long)f * prm[PBlock];
        var s = new BitSink();
        s.Pos = prm[PHeaderLen] + offsets[lf];

        // frame header (RFC 9639 section 9.1): sync + fixed block size strategy, codes, coded frame number, extras, CRC-8
        int bc = BlockCode(n);
        int rc = prm[PRateCode];
        Put(output, crc, ref s, 0xFFF8, 16);
        Put(output, crc, ref s, bc, 4);
        Put(output, crc, ref s, rc, 4);
        Put(output, crc, ref s, frameInfo[fb + FCode], 4);
        Put(output, crc, ref s, prm[PBpsCode], 3);
        Put(output, crc, ref s, 0, 1);
        int nb = Utf8Bytes(f);
        if (nb == 1) Put(output, crc, ref s, f, 8);
        else
        {
            long lead = (0xFF00 >> nb) & 0xFF;
            Put(output, crc, ref s, lead | ((long)f >> (6 * (nb - 1))), 8);
            for (int k = nb - 2; k >= 0; k--) Put(output, crc, ref s, 0x80 | (((long)f >> (6 * k)) & 0x3F), 8);
        }
        if (bc == 6) Put(output, crc, ref s, n - 1, 8);
        if (bc == 7) Put(output, crc, ref s, n - 1, 16);
        int rate = prm[PRate];
        if (rc == 12) Put(output, crc, ref s, rate / 1000, 8);
        if (rc == 13) Put(output, crc, ref s, rate, 16);
        if (rc == 14) Put(output, crc, ref s, rate / 10, 16);
        Put(output, crc, ref s, s.Crc8, 8);

        int subInts = SubInts(prm), ks = KAt(prm);
        for (int c = 0; c < channels; c++)
        {
            int cand = frameInfo[fb + FCand + c];
            long sc = (long)lf * cands + cand;
            long sb = sc * subInts;
            long at = sc * prm[PBlock];
            int type = sub[sb + SType];
            int sbps = CandBps(prm, cand);
            int wasted = sub[sb + SWasted];
            int ebps = sbps - wasted;
            int order = sub[sb + SOrder];
            int typeBits = 1;
            if (type == TConstant) typeBits = 0;
            if (type == TFixed) typeBits = 8 + order;
            if (type == TLpc) typeBits = 31 + order;
            Put(output, crc, ref s, typeBits, 7);       // zero bit + 6 type bits
            if (wasted > 0)
            {
                Put(output, crc, ref s, 1, 1);
                PutZeros(output, crc, ref s, wasted - 1);
                Put(output, crc, ref s, 1, 1);
            }
            else Put(output, crc, ref s, 0, 1);
            if (type == TConstant)
            {
                Put(output, crc, ref s, Cand(input, channels, stereo, frameStart, 0, cand), sbps);
                continue;
            }
            int warm = n;
            if (type != TVerbatim) warm = order;
            for (int i = 0; i < warm; i++)
                Put(output, crc, ref s, Cand(input, channels, stereo, frameStart, i, cand) >> wasted, ebps);
            if (type == TVerbatim) continue;
            if (type == TLpc)
            {
                int precision = sub[sb + SPrecision];
                Put(output, crc, ref s, precision - 1, 4);
                Put(output, crc, ref s, sub[sb + SShift], 5);
                for (int j = 0; j < order; j++) Put(output, crc, ref s, sub[sb + SCoef + j], precision);
            }
            int method = sub[sb + SMethod];
            int po = sub[sb + SPo];
            int paramBits = 4 + method;
            Put(output, crc, ref s, method, 2);
            Put(output, crc, ref s, po, 4);
            int len = n >> po;
            for (int p = 0; p < (1 << po); p++)
            {
                int k = sub[sb + ks + p];
                int start = p * len;
                if (p == 0) start = order;
                int end = (p + 1) * len;
                if (k < 0)
                {
                    // escape code (all parameter bits set), the width, the residuals as signed width-bit values
                    int width = -1 - k;
                    Put(output, crc, ref s, (1 << paramBits) - 1, paramBits);
                    Put(output, crc, ref s, width, 5);
                    if (width > 0)
                        for (int i = start; i < end; i++)
                            Put(output, crc, ref s, residual[at + i], width);
                    continue;
                }
                Put(output, crc, ref s, k, paramBits);
                for (int i = start; i < end; i++)
                {
                    long u = ZigZag(residual[at + i]);
                    PutZeros(output, crc, ref s, u >> k);
                    Put(output, crc, ref s, 1, 1);
                    Put(output, crc, ref s, u, k);
                }
            }
        }
        // byte alignment, then CRC-16 of everything before it
        if (s.Bits > 0) Put(output, crc, ref s, 0, 8 - s.Bits);
        Put(output, crc, ref s, s.Crc16, 16);
    }

    /// <summary>One thread: the smallest / largest frame size and the MD5 of the samples into STREAMINFO (bytes 12..17, 26..41).</summary>
    public static void PatchStreamInfoKernel(Index1D _, ArrayView<long> meta, ArrayView<uint> md5, ArrayView<byte> output, int frames)
    {
        long mn = 0, mx = 0;
        if (frames > 0) { mn = meta[MMinFrame]; mx = meta[MMaxFrame]; }
        for (int i = 0; i < 3; i++)
        {
            output[12 + i] = (byte)((mn >> (16 - 8 * i)) & 0xFF);
            output[15 + i] = (byte)((mx >> (16 - 8 * i)) & 0xFF);
        }
        for (int i = 0; i < 16; i++) output[26 + i] = (byte)md5[FlacMd5Gpu.Digest + i];
    }

    /// <summary>
    /// One thread per byte of the seek points whose frames this chunk holds (18 a point, RFC 9639 section 8.5.1): the frame's
    /// first sample, its place behind the first frame's start, its samples. <paramref name="points"/>: the frame of each point.
    /// </summary>
    public static void SeekPointsKernel(Index1D index, ArrayView<int> prm, ArrayView<int> points, ArrayView<long> offsets, ArrayView<byte> output, int firstFrame,
        int firstPoint, long table)
    {
        int point = index / 18;
        int b = index - point * 18;
        int f = points[firstPoint + point];
        long value = (long)f * prm[PBlock];
        int shift = 56 - 8 * b;
        if (b >= 8)
        {
            value = offsets[f - firstFrame];
            shift += 64;
        }
        if (b >= 16)
        {
            value = FrameN(prm, f);
            shift = 8 * (17 - b);
        }
        output[table + (long)firstPoint * 18 + index] = (byte)((value >> shift) & 0xFF);
    }

    /// <summary>One thread per byte: dst[first + i] = src[first + i].</summary>
    public static void CopyBytesKernel(Index1D index, ArrayView<byte> src, ArrayView<byte> dst, long first)
    {
        long i = first + index;
        dst[i] = src[i];
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L entropy on the accelerator (BSD, see NOTICE.md: src/dsp/lossless_enc.c VP8LFastLog2 / VP8LFastSLog2,
// FastLog2Slow_C / FastSLog2Slow_C, VP8LBitsEntropyUnrefined, GetEntropyUnrefined_C, GetCombinedEntropyUnrefined_C,
// ExtraCost_C; src/enc/histogram_enc.c BitsEntropyRefine, InitialHuffmanCost, FinalHuffmanCost, PopulationCost,
// VP8LHistogramEstimateBits, VP8LHistogramStoreRefs), statement for statement as the CPU reference has them.
//
// The fixed-point log tables (kLog2Table, kSLog2Table, 256 entries each) and the Windows-CRT exceptions travel in one long
// buffer (BuildTables): [0, 256) kLog2Table, [256, 512) kSLog2Table, Vp8lIntLog's ln constants (LnAt), then the exception
// count and the (v, delta) pairs in v order (ExceptionsAt). FastSLog2Slow / FastLog2Slow for v >= 65536 are libwebp's double
// formulas with the correctly rounded log, computed in integer arithmetic (Vp8lIntLog: the same integers, no f64), then
// the CRT's own integer where the table lists v (Plans/PLAN-Image-Codecs.md, "the entropy's doubles").
//
// A histogram is HistoInts ints (VP8LHistogram): literal (256 + 24 + cache codes, room for 1024), red, blue, alpha (256 each),
// distance (40), then palette_code_bits, trivial_symbol[5], bit_cost (2 ints), costs[5] (2 ints each), is_used[5], bin_id.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's VP8L entropy estimate as accelerator code.</summary>
internal static class Vp8lEntropyGpu
{
    public const int Log2PrecisionBits = 23;
    public const ulong Log2ReciprocalFixed = 12102203UL;
    public const double Log2ReciprocalFixedDouble = 12102203.161561485379934310913085937500;
    public const int LogLookupIdxMax = 256, ApproxLogWithCorrectionMax = 65536, ApproxLogMax = 4096;
    public const int NumLiteralCodes = 256, NumLengthCodes = 24, NumDistanceCodes = 40, CodeLengthCodes = 19;
    public const int NonTrivialSym = 0xffff;

    // histogram layout (ints)
    public const int HLiteral = 0, MaxLiteral = NumLiteralCodes + NumLengthCodes + 1024;
    public const int HRed = HLiteral + MaxLiteral, HBlue = HRed + 256, HAlpha = HBlue + 256, HDistance = HAlpha + 256;
    public const int HPaletteCodeBits = HDistance + NumDistanceCodes, HTrivial = HPaletteCodeBits + 1, HBitCost = HTrivial + 5,
        HCosts = HBitCost + 2, HIsUsed = HCosts + 10, HBinId = HIsUsed + 5;
    public const int HistoInts = HBinId + 1;

    /// <summary>VP8LHistogramNumCodes.</summary>
    public static int HistogramNumCodes(int paletteCodeBits) =>
        NumLiteralCodes + NumLengthCodes + ((paletteCodeBits > 0) ? (1 << paletteCodeBits) : 0);

    /// <summary>The table buffer: kLog2Table, kSLog2Table, the exception count, then (v, delta) pairs sorted by v.</summary>
    public static long[] BuildTables(uint[] log2Table, ulong[] slog2Table, IReadOnlyList<(uint V, long Delta)> exceptions)
    {
        var t = new long[ExceptionsAt + 1 + 2 * exceptions.Count];
        for (int i = 0; i < LogLookupIdxMax; i++)
        {
            t[i] = log2Table[i];
            t[LogLookupIdxMax + i] = (long)slog2Table[i];
        }
        for (int i = 0; i < Vp8lIntLog.LnTableLongs; i++) t[LnAt + i] = (long)Vp8lIntLog.LnTable[i];
        t[ExceptionsAt] = exceptions.Count;
        for (int k = 0; k < exceptions.Count; k++)
        {
            t[ExceptionsAt + 1 + 2 * k] = exceptions[k].V;
            t[ExceptionsAt + 2 + 2 * k] = exceptions[k].Delta;
        }
        return t;
    }

    /// <summary>The entropy tables' layout: log2, slog2 (LogLookupIdxMax each), Vp8lIntLog's ln constants, the CRT exceptions.</summary>
    public const int LnAt = 2 * LogLookupIdxMax, ExceptionsAt = LnAt + Vp8lIntLog.LnTableLongs;

    // ------------------------------------------------------------------ logs

    private static int BitsLog2Floor(uint n) => 31 - System.Numerics.BitOperations.LeadingZeroCount(n);

    /// <summary>DivRound for the signed 64-bit values libwebp rounds.</summary>
    public static long DivRound(long a, long b) => ((a < 0) == (b < 0)) ? ((a + b / 2) / b) : ((a - b / 2) / b);

    /// <summary>VP8LFastLog2.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    public static uint FastLog2(ArrayView<long> tables, uint v)
    {
        if (v < LogLookupIdxMax) return (uint)tables[(int)v];
        if (v < ApproxLogWithCorrectionMax)
        {
            uint origV = v;
            int logCnt = BitsLog2Floor(v) - 7;
            uint y = 1u << logCnt;
            v >>= logCnt;
            uint log2 = (uint)tables[(int)v] + ((uint)logCnt << Log2PrecisionBits);
            if (origV >= ApproxLogMax)
            {
                ulong correction = Log2ReciprocalFixed * (origV & (y - 1));
                log2 += (uint)DivRound((long)correction, origV);
            }
            return log2;
        }
        // (uint32_t)(LOG_2_RECIPROCAL_FIXED_DOUBLE * log((double)v) + .5): the CRT's log never changes this integer
        // in [65536, 2^29) (vp8l-gpu-check crlog-exceptions), so the correctly rounded one gives libwebp's value; computed
        // in integers (Vp8lIntLog: no f64 in the kernels, vp8l-gpu-check intlog)
        return Vp8lIntLog.FastLog2(tables, LnAt, v);
    }

    /// <summary>VP8LFastLog2 of v below 256 (the table alone).</summary>
    public static uint FastLog2Small(ArrayView<long> tables, int v) => (uint)tables[v];

    /// <summary>VP8LFastSLog2.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    public static ulong FastSLog2(ArrayView<long> tables, uint v)
    {
        if (v < LogLookupIdxMax) return (ulong)tables[LogLookupIdxMax + (int)v];
        if (v < ApproxLogWithCorrectionMax)
        {
            ulong origV = v;
            int logCnt = BitsLog2Floor(v) - 7;
            uint y = 1u << logCnt;
            v >>= logCnt;
            ulong correction = Log2ReciprocalFixed * (origV & (y - 1));
            return origV * ((ulong)tables[(int)v] + ((ulong)logCnt << Log2PrecisionBits)) + correction;
        }
        // (uint64_t)(LOG_2_RECIPROCAL_FIXED_DOUBLE * v * log((double)v) + .5) with the correctly rounded log, in integers
        // (Vp8lIntLog), then the CRT's own log where it differs
        ulong r = Vp8lIntLog.FastSLog2(tables, LnAt, v);
        return (ulong)((long)r + CrtException(tables, v));
    }

    /// <summary>The CRT's integer minus the correctly rounded one at v (0 unless the table lists v): a binary search.</summary>
    private static long CrtException(ArrayView<long> tables, uint v)
    {
        int b = ExceptionsAt;
        int lo = 0, hi = (int)tables[b] - 1;
        while (lo <= hi)
        {
            int mid = (lo + hi) >> 1;
            long mv = tables[b + 1 + 2 * mid];
            if (mv == v) return tables[b + 2 + 2 * mid];
            if (mv < v) lo = mid + 1;
            else hi = mid - 1;
        }
        return 0;
    }

    // ------------------------------------------------------------------ entropy of a population

    /// <summary>BitsEntropyRefine (the VP8LBitEntropy fields as values).</summary>
    public static ulong BitsEntropyRefine(ulong entropy, uint sum, int nonzeros, uint maxVal)
    {
        ulong mix;
        if (nonzeros < 5)
        {
            if (nonzeros <= 1) return 0;
            // two symbols: they will be 0 and 1 in a Huffman code; let's mix in a bit of entropy to favor good clustering
            // when distributions of these are combined
            if (nonzeros == 2)
            {
                return (ulong)DivRound((long)(99 * ((ulong)sum << Log2PrecisionBits) + entropy), 100);
            }
            // no matter what the entropy says, we cannot be better than min_limit with Huffman coding
            mix = nonzeros == 3 ? 950UL : 700UL;
        }
        else
        {
            mix = 627;
        }
        ulong minLimit = (ulong)(uint)(2 * sum - maxVal) << Log2PrecisionBits;
        minLimit = (ulong)DivRound((long)(mix * minLimit + (1000 - mix) * entropy), 1000);
        return (entropy < minLimit) ? minLimit : entropy;
    }

    /// <summary>VP8LBitsEntropy: VP8LBitsEntropyUnrefined then BitsEntropyRefine, of n counts at buf[off].</summary>
    public static ulong BitsEntropy(ArrayView<long> tables, ArrayView<int> buf, int off, int n)
    {
        ulong entropy = 0;
        uint sum = 0, maxVal = 0;
        int nonzeros = 0;
        // the counts' logs, then (i == n) the sum's: one FastSLog2 call site (a shader inlines every call)
        for (int i = 0; i <= n; ++i)
        {
            bool last = i == n;
            uint a = last ? sum : (uint)buf[off + i];
            if (last | (a != 0))
            {
                if (!last)
                {
                    sum += a;
                    ++nonzeros;
                    if (maxVal < a) maxVal = a;
                }
                ulong l = FastSLog2(tables, a);
                entropy = last ? l - entropy : entropy + l;
            }
        }
        return BitsEntropyRefine(entropy, sum, nonzeros, maxVal);
    }

    /// <summary>
    /// CombinedShannonEntropy_C of X[256] at b[xa] and Y[256] at b[ya]: an element contributes the logs of x and x + y (x
    /// nonzero) or of y (x zero, y nonzero), then the sums' logs. One FastSLog2 call site (a shader inlines every call).
    /// </summary>
    public static ulong CombinedShannonEntropy(ArrayView<long> tables, ArrayView<int> b, int xa, int ya)
    {
        ulong retval = 0, sums = 0;
        uint sumX = 0, sumXY = 0;
        for (int k = 0; k < 2 * 256 + 2; k++)
        {
            int i = k >> 1;
            bool second = (k & 1) != 0;
            bool tail = i == 256;
            uint v = 0;
            bool use;
            if (tail)
            {
                v = second ? sumXY : sumX;
                use = true;
            }
            else
            {
                uint x = (uint)b[xa + i], y = (uint)b[ya + i];
                if (x != 0)
                {
                    v = second ? x + y : x;
                    use = true;
                    if (second)
                    {
                        sumX += x;
                        sumXY += x + y;
                    }
                }
                else
                {
                    v = y;
                    use = (!second) & (y != 0);
                    if (use) sumXY += y;
                }
            }
            if (use)
            {
                ulong l = FastSLog2(tables, v);
                if (tail) sums += l;
                else retval += l;
            }
        }
        return sums - retval;
    }

    /// <summary>
    /// CombinedShannonEntropy's bins [lo, hi) of X at xa, Y at ya: the bins' FastSLog2 sum (retval) and their sum_x /
    /// sum_xy; CombinedShannonEntropy = SumsSLog2(sum_x, sum_xy) - retval over all bins (integer sums: split anyhow).
    /// </summary>
    public static void CombinedShannonEntropyPart(ArrayView<long> tables, ArrayView<int> b, int xa, int ya, int lo, int hi,
        out ulong retval, out uint sumX, out uint sumXY)
    {
        retval = 0;
        sumX = 0;
        sumXY = 0;
        for (int k = 2 * lo; k < 2 * hi; k++)
        {
            int i = k >> 1;
            bool second = (k & 1) != 0;
            uint x = (uint)b[xa + i], y = (uint)b[ya + i];
            uint v;
            bool use;
            if (x != 0)
            {
                v = second ? x + y : x;
                use = true;
                if (second)
                {
                    sumX += x;
                    sumXY += x + y;
                }
            }
            else
            {
                v = y;
                use = (!second) & (y != 0);
                if (use) sumXY += y;
            }
            if (use) retval += FastSLog2(tables, v);
        }
    }

    /// <summary>FastSLog2(sum_x) + FastSLog2(sum_xy) (CombinedShannonEntropy's tail; one FastSLog2 call site).</summary>
    public static ulong SumsSLog2(ArrayView<long> tables, uint sumX, uint sumXY)
    {
        ulong sums = 0;
        for (int k = 0; k < 2; k++) sums += FastSLog2(tables, k == 0 ? sumX : sumXY);
        return sums;
    }

    /// <summary>ShannonEntropy_C of n counts at b[off] (one FastSLog2 call site: the last iteration takes the sum).</summary>
    public static ulong ShannonEntropy(ArrayView<long> tables, ArrayView<int> b, int off, int n)
    {
        ulong retval = 0;
        uint sumX = 0;
        for (int i = 0; i <= n; ++i)
        {
            bool last = i == n;
            uint x = last ? sumX : (uint)b[off + i];
            if (last | (x != 0))
            {
                if (!last) sumX += x;
                ulong l = FastSLog2(tables, x);
                retval = last ? l - retval : retval + l;
            }
        }
        return retval;
    }

    /// <summary>InitialHuffmanCost.</summary>
    private static ulong InitialHuffmanCost()
    {
        const ulong kHuffmanCodeOfHuffmanCodeSize = CodeLengthCodes * 3;
        return (kHuffmanCodeOfHuffmanCodeSize << Log2PrecisionBits) - (ulong)DivRound(91L << Log2PrecisionBits, 10);
    }

    /// <summary>FinalHuffmanCost (the VP8LStreaks fields as values).</summary>
    public static ulong FinalHuffmanCost(int counts0, int counts1, int streaks00, int streaks01, int streaks10, int streaks11)
    {
        ulong retval = InitialHuffmanCost();
        uint retvalExtra = (uint)(counts0 * 1600 + 240 * streaks01);
        retvalExtra += (uint)(counts1 * 2640 + 720 * streaks11);
        retvalExtra += (uint)(1840 * streaks00);
        retvalExtra += (uint)(3360 * streaks10);
        return retval + ((ulong)retvalExtra << (Log2PrecisionBits - 10));
    }

    /// <summary>
    /// GetEntropyUnrefined_C (y &lt; 0) or GetCombinedEntropyUnrefined_C (the population is x[i] + y[i]) over one buffer,
    /// then BitsEntropyRefine + FinalHuffmanCost: libwebp's PopulationCost / GetCombinedEntropy value. Also returns the
    /// nonzero count and the last nonzero code (trivial_symbol) and whether a nonzero streak exists (is_used).
    /// </summary>
    public static ulong PopulationCost(ArrayView<long> tables, ArrayView<int> buf, int x, int y, int length,
        out int nonzeros, out int nonzeroCode, out bool isUsed)
    {
        ulong entropy = 0;
        uint sum = 0;
        nonzeros = 0;
        uint maxVal = 0;
        nonzeroCode = NonTrivialSym;
        int counts0 = 0, counts1 = 0, s00 = 0, s01 = 0, s10 = 0, s11 = 0;
        int iPrev = 0;
        uint prev = (uint)buf[x] + (y >= 0 ? (uint)buf[y] : 0u);
        int i;
        // i == length + 1 takes the sum's log (one FastSLog2 call site: a shader inlines every call)
        for (i = 1; i <= length + 1; ++i)
        {
            bool fin = i > length;
            uint val = i < length ? (uint)buf[x + i] + (y >= 0 ? (uint)buf[y + i] : 0u) : 0u;
            bool same = (i < length) & (val == prev);
            if (same) continue;
            // GetEntropyUnrefinedHelper(val, i, &prev, &i_prev, ...)
            int streak = i - iPrev;
            bool live = (!fin) & (prev != 0);
            if (live)
            {
                sum += prev * (uint)streak;
                nonzeros += streak;
                nonzeroCode = iPrev;
                if (maxVal < prev) maxVal = prev;
            }
            if (fin | live)
            {
                ulong l = FastSLog2(tables, fin ? sum : prev);
                entropy = fin ? l - entropy : entropy + l * (ulong)(long)streak;
            }
            if (!fin)
            {
                int big = (streak > 3) ? 1 : 0;
                if (prev != 0)
                {
                    counts1 += big;
                    if (big != 0) s11 += streak; else s10 += streak;
                }
                else
                {
                    counts0 += big;
                    if (big != 0) s01 += streak; else s00 += streak;
                }
                prev = val;
                iPrev = i;
            }
        }
        isUsed = s10 != 0 || s11 != 0;
        return BitsEntropyRefine(entropy, sum, nonzeros, maxVal) + FinalHuffmanCost(counts0, counts1, s00, s01, s10, s11);
    }

    /// <summary>ExtraCost_C.</summary>
    public static uint ExtraCost(ArrayView<int> buf, int off, int length)
    {
        uint cost = (uint)buf[off + 4] + (uint)buf[off + 5];
        for (int i = 2; i < length / 2 - 1; ++i)
            cost += (uint)i * ((uint)buf[off + 2 * i + 2] + (uint)buf[off + 2 * i + 3]);
        return cost;
    }

    /// <summary>GetPopulationInfo: population k (literal, red, blue, alpha, distance) of the histogram at h.</summary>
    public static void PopulationOf(ArrayView<int> buf, int h, int k, out int off, out int length)
    {
        off = h + (k == 0 ? HLiteral : k == 1 ? HRed : k == 2 ? HBlue : k == 3 ? HAlpha : HDistance);
        length = k == 0 ? HistogramNumCodes(buf[h + HPaletteCodeBits]) : k == 4 ? NumDistanceCodes : NumLiteralCodes;
    }

    /// <summary>VP8LHistogramEstimateBits of the histogram at h.</summary>
    public static ulong HistogramEstimateBits(ArrayView<long> tables, ArrayView<int> buf, int h)
    {
        ulong cost = 0;
        // the five populations through ONE PopulationCost site (in WGSL every call site is a copy of the callee)
        for (int k = 0; k < 5; k++)
        {
            PopulationOf(buf, h, k, out int off, out int length);
            cost += PopulationCost(tables, buf, off, -1, length, out _, out _, out _);
        }
        cost += (ulong)(ExtraCost(buf, h + HLiteral + NumLiteralCodes, NumLengthCodes) +
                        ExtraCost(buf, h + HDistance, NumDistanceCodes)) << Log2PrecisionBits;
        return cost;
    }

    // ------------------------------------------------------------------ kernels

    /// <summary>
    /// VP8LHistogramStoreRefs without a distance modifier, one thread a reference (counting is order-free: atomics): refs of
    /// 3 ints (mode, length, argb / distance / cache index). The histogram must be cleared first.
    /// </summary>
    public static void StoreRefsKernel(Index1D r, ArrayView<int> refs, ArrayView<int> buf, int h)
    {
        if (r >= refs[0]) return;
        int mode = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r], len = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1];
        uint v = (uint)refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 2];
        if (mode == 0)
        {
            Atomic.Add(ref buf[h + HAlpha + (int)((v >> 24) & 0xff)], 1);
            Atomic.Add(ref buf[h + HRed + (int)((v >> 16) & 0xff)], 1);
            Atomic.Add(ref buf[h + HLiteral + (int)((v >> 8) & 0xff)], 1);
            Atomic.Add(ref buf[h + HBlue + (int)(v & 0xff)], 1);
        }
        else if (mode == 1)
        {
            Atomic.Add(ref buf[h + HLiteral + NumLiteralCodes + NumLengthCodes + (int)v], 1);
        }
        else
        {
            Vp8lStoreGpu.PrefixEncode(len, out int code, out _, out _);
            Atomic.Add(ref buf[h + HLiteral + NumLiteralCodes + code], 1);
            Vp8lStoreGpu.PrefixEncode((int)v, out code, out _, out _);
            Atomic.Add(ref buf[h + HDistance + code], 1);
        }
    }

    /// <summary>VP8LHistogramEstimateBits of histogram i (at i * HistoInts) into out[i] (one thread a histogram).</summary>
    public static void EstimateBitsKernel(Index1D i, ArrayView<long> tables, ArrayView<int> buf, ArrayView<long> outBits) =>
        outBits[i] = (long)HistogramEstimateBits(tables, buf, i * HistoInts);
}

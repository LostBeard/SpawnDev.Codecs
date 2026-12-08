// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8LGetHistoImageSymbols on the accelerator (BSD, see NOTICE.md: src/enc/histogram_enc.c HistogramBuild,
// HistogramCopyAndAnalyze, ComputeHistogramCost, HistogramAnalyzeEntropyBin, GetBinIdForEntropy, GetHistoBinIndex,
// HistogramCombineEntropyBin, HistogramAdd, HistogramAddEval, HistogramAddThresh, GetCombinedHistogramEntropy,
// GetCombinedEntropy, HistogramCombineStochastic (MyRand), the HistoQueue, HistogramCombineGreedy, HistogramRemap,
// VP8LHistogramSetClear, GetCombineCostFactor), statement for statement as the CPU reference has them.
//
// A histogram set is libwebp's: a pointer array over histogram blocks (here: indices into one int buffer of
// Vp8lEntropyGpu.HistoInts-int histograms), so pointer swaps (HistogramCombineEntropyBin's cur_combo) and
// VP8LHistogramSetClear's pointer reset behave as in C. Long fields (bit_cost, costs[5]) are two ints (low, high).
//
// The int buffer `w` (Layout): scalars, then the orig set's pointers, the image set's pointers, the bins, the stochastic /
// greedy queue, per-reference tile indices, then the histogram blocks: orig (raw size), image (raw size), cur_combo.
// Serial phases are bounded launches with their state in the scalars.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's histogram image clustering as accelerator kernels.</summary>
public static class Vp8lClusterGpu
{
    private const int HI = Vp8lEntropyGpu.HistoInts;
    private const int NumPartitions = 4, BinSize = NumPartitions * NumPartitions * NumPartitions, MaxHistoGreedy = 100;
    private const int NonTrivial = Vp8lEntropyGpu.NonTrivialSym;
    private const int Literal = 0, Red = 1, Blue = 2, Alpha = 3, Distance = 4;

    // scalars
    private const int SOrigSize = 0, SImageSize = 1, SCurCombo = 2, SRefPos = 3, SX = 4, SY = 5, SIdx = 6, SSeed = 7,
        STries = 8, SIter = 9, SOuterIters = 10, SNumTriesNoSuccess = 11, SQSize = 12, SDoGreedy = 13, SPhaseDone = 14,
        SRaw = 15, SMin = 16, SQMax = 17, SRemapI = 18;
    private const int Scalars = 32;
    // a queue pair: idx1, idx2, cost_diff (2), cost_combo (2), costs[5] (10)
    public const int PairInts = 16;
    private const int PIdx1 = 0, PIdx2 = 1, PCostDiff = 2, PCostCombo = 4, PCosts = 6;

    /// <summary>The layout of the work buffer for raw (tile) histograms, references and the greedy queue size.</summary>
    public readonly struct Layout
    {
        public readonly int Raw, OrigPtr, ImagePtr, BinFirst, BinFailures, Queue, RefTile, Blocks, Ints, Symbols, Scratch;
        public Layout(int raw, int refCount)
        {
            Raw = raw;
            OrigPtr = Scalars;
            ImagePtr = OrigPtr + raw;
            BinFirst = ImagePtr + raw;
            BinFailures = BinFirst + BinSize;
            Queue = BinFailures + BinSize;
            int qMax = MaxHistoGreedy * MaxHistoGreedy + 1;
            RefTile = Queue + qMax * PairInts;
            Symbols = RefTile + refCount;
            Scratch = Symbols + raw;   // 10 ints a remap input (its pair costs), then 10 for the bin combine
            Blocks = Scratch + 10 * raw + 10;
            Ints = Blocks + (2 * raw + 1) * HI;
        }
        public int OrigBlock(int i) => Blocks + i * HI;
        public int ImageBlock(int i) => Blocks + (Raw + i) * HI;
        public int ComboBlock => Blocks + 2 * Raw * HI;
        public int CombineCosts => Scratch + 10 * Raw;
    }

    // ------------------------------------------------------------------ longs and histogram fields

    private static long GetL(ArrayView<int> w, int at) => (long)(((ulong)(uint)w[at + 1] << 32) | (uint)w[at]);
    private static void SetL(ArrayView<int> w, int at, long v)
    {
        w[at] = (int)(uint)(ulong)v;
        w[at + 1] = (int)(uint)((ulong)v >> 32);
    }

    private static ulong BitCost(ArrayView<int> w, int h) => (ulong)GetL(w, h + Vp8lEntropyGpu.HBitCost);
    private static ulong Cost(ArrayView<int> w, int h, int k) => (ulong)GetL(w, h + Vp8lEntropyGpu.HCosts + 2 * k);
    private static int Trivial(ArrayView<int> w, int h, int k) => w[h + Vp8lEntropyGpu.HTrivial + k];
    private static bool IsUsed(ArrayView<int> w, int h, int k) => w[h + Vp8lEntropyGpu.HIsUsed + k] != 0;

    /// <summary>The ZeroAll of a block (arrays and stats to 0, palette_code_bits kept).</summary>
    private static void ZeroAll(ArrayView<int> w, int h)
    {
        int pcb = w[h + Vp8lEntropyGpu.HPaletteCodeBits];
        for (int i = 0; i < HI; i++) w[h + i] = 0;
        w[h + Vp8lEntropyGpu.HPaletteCodeBits] = pcb;
    }

    /// <summary>HistogramCopy (the literal part as long as dst's palette code bits say).</summary>
    private static void HistogramCopy(ArrayView<int> w, int src, int dst)
    {
        int literalSize = Vp8lEntropyGpu.HistogramNumCodes(w[dst + Vp8lEntropyGpu.HPaletteCodeBits]);
        for (int i = 0; i < literalSize; i++) w[dst + Vp8lEntropyGpu.HLiteral + i] = w[src + Vp8lEntropyGpu.HLiteral + i];
        for (int i = Vp8lEntropyGpu.HRed; i < HI; i++) w[dst + i] = w[src + i];
    }

    /// <summary>ComputeHistogramCost: every population's cost, trivial symbol and use; bit_cost their sum.</summary>
    private static void ComputeHistogramCost(ArrayView<long> tables, ArrayView<int> w, int h)
    {
        ulong sum = 0;
        for (int k = 0; k < 5; ++k)
        {
            Vp8lEntropyGpu.PopulationOf(w, h, k, out int off, out int length);
            ulong c = Vp8lEntropyGpu.PopulationCost(tables, w, off, -1, length, out int nonzeros, out int nonzeroCode, out bool used);
            w[h + Vp8lEntropyGpu.HTrivial + k] = nonzeros == 1 ? nonzeroCode : NonTrivial;
            w[h + Vp8lEntropyGpu.HIsUsed + k] = used ? 1 : 0;
            SetL(w, h + Vp8lEntropyGpu.HCosts + 2 * k, (long)c);
            sum += c;
        }
        SetL(w, h + Vp8lEntropyGpu.HBitCost, (long)sum);
    }

    /// <summary>GetCombinedEntropy of population k of h1 and h2.</summary>
    private static ulong GetCombinedEntropy(ArrayView<long> tables, ArrayView<int> w, int h1, int h2, int k)
    {
        bool isH1Used = IsUsed(w, h1, k), isH2Used = IsUsed(w, h2, k);
        bool isTrivial = Trivial(w, h1, k) != NonTrivial && Trivial(w, h1, k) == Trivial(w, h2, k);
        if (isTrivial || !isH1Used || !isH2Used)
        {
            if (isH1Used) return Cost(w, h1, k);
            return Cost(w, h2, k);
        }
        Vp8lEntropyGpu.PopulationOf(w, h1, k, out int x, out int length);
        Vp8lEntropyGpu.PopulationOf(w, h2, k, out int y, out _);
        return Vp8lEntropyGpu.PopulationCost(tables, w, x, y, length, out _, out _, out _);
    }

    /// <summary>GetCombinedHistogramEntropy: costs[5] into w[costsAt] (2 ints each).</summary>
    private static bool GetCombinedHistogramEntropy(ArrayView<long> tables, ArrayView<int> w, int a, int b, long costThresholdIn,
        out ulong cost, int costsAt)
    {
        ulong costThreshold = (ulong)costThresholdIn;
        cost = 0;
        if (costThresholdIn <= 0) return false;
        for (int i = 0; i < 5; ++i)
        {
            ulong c = GetCombinedEntropy(tables, w, a, b, i);
            SetL(w, costsAt + 2 * i, (long)c);
            cost += c;
            if (cost >= costThreshold) return false;
        }
        return true;
    }

    private static long SaturateAdd(ulong a, long b)
    {
        if (b < 0 || (long)a <= long.MaxValue - b) return b + (long)a;
        return long.MaxValue;
    }

    /// <summary>HistogramAdd(h1, h2, hout), hout possibly == h2.</summary>
    private static void HistogramAdd(ArrayView<int> w, int h1, int h2, int hout)
    {
        for (int i = 0; i < 5; ++i)
        {
            Vp8lEntropyGpu.PopulationOf(w, h1, i, out int p1, out int length);
            Vp8lEntropyGpu.PopulationOf(w, h2, i, out int p2, out _);
            Vp8lEntropyGpu.PopulationOf(w, hout, i, out int po, out _);
            if (h2 == hout)
            {
                if (IsUsed(w, h1, i))
                {
                    if (IsUsed(w, hout, i))
                    {
                        for (int k = 0; k < length; ++k) w[po + k] += w[p1 + k];
                    }
                    else
                    {
                        for (int k = 0; k < length; ++k) w[po + k] = w[p1 + k];
                    }
                }
            }
            else
            {
                if (IsUsed(w, h1, i))
                {
                    if (IsUsed(w, h2, i))
                    {
                        for (int k = 0; k < length; ++k) w[po + k] = w[p1 + k] + w[p2 + k];
                    }
                    else
                    {
                        for (int k = 0; k < length; ++k) w[po + k] = w[p1 + k];
                    }
                }
                else if (IsUsed(w, h2, i))
                {
                    for (int k = 0; k < length; ++k) w[po + k] = w[p2 + k];
                }
                else
                {
                    for (int k = 0; k < length; ++k) w[po + k] = 0;
                }
            }
        }
        for (int i = 0; i < 5; ++i)
        {
            int t1 = Trivial(w, h1, i), t2 = Trivial(w, h2, i);
            w[hout + Vp8lEntropyGpu.HTrivial + i] = t1 == t2 ? t1 : NonTrivial;
            w[hout + Vp8lEntropyGpu.HIsUsed + i] = (IsUsed(w, h1, i) || IsUsed(w, h2, i)) ? 1 : 0;
        }
    }

    /// <summary>UpdateHistogramCost from 2-int costs at costsAt.</summary>
    private static void UpdateHistogramCost(ArrayView<int> w, ulong bitCost, int costsAt, int h)
    {
        SetL(w, h + Vp8lEntropyGpu.HBitCost, (long)bitCost);
        for (int i = 0; i < 10; i++) w[h + Vp8lEntropyGpu.HCosts + i] = w[costsAt + i];
    }

    // ------------------------------------------------------------------ build, copy, analyze

    /// <summary>
    /// HistogramBuild's walk: each reference's tile index (refTile), over refs [w[SRefPos], + maxRefs) (one thread; x = y = 0
    /// and w[SRefPos] = 0 before the first launch).
    /// </summary>
    public static void TileWalkKernel(Index1D _, ArrayView<int> refs, int xsize, int histoBits, ArrayView<int> w,
        int refTileAt, int maxRefs)
    {
        int histoXsize = Vp8lStoreGpu.SubSampleSize(xsize, histoBits);
        int r = w[SRefPos], x = w[SX], y = w[SY];
        int refCount = refs[0];
        int end = r + maxRefs < refCount ? r + maxRefs : refCount;
        for (; r < end; ++r)
        {
            w[refTileAt + r] = (y >> histoBits) * histoXsize + (x >> histoBits);
            x += refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1];
            while (x >= xsize)
            {
                x -= xsize;
                ++y;
            }
        }
        w[SRefPos] = r;
        w[SX] = x;
        w[SY] = y;
    }

    /// <summary>VP8LHistogramSetClear of the orig set's block i (one thread a block): palette code bits, zeroed, pointer reset.</summary>
    public static void ClearOrigKernel(Index1D i, ArrayView<int> w, int origPtr, int blocks, int cacheBits)
    {
        int h = blocks + i * HI;
        for (int k = 0; k < HI; k++) w[h + k] = 0;
        w[h + Vp8lEntropyGpu.HPaletteCodeBits] = cacheBits;
        w[origPtr + i] = h;
    }

    /// <summary>HistogramBuild's adds: reference r into its tile's histogram (atomics).</summary>
    public static void TileAddKernel(Index1D r, ArrayView<int> refs, ArrayView<int> w, int refTileAt, int blocks)
    {
        if (r >= refs[0]) return;
        int h = blocks + w[refTileAt + r] * HI;
        int mode = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r], len = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1];
        uint v = (uint)refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 2];
        if (mode == 0)
        {
            Atomic.Add(ref w[h + Vp8lEntropyGpu.HAlpha + (int)((v >> 24) & 0xff)], 1);
            Atomic.Add(ref w[h + Vp8lEntropyGpu.HRed + (int)((v >> 16) & 0xff)], 1);
            Atomic.Add(ref w[h + Vp8lEntropyGpu.HLiteral + (int)((v >> 8) & 0xff)], 1);
            Atomic.Add(ref w[h + Vp8lEntropyGpu.HBlue + (int)(v & 0xff)], 1);
        }
        else if (mode == 1)
        {
            Atomic.Add(ref w[h + Vp8lEntropyGpu.HLiteral + Vp8lEntropyGpu.NumLiteralCodes + Vp8lEntropyGpu.NumLengthCodes + (int)v], 1);
        }
        else
        {
            Vp8lStoreGpu.PrefixEncode(len, out int code, out _, out _);
            Atomic.Add(ref w[h + Vp8lEntropyGpu.HLiteral + Vp8lEntropyGpu.NumLiteralCodes + code], 1);
            Vp8lStoreGpu.PrefixEncode((int)v, out code, out _, out _);
            Atomic.Add(ref w[h + Vp8lEntropyGpu.HDistance + code], 1);
        }
    }

    /// <summary>ComputeHistogramCost of orig histogram i (one thread a histogram).</summary>
    public static void OrigCostKernel(Index1D i, ArrayView<long> tables, ArrayView<int> w, int origPtr) =>
        ComputeHistogramCost(tables, w, w[origPtr + i]);

    /// <summary>
    /// HistogramCopyAndAnalyze's compaction (one thread): unused tiles' orig pointers become -1 (NULL), the used ones are copied
    /// in order into the image set (its pointers reset to its blocks: the set as VP8LAllocateHistogramSet leaves it); then
    /// HistogramAnalyzeEntropyBin's ranges and bin ids when entropyCombine.
    /// </summary>
    public static void CopyAnalyzeKernel(Index1D _, ArrayView<int> w, int raw, int origPtr, int imagePtr, int imageBlocks,
        int cacheBits, int lowEffort)
    {
        for (int i = 0; i < raw; i++)
        {
            int h = imageBlocks + i * HI;
            w[imagePtr + i] = h;
            w[h + Vp8lEntropyGpu.HPaletteCodeBits] = cacheBits;
        }
        int size = 0;
        for (int i = 0; i < raw; ++i)
        {
            int h = w[origPtr + i];
            if (!IsUsed(w, h, Literal) && !IsUsed(w, h, Red) && !IsUsed(w, h, Blue) && !IsUsed(w, h, Alpha) && !IsUsed(w, h, Distance))
            {
                w[origPtr + i] = -1;
            }
            else
            {
                HistogramCopy(w, h, w[imagePtr + size]);
                ++size;
            }
        }
        w[SImageSize] = size;
        w[SRaw] = raw;
    }

    /// <summary>GetBinIdForEntropy (libwebp's double arithmetic).</summary>
    private static int GetBinIdForEntropy(ulong min, ulong max, ulong val)
    {
        ulong range = max - min;
        if (range > 0)
        {
            ulong delta = val - min;
            return (int)((NumPartitions - 1e-6) * (double)delta / (double)range);
        }
        return 0;
    }

    /// <summary>HistogramAnalyzeEntropyBin (one thread).</summary>
    public static void AnalyzeEntropyBinKernel(Index1D _, ArrayView<int> w, int imagePtr, int lowEffort)
    {
        int size = w[SImageSize];
        ulong litMax = 0, litMin = ulong.MaxValue, redMax = 0, redMin = ulong.MaxValue, blueMax = 0, blueMin = ulong.MaxValue;
        for (int i = 0; i < size; ++i)
        {
            int h = w[imagePtr + i];
            ulong cl = Cost(w, h, Literal), cr = Cost(w, h, Red), cb = Cost(w, h, Blue);
            if (litMax < cl) litMax = cl;
            if (litMin > cl) litMin = cl;
            if (redMax < cr) redMax = cr;
            if (redMin > cr) redMin = cr;
            if (blueMax < cb) blueMax = cb;
            if (blueMin > cb) blueMin = cb;
        }
        for (int i = 0; i < size; ++i)
        {
            int h = w[imagePtr + i];
            int binId = GetBinIdForEntropy(litMin, litMax, Cost(w, h, Literal));
            if (lowEffort == 0)
            {
                binId = binId * NumPartitions + GetBinIdForEntropy(redMin, redMax, Cost(w, h, Red));
                binId = binId * NumPartitions + GetBinIdForEntropy(blueMin, blueMax, Cost(w, h, Blue));
            }
            w[h + Vp8lEntropyGpu.HBinId] = binId;
        }
    }

    // ------------------------------------------------------------------ HistogramCombineEntropyBin

    /// <summary>
    /// HistogramCombineEntropyBin over idx steps [w[SIdx], + maxSteps) (one thread). Before the first launch: bins cleared
    /// (BinStartKernel), w[SIdx] = 0, w[SCurCombo] = the cur_combo block (palette code bits set). costsAt: 10 scratch ints.
    /// </summary>
    public static void CombineEntropyBinKernel(Index1D _, ArrayView<long> tables, ArrayView<int> w, int imagePtr, int binFirst,
        int binFailures, int combineCostFactor, int lowEffort, int costsAt, int maxSteps)
    {
        int idx = w[SIdx];
        int curCombo = w[SCurCombo];
        for (int s = 0; s < maxSteps && idx < w[SImageSize]; s++)
        {
            int hIdx = w[imagePtr + idx];
            int binId = w[hIdx + Vp8lEntropyGpu.HBinId];
            int first = w[binFirst + binId];
            if (first == -1)
            {
                w[binFirst + binId] = idx;
                ++idx;
            }
            else if (lowEffort != 0)
            {
                HistogramAdd(w, hIdx, w[imagePtr + first], w[imagePtr + first]);
                RemoveHistogram(w, imagePtr, idx);
            }
            else
            {
                // try to merge #idx into #first (both share the same bin_id)
                ulong bitCost = BitCost(w, hIdx);
                long bitCostThresh = -Vp8lEntropyGpu.DivRound((long)bitCost * combineCostFactor, 100);
                int hFirst = w[imagePtr + first];
                if (HistogramAddEval(tables, w, hFirst, hIdx, curCombo, bitCostThresh, costsAt))
                {
                    const int maxCombineFailures = 32;
                    // try to merge two histograms only if the combo is a trivial one or the two candidate histograms are
                    // already non-trivial; for some images, 'try_combine' turns out to be false for a lot of histogram pairs;
                    // in that case, we fallback to combining histograms as usual to avoid increasing the header size
                    bool tryCombine = Trivial(w, curCombo, Red) != NonTrivial && Trivial(w, curCombo, Blue) != NonTrivial &&
                                      Trivial(w, curCombo, Alpha) != NonTrivial;
                    if (!tryCombine)
                    {
                        tryCombine = Trivial(w, hIdx, Red) == NonTrivial || Trivial(w, hIdx, Blue) == NonTrivial ||
                                     Trivial(w, hIdx, Alpha) == NonTrivial;
                        tryCombine &= Trivial(w, hFirst, Red) == NonTrivial || Trivial(w, hFirst, Blue) == NonTrivial ||
                                      Trivial(w, hFirst, Alpha) == NonTrivial;
                    }
                    if (tryCombine || w[binFailures + binId] >= maxCombineFailures)
                    {
                        // move the (better) merged histogram to its final slot: HistogramSwap(&cur_combo, &histograms[first])
                        w[imagePtr + first] = curCombo;
                        curCombo = hFirst;
                        RemoveHistogram(w, imagePtr, idx);
                    }
                    else
                    {
                        ++w[binFailures + binId];
                        ++idx;
                    }
                }
                else
                {
                    ++idx;
                }
            }
        }
        w[SIdx] = idx;
        w[SCurCombo] = curCombo;
        if (idx >= w[SImageSize] && lowEffort != 0) w[SPhaseDone] = 1;   // ComputeHistogramCost of every histogram follows
    }

    /// <summary>bin_first = -1, bin_failures = 0 (one thread a bin).</summary>
    public static void BinStartKernel(Index1D i, ArrayView<int> w, int binFirst, int binFailures)
    {
        w[binFirst + i] = -1;
        w[binFailures + i] = 0;
    }

    /// <summary>ComputeHistogramCost of image histogram i (low effort, after the bin combine; one thread a histogram).</summary>
    public static void ImageCostKernel(Index1D i, ArrayView<long> tables, ArrayView<int> w, int imagePtr)
    {
        if (i < w[SImageSize]) ComputeHistogramCost(tables, w, w[imagePtr + i]);
    }

    /// <summary>HistogramSetRemoveHistogram.</summary>
    private static void RemoveHistogram(ArrayView<int> w, int imagePtr, int i)
    {
        w[imagePtr + i] = w[imagePtr + w[SImageSize] - 1];
        --w[SImageSize];
    }

    /// <summary>HistogramAddEval.</summary>
    private static bool HistogramAddEval(ArrayView<long> tables, ArrayView<int> w, int a, int b, int output, long costThreshold,
        int costsAt)
    {
        ulong sumCost = BitCost(w, a) + BitCost(w, b);
        costThreshold = SaturateAdd(sumCost, costThreshold);
        if (!GetCombinedHistogramEntropy(tables, w, a, b, costThreshold, out ulong bitCost, costsAt)) return false;
        HistogramAdd(w, a, b, output);
        UpdateHistogramCost(w, bitCost, costsAt, output);
        return true;
    }

    /// <summary>HistogramAddThresh.</summary>
    private static bool HistogramAddThresh(ArrayView<long> tables, ArrayView<int> w, int a, int b, long costThreshold,
        out long costOut, int costsAt)
    {
        costOut = 0;
        costThreshold = SaturateAdd(BitCost(w, a), costThreshold);
        if (!GetCombinedHistogramEntropy(tables, w, a, b, costThreshold, out ulong cost, costsAt)) return false;
        costOut = (long)cost - (long)BitCost(w, a);
        return true;
    }

    // ------------------------------------------------------------------ the HistoQueue

    private static int PairAt(int queue, int p) => queue + p * PairInts;

    private static void CopyPair(ArrayView<int> w, int from, int to)
    {
        for (int k = 0; k < PairInts; k++) w[to + k] = w[from + k];
    }

    private static void SwapPairs(ArrayView<int> w, int a, int b)
    {
        for (int k = 0; k < PairInts; k++)
        {
            int t = w[a + k];
            w[a + k] = w[b + k];
            w[b + k] = t;
        }
    }

    /// <summary>HistoQueuePopPair.</summary>
    private static void PopPair(ArrayView<int> w, int queue, int p)
    {
        CopyPair(w, PairAt(queue, w[SQSize] - 1), PairAt(queue, p));
        --w[SQSize];
    }

    /// <summary>HistoQueueUpdateHead.</summary>
    private static void UpdateHead(ArrayView<int> w, int queue, int p)
    {
        if (GetL(w, PairAt(queue, p) + PCostDiff) < GetL(w, PairAt(queue, 0) + PCostDiff)) SwapPairs(w, PairAt(queue, 0), PairAt(queue, p));
    }

    /// <summary>HistoQueueFixPair.</summary>
    private static void FixPair(ArrayView<int> w, int pair, int badId, int goodId)
    {
        if (w[pair + PIdx1] == badId) w[pair + PIdx1] = goodId;
        if (w[pair + PIdx2] == badId) w[pair + PIdx2] = goodId;
        if (w[pair + PIdx1] > w[pair + PIdx2])
        {
            int tmp = w[pair + PIdx1];
            w[pair + PIdx1] = w[pair + PIdx2];
            w[pair + PIdx2] = tmp;
        }
    }

    /// <summary>HistoQueueUpdatePair (the pair's indices name image histograms).</summary>
    private static bool UpdatePair(ArrayView<long> tables, ArrayView<int> w, int imagePtr, int pair, long costThreshold)
    {
        int h1 = w[imagePtr + w[pair + PIdx1]], h2 = w[imagePtr + w[pair + PIdx2]];
        long sumCost = (long)(BitCost(w, h1) + BitCost(w, h2));
        costThreshold = SaturateAdd((ulong)sumCost, costThreshold);
        bool ok = GetCombinedHistogramEntropy(tables, w, h1, h2, costThreshold, out ulong combo, pair + PCosts);
        SetL(w, pair + PCostCombo, (long)combo);
        if (!ok) return false;
        SetL(w, pair + PCostDiff, (long)combo - sumCost);
        return true;
    }

    /// <summary>HistoQueuePush; returns the pair's cost_diff (0 when not pushed).</summary>
    private static long Push(ArrayView<long> tables, ArrayView<int> w, int imagePtr, int queue, int idx1, int idx2, long threshold)
    {
        // stop here if the queue is full
        if (w[SQSize] == w[SQMax]) return 0;
        if (idx1 > idx2)
        {
            int tmp = idx2;
            idx2 = idx1;
            idx1 = tmp;
        }
        int pair = PairAt(queue, w[SQSize]);   // build it in the next slot
        w[pair + PIdx1] = idx1;
        w[pair + PIdx2] = idx2;
        // do not even consider the pair if it does not improve the entropy
        if (!UpdatePair(tables, w, imagePtr, pair, threshold)) return 0;
        // libwebp returns the pushed pair's cost_diff from its local copy: read it before UpdateHead may swap the slot
        long costDiff = GetL(w, pair + PCostDiff);
        w[SQSize]++;
        UpdateHead(w, queue, w[SQSize] - 1);
        return costDiff;
    }

    // ------------------------------------------------------------------ stochastic and greedy

    /// <summary>
    /// HistogramCombineStochastic's start (one thread): seed 1, the iteration counts, the queue (9 pairs); do_greedy when the
    /// set is already below min_cluster_size.
    /// </summary>
    public static void StochasticStartKernel(Index1D _, ArrayView<int> w, int minClusterSize)
    {
        w[SSeed] = 1;
        w[STries] = 0;
        w[SIter] = 0;
        w[SOuterIters] = w[SImageSize];
        w[SNumTriesNoSuccess] = w[SImageSize] / 2;
        w[SQSize] = 0;
        w[SQMax] = 9;
        w[SMin] = minClusterSize;
        w[SPhaseDone] = 0;
        if (w[SImageSize] < minClusterSize)
        {
            w[SDoGreedy] = 1;
            w[SPhaseDone] = 1;
        }
    }

    /// <summary>HistogramCombineStochastic's outer iterations [w[SIter], + maxIters) (one thread); w[SPhaseDone] = 1 at the end.</summary>
    public static void StochasticKernel(Index1D _, ArrayView<long> tables, ArrayView<int> w, int imagePtr, int queue, int maxIters)
    {
        if (w[SPhaseDone] != 0) return;
        int minClusterSize = w[SMin];
        int outerIters = w[SOuterIters], numTriesNoSuccess = w[SNumTriesNoSuccess];
        uint seed = (uint)w[SSeed];
        int iter = w[SIter];
        int tries = w[STries];
        int stop = iter + maxIters;
        bool finished = false;
        for (; ; ++iter)
        {
            // for (iter = 0; iter < outer_iters && image_histo->size >= min_cluster_size && ++tries_with_no_success <
            // num_tries_no_success; ++iter)
            if (!(iter < outerIters && w[SImageSize] >= minClusterSize && ++tries < numTriesNoSuccess)) { finished = true; break; }
            if (iter >= stop) { --tries; break; }   // resume here next launch (the ++ above is redone then)
            long bestCost = (w[SQSize] == 0) ? 0 : GetL(w, PairAt(queue, 0) + PCostDiff);
            int size = w[SImageSize];
            uint randRange = (uint)((size - 1) * size);
            // the number of tries is proportional to the number of histograms
            int numTries = size / 2;
            for (int j = 0; w[SImageSize] >= 2 && j < numTries; ++j)
            {
                // choose two different histograms at random and try to combine them
                seed = (uint)(((ulong)seed * 48271u) % 2147483647u);
                uint tmp = seed % randRange;
                uint idx1 = tmp / (uint)(w[SImageSize] - 1);
                uint idx2 = tmp % (uint)(w[SImageSize] - 1);
                if (idx2 >= idx1) ++idx2;
                // calculate cost reduction on combination
                long currCost = Push(tables, w, imagePtr, queue, (int)idx1, (int)idx2, bestCost);
                if (currCost < 0)
                {
                    // found a better pair?
                    bestCost = currCost;
                    // empty the queue if we reached full capacity
                    if (w[SQSize] == w[SQMax]) break;
                }
            }
            if (w[SQSize] == 0) continue;

            // merge the two best histograms
            int bestIdx1 = w[PairAt(queue, 0) + PIdx1];
            int bestIdx2 = w[PairAt(queue, 0) + PIdx2];
            int hb1 = w[imagePtr + bestIdx1], hb2 = w[imagePtr + bestIdx2];
            HistogramAdd(w, hb2, hb1, hb1);
            UpdateHistogramCost(w, (ulong)GetL(w, PairAt(queue, 0) + PCostCombo), PairAt(queue, 0) + PCosts, hb1);
            // remove merged histogram
            RemoveHistogram(w, imagePtr, bestIdx2);
            // parse the queue and update each pair that deals with best_idx1, best_idx2 or image_histo_size
            for (int j = 0; j < w[SQSize];)
            {
                int p = PairAt(queue, j);
                bool isIdx1Best = w[p + PIdx1] == bestIdx1 || w[p + PIdx1] == bestIdx2;
                bool isIdx2Best = w[p + PIdx2] == bestIdx1 || w[p + PIdx2] == bestIdx2;
                // the front pair could have been duplicated by a random pick so check for it all the time nevertheless
                if (isIdx1Best && isIdx2Best)
                {
                    PopPair(w, queue, j);
                    continue;
                }
                // any pair containing one of the two best indices should only refer to best_idx1; its cost should also be
                // updated
                if (isIdx1Best || isIdx2Best)
                {
                    FixPair(w, p, bestIdx2, bestIdx1);
                    // re-evaluate the cost of an updated pair
                    if (!UpdatePair(tables, w, imagePtr, p, 0))
                    {
                        PopPair(w, queue, j);
                        continue;
                    }
                }
                FixPair(w, p, w[SImageSize], bestIdx2);
                UpdateHead(w, queue, j);
                ++j;
            }
            tries = 0;
        }
        w[SSeed] = (int)seed;
        w[SIter] = iter;
        w[STries] = tries;
        if (finished)
        {
            w[SDoGreedy] = (w[SImageSize] <= minClusterSize) ? 1 : 0;
            w[SPhaseDone] = 1;
        }
    }

    /// <summary>The stochastic group kernel's candidate buffer: a header (count, status), then 14 ints a candidate (sorted
    /// indices, the seed after it, 5 component costs as longs).</summary>
    public const int CandHeader = 4, CandInts = 14;
    private const int CIdx1 = 0, CIdx2 = 1, CSeed = 2, CCosts = 4;

    /// <summary>The candidate buffer's size for a raw histogram image of raw tiles.</summary>
    public static int CandBufferInts(int raw) => CandHeader + CandInts * ((raw / 2 + 1) > MaxGreedyPairs ? raw / 2 + 1 : MaxGreedyPairs);

    /// <summary>The most pairs HistogramCombineGreedy starts with (MAX_HISTO_GREEDY = 100 histograms).</summary>
    private const int MaxGreedyPairs = 100 * 99 / 2;

    /// <summary>
    /// HistoQueuePush of candidate c (sorted indices, its 5 combined entropies precomputed): returns the pair's cost_diff (0
    /// when not pushed). GetCombinedHistogramEntropy's early exit at the threshold equals comparing the full sum (the parts
    /// are not negative).
    /// </summary>
    private static long PushPrecomputed(ArrayView<int> w, ArrayView<int> cand, int c, int imagePtr, int queue, long threshold)
    {
        if (w[SQSize] == w[SQMax]) return 0;
        int pair = PairAt(queue, w[SQSize]);
        w[pair + PIdx1] = cand[c + CIdx1];
        w[pair + PIdx2] = cand[c + CIdx2];
        int h1 = w[imagePtr + cand[c + CIdx1]], h2 = w[imagePtr + cand[c + CIdx2]];
        long sumCost = (long)(BitCost(w, h1) + BitCost(w, h2));
        long costThreshold = SaturateAdd((ulong)sumCost, threshold);
        ulong combo = 0;
        for (int k = 0; k < 5; ++k)
        {
            long v = GetL(cand, c + CCosts + 2 * k);
            SetL(w, pair + PCosts + 2 * k, v);
            combo += (ulong)v;
        }
        bool ok = (costThreshold > 0) & (combo < (ulong)costThreshold);
        if (!ok) return 0;
        SetL(w, pair + PCostCombo, (long)combo);
        long costDiff = (long)combo - sumCost;
        SetL(w, pair + PCostDiff, costDiff);
        w[SQSize]++;
        UpdateHead(w, queue, w[SQSize] - 1);
        return costDiff;
    }

    /// <summary>The group kernels' combined entropies of candidates [0, n) (the whole group; 5 tasks a candidate).</summary>
    private static void CandidateCosts(ArrayView<long> tables, ArrayView<int> w, ArrayView<int> cand, int imagePtr, int n, int t, int g)
    {
        for (int task = t; task < 5 * n; task += g)
        {
            int c = CandHeader + (task / 5) * CandInts;
            int k = task % 5;
            int h1 = w[imagePtr + cand[c + CIdx1]], h2 = w[imagePtr + cand[c + CIdx2]];
            ulong v = GetCombinedEntropy(tables, w, h1, h2, k);
            cand[c + CCosts + 2 * k] = (int)(uint)v;
            cand[c + CCosts + 2 * k + 1] = (int)(uint)(v >> 32);
        }
    }

    /// <summary>
    /// HistogramCombineStochastic on ONE WORKGROUP, at most maxIters outer iterations per launch (StochasticStartKernel
    /// first). Same results as StochasticKernel: per outer iteration thread 0 draws libwebp's candidate pairs from the
    /// Lehmer sequence (the histograms do not change inside the try loop), the group computes every candidate's 5 combined
    /// entropies, then thread 0 runs libwebp's push / queue logic on them (GetCombinedHistogramEntropy's early exit at the
    /// threshold equals comparing the full sum: the parts are not negative; a candidate after a queue-full break is never
    /// consumed, and the seed is the one after the last consumed draw), the merge and the queue update.
    /// </summary>
    public static void StochasticGroupKernel(ArrayView<long> tables, ArrayView<int> w, ArrayView<int> cand, int imagePtr, int queue,
        int maxIters)
    {
        int t = Group.IdxX, g = Group.DimX;
        if (w[SPhaseDone] != 0) return;
        for (int it = 0; it <= maxIters; it++)
        {
            if (t == 0)
            {
                int minClusterSize = w[SMin];
                int iter = w[SIter], tries = w[STries];
                int status = 0, n = 0;
                bool go = iter < w[SOuterIters] && w[SImageSize] >= minClusterSize && ++tries < w[SNumTriesNoSuccess];
                if (!go)
                {
                    status = 2;   // finished
                    w[SDoGreedy] = (w[SImageSize] <= minClusterSize) ? 1 : 0;
                    w[SPhaseDone] = 1;
                }
                else if (it == maxIters)
                {
                    status = 1;   // resume here next launch (the ++tries is redone then)
                    --tries;
                }
                else
                {
                    int size = w[SImageSize];
                    uint randRange = (uint)((size - 1) * size);
                    n = size >= 2 ? size / 2 : 0;
                    uint seed = (uint)w[SSeed];
                    for (int j = 0; j < n; ++j)
                    {
                        seed = (uint)(((ulong)seed * 48271u) % 2147483647u);
                        uint tmp = seed % randRange;
                        uint idx1 = tmp / (uint)(size - 1);
                        uint idx2 = tmp % (uint)(size - 1);
                        if (idx2 >= idx1) ++idx2;
                        int c = CandHeader + j * CandInts;
                        cand[c + CIdx1] = (int)(idx1 < idx2 ? idx1 : idx2);
                        cand[c + CIdx2] = (int)(idx1 < idx2 ? idx2 : idx1);
                        cand[c + CSeed] = (int)seed;
                    }
                }
                w[STries] = tries;
                cand[0] = n;
                cand[1] = status;
            }
            Group.Barrier();
            int nc = cand[0], st = cand[1];
            if (st != 0) break;
            // every candidate's 5 combined entropies
            CandidateCosts(tables, w, cand, imagePtr, nc, t, g);
            Group.Barrier();
            if (t == 0)
            {
                long bestCost = (w[SQSize] == 0) ? 0 : GetL(w, PairAt(queue, 0) + PCostDiff);
                int consumed = 0;
                for (int j = 0; j < nc; ++j)
                {
                    consumed = j + 1;
                    int c = CandHeader + j * CandInts;
                    long currCost = PushPrecomputed(w, cand, c, imagePtr, queue, bestCost);
                    if (currCost < 0)
                    {
                        bestCost = currCost;
                        if (w[SQSize] == w[SQMax]) break;
                    }
                }
                if (consumed > 0) w[SSeed] = cand[CandHeader + (consumed - 1) * CandInts + CSeed];
                if (w[SQSize] != 0)
                {
                    // merge the two best histograms
                    int bestIdx1 = w[PairAt(queue, 0) + PIdx1];
                    int bestIdx2 = w[PairAt(queue, 0) + PIdx2];
                    int hb1 = w[imagePtr + bestIdx1], hb2 = w[imagePtr + bestIdx2];
                    HistogramAdd(w, hb2, hb1, hb1);
                    UpdateHistogramCost(w, (ulong)GetL(w, PairAt(queue, 0) + PCostCombo), PairAt(queue, 0) + PCosts, hb1);
                    RemoveHistogram(w, imagePtr, bestIdx2);
                    for (int j = 0; j < w[SQSize];)
                    {
                        int p = PairAt(queue, j);
                        bool isIdx1Best = w[p + PIdx1] == bestIdx1 || w[p + PIdx1] == bestIdx2;
                        bool isIdx2Best = w[p + PIdx2] == bestIdx1 || w[p + PIdx2] == bestIdx2;
                        if (isIdx1Best && isIdx2Best)
                        {
                            PopPair(w, queue, j);
                            continue;
                        }
                        if (isIdx1Best || isIdx2Best)
                        {
                            FixPair(w, p, bestIdx2, bestIdx1);
                            if (!UpdatePair(tables, w, imagePtr, p, 0))
                            {
                                PopPair(w, queue, j);
                                continue;
                            }
                        }
                        FixPair(w, p, w[SImageSize], bestIdx2);
                        UpdateHead(w, queue, j);
                        ++j;
                    }
                    w[STries] = 0;
                }
                w[SIter] = w[SIter] + 1;
            }
            Group.Barrier();
        }
    }

    /// <summary>HistogramCombineGreedy (one thread; when w[SDoGreedy]). The queue holds size^2 pairs (at most 100^2).</summary>
    public static void GreedyKernel(Index1D _, ArrayView<long> tables, ArrayView<int> w, int imagePtr, int queue)
    {
        if (w[SDoGreedy] == 0) return;
        int imageHistoSize = w[SImageSize];
        w[SQSize] = 0;
        w[SQMax] = imageHistoSize * imageHistoSize;
        for (int i = 0; i < imageHistoSize; ++i)
            for (int j = i + 1; j < imageHistoSize; ++j) Push(tables, w, imagePtr, queue, i, j, 0);
        while (w[SQSize] > 0)
        {
            int idx1 = w[PairAt(queue, 0) + PIdx1];
            int idx2 = w[PairAt(queue, 0) + PIdx2];
            int h1 = w[imagePtr + idx1], h2 = w[imagePtr + idx2];
            HistogramAdd(w, h2, h1, h1);
            UpdateHistogramCost(w, (ulong)GetL(w, PairAt(queue, 0) + PCostCombo), PairAt(queue, 0) + PCosts, h1);
            // remove merged histogram
            RemoveHistogram(w, imagePtr, idx2);
            // remove pairs intersecting the just combined best pair
            for (int i = 0; i < w[SQSize];)
            {
                int p = PairAt(queue, i);
                if (w[p + PIdx1] == idx1 || w[p + PIdx2] == idx1 || w[p + PIdx1] == idx2 || w[p + PIdx2] == idx2)
                {
                    PopPair(w, queue, i);
                }
                else
                {
                    FixPair(w, p, w[SImageSize], idx2);
                    UpdateHead(w, queue, i);
                    ++i;
                }
            }
            // push new pairs formed with combined histogram to the queue
            for (int i = 0; i < w[SImageSize]; ++i)
            {
                if (i == idx1) continue;
                Push(tables, w, imagePtr, queue, idx1, i, 0);
            }
        }
    }

    /// <summary>
    /// HistogramCombineGreedy on ONE WORKGROUP (when w[SDoGreedy]); same results as GreedyKernel: every push uses
    /// threshold 0 into a queue that cannot fill (size^2 slots), so a pair's push depends on its own costs alone: the group
    /// computes the candidates' combined entropies (all pairs first, then the merged histogram's pairs after each merge),
    /// thread 0 pushes them in libwebp's order and merges.
    /// </summary>
    public static void GreedyGroupKernel(ArrayView<long> tables, ArrayView<int> w, ArrayView<int> cand, int imagePtr, int queue)
    {
        int t = Group.IdxX, g = Group.DimX;
        if (w[SDoGreedy] == 0) return;
        if (t == 0)
        {
            int imageHistoSize = w[SImageSize];
            w[SQSize] = 0;
            w[SQMax] = imageHistoSize * imageHistoSize;
            int n = 0;
            for (int i = 0; i < imageHistoSize; ++i)
                for (int j = i + 1; j < imageHistoSize; ++j)
                {
                    int c = CandHeader + n * CandInts;
                    cand[c + CIdx1] = i;
                    cand[c + CIdx2] = j;
                    n++;
                }
            cand[0] = n;
        }
        Group.Barrier();
        while (true)
        {
            int nc = cand[0];
            CandidateCosts(tables, w, cand, imagePtr, nc, t, g);
            Group.Barrier();
            if (t == 0)
            {
                for (int j = 0; j < nc; ++j) PushPrecomputed(w, cand, CandHeader + j * CandInts, imagePtr, queue, 0);
                int next = 0;
                if (w[SQSize] > 0)
                {
                    int idx1 = w[PairAt(queue, 0) + PIdx1];
                    int idx2 = w[PairAt(queue, 0) + PIdx2];
                    int h1 = w[imagePtr + idx1], h2 = w[imagePtr + idx2];
                    HistogramAdd(w, h2, h1, h1);
                    UpdateHistogramCost(w, (ulong)GetL(w, PairAt(queue, 0) + PCostCombo), PairAt(queue, 0) + PCosts, h1);
                    // remove merged histogram
                    RemoveHistogram(w, imagePtr, idx2);
                    // remove pairs intersecting the just combined best pair
                    for (int i = 0; i < w[SQSize];)
                    {
                        int p = PairAt(queue, i);
                        if (w[p + PIdx1] == idx1 || w[p + PIdx2] == idx1 || w[p + PIdx1] == idx2 || w[p + PIdx2] == idx2)
                        {
                            PopPair(w, queue, i);
                        }
                        else
                        {
                            FixPair(w, p, w[SImageSize], idx2);
                            UpdateHead(w, queue, i);
                            ++i;
                        }
                    }
                    // the new pairs formed with the combined histogram, pushed next round (sorted as Push sorts them)
                    for (int i = 0; i < w[SImageSize]; ++i)
                    {
                        if (i == idx1) continue;
                        int c = CandHeader + next * CandInts;
                        cand[c + CIdx1] = idx1 < i ? idx1 : i;
                        cand[c + CIdx2] = idx1 < i ? i : idx1;
                        next++;
                    }
                    cand[1] = 1;   // go on
                }
                else cand[1] = 0;   // the queue is empty: done
                cand[0] = next;
            }
            Group.Barrier();
            if (cand[1] == 0) break;
        }
    }

    // ------------------------------------------------------------------ remap

    /// <summary>HistogramRemap's choice for input i (one thread an input; NULL inputs are left for RemapFixKernel).</summary>
    public static void RemapChooseKernel(Index1D i, ArrayView<long> tables, ArrayView<int> w, int origPtr, int imagePtr,
        int symbols, int scratch)
    {
        int outSize = w[SImageSize];
        int inH = w[origPtr + i];
        if (inH < 0) return;
        int costsAt = scratch + 10 * i;
        if (outSize > 1)
        {
            int bestOut = 0;
            long bestBits = long.MaxValue;
            for (int k = 0; k < outSize; ++k)
            {
                if (HistogramAddThresh(tables, w, w[imagePtr + k], inH, bestBits, out long curBits, costsAt))
                {
                    bestBits = curBits;
                    bestOut = k;
                }
            }
            w[symbols + i] = bestOut;
        }
        else
        {
            w[symbols + i] = 0;
        }
    }

    /// <summary>
    /// HistogramRemap's rest (one thread): NULL inputs take the previous symbol, then VP8LHistogramSetClear(output) (the image
    /// blocks zeroed, pointers reset, size kept) and every input added into its output.
    /// </summary>
    public static void RemapFixKernel(Index1D _, ArrayView<int> w, int raw, int origPtr, int imagePtr, int imageBlocks, int symbols,
        int cacheBits)
    {
        int outSize = w[SImageSize];
        for (int i = 0; i < raw; ++i)
        {
            if (outSize <= 1) w[symbols + i] = 0;
            else if (w[origPtr + i] < 0) w[symbols + i] = w[symbols + i - 1];
        }
        // VP8LHistogramSetClear(output): every block zeroed with the set's palette code bits, pointers reset
        for (int i = 0; i < raw; ++i)
        {
            int h = imageBlocks + i * HI;
            for (int k = 0; k < HI; k++) w[h + k] = 0;
            w[h + Vp8lEntropyGpu.HPaletteCodeBits] = cacheBits;
            w[imagePtr + i] = h;
        }
        // output->size = out_size (kept)
        for (int i = 0; i < raw; ++i)
        {
            int inH = w[origPtr + i];
            if (inH < 0) continue;
            int o = w[imagePtr + w[symbols + i]];
            HistogramAdd(w, inH, o, o);
        }
    }

    /// <summary>The scalars' "phase done" flag (the stochastic loop's end).</summary>
    public const int PhaseDoneIndex = SPhaseDone;
    /// <summary>The image set's size scalar.</summary>
    public const int ImageSizeIndex = SImageSize;
    /// <summary>The cur_combo scalar.</summary>
    public const int CurComboIndex = SCurCombo;

    /// <summary>GetCombineCostFactor.</summary>
    public static int CombineCostFactor(int histoSize, int quality)
    {
        int combineCostFactor = 16;
        if (quality < 90)
        {
            if (histoSize > 256) combineCostFactor /= 2;
            if (histoSize > 512) combineCostFactor /= 2;
            if (histoSize > 1024) combineCostFactor /= 2;
            if (quality <= 50) combineCostFactor /= 2;
        }
        return combineCostFactor;
    }
}

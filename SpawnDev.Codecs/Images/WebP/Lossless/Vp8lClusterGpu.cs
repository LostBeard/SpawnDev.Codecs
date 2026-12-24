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
internal static class Vp8lClusterGpu
{
    private const int HI = Vp8lEntropyGpu.HistoInts;
    private const int NumPartitions = 4, BinSize = NumPartitions * NumPartitions * NumPartitions, MaxHistoGreedy = 100;
    private const int NonTrivial = Vp8lEntropyGpu.NonTrivialSym;
    private const int Literal = 0, Red = 1, Blue = 2, Alpha = 3, Distance = 4;

    // scalars
    private const int SOrigSize = 0, SImageSize = 1, SCurCombo = 2, SRefPos = 3, SX = 4, SY = 5, SIdx = 6, SSeed = 7,
        STries = 8, SIter = 9, SOuterIters = 10, SNumTriesNoSuccess = 11, SQSize = 12, SDoGreedy = 13, SPhaseDone = 14,
        SRaw = 15, SMin = 16, SQMax = 17, SRemapI = 18, SEntropyCombine = 19, SGreedy = 20;
    private const int Scalars = 32;
    /// <summary>The work buffer's scalars the encoder's diagnostics read (Timing only).</summary>
    internal const int StatImageSize = SImageSize, StatIter = SIter, StatOuterIters = SOuterIters;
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

        /// <summary>
        /// The layout of a job record's clustering (VP8LGetHistoImageSymbols' raw size: 1 when the histogram bits are 0, else
        /// the subsampled size; the references at most W x H). Offsets only grow with raw, so a worst-case buffer fits.
        /// </summary>
        public static Layout FromJob(ArrayView<int> job)
        {
            int w = job[Vp8lJob.W], h = job[Vp8lJob.H], hb = job[Vp8lJob.HistoBits];
            int raw = hb != 0 ? Vp8lStoreGpu.SubSampleSize(w, hb) * Vp8lStoreGpu.SubSampleSize(h, hb) : 1;
            return new Layout(raw, w * h);
        }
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
    public static void TileWalkKernel(Index1D _, ArrayView<int> refs, ArrayView<int> job, ArrayView<int> w, int maxRefs)
    {
        var L = Layout.FromJob(job);
        int xsize = job[Vp8lJob.W], histoBits = job[Vp8lJob.HistoBits], refTileAt = L.RefTile;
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
    public static void ClearOrigKernel(Index1D i, ArrayView<int> job, ArrayView<int> w)
    {
        var L = Layout.FromJob(job);
        if (i >= L.Raw) return;
        int origPtr = L.OrigPtr, blocks = L.Blocks, cacheBits = job[Vp8lJob.CacheBits];
        int h = blocks + i * HI;
        for (int k = 0; k < HI; k++) w[h + k] = 0;
        w[h + Vp8lEntropyGpu.HPaletteCodeBits] = cacheBits;
        w[origPtr + i] = h;
    }

    /// <summary>HistogramBuild's adds: reference r into its tile's histogram (atomics).</summary>
    public static void TileAddKernel(Index1D r, ArrayView<int> refs, ArrayView<int> job, ArrayView<int> w)
    {
        if (r >= refs[0]) return;
        var L = Layout.FromJob(job);
        int refTileAt = L.RefTile, blocks = L.Blocks;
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
    public static void OrigCostKernel(Index1D i, ArrayView<long> tables, ArrayView<int> job, ArrayView<int> w)
    {
        var L = Layout.FromJob(job);
        if (i >= L.Raw) return;
        ComputeHistogramCost(tables, w, w[L.OrigPtr + i]);
    }

    /// <summary>
    /// HistogramCopyAndAnalyze's compaction (one thread): unused tiles' orig pointers become -1 (NULL), the used ones' blocks are listed in order (in the
    /// scratch ints) for <see cref="CopyUsedKernel"/>, which copies them.
    /// </summary>
    public static void CopyAnalyzeKernel(Index1D _, ArrayView<int> job, ArrayView<int> w, int lowEffort)
    {
        var L = Layout.FromJob(job);
        int raw = L.Raw, origPtr = L.OrigPtr, scratch = L.Scratch;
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
                w[scratch + size] = h;
                ++size;
            }
        }
        w[SImageSize] = size;
        w[SRaw] = raw;
    }

    /// <summary>
    /// HistogramCopyAndAnalyze's copies (one thread a block of the image set): its pointer to its block and the palette code bits (the set as
    /// VP8LAllocateHistogramSet leaves it), and the used histogram that <see cref="CopyAnalyzeKernel"/> listed for it.
    /// </summary>
    public static void CopyUsedKernel(Index1D i, ArrayView<int> job, ArrayView<int> w)
    {
        var L = Layout.FromJob(job);
        if (i >= L.Raw) return;
        int imagePtr = L.ImagePtr, scratch = L.Scratch, h = L.ImageBlock(0) + i * HI;
        w[imagePtr + i] = h;
        w[h + Vp8lEntropyGpu.HPaletteCodeBits] = job[Vp8lJob.CacheBits];
        if (i < w[SImageSize]) HistogramCopy(w, w[scratch + i], h);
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

    /// <summary>
    /// VP8LGetHistoImageSymbols' entropy_combine decision (one thread, after CopyAnalyzeKernel): more histograms than twice
    /// the bins and quality below 100. The combine kernels and the stochastic start read it.
    /// </summary>
    public static void CombineDecideKernel(Index1D _, ArrayView<int> w, int quality, int lowEffort)
    {
        int numBins = lowEffort != 0 ? NumPartitions : BinSize;
        w[SEntropyCombine] = ((w[SImageSize] > numBins * 2) & (quality < 100)) ? 1 : 0;
    }

    /// <summary>HistogramAnalyzeEntropyBin (one thread).</summary>
    public static void AnalyzeEntropyBinKernel(Index1D _, ArrayView<int> job, ArrayView<int> w, int lowEffort)
    {
        if (w[SEntropyCombine] == 0) return;
        int imagePtr = Layout.FromJob(job).ImagePtr;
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
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CombineEntropyBinKernel(Index1D _, ArrayView<long> tables, ArrayView<int> job, ArrayView<int> w, int quality,
        int lowEffort, int maxSteps)
    {
        if (w[SEntropyCombine] == 0) return;
        var L = Layout.FromJob(job);
        int imagePtr = L.ImagePtr, binFirst = L.BinFirst, binFailures = L.BinFailures, costsAt = L.CombineCosts;
        int combineCostFactor = CombineCostFactor(L.Raw, quality);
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
    public static void BinStartKernel(Index1D i, ArrayView<int> job, ArrayView<int> w)
    {
        if (w[SEntropyCombine] == 0) return;
        var L = Layout.FromJob(job);
        int binFirst = L.BinFirst, binFailures = L.BinFailures;
        if (i == 0)
        {
            // the combined histogram's block and its palette code bits
            w[SCurCombo] = L.ComboBlock;
            w[L.ComboBlock + Vp8lEntropyGpu.HPaletteCodeBits] = job[Vp8lJob.CacheBits];
        }
        w[binFirst + i] = -1;
        w[binFailures + i] = 0;
    }

    /// <summary>ComputeHistogramCost of image histogram i (low effort, after the bin combine; one thread a histogram).</summary>
    public static void ImageCostKernel(Index1D i, ArrayView<long> tables, ArrayView<int> job, ArrayView<int> w)
    {
        if (w[SEntropyCombine] == 0) return;
        int imagePtr = Layout.FromJob(job).ImagePtr;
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

    // ------------------------------------------------------------------ stochastic and greedy

    /// <summary>
    /// HistogramCombineStochastic's start (one thread): seed 1, the iteration counts, the queue (9 pairs); do_greedy when the
    /// set is already below min_cluster_size.
    /// </summary>
    public static void StochasticStartKernel(Index1D _, ArrayView<int> w, int minClusterSize, int lowEffort)
    {
        // libwebp runs the stochastic (and greedy) combine unless low effort already combined by entropy bins
        if ((lowEffort != 0) & (w[SEntropyCombine] != 0))
        {
            w[SPhaseDone] = 1;
            w[SDoGreedy] = 0;
            return;
        }
        w[SSeed] = 1;
        w[STries] = 0;
        w[SIter] = 0;
        w[SOuterIters] = w[SImageSize];
        w[SNumTriesNoSuccess] = w[SImageSize] / 2;
        w[SQSize] = 0;
        w[SQMax] = 9;
        w[SGreedy] = 0;
        w[SMin] = minClusterSize;
        w[SPhaseDone] = 0;
        if (w[SImageSize] < minClusterSize)
        {
            w[SDoGreedy] = 1;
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

    /// <summary>
    /// HistogramAdd(h1, hout, hout)'s counts over the whole group (one element a thread): a population used in h1 is added
    /// to (or copied into) hout's. The flags are left for HistogramAddFlags (the element phase reads hout's old ones).
    /// </summary>
    private static void HistogramAddCountsParallel(ArrayView<int> w, int h1, int hout, int t, int g)
    {
        for (int task = t; task < Vp8lEntropyGpu.MaxLiteral + 3 * 256 + Vp8lEntropyGpu.NumDistanceCodes; task += g)
        {
            int k = task < Vp8lEntropyGpu.MaxLiteral ? 0 : task < Vp8lEntropyGpu.MaxLiteral + 256 ? 1
                  : task < Vp8lEntropyGpu.MaxLiteral + 512 ? 2 : task < Vp8lEntropyGpu.MaxLiteral + 768 ? 3 : 4;
            int e = k == 0 ? task : task - Vp8lEntropyGpu.MaxLiteral - (k - 1) * 256;
            Vp8lEntropyGpu.PopulationOf(w, h1, k, out int p1, out int length);
            Vp8lEntropyGpu.PopulationOf(w, hout, k, out int po, out _);
            if ((e >= length) | !IsUsed(w, h1, k)) continue;
            if (IsUsed(w, hout, k)) w[po + e] += w[p1 + e];
            else w[po + e] = w[p1 + e];
        }
    }

    /// <summary>HistogramAdd(h1, hout, hout)'s trivial symbols and used flags (one thread, after the counts).</summary>
    private static void HistogramAddFlags(ArrayView<int> w, int h1, int hout)
    {
        for (int i = 0; i < 5; ++i)
        {
            int t1 = Trivial(w, h1, i), t2 = Trivial(w, hout, i);
            w[hout + Vp8lEntropyGpu.HTrivial + i] = t1 == t2 ? t1 : NonTrivial;
            w[hout + Vp8lEntropyGpu.HIsUsed + i] = (IsUsed(w, h1, i) || IsUsed(w, hout, i)) ? 1 : 0;
        }
    }

    /// <summary>
    /// HistoQueueUpdatePair with threshold 0 on precomputed costs (the entry of cand whose indices are the pair's): the
    /// combined entropy's early exit at the threshold equals comparing the full sum (the parts are not negative).
    /// </summary>
    private static bool UpdatePairPrecomputed(ArrayView<int> w, ArrayView<int> cand, int entries, int imagePtr, int pair)
    {
        int a = w[pair + PIdx1], b = w[pair + PIdx2];
        int c = CandHeader;
        for (int j = 0; j < entries; j++)
        {
            int cj = CandHeader + j * CandInts;
            if ((cand[cj + CIdx1] == a) & (cand[cj + CIdx2] == b)) c = cj;
        }
        int h1 = w[imagePtr + a], h2 = w[imagePtr + b];
        long sumCost = (long)(BitCost(w, h1) + BitCost(w, h2));
        long costThreshold = SaturateAdd((ulong)sumCost, 0);
        ulong combo = 0;
        for (int k = 0; k < 5; ++k)
        {
            long v = GetL(cand, c + CCosts + 2 * k);
            SetL(w, pair + PCosts + 2 * k, v);
            combo += (ulong)v;
        }
        SetL(w, pair + PCostCombo, (long)combo);
        bool ok = (costThreshold > 0) & (combo < (ulong)costThreshold);
        if (!ok) return false;
        SetL(w, pair + PCostDiff, (long)combo - sumCost);
        return true;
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
    /// HistogramCombineStochastic on ONE WORKGROUP, a launch at most a pass over maxRounds (StochasticStartKernel first; <see cref="StochasticLaunches"/> launches
    /// finish it). A round is one combined entropy a thread: what takes the time, whatever the number of pairs an iteration draws. The same results as libwebp's serial loop: per outer iteration thread 0 draws libwebp's candidate pairs from the
    /// Lehmer sequence (the histograms do not change inside the try loop), the group computes every candidate's 5 combined
    /// entropies, then thread 0 runs libwebp's push / queue logic on them (GetCombinedHistogramEntropy's early exit at the
    /// threshold equals comparing the full sum: the parts are not negative; a candidate after a queue-full break is never
    /// consumed, and the seed is the one after the last consumed draw), the merge and the queue update.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16", GroupSize = 256)]
    public static void StochasticGroupKernel(ArrayView<long> tables, ArrayView<int> job, ArrayView<int> w, ArrayView<int> cand, int maxRounds)
    {
        var L = Layout.FromJob(job);
        int imagePtr = L.ImagePtr, queue = L.Queue;
        int t = Group.IdxX, g = Group.DimX;
        // every thread reads the flag before thread 0 can set it (the first pass's thread-0 block does, before the loop's
        // first barrier): a thread reading it late would return while the rest wait at that barrier
        bool phaseDone = w[SPhaseDone] != 0;
        Group.Barrier();
        if (phaseDone) return;
        // one CandidateCosts call site (in WGSL every call site is a copy of the callee): a pass costs either the outer
        // iteration's random draws or, after a merge, the queue pairs the update re-evaluates (reeval: uniform)
        int rounds = 0;
        bool reeval = false;
        while (true)
        {
            if ((t == 0) & !reeval)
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
                else if (rounds >= maxRounds)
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
            rounds += 1 + 5 * nc / g;
            // every candidate's 5 combined entropies
            CandidateCosts(tables, w, cand, imagePtr, nc, t, g);
            Group.Barrier();
            // every barrier of a pass sits at loop level (WGSL: barriers in uniform control flow; a value read from storage
            // is not uniform to Tint), only the work is gated
            if (t == 0)
            {
                if (!reeval)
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
                    // the merge (if any): the two best histograms of the queue's head
                    bool merge = w[SQSize] != 0;
                    cand[2] = merge ? w[PairAt(queue, 0) + PIdx1] : -1;
                    cand[3] = merge ? w[PairAt(queue, 0) + PIdx2] : -1;
                }
                else
                {
                    // the queue update on the re-evaluated pairs' costs
                    int b1 = cand[2], b2 = cand[3];
                    for (int j = 0; j < w[SQSize];)
                    {
                        int p = PairAt(queue, j);
                        bool isIdx1Best = w[p + PIdx1] == b1 || w[p + PIdx1] == b2;
                        bool isIdx2Best = w[p + PIdx2] == b1 || w[p + PIdx2] == b2;
                        if (isIdx1Best && isIdx2Best)
                        {
                            PopPair(w, queue, j);
                            continue;
                        }
                        if (isIdx1Best || isIdx2Best)
                        {
                            FixPair(w, p, b2, b1);
                            if (!UpdatePairPrecomputed(w, cand, nc, imagePtr, p))
                            {
                                PopPair(w, queue, j);
                                continue;
                            }
                        }
                        FixPair(w, p, w[SImageSize], b2);
                        UpdateHead(w, queue, j);
                        ++j;
                    }
                    w[STries] = 0;
                    w[SIter] = w[SIter] + 1;
                }
            }
            Group.Barrier();
            // a merge after the random draws: HistogramAdd(hb2, hb1, hb1)'s counts over the group
            bool doAdd = !reeval & (cand[2] >= 0);
            if (doAdd) HistogramAddCountsParallel(w, w[imagePtr + cand[3]], w[imagePtr + cand[2]], t, g);
            Group.Barrier();
            if (t == 0)
            {
                if (doAdd)
                {
                    int b1 = cand[2], b2 = cand[3];
                    int hb1 = w[imagePtr + b1], hb2 = w[imagePtr + b2];
                    HistogramAddFlags(w, hb2, hb1);
                    UpdateHistogramCost(w, (ulong)GetL(w, PairAt(queue, 0) + PCostCombo), PairAt(queue, 0) + PCosts, hb1);
                    RemoveHistogram(w, imagePtr, b2);
                    // the pairs the queue update re-evaluates (one best index: after FixPair(b2 -> b1)), costed next pass
                    int e = 0;
                    for (int j = 0; j < w[SQSize]; j++)
                    {
                        int p = PairAt(queue, j);
                        int i1 = w[p + PIdx1], i2 = w[p + PIdx2];
                        bool isIdx1Best = (i1 == b1) | (i1 == b2);
                        bool isIdx2Best = (i2 == b1) | (i2 == b2);
                        if (isIdx1Best == isIdx2Best) continue;
                        if (i1 == b2) i1 = b1;
                        if (i2 == b2) i2 = b1;
                        int c = CandHeader + e * CandInts;
                        cand[c + CIdx1] = i1 < i2 ? i1 : i2;
                        cand[c + CIdx2] = i1 < i2 ? i2 : i1;
                        e++;
                    }
                    cand[0] = e;
                    cand[1] = 0;
                }
                else if (!reeval) w[SIter] = w[SIter] + 1;   // an outer iteration without a merge
            }
            // the next pass: the re-evaluated pairs after a merge, else the next outer iteration
            reeval = doAdd;
            Group.Barrier();
        }
    }

    /// <summary>
    /// The most launches of <see cref="StochasticGroupKernel"/> on groups of <paramref name="group"/> threads that a set of <paramref name="raw"/> histograms
    /// needs: at most raw iterations, each of raw / 2 pairs and one more pass after a merge.
    /// </summary>
    public static int StochasticLaunches(int raw, int maxRounds, int group) => (int)((long)raw * (2 + 5L * (raw / 2 + 9) / group) / maxRounds) + 1;

    /// <summary>
    /// The most launches of <see cref="GreedyGroupKernel"/> that <paramref name="histograms"/> histograms (at most 100) need: a merge less than there are, each
    /// with the pairs left in the queue.
    /// </summary>
    public static int GreedyLaunches(int histograms, int maxWork)
    {
        long m = histograms < MaxHistoGreedy ? histograms : MaxHistoGreedy;
        return (int)((m * m * m / 6 + GreedyPairWork * m * m + GreedyMergeWork * m) / maxWork) + 1;
    }

    /// <summary>What a pair's cost and a merge take, in pairs of the queue looked through (measured on an RX 590: ~3 us each).</summary>
    private const int GreedyPairWork = 4, GreedyMergeWork = 160;

    /// <summary>
    /// HistogramCombineGreedy on ONE WORKGROUP (when w[SDoGreedy]), a launch at most a merge over <paramref name="maxWork"/> (it goes on from the queue and the
    /// candidates the one before left; <see cref="GreedyLaunches"/> launches finish it); the same results as libwebp's serial loop: every push uses
    /// threshold 0 into a queue that cannot fill (size^2 slots), so a pair's push depends on its own costs alone: the group
    /// computes the candidates' combined entropies (all pairs first, then the merged histogram's pairs after each merge),
    /// thread 0 pushes them in libwebp's order and merges.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16", GroupSize = 256)]
    public static void GreedyGroupKernel(ArrayView<long> tables, ArrayView<int> job, ArrayView<int> w, ArrayView<int> cand, int maxWork)
    {
        var L = Layout.FromJob(job);
        int imagePtr = L.ImagePtr, queue = L.Queue;
        int t = Group.IdxX, g = Group.DimX;
        // 0: not started, 1: under way, 2: done; every thread reads it before thread 0 changes it (as in StochasticGroupKernel)
        int phase = w[SDoGreedy] == 0 ? 2 : w[SGreedy];
        Group.Barrier();
        if (phase == 2) return;
        int work = 0;
        if ((t == 0) & (phase == 0))
        {
            w[SGreedy] = 1;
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
                bool merge = w[SQSize] > 0;
                cand[2] = merge ? w[PairAt(queue, 0) + PIdx1] : -1;
                cand[3] = merge ? w[PairAt(queue, 0) + PIdx2] : -1;
            }
            Group.Barrier();
            // the barrier stays outside the branch: WGSL wants barriers in uniform control flow, and a value read from
            // storage is not uniform to Tint
            if (cand[2] >= 0) HistogramAddCountsParallel(w, w[imagePtr + cand[3]], w[imagePtr + cand[2]], t, g);
            Group.Barrier();
            if (t == 0)
            {
                int next = 0;
                if (cand[2] >= 0)
                {
                    int idx1 = cand[2];
                    int idx2 = cand[3];
                    int h1 = w[imagePtr + idx1], h2 = w[imagePtr + idx2];
                    HistogramAddFlags(w, h2, h1);
                    UpdateHistogramCost(w, (ulong)GetL(w, PairAt(queue, 0) + PCostCombo), PairAt(queue, 0) + PCosts, h1);
                    // remove merged histogram
                    RemoveHistogram(w, imagePtr, idx2);
                    work += w[SQSize] + GreedyPairWork * nc + GreedyMergeWork;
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
                    cand[1] = work < maxWork ? 1 : 2;   // go on, here or in the next launch
                }
                else
                {
                    cand[1] = 0;   // the queue is empty: done
                    w[SGreedy] = 2;
                }
                cand[0] = next;
            }
            Group.Barrier();
            if (cand[1] != 1) break;
        }
    }

    // ------------------------------------------------------------------ remap

    /// <summary>
    /// HistogramRemap's choice for input i (one thread an input; NULL inputs are left for RemapFixKernel) among the <paramref name="count"/> outputs from
    /// <paramref name="first"/> on and the best of those before (its cost waits in the queue's place, which is free by now).
    /// </summary>
    public static void RemapChooseKernel(Index1D i, ArrayView<long> tables, ArrayView<int> job, ArrayView<int> w, int first, int count)
    {
        var L = Layout.FromJob(job);
        if (i >= L.Raw) return;
        int origPtr = L.OrigPtr, imagePtr = L.ImagePtr, symbols = L.Symbols, scratch = L.Scratch, best = L.Queue + 2 * i;
        int outSize = w[SImageSize];
        int inH = w[origPtr + i];
        if (inH < 0 || (first > 0 && first >= outSize)) return;
        int costsAt = scratch + 10 * i;
        if (outSize > 1)
        {
            int bestOut = first == 0 ? 0 : w[symbols + i];
            long bestBits = first == 0 ? long.MaxValue : GetL(w, best);
            int end = first + count < outSize ? first + count : outSize;
            for (int k = first; k < end; ++k)
            {
                if (HistogramAddThresh(tables, w, w[imagePtr + k], inH, bestBits, out long curBits, costsAt))
                {
                    bestBits = curBits;
                    bestOut = k;
                }
            }
            w[symbols + i] = bestOut;
            SetL(w, best, bestBits);
        }
        else
        {
            w[symbols + i] = 0;
        }
    }

    /// <summary>
    /// HistogramRemap's NULL inputs (one thread): they take the previous symbol. <see cref="RemapClearKernel"/> and <see cref="RemapAddKernel"/> do the rest.
    /// </summary>
    public static void RemapFixKernel(Index1D _, ArrayView<int> job, ArrayView<int> w)
    {
        var L = Layout.FromJob(job);
        int raw = L.Raw, origPtr = L.OrigPtr, symbols = L.Symbols;
        int outSize = w[SImageSize];
        for (int i = 0; i < raw; ++i)
        {
            if (outSize <= 1) w[symbols + i] = 0;
            else if (w[origPtr + i] < 0) w[symbols + i] = w[symbols + i - 1];
        }
    }

    /// <summary>VP8LHistogramSetClear(output) (one thread a block): zeroed with the set's palette code bits, its pointer reset; the size is kept.</summary>
    public static void RemapClearKernel(Index1D i, ArrayView<int> job, ArrayView<int> w)
    {
        var L = Layout.FromJob(job);
        if (i >= L.Raw) return;
        int imagePtr = L.ImagePtr, h = L.ImageBlock(0) + i * HI;
        for (int k = 0; k < HI; k++) w[h + k] = 0;
        w[h + Vp8lEntropyGpu.HPaletteCodeBits] = job[Vp8lJob.CacheBits];
        w[imagePtr + i] = h;
    }

    /// <summary>
    /// HistogramRemap's adds: input i into its output (one thread an input, atomics). What HistogramAdd makes of cleared outputs in any order: the counts' sums,
    /// used when an input is, and a trivial symbol of 0 only while every input's is (a cleared output's is 0).
    /// </summary>
    public static void RemapAddKernel(Index1D i, ArrayView<int> job, ArrayView<int> w)
    {
        var L = Layout.FromJob(job);
        if (i >= L.Raw) return;
        int origPtr = L.OrigPtr, imagePtr = L.ImagePtr, symbols = L.Symbols;
        int inH = w[origPtr + i];
        if (inH < 0) return;
        int o = w[imagePtr + w[symbols + i]];
        for (int k = 0; k < 5; ++k)
        {
            if (Trivial(w, inH, k) != 0) w[o + Vp8lEntropyGpu.HTrivial + k] = NonTrivial;
            if (!IsUsed(w, inH, k)) continue;
            w[o + Vp8lEntropyGpu.HIsUsed + k] = 1;
            Vp8lEntropyGpu.PopulationOf(w, inH, k, out int from, out int length);
            Vp8lEntropyGpu.PopulationOf(w, o, k, out int to, out _);
            for (int e = 0; e < length; ++e)
            {
                int v = w[from + e];
                if (v != 0) Atomic.Add(ref w[to + e], v);
            }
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

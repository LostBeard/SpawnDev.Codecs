// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8LBackwardReferencesTraceBackwards on the accelerator (BSD, see NOTICE.md:
// src/enc/backward_references_cost_enc.c: ConvertPopulationCountTableToBitEstimates, CostModelBuild, CostManagerInit, the
// CostInterval list (UpdateCostAtIndex, PositionOrphanInterval, InsertInterval, PopInterval, PushInterval),
// BackwardReferencesHashChainDistanceOnly, TraceBackwards, BackwardReferencesHashChainFollowChosenPath), statement for
// statement as the CPU reference has them. The dynamic program is serial (each position's cost depends on every earlier
// one): one thread, a bounded number of positions per launch, every piece of state on the device.
//
// The CostInterval list is a pool of PoolSize nodes linked by index (-1 = NULL) with a free stack: libwebp keeps at most
// COST_CACHE_INTERVAL_SIZE_MAX (500) intervals alive and frees popped ones; which free node a new interval takes never
// shows in the results (only the list order does).
//
// Memory: an int buffer (Layout*: the walk's scalars, the cost model, the cache intervals, the node pool, the color cache,
// dist_array) and a long buffer (offset_cost, costs[], cost_cache[], the cache intervals' and nodes' costs).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's TraceBackwards as accelerator kernels.</summary>
internal static class Vp8lTraceGpu
{
    public const int MaxLength = Vp8lBackwardRefsGpu.MaxLength;
    private const int CostCacheIntervalSizeMax = 500;
    public const int PoolSize = 512;
    private const int ValuesInByte = 256;
    private const int MaxLit = Vp8lEntropyGpu.MaxLiteral;

    // int buffer scalars
    private const int SI = 0, SOffPrev = 1, SLenPrev = 2, SFirstConst = 3, SReach = 4, SHead = 5, SCount = 6, SFreeTop = 7,
        SCiSize = 8, SPath = 9, SCur = 10, SFollowI = 11, SFollowIx = 12, SRefCount = 13;
    // int buffer regions
    private const int MLit = 16, MRed = MLit + MaxLit, MBlue = MRed + 256, MAlpha = MBlue + 256, MDist = MAlpha + 256;
    private const int CiStart = MDist + 40, CiEnd = CiStart + 4096;
    private const int NStart = CiEnd + 4096, NEnd = NStart + PoolSize, NIndex = NEnd + PoolSize, NPrev = NIndex + PoolSize,
        NNext = NPrev + PoolSize, NFree = NNext + PoolSize;
    /// <summary>The color cache's offset in the int buffer (1 &lt;&lt; 10 ints): zero it before ModelKernel and again before
    /// FollowPathKernel (libwebp starts each walk with a new cache).</summary>
    public const int Cc = NFree + PoolSize;
    /// <summary>dist_array's offset in the int buffer (pixCount ints).</summary>
    public const int Da = Cc + 1024;

    // long buffer
    private const int LOffsetCost = 0, LCosts = 2;
    private static int LCostCache(int pix) => LCosts + pix;
    private static int LCiCost(int pix) => LCostCache(pix) + MaxLength;
    private static int LNCost(int pix) => LCiCost(pix) + 4096;

    /// <summary>The int buffer's size for a picture of pixCount pixels.</summary>
    public static int IntInts(int pixCount) => Da + pixCount;

    /// <summary>The long buffer's size for a picture of pixCount pixels.</summary>
    public static int LongInts(int pixCount) => LNCost(pixCount) + PoolSize;

    // ------------------------------------------------------------------ the cost model

    /// <summary>
    /// VP8LHistogramStoreRefs with libwebp's distance modifier (VP8LDistanceToPlaneCode), one thread a reference (atomics):
    /// CostModelBuild's histogram (cleared before).
    /// </summary>
    public static void StoreRefsPlaneKernel(Index1D r, ArrayView<int> refs, ArrayView<int> job, ArrayView<int> histo)
    {
        int xsize = job[Vp8lJob.W];
        if ((r >= refs[0]) | (xsize == 0)) return;   // a 0-sized job: the trace is off
        int mode = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r], len = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1];
        uint v = (uint)refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 2];
        if (mode == 0)
        {
            Atomic.Add(ref histo[Vp8lEntropyGpu.HAlpha + (int)((v >> 24) & 0xff)], 1);
            Atomic.Add(ref histo[Vp8lEntropyGpu.HRed + (int)((v >> 16) & 0xff)], 1);
            Atomic.Add(ref histo[Vp8lEntropyGpu.HLiteral + (int)((v >> 8) & 0xff)], 1);
            Atomic.Add(ref histo[Vp8lEntropyGpu.HBlue + (int)(v & 0xff)], 1);
        }
        else if (mode == 1)
        {
            Atomic.Add(ref histo[Vp8lEntropyGpu.HLiteral + Vp8lEntropyGpu.NumLiteralCodes + Vp8lEntropyGpu.NumLengthCodes + (int)v], 1);
        }
        else
        {
            Vp8lStoreGpu.PrefixEncode(len, out int code, out _, out _);
            Atomic.Add(ref histo[Vp8lEntropyGpu.HLiteral + Vp8lEntropyGpu.NumLiteralCodes + code], 1);
            Vp8lStoreGpu.PrefixEncode(Vp8lBackwardRefsGpu.DistanceToPlaneCode(xsize, (int)v), out code, out _, out _);
            Atomic.Add(ref histo[Vp8lEntropyGpu.HDistance + code], 1);
        }
    }

    /// <summary>ConvertPopulationCountTableToBitEstimates of n counts at histo[from] into ib[to].</summary>
    private static void BitEstimates(ArrayView<long> tables, int n, ArrayView<int> histo, int from, ArrayView<int> ib, int to)
    {
        uint sum = 0;
        int nonzeros = 0;
        for (int i = 0; i < n; ++i)
        {
            uint c = (uint)histo[from + i];
            sum += c;
            if (c > 0) ++nonzeros;
        }
        if (nonzeros <= 1)
        {
            for (int i = 0; i < n; ++i) ib[to + i] = 0;
        }
        else
        {
            // i == -1 takes the sum's log (one FastLog2 call site: a shader inlines every call)
            uint logsum = 0;
            for (int i = -1; i < n; ++i)
            {
                uint l = Vp8lEntropyGpu.FastLog2(tables, i < 0 ? sum : (uint)histo[from + i]);
                if (i < 0) logsum = l;
                else ib[to + i] = (int)(logsum - l);
            }
        }
    }

    private static long LiteralCost(ArrayView<int> ib, uint v) =>
        (long)(uint)ib[MAlpha + (int)(v >> 24)] + (uint)ib[MRed + (int)((v >> 16) & 0xff)] +
        (uint)ib[MLit + (int)((v >> 8) & 0xff)] + (uint)ib[MBlue + (int)(v & 0xff)];

    private static long CacheCost(ArrayView<int> ib, int idx) =>
        (uint)ib[MLit + ValuesInByte + Vp8lEntropyGpu.NumLengthCodes + idx];

    private static long LengthCost(ArrayView<int> ib, int length)
    {
        Vp8lStoreGpu.PrefixEncode(length, out int code, out int extraBits, out _);
        return (long)(uint)ib[MLit + ValuesInByte + code] + ((long)extraBits << Vp8lEntropyGpu.Log2PrecisionBits);
    }

    private static long DistanceCost(ArrayView<int> ib, int distance)
    {
        Vp8lStoreGpu.PrefixEncode(distance, out int code, out int extraBits, out _);
        return (long)(uint)ib[MDist + code] + ((long)extraBits << Vp8lEntropyGpu.Log2PrecisionBits);
    }

    /// <summary>costs[i] = WEBP_INT64_MAX (one thread a pixel; CostManagerInit's loop).</summary>
    public static void CostsInitKernel(Index1D i, ArrayView<int> job, ArrayView<long> lb)
    {
        if (i >= job[Vp8lJob.W] * job[Vp8lJob.H]) return;
        lb[LCosts + i] = long.MaxValue;
    }

    /// <summary>
    /// CostModelBuild (from the histogram StoreRefsPlaneKernel filled, palette code bits = cacheBits) + CostManagerInit's
    /// cost cache and cache intervals + the walk's start (dist_array[0] = 0, position 0's literal). One thread; costs[] set
    /// by CostsInitKernel before; the color cache zeroed before.
    /// </summary>
    public static void ModelKernel(Index1D _, ArrayView<long> tables, ArrayView<int> histo, ArrayView<int> argb, ArrayView<int> job,
        ArrayView<int> ib, ArrayView<long> lb)
    {
        int pixCount = job[Vp8lJob.W] * job[Vp8lJob.H], cacheBits = job[Vp8lJob.CacheBits];
        if (pixCount == 0) return;   // the trace is off (the DP's end then leaves the trace-back nothing to do)
        histo[Vp8lEntropyGpu.HPaletteCodeBits] = cacheBits;   // the cost model's literal population (cache codes)
        // the five populations through ONE BitEstimates site (in WGSL every call site is a copy of the callee)
        for (int k = 0; k < 5; k++)
        {
            int n = k == 0 ? Vp8lEntropyGpu.HistogramNumCodes(cacheBits) : k == 4 ? Vp8lEntropyGpu.NumDistanceCodes : ValuesInByte;
            int from = k == 0 ? Vp8lEntropyGpu.HLiteral : k == 1 ? Vp8lEntropyGpu.HRed : k == 2 ? Vp8lEntropyGpu.HBlue : k == 3 ? Vp8lEntropyGpu.HAlpha : Vp8lEntropyGpu.HDistance;
            int to = k == 0 ? MLit : k == 1 ? MRed : k == 2 ? MBlue : k == 3 ? MAlpha : MDist;
            BitEstimates(tables, n, histo, from, ib, to);
        }

        // CostManagerInit
        int costCacheSize = (pixCount > MaxLength) ? MaxLength : pixCount;
        int cc = LCostCache(pixCount), ci = LCiCost(pixCount);
        for (int i = 0; i < costCacheSize; ++i) lb[cc + i] = LengthCost(ib, i);
        int cur = 0;
        ib[CiStart] = 0;
        ib[CiEnd] = 1;
        lb[ci] = lb[cc];
        for (int i = 1; i < costCacheSize; ++i)
        {
            long costVal = lb[cc + i];
            if (costVal != lb[ci + cur])
            {
                ++cur;
                ib[CiStart + cur] = i;
                lb[ci + cur] = costVal;
            }
            ib[CiEnd + cur] = i + 1;
        }
        ib[SCiSize] = cur + 1;
        ib[SHead] = -1;
        ib[SCount] = 0;
        for (int k = 0; k < PoolSize; k++) ib[NFree + k] = PoolSize - 1 - k;
        ib[SFreeTop] = PoolSize;

        // dist_array[0] = 0; AddSingleLiteralWithCostModel(argb + 0, ..., 0, use_color_cache, 0, costs, dist_array)
        ib[Da] = 0;
        AddSingleLiteral(argb, ib, lb, 0, cacheBits, 0);
        ib[SI] = 1;
        ib[SOffPrev] = -1;
        ib[SLenPrev] = -1;
        lb[LOffsetCost] = -1;
        ib[SFirstConst] = -1;
        ib[SReach] = 0;
    }

    /// <summary>AddSingleLiteralWithCostModel.</summary>
    private static void AddSingleLiteral(ArrayView<int> argb, ArrayView<int> ib, ArrayView<long> lb, int idx, int cacheBits, long prevCost)
    {
        long costVal = prevCost;
        uint color = (uint)argb[idx];
        int ix = -1;
        int key = 0;
        if (cacheBits > 0)
        {
            key = Vp8lCacheGpu.HashPix(color, 32 - cacheBits);
            if ((uint)ib[Cc + key] == color) ix = key;
        }
        if (ix >= 0)
        {
            // use_color_cache is true and hashers contains color
            costVal += Vp8lEntropyGpu.DivRound(CacheCost(ib, ix) * 68, 100);
        }
        else
        {
            if (cacheBits > 0) ib[Cc + key] = (int)color;
            costVal += Vp8lEntropyGpu.DivRound(LiteralCost(ib, color) * 82, 100);
        }
        if (lb[LCosts + idx] > costVal)
        {
            lb[LCosts + idx] = costVal;
            ib[Da + idx] = 1;   // only one is inserted
        }
    }

    // ------------------------------------------------------------------ the CostInterval list

    private static void UpdateCost(ArrayView<int> ib, ArrayView<long> lb, int i, int position, long cost)
    {
        int k = i - position;
        if (lb[LCosts + i] > cost)
        {
            lb[LCosts + i] = cost;
            ib[Da + i] = k + 1;
        }
    }

    private static void ConnectIntervals(ArrayView<int> ib, int prev, int next)
    {
        if (prev != -1) ib[NNext + prev] = next;
        else ib[SHead] = next;
        if (next != -1) ib[NPrev + next] = prev;
    }

    private static void PopInterval(ArrayView<int> ib, int interval)
    {
        if (interval == -1) return;
        ConnectIntervals(ib, ib[NPrev + interval], ib[NNext + interval]);
        // DeleteIntervalList-free: back to the free stack
        ib[NFree + ib[SFreeTop]++] = interval;
        --ib[SCount];
    }

    private static void UpdateCostAtIndex(ArrayView<int> ib, ArrayView<long> lb, int pix, int i, bool doCleanIntervals)
    {
        int current = ib[SHead];
        while (current != -1 && ib[NStart + current] <= i)
        {
            int next = ib[NNext + current];
            if (ib[NEnd + current] <= i)
            {
                if (doCleanIntervals)
                {
                    // we have an outdated interval, remove it
                    PopInterval(ib, current);
                }
            }
            else
            {
                UpdateCost(ib, lb, i, ib[NIndex + current], lb[LNCost(pix) + current]);
            }
            current = next;
        }
    }

    private static void PositionOrphanInterval(ArrayView<int> ib, int current, int previous)
    {
        if (previous == -1) previous = ib[SHead];
        while (previous != -1 && ib[NStart + current] < ib[NStart + previous]) previous = ib[NPrev + previous];
        while (previous != -1 && ib[NNext + previous] != -1 && ib[NStart + ib[NNext + previous]] < ib[NStart + current])
            previous = ib[NNext + previous];
        if (previous != -1) ConnectIntervals(ib, current, ib[NNext + previous]);
        else ConnectIntervals(ib, current, ib[SHead]);
        ConnectIntervals(ib, previous, current);
    }

    private static void InsertInterval(ArrayView<int> ib, ArrayView<long> lb, int pix, int intervalIn, long cost, int position,
        int start, int end)
    {
        if (start >= end) return;
        if (ib[SCount] >= CostCacheIntervalSizeMax)
        {
            // serialize the interval if we cannot store it
            for (int i = start; i < end; ++i) UpdateCost(ib, lb, i, position, cost);
            return;
        }
        int node = ib[NFree + --ib[SFreeTop]];
        lb[LNCost(pix) + node] = cost;
        ib[NIndex + node] = position;
        ib[NStart + node] = start;
        ib[NEnd + node] = end;
        ib[NPrev + node] = -1;
        ib[NNext + node] = -1;
        PositionOrphanInterval(ib, node, intervalIn);
        ++ib[SCount];
    }

    private static void PushInterval(ArrayView<int> ib, ArrayView<long> lb, int pix, long distanceCost, int position, int len)
    {
        int interval = ib[SHead];
        const int kSkipDistance = 10;
        int cc = LCostCache(pix), ci = LCiCost(pix);
        // if the interval is small enough, no need to deal with the heavy interval logic, just serialize it right away
        if (len < kSkipDistance)
        {
            for (int j = position; j < position + len; ++j)
            {
                int k = j - position;
                long costTmp = distanceCost + lb[cc + k];
                if (lb[LCosts + j] > costTmp)
                {
                    lb[LCosts + j] = costTmp;
                    ib[Da + j] = k + 1;
                }
            }
            return;
        }
        int ciSize = ib[SCiSize];
        for (int i = 0; i < ciSize && ib[CiStart + i] < len; ++i)
        {
            // define the intersection of the ith interval with the new one
            int start = position + ib[CiStart + i];
            int end = position + (ib[CiEnd + i] > len ? len : ib[CiEnd + i]);
            long cost = distanceCost + lb[ci + i];
            int intervalNext;
            for (; interval != -1 && ib[NStart + interval] < end; interval = intervalNext)
            {
                intervalNext = ib[NNext + interval];
                // make sure we have some overlap
                if (start >= ib[NEnd + interval]) continue;
                if (cost >= lb[LNCost(pix) + interval])
                {
                    // when intervals are represented, the lower, the better; [**********************************]
                    // [------]  the new one is worse, keep only what is left of the current one
                    int startNew = ib[NEnd + interval];
                    InsertInterval(ib, lb, pix, interval, cost, position, start, ib[NStart + interval]);
                    start = startNew;
                    if (start >= end) break;
                    continue;
                }
                if (start <= ib[NStart + interval])
                {
                    if (ib[NEnd + interval] <= end)
                    {
                        // the new interval is better and covers the old one: remove it
                        PopInterval(ib, interval);
                    }
                    else
                    {
                        // the new one is better on the left part of the old one
                        ib[NStart + interval] = end;
                        break;
                    }
                }
                else
                {
                    if (end < ib[NEnd + interval])
                    {
                        // the new one is in the middle of the old one: split the old one
                        int endOriginal = ib[NEnd + interval];
                        ib[NEnd + interval] = start;
                        InsertInterval(ib, lb, pix, interval, lb[LNCost(pix) + interval], ib[NIndex + interval], end, endOriginal);
                        interval = ib[NNext + interval];
                        break;
                    }
                    else
                    {
                        // the new one overlaps the right part of the old one
                        ib[NEnd + interval] = start;
                    }
                }
            }
            // insert the remaining interval from start to end
            InsertInterval(ib, lb, pix, interval, cost, position, start, end);
        }
    }

    // ------------------------------------------------------------------ the dynamic program

    /// <summary>
    /// BackwardReferencesHashChainDistanceOnly's loop over positions [ib[SI], + maxSteps) (one thread; ModelKernel first;
    /// done when ib[SI] reaches pixCount). offsetLength: the hash chain (VP8LHashChainFill's result).
    /// </summary>
    public static void DistanceOnlyKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job,
        ArrayView<int> offsetLength, ArrayView<int> ib, ArrayView<long> lb, int maxSteps)
    {
        int xsize = job[Vp8lJob.W], pixCount = xsize * job[Vp8lJob.H], cacheBits = job[Vp8lJob.CacheBits];
        int i = ib[SI];
        int offsetPrev = ib[SOffPrev], lenPrev = ib[SLenPrev];
        long offsetCost = lb[LOffsetCost];
        int firstOffsetIsConstant = ib[SFirstConst];
        int reach = ib[SReach];
        int stop = i + maxSteps;
        for (; i < pixCount && i < stop; ++i)
        {
            long prevCost = lb[LCosts + i - 1];
            int ol = offsetLength[i];
            int offset = (int)((uint)ol >> Vp8lBackwardRefsGpu.MaxLengthBits);
            int len = ol & MaxLength;
            AddSingleLiteral(argb, ib, lb, i, cacheBits, prevCost);
            // the cost-manager calls of this position, in libwebp's order, through ONE call site each (in WGSL every
            // call site is a copy of the callee): steps 0, 1 UpdateCostAtIndex(j - 1), (j); 2 PushInterval; 3
            // UpdateCostAtIndex(i, true). firstStep 2 = no extended interval; push = whether step 2 pushes.
            int firstStep = 2;
            bool push = false, pushFromJ = false;
            int pushAt = i, pushLen = len, jUpd = 0;
            // if we are dealing with a non-literal
            if (len >= 2)
            {
                if (offset != offsetPrev)
                {
                    int code = Vp8lBackwardRefsGpu.DistanceToPlaneCode(xsize, offset);
                    offsetCost = DistanceCost(ib, code);
                    firstOffsetIsConstant = 1;
                    push = true;   // PushInterval(prevCost + offsetCost, i, len)
                }
                else
                {
                    // instead of considering all contributions from a pixel i by calling PushInterval, only consider the
                    // ones at the extremities of the interval of constant offset
                    if (firstOffsetIsConstant != 0)
                    {
                        reach = i - 1 + lenPrev - 1;
                        firstOffsetIsConstant = 0;
                    }
                    if (i + len - 1 > reach)
                    {
                        // the offset is constant, but the interval is extended: push the extremities
                        int offsetJ = 0, lenJ = 0;
                        int j;
                        for (j = i; j <= reach; ++j)
                        {
                            int olj = offsetLength[j + 1];
                            offsetJ = (int)((uint)olj >> Vp8lBackwardRefsGpu.MaxLengthBits);
                            lenJ = olj & MaxLength;
                            if (offsetJ != offset)
                            {
                                olj = offsetLength[j];
                                offsetJ = (int)((uint)olj >> Vp8lBackwardRefsGpu.MaxLengthBits);
                                lenJ = olj & MaxLength;
                                break;
                            }
                        }
                        // UpdateCostAtIndex(j - 1), (j), then PushInterval(costs[j - 1] + offsetCost, j, lenJ)
                        firstStep = 0;
                        jUpd = j;
                        push = true;
                        pushFromJ = true;
                        pushAt = j;
                        pushLen = lenJ;
                        reach = j + lenJ - 1;
                    }
                }
            }
            for (int step = firstStep; step < 4; step++)
            {
                if (step == 2)
                {
                    if (push)
                        PushInterval(ib, lb, pixCount, (pushFromJ ? lb[LCosts + jUpd - 1] : prevCost) + offsetCost, pushAt, pushLen);
                }
                else UpdateCostAtIndex(ib, lb, pixCount, step == 3 ? i : jUpd - 1 + step, step == 3);
            }
            offsetPrev = offset;
            lenPrev = len;
        }
        ib[SI] = i;
        ib[SOffPrev] = offsetPrev;
        ib[SLenPrev] = lenPrev;
        lb[LOffsetCost] = offsetCost;
        ib[SFirstConst] = firstOffsetIsConstant;
        ib[SReach] = reach;
        // TraceBackwards' start, once the walk is done
        if (i >= pixCount)
        {
            ib[SPath] = pixCount;
            ib[SCur] = pixCount - 1;
        }
    }

    /// <summary>
    /// TraceBackwards: the chosen path packed at the end of dist_array, entries covering at least maxPixels pixels per launch
    /// (one thread; at most pixels / maxPixels + 1 launches; done when ib[SCur] &lt; 0, then the path is [ib[SPath], pixCount)).
    /// By pixels: a path of few long matches needs few launches.
    /// </summary>
    public static void TraceBackKernel(Index1D _, ArrayView<int> ib, int maxPixels)
    {
        int path = ib[SPath], cur = ib[SCur];
        for (int covered = 0; cur >= 0 && covered < maxPixels;)
        {
            int k = ib[Da + cur];
            --path;
            ib[Da + path] = k;
            cur -= k;
            covered += k;
        }
        ib[SPath] = path;
        ib[SCur] = cur;
        if (cur < 0)
        {
            ib[SFollowI] = 0;
            ib[SFollowIx] = path;
            ib[SRefCount] = 0;
        }
    }

    /// <summary>
    /// BackwardReferencesHashChainFollowChosenPath over path entries from ib[SFollowIx], entries covering at least maxPixels
    /// pixels per launch (one thread; at most pixels / maxPixels + 1 launches; the color cache zeroed before the first launch;
    /// done when ib[SFollowIx] reaches pixCount; the reference count is ib[SRefCount]).
    /// </summary>
    public static void FollowPathKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> offsetLength,
        ArrayView<int> ib, ArrayView<int> refs, int maxPixels)
    {
        int pixCount = job[Vp8lJob.W] * job[Vp8lJob.H], cacheBits = job[Vp8lJob.CacheBits];
        int i = ib[SFollowI], ix = ib[SFollowIx], count = ib[SRefCount];
        int shift = 32 - cacheBits;
        for (int covered = 0; ix < pixCount && covered < maxPixels; ix++)
        {
            int len = ib[Da + ix];
            covered += len;
            if (len != 1)
            {
                int offset = (int)((uint)offsetLength[i] >> Vp8lBackwardRefsGpu.MaxLengthBits);
                refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count] = Vp8lBackwardRefsGpu.ModeCopy;
                refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count + 1] = len;
                refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count + 2] = offset;
                count++;
                if (cacheBits > 0)
                {
                    // the color cache is cleared by its first use (zeroed before the first launch)
                    for (int k = 0; k < len; ++k)
                    {
                        uint p = (uint)argb[i + k];
                        ib[Cc + Vp8lCacheGpu.HashPix(p, shift)] = (int)p;
                    }
                }
                i += len;
            }
            else
            {
                uint p = (uint)argb[i];
                int key = cacheBits > 0 ? Vp8lCacheGpu.HashPix(p, shift) : 0;
                if (cacheBits > 0 && (uint)ib[Cc + key] == p)
                {
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count] = Vp8lBackwardRefsGpu.ModeCacheIdx;
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count + 1] = 1;
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count + 2] = key;
                }
                else
                {
                    if (cacheBits > 0) ib[Cc + key] = (int)p;
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count] = Vp8lBackwardRefsGpu.ModeLiteral;
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count + 1] = 1;
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * count + 2] = (int)p;
                }
                count++;
                ++i;
            }
        }
        ib[SFollowI] = i;
        ib[SFollowIx] = ix;
        ib[SRefCount] = count;
        refs[0] = count;
    }
}

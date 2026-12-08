// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0, BSD licence, see NOTICE.md:
// src/enc/backward_references_cost_enc.c (ConvertPopulationCountTableToBitEstimates, CostModelBuild, the CostManager and
// its CostInterval list (UpdateCostAtIndex, PositionOrphanInterval, InsertInterval, PushInterval),
// BackwardReferencesHashChainDistanceOnly, TraceBackwards, BackwardReferencesHashChainFollowChosenPath,
// VP8LBackwardReferencesTraceBackwards).

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

internal static class Vp8lBackwardRefsCost
{
    private const int VALUES_IN_BYTE = 256;
    private const int MAX_LENGTH = Vp8lDsp.MAX_LENGTH;
    private const int COST_CACHE_INTERVAL_SIZE_MAX = 500;
    private const int LOG_2_PRECISION_BITS = Vp8lDsp.LOG_2_PRECISION_BITS;

    private sealed class CostModel
    {
        public readonly uint[] Alpha = new uint[VALUES_IN_BYTE];
        public readonly uint[] Red = new uint[VALUES_IN_BYTE];
        public readonly uint[] Blue = new uint[VALUES_IN_BYTE];
        public readonly uint[] Distance = new uint[Vp8lDsp.NUM_DISTANCE_CODES];
        public readonly uint[] Literal;
        public CostModel(int cacheBits) { Literal = new uint[Vp8lDsp.HistogramNumCodes(cacheBits)]; }
    }

    /// <summary>ConvertPopulationCountTableToBitEstimates.</summary>
    private static void ConvertPopulationCountTableToBitEstimates(int numSymbols, uint[] populationCounts, uint[] output)
    {
        uint sum = 0;
        int nonzeros = 0;
        for (int i = 0; i < numSymbols; ++i)
        {
            sum += populationCounts[i];
            if (populationCounts[i] > 0) ++nonzeros;
        }
        if (nonzeros <= 1)
        {
            Array.Clear(output, 0, numSymbols);
        }
        else
        {
            uint logsum = Vp8lDsp.FastLog2(sum);
            for (int i = 0; i < numSymbols; ++i) output[i] = logsum - Vp8lDsp.FastLog2(populationCounts[i]);
        }
    }

    /// <summary>CostModelBuild.</summary>
    private static void CostModelBuild(CostModel m, int xsize, int cacheBits, Vp8lBackwardRefs refs)
    {
        Vp8lHistogram histo = Vp8lHistogramEnc.AllocateHistogram(cacheBits);
        Vp8lHistogramEnc.HistogramInit(histo, cacheBits, true);
        Vp8lHistogramEnc.HistogramStoreRefs(refs, true, xsize, histo);
        ConvertPopulationCountTableToBitEstimates(Vp8lDsp.HistogramNumCodes(histo.PaletteCodeBits), histo.Literal, m.Literal);
        ConvertPopulationCountTableToBitEstimates(VALUES_IN_BYTE, histo.Red, m.Red);
        ConvertPopulationCountTableToBitEstimates(VALUES_IN_BYTE, histo.Blue, m.Blue);
        ConvertPopulationCountTableToBitEstimates(VALUES_IN_BYTE, histo.Alpha, m.Alpha);
        ConvertPopulationCountTableToBitEstimates(Vp8lDsp.NUM_DISTANCE_CODES, histo.Distance, m.Distance);
    }

    private static long GetLiteralCost(CostModel m, uint v) =>
        (long)m.Alpha[v >> 24] + m.Red[(v >> 16) & 0xff] + m.Literal[(v >> 8) & 0xff] + m.Blue[v & 0xff];

    private static long GetCacheCost(CostModel m, uint idx) => m.Literal[VALUES_IN_BYTE + Vp8lDsp.NUM_LENGTH_CODES + idx];

    private static long GetLengthCost(CostModel m, uint length)
    {
        Vp8lDsp.PrefixEncodeBits((int)length, out int code, out int extraBits);
        return (long)m.Literal[VALUES_IN_BYTE + code] + ((long)extraBits << LOG_2_PRECISION_BITS);
    }

    private static long GetDistanceCost(CostModel m, uint distance)
    {
        Vp8lDsp.PrefixEncodeBits((int)distance, out int code, out int extraBits);
        return (long)m.Distance[code] + ((long)extraBits << LOG_2_PRECISION_BITS);
    }

    /// <summary>AddSingleLiteralWithCostModel.</summary>
    private static void AddSingleLiteralWithCostModel(uint[] argb, Vp8lColorCache? hashers, CostModel costModel, int idx,
                                                      bool useColorCache, long prevCost, long[] cost, ushort[] distArray)
    {
        long costVal = prevCost;
        uint color = argb[idx];
        int ix = useColorCache ? hashers!.Contains(color) : -1;
        if (ix >= 0)
        {
            costVal += Vp8lDsp.DivRound(GetCacheCost(costModel, (uint)ix) * 68, 100);
        }
        else
        {
            if (useColorCache) hashers!.Insert(color);
            costVal += Vp8lDsp.DivRound(GetLiteralCost(costModel, color) * 82, 100);
        }
        if (cost[idx] > costVal)
        {
            cost[idx] = costVal;
            distArray[idx] = 1;
        }
    }

    // ------------------------------------------------------------------ CostManager

    private sealed class CostInterval
    {
        public long Cost;
        public int Start;
        public int End;
        public int Index;
        public CostInterval? Previous;
        public CostInterval? Next;
    }

    private struct CostCacheInterval
    {
        public long Cost;
        public int Start;
        public int End;
    }

    private sealed class CostManager
    {
        public CostInterval? Head;
        public int Count;
        public CostCacheInterval[] CacheIntervals = Array.Empty<CostCacheInterval>();
        public int CacheIntervalsSize;
        public readonly long[] CostCache = new long[MAX_LENGTH];
        public long[] Costs = Array.Empty<long>();
        public ushort[] DistArray = Array.Empty<ushort>();
    }

    /// <summary>CostManagerInit.</summary>
    private static void CostManagerInit(CostManager manager, ushort[] distArray, int pixCount, CostModel costModel)
    {
        int costCacheSize = (pixCount > MAX_LENGTH) ? MAX_LENGTH : pixCount;
        manager.Head = null;
        manager.Count = 0;
        manager.DistArray = distArray;

        for (int i = 0; i < costCacheSize; ++i) manager.CostCache[i] = GetLengthCost(costModel, (uint)i);
        manager.CacheIntervalsSize = 1;
        for (int i = 1; i < costCacheSize; ++i)
        {
            if (manager.CostCache[i] != manager.CostCache[i - 1]) ++manager.CacheIntervalsSize;
        }
        manager.CacheIntervals = new CostCacheInterval[manager.CacheIntervalsSize];
        {
            int cur = 0;
            manager.CacheIntervals[cur].Start = 0;
            manager.CacheIntervals[cur].End = 1;
            manager.CacheIntervals[cur].Cost = manager.CostCache[0];
            for (int i = 1; i < costCacheSize; ++i)
            {
                long costVal = manager.CostCache[i];
                if (costVal != manager.CacheIntervals[cur].Cost)
                {
                    ++cur;
                    manager.CacheIntervals[cur].Start = i;
                    manager.CacheIntervals[cur].Cost = costVal;
                }
                manager.CacheIntervals[cur].End = i + 1;
            }
        }
        manager.Costs = new long[pixCount];
        for (int i = 0; i < pixCount; ++i) manager.Costs[i] = Vp8lDsp.WEBP_INT64_MAX;
    }

    /// <summary>UpdateCost.</summary>
    private static void UpdateCost(CostManager manager, int i, int position, long cost)
    {
        int k = i - position;
        if (manager.Costs[i] > cost)
        {
            manager.Costs[i] = cost;
            manager.DistArray[i] = (ushort)(k + 1);
        }
    }

    /// <summary>UpdateCostPerInterval.</summary>
    private static void UpdateCostPerInterval(CostManager manager, int start, int end, int position, long cost)
    {
        for (int i = start; i < end; ++i) UpdateCost(manager, i, position, cost);
    }

    /// <summary>ConnectIntervals.</summary>
    private static void ConnectIntervals(CostManager manager, CostInterval? prev, CostInterval? next)
    {
        if (prev != null) prev.Next = next;
        else manager.Head = next;
        if (next != null) next.Previous = prev;
    }

    /// <summary>PopInterval.</summary>
    private static void PopInterval(CostManager manager, CostInterval? interval)
    {
        if (interval == null) return;
        ConnectIntervals(manager, interval.Previous, interval.Next);
        --manager.Count;
    }

    /// <summary>UpdateCostAtIndex.</summary>
    private static void UpdateCostAtIndex(CostManager manager, int i, bool doCleanIntervals)
    {
        CostInterval? current = manager.Head;
        while (current != null && current.Start <= i)
        {
            CostInterval? next = current.Next;
            if (current.End <= i)
            {
                if (doCleanIntervals) PopInterval(manager, current);
            }
            else
            {
                UpdateCost(manager, i, current.Index, current.Cost);
            }
            current = next;
        }
    }

    /// <summary>PositionOrphanInterval.</summary>
    private static void PositionOrphanInterval(CostManager manager, CostInterval current, CostInterval? previous)
    {
        if (previous == null) previous = manager.Head;
        while (previous != null && current.Start < previous.Start) previous = previous.Previous;
        while (previous != null && previous.Next != null && previous.Next.Start < current.Start) previous = previous.Next;
        if (previous != null) ConnectIntervals(manager, current, previous.Next);
        else ConnectIntervals(manager, current, manager.Head);
        ConnectIntervals(manager, previous, current);
    }

    /// <summary>InsertInterval.</summary>
    private static void InsertInterval(CostManager manager, CostInterval? intervalIn, long cost, int position, int start, int end)
    {
        if (start >= end) return;
        if (manager.Count >= COST_CACHE_INTERVAL_SIZE_MAX)
        {
            UpdateCostPerInterval(manager, start, end, position, cost);
            return;
        }
        var intervalNew = new CostInterval { Cost = cost, Index = position, Start = start, End = end };
        PositionOrphanInterval(manager, intervalNew, intervalIn);
        ++manager.Count;
    }

    /// <summary>PushInterval.</summary>
    private static void PushInterval(CostManager manager, long distanceCost, int position, int len)
    {
        CostInterval? interval = manager.Head;
        CostInterval? intervalNext;
        CostCacheInterval[] costCacheIntervals = manager.CacheIntervals;
        const int kSkipDistance = 10;

        if (len < kSkipDistance)
        {
            for (int j = position; j < position + len; ++j)
            {
                int k = j - position;
                long costTmp = distanceCost + manager.CostCache[k];
                if (manager.Costs[j] > costTmp)
                {
                    manager.Costs[j] = costTmp;
                    manager.DistArray[j] = (ushort)(k + 1);
                }
            }
            return;
        }

        for (int i = 0; i < manager.CacheIntervalsSize && costCacheIntervals[i].Start < len; ++i)
        {
            int start = position + costCacheIntervals[i].Start;
            int end = position + (costCacheIntervals[i].End > len ? len : costCacheIntervals[i].End);
            long cost = distanceCost + costCacheIntervals[i].Cost;

            for (; interval != null && interval.Start < end; interval = intervalNext)
            {
                intervalNext = interval.Next;
                if (start >= interval.End) continue;
                if (cost >= interval.Cost)
                {
                    int startNew = interval.End;
                    InsertInterval(manager, interval, cost, position, start, interval.Start);
                    start = startNew;
                    if (start >= end) break;
                    continue;
                }
                if (start <= interval.Start)
                {
                    if (interval.End <= end)
                    {
                        PopInterval(manager, interval);
                    }
                    else
                    {
                        interval.Start = end;
                        break;
                    }
                }
                else
                {
                    if (end < interval.End)
                    {
                        int endOriginal = interval.End;
                        interval.End = start;
                        InsertInterval(manager, interval, interval.Cost, interval.Index, end, endOriginal);
                        interval = interval.Next;
                        break;
                    }
                    else
                    {
                        interval.End = start;
                    }
                }
            }
            InsertInterval(manager, interval, cost, position, start, end);
        }
    }

    /// <summary>BackwardReferencesHashChainDistanceOnly.</summary>
    private static void BackwardReferencesHashChainDistanceOnly(int xsize, int ysize, uint[] argb, int cacheBits,
                                                                Vp8lHashChain hashChain, Vp8lBackwardRefs refs,
                                                                ushort[] distArray)
    {
        int pixCount = xsize * ysize;
        bool useColorCache = cacheBits > 0;
        var costModel = new CostModel(cacheBits);
        Vp8lColorCache? hashers = useColorCache ? new Vp8lColorCache(cacheBits) : null;
        var costManager = new CostManager();
        int offsetPrev = -1, lenPrev = -1;
        long offsetCost = -1;
        int firstOffsetIsConstant = -1;
        int reach = 0;

        CostModelBuild(costModel, xsize, cacheBits, refs);
        CostManagerInit(costManager, distArray, pixCount, costModel);

        distArray[0] = 0;
        AddSingleLiteralWithCostModel(argb, hashers, costModel, 0, useColorCache, 0, costManager.Costs, distArray);

        for (int i = 1; i < pixCount; ++i)
        {
            long prevCost = costManager.Costs[i - 1];
            int offset = hashChain.FindOffset(i);
            int len = hashChain.FindLength(i);

            AddSingleLiteralWithCostModel(argb, hashers, costModel, i, useColorCache, prevCost, costManager.Costs, distArray);

            if (len >= 2)
            {
                if (offset != offsetPrev)
                {
                    int code = Vp8lBackwardRefsEnc.DistanceToPlaneCode(xsize, offset);
                    offsetCost = GetDistanceCost(costModel, (uint)code);
                    firstOffsetIsConstant = 1;
                    PushInterval(costManager, prevCost + offsetCost, i, len);
                }
                else
                {
                    if (firstOffsetIsConstant != 0)
                    {
                        reach = i - 1 + lenPrev - 1;
                        firstOffsetIsConstant = 0;
                    }
                    if (i + len - 1 > reach)
                    {
                        int offsetJ = 0, lenJ = 0;
                        int j;
                        for (j = i; j <= reach; ++j)
                        {
                            offsetJ = hashChain.FindOffset(j + 1);
                            lenJ = hashChain.FindLength(j + 1);
                            if (offsetJ != offset)
                            {
                                offsetJ = hashChain.FindOffset(j);
                                lenJ = hashChain.FindLength(j);
                                break;
                            }
                        }
                        UpdateCostAtIndex(costManager, j - 1, false);
                        UpdateCostAtIndex(costManager, j, false);
                        PushInterval(costManager, costManager.Costs[j - 1] + offsetCost, j, lenJ);
                        reach = j + lenJ - 1;
                    }
                }
            }

            UpdateCostAtIndex(costManager, i, true);
            offsetPrev = offset;
            lenPrev = len;
        }
    }

    /// <summary>BackwardReferencesHashChainFollowChosenPath.</summary>
    private static void BackwardReferencesHashChainFollowChosenPath(uint[] argb, int cacheBits, ushort[] chosenPath,
                                                                    int chosenPathStart, int chosenPathSize,
                                                                    Vp8lHashChain hashChain, Vp8lBackwardRefs refs)
    {
        bool useColorCache = cacheBits > 0;
        int i = 0;
        Vp8lColorCache? hashers = useColorCache ? new Vp8lColorCache(cacheBits) : null;
        refs.Clear();
        for (int ix = 0; ix < chosenPathSize; ++ix)
        {
            int len = chosenPath[chosenPathStart + ix];
            if (len != 1)
            {
                int offset = hashChain.FindOffset(i);
                refs.Add(PixOrCopy.CreateCopy((uint)offset, (ushort)len));
                if (useColorCache)
                {
                    for (int k = 0; k < len; ++k) hashers!.Insert(argb[i + k]);
                }
                i += len;
            }
            else
            {
                PixOrCopy v;
                int idx = useColorCache ? hashers!.Contains(argb[i]) : -1;
                if (idx >= 0)
                {
                    v = PixOrCopy.CreateCacheIdx(idx);
                }
                else
                {
                    if (useColorCache) hashers!.Insert(argb[i]);
                    v = PixOrCopy.CreateLiteral(argb[i]);
                }
                refs.Add(v);
                ++i;
            }
        }
    }

    /// <summary>VP8LBackwardReferencesTraceBackwards.</summary>
    public static void TraceBackwards(int xsize, int ysize, uint[] argb, int cacheBits, Vp8lHashChain hashChain,
                                      Vp8lBackwardRefs refsSrc, Vp8lBackwardRefs refsDst)
    {
        int distArraySize = xsize * ysize;
        ushort[] distArray = new ushort[distArraySize];
        BackwardReferencesHashChainDistanceOnly(xsize, ysize, argb, cacheBits, hashChain, refsSrc, distArray);

        // TraceBackwards: pack the path at the end of dist_array.
        int path = distArraySize;
        int cur = distArraySize - 1;
        while (cur >= 0)
        {
            int k = distArray[cur];
            --path;
            distArray[path] = (ushort)k;
            cur -= k;
        }
        int chosenPathSize = distArraySize - path;
        BackwardReferencesHashChainFollowChosenPath(argb, cacheBits, distArray, path, chosenPathSize, hashChain, refsDst);
    }
}

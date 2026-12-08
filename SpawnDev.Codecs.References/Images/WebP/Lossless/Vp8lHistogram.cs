// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0, BSD licence, see NOTICE.md:
// src/enc/histogram_enc.c (VP8LHistogram / VP8LHistogramSet, VP8LHistogramCreate, VP8LHistogramStoreRefs, BitsEntropyRefine,
// VP8LBitsEntropy, PopulationCost, GetCombinedEntropy, VP8LHistogramEstimateBits, HistogramAdd, HistogramAddEval,
// HistogramAddThresh, HistogramBuild, HistogramCopyAndAnalyze, HistogramAnalyzeEntropyBin, HistogramCombineEntropyBin,
// HistogramCombineStochastic (Lehmer MyRand), HistogramCombineGreedy, the HistoQueue, HistogramRemap and
// VP8LGetHistoImageSymbols). Histogram objects stand for libwebp's histogram memory blocks: a set keeps its blocks
// ('Blocks') and the pointer array ('Histograms') apart, so pointer swaps and VP8LHistogramSetClear's pointer reset behave as
// in C.

using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

[InlineArray(5)]
internal struct Costs5
{
    private ulong _e;
}

/// <summary>libwebp VP8LHistogram.</summary>
internal sealed class Vp8lHistogram
{
    public readonly uint[] Literal;
    public readonly uint[] Red = new uint[Vp8lDsp.NUM_LITERAL_CODES];
    public readonly uint[] Blue = new uint[Vp8lDsp.NUM_LITERAL_CODES];
    public readonly uint[] Alpha = new uint[Vp8lDsp.NUM_LITERAL_CODES];
    public readonly uint[] Distance = new uint[Vp8lDsp.NUM_DISTANCE_CODES];
    public int PaletteCodeBits;
    public readonly ushort[] TrivialSymbol = new ushort[5];
    public ulong BitCost;
    public Costs5 Costs;
    public readonly byte[] IsUsed = new byte[5];
    public ushort BinId;

    public Vp8lHistogram(int allocCacheBits)
    {
        Literal = new uint[Vp8lDsp.HistogramNumCodes(allocCacheBits)];
    }

    /// <summary>memset of the whole block (GetHistogramSize(palette_code_bits) bytes): arrays and stats to 0.</summary>
    public void ZeroAll()
    {
        Array.Clear(Literal, 0, Vp8lDsp.HistogramNumCodes(PaletteCodeBits));
        Array.Clear(Red);
        Array.Clear(Blue);
        Array.Clear(Alpha);
        Array.Clear(Distance);
        Array.Clear(TrivialSymbol);
        BitCost = 0;
        Costs = default;
        Array.Clear(IsUsed);
        BinId = 0;
    }
}

/// <summary>libwebp VP8LHistogramSet.</summary>
internal sealed class Vp8lHistogramSet
{
    public int Size;
    public int MaxSize;
    public Vp8lHistogram[] Histograms;
    public readonly Vp8lHistogram[] Blocks;

    public Vp8lHistogramSet(int size, int cacheBits)
    {
        Blocks = new Vp8lHistogram[size];
        Histograms = new Vp8lHistogram[size];
        for (int i = 0; i < size; ++i)
        {
            Blocks[i] = new Vp8lHistogram(cacheBits);
            Histograms[i] = Blocks[i];
        }
        MaxSize = size;
        Size = size;
    }
}

/// <summary>libwebp HistogramPair.</summary>
internal struct HistogramPair
{
    public int Idx1;
    public int Idx2;
    public long CostDiff;
    public ulong CostCombo;
    public Costs5 Costs;
}

internal static class Vp8lHistogramEnc
{
    private const int NUM_PARTITIONS = 4;
    private const int BIN_SIZE = NUM_PARTITIONS * NUM_PARTITIONS * NUM_PARTITIONS;
    private const int MAX_HISTO_GREEDY = 100;
    private const int LITERAL = 0, RED = 1, BLUE = 2, ALPHA = 3, DISTANCE = 4;
    private const int LOG_2_PRECISION_BITS = Vp8lDsp.LOG_2_PRECISION_BITS;
    private const ushort VP8L_NON_TRIVIAL_SYM = Vp8lDsp.VP8L_NON_TRIVIAL_SYM;

    /// <summary>HistogramStatsClear.</summary>
    private static void HistogramStatsClear(Vp8lHistogram h)
    {
        for (int i = 0; i < 5; ++i)
        {
            h.TrivialSymbol[i] = VP8L_NON_TRIVIAL_SYM;
            h.IsUsed[i] = 1;
        }
        h.BitCost = 0;
        h.Costs = default;
    }

    /// <summary>HistogramClear.</summary>
    private static void HistogramClear(Vp8lHistogram h)
    {
        h.ZeroAll();
        HistogramStatsClear(h);
    }

    /// <summary>HistogramCopy.</summary>
    private static void HistogramCopy(Vp8lHistogram src, Vp8lHistogram dst)
    {
        int literalSize = Vp8lDsp.HistogramNumCodes(dst.PaletteCodeBits);
        Array.Copy(src.Literal, dst.Literal, literalSize);
        Array.Copy(src.Red, dst.Red, src.Red.Length);
        Array.Copy(src.Blue, dst.Blue, src.Blue.Length);
        Array.Copy(src.Alpha, dst.Alpha, src.Alpha.Length);
        Array.Copy(src.Distance, dst.Distance, src.Distance.Length);
        dst.PaletteCodeBits = src.PaletteCodeBits;
        Array.Copy(src.TrivialSymbol, dst.TrivialSymbol, 5);
        dst.BitCost = src.BitCost;
        dst.Costs = src.Costs;
        Array.Copy(src.IsUsed, dst.IsUsed, 5);
        dst.BinId = src.BinId;
    }

    /// <summary>VP8LHistogramCreate.</summary>
    public static void HistogramCreate(Vp8lHistogram h, Vp8lBackwardRefs refs, int paletteCodeBits)
    {
        if (paletteCodeBits >= 0) h.PaletteCodeBits = paletteCodeBits;
        HistogramClear(h);
        HistogramStoreRefs(refs, false, 0, h);
    }

    /// <summary>VP8LHistogramInit.</summary>
    public static void HistogramInit(Vp8lHistogram h, int paletteCodeBits, bool initArrays)
    {
        h.PaletteCodeBits = paletteCodeBits;
        if (initArrays) HistogramClear(h);
        else HistogramStatsClear(h);
    }

    /// <summary>VP8LAllocateHistogram.</summary>
    public static Vp8lHistogram AllocateHistogram(int cacheBits)
    {
        var h = new Vp8lHistogram(cacheBits);
        HistogramInit(h, cacheBits, false);
        return h;
    }

    /// <summary>VP8LAllocateHistogramSet.</summary>
    public static Vp8lHistogramSet AllocateHistogramSet(int size, int cacheBits)
    {
        var set = new Vp8lHistogramSet(size, cacheBits);
        for (int i = 0; i < size; ++i) HistogramInit(set.Histograms[i], cacheBits, false);
        return set;
    }

    /// <summary>VP8LHistogramSetClear: zeroes every block and resets the pointers to them.</summary>
    public static void HistogramSetClear(Vp8lHistogramSet set)
    {
        int cacheBits = set.Histograms[0].PaletteCodeBits;
        int size = set.MaxSize;
        for (int i = 0; i < size; ++i)
        {
            set.Blocks[i].PaletteCodeBits = cacheBits;
            set.Blocks[i].ZeroAll();
            set.Histograms[i] = set.Blocks[i];
        }
        set.MaxSize = size;
        set.Size = size;
        for (int i = 0; i < size; ++i) set.Histograms[i].PaletteCodeBits = cacheBits;
    }

    /// <summary>HistogramSetRemoveHistogram.</summary>
    private static void HistogramSetRemoveHistogram(Vp8lHistogramSet set, int i)
    {
        set.Histograms[i] = set.Histograms[set.Size - 1];
        --set.Size;
    }

    /// <summary>HistogramAddSinglePixOrCopy.</summary>
    private static void HistogramAddSinglePixOrCopy(Vp8lHistogram histo, in PixOrCopy v, bool distanceModifier, int xsize)
    {
        if (v.Mode == PixOrCopy.kLiteral)
        {
            ++histo.Alpha[(v.ArgbOrDistance >> 24) & 0xff];
            ++histo.Red[(v.ArgbOrDistance >> 16) & 0xff];
            ++histo.Literal[(v.ArgbOrDistance >> 8) & 0xff];
            ++histo.Blue[v.ArgbOrDistance & 0xff];
        }
        else if (v.Mode == PixOrCopy.kCacheIdx)
        {
            int literalIx = Vp8lDsp.NUM_LITERAL_CODES + Vp8lDsp.NUM_LENGTH_CODES + (int)v.ArgbOrDistance;
            ++histo.Literal[literalIx];
        }
        else
        {
            Vp8lDsp.PrefixEncodeBits(v.Len, out int code, out _);
            ++histo.Literal[Vp8lDsp.NUM_LITERAL_CODES + code];
            if (!distanceModifier)
            {
                Vp8lDsp.PrefixEncodeBits((int)v.ArgbOrDistance, out code, out _);
            }
            else
            {
                Vp8lDsp.PrefixEncodeBits(Vp8lBackwardRefsEnc.DistanceToPlaneCode(xsize, (int)v.ArgbOrDistance), out code, out _);
            }
            ++histo.Distance[code];
        }
    }

    /// <summary>VP8LHistogramStoreRefs (the only distance modifier libwebp passes is VP8LDistanceToPlaneCode).</summary>
    public static void HistogramStoreRefs(Vp8lBackwardRefs refs, bool distanceToPlaneCode, int xsize, Vp8lHistogram histo)
    {
        for (int i = 0; i < refs.Count; ++i) HistogramAddSinglePixOrCopy(histo, refs.Data[i], distanceToPlaneCode, xsize);
    }

    // ------------------------------------------------------------------ entropy

    /// <summary>BitsEntropyRefine.</summary>
    private static ulong BitsEntropyRefine(in Vp8lBitEntropy entropy)
    {
        ulong mix;
        if (entropy.Nonzeros < 5)
        {
            if (entropy.Nonzeros <= 1) return 0;
            if (entropy.Nonzeros == 2)
            {
                return (ulong)Vp8lDsp.DivRound((long)(99 * ((ulong)entropy.Sum << LOG_2_PRECISION_BITS) + entropy.Entropy), 100);
            }
            if (entropy.Nonzeros == 3) mix = 950;
            else mix = 700;
        }
        else
        {
            mix = 627;
        }
        {
            ulong minLimit = (ulong)(uint)(2 * entropy.Sum - entropy.MaxVal) << LOG_2_PRECISION_BITS;
            minLimit = (ulong)Vp8lDsp.DivRound((long)(mix * minLimit + (1000 - mix) * entropy.Entropy), 1000);
            return (entropy.Entropy < minLimit) ? minLimit : entropy.Entropy;
        }
    }

    /// <summary>VP8LBitsEntropy.</summary>
    public static ulong BitsEntropy(uint[] array, int off, int n)
    {
        var entropy = new Vp8lBitEntropy();
        Vp8lDsp.BitsEntropyUnrefined(array, off, n, ref entropy);
        return BitsEntropyRefine(entropy);
    }

    /// <summary>InitialHuffmanCost.</summary>
    private static ulong InitialHuffmanCost()
    {
        const ulong kHuffmanCodeOfHuffmanCodeSize = Vp8lDsp.CODE_LENGTH_CODES * 3;
        return (kHuffmanCodeOfHuffmanCodeSize << LOG_2_PRECISION_BITS) - (ulong)Vp8lDsp.DivRound(91L << LOG_2_PRECISION_BITS, 10);
    }

    /// <summary>FinalHuffmanCost.</summary>
    private static ulong FinalHuffmanCost(in Vp8lStreaks stats)
    {
        ulong retval = InitialHuffmanCost();
        uint retvalExtra = (uint)(stats.Counts0 * 1600 + 240 * stats.Streaks01);
        retvalExtra += (uint)(stats.Counts1 * 2640 + 720 * stats.Streaks11);
        retvalExtra += (uint)(1840 * stats.Streaks00);
        retvalExtra += (uint)(3360 * stats.Streaks10);
        return retval + ((ulong)retvalExtra << (LOG_2_PRECISION_BITS - 10));
    }

    /// <summary>PopulationCost.</summary>
    private static ulong PopulationCost(uint[] population, int length, Vp8lHistogram? h, int index)
    {
        var bitEntropy = new Vp8lBitEntropy();
        var stats = new Vp8lStreaks();
        Vp8lDsp.GetEntropyUnrefined(population, 0, length, ref bitEntropy, ref stats);
        if (h != null)
        {
            h.TrivialSymbol[index] = (bitEntropy.Nonzeros == 1) ? (ushort)bitEntropy.NonzeroCode : VP8L_NON_TRIVIAL_SYM;
            h.IsUsed[index] = (byte)((stats.Streaks10 != 0 || stats.Streaks11 != 0) ? 1 : 0);
        }
        return BitsEntropyRefine(bitEntropy) + FinalHuffmanCost(stats);
    }

    /// <summary>GetPopulationInfo.</summary>
    private static uint[] GetPopulationInfo(Vp8lHistogram histo, int index, out int length)
    {
        switch (index)
        {
            case LITERAL: length = Vp8lDsp.HistogramNumCodes(histo.PaletteCodeBits); return histo.Literal;
            case RED: length = Vp8lDsp.NUM_LITERAL_CODES; return histo.Red;
            case BLUE: length = Vp8lDsp.NUM_LITERAL_CODES; return histo.Blue;
            case ALPHA: length = Vp8lDsp.NUM_LITERAL_CODES; return histo.Alpha;
            default: length = Vp8lDsp.NUM_DISTANCE_CODES; return histo.Distance;
        }
    }

    /// <summary>GetCombinedEntropy.</summary>
    private static ulong GetCombinedEntropy(Vp8lHistogram h1, Vp8lHistogram h2, int index)
    {
        bool isH1Used = h1.IsUsed[index] != 0;
        bool isH2Used = h2.IsUsed[index] != 0;
        bool isTrivial = h1.TrivialSymbol[index] != VP8L_NON_TRIVIAL_SYM && h1.TrivialSymbol[index] == h2.TrivialSymbol[index];
        if (isTrivial || !isH1Used || !isH2Used)
        {
            if (isH1Used) return h1.Costs[index];
            return h2.Costs[index];
        }
        uint[] X = GetPopulationInfo(h1, index, out int length);
        uint[] Y = GetPopulationInfo(h2, index, out length);
        var bitEntropy = new Vp8lBitEntropy();
        var stats = new Vp8lStreaks();
        Vp8lDsp.GetCombinedEntropyUnrefined(X, 0, Y, 0, length, ref bitEntropy, ref stats);
        return BitsEntropyRefine(bitEntropy) + FinalHuffmanCost(stats);
    }

    /// <summary>VP8LHistogramEstimateBits.</summary>
    public static ulong HistogramEstimateBits(Vp8lHistogram h)
    {
        ulong cost = 0;
        for (int i = 0; i < 5; ++i)
        {
            uint[] population = GetPopulationInfo(h, i, out int length);
            cost += PopulationCost(population, length, null, i);
        }
        cost += (ulong)(Vp8lDsp.ExtraCost(h.Literal, Vp8lDsp.NUM_LITERAL_CODES, Vp8lDsp.NUM_LENGTH_CODES) +
                        Vp8lDsp.ExtraCost(h.Distance, 0, Vp8lDsp.NUM_DISTANCE_CODES)) << LOG_2_PRECISION_BITS;
        return cost;
    }

    // ------------------------------------------------------------------ combine / cost-eval

    /// <summary>SaturateAdd.</summary>
    private static void SaturateAdd(ulong a, ref long b)
    {
        if (b < 0 || (long)a <= Vp8lDsp.WEBP_INT64_MAX - b) b += (long)a;
        else b = Vp8lDsp.WEBP_INT64_MAX;
    }

    /// <summary>GetCombinedHistogramEntropy.</summary>
    private static bool GetCombinedHistogramEntropy(Vp8lHistogram a, Vp8lHistogram b, long costThresholdIn, out ulong cost,
                                                    ref Costs5 costs)
    {
        ulong costThreshold = (ulong)costThresholdIn;
        cost = 0;
        if (costThresholdIn <= 0) return false;
        for (int i = 0; i < 5; ++i)
        {
            costs[i] = GetCombinedEntropy(a, b, i);
            cost += costs[i];
            if (cost >= costThreshold) return false;
        }
        return true;
    }

    /// <summary>HistogramAdd.</summary>
    private static void HistogramAdd(Vp8lHistogram h1, Vp8lHistogram h2, Vp8lHistogram hout)
    {
        for (int i = 0; i < 5; ++i)
        {
            uint[] p1 = GetPopulationInfo(h1, i, out int length);
            uint[] p2 = GetPopulationInfo(h2, i, out length);
            uint[] pout = GetPopulationInfo(hout, i, out length);
            if (ReferenceEquals(h2, hout))
            {
                if (h1.IsUsed[i] != 0)
                {
                    if (hout.IsUsed[i] != 0)
                    {
                        for (int k = 0; k < length; ++k) pout[k] += p1[k];
                    }
                    else
                    {
                        Array.Copy(p1, pout, length);
                    }
                }
            }
            else
            {
                if (h1.IsUsed[i] != 0)
                {
                    if (h2.IsUsed[i] != 0)
                    {
                        for (int k = 0; k < length; ++k) pout[k] = p1[k] + p2[k];
                    }
                    else
                    {
                        Array.Copy(p1, pout, length);
                    }
                }
                else if (h2.IsUsed[i] != 0)
                {
                    Array.Copy(p2, pout, length);
                }
                else
                {
                    Array.Clear(pout, 0, length);
                }
            }
        }
        for (int i = 0; i < 5; ++i)
        {
            hout.TrivialSymbol[i] = h1.TrivialSymbol[i] == h2.TrivialSymbol[i] ? h1.TrivialSymbol[i] : VP8L_NON_TRIVIAL_SYM;
            hout.IsUsed[i] = (byte)((h1.IsUsed[i] != 0 || h2.IsUsed[i] != 0) ? 1 : 0);
        }
    }

    /// <summary>UpdateHistogramCost.</summary>
    private static void UpdateHistogramCost(ulong bitCost, in Costs5 costs, Vp8lHistogram h)
    {
        h.BitCost = bitCost;
        h.Costs = costs;
    }

    /// <summary>HistogramAddEval.</summary>
    private static bool HistogramAddEval(Vp8lHistogram a, Vp8lHistogram b, Vp8lHistogram output, long costThreshold)
    {
        ulong sumCost = a.BitCost + b.BitCost;
        var costs = new Costs5();
        SaturateAdd(sumCost, ref costThreshold);
        if (!GetCombinedHistogramEntropy(a, b, costThreshold, out ulong bitCost, ref costs)) return false;
        HistogramAdd(a, b, output);
        UpdateHistogramCost(bitCost, costs, output);
        return true;
    }

    /// <summary>HistogramAddThresh.</summary>
    private static bool HistogramAddThresh(Vp8lHistogram a, Vp8lHistogram b, long costThreshold, out long costOut)
    {
        var costs = new Costs5();
        costOut = 0;
        SaturateAdd(a.BitCost, ref costThreshold);
        if (!GetCombinedHistogramEntropy(a, b, costThreshold, out ulong cost, ref costs)) return false;
        costOut = (long)cost - (long)a.BitCost;
        return true;
    }

    // ------------------------------------------------------------------ entropy bins

    private struct DominantCostRange
    {
        public ulong LiteralMax, LiteralMin, RedMax, RedMin, BlueMax, BlueMin;
    }

    /// <summary>ComputeHistogramCost.</summary>
    private static void ComputeHistogramCost(Vp8lHistogram h)
    {
        for (int i = 0; i < 5; ++i)
        {
            uint[] population = GetPopulationInfo(h, i, out int length);
            h.Costs[i] = PopulationCost(population, length, h, i);
        }
        h.BitCost = h.Costs[LITERAL] + h.Costs[RED] + h.Costs[BLUE] + h.Costs[ALPHA] + h.Costs[DISTANCE];
    }

    /// <summary>GetBinIdForEntropy.</summary>
    private static int GetBinIdForEntropy(ulong min, ulong max, ulong val)
    {
        ulong range = max - min;
        if (range > 0)
        {
            ulong delta = val - min;
            return (int)((NUM_PARTITIONS - 1e-6) * (double)delta / (double)range);
        }
        return 0;
    }

    /// <summary>GetHistoBinIndex.</summary>
    private static int GetHistoBinIndex(Vp8lHistogram h, in DominantCostRange c, bool lowEffort)
    {
        int binId = GetBinIdForEntropy(c.LiteralMin, c.LiteralMax, h.Costs[LITERAL]);
        if (!lowEffort)
        {
            binId = binId * NUM_PARTITIONS + GetBinIdForEntropy(c.RedMin, c.RedMax, h.Costs[RED]);
            binId = binId * NUM_PARTITIONS + GetBinIdForEntropy(c.BlueMin, c.BlueMax, h.Costs[BLUE]);
        }
        return binId;
    }

    /// <summary>HistogramBuild.</summary>
    private static void HistogramBuild(int xsize, int histoBits, Vp8lBackwardRefs backwardRefs, Vp8lHistogramSet imageHisto)
    {
        int x = 0, y = 0;
        int histoXsize = Vp8lDsp.SubSampleSize(xsize, histoBits);
        HistogramSetClear(imageHisto);
        Vp8lHistogram[] histograms = imageHisto.Histograms;
        for (int r = 0; r < backwardRefs.Count; ++r)
        {
            ref PixOrCopy v = ref backwardRefs.Data[r];
            int ix = (y >> histoBits) * histoXsize + (x >> histoBits);
            HistogramAddSinglePixOrCopy(histograms[ix], v, false, 0);
            x += v.Len;
            while (x >= xsize)
            {
                x -= xsize;
                ++y;
            }
        }
    }

    /// <summary>HistogramCopyAndAnalyze. Unused tiles become null in orig_histo.</summary>
    private static void HistogramCopyAndAnalyze(Vp8lHistogramSet origHisto, Vp8lHistogramSet imageHisto)
    {
        Vp8lHistogram?[] origHistograms = origHisto.Histograms!;
        Vp8lHistogram[] histograms = imageHisto.Histograms;
        imageHisto.Size = 0;
        for (int i = 0; i < origHisto.MaxSize; ++i)
        {
            Vp8lHistogram histo = origHistograms[i]!;
            ComputeHistogramCost(histo);
            if (histo.IsUsed[LITERAL] == 0 && histo.IsUsed[RED] == 0 && histo.IsUsed[BLUE] == 0 &&
                histo.IsUsed[ALPHA] == 0 && histo.IsUsed[DISTANCE] == 0)
            {
                origHistograms[i] = null;
            }
            else
            {
                HistogramCopy(histo, histograms[imageHisto.Size]);
                ++imageHisto.Size;
            }
        }
    }

    /// <summary>HistogramAnalyzeEntropyBin.</summary>
    private static void HistogramAnalyzeEntropyBin(Vp8lHistogramSet imageHisto, bool lowEffort)
    {
        Vp8lHistogram[] histograms = imageHisto.Histograms;
        int histoSize = imageHisto.Size;
        var c = new DominantCostRange
        {
            LiteralMax = 0, LiteralMin = Vp8lDsp.WEBP_UINT64_MAX,
            RedMax = 0, RedMin = Vp8lDsp.WEBP_UINT64_MAX,
            BlueMax = 0, BlueMin = Vp8lDsp.WEBP_UINT64_MAX,
        };
        for (int i = 0; i < histoSize; ++i)
        {
            Vp8lHistogram h = histograms[i];
            if (c.LiteralMax < h.Costs[LITERAL]) c.LiteralMax = h.Costs[LITERAL];
            if (c.LiteralMin > h.Costs[LITERAL]) c.LiteralMin = h.Costs[LITERAL];
            if (c.RedMax < h.Costs[RED]) c.RedMax = h.Costs[RED];
            if (c.RedMin > h.Costs[RED]) c.RedMin = h.Costs[RED];
            if (c.BlueMax < h.Costs[BLUE]) c.BlueMax = h.Costs[BLUE];
            if (c.BlueMin > h.Costs[BLUE]) c.BlueMin = h.Costs[BLUE];
        }
        for (int i = 0; i < histoSize; ++i)
        {
            histograms[i].BinId = (ushort)GetHistoBinIndex(histograms[i], c, lowEffort);
        }
    }

    /// <summary>HistogramCombineEntropyBin.</summary>
    private static void HistogramCombineEntropyBin(Vp8lHistogramSet imageHisto, Vp8lHistogram curCombo, int numBins,
                                                   int combineCostFactor, bool lowEffort)
    {
        Vp8lHistogram[] histograms = imageHisto.Histograms;
        short[] binFirst = new short[BIN_SIZE];
        ushort[] binFailures = new ushort[BIN_SIZE];
        for (int i = 0; i < numBins; ++i)
        {
            binFirst[i] = -1;
            binFailures[i] = 0;
        }
        for (int idx = 0; idx < imageHisto.Size;)
        {
            int binId = histograms[idx].BinId;
            int first = binFirst[binId];
            if (first == -1)
            {
                binFirst[binId] = (short)idx;
                ++idx;
            }
            else if (lowEffort)
            {
                HistogramAdd(histograms[idx], histograms[first], histograms[first]);
                HistogramSetRemoveHistogram(imageHisto, idx);
            }
            else
            {
                ulong bitCost = histograms[idx].BitCost;
                long bitCostThresh = -Vp8lDsp.DivRound((long)bitCost * combineCostFactor, 100);
                if (HistogramAddEval(histograms[first], histograms[idx], curCombo, bitCostThresh))
                {
                    const int maxCombineFailures = 32;
                    bool tryCombine = curCombo.TrivialSymbol[RED] != VP8L_NON_TRIVIAL_SYM &&
                                      curCombo.TrivialSymbol[BLUE] != VP8L_NON_TRIVIAL_SYM &&
                                      curCombo.TrivialSymbol[ALPHA] != VP8L_NON_TRIVIAL_SYM;
                    if (!tryCombine)
                    {
                        tryCombine = histograms[idx].TrivialSymbol[RED] == VP8L_NON_TRIVIAL_SYM ||
                                     histograms[idx].TrivialSymbol[BLUE] == VP8L_NON_TRIVIAL_SYM ||
                                     histograms[idx].TrivialSymbol[ALPHA] == VP8L_NON_TRIVIAL_SYM;
                        tryCombine &= histograms[first].TrivialSymbol[RED] == VP8L_NON_TRIVIAL_SYM ||
                                      histograms[first].TrivialSymbol[BLUE] == VP8L_NON_TRIVIAL_SYM ||
                                      histograms[first].TrivialSymbol[ALPHA] == VP8L_NON_TRIVIAL_SYM;
                    }
                    if (tryCombine || binFailures[binId] >= maxCombineFailures)
                    {
                        // HistogramSwap(&cur_combo, &histograms[first]).
                        Vp8lHistogram tmp = curCombo;
                        curCombo = histograms[first];
                        histograms[first] = tmp;
                        HistogramSetRemoveHistogram(imageHisto, idx);
                    }
                    else
                    {
                        ++binFailures[binId];
                        ++idx;
                    }
                }
                else
                {
                    ++idx;
                }
            }
        }
        if (lowEffort)
        {
            for (int idx = 0; idx < imageHisto.Size; ++idx) ComputeHistogramCost(histograms[idx]);
        }
    }

    /// <summary>MyRand (Lehmer, 48271 mod 2^31 - 1).</summary>
    private static uint MyRand(ref uint seed)
    {
        seed = (uint)(((ulong)seed * 48271u) % 2147483647u);
        return seed;
    }

    // ------------------------------------------------------------------ HistoQueue

    private sealed class HistoQueue
    {
        public HistogramPair[] Queue;
        public int Size;
        public int MaxSize;

        public HistoQueue(int maxSize)
        {
            Size = 0;
            MaxSize = maxSize;
            Queue = new HistogramPair[maxSize + 1];
        }
    }

    /// <summary>HistoQueuePopPair.</summary>
    private static void HistoQueuePopPair(HistoQueue q, int p)
    {
        q.Queue[p] = q.Queue[q.Size - 1];
        --q.Size;
    }

    /// <summary>HistoQueueUpdateHead.</summary>
    private static void HistoQueueUpdateHead(HistoQueue q, int p)
    {
        if (q.Queue[p].CostDiff < q.Queue[0].CostDiff)
        {
            HistogramPair tmp = q.Queue[0];
            q.Queue[0] = q.Queue[p];
            q.Queue[p] = tmp;
        }
    }

    /// <summary>HistoQueueFixPair.</summary>
    private static void HistoQueueFixPair(int badId, int goodId, ref HistogramPair pair)
    {
        if (pair.Idx1 == badId) pair.Idx1 = goodId;
        if (pair.Idx2 == badId) pair.Idx2 = goodId;
        if (pair.Idx1 > pair.Idx2)
        {
            int tmp = pair.Idx1;
            pair.Idx1 = pair.Idx2;
            pair.Idx2 = tmp;
        }
    }

    /// <summary>HistoQueueUpdatePair.</summary>
    private static bool HistoQueueUpdatePair(Vp8lHistogram h1, Vp8lHistogram h2, long costThreshold, ref HistogramPair pair)
    {
        long sumCost = (long)(h1.BitCost + h2.BitCost);
        SaturateAdd((ulong)sumCost, ref costThreshold);
        if (!GetCombinedHistogramEntropy(h1, h2, costThreshold, out pair.CostCombo, ref pair.Costs)) return false;
        pair.CostDiff = (long)pair.CostCombo - sumCost;
        return true;
    }

    /// <summary>HistoQueuePush.</summary>
    private static long HistoQueuePush(HistoQueue q, Vp8lHistogram[] histograms, int idx1, int idx2, long threshold)
    {
        if (q.Size == q.MaxSize) return 0;
        if (idx1 > idx2)
        {
            int tmp = idx2;
            idx2 = idx1;
            idx1 = tmp;
        }
        var pair = new HistogramPair { Idx1 = idx1, Idx2 = idx2 };
        Vp8lHistogram h1 = histograms[idx1];
        Vp8lHistogram h2 = histograms[idx2];
        if (!HistoQueueUpdatePair(h1, h2, threshold, ref pair)) return 0;
        q.Queue[q.Size++] = pair;
        HistoQueueUpdateHead(q, q.Size - 1);
        return pair.CostDiff;
    }

    /// <summary>HistogramCombineGreedy.</summary>
    private static void HistogramCombineGreedy(Vp8lHistogramSet imageHisto)
    {
        int imageHistoSize = imageHisto.Size;
        Vp8lHistogram[] histograms = imageHisto.Histograms;
        var q = new HistoQueue(imageHistoSize * imageHistoSize);
        for (int i = 0; i < imageHistoSize; ++i)
        {
            for (int j = i + 1; j < imageHistoSize; ++j) HistoQueuePush(q, histograms, i, j, 0);
        }
        while (q.Size > 0)
        {
            int idx1 = q.Queue[0].Idx1;
            int idx2 = q.Queue[0].Idx2;
            HistogramAdd(histograms[idx2], histograms[idx1], histograms[idx1]);
            UpdateHistogramCost(q.Queue[0].CostCombo, q.Queue[0].Costs, histograms[idx1]);
            HistogramSetRemoveHistogram(imageHisto, idx2);
            for (int i = 0; i < q.Size;)
            {
                ref HistogramPair p = ref q.Queue[i];
                if (p.Idx1 == idx1 || p.Idx2 == idx1 || p.Idx1 == idx2 || p.Idx2 == idx2)
                {
                    HistoQueuePopPair(q, i);
                }
                else
                {
                    HistoQueueFixPair(imageHisto.Size, idx2, ref p);
                    HistoQueueUpdateHead(q, i);
                    ++i;
                }
            }
            for (int i = 0; i < imageHisto.Size; ++i)
            {
                if (i == idx1) continue;
                HistoQueuePush(q, imageHisto.Histograms, idx1, i, 0);
            }
        }
    }

    /// <summary>HistogramCombineStochastic.</summary>
    private static void HistogramCombineStochastic(Vp8lHistogramSet imageHisto, int minClusterSize, out bool doGreedy)
    {
        uint seed = 1;
        int triesWithNoSuccess = 0;
        int outerIters = imageHisto.Size;
        int numTriesNoSuccess = outerIters / 2;
        Vp8lHistogram[] histograms = imageHisto.Histograms;
        const int kHistoQueueSize = 9;

        if (imageHisto.Size < minClusterSize)
        {
            doGreedy = true;
            return;
        }
        var q = new HistoQueue(kHistoQueueSize);

        for (int iter = 0; iter < outerIters && imageHisto.Size >= minClusterSize &&
                           ++triesWithNoSuccess < numTriesNoSuccess; ++iter)
        {
            long bestCost = (q.Size == 0) ? 0 : q.Queue[0].CostDiff;
            int bestIdx1, bestIdx2;
            uint randRange = (uint)((imageHisto.Size - 1) * imageHisto.Size);
            int numTries = imageHisto.Size / 2;

            for (int j = 0; imageHisto.Size >= 2 && j < numTries; ++j)
            {
                uint tmp = MyRand(ref seed) % randRange;
                uint idx1 = tmp / (uint)(imageHisto.Size - 1);
                uint idx2 = tmp % (uint)(imageHisto.Size - 1);
                if (idx2 >= idx1) ++idx2;
                long currCost = HistoQueuePush(q, histograms, (int)idx1, (int)idx2, bestCost);
                if (currCost < 0)
                {
                    bestCost = currCost;
                    if (q.Size == q.MaxSize) break;
                }
            }
            if (q.Size == 0) continue;

            bestIdx1 = q.Queue[0].Idx1;
            bestIdx2 = q.Queue[0].Idx2;
            HistogramAdd(histograms[bestIdx2], histograms[bestIdx1], histograms[bestIdx1]);
            UpdateHistogramCost(q.Queue[0].CostCombo, q.Queue[0].Costs, histograms[bestIdx1]);
            HistogramSetRemoveHistogram(imageHisto, bestIdx2);
            for (int j = 0; j < q.Size;)
            {
                ref HistogramPair p = ref q.Queue[j];
                bool isIdx1Best = p.Idx1 == bestIdx1 || p.Idx1 == bestIdx2;
                bool isIdx2Best = p.Idx2 == bestIdx1 || p.Idx2 == bestIdx2;
                if (isIdx1Best && isIdx2Best)
                {
                    HistoQueuePopPair(q, j);
                    continue;
                }
                if (isIdx1Best || isIdx2Best)
                {
                    HistoQueueFixPair(bestIdx2, bestIdx1, ref p);
                    if (!HistoQueueUpdatePair(histograms[p.Idx1], histograms[p.Idx2], 0, ref p))
                    {
                        HistoQueuePopPair(q, j);
                        continue;
                    }
                }
                HistoQueueFixPair(imageHisto.Size, bestIdx2, ref p);
                HistoQueueUpdateHead(q, j);
                ++j;
            }
            triesWithNoSuccess = 0;
        }
        doGreedy = imageHisto.Size <= minClusterSize;
    }

    /// <summary>HistogramRemap.</summary>
    private static void HistogramRemap(Vp8lHistogramSet input, Vp8lHistogramSet output, uint[] symbols)
    {
        Vp8lHistogram?[] inHisto = input.Histograms!;
        Vp8lHistogram[] outHisto = output.Histograms;
        int inSize = output.MaxSize;
        int outSize = output.Size;
        if (outSize > 1)
        {
            for (int i = 0; i < inSize; ++i)
            {
                int bestOut = 0;
                long bestBits = Vp8lDsp.WEBP_INT64_MAX;
                if (inHisto[i] == null)
                {
                    symbols[i] = symbols[i - 1];
                    continue;
                }
                for (int k = 0; k < outSize; ++k)
                {
                    if (HistogramAddThresh(outHisto[k], inHisto[i]!, bestBits, out long curBits))
                    {
                        bestBits = curBits;
                        bestOut = k;
                    }
                }
                symbols[i] = (uint)bestOut;
            }
        }
        else
        {
            for (int i = 0; i < inSize; ++i) symbols[i] = 0;
        }

        HistogramSetClear(output);
        output.Size = outSize;
        outHisto = output.Histograms;
        for (int i = 0; i < inSize; ++i)
        {
            if (inHisto[i] == null) continue;
            int idx = (int)symbols[i];
            HistogramAdd(inHisto[i]!, outHisto[idx], outHisto[idx]);
        }
    }

    /// <summary>GetCombineCostFactor.</summary>
    private static int GetCombineCostFactor(int histoSize, int quality)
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

    /// <summary>VP8LGetHistoImageSymbols.</summary>
    public static void GetHistoImageSymbols(int xsize, int ysize, Vp8lBackwardRefs refs, int quality, bool lowEffort,
                                            int histogramBits, int cacheBits, Vp8lHistogramSet imageHisto,
                                            Vp8lHistogram tmpHisto, uint[] histogramSymbols)
    {
        int histoXsize = histogramBits != 0 ? Vp8lDsp.SubSampleSize(xsize, histogramBits) : 1;
        int histoYsize = histogramBits != 0 ? Vp8lDsp.SubSampleSize(ysize, histogramBits) : 1;
        int imageHistoRawSize = histoXsize * histoYsize;
        Vp8lHistogramSet origHisto = AllocateHistogramSet(imageHistoRawSize, cacheBits);
        int entropyCombineNumBins = lowEffort ? NUM_PARTITIONS : BIN_SIZE;

        HistogramBuild(xsize, histogramBits, refs, origHisto);
        HistogramCopyAndAnalyze(origHisto, imageHisto);
        bool entropyCombine = (imageHisto.Size > entropyCombineNumBins * 2) && (quality < 100);

        if (entropyCombine)
        {
            int combineCostFactor = GetCombineCostFactor(imageHistoRawSize, quality);
            HistogramAnalyzeEntropyBin(imageHisto, lowEffort);
            HistogramCombineEntropyBin(imageHisto, tmpHisto, entropyCombineNumBins, combineCostFactor, lowEffort);
        }

        if (!lowEffort || !entropyCombine)
        {
            int thresholdSize = (int)(1 + Vp8lDsp.DivRound(quality * quality * quality * (MAX_HISTO_GREEDY - 1), 100 * 100 * 100));
            HistogramCombineStochastic(imageHisto, thresholdSize, out bool doGreedy);
            if (doGreedy) HistogramCombineGreedy(imageHisto);
        }

        HistogramRemap(origHisto, imageHisto, histogramSymbols);
    }
}

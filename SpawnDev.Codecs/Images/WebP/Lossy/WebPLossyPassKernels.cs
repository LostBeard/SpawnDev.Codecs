// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What libwebp does between two passes over the picture (frame_enc.c StatLoop, VP8EncTokenLoop): the final probabilities and
// what they cost, and the size of the recorded tokens (token_enc.c VP8EstimateTokenSize). The host reads the sums, decides on
// the next quality (ComputeNextQ) and starts the next pass (WebPLossySetupKernel.PassKernel).

using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncMeta;
using T = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncTables;

namespace SpawnDev.Codecs.Images.WebP.Lossy;

internal static class WebPLossyPassKernels
{
    /// <summary>What <see cref="PassEndKernel"/> does (a sum of these).</summary>
    public const int SkipProba = 1, TokenProbas = 2, LevelCosts = 4, StartCoding = 8;

    /// <summary>
    /// One thread. <see cref="SkipProba"/>: FinalizeSkipProba. <see cref="TokenProbas"/>: FinalizeTokenProbas. Both add their cost to
    /// meta[CostLo / CostHi]. <see cref="LevelCosts"/>: VP8CalculateLevelCosts if a probability changed. <see cref="StartCoding"/>: the
    /// statistics passes are over and the next launch codes the first macroblock with these probabilities (VP8EncLoop).
    /// </summary>
    public static void PassEndKernel(Index1D _, ArrayView<int> mbRecs, ArrayView<int> state, ArrayView<int> meta, ArrayView<int> t, int what)
    {
        if (meta[M.Error] != 0) return;
        var coeffs = state.SubView(meta[M.StCoeffsOff], WebPLossySetupKernel.ProbaCount);
        var stats = state.SubView(meta[M.StStatsOff], WebPLossySetupKernel.ProbaCount);
        long cost = 0;
        if ((what & SkipProba) != 0) cost += FinalizeSkipProba(mbRecs, meta, t);
        if ((what & TokenProbas) != 0)
        {
            bool changed = false;
            for (int i = 0; i < WebPLossySetupKernel.ProbaCount; ++i)
            {
                bool used = WebPLossyEncodeRowKernel.FinalizeTokenProba(i, coeffs, stats, t);
                int updateProba = t[T.CoeffsUpdateProba + i];
                cost += used ? WebPLossySetupKernel.BitCost(t, 1, updateProba) + 8 * 256 : WebPLossySetupKernel.BitCost(t, 0, updateProba);
                if (coeffs[i] != t[T.CoeffsProba0 + i]) changed = true;
            }
            meta[M.ProbaDirty] = changed ? 1 : 0;
        }
        if (((what & LevelCosts) != 0) & (meta[M.ProbaDirty] != 0))
        {
            WebPLossySetupKernel.CalculateLevelCosts(coeffs, state.SubView(meta[M.StLevelCostOff], WebPLossySetupKernel.LevelCostCount), t);
            meta[M.ProbaDirty] = 0;
        }
        if ((what & StartCoding) != 0)
        {
            WebPLossySetupKernel.ClearSums(meta);
            meta[M.StatsEnd] = 0;
        }
        meta[M.CostLo] = (int)cost;
        meta[M.CostHi] = (int)(cost >> 32);
    }

    /// <summary>FinalizeSkipProba: the skips among the macroblocks the statistics counted, against ALL macroblocks; returns the cost.</summary>
    public static int FinalizeSkipProba(ArrayView<int> mbRecs, ArrayView<int> meta, ArrayView<int> t)
    {
        int total = meta[M.MbW] * meta[M.MbH];
        int sampled = meta[M.StatsEnd];
        int skips = 0;
        for (int k = 0; k < sampled; ++k) skips += mbRecs[k * M.MbStride + M.MbSkip] != 0 ? 1 : 0;
        int proba = (int)((long)(total - skips) * 255 / total);   // CalcSkipProba
        bool use = proba < 250;   // SKIP_PROBA_THRESHOLD
        meta[M.NbSkip] = skips;
        meta[M.SkipProba] = proba;
        meta[M.UseSkipProba] = use ? 1 : 0;
        int size = 256;
        if (use) size += skips * WebPLossySetupKernel.BitCost(t, 1, proba) + (total - skips) * WebPLossySetupKernel.BitCost(t, 0, proba) + 8 * 256;
        return size;
    }

    /// <summary>Tokens a thread of <see cref="TokenCostKernel"/> adds up.</summary>
    public const int CostChunk = 256;

    /// <summary>VP8EstimateTokenSize of <see cref="CostChunk"/> tokens into <paramref name="sums"/>.</summary>
    public static void TokenCostKernel(Index1D c, ArrayView<int> state, ArrayView<int> meta, ArrayView<int> t, ArrayView<int> tokens, ArrayView<int> sums)
    {
        if (meta[M.Error] != 0) return;
        var coeffs = state.SubView(meta[M.StCoeffsOff], WebPLossySetupKernel.ProbaCount);
        int count = meta[M.TokenCount];
        int first = c * CostChunk, size = 0;
        for (int k = 0; k < CostChunk; ++k)
            if (first + k < count)
            {
                int token = tokens[first + k];
                int proba = (token & (1 << 14)) != 0 ? token & 0xff : coeffs[token & 0x3fff];
                size += WebPLossySetupKernel.BitCost(t, (token >> 15) & 1, proba);
            }
        sums[c] = size;
    }

    /// <summary>One thread: the <paramref name="chunks"/> sums added to meta[CostLo / CostHi].</summary>
    public static void TokenCostSumKernel(Index1D _, ArrayView<int> meta, ArrayView<int> sums, int chunks)
    {
        if (meta[M.Error] != 0) return;
        long cost = ((long)meta[M.CostHi] << 32) | (uint)meta[M.CostLo];
        for (int c = 0; c < chunks; ++c) cost += sums[c];
        meta[M.CostLo] = (int)cost;
        meta[M.CostHi] = (int)(cost >> 32);
    }
}

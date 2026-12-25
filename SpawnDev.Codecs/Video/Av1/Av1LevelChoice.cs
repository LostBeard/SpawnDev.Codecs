using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>
/// The levels of a transform block that cost the least: squared error plus the price of the symbols that <see cref="Av1LargeTransformKernels.Coefficients"/> writes for them.
/// Goes once from the highest frequency to the lowest, as the levels are coded, so the levels that decide a level's probabilities are settled when its turn comes. Each coefficient takes
/// the nearest level or the one below, and each that has a level may be the last one: then everything after it is dropped.
/// </summary>
internal static class Av1LevelChoice
{
    /// <summary>The most a level counts in the working memory; one of so much is the nearest to its coefficient.</summary>
    private const int Most = 127;

    /// <summary>
    /// Chooses the levels of the coefficients from <paramref name="from"/> of <paramref name="c"/> on, line by line or (not <paramref name="byRows"/>) column by column, and returns what they cost.
    /// They are left in <paramref name="levels"/> (Av1FrameSequentialEncodeKernel.LevelsLength bytes), from where <see cref="Keep"/> takes them. <paramref name="once"/>: the price of what is
    /// coded once where there is a level (the transform type); <paramref name="skipContext"/>, <paramref name="signContext"/>: the block's contexts; <paramref name="prices"/>: the probabilities
    /// the frame starts from with the price of each (Av1LargeTransformKernels.PricesLength).
    /// </summary>
    internal static long Choose(ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> c, int from, bool byRows, int w, int h, int plane, int type, int once, int skipContext, int signContext,
        int qDc, int qAc, long lambda, int deadZone, ArrayView<byte> levels)
    {
        int across = Av1LargeTransformKernels.Log4(w), down = Av1LargeTransformKernels.Log4(h), size = (across + down + 1) >> 1;
        across = across < 3 ? across : 3; down = down < 3 ? down : 3;   // 64 points: the lower 32 frequencies
        int log2 = down + 2, coded = 1 << log2, area = across + down, all = 16 << area, kind = plane == 0 ? 0 : 1, row = size * 2 + kind, moreRow = (size < 3 ? size : 3) * 2 + kind;
        int shape = Av1LargeTransformKernels.TxOf(w, h), scan = tab[Av1Tables.ScanOffset + shape * 16 + type], offsets = tab[Av1Tables.NzMapCtxOffsetOffset + shape];
        int lines = type == 0 ? 0 : tab[Av1Tables.TxTypeToClass + type], ends = Av1LargeTransformKernels.EndCdf(area) + (kind * 2 + (lines == 0 ? 0 : 1)) * (area + 6);
        const int stride = Av1LargeTransformKernels.LevelsStride;
        for (int k = 0; k < ((4 << across) + 4) * stride; k++) levels[k] = 0;
        // what the coefficients after this one cost: with none of their levels, and with those chosen (end: one past the last that has one, 0: none has)
        long dropped = 0, cost = 0;
        int end = 0, group = area + 5;
        for (int s = all - 1; s >= 0; s--)
        {
            int pos = tab[scan + s], col = pos >> log2, r = pos & (coded - 1), l = col * stride + r, q = pos == 0 ? qDc : qAc;
            int v = c[from + Av1LargeTransformKernels.Place(col, r, w, h, byRows)];
            v = v < 0 ? -v : v;
            int nearest = Av1ForwardQuantizerGpu.LevelOf(v, q, deadZone);
            if (tab[Av1Tables.EobGroupStart + group] > s + 1) group--;
            if (nearest > 0 | end > 0)
            {
                Av1LargeTransformKernels.Around(levels, l, lines, out int near, out int sum);
                int lineOf = lines == 1 ? col : r;
                int inner = lines == 0 & pos == 0 ? 0 : (near < 4 ? near : 4) + tab[lines == 0 ? offsets + pos : Av1Tables.NzMapCtxOffset1d + lineOf];
                int lastOne = s == 0 ? 0 : s <= all / 8 ? 1 : s <= all / 4 ? 2 : 3;
                int zone = pos == 0 ? 0 : (lines == 0 ? r < 2 & col < 2 : lineOf == 0) ? 7 : 14;
                int sign = s == 0 ? Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(c[from] < 0 ? 1 : 0, Av1ContextLayout.DcSignCdf + (kind * 3 + signContext) * 3, 2)) : 512;
                // the nearest level and the one below (where the nearest is not below the coefficient already), with levels after it and as the last
                long among = long.MaxValue, last = long.MaxValue;
                int amongLevel = 0, lastLevel = 0, tries = nearest == 0 ? 1 : nearest <= Most & (long)nearest * q > v ? 4 : 2;
                for (int t = 0; t < tries; t++)
                {
                    bool isLast = (t & 1) != 0;
                    int level = nearest - (t >> 1);
                    if (isLast ? level > 0 : end > 0)
                    {
                        int first = level < 3 ? level : 3, rest = level - 3, price = level == 0 ? 0 : sign;
                        price += Av1SymbolPrice.Of(prices, isLast ? Av1SymbolStreamGpu.NamedEntry(first - 1, Av1ContextLayout.CoeffBaseEobCdf + (row * Av1KeyframeConstantsGpu.SigCoefContextsEob + lastOne) * 4, 3)
                            : Av1SymbolStreamGpu.NamedEntry(first, Av1ContextLayout.CoeffBaseCdf + (row * Av1KeyframeConstantsGpu.SigCoefContexts + inner) * 5, 4));
                        // what the level has over 2: up to four symbols of 0 to 3, all but the last of them 3
                        int full = rest < 0 ? 0 : rest / 3, more = Av1ContextLayout.CoeffBrCdf + (moreRow * Av1KeyframeConstantsGpu.LevelContexts + (isLast ? 0 : sum < 6 ? sum : 6) + zone) * 5;
                        full = full < 4 ? full : 4;
                        for (int k = full > 0 ? 0 : 1; k < (rest >= 0 & full < 4 ? 2 : 1); k++)
                            price += Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(k == 0 ? 3 : rest - full * 3, more, 4)) * (k == 0 ? full : 1);
                        if (level > 14) price += (63 - 2 * IntrinsicMath.BitOperations.LeadingZeroCount((uint)(level - 14))) << 9;
                        long e = v - (long)level * q, sumOf = e * e + (lambda * price >> 9);
                        if (isLast) { if (sumOf < last) { last = sumOf; lastLevel = level; } }
                        else if (sumOf < among) { among = sumOf; amongLevel = level; }
                    }
                }
                if (last != long.MaxValue)
                {
                    // where the levels end: the power of two, then the rest
                    int offsetBits = tab[Av1Tables.EobOffsetBits + group], extra = s + 1 - tab[Av1Tables.EobGroupStart + group], price = offsetBits > 1 ? (offsetBits - 1) << 9 : 0;
                    for (int k = 0; k < (offsetBits > 0 ? 2 : 1); k++)
                        price += Av1SymbolPrice.Of(prices, k == 0 ? Av1SymbolStreamGpu.NamedEntry(group - 1, ends, area + 5)
                            : Av1SymbolStreamGpu.NamedEntry((extra >> (offsetBits - 1)) & 1, Av1ContextLayout.EobExtraCdf + (row * Av1KeyframeConstantsGpu.EobCoefContexts + group - 3) * 3, 2));
                    last += dropped + (lambda * price >> 9);
                }
                int keep = amongLevel;
                if (end == 0 || last < cost + among)
                {
                    for (int k = s + 1; k < end; k++) levels[Av1LargeTransformKernels.LevelAt(tab[scan + k], log2)] = 0;
                    end = s + 1;
                    cost = last;
                    keep = lastLevel;
                }
                else cost += among;
                levels[l] = (byte)(keep < Most ? keep : Most);
            }
            dropped += (long)v * v;
        }
        // no level at all against those
        int skip = Av1ContextLayout.TxbSkipCdf + (size * Av1KeyframeConstantsGpu.TxbSkipContexts + skipContext) * 3, some = once, none = 0;
        for (int k = 0; k < 2; k++)
        {
            int price = Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(k, skip, 2));
            if (k == 0) some += price; else none = price;
        }
        long with = cost + (lambda * some >> 9), without = dropped + (lambda * none >> 9);
        if (end != 0 & with < without) return with;
        for (int k = 0; k < end; k++) levels[Av1LargeTransformKernels.LevelAt(tab[scan + k], log2)] = 0;
        return without;
    }

    /// <summary>Puts the levels that <see cref="Choose"/> has left in <paramref name="levels"/> in place of the coefficients.</summary>
    internal static void Keep(ArrayView<int> c, int from, bool byRows, int w, int h, int qDc, int qAc, int deadZone, ArrayView<byte> levels)
    {
        for (int k = 0; k < w * h; k++)
        {
            int col = k / h, r = k - col * h, at = from + Av1LargeTransformKernels.Place(col, r, w, h, byRows), v = c[at], a = v < 0 ? -v : v;
            int level = col < 32 & r < 32 ? levels[col * Av1LargeTransformKernels.LevelsStride + r] : 0;
            if (level == Most) level = Av1ForwardQuantizerGpu.LevelOf(a, k == 0 ? qDc : qAc, deadZone);
            c[at] = v < 0 ? -level : level;
        }
    }
}

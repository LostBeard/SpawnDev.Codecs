// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Masked compound prediction of the AV1 encoder's blocks of two references: a mask says for every pixel how much it takes of each (in 64ths). COMPOUND_WEDGE: one side of an edge from the one, the
// other side from the other, sixteen edges and which side is which. COMPOUND_DIFFWTD: more of the one everywhere, the more the further the two are apart, or more of the other. Where something moves
// before something else, the last frame has the one and another frame what was hidden behind it; the mean of the two is right for neither, so these are not only blocks that have two references
// already: any block of the last frame may take the second one's vector, which its search has left (OtherVector).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The kernel that chooses masks (see the file header).</summary>
internal static class Av1MaskKernels
{
    /// <summary>
    /// Mode info field of a cell of a block of the last frame, from <see cref="Av1InterEncodeKernels.PairInfoKernel"/> on: the vector its search found in the second reference. The decoder has
    /// the inter-intra mode there, which the encoder never codes.
    /// </summary>
    internal const int OtherVector = Av1Mi.InterIntra;

    /// <summary>In <see cref="Av1Mi.CompType"/>, as the decoder has them.</summary>
    internal const int Wedge = 2, Difference = 3;

    /// <summary>In <see cref="Av1Mi.CompIdx"/>: compound_idx 1 and comp_group_idx 1. Without a mask it is 1 (the mean) or 0 (weighted by distance).</summary>
    internal const int Masked = 3;

    /// <summary>What a block may be: as it is, two by difference, sixteen wedges with both signs.</summary>
    private const int Kinds = 3 + 32;

    /// <summary>
    /// Thread = 8x8 unit, after the vectors and filters are settled; the one a block starts in, of two references or of the last frame alone, compares what every mask leaves of luma with what the
    /// block leaves as it is. A bit is worth <paramref name="bitCost"/> / 512 of difference; the mask's symbols have the prices the frame starts with, and a block that had one reference pays
    /// <paramref name="pairBits"/> for the second. <paramref name="with"/>: the second reference. <paramref name="count"/>: the blocks with a mask, then those of them that had one reference.
    /// With <paramref name="always"/> 1 the block gets the best mask, whatever it leaves as it is.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> src, ArrayView<int> mi, ArrayView<int> count,
        Av1FrameSeqEncodeParams p, int with, int bitCost, int pairBits, int always)
    {
        int cols = p.FrameMiCols >> 1, miRow = i / cols * 2, miCol = (i - i / cols * cols) * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, from = mi[own + Av1Mi.RefFrame];
        bool pair = mi[own + Av1Mi.RefFrame1] > 0;
        if ((!pair & from != Av1InterEncodeKernels.LastFrame) | (pair & mi[own + Av1Mi.RefFrame1] != with) | mi[own + Av1Mi.Origin] != ((miRow << 16) | miCol)) return;
        int bsize = mi[own + Av1Mi.BSize] - 1, mv = mi[own + Av1Mi.Mv0], second = pair ? mi[own + Av1Mi.Mv1] : mi[own + OtherVector], filters = mi[own + Av1Mi.InterpFilter];
        Av1InterEncodeKernels.SizeOf(bsize, out int w4, out int h4);
        int toLeft = -(miCol * 32), toRight = (p.FrameMiCols - w4 - miCol) * 32, toTop = -(miRow * 32), toBottom = (p.FrameMiRows - h4 - miRow) * 32;
        int x = miCol * 4, y = miRow * 4, across = w4 * 4, down = h4 * 4, w = p.Width - x < across ? p.Width - x : across, h = p.Height - y < down ? p.Height - y : down;
        int share = pair ? 8 : 16, otherShare = 16 - share, references = w > 0 ? 2 : 0;   // a runtime bound: one prediction call site
        if (pair & mi[own + Av1Mi.CompIdx] == 0) Av1InterPred.DistWeights(meta, tab, from, with, out share, out otherShare);

        var errors = LocalMemory.Allocate<int>(Kinds * 2);   // then where each wedge's mask is
        for (int k = 0; k < Kinds; k++)
        {
            errors[k] = 0;
            errors[Kinds + k] = k < 3 ? 0 : Av1Tables.WedgeMaskBuf + tab[Av1Tables.WedgeMaskOffset + (bsize * 2 + ((k - 3) & 1)) * 16 + ((k - 3) >> 1)];
        }
        for (int dy = 0; dy < h; dy++)
            for (int dx = 0; dx < w; dx++)
            {
                int first = 0, other = 0, s = src[p.YPlaneOff + (y + dy) * p.Width + x + dx];
                for (int k = 0; k < references; k++)
                {
                    int v = Av1InterPred.PredictTranslation(reference, meta, tab, k == 0 ? from : with, 0, 0, 0, k == 0 ? mv : second, filters, across, down, x, y, dx, dy,
                        toLeft, toRight, toTop, toBottom, true, p.BitDepth);
                    if (k == 0) first = v; else other = v;
                }
                int byDifference = Av1InterPred.DifferenceMask(first, other, p.BitDepth);
                for (int k = 0; k < Kinds; k++)
                {
                    int predicted;
                    if (k == 0) predicted = Av1InterPred.Weighted(first * share + other * otherShare, p.BitDepth);
                    else
                    {
                        int m = byDifference;
                        if (k == 2) m = 64 - byDifference;
                        if (k > 2) m = tab[errors[Kinds + k] + dy * across + dx];
                        predicted = Av1InterPred.Masked(first, other, m, p.BitDepth);
                    }
                    errors[k] += predicted < s ? s - predicted : predicted - s;
                }
            }

        // comp_group_idx (its context counts neighbours with masks, which this pass is only choosing: as if there were none), compound_type, then a wedge's index and sign or which of the two
        int group = Av1ContextLayout.CompGroupIdxCdf, type = Av1ContextLayout.CompoundTypeCdf + bsize * 3, best = 0, least = int.MaxValue;
        for (int k = 0; k < Kinds; k++)
        {
            bool masked = k > 0, wedge = k > 2;
            int price = masked & !pair ? pairBits << 9 : 0;
            if (masked | pair) price += Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(masked ? 1 : 0, group, 2));
            if (masked) price += 512 + Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(wedge ? 0 : 1, type, 2));
            if (wedge) price += Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry((k - 3) >> 1, Av1ContextLayout.WedgeIdxCdf + bsize * 17, 16));
            int cost = (errors[k] << 9) + (int)((long)price * bitCost >> 9);
            if (k == 0 & always != 0) cost = int.MaxValue;
            if (cost < least) { least = cost; best = k; }
        }
        if (best == 0) return;
        int mask = best < 3 ? Difference | (best - 1) << 9 : Wedge | (best - 3) >> 1 << 4 | ((best - 3) & 1) << 8;
        for (int r = 0; r < h4; r++)
            for (int c = 0; c < w4; c++)
            {
                int m = ((miRow + r) * p.FrameMiCols + miCol + c) * Av1Mi.Stride;
                mi[m + Av1Mi.RefFrame1] = with;
                mi[m + Av1Mi.Mv1] = second;
                mi[m + Av1Mi.YMode] = Av1GlobalMotionKernels.PairModeOf(p, mi[m + Av1Mi.RefFrame], with, mv | second);
                mi[m + Av1Mi.CompIdx] = Masked;
                mi[m + Av1Mi.CompType] = mask;
            }
        Atomic.Add(ref count[0], 1);
        if (!pair) Atomic.Add(ref count[1], 1);
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks of 32x16 and more: their own motion. The search finds a vector for each 16x16 position, and four of them that are the same by themselves are rare where a picture moves, although
// one block of 32x32 with any of the four often costs less than the four with their own: one vector, one reference and one filter to say, and one transform. So before Av1LargeTransformKernels weighs
// the blocks of a size, each that could be one takes the motion of one of its quarters (or of its two halves), references, vectors and filter:
//   1. CandidatesKernel (there) says which quarters have a motion of their own that the block could have;
//   2. for each quarter: ProposeKernel makes a grid in which every such block has that quarter's motion, the decoder's own prediction (Av1InterPred.InterPredKernel) predicts from it, and
//      ErrorKernel keeps the quarter whose motion leaves the least squared error;
//   3. the grid and the prediction with those (ProposeKernel once more) are what the block is weighed with. ModePriceKernel: what the block and its quarters say besides their coefficients, with the
//      vector stacks they really have, for a new vector is what such a block has to be worth;
//   4. TakeKernel and TakePredictionKernel: the blocks that were chosen get their motion.
// Blocks beside each other and one above the other lie over each other: the grid and the prediction are there twice (args.Trial).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The passes that give AV1's large inter blocks the motion of one of their quarters (see the file header).</summary>
internal static class Av1LargeMotionKernels
{
    /// <summary>In the mask of a block's motions: its quarters are not alike.</summary>
    internal const int Apart = 16;

    /// <summary>
    /// Which quarters have a motion that a large block could have and no quarter before them has, a bit each, from <paramref name="count"/> quarters: 0 where the block cannot be. Every quarter is one
    /// inter block of half the size, none has its motion from a segment's rule, and nothing beside the block was predicted from the vectors it would lose.
    /// </summary>
    internal static int Motions(ArrayView<int> mi, Av1LargeTransformArgs a, int miRow, int miCol, int width, int height, int count, int segment)
    {
        var p = a.P;
        int motions = 0;
        bool whole = width >= height | p.HalfChroma == 0;   // 4:2:2 has none higher than wide
        for (int k = 0; k < count; k++)
        {
            Av1LargeTransformKernels.Quarter(k, a, width, out int row4, out int col4);
            int m = ((miRow + row4) * p.FrameMiCols + miCol + col4) * Av1Mi.Stride;
            whole &= mi[m + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.SquareBlock(a.Log2 - 1) & mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1SegmentKernels.Rule] == 0
                & (p.SegmentsApart != 1 | mi[m + Av1Mi.Segment] == segment);
            bool own = mi[m + Av1Mi.CompIdx] != Av1MaskKernels.Masked & !Av1GlobalMotionKernels.IsGlobal(mi, m, p);   // a mask and a model are of the block's size
            for (int before = 0; before < k; before++)
            {
                Av1LargeTransformKernels.Quarter(before, a, width, out int otherRow, out int otherCol);
                int o = ((miRow + otherRow) * p.FrameMiCols + miCol + otherCol) * Av1Mi.Stride;
                own &= !(mi[m + Av1Mi.RefFrame] == mi[o + Av1Mi.RefFrame] & mi[m + Av1Mi.RefFrame1] == mi[o + Av1Mi.RefFrame1] & mi[m + Av1Mi.Mv0] == mi[o + Av1Mi.Mv0] & mi[m + Av1Mi.Mv1] == mi[o + Av1Mi.Mv1]
                    & mi[m + Av1Mi.InterpFilter] == mi[o + Av1Mi.InterpFilter] & mi[m + Av1Mi.CompIdx] == mi[o + Av1Mi.CompIdx] & (motions >> before & 1) != 0);
            }
            if (own) motions |= 1 << k;
        }
        whole &= !Av1WarpKernels.Beside(mi, p, miRow, miCol, width >> 2, height >> 2, 1);
        return whole & motions != 0 ? motions | Apart : 0;
    }

    /// <summary>
    /// Thread = mode-info cell, of both grids one after the other with args.Halves: the cell of a candidate that may have the motion of its quarter <paramref name="k"/> (-1: of the one that
    /// <see cref="ErrorKernel"/> kept) gets that quarter's mode info and the size of the block, every other one none, so that nothing is predicted there.
    /// </summary>
    public static void ProposeKernel(Index1D i, ArrayView<int> mi, ArrayView<int> blocks, ArrayView<int> trial, Av1LargeTransformArgs a, int k)
    {
        var p = a.P;
        int cells = p.FrameMiCols * p.FrameMiRows, tall = i >= cells ? 1 : 0, cell = i - tall * cells, row = cell / p.FrameMiCols, col = cell - row * p.FrameMiCols;
        int block = Av1LargeTransformKernels.RecordAt(a, row, col, tall), record = block * Av1LargeTransformKernels.BlockInts, to = i * Av1Mi.Stride;
        trial[to + Av1Mi.RefFrame] = 0;
        if (blocks[record] == 0) return;
        int quarter = k < 0 ? blocks[record + Av1LargeTransformKernels.TakenAt] : k;
        if ((blocks[record + Av1LargeTransformKernels.MotionsAt] >> quarter & 1) == 0) return;
        Av1LargeTransformKernels.SidesOf(block, a, out int width, out int height);
        Av1LargeTransformKernels.Quarter(quarter, a, width, out int row4, out int col4);
        int miRow = row & -(height >> 2), miCol = col & -(width >> 2), from = ((miRow + row4) * p.FrameMiCols + miCol + col4) * Av1Mi.Stride;
        for (int n = 0; n < Av1Mi.Stride; n++) trial[to + n] = mi[from + n];
        trial[to + Av1Mi.BSize] = Av1LargeTransformKernels.SizeOf(a, width, height) + 1;
        trial[to + Av1Mi.Origin] = (miRow << 16) | miCol;
        trial[to + Av1Mi.MotionMode] = 0;
    }

    /// <summary>Thread = block: whether the motion of its quarter <paramref name="k"/> leaves less than those before.</summary>
    public static void ErrorKernel(Index1D i, ArrayView<int> src, ArrayView<int> trial, ArrayView<int> blocks, Av1LargeTransformArgs a, int k)
    {
        var p = a.P;
        int block = Av1LargeTransformKernels.BlockOf(i, a, out int miRow, out int miCol), record = block * Av1LargeTransformKernels.BlockInts, motions = blocks[record + Av1LargeTransformKernels.MotionsAt];
        if (blocks[record] == 0 | (motions >> k & 1) == 0) return;
        bool first = (motions & ((1 << k) - 1)) == 0, only = (motions & 15) == 1 << k;
        long error = 0;
        if (!only)
        {
            Av1LargeTransformKernels.SidesOf(block, a, out int width, out int height);
            int from = Av1LargeTransformKernels.TrialAt(block, a);
            for (int plane = 0; plane < Av1InterEncodeKernels.Planes(p); plane++)
            {
                int w = width >> Av1InterEncodeKernels.SsX(p, plane), h = height >> Av1InterEncodeKernels.SsY(p, plane), at = from + Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride);
                long sum = 0;
                for (int row = 0; row < h; row++)
                {
                    int line = 0;   // at most 64 * 4095^2
                    for (int col = 0; col < w; col++)
                    {
                        int x = col, y = row, off = Av1LargeTransformKernels.Source(src, p, plane, miRow, miCol, ref x, ref y) - trial[at + row * stride + col];
                        line += x != col | y != row ? 0 : off * off;   // past the picture nothing counts
                    }
                    sum += line;
                }
                error += Av1InterEncodeKernels.Weighed(sum, Av1InterEncodeKernels.WeightOf(p, plane));
            }
            error >>= 2 * (p.BitDepth - 8);
        }
        int found = error > int.MaxValue ? int.MaxValue : (int)error;
        if (!first & found >= blocks[record + Av1LargeTransformKernels.ErrorAt]) return;
        blocks[record + Av1LargeTransformKernels.ErrorAt] = found;
        blocks[record + Av1LargeTransformKernels.TakenAt] = k;
    }

    /// <summary>
    /// Thread = a candidate, then each of its quarters: what it says besides its coefficients, to its place in the record. <paramref name="mi"/>: the blocks as they are, <paramref name="trial"/>: the
    /// candidates; <paramref name="ints"/>: Av1InterEncodeKernels.LocInts a thread. The launch starts at thread <paramref name="start"/>.
    /// </summary>
    public static void ModePriceKernel(Index1D i, ArrayView<int> constants, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> trial, ArrayView<int> blocks, ArrayView<int> ints,
        Av1LargeTransformArgs a, int start)
    {
        var p = a.P;
        int threads = a.Halves != 0 ? 3 : 5, thread = start + i, b = thread / threads, part = thread - b * threads - 1;
        int block = Av1LargeTransformKernels.BlockOf(b, a, out int miRow, out int miCol), record = block * Av1LargeTransformKernels.BlockInts, log2 = a.Log2;
        if (blocks[record] == 0) return;
        Av1LargeTransformKernels.SidesOf(block, a, out int width, out int height);
        bool quarter = part >= 0;
        int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, grid = a.Halves != 0 & (block & 2) != 0 ? p.FrameMiCols * p.FrameMiRows * Av1Mi.Stride : 0;
        int from = trial[grid + own + Av1Mi.RefFrame], second = trial[grid + own + Av1Mi.RefFrame1], mv = trial[grid + own + Av1Mi.Mv0], mv1 = trial[grid + own + Av1Mi.Mv1];
        int filters = trial[grid + own + Av1Mi.InterpFilter], index = trial[grid + own + Av1Mi.CompIdx], type = trial[grid + own + Av1Mi.CompType], mode = trial[grid + own + Av1Mi.YMode], motion = 0, skip = 0;
        if (quarter)
        {
            Av1LargeTransformKernels.Quarter(part, a, width, out int row4, out int col4);
            miRow += row4;
            miCol += col4;
            log2--;
            width = height = 8 << log2;
            own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
            from = mi[own + Av1Mi.RefFrame];
            second = mi[own + Av1Mi.RefFrame1];
            mv = mi[own + Av1Mi.Mv0];
            mv1 = mi[own + Av1Mi.Mv1];
            filters = mi[own + Av1Mi.InterpFilter];
            index = mi[own + Av1Mi.CompIdx];
            type = mi[own + Av1Mi.CompType];
            mode = mi[own + Av1Mi.YMode];
            motion = mi[own + Av1Mi.MotionMode];
            skip = mi[own + Av1Mi.Skip];
        }
        int w4 = width >> 2, h4 = height >> 2, bsize = quarter ? Av1InterEncodeKernels.SquareBlock(log2) : Av1LargeTransformKernels.SizeOf(a, width, height);
        var loc = ints.SubView((long)(int)i * Av1InterEncodeKernels.LocInts, Av1InterEncodeKernels.LocInts);
        var tab = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
        bool global = (p.GlobalModels >> from & 1) != 0 & mode == Av1InterEncodeKernels.GlobalMvMode & second <= 0;
        bool highPrecision = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0, warps = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowWarpedMotion] != 0;
        int above = miRow > tile.TileMiRowStart ? own - p.FrameMiCols * Av1Mi.Stride : -1, left = miCol > tile.TileMiColStart ? own - Av1Mi.Stride : -1;

        // the symbols, as Av1AlternativeKernels.CostKernel has them
        int price = 0, filterPrice = 0;
        Av1InterEncodeKernels.References<Av1SymbolPrice>(prices, 0, ref price, constants, mi, loc, above, left, from, second);
        if (!global) Av1InterEncodeKernels.MotionAndMask<Av1SymbolPrice>(prices, 0, ref price, constants, mi, tile, miRow, miCol, above, left, bsize, w4, h4, from, second, warps, motion, index, type);
        if (motion != Av1WarpKernels.Warped & !global) Av1InterEncodeKernels.Filters<Av1SymbolPrice>(prices, 0, ref filterPrice, constants, mi, above, left, from, second, filters);
        int count = Av1InterEncodeKernels.FindStack(constants, mi, loc, miRow, miCol, bsize, w4, h4, Av1MvRef.RefFrameType(from, second), tile, out int modeContext);
        price += Av1InterEncodeKernels.CheapestMode(prices, loc, count, modeContext, second > 0, mv, mv1, highPrecision, a.Motions, filterPrice, false,
            Av1GlobalMotionKernels.VectorOf(constants, p, from, second, bsize, w4, h4, miRow, miCol), global, out _);
        // (half an area's partition is the area's: DivideKernel)
        if (a.Halves == 0) price += Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, miRow, miCol, log2, 0);
        if (part == 0 & a.Halves == 0) price += Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, miRow, miCol, a.Log2, 3);

        int around = (above >= 0 ? mi[above + Av1Mi.Skip] : 0) + (left >= 0 ? mi[left + Av1Mi.Skip] : 0);
        int coded = Av1LargeTransformKernels.BoolPrice(prices, Av1ContextLayout.SkipTxfmCdfs + around * 3, skip);
        if (quarter) blocks[record + Av1LargeTransformKernels.SidesAt + part] = price + coded;
        else
        {
            blocks[record + Av1LargeTransformKernels.CodedAt] = price + coded;
            blocks[record + Av1LargeTransformKernels.SkippedAt] = price + Av1LargeTransformKernels.BoolPrice(prices, Av1ContextLayout.SkipTxfmCdfs + around * 3, 1);
        }
    }

    /// <summary>
    /// Thread = mode-info cell: that of a chosen block gets its motion. Before Av1LargeTransformKernels.PlaceKernel, which says the rest. <paramref name="count"/>: the blocks whose quarters had
    /// more than one motion, of 32x32, 64x64, then of half of these.
    /// </summary>
    public static void TakeKernel(Index1D i, ArrayView<int> mi, ArrayView<int> trial, ArrayView<int> blocks, ArrayView<int> count, Av1LargeTransformArgs a)
    {
        var p = a.P;
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, block = Av1LargeTransformKernels.ChosenAt(blocks, a, row, col), record = block * Av1LargeTransformKernels.BlockInts;
        if (blocks[record] != Av1LargeTransformKernels.Chosen) return;
        int m = i * Av1Mi.Stride, from = m + (a.Halves != 0 & (block & 2) != 0 ? p.FrameMiCols * p.FrameMiRows * Av1Mi.Stride : 0);
        for (int n = 0; n < Av1Mi.Stride; n++) mi[m + n] = trial[from + n];
        if (mi[m + Av1Mi.Origin] == ((row << 16) | col) & (blocks[record + Av1LargeTransformKernels.MotionsAt] & Apart) != 0) Atomic.Add(ref count[a.Halves * 2 + a.Log2 - 2], 1);
    }

    /// <summary>Thread = sample of the launch's blocks: a chosen block's prediction.</summary>
    public static void TakePredictionKernel(Index1D i, ArrayView<int> prediction, ArrayView<int> trial, ArrayView<int> blocks, Av1LargeTransformArgs a)
    {
        int block = Av1LargeTransformKernels.Locate(i, a, out int plane, out _, out _, out _, out int col, out int row);
        if (blocks[block * Av1LargeTransformKernels.BlockInts] != Av1LargeTransformKernels.Chosen) return;
        Av1LargeTransformKernels.PositionOf(block, a, out int miRow, out int miCol);
        int at = Av1InterEncodeKernels.PlaneAt(a.P, plane, miRow, miCol, out int stride) + row * stride + col;
        prediction[at] = trial[Av1LargeTransformKernels.TrialAt(block, a) + at];
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks of 32x8 and more: their own motion. The search finds a vector for each 16x16 position, and four of them that are the same by themselves are rare where a picture moves, although
// one block of 32x32 with any of the four often costs less than the four with their own: one vector, one reference and one filter to say, and one transform. So before Av1LargeTransformKernels weighs
// the blocks of a size, each that could be one takes the motion of a block that is in its place now, references, vectors and filter:
//   1. SlotPriceKernel: what is coded in every 16x16 position now costs what the symbol coder makes of it, from a copy of the grid with its modes chosen, however the position is divided;
//   2. CandidatesKernel (Av1LargeTransformKernels) says which blocks in its place have a motion of their own that the block could have;
//   3. for each of these: ProposeKernel makes a grid in which every such block has that motion, the decoder's own prediction (Av1InterPred.InterPredKernel) predicts from it, ModePriceKernel says what
//      the block has to say then, with the vector stack it really has, and ErrorKernel keeps the motion whose squared error and bits are worth least: one that a neighbour has costs two bits, a
//      new one twelve and more;
//   4. the grid and the prediction with those (ProposeKernel once more) are what the block is weighed with;
//   5. TakeKernel and TakePredictionKernel: the blocks that were chosen get their motion.
// Blocks beside each other and one above the other lie over each other: the grid and the prediction are there twice (args.Trial).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The passes that give AV1's large inter blocks the motion of one of their quarters (see the file header).</summary>
internal static class Av1LargeMotionKernels
{
    /// <summary>In the mask of a block's motions: its quarters are not alike.</summary>
    internal const int Apart = 256;

    /// <summary>The motions a block may have: that of the first cell of each of its quarters (or two halves), then that of their last ones, which is another where a quarter is divided.</summary>
    internal static int Most(Av1LargeTransformArgs a) => a.Halves != 0 ? 4 : 8;

    /// <summary>The cell of a block, from its first one, that has motion number <paramref name="k"/>: of a strip those a quarter of its length apart.</summary>
    private static void CellOf(int k, Av1LargeTransformArgs a, int width, out int row4, out int col4)
    {
        if (a.Halves == 2)
        {
            int along = k * (1 << (a.Log2 - 1));
            bool across = width == 8 << a.Log2;
            row4 = across ? 0 : along;
            col4 = across ? along : 0;
            return;
        }
        int quarters = Most(a) >> 1, last = k >= quarters ? 1 : 0;
        Av1LargeTransformKernels.Quarter(k - last * quarters, a, width, out row4, out col4);
        row4 += last * ((1 << a.Log2) - 1);
        col4 += last * ((1 << a.Log2) - 1);
    }

    /// <summary>
    /// Which motions (<see cref="CellOf"/>) a large block could have that none before them is, a bit each; 0 where the block cannot be. All that would give way to it, for a strip the whole area, is
    /// inter blocks that lie in its place, none has its motion from a segment's rule, and nothing beside that was predicted from the vectors it would lose.
    /// </summary>
    internal static int Motions(ArrayView<int> mi, Av1LargeTransformArgs a, int miRow, int miCol, int width, int height, int segment)
    {
        var p = a.P;
        int motions = 0, area = 2 << a.Log2;
        bool can = width >= height | p.HalfChroma == 0, strip = a.Halves == 2;   // 4:2:2 has none higher than wide
        int top = strip ? miRow & -area : miRow, left = strip ? miCol & -area : miCol, across = strip ? area : width >> 2, down = strip ? area : height >> 2;
        for (int k = 0; k < (across >> 2) * (down >> 2); k++)
        {
            int row = k / (across >> 2), m = ((top + row * 4) * p.FrameMiCols + left + (k - row * (across >> 2)) * 4) * Av1Mi.Stride;
            int fromRow = mi[m + Av1Mi.Origin] >> 16, fromCol = mi[m + Av1Mi.Origin] & 0xFFFF;
            Av1InterEncodeKernels.UnitsOf(mi[m + Av1Mi.BSize] - 1, out int w4, out int h4);
            can &= fromRow >= top & fromCol >= left & fromRow + h4 <= top + down & fromCol + w4 <= left + across & mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1SegmentKernels.Rule] == 0 & (p.SegmentsApart != 1 | mi[m + Av1Mi.Segment] == segment);
        }
        for (int k = 0; k < (can ? Most(a) : 0); k++)
        {
            CellOf(k, a, width, out int row4, out int col4);
            int m = ((miRow + row4) * p.FrameMiCols + miCol + col4) * Av1Mi.Stride;
            bool own = mi[m + Av1Mi.CompIdx] != Av1MaskKernels.Masked & !Av1GlobalMotionKernels.IsGlobal(mi, m, p);   // a mask and a model are of the block's size
            for (int before = 0; before < k; before++)
            {
                CellOf(before, a, width, out int otherRow, out int otherCol);
                int o = ((miRow + otherRow) * p.FrameMiCols + miCol + otherCol) * Av1Mi.Stride;
                own &= !(mi[m + Av1Mi.RefFrame] == mi[o + Av1Mi.RefFrame] & mi[m + Av1Mi.RefFrame1] == mi[o + Av1Mi.RefFrame1] & mi[m + Av1Mi.Mv0] == mi[o + Av1Mi.Mv0] & mi[m + Av1Mi.Mv1] == mi[o + Av1Mi.Mv1]
                    & mi[m + Av1Mi.InterpFilter] == mi[o + Av1Mi.InterpFilter] & mi[m + Av1Mi.CompIdx] == mi[o + Av1Mi.CompIdx] & (motions >> before & 1) != 0);
            }
            if (own) motions |= 1 << k;
        }
        if (motions != 0 && Av1WarpKernels.Beside(mi, p, top, left, across, down, 1)) motions = 0;
        return motions != 0 ? motions | Apart : 0;
    }

    /// <summary>
    /// Thread = mode-info cell: a copy of the grid for the symbol coder. An intra block is not coded yet, and what it will say is not asked: here it has no coefficient, so that nothing of the frame
    /// before is read.
    /// </summary>
    public static void CopyKernel(Index1D i, ArrayView<int> mi, ArrayView<int> to)
    {
        int m = i * Av1Mi.Stride;
        for (int n = 0; n < Av1Mi.Stride; n++) to[m + n] = mi[m + n];
        if (mi[m + Av1Mi.RefFrame] <= 0) to[m + Av1Mi.Skip] = 1;
    }

    /// <summary>Ints of a 16x16 position's price: all but its partitions, then the partitions of the squares of 16, 32 and 64 pixels that start there, down to its own.</summary>
    internal const int PositionInts = 4;

    /// <summary>
    /// Thread = a slot of a wave of the symbol coder (Av1InterEncodeKernels.SymbolizeKernel, then Av1LargeTransformKernels.CoefficientsKernel): what its symbols cost, to its position's place in
    /// <paramref name="positions"/>. So a position costs what it does, however it is divided.
    /// </summary>
    public static void SlotPriceKernel(Index1D t, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> sym, ArrayView<int> positions, Av1FrameSeqEncodeParams p, int waveSlots, int waveStart)
    {
        int g = t / waveSlots, slot = waveStart + (t - g * waveSlots);
        var tile = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        int sbCols = Av1InterEncodeKernels.SbCols(tile), sb = slot >> 4, sbRow = sb / sbCols, miRow = tile.TileMiRowStart + sbRow * 16, miCol = tile.TileMiColStart + (sb - sbRow * sbCols) * 16;
        // (of an area of 32x32 in strips each slot is one of them: to a position in the half of the area that it is in)
        int place = Av1LargePartitionKernels.PlaceOf(mi, p, miRow, miCol, slot & 15, out _, out int kind32), q32 = place >> 2, q16 = place & 3;
        if (kind32 == Av1LargePartitionKernels.Vertical4) q16 = (q16 >> 1) | ((q16 & 1) << 1);
        miRow += (q32 >> 1) * 8 + (q16 >> 1) * 4;
        miCol += (q32 & 1) * 8 + (q16 & 1) * 4;
        if (!((miRow < tile.TileMiRowEnd) & (miCol < tile.TileMiColEnd) & (miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        long slotBase = (long)(int)t * Av1SymbolStreamGpu.SlotIntsOf(p);
        int entries = sym[slotBase], rest = 0, of16 = 0, of32 = 0, of64 = 0;
        bool before = (slot & 15) == 0;   // the superblock's partition, which its restoration units precede: the last frame's
        for (int e = 1; e <= entries; e++)
        {
            int entry = sym[slotBase + e], price = Av1SymbolPrice.Of(prices, entry), cdf = (entry & 0x3FFF) - Av1ContextLayout.PartitionCdf, level = entry < 0 | cdf < 0 | cdf >= 16 * 11 ? 0 : cdf / (4 * 11);
            if (before & level != 0) { rest = 0; before = false; }
            if (level == 0) rest += price;
            if (level == 1) of16 += price;
            if (level == 2) of32 += price;
            if (level == 3) of64 += price;
        }
        int at = ((miRow >> 2) * Av1InterEncodeKernels.Cols16(p) + (miCol >> 2)) * PositionInts;
        positions[at] = rest;
        positions[at + 1] = of16;
        positions[at + 2] = of32;
        positions[at + 3] = of64;
    }

    /// <summary>
    /// What is coded where a block would be: of a square with every partition down from the square's own; of half an area without the partitions of the area and of its quarters, which
    /// <see cref="Partitions"/> are; of a strip nothing, as only the whole area has a price (<see cref="AreaPrice"/>).
    /// </summary>
    private static int PriceOf(ArrayView<int> positions, Av1LargeTransformArgs a, int miRow, int miCol, int width, int height)
    {
        int price = 0, cols = Av1InterEncodeKernels.Cols16(a.P);
        for (int row = 0; row < height >> 4; row++)
            for (int col = 0; col < width >> 4; col++)
                for (int level = 0; level <= a.Log2 - 2 * a.Halves; level++) price += positions[(((miRow >> 2) + row) * cols + (miCol >> 2) + col) * PositionInts + level];
        return price;
    }

    /// <summary>All that is coded in an area, with its partitions.</summary>
    internal static int AreaPrice(ArrayView<int> positions, Av1LargeTransformArgs a, int miRow, int miCol)
    {
        int price = 0, across = 1 << (a.Log2 - 1), cols = Av1InterEncodeKernels.Cols16(a.P);
        for (int k = 0; k < across * across; k++)
            for (int level = 0; level <= a.Log2; level++) price += positions[(((miRow >> 2) + k / across) * cols + (miCol >> 2) + k % across) * PositionInts + level];
        return price;
    }

    /// <summary>The partition of an area and those of its four quarters.</summary>
    internal static int Partitions(ArrayView<int> positions, Av1LargeTransformArgs a, int miRow, int miCol)
    {
        int half = 1 << (a.Log2 - 2), cols = Av1InterEncodeKernels.Cols16(a.P), price = positions[((miRow >> 2) * cols + (miCol >> 2)) * PositionInts + a.Log2];
        for (int k = 0; k < 4; k++) price += positions[(((miRow >> 2) + (k >> 1) * half) * cols + (miCol >> 2) + (k & 1) * half) * PositionInts + a.Log2 - 1];
        return price;
    }

    /// <summary>
    /// Thread = mode-info cell, of both grids one after the other with args.Halves: the cell of a candidate that may have motion <paramref name="k"/> (-1: of the one that
    /// <see cref="ErrorKernel"/> kept) gets that one's mode info and the size of the block, every other one none, so that nothing is predicted there.
    /// </summary>
    public static void ProposeKernel(Index1D i, ArrayView<int> mi, ArrayView<int> blocks, ArrayView<int> trial, Av1LargeTransformArgs a, int k)
    {
        var p = a.P;
        int cells = p.FrameMiCols * p.FrameMiRows, tall = i >= cells ? 1 : 0, cell = i - tall * cells, row = cell / p.FrameMiCols, col = cell - row * p.FrameMiCols;
        int block = Av1LargeTransformKernels.RecordAt(a, row, col, tall), record = block * Av1LargeTransformKernels.BlockInts, to = i * Av1Mi.Stride;
        trial[to + Av1Mi.RefFrame] = 0;
        if (blocks[record] == 0) return;
        int motion = k < 0 ? blocks[record + Av1LargeTransformKernels.TakenAt] : k;
        if ((blocks[record + Av1LargeTransformKernels.MotionsAt] >> motion & 1) == 0) return;
        Av1LargeTransformKernels.SidesOf(block, a, out int width, out int height);
        CellOf(motion, a, width, out int row4, out int col4);
        int miRow = row & -(height >> 2), miCol = col & -(width >> 2), from = ((miRow + row4) * p.FrameMiCols + miCol + col4) * Av1Mi.Stride;
        for (int n = 0; n < Av1Mi.Stride; n++) trial[to + n] = mi[from + n];
        trial[to + Av1Mi.BSize] = Av1LargeTransformKernels.SizeOf(a, width, height) + 1;
        trial[to + Av1Mi.Origin] = (miRow << 16) | miCol;
        trial[to + Av1Mi.MotionMode] = 0;
        trial[to + Av1Mi.Partition] = 0;   // (the quarter's, where it is three blocks)
    }

    /// <summary>Thread = block, after <see cref="ModePriceKernel"/>: whether motion <paramref name="k"/> is better than those before.</summary>
    public static void ErrorKernel(Index1D i, ArrayView<int> tab, ArrayView<int> src, ArrayView<int> trial, ArrayView<int> blocks, Av1LargeTransformArgs a, int k)
    {
        var p = a.P;
        int block = Av1LargeTransformKernels.BlockOf(i, a, out int miRow, out int miCol), record = block * Av1LargeTransformKernels.BlockInts, motions = blocks[record + Av1LargeTransformKernels.MotionsAt];
        if (blocks[record] == 0 | (motions >> k & 1) == 0) return;
        bool first = (motions & ((1 << k) - 1)) == 0, only = (motions & (Apart - 1)) == 1 << k;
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
            error += Av1LargeTransformKernels.Worth(Av1QuantizerSteps.OfBlock(a, tab, blocks[record + Av1LargeTransformKernels.SegmentAt] >> 3).Lambda, blocks[record + Av1LargeTransformKernels.TriedAt]) >> 6;
            error >>= 2 * (p.BitDepth - 8);
        }
        int found = error > int.MaxValue ? int.MaxValue : (int)error;
        if (!first & found >= blocks[record + Av1LargeTransformKernels.ErrorAt]) return;
        blocks[record + Av1LargeTransformKernels.ErrorAt] = found;
        blocks[record + Av1LargeTransformKernels.TakenAt] = k;
        blocks[record + Av1LargeTransformKernels.CodedAt] = blocks[record + Av1LargeTransformKernels.TriedAt];
        blocks[record + Av1LargeTransformKernels.SkippedAt] = blocks[record + Av1LargeTransformKernels.TriedAt + 1];
    }

    /// <summary>
    /// Thread = block, from <paramref name="start"/> on: what a candidate says besides its coefficients with the motion that is tried, and what is coded in its place now, with coefficients
    /// (<see cref="SlotPriceKernel"/>), to its record. <paramref name="mi"/>: the blocks as they are, with their modes, <paramref name="trial"/>: the candidates; <paramref name="ints"/>: Av1InterEncodeKernels.LocInts a thread.
    /// </summary>
    public static void ModePriceKernel(Index1D i, ArrayView<int> constants, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> trial, ArrayView<int> blocks, ArrayView<int> ints,
        ArrayView<int> positions, Av1LargeTransformArgs a, int start)
    {
        var p = a.P;
        int block = Av1LargeTransformKernels.BlockOf(start + i, a, out int miRow, out int miCol), record = block * Av1LargeTransformKernels.BlockInts;
        if (blocks[record] == 0) return;
        Av1LargeTransformKernels.SidesOf(block, a, out int width, out int height);
        int w4 = width >> 2, h4 = height >> 2, bsize = Av1LargeTransformKernels.SizeOf(a, width, height);
        int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, at = own + Av1LargeTransformKernels.TrialInfoAt(block, a);
        if (trial[at + Av1Mi.RefFrame] <= 0) return;   // it does not have this motion
        int from = trial[at + Av1Mi.RefFrame], second = trial[at + Av1Mi.RefFrame1], mv = trial[at + Av1Mi.Mv0], mv1 = trial[at + Av1Mi.Mv1];
        var loc = ints.SubView((long)(int)i * Av1InterEncodeKernels.LocInts, Av1InterEncodeKernels.LocInts);
        var tab = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
        bool global = (p.GlobalModels >> from & 1) != 0 & trial[at + Av1Mi.YMode] == Av1InterEncodeKernels.GlobalMvMode & second <= 0;
        bool highPrecision = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0, warps = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowWarpedMotion] != 0;
        int above = miRow > tile.TileMiRowStart ? own - p.FrameMiCols * Av1Mi.Stride : -1, left = miCol > tile.TileMiColStart ? own - Av1Mi.Stride : -1;

        // the symbols, as Av1AlternativeKernels.CostKernel has them
        int price = 0, filterPrice = 0;
        Av1InterEncodeKernels.References<Av1SymbolPrice>(prices, 0, ref price, constants, mi, loc, above, left, from, second);
        if (!global)
        {
            Av1InterEncodeKernels.MotionAndMask<Av1SymbolPrice>(prices, 0, ref price, constants, mi, tile, miRow, miCol, above, left, bsize, w4, h4, from, second, warps, 0, trial[at + Av1Mi.CompIdx],
                trial[at + Av1Mi.CompType]);
            Av1InterEncodeKernels.Filters<Av1SymbolPrice>(prices, 0, ref filterPrice, constants, mi, above, left, from, second, trial[at + Av1Mi.InterpFilter]);
        }
        int count = Av1InterEncodeKernels.FindStack(constants, mi, loc, miRow, miCol, bsize, w4, h4, Av1MvRef.RefFrameType(from, second), tile, out int modeContext);
        price += Av1InterEncodeKernels.CheapestMode(prices, loc, count, modeContext, second > 0, mv, mv1, highPrecision, a.Motions, filterPrice, false,
            Av1GlobalMotionKernels.VectorOf(constants, p, from, second, bsize, w4, h4, miRow, miCol), global, out _);
        if (a.Halves == 0) price += Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, miRow, miCol, a.Log2, 0);   // (half an area's partition is the area's: DivideKernel)

        int around = (above >= 0 ? mi[above + Av1Mi.Skip] : 0) + (left >= 0 ? mi[left + Av1Mi.Skip] : 0);
        blocks[record + Av1LargeTransformKernels.TriedAt] = price + Av1LargeTransformKernels.BoolPrice(prices, Av1ContextLayout.SkipTxfmCdfs + around * 3, 0);
        blocks[record + Av1LargeTransformKernels.TriedAt + 1] = price + Av1LargeTransformKernels.BoolPrice(prices, Av1ContextLayout.SkipTxfmCdfs + around * 3, 1);
        blocks[record + Av1LargeTransformKernels.SidesAt] = PriceOf(positions, a, miRow, miCol, width, height);
    }

    /// <summary>
    /// Thread = mode-info cell: that of a chosen block gets its motion. Before Av1LargeTransformKernels.PlaceKernel, which says the rest. <paramref name="count"/>: the blocks whose quarters had
    /// more than one motion, of 32x32, 64x64, then of half of these, then of a quarter.
    /// </summary>
    public static void TakeKernel(Index1D i, ArrayView<int> mi, ArrayView<int> trial, ArrayView<int> blocks, ArrayView<int> count, Av1LargeTransformArgs a)
    {
        var p = a.P;
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, block = Av1LargeTransformKernels.ChosenAt(blocks, a, row, col), record = block * Av1LargeTransformKernels.BlockInts;
        if (blocks[record] != Av1LargeTransformKernels.Chosen) return;
        int m = i * Av1Mi.Stride, from = m + Av1LargeTransformKernels.TrialInfoAt(block, a);
        for (int n = 0; n < Av1Mi.Stride; n++)
            if (n != Av1SegmentKernels.OfLast) mi[m + n] = trial[from + n];   // (that is the cell's own)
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

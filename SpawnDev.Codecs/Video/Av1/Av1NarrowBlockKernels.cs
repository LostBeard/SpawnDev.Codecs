// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks that are 4 pixels wide or high: two of 8x4 or 4x8 or four of 4x4 where a block of 8x8 is, four of 16x4 or 4x16 where a position of 16x16 is. A narrow thing that moves on its own
// has a vector of its own this way. Such a block has one reference and says no motion mode (inter_block_mode_info), its transform is as large as it is, and where chroma has fewer samples several share
// a chroma block, which the last of them codes: each luma block's vector predicts its part of it (is_sub8x8_inter).
//
// This is the last choice among the inter blocks: their references, vectors, filters and tools are settled, and only blocks of one reference that neither overlap their neighbours nor are warped,
// nor lie where such a block takes its vectors from, are divided. For every way to divide an area each part looks for its vector around those that are there, by the luma difference and the price of the
// vector; then what all of them leave and cost, planes and symbols, is held against what the area has now. All areas choose from one snapshot of the grid: no order, the same on every backend.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The pass that divides AV1 inter blocks into such of 4 pixels in width or height (see the file header).</summary>
internal static class Av1NarrowBlockKernels
{
    /// <summary>What <see cref="ApplyKernel"/> counts: blocks of 8x4, 4x8, 4x4, 16x4, 4x16.</summary>
    internal const int Kinds = 5;

    /// <summary>What <see cref="ChooseKernel"/> leaves of an area: how it is divided (0: not), then of each part the vector, and the reference with the filters (<see cref="WordOf"/>).</summary>
    internal const int Ints = 1 + PartsInts;

    /// <summary>In args.Modes, beside the most entries of the vector stack: the levels are those that are worth their bits (<see cref="Av1InterEncodeKernels.Trim"/>).</summary>
    internal const int WithTrim = 512;

    /// <summary>
    /// In a thread's transform ints, behind what Av1BlockShapeKernels.PlaneCost uses: the vector stack; for each cell of the area the vector it has in the division that is tried and the cell whose
    /// reference and filters it has; that division's parts, and those of the best one.
    /// </summary>
    private const int LocAt = 768, NowAt = LocAt + Av1InterEncodeKernels.LocInts, FromAt = NowAt + 16, TriedAt = FromAt + 16, BestAt = TriedAt + PartsInts, PartsInts = 8;

    /// <summary>The vectors a part's search begins with, and the steps of the rounds after it, in eighths of a pixel, four bits each: whole pixels twice, halves, quarters and, where the frame has them, eighths.</summary>
    private const int Starts = 6, SearchSteps = 0x12488;

    /// <summary>
    /// Thread = area (raster, from args.Start on) of 8x8 (args.Diagonal 0) or 16x16 pixels (1), of those that lie in the picture; what it chooses goes to <paramref name="chosen"/>
    /// (<see cref="Ints"/> each). args.Modes: the most entries of the stack a mode may choose from, <see cref="WithTrim"/>; args.Lambda: the squared error a bit is worth, in the transform's units; args.SplitBits: what a division has to save, in 1/512 bit.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> reference, ArrayView<int> constants, ArrayView<int> src, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> chosen,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        int size4 = 2 << args.Diagonal, cols = p.FrameMiCols / size4, area = args.Start + i;
        if (area >= cols * (p.FrameMiRows / size4)) return;
        int miRow = area / cols * size4, miCol = (area - area / cols * cols) * size4, first = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, division = 0;
        bool fits = !Av1WarpKernels.Beside(mi, p, miRow, miCol, size4, size4, 1);
        for (int k = 0; k < size4 * size4; k++)
        {
            int m = first + (k / size4 * p.FrameMiCols + k % size4) * Av1Mi.Stride;
            fits &= mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1Mi.RefFrame1] <= 0 & mi[m + Av1Mi.MotionMode] == 0 & mi[m + Av1SegmentKernels.Rule] != Av1SegmentKernels.StandsStill
                & !Av1GlobalMotionKernels.IsGlobal(mi, m, p) & (size4 == 4 | (mi[m + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.Block8x8 & mi[m + Av1Mi.Partition] == 0));   // (the squares of three blocks are never divided)
        }
        var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        if (fits)
        {
            var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
            var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
            var loc = ints.SubView(LocAt, Av1InterEncodeKernels.LocInts);
            var tables = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
            Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
            args = Av1QuantizerSteps.OfBlock(args, tables, mi[first + Av1Mi.QIndex], false);
            bool highPrecision = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0;
            int planes = Av1InterEncodeKernels.Planes(p), searches = Starts + 8 * (highPrecision ? 5 : 4), root = Root(args.Lambda);
            for (int k = 0; k < size4 * size4; k++)
            {
                ints[NowAt + k] = mi[first + (k / size4 * p.FrameMiCols + k % size4) * Av1Mi.Stride + Av1Mi.Mv0];
                ints[FromAt + k] = k;
            }
            long least = long.MaxValue;
            for (int d = 0; d < (size4 == 2 ? 4 : 3); d++)   // 0: as it is
            {
                long cost = Av1LargeTransformKernels.Worth(args.Lambda, PartitionPrice(constants, prices, mi, tile, miRow, miCol, size4, d) + (d == 0 ? 0 : args.SplitBits));
                bool allowed = d != 2 | p.HalfChroma == 0;   // (4:2:2 has no blocks higher than wide)
                Shape(d, size4, out int w4, out int h4);
                int parts = size4 * size4 / (w4 * h4), across = size4 / w4;
                for (int part = 0; part < parts; part++)
                {
                    int r4 = part / across * h4, c4 = part % across * w4, row = miRow + r4, col = miCol + c4, cell = first + (r4 * p.FrameMiCols + c4) * Av1Mi.Stride, blockW = w4, blockH = h4;
                    bool codes = allowed & cost < least;   // (nothing is added up any more once it costs more than another)
                    if (d == 0)
                    {
                        codes = mi[cell + Av1Mi.Origin] == ((row << 16) | col);
                        Av1InterEncodeKernels.UnitsOf(mi[cell + Av1Mi.BSize] - 1, out blockW, out blockH);
                    }
                    if (codes)
                    {
                        int at = r4 * size4 + c4, name = mi[cell + Av1Mi.RefFrame], had = mi[cell + Av1Mi.Mv0], filters = mi[cell + Av1Mi.InterpFilter], bsize = Av1InterEncodeKernels.BlockOf(blockW, blockH);
                        int above = row > tile.TileMiRowStart ? cell - p.FrameMiCols * Av1Mi.Stride : -1, left = col > tile.TileMiColStart ? cell - Av1Mi.Stride : -1;
                        bool narrow = blockW == 1 | blockH == 1;
                        // what every block says, besides its skip flag and its mode; a filter's price is GLOBALMV's too where the block is narrow
                        int price = Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.IntraInterCdf + Av1ParseKernels.IntraInterCtx(mi, above, left) * 3, 2)), filterPrice = 0;
                        Av1InterEncodeKernels.References<Av1SymbolPrice>(prices, 0, ref price, constants, mi, loc, above, left, name, Av1InterEncodeKernels.NoneFrame, !narrow);
                        Av1InterEncodeKernels.Filters<Av1SymbolPrice>(prices, 0, ref filterPrice, constants, mi, above, left, name, Av1InterEncodeKernels.NoneFrame, filters);
                        if (narrow) price += filterPrice;
                        int count = Av1InterEncodeKernels.FindStack(constants, mi, loc, row, col, bsize, blockW, blockH, Av1MvRef.RefFrameType(name, Av1InterEncodeKernels.NoneFrame), tile, out int modeContext);
                        int best = had, centre = had, global = Av1GlobalMotionKernels.VectorOf(constants, p, name, Av1InterEncodeKernels.NoneFrame, bsize, blockW, blockH, row, col);
                        long nearest = long.MaxValue;
                        Av1BlockShapeKernels.StartCost(prices, args.Lambda, out long coded, out long empty);
                        // the search, for a part; then the planes with the vector it found, or that the block has
                        for (int step = d == 0 ? searches : 0; step < searches + planes; step++)
                        {
                            bool looks = step < searches, tries = true;
                            int plane = looks ? 0 : step - searches, vector = best;
                            if (looks)
                            {
                                if (step < Starts)
                                {
                                    // the vector that is there, the stack's nearest ones, that of the part before this one, none
                                    int before = r4 > 0 ? at - size4 : c4 > 0 ? at - 1 : at;
                                    vector = step == 0 ? had : step == 1 ? Av1Mv.Lower(loc[Av1MvRef.SCompList], highPrecision, false) : step == 2 ? Av1Mv.Lower(loc[Av1MvRef.SCompList + 1], highPrecision, false)
                                        : step == 3 ? count > 2 ? loc[Av1MvRef.SThis + 2] : best : step == 4 ? part > 0 ? ints[NowAt + before] : best : 0;
                                }
                                else
                                {
                                    // the eight around the best one so far
                                    int k = step - Starts, j = k & 7, distance = (SearchSteps >> ((k >> 3) * 4)) & 15;
                                    if (j == 0) centre = best;
                                    if (j > 3) j++;
                                    vector = Av1Mv.Make(Av1Mv.Row(centre) + (j / 3 - 1) * distance, Av1Mv.Col(centre) + (j % 3 - 1) * distance);
                                }
                                tries = step == 0 | vector != best;
                                ints[NowAt + at] = vector;
                                ints[FromAt + at] = at;
                            }
                            else
                            {
                                tries = plane == 0 | Av1InterEncodeKernels.HasChroma(p, bsize, row, col);
                                for (int k = 0; k < (d > 0 & plane == 0 ? w4 * h4 : 0); k++)
                                {
                                    ints[NowAt + at + k / w4 * size4 + k % w4] = best;
                                    ints[FromAt + at + k / w4 * size4 + k % w4] = at;
                                }
                            }
                            long worth = 0;
                            if (tries & (looks | plane == 0))
                            {
                                int mode = Av1InterEncodeKernels.CheapestMode(prices, loc, count, modeContext, false, vector, 0, highPrecision, args.Modes & (WithTrim - 1), narrow ? 0 : filterPrice, false, global,
                                    false, out _);
                                if (looks)
                                {
                                    worth = (long)mode * root;
                                    tries = worth < nearest;
                                }
                                else price += mode;
                            }
                            if (tries)
                            {
                                int difference = Residual(reference, constants, tables, src, mi, ints, shorts, p, miRow, miCol, size4, r4, c4, blockW, blockH, plane, out int w, out int h);
                                if (looks)
                                {
                                    worth += (long)difference << 12;
                                    if (worth < nearest)
                                    {
                                        nearest = worth;
                                        best = vector;
                                    }
                                }
                                else Av1BlockShapeKernels.PlaneCost(tables, prices, ints, shorts, scratch, args, (args.Modes & WithTrim) != 0, plane, w, h, ref coded, ref empty);
                            }
                        }
                        cost += Av1LargeTransformKernels.Worth(args.Lambda, price) + (coded < empty ? coded : empty);
                        if (d > 0)
                        {
                            ints[TriedAt + part * 2] = best;
                            ints[TriedAt + part * 2 + 1] = WordOf(name, filters);
                        }
                    }
                }
                if (allowed & cost < least)
                {
                    least = cost;
                    division = d;
                    for (int k = 0; k < PartsInts; k++) ints[BestAt + k] = d > 0 & k < parts * 2 ? ints[TriedAt + k] : 0;
                }
            }
        }
        chosen[area * Ints] = division;
        for (int k = 0; k < (division == 0 ? 0 : PartsInts); k++) chosen[area * Ints + 1 + k] = ints[BestAt + k];
    }

    /// <summary>The size of the parts of an area of <paramref name="size4"/> cells a side in 4x4 units: 1: they are as wide as it and 4 pixels high, 2: as high and 4 wide, else 4x4.</summary>
    private static void Shape(int division, int size4, out int w4, out int h4)
    {
        w4 = division == 1 ? size4 : 1;
        h4 = division == 2 ? size4 : 1;
    }

    /// <summary>A reference's name and a block's two filters in one int.</summary>
    private static int WordOf(int name, int filters) => name | (filters & 15) << 4 | (filters >> 16) << 8;

    /// <summary>The square root of a number, without its fraction.</summary>
    private static int Root(int value)
    {
        int root = 0;
        for (int bit = 1 << 15; bit > 0; bit >>= 1)
        {
            long next = root + bit;
            if (next * next <= value) root += bit;
        }
        return root;
    }

    /// <summary>What an area's partition costs, 512 a bit; that of 16x16 as it is with those of its four 8x8 units, if it has them.</summary>
    private static int PartitionPrice(ArrayView<int> constants, ArrayView<int> prices, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int size4, int division)
    {
        int log2 = size4 >> 2, price = 0, units = 0;
        for (int k = 0; k <= units; k++)
        {
            int r4 = k > 2 ? 2 : 0, c4 = k > 0 ? ((k - 1) & 1) * 2 : 0, bsize = mi[((miRow + r4) * tile.FrameMiCols + miCol + c4) * Av1Mi.Stride + Av1Mi.BSize] - 1, symbol = division, level = k == 0 ? log2 : 0;
            if (k > 0) symbol = bsize == Av1InterEncodeKernels.Block8x4 ? 1 : bsize == Av1InterEncodeKernels.Block4x8 ? 2 : bsize == Av1InterEncodeKernels.Block4x4 ? 3 : 0;
            else if (size4 == 4)
            {
                if (division > 0) symbol = 7 + division;   // PARTITION_HORZ_4, _VERT_4
                else
                {
                    symbol = bsize == Av1InterEncodeKernels.Block16x16 ? 0 : bsize == Av1InterEncodeKernels.Block16x8 ? 1 : bsize == Av1InterEncodeKernels.Block8x16 ? 2 : 3;
                    int threes = mi[(miRow * tile.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.Partition];
                    if (threes != 0) symbol = threes;
                    else if (symbol == 3) units = 4;
                }
            }
            int context = Av1InterEncodeKernels.PartitionContext(constants, Av1InterEncodeKernels.TabAt + Av1Tables.PartitionContextLookup, mi, tile, miRow + r4, miCol + c4, level);
            price += Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(symbol, Av1ContextLayout.PartitionCdf + context * 11, level == 0 ? 4 : 10));
        }
        return price;
    }

    /// <summary>
    /// What the prediction of a plane of the block at (<paramref name="r4"/>, <paramref name="c4"/>) of the area leaves over, row by row to <paramref name="shorts"/>, and the sum of the differences;
    /// <paramref name="w"/> x <paramref name="h"/>: its size there. The vectors, references and filters are those of the thread's <see cref="NowAt"/>: a chroma block that several luma blocks share is
    /// predicted in parts (the decoder's Av1InterPred.InterPredKernel). Past the picture as Av1InterEncodeKernels.Residual has it.
    /// </summary>
    private static int Residual(ArrayView<int> reference, ArrayView<int> constants, ArrayView<int> tables, ArrayView<int> src, ArrayView<int> mi, ArrayView<int> ints, ArrayView<short> shorts,
        Av1FrameSeqEncodeParams p, int miRow, int miCol, int size4, int r4, int c4, int w4, int h4, int plane, out int w, out int h)
    {
        int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), sharesX = w4 == 1 ? ssx : 0, sharesY = h4 == 1 ? ssy : 0;
        int fromRow = r4 - sharesY, fromCol = c4 - sharesX, partW = w4 * 4 >> ssx, partH = h4 * 4 >> ssy, x = (miCol + fromCol) * 4 >> ssx, y = (miRow + fromRow) * 4 >> ssy, sum = 0;
        w = partW << sharesX;
        h = partH << sharesY;
        int toLeft = -((miCol + c4) * 32), toRight = (p.FrameMiCols - w4 - miCol - c4) * 32, toTop = -((miRow + r4) * 32), toBottom = (p.FrameMiRows - h4 - miRow - r4) * 32;
        int srcW = plane == 0 ? p.Width : p.ChromaWidth, srcH = plane == 0 ? p.Height : p.ChromaHeight, srcAt = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
        for (int r = 0; r < h; r++)
        {
            int row = y + r < srcH ? r : srcH - 1 - y;
            for (int c = 0; c < w; c++)
            {
                int col = x + c < srcW ? c : srcW - 1 - x, left = 0;
                if (row >= 0 & col >= 0)
                {
                    int down = row / partH, across = col / partW, cell = (fromRow + down) * size4 + fromCol + across, from = ints[FromAt + cell];
                    int m = ((miRow + from / size4) * p.FrameMiCols + miCol + from % size4) * Av1Mi.Stride;
                    left = src[srcAt + (y + row) * srcW + x + col] - Av1InterPred.PredictTranslation(reference, constants, tables, mi[m + Av1Mi.RefFrame], plane, ssx, ssy, ints[NowAt + cell],
                        mi[m + Av1Mi.InterpFilter], partW, partH, x + across * partW, y + down * partH, col - across * partW, row - down * partH, toLeft, toRight, toTop, toBottom, false, p.BitDepth);
                }
                shorts[r * w + c] = (short)left;
                sum += left < 0 ? -left : left;
            }
        }
        return sum;
    }

    /// <summary>
    /// One thread per mode-info cell, after <see cref="ChooseKernel"/> for the areas of 8 &lt;&lt; <paramref name="log2"/> pixels: those of a divided area become the parts' that
    /// <paramref name="chosen"/> has. <paramref name="count"/>: the blocks of each kind (<see cref="Kinds"/>).
    /// </summary>
    public static void ApplyKernel(Index1D i, ArrayView<int> mi, ArrayView<int> chosen, ArrayView<int> count, Av1FrameSeqEncodeParams p, int log2)
    {
        int size4 = 2 << log2, cols = p.FrameMiCols / size4, row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, areaRow = row / size4, areaCol = col / size4;
        if (areaRow >= p.FrameMiRows / size4 | areaCol >= cols) return;
        int at = (areaRow * cols + areaCol) * Ints, division = chosen[at];
        if (division == 0) return;
        Shape(division, size4, out int w4, out int h4);
        int part = (row & (size4 - 1)) / h4 * (size4 / w4) + (col & (size4 - 1)) / w4, vector = chosen[at + 1 + part * 2], word = chosen[at + 2 + part * 2];
        int m = i * Av1Mi.Stride, tx = Av1LargeTransformKernels.TxOf(w4 * 4, h4 * 4), originRow = row & -h4, originCol = col & -w4;
        mi[m + Av1Mi.BSize] = Av1InterEncodeKernels.BlockOf(w4, h4) + 1;
        mi[m + Av1Mi.Partition] = 0;
        mi[m + Av1Mi.Origin] = (originRow << 16) | originCol;
        mi[m + Av1Mi.RefFrame] = word & 15;
        mi[m + Av1Mi.InterpFilter] = (word >> 4) & 15 | (word >> 8) << 16;
        mi[m + Av1Mi.Mv0] = vector;
        mi[m + Av1Mi.YMode] = Av1GlobalMotionKernels.ModeOf(p, word & 15, vector);
        mi[m + Av1Mi.TxSize] = tx;
        mi[m + Av1Mi.InterTxSize] = tx;
        if (row == originRow & col == originCol) Atomic.Add(ref count[log2 == 0 ? division - 1 : 2 + division], 1);
    }
}

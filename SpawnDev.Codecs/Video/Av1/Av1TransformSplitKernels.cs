// Luma transforms smaller than their inter block (TX_MODE_SELECT, read_tx_size_vartx): a block of 8x8 to 16x16 has one as large as itself, or its 8x8 units have one of 8x8 or four of
// 4x4 each. What the prediction leaves over is often in one corner of a block: a transform of its own there costs less than one that spreads it over the whole block, and the block still
// says its vector once. Chroma always has the largest transform.
//
// The mode info has the size at every 4x4 unit (Av1Mi.InterTxSize and TxSize), so all that depends on the neighbours' sizes is a function of it. The levels of the parts lie one after another
// in the place of the block's own, in the order they are coded: 16 for each 4x4 unit, unit by unit of 8x8.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

internal static class Av1TransformSplitKernels
{
    /// <summary>args.Modes of <see cref="ChooseKernel"/>: the levels are those that are worth their bits (<see cref="Av1InterEncodeKernels.Trim"/>).</summary>
    internal const int WithTrim = 1;

    /// <summary>
    /// What <see cref="SkipKernel"/> counts: of inter blocks the 8x8 units of larger ones with a transform of their own, and units with four; intra blocks with transforms of half and of a quarter
    /// of their size.
    /// </summary>
    internal const int Counts = 4;

    /// <summary>In a thread's transform ints: the coefficients before the quantizer, then the entropy contexts of the block's sixteen 4x4 units.</summary>
    private const int KeptAt = 2 * 256, CellsAt = KeptAt + 256;

    private const int Tx8x8 = 1, Edge = 64;   // the context past a tile's edge: as beside the largest transform

    /// <summary>
    /// Thread = 8x8 unit, from args.Start on (<see cref="Av1DropKernels.Locate"/>): the transform sizes of the inter block that starts there, by what each leaves of the residual and by its symbols'
    /// price, args.Lambda squared error (transform units) a bit. After the transform types' choice, which stays with a block in one transform; smaller ones have the DCT.
    /// A part whose levels are not worth their bits is marked (Av1Mi.TxSkip) and gets none.
    /// </summary>
    /// <remarks>
    /// The neighbours choose at the same time: the prices are those beside transforms as large as the block and without levels, but inside of the block those of the parts as they are.
    /// </remarks>
    public static void ChooseKernel(Index1D i, ArrayView<int> src, ArrayView<int> prediction, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> ints,
        ArrayView<short> shorts, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        if (!Av1DropKernels.Locate(mi, p, args.Start + i, out int miRow, out int miCol, out int w4, out int h4) || w4 == 1 | h4 == 1) return;   // (narrow blocks keep one transform)
        var work = ints.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        var residual = shorts.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        int first = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, bsize = mi[first + Av1Mi.BSize] - 1, largest = Av1LargeTransformKernels.TxOf(w4 * 4, h4 * 4);
        args = Av1QuantizerSteps.OfBlock(args, tab, mi[first + Av1Mi.QIndex], false);
        int across = w4 >> 1, units = across * (h4 >> 1), ownType = p.AllTypes != 0 ? mi[first + Av1Mi.TxType] : 0;
        long whole = Av1LargeTransformKernels.Worth(args.Lambda, SplitPrice(tab, prices, bsize, largest, 0)), parts = Av1LargeTransformKernels.Worth(args.Lambda, SplitPrice(tab, prices, bsize, largest, 1));
        long one = 0, four = 0;   // the unit's, in one transform and in four
        int oneContext = 0, empty = 0, choice = 0;   // five bits a unit: its 4x4 units without levels, then whether it has four transforms
        for (int trial = 0; trial <= 5 * units; trial++)
        {
            bool own = trial == 0;
            int unit = own ? 0 : (trial - 1) / 5, quarter = own ? 0 : trial - 1 - unit * 5;   // 0: the unit's 8x8, 1 to 4: its 4x4s
            Part(unit * 4 + (quarter > 0 ? quarter - 1 : 0), w4, out int r4, out int c4);
            int w = own ? w4 * 4 : quarter == 0 ? 8 : 4, h = own ? h4 * 4 : quarter == 0 ? 8 : 4, n = w * h;
            if (own | quarter > 0 | units > 1)   // (an 8x8 block's own transform is the unit's)
            {
                int type = own ? ownType : 0;
                Av1InterEncodeKernels.Residual(src, prediction, residual, miRow + r4, miCol + c4, 0, w, h, p, out _);
                Av1ForwardTypedGpu.Forward2d(residual, work, 0, n, 2 * n, w, h, type == 0 ? 0 : tab[Av1Tables.VtxTab + type], type == 0 ? 0 : tab[Av1Tables.HtxTab + type]);
                Av1InterEncodeKernels.ThroughMatrix(work, tab, Av1InterEncodeKernels.MatrixOf(args.P, tab, 0, w, h, type), w, h);
                for (int c = 0; c < n; c++) work[KeptAt + c] = work[c];
                if ((args.Modes & WithTrim) != 0) Av1InterEncodeKernels.QuantizeTrimmed(work, w, h, args.QDc, args.QAc, args.Lambda, args.DeadZone, 0);
                else Av1ForwardQuantizerGpu.QuantizeBlockDeadZone(work, 0, n, args.QDc, args.QAc, args.DeadZone);
                long left = 0, energy = 0;
                for (int c = 0; c < n; c++)
                {
                    long v = work[KeptAt + c], e = v - (long)work[c] * (c == 0 ? args.QDc : args.QAc);
                    energy += v * v;
                    left += e * e;
                }
                int above = 0, beside = 0;   // the contexts around it, in the block
                if (!own & r4 > 0)
                    for (int c = 0; c < w >> 2; c++) above |= work[CellsAt + (r4 - 1) * 4 + c4 + c];
                if (!own & c4 > 0)
                    for (int r = 0; r < h >> 2; r++) beside |= work[CellsAt + (r4 + r) * 4 + c4 - 1];
                int context = own ? 0 : SkipContext(above, beside), price = 0;
                Av1LargeTransformKernels.Coefficients<Av1SymbolPrice>(tab, work, 0, true, prices, 0, ref price, 0, scratch, w, h, 0, context, 0,
                    Av1LargeTransformKernels.TypeEntry(tab, p.AllTypes != 0, true, (w < h ? w : h) >> 3, type, 0), type);
                long with = left + Av1LargeTransformKernels.Worth(args.Lambda, price), without = energy + Av1LargeTransformKernels.Worth(args.Lambda, Av1SymbolPrice.Of(prices,
                    Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.TxbSkipCdf + (Av1LargeTransformKernels.SizeContext(w, h) * Av1KeyframeConstantsGpu.TxbSkipContexts + context) * 3, 2)));
                bool none = without <= with;
                long cost = none ? without : with;
                int value = none ? 0 : Av1CoefEncoderGpu.ContextOf(work, 0, n);
                if (own) whole += cost;
                else if (quarter == 0)
                {
                    one = cost + Av1LargeTransformKernels.Worth(args.Lambda, SplitPrice(tab, prices, bsize, Tx8x8, 0));
                    oneContext = value;
                }
                else
                {
                    four += cost;
                    work[CellsAt + r4 * 4 + c4] = value;
                    if (none) empty |= 1 << (quarter - 1);
                }
            }
            if (quarter == 4)
            {
                if (units > 1) four += Av1LargeTransformKernels.Worth(args.Lambda, SplitPrice(tab, prices, bsize, Tx8x8, 1));   // (4x4 is all that an 8x8 block's parts can be)
                bool small = units == 1 | four < one;
                parts += small ? four : one;
                choice |= (small ? 16 | empty : oneContext == 0 ? 15 : 0) << (unit * 5);
                if (!small)
                    for (int k = 0; k < 4; k++) work[CellsAt + (r4 - 1 + (k >> 1)) * 4 + c4 - 1 + (k & 1)] = oneContext;   // (the last of its 4x4 units is at r4, c4)
                four = 0;
                empty = 0;
            }
        }
        if (parts >= whole) return;
        mi[first + Av1Mi.TxType] = 0;
        for (int part = 0; part < w4 * h4; part++)
        {
            Part(part, w4, out int r4, out int c4);
            int bits = choice >> ((part >> 2) * 5), cell = first + (r4 * p.FrameMiCols + c4) * Av1Mi.Stride, tx = (bits & 16) != 0 ? 0 : Tx8x8;
            mi[cell + Av1Mi.TxSize] = tx;
            mi[cell + Av1Mi.InterTxSize] = tx;
            mi[cell + Av1Mi.TxSkip] = (bits >> (part & 3)) & 1;
        }
    }

    /// <summary>What it costs to say that a transform of a block is split (<paramref name="split"/> 1) or not, beside transforms at least as large.</summary>
    private static int SplitPrice(ArrayView<int> tab, ArrayView<int> prices, int bsize, int tx, int split)
        => Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(split, Av1ContextLayout.TxfmPartitionCdf + Av1ParseKernels.TxfmPartitionCtx(tab, Edge, Edge, bsize, tx) * 3, 2));

    /// <summary>The place in a block of <paramref name="w4"/> 4x4 units across of the one that is coded as number <paramref name="part"/>: 8x8 units in raster order, and so in each.</summary>
    private static void Part(int part, int w4, out int r4, out int c4)
    {
        int unit = part >> 2, across = (w4 + 1) >> 1, down = unit / across;
        r4 = down * 2 + ((part >> 1) & 1);
        c4 = (unit - down * across) * 2 + (part & 1);
    }

    /// <summary>
    /// Whether a luma transform starts at a block's 4x4 unit whose mode info says the size <paramref name="tx"/>; <paramref name="w"/>, <paramref name="h"/>: the block's size, then the transform's.
    /// </summary>
    private static bool Starts(int tx, int r4, int c4, ref int w, ref int h)
    {
        if (tx <= Tx8x8) w = h = 4 << tx;
        return (((r4 * 4) & (h - 1)) | ((c4 * 4) & (w - 1))) == 0;
    }

    /// <summary>The txb_skip context of a luma transform that is smaller than its block (get_txb_ctx), from the contexts around it, those of a side joined by OR.</summary>
    internal static int SkipContext(int above, int left)
    {
        above &= Av1TxbCommonGpu.CoeffContextMask;
        left &= Av1TxbCommonGpu.CoeffContextMask;
        int most = above > left ? above : left, least = above > left ? left : above;
        return most == 0 ? 1 : least == 0 ? most > 3 ? 3 : 2 : most <= 3 ? 4 : least <= 3 ? 5 : 6;
    }

    /// <summary>The same for the transform of <paramref name="across"/> x <paramref name="down"/> 4x4 units at (<paramref name="miRow"/>, <paramref name="miCol"/>) of the tile.</summary>
    internal static int SkipContext(ArrayView<int> coefs, Av1FrameSeqEncodeParams tile, int sbCols, int miRow, int miCol, int across, int down)
    {
        int above = 0, left = 0;
        if (miRow > tile.TileMiRowStart)
            for (int k = 0; k < across; k++) above |= Av1FrameSequentialEncodeKernel.BlockContextAt(coefs, tile, sbCols, 0, miRow - 1, miCol + k);
        if (miCol > tile.TileMiColStart)
            for (int k = 0; k < down; k++) left |= Av1FrameSequentialEncodeKernel.BlockContextAt(coefs, tile, sbCols, 0, miRow + k, miCol - 1);
        return SkipContext(above, left);
    }

    /// <summary>
    /// An inter block's luma symbols, transform by transform (decode_reconstruct_tx), or their price. <paramref name="coefs"/>: the tile's, the block's levels from <paramref name="at"/> on;
    /// <paramref name="type"/>: the transform type of its first cell. Or an intra block's (<paramref name="intra"/>), whose transforms all have one size and each a type of its own; they come row by row
    /// of the block.
    /// </summary>
    internal static void Luma<TSink>(ArrayView<int> tab, ArrayView<int> mi, ArrayView<int> coefs, int at, ArrayView<int> to, long toAt, ref int n, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams tile, int sbCols, int miRow, int miCol, int w4, int h4, int type, bool intra = false) where TSink : struct, IAv1CoefficientSink
    {
        int first = (miRow * tile.FrameMiCols + miCol) * Av1Mi.Stride, tx = mi[first + Av1Mi.InterTxSize], filter = mi[first + Av1Mi.FilterIntra];
        int partW = tab[Av1Tables.TxSizeWide + tx], partH = tab[Av1Tables.TxSizeHigh + tx];   // an intra block's
        int mode = !intra ? 0 : (filter & 1) != 0 ? tab[Av1Tables.FimodeToIntradir + (filter >> 1)] : mi[first + Av1Mi.YMode];
        for (int part = 0; part < w4 * h4; part++)
        {
            int w = w4 * 4, h = h4 * 4, r4, c4;
            bool starts;
            if (intra)
            {
                int parts = w / partW;   // (the block may be 4 wide)
                r4 = part / parts * (partH >> 2);
                c4 = part % parts * (partW >> 2);
                starts = part * partW * partH < w * h;
                w = partW;
                h = partH;
            }
            else
            {
                Part(part, w4, out r4, out c4);
                starts = Starts(mi[first + (r4 * tile.FrameMiCols + c4) * Av1Mi.Stride + Av1Mi.InterTxSize], r4, c4, ref w, ref h);
            }
            if (starts)
            {
                int across = w >> 2, down = h >> 2, row = miRow + r4, col = miCol + c4;
                if (intra) type = mi[first + (r4 * tile.FrameMiCols + c4) * Av1Mi.Stride + Av1Mi.TxType];
                Av1LargeTransformKernels.Coefficients<TSink>(tab, coefs, at + part * (intra ? w * h : 16), true, to, toAt, ref n, 0, levels, w, h, 0,
                    across == w4 & down == h4 ? 0 : SkipContext(coefs, tile, sbCols, row, col, across, down),
                    Av1FrameSequentialEncodeKernel.GetDcSignContext(coefs, tile, sbCols, 0, row, col, across, down),
                    Av1LargeTransformKernels.TypeEntry(tab, tile.AllTypes != 0, !intra, (w < h ? w : h) >> 3, type, mode), type);
            }
        }
    }

    /// <summary>
    /// The residual pass of a frame whose blocks choose their transform sizes, as Av1InterEncodeKernels.ResidualKernel and TypedResidualKernel: each block with what <see cref="ChooseKernel"/>
    /// left in its cells.
    /// </summary>
    public static void ResidualKernel(
        Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> coefs,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<int> tab, ArrayView<int> mi, Av1ResidualArgs args)
    {
        var p = args.P;
        int cols = Av1InterEncodeKernels.Cols16(p), pos = args.Start + i, miRow = pos / cols * 4, miCol = (pos - pos / cols * cols) * 4;
        if (!((miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.QIndex], false);
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out int slotBase);
        var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        int planes = Av1InterEncodeKernels.Planes(p);
        for (int k = 0; k < 1 << Av1InterEncodeKernels.StartsLog2(p); k++)
        {
            Av1InterEncodeKernels.StartOf(p, k, out int r, out int c);
            r += miRow;
            c += miCol;
            int first = (r * p.FrameMiCols + c) * Av1Mi.Stride;
            bool intra = false, codes = (r < p.FrameMiRows) & (c < p.FrameMiCols);
            if (codes)
            {
                intra = mi[first + Av1Mi.RefFrame] == 0;
                codes = intra ? ((r | c) & 1) == 0 : mi[first + Av1Mi.Origin] == ((r << 16) | c);
            }
            if (codes)
            {
                int bsize = intra ? Av1InterEncodeKernels.Block8x8 : mi[first + Av1Mi.BSize] - 1, type = p.AllTypes != 0 & !intra ? mi[first + Av1Mi.TxType] : 0;
                Av1InterEncodeKernels.UnitsOf(bsize, out int w4, out int h4);
                for (int plane = 0; plane < (Av1InterEncodeKernels.HasChroma(p, bsize, r, c) ? planes : 1); plane++)
                {
                    bool luma = plane == 0 & !intra, splits = luma & w4 > 1 & h4 > 1, any = false;
                    int at = Av1InterEncodeKernels.BlockCoefs(p, slotBase, w4, h4, r, c, plane, intra ? 0 : mi[first + Av1Mi.Partition]);
                    for (int part = 0; part < (splits ? w4 * h4 : 1); part++)
                    {
                        Part(part, w4, out int r4, out int c4);
                        int w = Av1InterEncodeKernels.PlaneSize(w4, Av1InterEncodeKernels.SsX(p, plane)), h = Av1InterEncodeKernels.PlaneSize(h4, Av1InterEncodeKernels.SsY(p, plane)), across = w4, down = h4;
                        bool starts = true, none = false;
                        if (splits)
                        {
                            int cell = first + (r4 * p.FrameMiCols + c4) * Av1Mi.Stride;
                            starts = Starts(mi[cell + Av1Mi.InterTxSize], r4, c4, ref w, ref h);
                            none = mi[cell + Av1Mi.TxSkip] != 0;
                            across = w >> 2;
                            down = h >> 2;
                        }
                        if (starts)
                        {
                            int context = Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, r + r4, c + c4);
                            if (intra) coefs[context] = Av1InterEncodeKernels.ContextToCome;
                            else if (none)
                            {
                                for (int level = 0; level < w * h; level++) coefs[at + part * 16 + level] = 0;
                                coefs[context] = 0;
                            }
                            else
                            {
                                var quantizer = Av1InterEncodeKernels.OfPlane(args, plane);
                                any |= Av1InterEncodeKernels.TypedResidual(src, frame, coefs, at + part * 16, context, quantizer.QDc, quantizer.QAc, ints, shorts, r + r4, c + c4, plane, w, h, type, tile,
                                    ints, 512, tab, args.DeadZone, quantizer.Lambda, 0);
                            }
                            Av1FrameSequentialEncodeKernel.SpreadContext(p, coefs, slotBase, plane, r + r4, c + c4, across, down);
                        }
                    }
                    if (luma & !any)
                    {
                        type = 0;   // nothing says it
                        mi[first + Av1Mi.TxType] = 0;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Skip pass, as Av1InterEncodeKernels.SkipKernel: of a block in several transforms every one counts. One without any level has the largest transform again. <paramref name="count"/>:
    /// <see cref="Counts"/>.
    /// </summary>
    public static void SkipKernel(Index1D i, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> count, Av1FrameSeqEncodeParams p, int coefStride)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, m = i * Av1Mi.Stride, bsize = mi[m + Av1Mi.BSize] - 1;
        Av1InterEncodeKernels.SlotOf(p, row, col, coefStride, out _, out int slotBase);
        bool coded = Av1InterEncodeKernels.Coded(p, coefs, slotBase, row, col, bsize);
        if (bsize <= Av1InterEncodeKernels.Block16x16 | bsize == Av1InterEncodeKernels.Block4x16 | bsize == Av1InterEncodeKernels.Block16x4)   // a larger block's units all have its context
        {
            Av1InterEncodeKernels.UnitsOf(bsize, out int w4, out int h4);
            int origin = mi[m + Av1Mi.Origin], fromRow = origin >> 16, fromCol = origin & 0xFFFF, largest = Av1LargeTransformKernels.TxOf(w4 * 4, h4 * 4), tx = mi[m + Av1Mi.InterTxSize];
            for (int k = 0; k < w4 * h4; k++)
                coded |= coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, 0, fromRow + k / w4, fromCol + k % w4)] != 0;
            if (mi[m + Av1Mi.RefFrame] == 0)
            {
                // (it says the size whether it has levels or not)
                if (tx != largest & origin == ((row << 16) | col)) Atomic.Add(ref count[tx == 0 & bsize > Av1InterEncodeKernels.Block8x8 ? 3 : 2], 1);
            }
            else if (!coded)
            {
                mi[m + Av1Mi.TxSize] = largest;
                mi[m + Av1Mi.InterTxSize] = largest;
            }
            else if (tx != largest & ((row | col) & 1) == 0) Atomic.Add(ref count[tx == 0 ? 1 : 0], 1);
        }
        else if (bsize == Av1InterEncodeKernels.Block32x32 & mi[m + Av1Mi.RefFrame] == 0 & mi[m + Av1Mi.InterTxSize] == 2)
        {
            int origin = mi[m + Av1Mi.Origin];
            for (int k = 0; k < 4; k++)
            {
                int fromRow = (origin >> 16) + (k >> 1) * 4, fromCol = (origin & 0xFFFF) + (k & 1) * 4;
                Av1InterEncodeKernels.SlotOf(p, fromRow, fromCol, coefStride, out _, out int slot);
                coded |= coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slot, 0, fromRow, fromCol)] != 0;
            }
            if (origin == ((row << 16) | col)) Atomic.Add(ref count[2], 1);
        }
        mi[m + Av1Mi.Skip] = coded ? 0 : 1;
    }

    /// <summary>
    /// What a block says of its luma transforms' sizes, between its modes and its coefficients: an intra block its tx_depth (0: as large as the block), an inter block with coefficients whether its
    /// transform is split and whether each 8x8 part is again.
    /// </summary>
    internal static void Sizes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> tab, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int bsize, int w4, int h4)
    {
        int first = (miRow * tile.FrameMiCols + miCol) * Av1Mi.Stride;
        if (mi[first + Av1Mi.RefFrame] == 0)
        {
            if (bsize > Av1InterEncodeKernels.Block4x4)
            {
                int tx = mi[first + Av1Mi.InterTxSize], depth = tx == tab[Av1Tables.MaxTxsizeRectLookup + bsize] ? 0 : tx == 0 & bsize > Av1InterEncodeKernels.Block8x8 ? 2 : 1;
                default(Av1EverySymbol).Put(sym, slotBase, ref n, 0, DepthEntry(tab, mi, tile, miRow, miCol, bsize, w4, h4, depth));
            }
        }
        else if (mi[first + Av1Mi.Skip] == 0 & bsize > Av1InterEncodeKernels.Block4x4)
        {
            int largest = tab[Av1Tables.MaxTxsizeRectLookup + bsize], split = mi[first + Av1Mi.InterTxSize] != largest ? 1 : 0;
            int units = split != 0 & w4 * h4 > 4 ? w4 * h4 >> 2 : 0;   // (an 8x8 block's parts are 4x4)
            for (int k = 0; k <= units; k++)
            {
                Part(k == 0 ? 0 : (k - 1) * 4, w4, out int r4, out int c4);
                int row = miRow + r4, col = miCol + c4, cell = (row * tile.FrameMiCols + col) * Av1Mi.Stride, above = Edge, left = Edge;
                if (row > tile.TileMiRowStart) above = Context(tab, mi, cell - tile.FrameMiCols * Av1Mi.Stride, 0);
                if (col > tile.TileMiColStart) left = Context(tab, mi, cell - Av1Mi.Stride, 1);
                default(Av1EverySymbol).Put(sym, slotBase, ref n, 0, Av1SymbolStreamGpu.NamedEntry(k == 0 ? split : mi[cell + Av1Mi.InterTxSize] == 0 ? 1 : 0,
                    Av1ContextLayout.TxfmPartitionCdf + Av1ParseKernels.TxfmPartitionCtx(tab, above, left, bsize, k == 0 ? largest : Tx8x8) * 3, 2));
            }
        }
    }

    /// <summary>What says that an intra block's luma transforms are <paramref name="depth"/> times half its size (tx_depth).</summary>
    internal static int DepthEntry(ArrayView<int> tab, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int bsize, int w4, int h4, int depth)
    {
        int first = (miRow * tile.FrameMiCols + miCol) * Av1Mi.Stride;
        return DepthEntry(tab, mi, miRow > tile.TileMiRowStart ? first - tile.FrameMiCols * Av1Mi.Stride : -1, miCol > tile.TileMiColStart ? first - Av1Mi.Stride : -1, bsize, w4, h4, depth);
    }

    /// <summary>The same with the cells above and to the left: -1 for none in the tile, -2 for a block that is not in the mode info yet, whose transform is as wide or as high.</summary>
    internal static int DepthEntry(ArrayView<int> tab, ArrayView<int> mi, int above, int left, int bsize, int w4, int h4, int depth)
    {
        // get_tx_size_context: which of the two neighbours has a transform, or is an inter block, at least as wide or as high
        int context = 0;
        for (int side = 0; side < 2; side++)
        {
            int cell = side == 0 ? above : left;
            if (cell == -2) context++;
            else if (cell >= 0)
            {
                if (Side(tab, mi, cell, side, mi[cell + Av1Mi.RefFrame] > 0) >= (side == 0 ? w4 : h4) * 4) context++;
            }
        }
        return Av1SymbolStreamGpu.NamedEntry(depth, Av1ContextLayout.TxSizeCdf + (Av1ParseKernels.TxSizeCat(bsize) * 3 + context) * 4, bsize <= Av1InterEncodeKernels.Block8x8 ? 2 : 3);
    }

    /// <summary>What the decoder's transform context has of a cell: its transform's width (<paramref name="side"/> 0) or height, or the block's own where an inter block is skipped (set_txfm_ctxs).</summary>
    private static int Context(ArrayView<int> tab, ArrayView<int> mi, int cell, int side) => Side(tab, mi, cell, side, mi[cell + Av1Mi.RefFrame] > 0 & mi[cell + Av1Mi.Skip] != 0);

    private static int Side(ArrayView<int> tab, ArrayView<int> mi, int cell, int side, bool block)
        => block ? tab[(side == 0 ? Av1Tables.BlockSizeWide : Av1Tables.BlockSizeHigh) + mi[cell + Av1Mi.BSize] - 1]
            : tab[(side == 0 ? Av1Tables.TxSizeWide : Av1Tables.TxSizeHigh) + mi[cell + Av1Mi.InterTxSize]];
}

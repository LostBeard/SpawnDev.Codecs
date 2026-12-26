// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, the intra blocks (Plans/PLAN-VP9-Encoder-Inter-Frames.md): each block's luma mode and transform size and its chroma
// mode by what they cost, then its levels and its reconstruction, in the frame buffer the next blocks predict from.
//
// Intra prediction reads the reconstructed pixels above and left of a block (VP9 takes pixels above right only inside the block),
// and a mode's price and the coefficient contexts read the blocks above and left: one launch per anti-diagonal of 16x16 positions,
// one thread per block. The prediction, the inverse transform and the contexts are the decoder's own code, so the reconstruction
// is what any decoder makes of the bitstream.
//
// The choice: for every transform size and mode the prediction, the forward transform of the residual with the mode's transform type
// (DCT / ADST per direction; chroma always DCT), and the levels' cost (Vp9EncodeCost.Levels) + the price of mode and size. Then the
// best one again, kept. With SmallBlocks a 16x16 position is coded as one block, then as four 8x8 blocks one after another, each with
// modes and transform size of its own; when that costs more, as one block again.
//
// In inter frames a position becomes an intra block where IntraTestKernel expects that to cost less than its inter blocks: before any of it is reconstructed, from the
// source's own pixels around it, so in one launch. The wave then codes those positions, after every inter block's reconstruction.

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9IntraEncodeKernels
{
    /// <summary>Scratch ints of one thread: the decoder's transform and edge scratch, then a transform block's dequantized coefficients.</summary>
    public const int ThreadInts = Vp9RArg.Scratch + 256;

    /// <summary>The luma and chroma intra modes (PREDICTION_MODE 0 .. 9).</summary>
    private const int Modes = 10;

    /// <summary>
    /// One thread per 16x16 position of an inter frame, once its inter blocks have their levels: whether one intra block would cost less than they do
    /// (<paramref name="costs"/>[2 * position], then what the intra block costs, where that is less). Tried are DC, V, H and TM with the block's largest transform size, predicted from the source's pixels above and left (the
    /// reconstruction's are not made yet). <paramref name="costs"/>[2 * position + 1]: 1 where it would, for <see cref="Vp9InterEncodeKernels.SetupIntra"/>;
    /// <paramref name="found"/>: how many positions, how many of them because their segment has only intra blocks (<see cref="Vp9IArg.Reference"/>: a position of a segment that names
    /// a reference is what that says, whatever it costs), then how many on each anti-diagonal (row + col).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraTestKernel(Index1D index, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx, ArrayView<int> mi,
        ArrayView<long> costs, ArrayView<int> found) =>
        IntraTest<Vp9Bits8>(index, src, a, t, ctx, mi, costs, found);

    /// <summary><see cref="IntraTestKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void IntraTest<TB>(Index1D index, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx, ArrayView<int> mi,
        ArrayView<long> costs, ArrayView<int> found) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], grid = a[Vp9RArg.GridOffset];
        int leaf = index, cols16 = (miCols + 1) >> 1, r16 = leaf / cols16, c16 = leaf - r16 * cols16;
        int miRow = r16 * 2, miCol = c16 * 2, rec = miRow * miCols + miCol;
        int shape = Vp9InterEncodeKernels.LeafShape(miRow, miCol, miRows, miCols), bsize = Vp9Mi.Block8x8 + 3 - shape;   // 16X16, 16X8, 8X16, 8X8
        int wide = shape == 0 | shape == 1 ? 2 : 1, high = shape == 0 | shape == 2 ? 2 : 1, maxTx = shape == 0 ? 2 : 1;
        bool lossless = a[Vp9RArg.Lossless] != 0;   // then every transform is 4x4
        int tileMiCol = Vp9ReconKernels.TileColStart(miCol, miCols, a[Vp9RArg.Log2TileCols]);
        int above = -1, left = -1;
        if (miRow != 0) above = mi[grid + rec - miCols];
        if (miCol > tileMiCol) left = mi[grid + rec - 1];

        // the residual; the coefficients, then the forward transform's two work areas (see IntraWaveKernel)
        var residual = LocalMemory.Allocate<short>(256);
        var coefs = LocalMemory.Allocate<int>(256 + 256 + 32);

        int own = Vp9IArg.Of(mi, rec), wanted = a[own + Vp9IArg.Reference];
        long lambda = a[own + Vp9IArg.IntraLambda], inter = costs[leaf * 2];
        int zbin = a[Vp9IArg.IntraZbinQ7], round = a[Vp9IArg.IntraRoundQ7];
        int depth = a[Vp9RArg.BitDepth], grey = 128 << (depth - 8), largest = (1 << depth) - 1;
        // what depends on the blocks around: its middle case, as the inter blocks' costs have it
        int price = Vp9EncodeCost.Bit(t, 0, ctx[Vp9Ctx.IntraInter]) + Vp9EncodeCost.Bit(t, 0, ctx[Vp9Ctx.Skip + 1])
            + Vp9EncodeCost.Partitions(t, ctx, mi, false, bsize, above, left, miRow, miCol, miRows, miCols);
        if (a[Vp9IArg.TxSelect] != 0) price += Vp9EncodeCost.TxSize(t, ctx, maxTx, 1, maxTx);
        long cost = (lambda * price) >> 9;
        int lumaMode = 0;
        for (int group = 0; group < 2 & cost < inter & wanted < 0; group++)   // luma, then U and V with one mode; most positions of a still picture cost less than the syntax alone
        {
            bool luma = group == 0;
            int sx = 0, sy = 0, tx = lossless ? 0 : maxTx;
            if (!luma)
            {
                sx = a[Vp9RArg.SsX];
                sy = a[Vp9RArg.SsY];
                tx = t[Vp9T.UvTxsizeLookup + ((bsize * 4 + tx) * 2 + sx) * 2 + sy];
            }
            int n = 4 << tx, across = (wide * 8 >> sx) / n, blocks = across * ((high * 8 >> sy) / n), jobs = luma ? blocks : 2 * blocks;
            int dcQ = a[own + (luma ? Vp9IArg.YDc : Vp9IArg.UvDc)], acQ = a[own + (luma ? Vp9IArg.YAc : Vp9IArg.UvAc)];
            int modeProbs = luma ? Vp9Ctx.YMode + t[Vp9T.SizeGroupLookup + bsize] * 9 : Vp9Ctx.UvMode + lumaMode * 9;
            long best = long.MaxValue;
            for (int m = 0; m < 4; m++)
            {
                int mode = m == 3 ? 9 : m, type = luma & !lossless ? t[Vp9T.IntraModeToTxTypeLookup + mode] : 0;   // DC_PRED 0, V_PRED 1, H_PRED 2, TM_PRED 9
                long tried = (lambda * Vp9EncodeCost.Mode(t, ctx, modeProbs, false, mode)) >> 9;
                for (int job = 0; job < jobs & tried < best; job++)
                {
                    int plane = luma ? 0 : job < blocks ? 1 : 2, k = job < blocks ? job : job - blocks;
                    int down = k / across, x = (miCol * 8 >> sx) + (k - down * across) * n, y = (miRow * 8 >> sy) + down * n;
                    int stride = a[Vp9RArg.Cur + plane * 4 + 1], at = a[Vp9IArg.SrcY + plane] + y * stride + x;
                    // the picture's part of the block: at least a pixel each way, as the block starts inside the 8 pixel grid
                    int insideW = ((a[Vp9MArg.Width] + sx) >> sx) - x, insideH = ((a[Vp9MArg.Height] + sy) >> sy) - y;
                    bool up = y > 0, before = x > (tileMiCol * 8 >> sx);
                    int corner = grey - 1, sum = 0, edge = (up ? n : 0) + (before ? n : 0), dc = grey;
                    if (up) corner = grey + 1;
                    if (up & before) corner = default(TB).Get(src, at - stride - 1);
                    for (int j = 0; j < n; j++)
                    {
                        if (up) sum += default(TB).Get(src, at - stride + (j < insideW ? j : insideW - 1));
                        if (before) sum += default(TB).Get(src, at - 1 + (j < insideH ? j : insideH - 1) * stride);
                    }
                    if (edge != 0) dc = (sum + (edge >> 1)) / edge;
                    for (int r = 0; r < n; r++)
                        for (int c = 0; c < n; c++)
                        {
                            int off = 0;
                            if (r < insideH & c < insideW)
                            {
                                int top = grey - 1, side = grey + 1;
                                if (up) top = default(TB).Get(src, at - stride + c);
                                if (before) side = default(TB).Get(src, at - 1 + r * stride);
                                int sloped = top + side - corner;
                                sloped = sloped < 0 ? 0 : sloped > largest ? largest : sloped;
                                off = default(TB).Get(src, at + r * stride + c) - (m == 0 ? dc : m == 1 ? top : m == 2 ? side : sloped);
                            }
                            residual[r * n + c] = (short)off;
                        }
                    Vp9EncodeCost.Forward(residual, coefs, tx, type, lossless);
                    tried += Vp9EncodeCost.Levels(coefs, ctx, t, tx, Vp9PScan.Offset(tx, type), tx * 4 + (luma ? 0 : 2), 1, dcQ, acQ, zbin, round, lambda, depth, lossless, out _, out _);
                }
                if (tried < best)
                {
                    best = tried;
                    if (luma) lumaMode = mode;
                }
            }
            cost += best;
        }
        bool intra = wanted < 0 ? cost < inter : wanted == Vp9Mi.IntraFrame;
        costs[leaf * 2 + 1] = intra ? 1 : 0;
        if (intra & wanted < 0) costs[leaf * 2] = cost;   // what the larger blocks around are compared with
        if (intra)
        {
            Atomic.Add(ref found[0], 1);
            if (wanted >= 0) Atomic.Add(ref found[1], 1);
            Atomic.Add(ref found[2 + r16 + c16], 1);
        }
    }

    /// <summary>
    /// Thread i: the i-th 16x16 position of anti-diagonal <paramref name="diag"/> (row + col = diag, rows from the top), when its block is an intra block. Writes
    /// its modes, levels, eobs and skip flag, and its reconstruction into <paramref name="pool"/>. <paramref name="t"/>: <see cref="Vp9EncT.Tables"/>;
    /// <paramref name="ctx"/>: the frame's probabilities. <paramref name="costs"/>[2 * position]: what it costs. <paramref name="rows"/>: which positions of the
    /// anti-diagonal, 0: all (<see cref="Vp9LargeIntraKernels.InTurn"/>).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraWaveKernel(Index1D i, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> scratch, int diag, int rows) =>
        IntraWave<Vp9Bits8>(i, pool, src, a, t, ctx, mi, sbBuf, levels, costs, scratch, diag, rows);

    /// <summary><see cref="IntraWaveKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void IntraWave<TB>(Index1D i, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> scratch, int diag, int rows) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        int leafCols = (miCols + 1) >> 1, leafRows = (miRows + 1) >> 1;
        int rMin = diag - (leafCols - 1);
        if (rMin < 0) rMin = 0;
        int leafRow = rMin + i, leafCol = diag - leafRow;
        bool live = leafRow < leafRows & leafCol >= 0 & Vp9LargeIntraKernels.InTurn(leafRow, rows);
        int first = (leafRow * 2 * miCols + leafCol * 2) * Vp9Mi.Stride;
        // not where a larger inter block has the position (Vp9LargeBlockKernels): the record is still there then, but the grid names the block's
        if (live) live = mi[a[Vp9RArg.GridOffset] + first / Vp9Mi.Stride] * Vp9Mi.Stride == first & mi[first + Vp9Mi.Ref0] == Vp9Mi.IntraFrame;
        if (!live) return;

        // 2688 bytes of function-scope arrays per thread (see Vp9InterEncodeKernels.ForwardKernel): the residual; the coefficients, then the
        // forward transform's two work areas
        var residual = LocalMemory.Allocate<short>(256);
        var coefs = LocalMemory.Allocate<int>(256 + 256 + 32);

        bool key = a[Vp9IArg.Key] != 0, lossless = a[Vp9RArg.Lossless] != 0;   // lossless: every transform is 4x4
        int grid = a[Vp9RArg.GridOffset], sbCols = a[Vp9RArg.SbCols];
        int scratchAt = i * ThreadInts, dqAt = scratchAt + Vp9RArg.Scratch;
        int own = Vp9IArg.Of(mi, leafRow * 2 * miCols + leafCol * 2);   // the position's blocks are of one segment
        long lambda = a[own + Vp9IArg.IntraLambda];
        int zbin = a[Vp9IArg.IntraZbinQ7], round = a[Vp9IArg.IntraRoundQ7], depth = a[Vp9RArg.BitDepth];
        int leafSize = mi[first + Vp9Mi.SbType], leafWide = t[Vp9T.Num8x8BlocksWideLookup + leafSize], leafHigh = t[Vp9T.Num8x8BlocksHighLookup + leafSize];
        bool choose = a[Vp9IArg.SmallBlocks] != 0 & leafSize > Vp9Mi.Block8x8;
        bool halves = a[Vp9IArg.RectangularIntra] != 0 & leafSize == Vp9Mi.Block16x16;   // not at the picture's edges, where a position is two units or one
        // The whole position; each of its four quarters as a block of 8x8, in four parts of 4x4 with a mode each, as a block of 8x8 again where that cost less; both halves as
        // blocks of 16x8, then of 8x16, with the modes that the whole and their quarters got; what cost least again, unless it is what was coded last.
        const int Halves = 13, Again = 17, Steps = Again + 4;
        // what each block got: the modes of its quarters (4 bits each), of chroma (4), the transform size (2), whether it is divided; the whole, the quarters, the halves
        var choices = LocalMemory.Allocate<int>(9);
        for (int k = 0; k < 9; k++) choices[k] = 0;
        int kept = Vp9InterEncodeKernels.Whole, coded16 = kept;   // what costs least so far, and what the position's records say
        long keptCost = 0, tryCost = 0, unitCost = 0;
        bool unitTried = false, unitStays = false, redo = false;
        for (int step = 0; step < (choose ? Steps : 1); step++)
        {
            int shape = Vp9InterEncodeKernels.Whole, block = 0, turn = 0;
            bool given = false, run = true;   // given: with the choice made for the block before
            if (step >= Again)
            {
                if (step == Again) redo = coded16 != kept;
                shape = kept;
                block = step - Again;
                given = true;
                run = redo & block < (kept == Vp9InterEncodeKernels.Whole ? 1 : kept == Vp9InterEncodeKernels.Quarters ? 4 : 2);
                if (!run) block = 0;   // there may be no such block, and its choice is read below
            }
            else if (step >= Halves)
            {
                shape = Vp9InterEncodeKernels.Rows + ((step - Halves) >> 1);
                block = (step - Halves) & 1;
                if (block == 0)
                {
                    // where the quarters came to an end: else they cost far more than the whole does
                    if (step == Halves) halves &= unitTried;
                    tryCost = halves ? 0 : keptCost;
                }
                run = tryCost < keptCost;
            }
            else if (step > 0)
            {
                shape = Vp9InterEncodeKernels.Quarters;
                block = (step - 1) / 3;
                turn = (step - 1) % 3;
                given = turn == 2;
            }
            int choiceAt = shape == Vp9InterEncodeKernels.Whole ? 0 : shape == Vp9InterEncodeKernels.Quarters ? 1 + block : 1 + 2 * shape + block, choice = choices[choiceAt];
            int miRow = leafRow * 2, miCol = leafCol * 2, wide = leafWide, high = leafHigh;
            if (shape != Vp9InterEncodeKernels.Whole)
            {
                bool across2 = shape == Vp9InterEncodeKernels.Rows, down2 = shape == Vp9InterEncodeKernels.Columns;
                miRow += down2 ? 0 : across2 ? block : block >> 1;
                miCol += across2 ? 0 : down2 ? block : block & 1;
                wide = across2 ? 2 : 1;
                high = down2 ? 2 : 1;
                run &= miRow < miRows & miCol < miCols;
            }
            bool divided = given & (choice >> 22 & 1) != 0;
            if (step > 0 & step < Halves)
            {
                if (turn == 0)
                {
                    run &= tryCost < keptCost;
                    unitTried = run;
                    unitStays = false;
                }
                else if (turn == 1)
                {
                    divided = true;
                    run = unitTried & a[Vp9IArg.TinyIntra] != 0 & tryCost - unitCost < keptCost;
                }
                else run = unitStays;
            }
            int lumaModes = -1, uvModes = -1;   // the ones to try, as bits
            if (step >= Halves & !given)
            {
                lumaModes = 1 << (choices[0] & 15);
                uvModes = 1 << (choices[0] >> 16 & 15);
                for (int q = 0; q < 4; q++)
                {
                    int side = q & 1, modes = choices[1 + q];
                    if (shape == Vp9InterEncodeKernels.Rows) side = q >> 1;
                    if (side == block)
                    {
                        for (int j = 0; j < 4; j++) lumaModes |= 1 << (modes >> 4 * j & 15);
                        uvModes |= 1 << (modes >> 16 & 15);
                    }
                }
            }
            if (run)
            {
                coded16 = shape;
                int rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
                if (step > 0) Vp9InterEncodeKernels.WriteBlock(a, mi, sbBuf, miRow, miCol, wide, high, Vp9Mi.IntraFrame, 0);
                if (divided)
                {
                    mi[b + Vp9Mi.SbType] = 0;   // BLOCK_4X4 for now
                    mi[b + Vp9Mi.TxSize] = 0;
                }
                int bsize = mi[b + Vp9Mi.SbType];
                int toTop = -(miRow * 64), toBottom = (miRows - high - miRow) * 64, toLeft = -(miCol * 64), toRight = (miCols - wide - miCol) * 64;
                int tileMiCol = Vp9ReconKernels.TileColStart(miCol, miCols, a[Vp9RArg.Log2TileCols]);
                int above = -1, left = -1;
                if (miRow != 0) above = mi[grid + rec - miCols];
                if (miCol > tileMiCol) left = mi[grid + rec - 1];
                int tb = ((miRow >> 3) * sbCols + (miCol >> 3)) * Vp9PLayout.SbStride;
                int e = tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
                int bwl = sbBuf[e + Vp9PLayout.BlkBwl];   // log2 of the width in 4 pixel units
                mi[b + Vp9Mi.Skip] = 0;   // the second transform block of a plane takes its context from the first one's eob
                int maxTx = lossless ? 0 : t[Vp9T.MaxTxsizeLookup + bsize], sizes = a[Vp9IArg.TxSelect] != 0 ? maxTx + 1 : 1;
                int txCtx = Vp9ParseContexts.TxSizeContext(mi, above, left, maxTx);
                int any = 0, partitions = Vp9EncodeCost.Partitions(t, ctx, mi, key, bsize, above, left, miRow, miCol, miRows, miCols);
                if (!key) partitions += Vp9EncodeCost.Bit(t, 0, ctx[Vp9Ctx.IntraInter + Vp9ParseContexts.IntraInterContext(mi, above, left)]);   // each block of an inter frame says that it is intra
                long coded = (lambda * partitions) >> 9, skipped = coded;   // the block's cost, with its coefficients and without any
                // luma with its transform size (below 8x8 each quarter with its own mode), then U and V with one mode (their size follows from luma's)
                int groups = divided ? 5 : 2, twinsAcross = 0, twinsDown = 0;
                for (int group = 0; group < groups; group++)
                {
                    bool luma = group < groups - 1, part = luma & divided;
                    int sx = luma ? 0 : a[Vp9RArg.SsX], sy = luma ? 0 : a[Vp9RArg.SsY];
                    int bx4 = (miCol * 2) >> sx, by4 = (miRow * 2) >> sy, rows4 = (high * 2) >> sy;
                    if (rows4 > ((miRows * 2) >> sy) - by4) rows4 = ((miRows * 2) >> sy) - by4;
                    int dcQ = a[own + (luma ? Vp9IArg.YDc : Vp9IArg.UvDc)], acQ = a[own + (luma ? Vp9IArg.YAc : Vp9IArg.UvAc)];
                    int modeProbs;
                    if (!luma) modeProbs = (key ? Vp9T.KfUvModeProb : Vp9Ctx.UvMode) + mi[b + Vp9Mi.Mode] * 9;
                    else if (key) modeProbs = Vp9ParseKernels.KfYModeProbs(mi, rec, above, left, group);
                    else modeProbs = Vp9Ctx.YMode + t[Vp9T.SizeGroupLookup + bsize] * 9;

                    long best = long.MaxValue;
                    int bestMode = choice >> (luma ? 4 * group : 16) & 15, bestTx = given & !divided ? choice >> 20 & 3 : maxTx;
                    int rounds = luma ? Modes * sizes : Modes, meant = luma ? lumaModes : uvModes;
                    for (int m = given ? rounds : 0; m <= rounds; m++)
                    {
                        bool keep = m == rounds, live16 = true;   // the last round: the best one's, for good
                        int size = m / Modes, mode = keep ? bestMode : m - size * Modes, blockTx = keep ? bestTx : maxTx - size;
                        if (luma) mi[b + Vp9Mi.TxSize] = blockTx;
                        int tx = Vp9BlockSymbols.PlaneTx(mi, t, b, luma ? 0 : 1, sx, sy), n = 4 << tx, count = n * n;
                        int across = Vp9BlockSymbols.TxAcross(t, bsize, tx, sx, bx4, (miCols * 2) >> sx);
                        int blocks = across * ((rows4 + (1 << tx) - 1) >> tx), jobs = part ? group + 1 : luma ? blocks : 2 * blocks;
                        int type = luma & !lossless ? t[Vp9T.IntraModeToTxTypeLookup + mode] : 0;
                        int price = Vp9EncodeCost.Mode(t, ctx, modeProbs, key, mode);
                        if (luma & sizes > 1) price += Vp9EncodeCost.TxSize(t, ctx, maxTx, txCtx, blockTx);
                        long cost = (lambda * price) >> 9;
                        if (!keep) live16 = (meant >> mode & 1) != 0;
                        if (keep)
                        {
                            skipped += cost;
                            if (part & (group & 1) != 0) twinsAcross += price;
                            if (part & group > 1) twinsDown += price;
                        }
                        for (int job = part ? group : 0; job < jobs & live16 & (keep | cost < best); job++)
                        {
                            int plane = luma ? 0 : job < blocks ? 1 : 2, k = job < blocks ? job : job - blocks;
                            int down = k / across, x4 = bx4 + ((k - down * across) << tx), y4 = by4 + (down << tx);
                            int stride = a[Vp9RArg.Cur + plane * 4 + 1], at = y4 * 4 * stride + x4 * 4;
                            int dstAt = a[Vp9RArg.Cur + plane * 4] + at, srcAt = a[Vp9IArg.SrcY + plane] + at;
                            Vp9IntraPred.Predict<TB>(bwl - sx, tx, mode, x4 - bx4, y4 - by4, miRow != 0, miCol > tileMiCol, toLeft, toTop, toRight, toBottom, sx, sy,
                                a[Vp9RArg.Cur + plane * 4 + 2], a[Vp9RArg.Cur + plane * 4 + 3], pool, dstAt, stride, scratch, scratchAt, depth);
                            // no residual past the picture's edge (as in the inter kernel): no decoder shows it
                            int insideW = ((a[Vp9MArg.Width] + sx) >> sx) - x4 * 4, insideH = ((a[Vp9MArg.Height] + sy) >> sy) - y4 * 4;
                            for (int r = 0; r < n; r++)
                                for (int c = 0; c < n; c++)
                                    residual[r * n + c] = r < insideH & c < insideW ? (short)(default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(pool, dstAt + r * stride + c)) : (short)0;
                            Vp9EncodeCost.Forward(residual, coefs, tx, type, lossless);
                            int start = Vp9BlockSymbols.CoefContext(mi, sbBuf, t, plane, tx, x4, y4, sx, sy, miCols, miRows, sbCols, grid, tileMiCol);
                            cost += Vp9EncodeCost.Levels(coefs, ctx, t, tx, Vp9PScan.Offset(tx, type), tx * 4 + (luma ? 0 : 2), start, dcQ, acQ, zbin, round, lambda,
                                depth, lossless, out int eob, out long nothing);
                            sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane] + k] = eob;
                            if (keep)
                            {
                                int levelsAt = sbBuf[e + Vp9PLayout.BlkDqY + plane] + k * count;
                                for (int j = 0; j < count; j++) levels[levelsAt + j] = (short)coefs[j];
                                any |= eob;
                                skipped += nothing;
                            }
                            // the reconstruction: for good, or for the plane's next transform block to predict from
                            if (eob > 0 & (keep | (!part & k + 1 < blocks)))
                            {
                                for (int j = 0; j < count; j++) scratch[dqAt + j] = coefs[j] * (j == 0 ? dcQ : acQ);
                                default(TB).ItxAdd(scratch, dqAt, tx, type, lossless, eob, pool, dstAt, stride, scratch, scratchAt, depth);
                            }
                        }
                        if (keep) coded += cost;
                        else if (live16 & cost < best)
                        {
                            best = cost;
                            bestMode = mode;
                            bestTx = blockTx;
                        }
                    }
                    if (part) mi[b + Vp9Mi.BmiMode + group] = bestMode;
                    mi[b + (luma ? Vp9Mi.Mode : Vp9Mi.UvMode)] = bestMode;   // below 8x8 the last quarter's
                }
                if (divided)
                {
                    // quarters of one mode side by side or one above the other: 8x4 or 4x8 say the same with two modes less
                    int modes = b + Vp9Mi.BmiMode, split4 = 0, saved = 0;
                    for (int p = 3; p > 0; p--)
                    {
                        int price = Vp9EncodeCost.Partition(t, ctx, mi, key, 0, p, above, left, miRow, miCol, miRows, miCols);
                        bool same = p == 1 ? mi[modes] == mi[modes + 1] & mi[modes + 2] == mi[modes + 3] : mi[modes] == mi[modes + 2] & mi[modes + 1] == mi[modes + 3];
                        if (p == 3) split4 = price;
                        else if (same & split4 - price + (p == 1 ? twinsAcross : twinsDown) > saved)
                        {
                            saved = split4 - price + (p == 1 ? twinsAcross : twinsDown);
                            mi[b + Vp9Mi.SbType] = 3 - p;   // BLOCK_4X8 1, 8X4 2
                        }
                    }
                    long less = (lambda * saved) >> 9;
                    coded -= less;
                    skipped -= less;
                }
                mi[b + Vp9Mi.Skip] = any == 0 ? 1 : 0;
                long blockCost = any == 0 ? skipped : coded;
                blockCost += (lambda * Vp9EncodeCost.Bit(t, any == 0 ? 1 : 0, ctx[Vp9Ctx.Skip + Vp9ParseContexts.SkipContext(mi, above, left)])) >> 9;
                bool takes = !given;
                if (step == 0) keptCost = blockCost;
                else if (turn == 1)
                {
                    unitStays = blockCost >= unitCost;
                    takes = !unitStays;
                    if (takes) tryCost += blockCost - unitCost;
                }
                else if (!given)
                {
                    tryCost += blockCost;
                    unitCost = blockCost;
                }
                if (takes)
                {
                    choice = mi[b + Vp9Mi.Mode] * 0x1111;
                    if (divided) choice = 1 << 22 | mi[b + Vp9Mi.BmiMode] | mi[b + Vp9Mi.BmiMode + 1] << 4 | mi[b + Vp9Mi.BmiMode + 2] << 8 | mi[b + Vp9Mi.BmiMode + 3] << 12;
                    choices[choiceAt] = choice | mi[b + Vp9Mi.UvMode] << 16 | mi[b + Vp9Mi.TxSize] << 20;
                }
            }
            // the quarters, or two halves, came to an end
            if ((step == Halves - 1 | step == Halves + 1 | step == Halves + 3) & tryCost < keptCost)
            {
                keptCost = tryCost;
                kept = shape;
            }
        }
        costs[2 * (leafRow * leafCols + leafCol)] = keptCost;
    }
}

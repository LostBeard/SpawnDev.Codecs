// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, intra blocks of 32x32 and 64x64 and their halves (Plans/PLAN-VP9-Encoder-Inter-Frames.md, S4 c, d): once an area's quarters
// are coded, the area as one block, with every mode and with the two largest transforms, then as two blocks one above the other and side by
// side, with the modes that the whole and their quarters got. What costs least stays.
//
// Intra blocks predict from the reconstruction around them, so the blocks right of and below an area can only be coded once it is known
// what the area is. The order of the launches sees to that (Vp9EncoderGpu.IntraWavesAsync): of all areas on one anti-diagonal the first
// quarter, the second and third, the last, then the area itself. The quarters' reconstruction makes room for the tries and comes back
// where the area stays split; records, levels and eobs are only written for a block that is kept.

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9LargeIntraKernels
{
    // A thread's scratch: the decoder's transform and edge scratch; a transform block's dequantized coefficients; its residual, then coefficients, with the second
    // area of the 32x32 transform; whether the 4x4 cells of the area have coefficients, 256 a plane; a record that is borrowed; the quarters' reconstruction.
    private const int DqAt = Vp9RArg.Scratch, WorkAt = DqAt + 1024, CellsAt = WorkAt + 2048, RecordAt = CellsAt + 3 * 256, KeptAt = RecordAt + Vp9Mi.Stride;

    /// <summary>Scratch ints of one thread for blocks of 8 &lt;&lt; <paramref name="log2"/> pixels: at the end the three planes of a block.</summary>
    public static int ThreadInts(int log2, int ssX, int ssY) => KeptAt + ((64 + (128 >> (ssX + ssY))) << (2 * log2));

    /// <summary>The luma and chroma intra modes (PREDICTION_MODE 0 .. 9).</summary>
    private const int Modes = 10;

    /// <summary>
    /// Whether the block in <paramref name="row"/> (of blocks of its size) is meant by <paramref name="rows"/>: bits 0 and 1 choose rows, bits 2 and 3 rows of blocks twice
    /// as large, each 0: all, 1: the even ones, 2: the odd ones. On an anti-diagonal the even rows have the first quarters of the larger blocks, or the odd ones the last.
    /// </summary>
    internal static bool InTurn(int row, int rows)
    {
        int own = rows & 3, larger = rows >> 2;
        return (own == 0 | (row & 1) == own - 1) & (larger == 0 | ((row >> 1) & 1) == larger - 1);
    }

    /// <summary>
    /// Thread i: the i-th block of 8 &lt;&lt; <paramref name="log2"/> pixels (2: 32x32, 3: 64x64) on their anti-diagonal <paramref name="diag"/> (row + column), of those
    /// <paramref name="rows"/> means (<see cref="InTurn"/>), when it lies inside the picture's 8 pixel grid and its quarters are of one segment (by activity: of any, see <see cref="Vp9Segments"/>). A 64x64 block is only tried over four of 32x32: its transforms
    /// are no larger than theirs, so it can save no more than their syntax. In inter frames only where every quarter has intra modes. <paramref name="costs"/>, two a 16x16 position: in, [2 * position] what it costs
    /// (<see cref="Vp9IntraEncodeKernels.IntraWaveKernel"/>); [2 * an area's first position + 1] what the 32x32 area costs, for log2 3.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void LargeIntraKernel(Index1D i, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> scratch, int diag, int rows, int log2) =>
        LargeIntra<Vp9Bits8>(i, pool, src, a, t, ctx, mi, sbBuf, levels, costs, scratch, diag, rows, log2);

    /// <summary><see cref="LargeIntraKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void LargeIntra<TB>(Index1D i, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> scratch, int diag, int rows, int log2) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], grid = a[Vp9RArg.GridOffset], sbCols = a[Vp9RArg.SbCols];
        int side = 1 << log2, rMin = diag - ((miCols - 1) >> log2);
        if (rMin < 0) rMin = 0;
        int blockRow = rMin + i, miRow = blockRow << log2, miCol = (diag - blockRow) << log2;
        bool live = miCol >= 0 & miRow + side <= miRows & miCol + side <= miCols & InTurn(blockRow, rows);
        if (!live) return;

        int cols16 = (miCols + 1) >> 1, first = (miRow >> 1) * cols16 + (miCol >> 1), rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
        int wholeSize = 3 + 3 * log2, second = log2 - 2;   // BLOCK_32X32 9, BLOCK_64X64 12; the halves' are 1 and 2 less
        int tileMiCol = Vp9ReconKernels.TileColStart(miCol, miCols, a[Vp9RArg.Log2TileCols]);
        int areaAbove = -1, areaLeft = -1;
        if (miRow != 0) areaAbove = mi[grid + rec - miCols];
        if (miCol > tileMiCol) areaLeft = mi[grid + rec - 1];
        int segment = Vp9InterEncodeKernels.SegmentOf(a, mi, miRow, miCol, log2 - 1), own = Vp9IArg.Segments + segment * Vp9IArg.SegmentStride, worth = a[own + Vp9IArg.IntraLambda];
        bool key = a[Vp9IArg.Key] != 0, run = true, joins = Vp9InterEncodeKernels.JoinsSegments(a, mi);
        long lambda = worth, least = 0;
        for (int q = 0; q < 4; q++)
        {
            int row = miRow + (q >> 1) * (side >> 1), col = miCol + (q & 1) * (side >> 1), part = row * miCols + col;
            int its = Vp9InterEncodeKernels.SegmentOf(a, mi, row, col, log2 - 2);
            run &= (joins | its == segment) & mi[grid + part] == part & mi[part * Vp9Mi.Stride + Vp9Mi.Ref0] == Vp9Mi.IntraFrame;
            if (log2 == 3) run &= mi[part * Vp9Mi.Stride + Vp9Mi.SbType] == wholeSize - 3;
            least += Vp9InterEncodeKernels.Exchange(costs[2 * ((row >> 1) * cols16 + (col >> 1)) + second], worth, a[Vp9IArg.Segments + its * Vp9IArg.SegmentStride + Vp9IArg.IntraLambda]);
        }
        if (!run & !key) return;   // an area with inter blocks: nothing larger is tried around it either
        least += (lambda * Vp9EncodeCost.Partition(t, ctx, mi, key, log2, 3, areaAbove, areaLeft, miRow, miCol, miRows, miCols)) >> 9;
        costs[2 * first + 1] = least;
        if (!run) return;

        // the same function-scope arrays as in Vp9IntraEncodeKernels.IntraWaveKernel; the 32x32 transform works in the scratch buffer
        var residual = LocalMemory.Allocate<short>(256);
        var coefs = LocalMemory.Allocate<int>(256 + 256 + 32);

        int scratchAt = i * ThreadInts(log2, a[Vp9RArg.SsX], a[Vp9RArg.SsY]), workAt = scratchAt + WorkAt, dqAt = scratchAt + DqAt, cellsAt = scratchAt + CellsAt;
        Pixels<TB>(pool, a, scratch, scratchAt + KeptAt, miRow, miCol, side, keep: true);
        for (int k = 0; k < Vp9Mi.Stride; k++) scratch[scratchAt + RecordAt + k] = mi[b + k];
        bool lossless = a[Vp9RArg.Lossless] != 0;   // then every transform is 4x4
        int zbin = a[Vp9IArg.IntraZbinQ7], round = a[Vp9IArg.IntraRoundQ7], depth = a[Vp9RArg.BitDepth];
        int tb = ((miRow >> 3) * sbCols + (miCol >> 3)) * Vp9PLayout.SbStride;
        // A try ends where it costs more than the best so far. Not to the bit: a block without any level codes no end-of-block symbols, which its tries still count.
        long slack = lambda << (lossless ? 9 : 6);
        // what each block of a shape got: luma's mode, chroma's (4 bits), the transform size (4), whether it has a level
        int bestShape = Vp9InterEncodeKernels.Quarters, best0 = 0, best1 = 0, wholeModes = 0;
        for (int stage = 0; stage < 4; stage++)   // one block, one half above the other, side by side; then the best for good
        {
            bool write = stage == 3, go = stage == 0 | a[Vp9IArg.RectangularIntra] != 0;
            int shape = stage == 0 ? Vp9InterEncodeKernels.Whole : stage == 1 ? Vp9InterEncodeKernels.Rows : Vp9InterEncodeKernels.Columns;
            if (write)
            {
                go = bestShape != Vp9InterEncodeKernels.Quarters;
                shape = bestShape;
            }
            bool rowsOf2 = shape == Vp9InterEncodeKernels.Rows, columnsOf2 = shape == Vp9InterEncodeKernels.Columns, two = rowsOf2 | columnsOf2;
            int parts = two ? 2 : 1, node = rowsOf2 ? 1 : columnsOf2 ? 2 : 0, bsize = wholeSize - node;   // the partitions NONE 0, HORZ 1, VERT 2
            int wide = columnsOf2 ? side >> 1 : side, high = rowsOf2 ? side >> 1 : side, bwl = columnsOf2 ? log2 : log2 + 1;
            int maxTx = lossless ? 0 : t[Vp9T.MaxTxsizeLookup + bsize], sizes = a[Vp9IArg.TxSelect] != 0 & !lossless ? 2 : 1;
            long total = 0;
            if (go & !write) total = (lambda * Vp9EncodeCost.Partition(t, ctx, mi, key, log2, node, areaAbove, areaLeft, miRow, miCol, miRows, miCols)) >> 9;
            int now0 = write ? best0 : 0, now1 = write ? best1 : 0;
            int lumaMode = 0, uvMode = 0, blockTx = 0, any = 0, e = 0;
            long coded = 0, skipped = 0, limit = 0;   // the block's cost, with its levels and without any; what it may cost
            // For each block: luma's mode and transform size, chroma's mode; then luma and chroma with those: what the block after it predicts from, or for good.
            for (int step = 0; step < 4 * parts; step++)
            {
                int half = step >> 2, pass = step & 3;
                bool luma = (pass & 1) == 0, given = pass >= 2;
                if (go & (write ? given : !given | half + 1 < parts))
                {
                    int hRow = miRow, hCol = miCol;
                    if (half == 1 & rowsOf2) hRow += side >> 1;
                    if (half == 1 & columnsOf2) hCol += side >> 1;
                    int hRec = hRow * miCols + hCol, above = areaAbove, left = areaLeft;
                    if (half == 1)
                    {
                        // the first half's record is at the area's first unit, borrowed or its own
                        if (rowsOf2) above = rec;
                        else if (hRow != 0) above = mi[grid + hRec - miCols];
                        if (columnsOf2) left = rec;
                        else if (hCol > tileMiCol) left = mi[grid + hRec - 1];
                    }
                    if (pass == 0)
                    {
                        coded = 0;
                        if (!key) coded = (lambda * Vp9EncodeCost.Bit(t, 0, ctx[Vp9Ctx.IntraInter + Vp9ParseContexts.IntraInterContext(mi, above, left)])) >> 9;
                        skipped = coded;
                        any = 0;
                        limit = least - total + slack;
                    }
                    if (write & pass == 2)
                    {
                        int choice = half == 0 ? now0 : now1, at = hRec * Vp9Mi.Stride;
                        lumaMode = choice & 15;
                        uvMode = choice >> 4 & 15;
                        blockTx = choice >> 8 & 15;
                        Vp9InterEncodeKernels.WriteBlock(a, mi, sbBuf, hRow, hCol, wide, high, Vp9Mi.IntraFrame, 0);
                        mi[at + Vp9Mi.Mode] = lumaMode;
                        mi[at + Vp9Mi.UvMode] = uvMode;
                        mi[at + Vp9Mi.TxSize] = blockTx;
                        mi[at + Vp9Mi.Skip] = choice >> 12 == 0 ? 1 : 0;
                        e = tb + Vp9PLayout.SbBlocks + mi[at + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
                    }
                    int meant = -1;   // the modes to try, as bits
                    if (two & !given)
                    {
                        meant = 1 << (luma ? wholeModes & 15 : wholeModes >> 4);
                        for (int k = 0; k < wide * high; k++)
                        {
                            int block = mi[grid + hRec + k / wide * miCols + k % wide] * Vp9Mi.Stride;
                            meant |= 1 << mi[block + (luma ? Vp9Mi.Mode : Vp9Mi.UvMode)];
                        }
                    }
                    int toTop = -(hRow * 64), toBottom = (miRows - high - hRow) * 64, toLeft = -(hCol * 64), toRight = (miCols - wide - hCol) * 64;
                    int chroma = luma ? 0 : 1, sx = 0, sy = 0;
                    if (!luma)
                    {
                        sx = a[Vp9RArg.SsX];
                        sy = a[Vp9RArg.SsY];
                    }
                    int bx4 = (hCol * 2) >> sx, by4 = (hRow * 2) >> sy, inX4 = bx4 - ((miCol * 2) >> sx), inY4 = by4 - ((miRow * 2) >> sy);   // in the picture, in the area
                    int dcQ = a[own + (luma ? Vp9IArg.YDc : Vp9IArg.UvDc)], acQ = a[own + (luma ? Vp9IArg.YAc : Vp9IArg.UvAc)];
                    int txCtx = Vp9ParseContexts.TxSizeContext(mi, above, left, maxTx), modeProbs;
                    if (!luma) modeProbs = (key ? Vp9T.KfUvModeProb : Vp9Ctx.UvMode) + lumaMode * 9;
                    else if (key) modeProbs = Vp9ParseKernels.KfYModeProbs(mi, hRec, above, left, 0);
                    else modeProbs = Vp9Ctx.YMode + t[Vp9T.SizeGroupLookup + bsize] * 9;
                    int rounds = given ? 1 : luma ? Modes * sizes : Modes;
                    long best = limit, bestSkipped = 0;
                    int bestMode = 0, bestTx = maxTx, bestAny = 0;
                    bool found = false;
                    for (int m = 0; m < rounds; m++)
                    {
                        int size = m / Modes, mode = given ? (luma ? lumaMode : uvMode) : m - size * Modes, tx = blockTx;
                        bool tries = given | (meant >> mode & 1) != 0;
                        if (luma & !given) tx = maxTx - size;
                        int tried = tx;
                        if (!luma) tx = t[Vp9T.UvTxsizeLookup + ((bsize * 4 + blockTx) * 2 + sx) * 2 + sy];
                        int n = 4 << tx, count = n * n, across = (wide * 8 >> sx) / n, blocks = across * ((high * 8 >> sy) / n), jobs = luma ? blocks : 2 * blocks;
                        int type = 0, some = 0;
                        if (luma & tx < 3 & !lossless) type = t[Vp9T.IntraModeToTxTypeLookup + mode];
                        long cost = 0;
                        if (!given)
                        {
                            int price = Vp9EncodeCost.Mode(t, ctx, modeProbs, key, mode);
                            if (luma & sizes > 1) price += Vp9EncodeCost.TxSize(t, ctx, maxTx, txCtx, tried);
                            cost = (lambda * price) >> 9;
                        }
                        long none = cost;
                        for (int job = 0; job < jobs & tries & (given | cost < best); job++)
                        {
                            int plane = luma ? 0 : job < blocks ? 1 : 2, k = job < blocks ? job : job - blocks;
                            int down = k / across, right = k - down * across, x4 = right << tx, y4 = down << tx;
                            int stride = a[Vp9RArg.Cur + plane * 4 + 1], at = (by4 + y4) * 4 * stride + (bx4 + x4) * 4;
                            int dstAt = a[Vp9RArg.Cur + plane * 4] + at, srcAt = a[Vp9IArg.SrcY + plane] + at;
                            Vp9IntraPred.Predict<TB>(bwl - sx, tx, mode, x4, y4, hRow != 0, hCol > tileMiCol, toLeft, toTop, toRight, toBottom, sx, sy,
                                a[Vp9RArg.Cur + plane * 4 + 2], a[Vp9RArg.Cur + plane * 4 + 3], pool, dstAt, stride, scratch, scratchAt, depth);
                            // no residual past the picture's edge: no decoder shows it
                            int insideW = ((a[Vp9MArg.Width] + sx) >> sx) - (bx4 + x4) * 4, insideH = ((a[Vp9MArg.Height] + sy) >> sy) - (by4 + y4) * 4;
                            for (int r = 0; r < n; r++)
                                for (int c = 0; c < n; c++)
                                {
                                    int off = 0;
                                    if (r < insideH & c < insideW) off = default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(pool, dstAt + r * stride + c);
                                    if (tx == 3) scratch[workAt + r * n + c] = off;
                                    else residual[r * n + c] = (short)off;
                                }
                            if (tx == 3) Vp9LargeBlockKernels.Transform(scratch, t, workAt, 32);
                            else
                            {
                                Vp9EncodeCost.Forward(residual, coefs, tx, type, lossless);
                                for (int j = 0; j < count; j++) scratch[workAt + j] = coefs[j];
                            }
                            // the first coefficient's context: from the area's own cells, and at its upper and left edges from the blocks there
                            int cells = cellsAt + plane * 256, cellX = inX4 + x4, cellY = inY4 + y4, units = 1 << tx, aboveSet = 0, leftSet = 0, outside = 0;
                            if (cellY == 0) outside = 1;
                            else
                                for (int c = 0; c < units; c++) aboveSet |= scratch[cells + (cellY - 1) * 16 + cellX + c];
                            if (cellX == 0) outside |= 2;
                            else
                                for (int r = 0; r < units; r++) leftSet |= scratch[cells + (cellY + r) * 16 + cellX - 1];
                            int start = aboveSet + leftSet
                                + Vp9BlockSymbols.CoefContext(mi, sbBuf, t, plane, tx, bx4 + x4, by4 + y4, sx, sy, miCols, miRows, sbCols, grid, tileMiCol, outside);
                            cost += Vp9EncodeCost.Levels(scratch.SubView(workAt, 1024), ctx, t, tx, Vp9PScan.Offset(tx, type), tx * 4 + chroma * 2, start, dcQ, acQ, zbin, round, lambda,
                                depth, lossless, out int eob, out long nothing);
                            for (int c = 0; c < units * units; c++) scratch[cells + (cellY + (c >> tx)) * 16 + cellX + (c & (units - 1))] = eob > 0 ? 1 : 0;
                            some |= eob;
                            none += nothing;
                            if (write)
                            {
                                sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane] + k] = eob;
                                int levelsAt = sbBuf[e + Vp9PLayout.BlkDqY + plane] + k * count;
                                for (int j = 0; j < count; j++) levels[levelsAt + j] = (short)scratch[workAt + j];
                            }
                            // the reconstruction: for good, or for the plane's next transform block to predict from
                            if (eob > 0 & (given | k + 1 < blocks))
                            {
                                for (int j = 0; j < count; j++)
                                {
                                    int level = scratch[workAt + j], magnitude = (level < 0 ? -level : level) * (j == 0 ? dcQ : acQ);
                                    if (tx == 3) magnitude >>= 1;   // vp9_decode_block_tokens: (val * dqv) >> dq_shift, then the sign
                                    scratch[dqAt + j] = level < 0 ? -magnitude : magnitude;
                                }
                                default(TB).ItxAdd(scratch, dqAt, tx, type, lossless, eob, pool, dstAt, stride, scratch, scratchAt, depth);
                            }
                        }
                        if (!given & tries & cost < best)
                        {
                            best = cost;
                            bestSkipped = none;
                            bestMode = mode;
                            bestTx = tried;
                            bestAny = some;
                            found = true;
                        }
                    }
                    if (!given)
                    {
                        if (luma)
                        {
                            lumaMode = bestMode;
                            blockTx = bestTx;
                        }
                        else uvMode = bestMode;
                        limit -= best;
                        coded += best;
                        skipped += bestSkipped;
                        any |= bestAny;
                        go = found;
                        if (go & !luma)
                        {
                            int skip = any == 0 ? 1 : 0, choice = lumaMode | uvMode << 4 | blockTx << 8 | (1 - skip) << 12;
                            total += (skip != 0 ? skipped : coded) + ((lambda * Vp9EncodeCost.Bit(t, skip, ctx[Vp9Ctx.Skip + Vp9ParseContexts.SkipContext(mi, above, left)])) >> 9);
                            if (half == 0) now0 = choice;
                            else now1 = choice;
                            if (!two) wholeModes = choice & 255;
                            go = total < least;
                            if (go & half + 1 == parts)
                            {
                                least = total;
                                bestShape = shape;
                                best0 = now0;
                                best1 = now1;
                            }
                        }
                    }
                    else if (!write & !luma)
                    {
                        // what the second half's contexts are made from
                        mi[b + Vp9Mi.SbType] = bsize;
                        mi[b + Vp9Mi.Mode] = lumaMode;
                        mi[b + Vp9Mi.TxSize] = blockTx;
                        mi[b + Vp9Mi.Skip] = any == 0 ? 1 : 0;
                    }
                }
            }
            if (two & !write)
                for (int k = 0; k < Vp9Mi.Stride; k++) mi[b + k] = scratch[scratchAt + RecordAt + k];
        }
        costs[2 * first + 1] = least;
        if (bestShape == Vp9InterEncodeKernels.Quarters) Pixels<TB>(pool, a, scratch, scratchAt + KeptAt, miRow, miCol, side, keep: false);
    }

    /// <summary>The reconstruction of a block of <paramref name="side"/> 8 pixel units, three planes, to the scratch at <paramref name="at"/> (<paramref name="keep"/>), or back.</summary>
    private static void Pixels<TB>(ArrayView<byte> pool, ArrayView<int> a, ArrayView<int> scratch, int at, int miRow, int miCol, int side, bool keep) where TB : struct, IVp9Bits
    {
        for (int plane = 0; plane < 3; plane++)
        {
            int sx = 0, sy = 0;
            if (plane != 0)
            {
                sx = a[Vp9RArg.SsX];
                sy = a[Vp9RArg.SsY];
            }
            int wide = side * 8 >> sx, high = side * 8 >> sy, stride = a[Vp9RArg.Cur + plane * 4 + 1];
            int origin = a[Vp9RArg.Cur + plane * 4] + (miRow * 8 >> sy) * stride + (miCol * 8 >> sx);
            for (int j = 0; j < wide * high; j++)
            {
                int pixel = origin + j / wide * stride + j % wide;
                if (keep) scratch[at + j] = default(TB).Get(pool, pixel);
                else default(TB).Set(pool, pixel, scratch[at + j]);
            }
            at += wide * high;
        }
    }
}

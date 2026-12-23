// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, intra blocks of 32x32 and 64x64 on key frames (Plans/PLAN-VP9-Encoder-Inter-Frames.md, S4 c): once an area's quarters are
// coded, the area as one block, with every mode and with transforms of 32x32 or 16x16. It stays where that costs less than the quarters.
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
    // area of the 32x32 transform; the eobs of luma's or both chroma planes' transform blocks; the quarters' reconstruction.
    private const int DqAt = Vp9RArg.Scratch, WorkAt = DqAt + 1024, EobAt = WorkAt + 2048, KeptAt = EobAt + 512;   // the eobs of luma, or of U and V: 256 a plane at most (4x4 transforms, 4:4:4)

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
    /// <paramref name="rows"/> means (<see cref="InTurn"/>), when it lies inside the picture's 8 pixel grid and its quarters are of one segment. A 64x64 block is only tried over four of 32x32: its transforms
    /// are no larger than theirs, so it can save no more than their syntax. <paramref name="costs"/>, two a 16x16 position: in, [2 * position] what it costs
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
        int bsize = 3 + 3 * log2, second = log2 - 2;   // BLOCK_32X32 9, BLOCK_64X64 12
        int tileMiCol = Vp9ReconKernels.TileColStart(miCol, miCols, a[Vp9RArg.Log2TileCols]);
        int above = -1, left = -1;
        if (miRow != 0) above = mi[grid + rec - miCols];
        if (miCol > tileMiCol) left = mi[grid + rec - 1];
        int segment = mi[b + Vp9Mi.SegmentId], own = Vp9IArg.Of(mi, rec);
        long lambda = a[own + Vp9IArg.IntraLambda], quarters = 0, sides = 0;
        bool run = true;
        for (int q = 0; q < 4; q++)
        {
            int row = miRow + (q >> 1) * (side >> 1), col = miCol + (q & 1) * (side >> 1), part = row * miCols + col;
            run &= mi[part * Vp9Mi.Stride + Vp9Mi.SegmentId] == segment;
            if (log2 == 3) run &= mi[grid + part] == part & mi[part * Vp9Mi.Stride + Vp9Mi.SbType] == bsize - 3;
            quarters += costs[2 * ((row >> 1) * cols16 + (col >> 1)) + second];
        }
        for (int k = 0; k < 2; k++)   // this node's partition: SPLIT for the quarters, NONE for the block
        {
            long price = (lambda * Vp9EncodeCost.Partition(t, ctx, mi, true, log2, k == 0 ? 3 : 0, above, left, miRow, miCol, miRows, miCols)) >> 9;
            if (k == 0) quarters += price;
            else sides = price;
        }
        costs[2 * first + 1] = quarters;
        if (!run) return;

        // the same function-scope arrays as in Vp9IntraEncodeKernels.IntraWaveKernel; the 32x32 transform works in the scratch buffer
        var residual = LocalMemory.Allocate<short>(256);
        var coefs = LocalMemory.Allocate<int>(256 + 256 + 32);

        int scratchAt = i * ThreadInts(log2, a[Vp9RArg.SsX], a[Vp9RArg.SsY]), workAt = scratchAt + WorkAt, dqAt = scratchAt + DqAt, eobAt = scratchAt + EobAt;
        Pixels<TB>(pool, a, scratch, scratchAt + KeptAt, miRow, miCol, side, keep: true);
        bool lossless = a[Vp9RArg.Lossless] != 0;   // then every transform is 4x4
        int maxTx = lossless ? 0 : 3, sizes = a[Vp9IArg.TxSelect] != 0 ? 2 : 1, txCtx = Vp9ParseContexts.TxSizeContext(mi, above, left, maxTx);
        int zbin = a[Vp9IArg.IntraZbinQ7], round = a[Vp9IArg.IntraRoundQ7], depth = a[Vp9RArg.BitDepth];
        int toTop = -(miRow * 64), toBottom = (miRows - side - miRow) * 64, toLeft = -(miCol * 64), toRight = (miCols - side - miCol) * 64;
        int skipProb = ctx[Vp9Ctx.Skip + Vp9ParseContexts.SkipContext(mi, above, left)];
        int lumaProbs = Vp9ParseKernels.KfYModeProbs(mi, rec, above, left, 0);
        int tb = ((miRow >> 3) * sbCols + (miCol >> 3)) * Vp9PLayout.SbStride, e = 0;

        // A try ends where it costs more than the quarters do. Not to the bit: a block without any level codes no end-of-block symbols, which its tries still count.
        long limit = quarters - sides + (lambda << (lossless ? 9 : 6));
        long coded = sides, skipped = sides;   // the block's cost, with its levels and without any
        int lumaMode = 0, uvMode = 0, blockTx = maxTx, any = 0;
        bool go = true;
        for (int pass = 0; pass < 4 & go; pass++)   // luma's mode and transform size, chroma's mode, then luma and chroma for good
        {
            bool luma = (pass & 1) == 0, write = pass >= 2;
            if (pass == 2)
            {
                Vp9InterEncodeKernels.WriteBlock(a, mi, sbBuf, miRow, miCol, side, side, Vp9Mi.IntraFrame, 0);
                mi[b + Vp9Mi.Mode] = lumaMode;
                mi[b + Vp9Mi.UvMode] = uvMode;
                mi[b + Vp9Mi.TxSize] = blockTx;
                mi[b + Vp9Mi.Skip] = any == 0 ? 1 : 0;
                e = tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
            }
            int chroma = luma ? 0 : 1, sx = 0, sy = 0;
            if (!luma)
            {
                sx = a[Vp9RArg.SsX];
                sy = a[Vp9RArg.SsY];
            }
            int bx4 = (miCol * 2) >> sx, by4 = (miRow * 2) >> sy;
            int dcQ = a[own + (luma ? Vp9IArg.YDc : Vp9IArg.UvDc)], acQ = a[own + (luma ? Vp9IArg.YAc : Vp9IArg.UvAc)];
            int modeProbs = luma ? lumaProbs : Vp9T.KfUvModeProb + lumaMode * 9;
            int kept = luma ? lumaMode : uvMode, rounds = write ? 1 : luma ? Modes * sizes : Modes;
            long best = limit, bestSkipped = 0;
            int bestMode = 0, bestTx = maxTx, bestAny = 0;
            bool found = false;
            for (int m = 0; m < rounds; m++)
            {
                int size = m / Modes, mode = write ? kept : m - size * Modes, tx = blockTx;
                if (luma & !write) tx = maxTx - size;
                int tried = tx;
                if (!luma) tx = t[Vp9T.UvTxsizeLookup + ((bsize * 4 + blockTx) * 2 + sx) * 2 + sy];
                int n = 4 << tx, count = n * n, across = (side * 8 >> sx) / n, blocks = across * ((side * 8 >> sy) / n), jobs = luma ? blocks : 2 * blocks;
                int type = 0, some = 0;
                if (luma & tx < 3 & !lossless) type = t[Vp9T.IntraModeToTxTypeLookup + mode];
                long cost = 0;
                if (!write)
                {
                    int price = Vp9EncodeCost.Mode(t, ctx, modeProbs, true, mode);
                    if (luma & sizes > 1) price += Vp9EncodeCost.TxSize(t, ctx, maxTx, txCtx, tried);
                    cost = (lambda * price) >> 9;
                }
                long none = cost;
                for (int job = 0; job < jobs & (write | cost < best); job++)
                {
                    int plane = luma ? 0 : job < blocks ? 1 : 2, k = job < blocks ? job : job - blocks;
                    int down = k / across, right = k - down * across, x4 = right << tx, y4 = down << tx;
                    int stride = a[Vp9RArg.Cur + plane * 4 + 1], at = (by4 + y4) * 4 * stride + (bx4 + x4) * 4;
                    int dstAt = a[Vp9RArg.Cur + plane * 4] + at, srcAt = a[Vp9IArg.SrcY + plane] + at;
                    Vp9IntraPred.Predict<TB>(log2 + 1 - sx, tx, mode, x4, y4, miRow != 0, miCol > tileMiCol, toLeft, toTop, toRight, toBottom, sx, sy,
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
                    // the first coefficient's context: from this block's own eobs, and at its upper and left edges from the blocks there
                    int aboveSet = 0, leftSet = 0, outside = 0;
                    if (down == 0) outside = 1;
                    else if (scratch[eobAt + job - across] > 0) aboveSet = 1;
                    if (right == 0) outside |= 2;
                    else if (scratch[eobAt + job - 1] > 0) leftSet = 1;
                    int start = aboveSet + leftSet
                        + Vp9BlockSymbols.CoefContext(mi, sbBuf, t, plane, tx, bx4 + x4, by4 + y4, sx, sy, miCols, miRows, sbCols, grid, tileMiCol, outside);
                    cost += Vp9EncodeCost.Levels(scratch.SubView(workAt, 1024), ctx, t, tx, Vp9PScan.Offset(tx, type), tx * 4 + chroma * 2, start, dcQ, acQ, zbin, round, lambda,
                        depth, lossless, out int eob, out long nothing);
                    scratch[eobAt + job] = eob;
                    some |= eob;
                    none += nothing;
                    if (write)
                    {
                        sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane] + k] = eob;
                        int levelsAt = sbBuf[e + Vp9PLayout.BlkDqY + plane] + k * count;
                        for (int j = 0; j < count; j++) levels[levelsAt + j] = (short)scratch[workAt + j];
                    }
                    // the reconstruction: for good, or for the plane's next transform block to predict from
                    if (eob > 0 & (write | k + 1 < blocks))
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
                if (!write & cost < best)
                {
                    best = cost;
                    bestSkipped = none;
                    bestMode = mode;
                    bestTx = tried;
                    bestAny = some;
                    found = true;
                }
            }
            if (!write)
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
                    int skip = any == 0 ? 1 : 0;
                    long whole = coded;
                    if (skip != 0) whole = skipped;
                    whole += (lambda * Vp9EncodeCost.Bit(t, skip, skipProb)) >> 9;
                    go = whole < quarters;
                    if (go) costs[2 * first + 1] = whole;
                }
                if (!go) Pixels<TB>(pool, a, scratch, scratchAt + KeptAt, miRow, miCol, side, keep: false);
            }
        }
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

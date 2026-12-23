// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, inter blocks of 32x32 and 64x64 (Plans/PLAN-VP9-Encoder-Inter-Frames.md, S4 b): after the 16x16 positions have their
// blocks, levels and costs, and before the residual is added (the frame buffer still holds the prediction). Four 16x16 blocks with one
// reference, vector, filter and segment become a 32x32 block, four of those a 64x64 block, where that costs less: one block's syntax, transforms of 32x32 or 16x16.
//
// Two launches a size. The first only reads what other blocks have (their vectors and sizes, for the prices) and decides; the second
// writes the chosen blocks: records, grid, table, levels, eobs. In one launch a block would read a neighbour that is just being written.
//
// The transform here is a DCT as the sum it is: one small loop for every size, in a buffer (two 32x32 areas a thread are too much for
// function-scope arrays). No decoder repeats a forward transform, so it needs no particular rounding.

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9LargeBlockKernels
{
    /// <summary>Work ints of one thread: two areas of 32x32, then the eobs of a plane's transform blocks (at most 16; 256 of 4x4 in a lossless 64x64 block).</summary>
    public const int ThreadInts = 2 * 1024 + 256;

    /// <summary>
    /// Thread = a block of 8 &lt;&lt; <paramref name="log2"/> pixels (2: 32x32, 3: 64x64; launch ((miCols - 1) >> log2) + 1 across, rows likewise), when it lies inside the
    /// picture's 8 pixel grid and its quarters are one inter block each, all of the same references, vectors, filter and segment. <paramref name="apply"/> 0: decide; 1: write what was decided.
    /// <paramref name="costs"/>, two a 16x16 position: in, at log2 2, [2 * position] what its blocks cost; between the launches [2 * the first position] the decision
    /// (0: stays, else the transform size + 1); [2 * the first position + 1] what a 32x32 area costs, for log2 3.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void LargeKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> dq, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> work, int log2, int apply) =>
        Large<Vp9Bits8>(index, pool, src, a, t, ctx, mi, sbBuf, dq, levels, costs, work, log2, apply);

    /// <summary><see cref="LargeKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Large<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> dq, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> work, int log2, int apply) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], grid = a[Vp9RArg.GridOffset];
        int side = 1 << log2, cols = ((miCols - 1) >> log2) + 1, cols16 = (miCols + 1) >> 1;
        int unit = index, blockRow = unit / cols, miRow = blockRow << log2, miCol = (unit - blockRow * cols) << log2;
        bool inside = miRow + side <= miRows & miCol + side <= miCols;
        if (!inside) return;
        int first = (miRow >> 1) * cols16 + (miCol >> 1), rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
        int bsize = 3 + 3 * log2, mv = mi[b + Vp9Mi.Mv0], filter = mi[b + Vp9Mi.Interp], reference = mi[b + Vp9Mi.Ref0];   // BLOCK_32X32 9, BLOCK_64X64 12
        int reference1 = mi[b + Vp9Mi.Ref1], mv1 = mi[b + Vp9Mi.Mv1];
        int segment = mi[b + Vp9Mi.SegmentId], own = Vp9IArg.Of(mi, rec);
        long lambda = a[own + Vp9IArg.InterLambda], quarters = 0, sides = 0;
        bool write = apply != 0, select = a[Vp9IArg.TxSelect] != 0, lossless = a[Vp9RArg.Lossless] != 0, run;
        int maxTx = lossless ? 0 : 3, bestTx = maxTx;   // lossless frames have only 4x4 transforms
        if (write)
        {
            int choice = (int)costs[2 * first];
            run = choice != 0;
            bestTx = choice - 1;
        }
        else
        {
            run = reference > Vp9Mi.IntraFrame;
            for (int q = 0; q < 4; q++)
            {
                int row = miRow + (q >> 1) * (side >> 1), col = miCol + (q & 1) * (side >> 1), part = row * miCols + col, pb = part * Vp9Mi.Stride;
                run &= mi[grid + part] == part & mi[pb + Vp9Mi.SbType] == bsize - 3 & mi[pb + Vp9Mi.Ref0] == reference & mi[pb + Vp9Mi.Mv0] == mv
                    & mi[pb + Vp9Mi.Ref1] == reference1 & mi[pb + Vp9Mi.Mv1] == mv1 & mi[pb + Vp9Mi.Interp] == filter & mi[pb + Vp9Mi.SegmentId] == segment;
                quarters += costs[2 * ((row >> 1) * cols16 + (col >> 1)) + (log2 == 2 ? 0 : 1)];
            }
            int above = -1, left = -1;
            if (miRow != 0) above = mi[grid + rec - miCols];
            if (miCol != 0) left = mi[grid + rec - 1];
            for (int k = 0; k < 2; k++)   // this node's partition: SPLIT for the quarters, NONE for the block
            {
                long price = (lambda * Vp9EncodeCost.Partition(t, ctx, mi, false, log2, k == 0 ? 3 : 0, above, left, miRow, miCol, miRows, miCols)) >> 9;
                if (k == 0) quarters += price;
                else sides = price;
            }
            if (run) sides += (lambda * Vp9EncodeCost.InterMode(t, ctx, mi, reference, reference1, Vp9EncodeCost.Pair(a, reference, reference1), false, mv, mv1,
                a[Vp9IArg.FilterSelect] != 0 ? filter : -1, above, left, a[Vp9MArg.VectorFlags] != 0)) >> 9;
            else
            {
                costs[2 * first] = 0;
                costs[2 * first + 1] = quarters;
            }
        }
        if (!run) return;

        int tb = ((miRow >> 3) * a[Vp9RArg.SbCols] + (miCol >> 3)) * Vp9PLayout.SbStride, e = 0;
        if (write)
        {
            Vp9InterEncodeKernels.WriteBlock(a, mi, sbBuf, miRow, miCol, side, side, reference, mv, filter, reference1, mv1);
            e = tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
        }
        int zbin = a[Vp9IArg.ZbinQ7], round = a[Vp9IArg.RoundQ7];
        int areaAt = unit * ThreadInts, eobAt = areaAt + 2048, any = 0;
        long best = long.MaxValue, coded = 0, skipped = 0;
        for (int m = write | !select ? 2 : 0; m < 3; m++)   // luma with 32x32 and with 16x16 transforms, then every plane with the better one
        {
            bool all = m == 2;
            int blockTx = all ? bestTx : 3 - m;
            long cost = 0;
            if (select) cost = (lambda * Vp9EncodeCost.TxSize(t, ctx, 3, 1, blockTx)) >> 9;
            for (int plane = 0; plane < (all ? 3 : 1); plane++)
            {
                int chroma = plane == 0 ? 0 : 1, sx = 0, sy = 0, tx = blockTx;
                if (plane != 0)
                {
                    sx = a[Vp9RArg.SsX];
                    sy = a[Vp9RArg.SsY];
                    tx = t[Vp9T.UvTxsizeLookup + ((bsize * 4 + blockTx) * 2 + sx) * 2 + sy];
                }
                int n = 4 << tx, count = n * n, across = (side * 8 >> sx) / n, blocks = across * ((side * 8 >> sy) / n);
                int dcQ = a[own + (plane == 0 ? Vp9IArg.YDc : Vp9IArg.UvDc)], acQ = a[own + (plane == 0 ? Vp9IArg.YAc : Vp9IArg.UvAc)];
                int stride = a[Vp9RArg.Cur + plane * 4 + 1];
                for (int k = 0; k < blocks & cost < best; k++)
                {
                    int down = k / across, right = k - down * across;
                    int x = (miCol * 8 >> sx) + right * n, y = (miRow * 8 >> sy) + down * n, at = y * stride + x;
                    int predAt = a[Vp9RArg.Cur + plane * 4] + at, srcAt = a[Vp9IArg.SrcY + plane] + at;
                    // no residual past the picture's edge (Vp9InterEncodeKernels.ForwardKernel)
                    int insideW = ((a[Vp9MArg.Width] + sx) >> sx) - x, insideH = ((a[Vp9MArg.Height] + sy) >> sy) - y;
                    for (int r = 0; r < n; r++)
                        for (int c = 0; c < n; c++)
                            work[areaAt + r * n + c] = r < insideH & c < insideW ? default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(pool, predAt + r * stride + c) : 0;
                    if (lossless) Vp9ForwardWht4x4Gpu.TransformInPlace(work, areaAt);
                    else Transform(work, t, areaAt, n);
                    int aboveSet = 1, leftSet = 0;   // outside the block: one of the two, as its middle case
                    if (down > 0) aboveSet = work[eobAt + k - across] > 0 ? 1 : 0;
                    if (right > 0) leftSet = work[eobAt + k - 1] > 0 ? 1 : 0;
                    cost += Vp9EncodeCost.Levels(work.SubView(areaAt, 1024), ctx, t, tx, Vp9PScan.Offset(tx, 0), tx * 4 + chroma * 2 + 1, aboveSet + leftSet, dcQ, acQ,
                        zbin, round, lambda, a[Vp9RArg.BitDepth], lossless, out int eob, out long nothing);
                    work[eobAt + k] = eob;
                    if (all)
                    {
                        any |= eob;
                        skipped += nothing;
                    }
                    if (write)
                    {
                        sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane] + k] = eob;
                        int dqAt = sbBuf[e + Vp9PLayout.BlkDqY + plane] + k * count;
                        for (int i = 0; i < count; i++)
                        {
                            int level = work[areaAt + i], magnitude = (level < 0 ? -level : level) * (i == 0 ? dcQ : acQ);
                            if (tx == 3) magnitude >>= 1;   // vp9_decode_block_tokens: (val * dqv) >> dq_shift, then the sign
                            levels[dqAt + i] = (short)level;
                            dq[dqAt + i] = level < 0 ? -magnitude : magnitude;
                        }
                    }
                }
            }
            if (all) coded = cost;
            else if (cost < best)
            {
                best = cost;
                bestTx = blockTx;
            }
            if (m == 1) best = long.MaxValue;   // the last round is not cut short
        }
        int skipProb = ctx[Vp9Ctx.Skip + 1];
        skipped += (lambda * Vp9EncodeCost.Bit(t, 1, skipProb)) >> 9;
        coded += (lambda * Vp9EncodeCost.Bit(t, 0, skipProb)) >> 9;
        bool skip = any == 0 | skipped <= coded | a[own + Vp9IArg.Still] != 0;
        if (write)
        {
            mi[b + Vp9Mi.Skip] = skip ? 1 : 0;
            mi[b + Vp9Mi.TxSize] = skip ? maxTx : bestTx;   // a skipped block codes no size: decoders take the largest
        }
        else
        {
            long whole = (skip ? skipped : coded) + sides;
            bool better = whole < quarters;
            costs[2 * first] = better ? bestTx + 1 : 0;
            costs[2 * first + 1] = better ? whole : quarters;
        }
    }

    /// <summary>
    /// The DCT of the <paramref name="n"/> x <paramref name="n"/> residual (16 or 32, raster) at <paramref name="at"/>, in place, through the 1024 ints after it: 8 times
    /// the orthonormal transform, as the smaller ones here have it. (VP9's own 32x32 coefficients are half of that, and so is what a level stands for.)
    /// </summary>
    internal static void Transform(ArrayView<int> work, ArrayView<int> t, int at, int n)
    {
        int step = 32 / n;
        for (int pass = 0; pass < 2; pass++)   // the columns, then the rows
            for (int line = 0; line < n; line++)
                for (int u = 0; u < n; u++)
                {
                    int high = 0, low = 0;
                    for (int k = 0; k < n; k++)
                    {
                        // 16384 cos((2k + 1) u pi / 2n), the first frequency's 1 / sqrt(2)
                        int c = t[Vp9EncT.Cosine + (u == 0 ? 16 : ((2 * k + 1) * u * step) & 127)];
                        int v = pass == 0 ? work[at + k * n + line] : work[at + 1024 + line * n + k];
                        // the rows' inputs have 18 bits, 22 with 12-bit samples: their products are summed in two parts, so that each sum fits 32
                        high += (v >> 9) * c;
                        low += (v & 511) * c;
                    }
                    // four fraction bits after the columns, none after the rows
                    if (pass == 0) work[at + 1024 + u * n + line] = ((high << 9) + low + 512) >> 10;
                    else work[at + line * n + u] = (high + (low >> 9) + (n == 32 ? 512 : 256)) >> (n == 32 ? 10 : 9);
                }
    }
}

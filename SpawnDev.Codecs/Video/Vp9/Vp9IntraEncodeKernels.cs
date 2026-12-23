// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, the intra blocks (Plans/PLAN-VP9-Encoder-Inter-Frames.md): each block's luma and chroma mode by what it costs, then
// its levels and its reconstruction, in the frame buffer the next blocks predict from.
//
// Intra prediction reads the reconstructed pixels above and left of a block (VP9 takes pixels above right only inside the block),
// and a mode's price and the coefficient contexts read the blocks above and left: one launch per anti-diagonal of 16x16 positions,
// one thread per block. The prediction, the inverse transform and the contexts are the decoder's own code, so the reconstruction
// is what any decoder makes of the bitstream.
//
// The choice: for every mode the prediction, the forward transform of the residual with the mode's transform type (DCT / ADST per
// direction; chroma always DCT), the quantizer, and D + lambda R: D the squared error of the coefficients, R the price of the mode
// and of the tokens with the frame's probabilities. Then the best one again, kept.

using ILGPU;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9IntraEncodeKernels
{
    /// <summary>Scratch ints of one thread: the decoder's transform and edge scratch, then a transform block's dequantized coefficients.</summary>
    public const int ThreadInts = Vp9RArg.Scratch + 256;

    /// <summary>The luma and chroma intra modes (PREDICTION_MODE 0 .. 9).</summary>
    private const int Modes = 10;

    /// <summary>
    /// Thread i: the i-th 16x16 position of anti-diagonal <paramref name="diag"/> (row + col = diag, rows from the top), when its block is an intra block. Writes
    /// its modes, levels, eobs and skip flag, and its reconstruction into <paramref name="pool"/>. <paramref name="t"/>: <see cref="Vp9EncT.Tables"/>;
    /// <paramref name="ctx"/>: the frame's probabilities.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraWaveKernel(Index1D i, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<short> levels, ArrayView<int> scratch, int diag)
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        int leafCols = (miCols + 1) >> 1, leafRows = (miRows + 1) >> 1;
        int rMin = diag - (leafCols - 1);
        if (rMin < 0) rMin = 0;
        int leafRow = rMin + i, leafCol = diag - leafRow;
        bool live = leafRow < leafRows & leafCol >= 0;
        int miRow = leafRow * 2, miCol = leafCol * 2, rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
        if (live) live = mi[b + Vp9Mi.Ref0] == Vp9Mi.IntraFrame;
        if (!live) return;

        // 2688 bytes of function-scope arrays per thread (see Vp9InterEncodeKernels.ForwardKernel): the residual; the coefficients, then the
        // forward transform's two work areas
        var residual = LocalMemory.Allocate<short>(256);
        var coefs = LocalMemory.Allocate<int>(256 + 256 + 32);

        bool key = a[Vp9IArg.Key] != 0;
        int bsize = mi[b + Vp9Mi.SbType], grid = a[Vp9RArg.GridOffset], sbCols = a[Vp9RArg.SbCols];
        int wide = t[Vp9T.Num8x8BlocksWideLookup + bsize], high = t[Vp9T.Num8x8BlocksHighLookup + bsize];
        int toTop = -(miRow * 64), toBottom = (miRows - high - miRow) * 64, toLeft = -(miCol * 64), toRight = (miCols - wide - miCol) * 64;
        int tileMiCol = Vp9ReconKernels.TileColStart(miCol, miCols, a[Vp9RArg.Log2TileCols]);
        int above = -1, left = -1;
        if (miRow != 0) above = mi[grid + rec - miCols];
        if (miCol > tileMiCol) left = mi[grid + rec - 1];
        int tb = ((miRow >> 3) * sbCols + (miCol >> 3)) * Vp9PLayout.SbStride;
        int e = tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
        int bwl = sbBuf[e + Vp9PLayout.BlkBwl];   // log2 of the width in 4 pixel units
        int scratchAt = i * ThreadInts, dqAt = scratchAt + Vp9RArg.Scratch;
        long lambda = a[Vp9IArg.IntraLambda];
        int zbin = a[Vp9IArg.IntraZbinQ7], round = a[Vp9IArg.IntraRoundQ7];
        mi[b + Vp9Mi.Skip] = 0;   // the second transform block of a plane takes its context from the first one's eob
        int any = 0;
        for (int group = 0; group < 2; group++)   // luma, then U and V with one mode
        {
            bool luma = group == 0;
            int sx = luma ? 0 : a[Vp9RArg.SsX], sy = luma ? 0 : a[Vp9RArg.SsY];
            int tx = Vp9BlockSymbols.PlaneTx(mi, t, b, group, sx, sy), n = 4 << tx, count = n * n;
            int bx4 = (miCol * 2) >> sx, by4 = (miRow * 2) >> sy, rows4 = (high * 2) >> sy;
            int across = Vp9BlockSymbols.TxAcross(t, bsize, tx, sx, bx4, (miCols * 2) >> sx);
            if (rows4 > ((miRows * 2) >> sy) - by4) rows4 = ((miRows * 2) >> sy) - by4;
            int blocks = across * ((rows4 + (1 << tx) - 1) >> tx), jobs = luma ? blocks : 2 * blocks;
            int dcQ = a[luma ? Vp9IArg.DqYDc : Vp9IArg.DqUvDc], acQ = a[luma ? Vp9IArg.DqYAc : Vp9IArg.DqUvAc];
            int modeProbs;
            if (!luma) modeProbs = (key ? Vp9T.KfUvModeProb : Vp9Ctx.UvMode) + mi[b + Vp9Mi.Mode] * 9;
            else if (key) modeProbs = Vp9ParseKernels.KfYModeProbs(mi, rec, above, left, 0);
            else modeProbs = Vp9Ctx.YMode + t[Vp9T.SizeGroupLookup + bsize] * 9;

            long best = long.MaxValue;
            int bestMode = 0;
            for (int m = 0; m <= Modes; m++)
            {
                bool keep = m == Modes;   // the last round: the best mode's, for good
                int mode = keep ? bestMode : m;
                int type = luma ? t[Vp9T.IntraModeToTxTypeLookup + mode] : 0;
                long cost = keep ? 0 : (lambda * ModePrice(t, ctx, modeProbs, key, mode)) >> 9;
                for (int job = 0; job < jobs & (keep | cost < best); job++)
                {
                    int plane = luma ? 0 : job < blocks ? 1 : 2, k = job < blocks ? job : job - blocks;
                    int down = k / across, x4 = bx4 + ((k - down * across) << tx), y4 = by4 + (down << tx);
                    int stride = a[Vp9RArg.Cur + plane * 4 + 1], at = y4 * 4 * stride + x4 * 4;
                    int dstAt = a[Vp9RArg.Cur + plane * 4] + at, srcAt = a[Vp9IArg.SrcY + plane] + at;
                    Vp9IntraPred.Predict<Vp9Bits8>(bwl - sx, tx, mode, x4 - bx4, y4 - by4, miRow != 0, miCol > tileMiCol, toLeft, toTop, toRight, toBottom, sx, sy,
                        a[Vp9RArg.Cur + plane * 4 + 2], a[Vp9RArg.Cur + plane * 4 + 3], pool, dstAt, stride, scratch, scratchAt, 8);
                    // no residual past the picture's edge (as in the inter kernel): no decoder shows it
                    int insideW = ((a[Vp9MArg.Width] + sx) >> sx) - x4 * 4, insideH = ((a[Vp9MArg.Height] + sy) >> sy) - y4 * 4;
                    for (int r = 0; r < n; r++)
                        for (int c = 0; c < n; c++)
                            residual[r * n + c] = r < insideH & c < insideW ? (short)(src[srcAt + r * stride + c] - pool[dstAt + r * stride + c]) : (short)0;
                    Av1ForwardTypedGpu.Forward2d(residual, coefs, 0, 256, 512, n, (type & 1) != 0, type >= 2);
                    long error = 0;
                    for (int j = 0; j < count; j++)
                    {
                        int q = j == 0 ? dcQ : acQ, v = coefs[j], magnitude = v < 0 ? -v : v;
                        int level = Vp9ForwardQuantizerGpu.LevelOf(magnitude, q, zbin, round);
                        long off = magnitude - level * q;
                        error += off * off;
                        coefs[j] = v < 0 ? -level : level;
                    }
                    int scan = Vp9PScan.Offset(tx, type), eob = 0;
                    for (int j = 0; j < count; j++)
                        if (coefs[t[scan + j] & 1023] != 0) eob = j + 1;
                    sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane] + k] = eob;
                    if (keep)
                    {
                        int levelsAt = sbBuf[e + Vp9PLayout.BlkDqY + plane] + k * count;
                        for (int j = 0; j < count; j++) levels[levelsAt + j] = (short)coefs[j];
                        any |= eob;
                    }
                    else
                    {
                        int start = Vp9BlockSymbols.CoefContext(mi, sbBuf, t, plane, tx, x4, y4, sx, sy, miCols, miRows, sbCols, grid, tileMiCol);
                        cost += error + ((lambda * CoefPrice(coefs, ctx, t, tx, scan, (tx * 2 + (luma ? 0 : 1)) * 2, start, eob)) >> 9);
                    }
                    // the reconstruction: for good, or for the plane's next transform block to predict from
                    if (eob > 0 & (keep | k + 1 < blocks))
                    {
                        for (int j = 0; j < count; j++) scratch[dqAt + j] = coefs[j] * (j == 0 ? dcQ : acQ);
                        Vp9Itx.InverseTransformAdd(scratch, dqAt, tx, type, false, eob, pool, dstAt, stride, scratch, scratchAt);
                    }
                }
                if (!keep & cost < best)
                {
                    best = cost;
                    bestMode = mode;
                }
            }
            mi[b + (luma ? Vp9Mi.Mode : Vp9Mi.UvMode)] = bestMode;
        }
        mi[b + Vp9Mi.Skip] = any == 0 ? 1 : 0;
    }

    /// <summary>The price of an intra mode (1/512 bit): its path in vp9_intra_mode_tree with the 9 probabilities at <paramref name="probs"/>, of the tables on key frames.</summary>
    private static int ModePrice(ArrayView<int> t, ArrayView<int> ctx, int probs, bool key, int mode)
    {
        int bits = t[Vp9EncT.ModeTok + mode * 2], price = 0, node = 0;
        for (int k = t[Vp9EncT.ModeTok + mode * 2 + 1] - 1; k >= 0; k--)
        {
            int bit = (bits >> k) & 1, at = probs + (node >> 1), p;
            if (key) p = t[at];
            else p = ctx[at];
            price += t[Vp9EncT.BitCost + (bit != 0 ? 256 - p : p)];
            node = t[Vp9T.IntraModeTree + node + bit];
        }
        return price;
    }

    /// <summary>The price (1/512 bit) of the tokens <see cref="Vp9BlockSymbols"/> writes for a transform block, its levels at the start of <paramref name="levels"/>.</summary>
    internal static int CoefPrice(ArrayView<int> levels, ArrayView<int> ctx, ArrayView<int> t, int tx, int scan, int model, int start, int eob)
    {
        int n = 16 << (2 * tx), probs = Vp9Ctx.Coef + model * 108, price = 0;
        int last = eob < n ? eob : n - 1;   // the end-of-block symbol, unless the block is full
        bool check = true;
        for (int c = 0; c <= last; c++)
        {
            int entry = t[scan + c], context = start;
            if (c > 0) context = (1 + Vp9BlockSymbols.Energy(levels[(entry >> 10) & 1023]) + Vp9BlockSymbols.Energy(levels[entry >> 20])) >> 1;
            int at = probs + (Vp9ParseKernels.CoefBand(tx, c) * 6 + context) * 3;
            bool more = c < eob;
            if (check) price += t[Vp9EncT.BitCost + (more ? 256 - ctx[at] : ctx[at])];
            if (more)
            {
                int m = levels[entry & 1023];
                if (m < 0) m = -m;
                price += t[Vp9EncT.BitCost + (m != 0 ? 256 - ctx[at + 1] : ctx[at + 1])];
                if (m != 0)
                {
                    int pivot = ctx[at + 2];
                    price += t[Vp9EncT.BitCost + (m > 1 ? 256 - pivot : pivot)] + t[Vp9EncT.ValueCost + (m < Vp9EncT.MaxMagnitude ? m : Vp9EncT.MaxMagnitude)];
                    if (m > 1) price += t[Vp9EncT.TokenCost + pivot * 9 + Vp9BlockSymbols.TokenOf(m) - 2];
                }
                check = m != 0;
            }
        }
        return price;
    }
}

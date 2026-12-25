// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 inter prediction on the accelerator, one thread per predicted sample (libaom reconinter.c / reconinter_template.inc
// build_inter_predictors + decodeframe.c dec_calc_subpel_params + convolve.c, C reference paths). Every sample of an
// inter block is computed independently from the reference frames, so a frame's inter prediction is one dispatch per
// plane (luma first: chroma DIFFWTD blending reads the luma pass's masks). The sequential recon pass then adds the
// residuals in decode order.
//
//   - libaom's highbd C paths for every bit depth (its lowbd paths for 8-bit streams compute the same values);
//   - reference reads clamp to the reference's crop size: libaom's build_mc_border and its re-extended frame borders
//     replicate the crop edges, so a clamped read is exact;
//   - av1_scaled_x / y need 64-bit products: computed exactly in 32 bits (val = q * 256 + r).

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1InterPred
{
    private const int FilterBits = 7;
    private const int ScaleSubpelBits = 10, ScaleSubpelMask = 1023, ScaleExtraBits = 6, ScaleExtraOff = 32;
    private const int RefNoScale = 1 << 14;
    private const int InterpExtend = 4, BorderPx = 288;

    // libaom enums
    private const int CompoundWedge = 2, CompoundDiffwtd = 3;
    private const int ObmcCausal = 1, WarpedCausal = 2;

    private static int T(ArrayView<int> tab, int table, int i) => tab[table + i];
    private static int MiAt(ArrayView<int> st, int r, int c) => (r * st[Av1FrameMeta.MiStride] + c) * Av1Mi.Stride;
    private static int Round(int v, int n) => (v + ((1 << n) >> 1)) >> n;
    /// <summary>COMPOUND_AVERAGE: a block's sample from the sum of its two references' (<see cref="PredictTranslation"/> with compound). Twice the one of them: what it would be alone.</summary>
    internal static int Average(int sum, int bd) => Mean(sum >> 1, bd);

    /// <summary>COMPOUND_DISTWTD: the same from the sum of the two samples, each times its share of 16 (<see cref="DistWeights"/>); with 8 and 8 it is <see cref="Average"/>.</summary>
    internal static int Weighted(int sum, int bd) => Mean(sum >> 4, bd);

    /// <summary>Of the two samples of a pixel what a mask says, <paramref name="m"/> / 64 of the first (build_masked_compound_no_round).</summary>
    internal static int Masked(int first, int second, int m, int bd) => Mean((m * first + (64 - m) * second) >> 6, bd);

    /// <summary>COMPOUND_DIFFWTD: the mask of a pixel from how far the two luma samples are apart (DIFFWTD_38); the other one is what is left to 64.</summary>
    internal static int DifferenceMask(int first, int second, int bd)
    {
        ConvRounds(bd, true, out int r0, out int r1);
        int m = 38 + Round(Abs(first - second), 2 * FilterBits - r0 - r1 + bd - 8) / 16;
        return m > 64 ? 64 : m;
    }

    private static int Mean(int mean, int bd)
    {
        ConvRounds(bd, true, out int r0, out int r1);
        int offsetBits = bd + 2 * FilterBits - r0;
        return Clip(Round(mean - (1 << (offsetBits - r1)) - (1 << (offsetBits - r1 - 1)), 2 * FilterBits - r0 - r1), bd);
    }

    private static int Clip(int v, int bd) { int max = (1 << bd) - 1; return v < 0 ? 0 : (v > max ? max : v); }
    private static int Abs(int v) => v < 0 ? -v : v;

    /// <summary>get_conv_params_no_round: round_0 / round_1 (12-bit keeps the intermediate within 16 bits).</summary>
    private static void ConvRounds(int bd, bool compound, out int r0, out int r1)
    {
        r0 = 3;                                   // ROUND0_BITS
        r1 = compound ? 7 : 2 * FilterBits - r0;  // COMPOUND_ROUND1_BITS
        int range = bd + FilterBits - r0 + 2;
        if (range > 16) { r0 += range - 16; if (!compound) r1 -= range - 16; }
    }

    /// <summary>A reference sample, the crop edges replicated (libaom build_mc_border / extended borders).</summary>
    private static int Ref(ArrayView<int> pool, int at, int stride, int w, int h, int x, int y)
    {
        x = x < 0 ? 0 : (x >= w ? w - 1 : x);
        y = y < 0 ? 0 : (y >= h ? h - 1 : y);
        return pool[at + y * stride + x];
    }

    /// <summary>av1_get_interp_filter_params_with_block_size + av1_get_interp_filter_subpel_kernel: tap k.</summary>
    private static int Tap(ArrayView<int> tab, int filter, int blockDim, int subpel, int k)
        => tab[(blockDim <= 4 ? Av1Tables.InterpFilter4 : Av1Tables.InterpFilter8) + (filter * 16 + subpel) * 8 + k];

    /// <summary>av1_scaled_x / av1_scaled_y: ROUND_POWER_OF_TWO_SIGNED_64(val * fp + off, 8) without 64-bit products.</summary>
    private static int Scaled(int val, int fp)
    {
        int off = (fp - RefNoScale) * 8;   // (scale_fp - (1 << REF_SCALE_SHIFT)) * (1 << (SUBPEL_BITS - 1))
        int q = val >> 8, r = val & 255;
        int s = r * fp + off;
        int qf = q * fp;
        // t = qf * 256 + s; t >= 0 exactly when floor(t / 256) >= 0
        if (qf + (s >> 8) >= 0) return qf + ((s + 128) >> 8);
        return qf - ((128 - s) >> 8);
    }

    /// <summary>
    /// One reference's prediction of the sample at (dx, dy) of a block (libaom build_one_inter_predictor, translation):
    /// the final sample (single) or the CONV_BUF value (compound). pix* = the block's top-left in the plane, bw / bh its
    /// size, mv in 1/8 luma pel, edges = mb_to_*_edge (1/8 pel).
    /// </summary>
    internal static int PredictTranslation(ArrayView<int> pool, ArrayView<int> st, ArrayView<int> tab, int rf, int plane,
        int ssx, int ssy, int mv, int filters, int bw, int bh, int pixCol, int pixRow, int dx, int dy,
        int toLeft, int toRight, int toTop, int toBottom, bool compound, int bd)
    {
        int at = st[Av1FrameMeta.RefPlaneAt + rf * 3 + plane], stride = st[Av1FrameMeta.RefPlaneStride + rf * 3 + plane];
        int w = st[Av1FrameMeta.RefPlaneW + rf * 3 + plane], h = st[Av1FrameMeta.RefPlaneH + rf * 3 + plane];
        int fx = filters >> 16, fy = filters & 0xFFFF;   // int_interpfilters: y_filter low, x_filter high
        ConvRounds(bd, compound, out int r0, out int r1);
        int offsetBits = bd + 2 * FilterBits - r0;
        int roundOffset = (1 << (offsetBits - r1)) + (1 << (offsetBits - r1 - 1));
        int xfp = st[Av1FrameMeta.RefScaleX + rf], yfp = st[Av1FrameMeta.RefScaleY + rf];
        // the 8x8 window's centre sample (x0, y0) and the filter phases (1/16 pel)
        int x0, y0, phX, phY;
        if (xfp != RefNoScale || yfp != RefNoScale)
        {
            // dec_calc_subpel_params, scaled: positions from the unclamped MV, clamped to the reference's margins
            int origY = (pixRow << 4) + Av1Mv.Row(mv) * (1 << (1 - ssy));
            int origX = (pixCol << 4) + Av1Mv.Col(mv) * (1 << (1 - ssx));
            int posY = Scaled(origY, yfp) + ScaleExtraOff, posX = Scaled(origX, xfp) + ScaleExtraOff;
            int top = -(((BorderPx >> ssy) - InterpExtend) << ScaleSubpelBits);
            int left = -(((BorderPx >> ssx) - InterpExtend) << ScaleSubpelBits);
            int bottom = (h + InterpExtend) << ScaleSubpelBits, right = (w + InterpExtend) << ScaleSubpelBits;
            posY = posY < top ? top : (posY > bottom ? bottom : posY);
            posX = posX < left ? left : (posX > right ? right : posX);
            int xs = st[Av1FrameMeta.RefStepX + rf], ys = st[Av1FrameMeta.RefStepY + rf];
            int xqn = (posX & ScaleSubpelMask) + dx * xs, yqn = (posY & ScaleSubpelMask) + dy * ys;
            x0 = (posX >> ScaleSubpelBits) + (xqn >> ScaleSubpelBits);
            y0 = (posY >> ScaleSubpelBits) + (yqn >> ScaleSubpelBits);
            phX = (xqn & ScaleSubpelMask) >> ScaleExtraBits;
            phY = (yqn & ScaleSubpelMask) >> ScaleExtraBits;
        }
        else
        {
            // clamp_mv_to_umv_border_sb
            int spelLeft = (InterpExtend + bw) << 4, spelRight = spelLeft - 16;
            int spelTop = (InterpExtend + bh) << 4, spelBottom = spelTop - 16;
            int mvr = (short)(Av1Mv.Row(mv) * (1 << (1 - ssy))), mvc = (short)(Av1Mv.Col(mv) * (1 << (1 - ssx)));
            int colMin = toLeft * (1 << (1 - ssx)) - spelLeft, colMax = toRight * (1 << (1 - ssx)) + spelRight;
            int rowMin = toTop * (1 << (1 - ssy)) - spelTop, rowMax = toBottom * (1 << (1 - ssy)) + spelBottom;
            mvc = mvc < colMin ? colMin : (mvc > colMax ? colMax : mvc);
            mvr = mvr < rowMin ? rowMin : (mvr > rowMax ? rowMax : mvr);
            phX = mvc & 15; phY = mvr & 15;
            x0 = (((pixCol << 4) + mvc) >> 4) + dx;
            y0 = (((pixRow << 4) + mvr) >> 4) + dy;
        }
        // The 2-D convolution (horizontal into the int16 intermediate, then vertical) with libaom's rounding. libaom's
        // copy / x-only / y-only facades are this filter at phase 0 (the identity kernel, one tap of 128): with the
        // rounding offsets the results are the same integers, so a phase-0 direction runs its one tap only. One routine,
        // runtime loop bounds (no unrolling, no early exits: shader compilers inline every call site).
        int jLo = phX != 0 ? 0 : 3, jHi = phX != 0 ? 8 : 4;
        int kLo = phY != 0 ? 0 : 3, kHi = phY != 0 ? 8 : 4;
        int sum = 1 << offsetBits;
        for (int k = kLo; k < kHi; k++)
        {
            int row = y0 - 3 + k;
            int sh = 1 << (bd + FilterBits - 1);
            for (int j = jLo; j < jHi; j++)
                sh += (phX != 0 ? Tap(tab, fx, bw, phX, j) : 1 << FilterBits) * Ref(pool, at, stride, w, h, x0 - 3 + j, row);
            sum += (phY != 0 ? Tap(tab, fy, bh, phY, k) : 1 << FilterBits) * (short)Round(sh, r0);
        }
        int res = Round(sum, r1);
        return compound ? res & 0xFFFF : Clip(Round(res - roundOffset, 2 * FilterBits - r0 - r1), bd);
    }

    /// <summary>
    /// OBMC (av1_build_obmc_inter_prediction) of one sample: the block's prediction blended with the above neighbours'
    /// predictions over the top half (vertical mask), then with the left neighbours' over the left half (horizontal mask);
    /// each neighbour predicts from its first reference and MV at this block's position (dec_build_prediction_by_*_pred).
    /// </summary>
    private static int Obmc(ArrayView<int> pool, ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, int plane, int ssx, int ssy,
        int bs, int bRow, int bCol, int bw4, int bh4, int x, int y, int preX, int preY,
        int toLeft, int toRight, int toTop, int toBottom, int pred, int bd)
    {
        int miRows = st[Av1FrameMeta.MiRows], miCols = st[Av1FrameMeta.MiCols];
        int bwPx = bw4 * 4, bhPx = bh4 * 4;
        // av1_skip_u4x4_pred_in_obmc: a plane block of 4x4 / 8x4 / 4x8 blends with the left only
        int pbw = bwPx >> ssx, pbh = bhPx >> ssy;
        bool smallPlane = (pbw == 4 && pbh == 4) || (pbw == 8 && pbh == 4) || (pbw == 4 && pbh == 8);
        int cx = x - preX, cy = y - preY;
        // up / left availability: the tile's first row / column (xd->up_available / left_available)
        int tileRowStart = TileStart(st, Av1FrameMeta.MiRowStarts, Av1FrameMeta.TileRows, bRow);
        int tileColStart = TileStart(st, Av1FrameMeta.MiColStarts, Av1FrameMeta.TileCols, bCol);
        // above
        int overlapA = ((bhPx < 64 ? bhPx : 64) >> 1) >> ssy;
        if (!smallPlane && bRow > tileRowStart && cy < overlapA)
        {
            int nbMax = MaxNeighborObmc(T(tab, Av1Tables.MiSizeWideLog2, bs));
            int endCol = bCol + bw4 < miCols ? bCol + bw4 : miCols;
            int count = 0;
            int predHeight = (bhPx >> 1) < 32 ? bhPx >> 1 : 32;   // min(this_height / 2, 32), luma
            for (int ac = bCol; ac < endCol && count < nbMax;)
            {
                int am = MiAt(st, bRow - 1, ac);
                int step = T(tab, Av1Tables.MiSizeWide, mi[am + Av1Mi.BSize] - 1);
                step = step < 16 ? step : 16;
                if (step == 1) { ac &= ~1; am = MiAt(st, bRow - 1, ac + 1); step = 2; }
                if (mi[am + Av1Mi.RefFrame] > 0)
                {
                    ++count;
                    int rel = ac - bCol;
                    int op = bw4 < step ? bw4 : step;
                    int c0 = (rel * 4) >> ssx, cw = (op * 4) >> ssx;
                    if (cx >= c0 && cx < c0 + cw)
                    {
                        int pbh2 = (bhPx >> (ssy + 1)) < 4 ? 4 : ((bhPx >> (ssy + 1)) > (64 >> (ssy + 1)) ? 64 >> (ssy + 1) : bhPx >> (ssy + 1));
                        int pixCol = (ac * 4) >> ssx, pixRow = (bRow * 4) >> ssy;
                        int nl = -(ac * 32), nr = toRight + (bw4 - rel - op) * 32;
                        int nb = toBottom + (bhPx - predHeight) * 8;
                        int tmp = PredictTranslation(pool, st, tab, mi[am + Av1Mi.RefFrame], plane, ssx, ssy, mi[am + Av1Mi.Mv0],
                            mi[am + Av1Mi.InterpFilter], cw, pbh2, pixCol, pixRow, x - pixCol, y - pixRow, nl, nr, toTop, nb, false, bd);
                        int m = tab[Av1Tables.ObmcMask + overlapA - 1 + cy];
                        pred = Round(m * pred + (64 - m) * tmp, 6);   // aom_blend_a64_vmask
                    }
                }
                ac += step;
            }
        }
        // left
        int overlapL = ((bwPx < 64 ? bwPx : 64) >> 1) >> ssx;
        if (bCol > tileColStart && cx < overlapL)
        {
            int nbMax = MaxNeighborObmc(T(tab, Av1Tables.MiSizeHighLog2, bs));
            int endRow = bRow + bh4 < miRows ? bRow + bh4 : miRows;
            int count = 0;
            int predWidth = (bwPx >> 1) < 32 ? bwPx >> 1 : 32;
            for (int lr = bRow; lr < endRow && count < nbMax;)
            {
                int lm = MiAt(st, lr, bCol - 1);
                int step = T(tab, Av1Tables.MiSizeHigh, mi[lm + Av1Mi.BSize] - 1);
                step = step < 16 ? step : 16;
                if (step == 1) { lr &= ~1; lm = MiAt(st, lr + 1, bCol - 1); step = 2; }
                if (mi[lm + Av1Mi.RefFrame] > 0)
                {
                    ++count;
                    int rel = lr - bRow;
                    int op = bh4 < step ? bh4 : step;
                    int r0 = (rel * 4) >> ssy, rh = (op * 4) >> ssy;
                    if (cy >= r0 && cy < r0 + rh)
                    {
                        int pbw2 = (bwPx >> (ssx + 1)) < 4 ? 4 : ((bwPx >> (ssx + 1)) > (64 >> (ssx + 1)) ? 64 >> (ssx + 1) : bwPx >> (ssx + 1));
                        int pixCol = (bCol * 4) >> ssx, pixRow = (lr * 4) >> ssy;
                        int nr = toRight + (bwPx - predWidth) * 8;
                        int nt = -(lr * 32), nbot = toBottom + (bh4 - rel - op) * 32;
                        int tmp = PredictTranslation(pool, st, tab, mi[lm + Av1Mi.RefFrame], plane, ssx, ssy, mi[lm + Av1Mi.Mv0],
                            mi[lm + Av1Mi.InterpFilter], pbw2, rh, pixCol, pixRow, x - pixCol, y - pixRow, toLeft, nr, nt, nbot, false, bd);
                        int m = tab[Av1Tables.ObmcMask + overlapL - 1 + cx];
                        pred = Round(m * pred + (64 - m) * tmp, 6);   // aom_blend_a64_hmask
                    }
                }
                lr += step;
            }
        }
        return pred;
    }

    /// <summary>A mask sample: the wedge table or the DIFFWTD mask buffer.</summary>
    private static int MaskAt(bool wedge, ArrayView<int> tab, ArrayView<int> mask, int i)
    {
        if (wedge) return tab[i];
        return mask[i];
    }

    /// <summary>max_neighbor_obmc[log2 of the block's 4x4 width / height].</summary>
    private static int MaxNeighborObmc(int log2) => log2 == 0 ? 0 : (log2 == 1 ? 1 : (log2 == 2 ? 2 : (log2 == 3 ? 3 : 4)));

    /// <summary>The start (mi) of the tile row / column containing <paramref name="v"/>.</summary>
    private static int TileStart(ArrayView<int> st, int starts, int countAt, int v)
    {
        int n = st[countAt], s = st[starts];
        for (int i = 1; i < n; i++)
            if (st[starts + i] <= v) s = st[starts + i];
        return s;
    }

    /// <summary>
    /// av1_init_warp_params + allow_warp: the warp model (its index in st) a reference predicts with, or -1 for translation.
    /// A plane block 8x8 or larger, no integer-MV frame, an unscaled reference: the block's valid local model (WARPED_CAUSAL),
    /// else the reference's valid global model for a GLOBALMV block with non-translational global motion.
    /// </summary>
    private static int WarpModel(ArrayView<int> st, ArrayView<int> mi, int b, int rf, int motionMode, int pbw, int pbh,
        int bwPx, int bhPx, int bRow, int bCol)
    {
        if (pbw < 8 || pbh < 8 || st[Av1FrameMeta.ForceIntegerMv] != 0) return -1;
        if (st[Av1FrameMeta.RefScaleX + rf] != RefNoScale || st[Av1FrameMeta.RefScaleY + rf] != RefNoScale) return -1;
        if (motionMode == WarpedCausal)
        {
            int w = st[Av1FrameMeta.WarpAt] + (bRow * st[Av1FrameMeta.MiCols] + bCol) * Av1Warp.WarpInts;
            if (st[w + Av1Warp.Valid] != 0) return w;
        }
        int mode = mi[b + Av1Mi.YMode];
        bool global = (mode == 15 || mode == 23) && st[Av1FrameMeta.GmType + rf] > 1 && (bwPx < bhPx ? bwPx : bhPx) >= 8;
        int g = Av1FrameMeta.GmWarp + rf * Av1Warp.WarpInts;
        if (global && st[g + Av1Warp.Valid] != 0) return g;
        return -1;
    }

    /// <summary>
    /// av1_warp_affine (highbd C path) for one sample (x, y) of a plane block at (pCol, pRow): its 8x8 group's projected
    /// position, 8 rows of the horizontal warp filter at its column, then the vertical filter. The final sample (single)
    /// or the CONV_BUF value (compound).
    /// </summary>
    private static int PredictWarp(ArrayView<int> pool, ArrayView<int> st, ArrayView<int> tab, int w, int rf, int plane,
        int ssx, int ssy, int pCol, int pRow, int pWidth, int pHeight, int x, int y, bool compound, int bd)
    {
        int at = st[Av1FrameMeta.RefPlaneAt + rf * 3 + plane], stride = st[Av1FrameMeta.RefPlaneStride + rf * 3 + plane];
        int width = st[Av1FrameMeta.RefPlaneW + rf * 3 + plane], height = st[Av1FrameMeta.RefPlaneH + rf * 3 + plane];
        ConvRounds(bd, compound, out int r0, out int r1);
        int reduceVert = compound ? r1 : 2 * FilterBits - r0;
        int alpha = st[w + Av1Warp.Alpha], beta = st[w + Av1Warp.Beta], gamma = st[w + Av1Warp.Gamma], delta = st[w + Av1Warp.Delta];
        int i = pRow + ((y - pRow) & ~7), j = pCol + ((x - pCol) & ~7);
        int k = y - i - 4, l = x - j - 4;
        long srcX = (j + 4) << ssx, srcY = (i + 4) << ssy;
        long dstX = st[w + 2] * srcX + st[w + 3] * srcY + st[w + 0];
        long dstY = st[w + 4] * srcX + st[w + 5] * srcY + st[w + 1];
        long x4 = dstX >> ssx, y4 = dstY >> ssy;
        int ix4 = (int)(x4 >> 16), sx4 = (int)(x4 & 0xFFFF);
        int iy4 = (int)(y4 >> 16), sy4 = (int)(y4 & 0xFFFF);
        sx4 += alpha * (-4) + beta * (-4);
        sy4 += gamma * (-4) + delta * (-4);
        sx4 &= ~63;   // WARP_PARAM_REDUCE_BITS
        sy4 &= ~63;
        int sy = sy4 + delta * (k + 4) + gamma * (l + 4);
        int voffs = Round(sy, 10) + 64;   // WARPEDDIFF_PREC_BITS, WARPEDPIXEL_PREC_SHIFTS
        int sum = 1 << (bd + 2 * FilterBits - r0);
        for (int m = 0; m < 8; m++)
        {
            int kk = k + m - 3;   // the horizontal row of tmp[(k + m + 4)]
            int iy = iy4 + kk;
            iy = iy < 0 ? 0 : (iy >= height ? height - 1 : iy);
            int sx = sx4 + beta * (kk + 4) + alpha * (l + 4);
            int hoffs = Round(sx, 10) + 64;
            int hs = 1 << (bd + FilterBits - 1);
            int ix = ix4 + l - 3;
            for (int t = 0; t < 8; t++)
            {
                int sxp = ix + t;
                sxp = sxp < 0 ? 0 : (sxp >= width ? width - 1 : sxp);
                hs += pool[at + iy * stride + sxp] * tab[Av1Tables.WarpedFilter + hoffs * 8 + t];
            }
            sum += Round(hs, r0) * tab[Av1Tables.WarpedFilter + voffs * 8 + m];
        }
        sum = Round(sum, reduceVert);
        if (compound) return sum & 0xFFFF;
        return Clip(sum - (1 << (bd - 1)) - (1 << bd), bd);
    }

    /// <summary>av1_dist_wtd_comp_weight_assign (compound_idx 0): the forward / backward weights.</summary>
    internal static void DistWeights(ArrayView<int> st, ArrayView<int> tab, int rf0, int rf1, out int fwd, out int bck)
    {
        int cur = st[Av1FrameMeta.CurOrderHint];
        int bckIdx = st[Av1FrameMeta.RefOrderHint + rf0], fwdIdx = st[Av1FrameMeta.RefOrderHint + rf1];
        int d0 = Abs(Av1MvRef.RelativeDist(st, fwdIdx, cur)), d1 = Abs(Av1MvRef.RelativeDist(st, cur, bckIdx));
        d0 = d0 > 31 ? 31 : d0;
        d1 = d1 > 31 ? 31 : d1;
        int order = d0 <= d1 ? 1 : 0;
        int i = 3;
        if (d0 != 0 && d1 != 0)
        {
            for (i = 0; i < 3; ++i)
            {
                int c0 = tab[Av1Tables.QuantDistWeight + i * 2 + order], c1 = tab[Av1Tables.QuantDistWeight + i * 2 + 1 - order];
                if ((d0 > d1 && d0 * c0 < d1 * c1) || (d0 <= d1 && d0 * c0 > d1 * c1)) break;
            }
        }
        fwd = tab[Av1Tables.QuantDistLookupTable + i * 2 + order];
        bck = tab[Av1Tables.QuantDistLookupTable + i * 2 + 1 - order];
    }

    /// <summary>
    /// The inter prediction of one plane: every sample of an inter block (the chroma of a sub-8x8 group by its chroma
    /// reference block) written to the frame buffer. mask: the luma DIFFWTD masks (frame-sized, luma plane layout),
    /// written by the luma pass and read by the chroma passes.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void InterPredKernel(Index1D i, ArrayView<int> fb, ArrayView<int> pool, ArrayView<int> st, ArrayView<int> mi,
        ArrayView<int> tab, ArrayView<int> mask, int plane)
    {
        if (st[Av1FrameMeta.Error] != 0) return;
        int ssxC = st[Av1FrameMeta.SsX], ssyC = st[Av1FrameMeta.SsY];
        int ssx = plane > 0 ? ssxC : 0, ssy = plane > 0 ? ssyC : 0;
        int miRows = st[Av1FrameMeta.MiRows], miCols = st[Av1FrameMeta.MiCols];
        int pw = (miCols * 4) >> ssx, ph = (miRows * 4) >> ssy;
        if (i >= pw * ph) return;
        int y = i / pw, x = i - y * pw;
        int r = (y << ssy) >> 2, c = (x << ssx) >> 2;
        int b = MiAt(st, r, c);
        if (plane > 0)
        {
            // the chroma reference block: a block 4 wide (high) predicts its group's chroma from the odd column (row)
            int bs0 = mi[b + Av1Mi.BSize] - 1;
            if (ssx != 0 && T(tab, Av1Tables.MiSizeWide, bs0) == 1) c |= 1;
            if (ssy != 0 && T(tab, Av1Tables.MiSizeHigh, bs0) == 1) r |= 1;
            b = MiAt(st, r, c);
        }
        if (mi[b + Av1Mi.RefFrame] <= 0) return;   // intra (and intrabc): the recon pass predicts it
        int bs = mi[b + Av1Mi.BSize] - 1;
        int origin = mi[b + Av1Mi.Origin];
        int bRow = origin >> 16, bCol = origin & 0xFFFF;
        int bw4 = T(tab, Av1Tables.MiSizeWide, bs), bh4 = T(tab, Av1Tables.MiSizeHigh, bs);
        int bwPx = bw4 * 4, bhPx = bh4 * 4;
        int bd = st[Av1FrameMeta.BitDepth];
        int toLeft = -(bCol * 32), toRight = (miCols - bw4 - bCol) * 32;
        int toTop = -(bRow * 32), toBottom = (miRows - bh4 - bRow) * 32;
        int rowStart = (bhPx == 4 && ssy != 0) ? -1 : 0, colStart = (bwPx == 4 && ssx != 0) ? -1 : 0;
        int preX = (bCol * 4 + 4 * colStart) >> ssx, preY = (bRow * 4 + 4 * rowStart) >> ssy;
        int dst = st[Av1FrameMeta.PlaneAt + plane] + y * st[Av1FrameMeta.PlaneStride + plane] + x;
        int dx = x - preX, dy = y - preY;

        // is_sub8x8_inter: the chroma of a group of 4-wide / 4-high luma blocks, each part by its own block's MV
        if (rowStart != 0 || colStart != 0)
        {
            bool sub8 = true;
            for (int rr = rowStart; rr <= 0; ++rr)
                for (int cc = colStart; cc <= 0; ++cc)
                    if (mi[MiAt(st, bRow + rr, bCol + cc) + Av1Mi.RefFrame] <= 0) sub8 = false;
            if (sub8)
            {
                int b4w = bwPx >> ssx, b4h = bhPx >> ssy;
                int xi = dx / b4w, yi = dy / b4h;
                int sbk = MiAt(st, bRow + rowStart + yi, bCol + colStart + xi);
                fb[dst] = PredictTranslation(pool, st, tab, mi[sbk + Av1Mi.RefFrame], plane, ssx, ssy,
                    mi[sbk + Av1Mi.Mv0], mi[sbk + Av1Mi.InterpFilter], b4w, b4h, preX + xi * b4w, preY + yi * b4h,
                    dx - xi * b4w, dy - yi * b4h, toLeft, toRight, toTop, toBottom, false, bd);
                return;
            }
        }

        // build_inter_predictors_8x8_and_bigger
        int pbw = bwPx >> ssx, pbh = bhPx >> ssy;
        pbw = pbw < 4 ? 4 : pbw;
        pbh = pbh < 4 ? 4 : pbh;
        int rf0 = mi[b + Av1Mi.RefFrame], rf1 = mi[b + Av1Mi.RefFrame1];
        bool compound = rf1 > 0;
        int motionMode = mi[b + Av1Mi.MotionMode];
        // rf1 == INTRA_FRAME (inter-intra): the inter part here, the recon pass blends the intra part in
        int filters = mi[b + Av1Mi.InterpFilter];
        int warp0 = WarpModel(st, mi, b, rf0, motionMode, pbw, pbh, bwPx, bhPx, bRow, bCol);
        int p0 = warp0 >= 0
            ? PredictWarp(pool, st, tab, warp0, rf0, plane, ssx, ssy, preX, preY, pbw, pbh, x, y, compound, bd)
            : PredictTranslation(pool, st, tab, rf0, plane, ssx, ssy, mi[b + Av1Mi.Mv0], filters, pbw, pbh, preX, preY, dx, dy,
                toLeft, toRight, toTop, toBottom, compound, bd);
        if (!compound)
        {
            if (motionMode == ObmcCausal)
                p0 = Obmc(pool, st, mi, tab, plane, ssx, ssy, bs, bRow, bCol, bw4, bh4, x, y, preX, preY,
                    toLeft, toRight, toTop, toBottom, p0, bd);
            fb[dst] = p0;
            return;
        }
        int warp1 = WarpModel(st, mi, b, rf1, 0, pbw, pbh, bwPx, bhPx, bRow, bCol);
        int p1 = warp1 >= 0
            ? PredictWarp(pool, st, tab, warp1, rf1, plane, ssx, ssy, preX, preY, pbw, pbh, x, y, true, bd)
            : PredictTranslation(pool, st, tab, rf1, plane, ssx, ssy, mi[b + Av1Mi.Mv1], filters, pbw, pbh, preX, preY, dx, dy,
                toLeft, toRight, toTop, toBottom, true, bd);
        ConvRounds(bd, true, out int r0, out int r1);
        int offsetBits = bd + 2 * FilterBits - r0;
        int roundOffset = (1 << (offsetBits - r1)) + (1 << (offsetBits - r1 - 1));
        int roundBits = 2 * FilterBits - r0 - r1;
        int ct = mi[b + Av1Mi.CompType], type = ct & 15;
        if (type == CompoundWedge || type == CompoundDiffwtd)
        {
            // build_masked_compound_no_round: m * p0 + (64 - m) * p1, m from the wedge / DIFFWTD mask of the luma block
            int m;
            if (type == CompoundDiffwtd && plane == 0)
            {
                int diff = Round(Abs(p0 - p1), roundBits + bd - 8);   // 2 * FILTER_BITS - round_0 - round_1 + (bd - 8)
                m = 38 + diff / 16;                                  // DIFF_FACTOR
                m = m > 64 ? 64 : m;
                if (((ct >> 9) & 1) != 0) m = 64 - m;                // DIFFWTD_38_INV
                mask[st[Av1FrameMeta.PlaneAt] + y * st[Av1FrameMeta.PlaneStride] + x] = m;
            }
            else
            {
                // the luma mask (stride = the luma block width): the wedge table, or the luma pass's DIFFWTD mask
                int mx = dx << ssx, my = dy << ssy;
                bool wedge = type == CompoundWedge;
                int mAt = wedge
                    ? Av1Tables.WedgeMaskBuf + tab[Av1Tables.WedgeMaskOffset + (bs * 2 + ((ct >> 8) & 1)) * 16 + ((ct >> 4) & 15)]
                    : st[Av1FrameMeta.PlaneAt] + (bRow * 4) * st[Av1FrameMeta.PlaneStride] + bCol * 4;
                int mStride = wedge ? bwPx : st[Av1FrameMeta.PlaneStride];
                // each buffer read behind its own branch (WebGPU binds no view chosen at run time)
                int a = MaskAt(wedge, tab, mask, mAt + my * mStride + mx);
                if (ssx != 0 && ssy != 0)
                    m = Round(a + MaskAt(wedge, tab, mask, mAt + (my + 1) * mStride + mx) + MaskAt(wedge, tab, mask, mAt + my * mStride + mx + 1)
                        + MaskAt(wedge, tab, mask, mAt + (my + 1) * mStride + mx + 1), 2);
                else if (ssx != 0) m = Round(a + MaskAt(wedge, tab, mask, mAt + my * mStride + mx + 1), 1);
                else if (ssy != 0) m = Round(a + MaskAt(wedge, tab, mask, mAt + (my + 1) * mStride + mx), 1);
                else m = a;
            }
            int res = ((m * p0 + (64 - m) * p1) >> 6) - roundOffset;
            fb[dst] = Clip(Round(res, roundBits), bd);
            return;
        }
        int tmp;
        if ((mi[b + Av1Mi.CompIdx] & 1) == 0)
        {
            DistWeights(st, tab, rf0, rf1, out int fwd, out int bck);
            tmp = (p0 * fwd + p1 * bck) >> 4;   // DIST_PRECISION_BITS
        }
        else tmp = (p0 + p1) >> 1;
        fb[dst] = Clip(Round(tmp - roundOffset, roundBits), bd);
    }

}

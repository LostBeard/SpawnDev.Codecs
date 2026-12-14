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
    private static int PredictTranslation(ArrayView<int> pool, ArrayView<int> st, ArrayView<int> tab, int rf, int plane,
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
            int x0 = posX >> ScaleSubpelBits, y0 = posY >> ScaleSubpelBits;
            int xqn = (posX & ScaleSubpelMask) + dx * xs, yqn = (posY & ScaleSubpelMask) + dy * ys;
            int sx = x0 + (xqn >> ScaleSubpelBits), fxi = (xqn & ScaleSubpelMask) >> ScaleExtraBits;
            int fyi = (yqn & ScaleSubpelMask) >> ScaleExtraBits;
            int rowBase = y0 + (yqn >> ScaleSubpelBits) - 3;
            int sum = 1 << offsetBits;
            for (int k = 0; k < 8; k++)
            {
                int row = rowBase + k;
                int sh = 1 << (bd + FilterBits - 1);
                for (int j = 0; j < 8; j++) sh += Tap(tab, fx, bw, fxi, j) * Ref(pool, at, stride, w, h, sx - 3 + j, row);
                sum += Tap(tab, fy, bh, fyi, k) * (short)Round(sh, r0);
            }
            int res = Round(sum, r1);
            if (compound) return res & 0xFFFF;
            return Clip(Round(res - roundOffset, 2 * FilterBits - r0 - r1), bd);
        }
        // clamp_mv_to_umv_border_sb
        int spelLeft = (InterpExtend + bw) << 4, spelRight = spelLeft - 16;
        int spelTop = (InterpExtend + bh) << 4, spelBottom = spelTop - 16;
        int mvr = (short)(Av1Mv.Row(mv) * (1 << (1 - ssy))), mvc = (short)(Av1Mv.Col(mv) * (1 << (1 - ssx)));
        int colMin = toLeft * (1 << (1 - ssx)) - spelLeft, colMax = toRight * (1 << (1 - ssx)) + spelRight;
        int rowMin = toTop * (1 << (1 - ssy)) - spelTop, rowMax = toBottom * (1 << (1 - ssy)) + spelBottom;
        mvc = mvc < colMin ? colMin : (mvc > colMax ? colMax : mvc);
        mvr = mvr < rowMin ? rowMin : (mvr > rowMax ? rowMax : mvr);
        int spx = mvc & 15, spy = mvr & 15;
        int x0u = ((pixCol << 4) + mvc) >> 4, y0u = ((pixRow << 4) + mvr) >> 4;
        int px = x0u + dx, py = y0u + dy;
        bool needX = spx != 0, needY = spy != 0;
        if (!compound)
        {
            // convolve_2d_facade_single
            if (!needX && !needY) return Ref(pool, at, stride, w, h, px, py);
            if (needX && !needY)
            {
                int res = 0;
                for (int k = 0; k < 8; k++) res += Tap(tab, fx, bw, spx, k) * Ref(pool, at, stride, w, h, px - 3 + k, py);
                return Clip(Round(Round(res, r0), FilterBits - r0), bd);
            }
            if (!needX)
            {
                int res = 0;
                for (int k = 0; k < 8; k++) res += Tap(tab, fy, bh, spy, k) * Ref(pool, at, stride, w, h, px, py - 3 + k);
                return Clip(Round(res, FilterBits), bd);
            }
        }
        else
        {
            // convolve_2d_facade_compound (CONV_BUF_TYPE is uint16)
            if (!needX && !needY) return ((Ref(pool, at, stride, w, h, px, py) << (2 * FilterBits - r0 - r1)) + roundOffset) & 0xFFFF;
            if (needX && !needY)
            {
                int res = 0;
                for (int k = 0; k < 8; k++) res += Tap(tab, fx, bw, spx, k) * Ref(pool, at, stride, w, h, px - 3 + k, py);
                return ((1 << (FilterBits - r1)) * Round(res, r0) + roundOffset) & 0xFFFF;
            }
            if (!needX)
            {
                int res = 0;
                for (int k = 0; k < 8; k++) res += Tap(tab, fy, bh, spy, k) * Ref(pool, at, stride, w, h, px, py - 3 + k);
                res *= 1 << (FilterBits - r0);
                return (Round(res, r1) + roundOffset) & 0xFFFF;
            }
        }
        // 2-D: horizontal into the int16 intermediate, then vertical
        int sumv = 1 << offsetBits;
        for (int k = 0; k < 8; k++)
        {
            int row = py - 3 + k;
            int sh = 1 << (bd + FilterBits - 1);
            for (int j = 0; j < 8; j++) sh += Tap(tab, fx, bw, spx, j) * Ref(pool, at, stride, w, h, px - 3 + j, row);
            sumv += Tap(tab, fy, bh, spy, k) * (short)Round(sh, r0);
        }
        int rv = Round(sumv, r1);
        if (compound) return rv & 0xFFFF;
        return Clip(Round(rv - roundOffset, 2 * FilterBits - r0 - r1), bd);
    }

    /// <summary>av1_dist_wtd_comp_weight_assign (compound_idx 0): the forward / backward weights.</summary>
    private static void DistWeights(ArrayView<int> st, ArrayView<int> tab, int rf0, int rf1, out int fwd, out int bck)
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
        if (motionMode == ObmcCausal || rf1 == 0) { SetUnsupported(st); return; }   // OBMC / inter-intra: next
        bool forceInt = st[Av1FrameMeta.ForceIntegerMv] != 0;
        if (pbw >= 8 && pbh >= 8 && !forceInt)
        {
            // av1_init_warp_params: a local warp, or a global non-translational motion, on an unscaled reference
            for (int k = 0; k < (compound ? 2 : 1); k++)
            {
                int rf = k == 0 ? rf0 : rf1;
                bool scaled = st[Av1FrameMeta.RefScaleX + rf] != RefNoScale || st[Av1FrameMeta.RefScaleY + rf] != RefNoScale;
                int mode = mi[b + Av1Mi.YMode];
                bool global = (mode == 15 || mode == 23) && st[Av1FrameMeta.GmType + rf] > 1 && (bwPx < bhPx ? bwPx : bhPx) >= 8;
                if (!scaled && (motionMode == WarpedCausal || global)) { SetUnsupported(st); return; }   // warped: next
            }
        }
        int filters = mi[b + Av1Mi.InterpFilter];
        int p0 = PredictTranslation(pool, st, tab, rf0, plane, ssx, ssy, mi[b + Av1Mi.Mv0], filters, pbw, pbh, preX, preY, dx, dy,
            toLeft, toRight, toTop, toBottom, compound, bd);
        if (!compound) { fb[dst] = p0; return; }
        int p1 = PredictTranslation(pool, st, tab, rf1, plane, ssx, ssy, mi[b + Av1Mi.Mv1], filters, pbw, pbh, preX, preY, dx, dy,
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
                ArrayView<int> src = wedge ? tab : mask;
                int a = src[mAt + my * mStride + mx];
                if (ssx != 0 && ssy != 0)
                    m = Round(a + src[mAt + (my + 1) * mStride + mx] + src[mAt + my * mStride + mx + 1] + src[mAt + (my + 1) * mStride + mx + 1], 2);
                else if (ssx != 0) m = Round(a + src[mAt + my * mStride + mx + 1], 1);
                else if (ssy != 0) m = Round(a + src[mAt + (my + 1) * mStride + mx], 1);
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

    private static void SetUnsupported(ArrayView<int> st)
    {
        if (st[Av1FrameMeta.Error] == 0) st[Av1FrameMeta.Error] = (int)Av1DecodeError.Unsupported;
    }
}

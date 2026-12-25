// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 deblocking filter: port of libaom v3.15.3 av1/common/av1_loopfilter.c (update_sharpness, get_filter_level,
// av1_loop_filter_frame_init's levels, get_transform_size, set_lpf_parameters, av1_filter_block_plane_vert / _horz) and
// aom_dsp/loopfilter.c (the high-bitdepth filters 4 / 6 / 8 / 14 and their masks, which at 8 bits equal the 8-bit ones).
// libaom filters every vertical edge of a plane, then every horizontal one; within a pass the filter length chosen for an
// edge (the smaller transform on either side) keeps the pixels an edge reads and writes apart from its neighbours', so
// every 4-sample edge segment of a pass is one GPU thread.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1Deblock
{
    private static int T(ArrayView<int> tab, int table, int i) => tab[table + i];

    private static int MiAt(ArrayView<int> st, int miRow, int miCol) => (miRow * st[Av1FrameMeta.MiStride] + miCol) * Av1Mi.Stride;

    private static int Abs(int v) => v < 0 ? -v : v;

    /// <summary>get_filter_level (dir 0 = vertical edges, 1 = horizontal) of the block whose mode info is at <paramref name="m"/>.</summary>
    private static int FilterLevel(ArrayView<int> st, ArrayView<int> mi, int m, int dir, int plane)
    {
        int seg = mi[m + Av1Mi.Segment];
        int baseLevel = plane == 0 ? st[Av1FrameMeta.LfLevel + dir] : st[Av1FrameMeta.LfLevel + 1 + plane];
        int lvl;
        if (st[Av1FrameMeta.DeltaLfPresent] != 0)
        {
            int packed = mi[m + Av1Mi.DeltaLf];
            int delta;
            if (st[Av1FrameMeta.DeltaLfMulti] != 0)
            {
                int id = plane == 0 ? dir : plane + 1;   // delta_lf_id_lut
                delta = (sbyte)(packed >> (8 * id));
            }
            else delta = packed;
            lvl = Clamp63(delta + baseLevel);
        }
        else lvl = baseLevel;
        // seg_lvl_lf_lut: Y { ALT_LF_Y_V 1, ALT_LF_Y_H 2 }, U { 3, 3 }, V { 4, 4 }
        int feature = plane == 0 ? 1 + dir : 2 + plane;
        if (st[Av1FrameMeta.SegEnabled] != 0 && ((st[Av1FrameMeta.SegFeatureMask + seg] >> feature) & 1) != 0)
            lvl = Clamp63(lvl + st[Av1FrameMeta.SegFeatureData + seg * 8 + feature]);
        if (st[Av1FrameMeta.LfDeltaEnabled] != 0)
        {
            int scale = 1 << (lvl >> 5);
            int refFrame = mi[m + Av1Mi.RefFrame];
            lvl += st[Av1FrameMeta.LfRefDeltas + refFrame] * scale;
            if (refFrame > 0)
            {
                // mode_lf_lut: intra 0; inter modes NEARESTMV 13, NEARMV 14, GLOBALMV 15 (0), NEWMV 16; compound
                int mode = mi[m + Av1Mi.YMode];
                int lut = mode < 13 ? 0 : ((mode == 15 || mode == 23) ? 0 : 1);
                lvl += st[Av1FrameMeta.LfModeDeltas + lut] * scale;
            }
            lvl = Clamp63(lvl);
        }
        return lvl;
    }

    private static int Clamp63(int v) => v < 0 ? 0 : (v > 63 ? 63 : v);

    /// <summary>
    /// get_transform_size of a plane at the cell <paramref name="m"/>: luma's is the block's, of inter blocks with coefficients that of the transform at the cell (their parts can differ in
    /// size), chroma's the largest that fits.
    /// </summary>
    private static int TxSizeAt(ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, int m, int plane, int ssx, int ssy)
    {
        if (st[Av1FrameMeta.Lossless + mi[m + Av1Mi.Segment]] != 0) return 0;
        if (plane == 0) return mi[m + (mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1Mi.Skip] == 0 ? Av1Mi.InterTxSize : Av1Mi.TxSize)];
        int bsize = mi[m + Av1Mi.BSize] - 1;
        return Av1ParseKernels.AdjustedTxSize(T(tab, Av1Tables.MaxTxsizeRectLookup, T(tab, Av1Tables.SsSizeLookup, bsize * 4 + ssx * 2 + ssy)));
    }

    /// <summary>
    /// One pass (<paramref name="dir"/> 0 vertical edges, 1 horizontal) of plane <paramref name="plane"/>: thread = a 4x4
    /// position of the plane (set_lpf_parameters, then the chosen filter over the 4 lines across the edge).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void DeblockKernel(Index1D index, ArrayView<int> fb, ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, int plane, int dir)
    {
        int ssx = plane > 0 ? st[Av1FrameMeta.SsX] : 0, ssy = plane > 0 ? st[Av1FrameMeta.SsY] : 0;
        int miRows = st[Av1FrameMeta.MiRows], miCols = st[Av1FrameMeta.MiCols];
        int cols4 = (miCols + ssx) >> ssx, rows4 = (miRows + ssy) >> ssy;   // ROUND_POWER_OF_TWO(mi_cols, ss)
        if (index >= cols4 * rows4) return;
        int y4 = index / cols4, x4 = index - y4 * cols4;
        int x = x4 * 4, y = y4 * 4;
        int width = (st[Av1FrameMeta.FrameWidth] + ssx) >> ssx, height = (st[Av1FrameMeta.FrameHeight] + ssy) >> ssy;
        if (width <= x || height <= y) return;
        int miRow = ssy | ((y << ssy) >> 2), miCol = ssx | ((x << ssx) >> 2);
        int m = MiAt(st, miRow, miCol);
        int ts = TxSizeAt(st, mi, tab, m, plane, ssx, ssy);
        int coord = dir == 0 ? x : y;
        int tmask = (dir == 0 ? T(tab, Av1Tables.TxSizeWide, ts) : T(tab, Av1Tables.TxSizeHigh, ts)) - 1;
        if ((coord & tmask) != 0 || coord == 0) return;   // not a transform edge / the frame edge
        int curLevel = FilterLevel(st, mi, m, dir, plane);
        bool curSkipped = mi[m + Av1Mi.Skip] != 0 && mi[m + Av1Mi.RefFrame] > 0;
        int pm = dir == 0 ? MiAt(st, miRow, miCol - (1 << ssx)) : MiAt(st, miRow - (1 << ssy), miCol);
        int pvTs = TxSizeAt(st, mi, tab, pm, plane, ssx, ssy);
        int pvLevel = FilterLevel(st, mi, pm, dir, plane);
        bool pvSkipped = mi[pm + Av1Mi.Skip] != 0 && mi[pm + Av1Mi.RefFrame] > 0;
        int bsize = mi[m + Av1Mi.BSize] - 1;
        int pbs = plane == 0 ? bsize : T(tab, Av1Tables.SsSizeLookup, bsize * 4 + ssx * 2 + ssy);
        int pmask = (dir == 0 ? T(tab, Av1Tables.BlockSizeWide, pbs) : T(tab, Av1Tables.BlockSizeHigh, pbs)) - 1;
        bool puEdge = (coord & pmask) == 0;
        if ((curLevel == 0 && pvLevel == 0) || (pvSkipped && curSkipped && !puEdge)) return;
        int dim = dir == 0
            ? Min(T(tab, Av1Tables.TxSizeWideUnitLog2, ts), T(tab, Av1Tables.TxSizeWideUnitLog2, pvTs))
            : Min(T(tab, Av1Tables.TxSizeHighUnitLog2, ts), T(tab, Av1Tables.TxSizeHighUnitLog2, pvTs));
        int len = plane != 0 ? (dim == 0 ? 4 : 6) : (dim == 0 ? 4 : (dim == 1 ? 8 : 14));
        int level = curLevel != 0 ? curLevel : pvLevel;
        // update_sharpness / av1_loop_filter_init thresholds of the level
        int sharp = st[Av1FrameMeta.LfSharpness];
        int lim = level >> ((sharp > 0 ? 1 : 0) + (sharp > 4 ? 1 : 0));
        if (sharp > 0 && lim > 9 - sharp) lim = 9 - sharp;
        if (lim < 1) lim = 1;
        int mblim = 2 * (level + 2) + lim;
        int hevThr = level >> 4;
        int bd = st[Av1FrameMeta.BitDepth];
        int stride = st[Av1FrameMeta.PlaneStride + plane];
        int at = st[Av1FrameMeta.PlaneAt + plane] + y * stride + x;
        int step = dir == 0 ? 1 : stride;      // across the edge
        int along = dir == 0 ? stride : 1;     // the 4 lines
        for (int i = 0; i < 4; i++)
        {
            int s = at + i * along;
            if (len == 4) Lpf4(fb, s, step, mblim, lim, hevThr, bd);
            else if (len == 6) Lpf6(fb, s, step, mblim, lim, hevThr, bd);
            else if (len == 8) Lpf8(fb, s, step, mblim, lim, hevThr, bd);
            else Lpf14(fb, s, step, mblim, lim, hevThr, bd);
        }
    }

    private static int Min(int a, int b) => a < b ? a : b;

    private static int SClamp(int t, int bd)
    {
        int lo = -(128 << (bd - 8)), hi = (128 << (bd - 8)) - 1;   // signed_char_clamp_high
        return t < lo ? lo : (t > hi ? hi : t);
    }

    private static bool Mask4(int p3, int p2, int p1, int p0, int q0, int q1, int q2, int q3, int lim, int blim)
        => Abs(p3 - p2) <= lim && Abs(p2 - p1) <= lim && Abs(p1 - p0) <= lim && Abs(q1 - q0) <= lim && Abs(q2 - q1) <= lim
           && Abs(q3 - q2) <= lim && Abs(p0 - q0) * 2 + Abs(p1 - q1) / 2 <= blim;

    private static bool Flat4(int p3, int p2, int p1, int p0, int q0, int q1, int q2, int q3, int t)
        => Abs(p1 - p0) <= t && Abs(q1 - q0) <= t && Abs(p2 - p0) <= t && Abs(q2 - q0) <= t && Abs(p3 - p0) <= t && Abs(q3 - q0) <= t;

    /// <summary>highbd_filter4 at s (q0) with p at s - k * step.</summary>
    private static void Filter4(ArrayView<int> fb, int s, int step, int hevThr, int bd)
    {
        int shift = bd - 8, off = 0x80 << shift;
        int op1 = fb[s - 2 * step], op0 = fb[s - step], oq0 = fb[s], oq1 = fb[s + step];
        int ps1 = op1 - off, ps0 = op0 - off, qs0 = oq0 - off, qs1 = oq1 - off;
        int t16 = hevThr << shift;
        bool hev = Abs(op1 - op0) > t16 || Abs(oq1 - oq0) > t16;
        int filter = hev ? SClamp(ps1 - qs1, bd) : 0;
        filter = SClamp(filter + 3 * (qs0 - ps0), bd);
        int filter1 = SClamp(filter + 4, bd) >> 3;
        int filter2 = SClamp(filter + 3, bd) >> 3;
        fb[s] = SClamp(qs0 - filter1, bd) + off;
        fb[s - step] = SClamp(ps0 + filter2, bd) + off;
        filter = hev ? 0 : (filter1 + 1) >> 1;   // ROUND_POWER_OF_TWO(filter1, 1) & ~hev
        fb[s + step] = SClamp(qs1 - filter, bd) + off;
        fb[s - 2 * step] = SClamp(ps1 + filter, bd) + off;
    }

    private static void Lpf4(ArrayView<int> fb, int s, int step, int blimit, int limit, int hevThr, int bd)
    {
        int sh = bd - 8, lim = limit << sh, blim = blimit << sh;
        int p1 = fb[s - 2 * step], p0 = fb[s - step], q0 = fb[s], q1 = fb[s + step];
        if (Abs(p1 - p0) > lim || Abs(q1 - q0) > lim || Abs(p0 - q0) * 2 + Abs(p1 - q1) / 2 > blim) return;   // mask2
        Filter4(fb, s, step, hevThr, bd);
    }

    private static void Lpf6(ArrayView<int> fb, int s, int step, int blimit, int limit, int hevThr, int bd)
    {
        int sh = bd - 8, lim = limit << sh, blim = blimit << sh, one = 1 << sh;
        int p2 = fb[s - 3 * step], p1 = fb[s - 2 * step], p0 = fb[s - step];
        int q0 = fb[s], q1 = fb[s + step], q2 = fb[s + 2 * step];
        bool mask = Abs(p2 - p1) <= lim && Abs(p1 - p0) <= lim && Abs(q1 - q0) <= lim && Abs(q2 - q1) <= lim
                    && Abs(p0 - q0) * 2 + Abs(p1 - q1) / 2 <= blim;   // filter_mask3_chroma
        if (!mask) return;
        bool flat = Abs(p1 - p0) <= one && Abs(q1 - q0) <= one && Abs(p2 - p0) <= one && Abs(q2 - q0) <= one;
        if (flat)
        {
            fb[s - 2 * step] = (p2 * 3 + p1 * 2 + p0 * 2 + q0 + 4) >> 3;
            fb[s - step] = (p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + 4) >> 3;
            fb[s] = (p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + 4) >> 3;
            fb[s + step] = (p0 + q0 * 2 + q1 * 2 + q2 * 3 + 4) >> 3;
        }
        else Filter4(fb, s, step, hevThr, bd);
    }

    private static void Lpf8(ArrayView<int> fb, int s, int step, int blimit, int limit, int hevThr, int bd)
    {
        int sh = bd - 8, lim = limit << sh, blim = blimit << sh;
        int p3 = fb[s - 4 * step], p2 = fb[s - 3 * step], p1 = fb[s - 2 * step], p0 = fb[s - step];
        int q0 = fb[s], q1 = fb[s + step], q2 = fb[s + 2 * step], q3 = fb[s + 3 * step];
        if (!Mask4(p3, p2, p1, p0, q0, q1, q2, q3, lim, blim)) return;
        if (Flat4(p3, p2, p1, p0, q0, q1, q2, q3, 1 << sh)) Filter8Flat(fb, s, step, p3, p2, p1, p0, q0, q1, q2, q3);
        else Filter4(fb, s, step, hevThr, bd);
    }

    private static void Filter8Flat(ArrayView<int> fb, int s, int step, int p3, int p2, int p1, int p0, int q0, int q1, int q2, int q3)
    {
        fb[s - 3 * step] = (p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3;
        fb[s - 2 * step] = (p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3;
        fb[s - step] = (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3;
        fb[s] = (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3;
        fb[s + step] = (p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3;
        fb[s + 2 * step] = (p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3;
    }

    private static void Lpf14(ArrayView<int> fb, int s, int step, int blimit, int limit, int hevThr, int bd)
    {
        int sh = bd - 8, lim = limit << sh, blim = blimit << sh, one = 1 << sh;
        int p3 = fb[s - 4 * step], p2 = fb[s - 3 * step], p1 = fb[s - 2 * step], p0 = fb[s - step];
        int q0 = fb[s], q1 = fb[s + step], q2 = fb[s + 2 * step], q3 = fb[s + 3 * step];
        if (!Mask4(p3, p2, p1, p0, q0, q1, q2, q3, lim, blim)) return;
        bool flat = Flat4(p3, p2, p1, p0, q0, q1, q2, q3, one);
        int p6 = fb[s - 7 * step], p5 = fb[s - 6 * step], p4 = fb[s - 5 * step];
        int q4 = fb[s + 4 * step], q5 = fb[s + 5 * step], q6 = fb[s + 6 * step];
        bool flat2 = Flat4(p6, p5, p4, p0, q0, q4, q5, q6, one);
        if (flat2 && flat)
        {
            fb[s - 6 * step] = (p6 * 7 + p5 * 2 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + 8) >> 4;
            fb[s - 5 * step] = (p6 * 5 + p5 * 2 + p4 * 2 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + 8) >> 4;
            fb[s - 4 * step] = (p6 * 4 + p5 + p4 * 2 + p3 * 2 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4;
            fb[s - 3 * step] = (p6 * 3 + p5 + p4 + p3 * 2 + p2 * 2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + 8) >> 4;
            fb[s - 2 * step] = (p6 * 2 + p5 + p4 + p3 + p2 * 2 + p1 * 2 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + 8) >> 4;
            fb[s - step] = (p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + 8) >> 4;
            fb[s] = (p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + 8) >> 4;
            fb[s + step] = (p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 * 2 + q2 * 2 + q3 + q4 + q5 + q6 * 2 + 8) >> 4;
            fb[s + 2 * step] = (p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 * 2 + q3 * 2 + q4 + q5 + q6 * 3 + 8) >> 4;
            fb[s + 3 * step] = (p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 * 2 + q4 * 2 + q5 + q6 * 4 + 8) >> 4;
            fb[s + 4 * step] = (p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 * 2 + q5 * 2 + q6 * 5 + 8) >> 4;
            fb[s + 5 * step] = (p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 * 2 + q6 * 7 + 8) >> 4;
        }
        else if (flat) Filter8Flat(fb, s, step, p3, p2, p1, p0, q0, q1, q2, q3);
        else Filter4(fb, s, step, hevThr, bd);
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 parse kernel, inter frames' mode info: port of libaom v3.15.3 decodemv.c (read_inter_frame_mode_info,
// read_inter_segment_id, read_skip_mode, read_is_inter_block, read_intra_block_mode_info, read_inter_block_mode_info,
// read_ref_frames, read_inter_mode / read_inter_compound_mode / read_drl_idx, read_mv / read_mv_component / assign_mv,
// read_interintra_mode, read_motion_mode, read_mb_interp_filter), pred_common.c / .h (the reference, interpolation filter,
// intra-inter, compound and skip contexts), mvref_common.c av1_findSamples (the warped sample count) and reconinter.c
// av1_count_overlappable_neighbors. The reference MV stack is Av1MvRef.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static partial class Av1ParseKernels
{
    // modes
    private const int NearestMv = 13, NearMv = 14, GlobalMvMode = 15, NewMvMode = 16, NearestNearestMv = 17, NearNearMv = 18,
        NearestNewMv = 19, NewNearestMv = 20, NearNewMv = 21, NewNearMv = 22, GlobalGlobalMv = 23, NewNewMv = 24;
    // reference frames
    private const int LastFrame = 1, Last2Frame = 2, Last3Frame = 3, GoldenFrame = 4, BwdrefFrame = 5, Altref2Frame = 6, AltrefFrame = 7;

    /// <summary>is_inter_block: an inter block, or an intrabc block.</summary>
    private static bool IsInter(ArrayView<int> mi, int m) => mi[m + Av1Mi.RefFrame] > 0 || mi[m + Av1Mi.IntraBc] != 0;
    private static bool HasSecondRef(ArrayView<int> mi, int m) => mi[m + Av1Mi.RefFrame1] > 0;
    private static bool IsBackward(int rf) => rf >= BwdrefFrame && rf <= AltrefFrame;

    /// <summary>has_uni_comp_refs: both references on the same side.</summary>
    private static bool HasUniCompRefs(ArrayView<int> mi, int m)
        => HasSecondRef(mi, m) && !(IsBackward(mi[m + Av1Mi.RefFrame]) ^ IsBackward(mi[m + Av1Mi.RefFrame1]));

    private static bool SegFeature(ArrayView<int> st, int fm, int segment, int feature)
        => st[fm + Av1FrameMeta.SegEnabled] != 0 && ((st[fm + Av1FrameMeta.SegFeatureMask + segment] >> feature) & 1) != 0;

    private const int SegLvlRefFrame = 5, SegLvlSkip = 6, SegLvlGlobalMv = 7;

    /// <summary>av1_get_intra_inter_context.</summary>
    private static int IntraInterCtx(ArrayView<int> mi, int a, int l)
    {
        if (a >= 0 && l >= 0)
        {
            bool ai = !IsInter(mi, a), li = !IsInter(mi, l);
            return li && ai ? 3 : (li || ai ? 1 : 0);
        }
        if (a >= 0 || l >= 0) return 2 * (!IsInter(mi, a >= 0 ? a : l) ? 1 : 0);
        return 0;
    }

    /// <summary>av1_get_reference_mode_context.</summary>
    private static int ReferenceModeCtx(ArrayView<int> mi, int a, int l)
    {
        if (a >= 0 && l >= 0)
        {
            if (!HasSecondRef(mi, a) && !HasSecondRef(mi, l))
                return (IsBackward(mi[a + Av1Mi.RefFrame]) ? 1 : 0) ^ (IsBackward(mi[l + Av1Mi.RefFrame]) ? 1 : 0);
            if (!HasSecondRef(mi, a)) return 2 + (IsBackward(mi[a + Av1Mi.RefFrame]) || !IsInter(mi, a) ? 1 : 0);
            if (!HasSecondRef(mi, l)) return 2 + (IsBackward(mi[l + Av1Mi.RefFrame]) || !IsInter(mi, l) ? 1 : 0);
            return 4;
        }
        if (a >= 0 || l >= 0)
        {
            int e = a >= 0 ? a : l;
            return !HasSecondRef(mi, e) ? (IsBackward(mi[e + Av1Mi.RefFrame]) ? 1 : 0) : 3;
        }
        return 1;
    }

    /// <summary>av1_get_comp_reference_type_context.</summary>
    private static int CompRefTypeCtx(ArrayView<int> mi, int a, int l)
    {
        if (a >= 0 && l >= 0)
        {
            bool ai = !IsInter(mi, a), li = !IsInter(mi, l);
            if (ai && li) return 2;
            if (ai || li)
            {
                int inter = ai ? l : a;
                if (!HasSecondRef(mi, inter)) return 2;
                return 1 + 2 * (HasUniCompRefs(mi, inter) ? 1 : 0);
            }
            bool aSg = !HasSecondRef(mi, a), lSg = !HasSecondRef(mi, l);
            int frfa = mi[a + Av1Mi.RefFrame], frfl = mi[l + Av1Mi.RefFrame];
            if (aSg && lSg) return 1 + 2 * (!(IsBackward(frfa) ^ IsBackward(frfl)) ? 1 : 0);
            if (lSg || aSg)
            {
                bool uni = aSg ? HasUniCompRefs(mi, l) : HasUniCompRefs(mi, a);
                if (!uni) return 1;
                return 3 + (!(IsBackward(frfa) ^ IsBackward(frfl)) ? 1 : 0);
            }
            bool aUni = HasUniCompRefs(mi, a), lUni = HasUniCompRefs(mi, l);
            if (!aUni && !lUni) return 0;
            if (!aUni || !lUni) return 2;
            return 3 + (!((frfa == BwdrefFrame) ^ (frfl == BwdrefFrame)) ? 1 : 0);
        }
        if (a >= 0 || l >= 0)
        {
            int e = a >= 0 ? a : l;
            if (!IsInter(mi, e)) return 2;
            if (!HasSecondRef(mi, e)) return 2;
            return 4 * (HasUniCompRefs(mi, e) ? 1 : 0);
        }
        return 2;
    }

    /// <summary>The three-way count comparison of the reference bit contexts.</summary>
    private static int CountCtx(int x, int y) => x == y ? 1 : (x < y ? 0 : 2);

    private static int AddOne(ArrayView<int> cnt, int at, ArrayView<int> mi, int m)
    {
        if (m < 0 || !IsInter(mi, m)) return 0;
        cnt[at + mi[m + Av1Mi.RefFrame]]++;
        if (HasSecondRef(mi, m)) cnt[at + mi[m + Av1Mi.RefFrame1]]++;
        return 0;
    }

    /// <summary>read_ref_frames: ref_frame[0] | ref_frame[1] (NONE -1) packed as rf0 | (rf1 + 1) << 8.</summary>
    private static int ReadRefFrames(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> tab, ArrayView<int> st, int fm, ArrayView<int> mi, int a, int l, int segment, int bsize, bool skipMode, ArrayView<int> cnt, int cntAt)
    {
        if (skipMode) return (st[fm + Av1FrameMeta.SkipModeRef0]) | ((st[fm + Av1FrameMeta.SkipModeRef1] + 1) << 8);
        if (SegFeature(st, fm, segment, SegLvlRefFrame))
            return st[fm + Av1FrameMeta.SegFeatureData + segment * 8 + SegLvlRefFrame] | (0 << 8);
        if (SegFeature(st, fm, segment, SegLvlSkip) || SegFeature(st, fm, segment, SegLvlGlobalMv))
            return LastFrame | (0 << 8);
        // av1_collect_neighbors_ref_counts
        for (int i = 0; i < 8; i++) cnt[cntAt + i] = 0;
        AddOne(cnt, cntAt, mi, a);
        AddOne(cnt, cntAt, mi, l);
        int c1 = cnt[cntAt + 1], c2 = cnt[cntAt + 2], c3 = cnt[cntAt + 3], c4 = cnt[cntAt + 4];
        int c5 = cnt[cntAt + 5], c6 = cnt[cntAt + 6], c7 = cnt[cntAt + 7];
        bool compound = false;
        int bw = T(tab, Av1Tables.BlockSizeWide, bsize), bh = T(tab, Av1Tables.BlockSizeHigh, bsize);
        if ((bw < bh ? bw : bh) >= 8 && st[fm + Av1FrameMeta.ReferenceMode] == 2)   // REFERENCE_MODE_SELECT
            compound = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompInterCdf + ReferenceModeCtx(mi, a, l) * 3, upd) != 0;
        if (compound)
        {
            int typeCtx = CompRefTypeCtx(mi, a, l);
            int bidir = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompRefTypeCdf + typeCtx * 3, upd);
            if (bidir == 0)
            {
                // UNIDIR_COMP_REFERENCE: uni_comp_ref_cdf[ctx][p][3]
                int ctx0 = CountCtx(c1 + c2 + c3 + c4, c5 + c6 + c7);
                if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.UniCompRefCdf + (ctx0 * 3 + 0) * 3, upd) != 0)
                    return BwdrefFrame | ((AltrefFrame + 1) << 8);
                int ctx1 = CountCtx(c2, c3 + c4);
                if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.UniCompRefCdf + (ctx1 * 3 + 1) * 3, upd) != 0)
                {
                    int ctx2 = CountCtx(c3, c4);
                    bool gld = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.UniCompRefCdf + (ctx2 * 3 + 2) * 3, upd) != 0;
                    return LastFrame | ((gld ? GoldenFrame : Last3Frame) + 1) << 8;
                }
                return LastFrame | ((Last2Frame + 1) << 8);
            }
            // BIDIR: comp_ref_cdf[ctx][p][3], comp_bwdref_cdf[ctx][p][3]
            int fwd;
            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompRefCdf + (CountCtx(c1 + c2, c3 + c4) * 3 + 0) * 3, upd) == 0)
                fwd = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompRefCdf + (CountCtx(c1, c2) * 3 + 1) * 3, upd) != 0 ? Last2Frame : LastFrame;
            else
                fwd = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompRefCdf + (CountCtx(c3, c4) * 3 + 2) * 3, upd) != 0 ? GoldenFrame : Last3Frame;
            int bwd;
            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompBwdrefCdf + (CountCtx(c5 + c6, c7) * 2 + 0) * 3, upd) == 0)
                bwd = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompBwdrefCdf + (CountCtx(c5, c6) * 2 + 1) * 3, upd) != 0 ? Altref2Frame : BwdrefFrame;
            else bwd = AltrefFrame;
            return fwd | ((bwd + 1) << 8);
        }
        // SINGLE_REFERENCE: single_ref_cdf[ctx][p][3]
        int rf;
        if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SingleRefCdf + (CountCtx(c1 + c2 + c3 + c4, c5 + c6 + c7) * 6 + 0) * 3, upd) != 0)
        {
            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SingleRefCdf + (CountCtx(c5 + c6, c7) * 6 + 1) * 3, upd) == 0)
                rf = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SingleRefCdf + (CountCtx(c5, c6) * 6 + 5) * 3, upd) != 0 ? Altref2Frame : BwdrefFrame;
            else rf = AltrefFrame;
        }
        else
        {
            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SingleRefCdf + (CountCtx(c1 + c2, c3 + c4) * 6 + 2) * 3, upd) != 0)
                rf = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SingleRefCdf + (CountCtx(c3, c4) * 6 + 4) * 3, upd) != 0 ? GoldenFrame : Last3Frame;
            else
                rf = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SingleRefCdf + (CountCtx(c1, c2) * 6 + 3) * 3, upd) != 0 ? Last2Frame : LastFrame;
        }
        return rf | (0 << 8);
    }

    /// <summary>read_mv_component of nmvc component comp (0 row, 1 col).</summary>
    private static int ReadMvComponent(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, int comp, bool useSubpel, bool useHp)
    {
        int b = comp == 0 ? 0 : Av1ContextLayout.NmvcC1ClassesCdf - Av1ContextLayout.NmvcC0ClassesCdf;
        int sign = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.NmvcC0SignCdf + b, upd);
        int mvClass = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.NmvcC0ClassesCdf + b, 11, upd);
        bool class0 = mvClass == 0;
        int mag, dd;
        if (class0)
        {
            dd = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.NmvcC0Class0Cdf + b, 2, upd);
            mag = 0;
        }
        else
        {
            int n = mvClass + 1 - 1;   // CLASS0_BITS 1
            dd = 0;
            for (int i = 0; i < n; ++i)
                dd |= Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.NmvcC0BitsCdf + b + i * 3, upd) << i;
            mag = 2 << (mvClass + 2);   // CLASS0_SIZE << (mv_class + 2)
        }
        int fr, hp;
        if (useSubpel)
        {
            fr = class0
                ? Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.NmvcC0Class0FpCdf + b + dd * 5, 4, upd)
                : Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.NmvcC0FpCdf + b, 4, upd);
            hp = useHp
                ? Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + (class0 ? Av1ContextLayout.NmvcC0Class0HpCdf : Av1ContextLayout.NmvcC0HpCdf) + b, upd)
                : 1;
        }
        else { fr = 3; hp = 1; }
        mag += ((dd << 3) | (fr << 1) | hp) + 1;
        return sign != 0 ? -mag : mag;
    }

    /// <summary>read_mv: ref + the coded difference (precision: 0 none, 1 low, 2 high).</summary>
    private static int ReadMv(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, int refMv, int precision)
    {
        int joint = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.NmvcJointsCdf, 4, upd);
        int dr = 0, dc = 0;
        // row (MV_JOINT_HZVNZ / HNZVNZ), then column (HNZVZ / HNZVNZ), through one ReadMvComponent call site
        for (int comp = 0; comp < 2; comp++)
        {
            bool coded = comp == 0 ? (joint == 2 || joint == 3) : (joint == 1 || joint == 3);
            if (!coded) continue;
            int v = ReadMvComponent(ref r, d, ctx, cx, upd, comp, precision > 0, precision > 1);
            if (comp == 0) dr = v; else dc = v;
        }
        return Av1Mv.Make(Av1Mv.Row(refMv) + dr, Av1Mv.Col(refMv) + dc);
    }

    /// <summary>av1_get_pred_context_switchable_interp.</summary>
    private static int InterpCtx(ArrayView<int> mi, int a, int l, int rf0, int rf1, int dir)
    {
        int ctx = (rf1 > 0 ? 4 : 0) + (dir & 1) * 8;   // INTER_FILTER_COMP_OFFSET 4, INTER_FILTER_DIR_OFFSET 8 (libaom filter.h)
        int leftType = 3, aboveType = 3;               // SWITCHABLE_FILTERS
        if (l >= 0 && (mi[l + Av1Mi.RefFrame] == rf0 || mi[l + Av1Mi.RefFrame1] == rf0))
            leftType = (mi[l + Av1Mi.InterpFilter] >> ((dir & 1) * 16)) & 0xFFFF;
        if (a >= 0 && (mi[a + Av1Mi.RefFrame] == rf0 || mi[a + Av1Mi.RefFrame1] == rf0))
            aboveType = (mi[a + Av1Mi.InterpFilter] >> ((dir & 1) * 16)) & 0xFFFF;
        if (leftType == aboveType) ctx += leftType;
        else if (leftType == 3) ctx += aboveType;
        else if (aboveType == 3) ctx += leftType;
        else ctx += 3;
        return ctx;
    }

    /// <summary>av1_count_overlappable_neighbors != 0 (the above row, then the left column, in libaom's steps).</summary>
    private static bool HasOverlappableNeighbor(ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> tab,
        int miRow, int miCol, int w4, int h4, bool up, bool left)
    {
        int miRows = st[fm + Av1FrameMeta.MiRows], miCols = st[fm + Av1FrameMeta.MiCols];
        if (up)
        {
            int end = miCol + w4 < miCols ? miCol + w4 : miCols;
            for (int c = miCol; c < end;)
            {
                int m = MiAt(st, fm, miRow - 1, c);
                int step = T(tab, Av1Tables.MiSizeWide, mi[m + Av1Mi.BSize] - 1);
                step = step < 16 ? step : 16;
                if (step == 1) { c &= ~1; m = MiAt(st, fm, miRow - 1, c + 1); step = 2; }
                if (IsInter(mi, m)) return true;
                c += step;
            }
        }
        if (left)
        {
            int end = miRow + h4 < miRows ? miRow + h4 : miRows;
            for (int rr = miRow; rr < end;)
            {
                int m = MiAt(st, fm, rr, miCol - 1);
                int step = T(tab, Av1Tables.MiSizeHigh, mi[m + Av1Mi.BSize] - 1);
                step = step < 16 ? step : 16;
                if (step == 1) { rr &= ~1; m = MiAt(st, fm, rr + 1, miCol - 1); step = 2; }
                if (IsInter(mi, m)) return true;
                rr += step;
            }
        }
        return false;
    }

    /// <summary>record_samples: a neighbour's centre (pts) and where its MV puts it (pts_inref), 1/8 pel, at sample np.</summary>
    private static void RecordSample(ArrayView<int> mi, ArrayView<int> tab, ArrayView<int> loc, int m, int np,
        int rowOffset, int signR, int colOffset, int signC)
    {
        int bs = mi[m + Av1Mi.BSize] - 1;
        int bw = T(tab, Av1Tables.BlockSizeWide, bs), bh = T(tab, Av1Tables.BlockSizeHigh, bs);
        int x = colOffset * 4 + signC * bw / 2 - 1, y = rowOffset * 4 + signR * bh / 2 - 1;
        int mv = mi[m + Av1Mi.Mv0];
        loc[LWarpPts + np * 2] = x * 8; loc[LWarpPts + np * 2 + 1] = y * 8;
        loc[LWarpInref + np * 2] = x * 8 + Av1Mv.Col(mv); loc[LWarpInref + np * 2 + 1] = y * 8 + Av1Mv.Row(mv);
    }

    /// <summary>av1_findSamples: the warped-motion samples (at most LEAST_SQUARES_SAMPLES_MAX 8) into loc, their count.</summary>
    public static int FindSamplesCount(ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> tab, ArrayView<int> loc, int miRow, int miCol,
        int w4, int h4, int rf0, bool up, bool left, int tileColEnd, int tileRowStart, int tileColStart, int tileRowEnd, int sbSize, int partition)
    {
        int np = 0;
        bool doTl = true, doTr = true;
        int miRows = st[fm + Av1FrameMeta.MiRows], miCols = st[fm + Av1FrameMeta.MiCols];
        if (up)
        {
            int m = MiAt(st, fm, miRow - 1, miCol);
            int sbw = T(tab, Av1Tables.MiSizeWide, mi[m + Av1Mi.BSize] - 1);
            if (w4 <= sbw)
            {
                int colOffset = -(miCol % sbw);   // C: -mi_col % w
                if (colOffset < 0) doTl = false;
                if (colOffset + sbw > w4) doTr = false;
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, m, np, 0, -1, colOffset, 1); if (++np >= 8) return 8; }
            }
            else
            {
                int lim = w4 < miCols - miCol ? w4 : miCols - miCol;
                for (int i = 0; i < lim; i += sbw)
                {
                    m = MiAt(st, fm, miRow - 1, miCol + i);
                    sbw = T(tab, Av1Tables.MiSizeWide, mi[m + Av1Mi.BSize] - 1);
                    if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, m, np, 0, -1, i, 1); if (++np >= 8) return 8; }
                }
            }
        }
        if (left)
        {
            int m = MiAt(st, fm, miRow, miCol - 1);
            int sbh = T(tab, Av1Tables.MiSizeHigh, mi[m + Av1Mi.BSize] - 1);
            if (h4 <= sbh)
            {
                int rowOffset = -(miRow % sbh);
                if (rowOffset < 0) doTl = false;
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, m, np, rowOffset, 1, 0, -1); np++; if (np >= 8) return 8; }
            }
            else
            {
                int lim = h4 < miRows - miRow ? h4 : miRows - miRow;
                for (int i = 0; i < lim; i += sbh)
                {
                    m = MiAt(st, fm, miRow + i, miCol - 1);
                    sbh = T(tab, Av1Tables.MiSizeHigh, mi[m + Av1Mi.BSize] - 1);
                    if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, m, np, i, 1, 0, -1); if (++np >= 8) return 8; }
                }
            }
        }
        if (doTl && left && up)
        {
            int m = MiAt(st, fm, miRow - 1, miCol - 1);
            if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, m, np, 0, -1, 0, -1); if (++np >= 8) return 8; }
        }
        if (doTr)
        {
            var b = new Av1MvRef.Block { MiRow = miRow, MiCol = miCol, W4 = w4, H4 = h4, Partition = partition };
            int bs = w4 > h4 ? w4 : h4;
            if (Av1MvRef.HasTopRightPublic(st, ref b, bs)
                && !(miRow - 1 < tileRowStart || miCol + w4 < tileColStart || miRow - 1 >= tileRowEnd || miCol + w4 >= tileColEnd))
            {
                int m = MiAt(st, fm, miRow - 1, miCol + w4);
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, m, np, 0, -1, w4, 1); if (++np >= 8) return 8; }
            }
        }
        return np;
    }

    /// <summary>av1_is_wedge_used: av1_wedge_params_lookup[bsize].wedge_types &gt; 0 (Av1Tables.WedgeTypes, from libaom).</summary>
    private static bool WedgeUsed(ArrayView<int> tab, int bsize) => T(tab, Av1Tables.WedgeTypes, bsize) > 0;

    private static void SetSegMap(ArrayView<int> st, int fm, int miRow, int miCol, int xMis, int yMis, int segment)
    {
        int at = st[fm + Av1FrameMeta.SegMapAt], miCols = st[fm + Av1FrameMeta.MiCols];
        for (int y = 0; y < yMis; y++)
            for (int x = 0; x < xMis; x++) st[at + (miRow + y) * miCols + miCol + x] = segment;
    }

    /// <summary>get_predicted_segment_id: the smallest id of the previous map over the block (0 without one).</summary>
    private static int PredictedSegmentId(ArrayView<int> st, int fm, int miRow, int miCol, int xMis, int yMis)
    {
        int prev = st[fm + Av1FrameMeta.PrevSegMapAt];
        if (prev < 0) return 0;
        int miCols = st[fm + Av1FrameMeta.MiCols];
        int seg = 255;
        for (int y = 0; y < yMis; y++)
            for (int x = 0; x < xMis; x++)
            {
                int v = st[prev + (miRow + y) * miCols + miCol + x];
                seg = v < seg ? v : seg;
            }
        return seg;
    }

    /// <summary>read_inter_segment_id (writes this frame's map); segPredicted = seg_id_predicted.</summary>
    private static int ReadInterSegmentId(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> st, int fm, ArrayView<int> mi, int miRow, int miCol, int xMis, int yMis, bool up, bool leftAv,
        int aboveMi, int leftMi, bool preskip, int skip, ref int segPredicted)
    {
        if (st[fm + Av1FrameMeta.SegEnabled] == 0) return 0;
        if (st[fm + Av1FrameMeta.SegUpdateMap] == 0)
        {
            // copy_segment_id: the previous map's cells (zero without one), and the predicted id
            int prev = st[fm + Av1FrameMeta.PrevSegMapAt], at = st[fm + Av1FrameMeta.SegMapAt], miCols = st[fm + Av1FrameMeta.MiCols];
            for (int y = 0; y < yMis; y++)
                for (int x = 0; x < xMis; x++)
                    st[at + (miRow + y) * miCols + miCol + x] = prev < 0 ? 0 : st[prev + (miRow + y) * miCols + miCol + x];
            return PredictedSegmentId(st, fm, miRow, miCol, xMis, yMis);
        }
        int segment;
        if (preskip)
        {
            if (st[fm + Av1FrameMeta.SegIdPreSkip] == 0) return 0;
        }
        else if (skip != 0)
        {
            if (st[fm + Av1FrameMeta.SegTemporalUpdate] != 0) segPredicted = 0;
            segment = ReadIntraSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, up, leftAv, 1);   // the spatial prediction
            SetSegMap(st, fm, miRow, miCol, xMis, yMis, segment);
            return segment;
        }
        if (st[fm + Av1FrameMeta.SegTemporalUpdate] != 0)
        {
            int pctx = (aboveMi >= 0 ? mi[aboveMi + Av1Mi.SegPredicted] : 0) + (leftMi >= 0 ? mi[leftMi + Av1Mi.SegPredicted] : 0);
            segPredicted = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SegPredCdf + pctx * 3, upd);
            segment = segPredicted != 0 ? PredictedSegmentId(st, fm, miRow, miCol, xMis, yMis)
                : ReadIntraSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, up, leftAv, 0);
        }
        else segment = ReadIntraSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, up, leftAv, 0);
        SetSegMap(st, fm, miRow, miCol, xMis, yMis, segment);
        return segment;
    }

    /// <summary>read_skip_mode.</summary>
    private static int ReadSkipMode(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> tab, ArrayView<int> st, int fm, ArrayView<int> mi, int aboveMi, int leftMi, int segment, int bsize)
    {
        if (st[fm + Av1FrameMeta.SkipModeFlag] == 0) return 0;
        if (SegFeature(st, fm, segment, SegLvlSkip)) return 0;
        int bw = T(tab, Av1Tables.BlockSizeWide, bsize), bh = T(tab, Av1Tables.BlockSizeHigh, bsize);
        if ((bw < bh ? bw : bh) < 8) return 0;
        if (SegFeature(st, fm, segment, SegLvlRefFrame) || SegFeature(st, fm, segment, SegLvlGlobalMv)) return 0;
        int sctx = (aboveMi >= 0 ? mi[aboveMi + Av1Mi.SkipMode] : 0) + (leftMi >= 0 ? mi[leftMi + Av1Mi.SkipMode] : 0);
        return Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SkipModeCdfs + sctx * 3, upd);
    }

    /// <summary>read_is_inter_block.</summary>
    private static bool ReadIsInter(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> st, int fm, ArrayView<int> mi, int aboveMi, int leftMi, int segment)
    {
        if (SegFeature(st, fm, segment, SegLvlRefFrame))
        {
            int frame = st[fm + Av1FrameMeta.SegFeatureData + segment * 8 + SegLvlRefFrame];
            if (frame < LastFrame) return false;
            return frame != 0;
        }
        if (SegFeature(st, fm, segment, SegLvlGlobalMv)) return true;
        return Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.IntraInterCdf + IntraInterCtx(mi, aboveMi, leftMi) * 3, upd) != 0;
    }

    /// <summary>The block's inter mode info (read_inter_block_mode_info), returned packed in the out values.</summary>
    private static void ReadInterBlock(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> tab, ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> loc, int aboveMi, int leftMi,
        int miRow, int miCol, int bsize, int partition, int segment, bool skipMode, bool up, bool leftAv,
        int tileRowStart, int tileColStart, int tileRowEnd, int tileColEnd, bool intrabc,
        out int rf0, out int rf1, out int mode, out int mv0, out int mv1, out int interp, out int motionMode,
        out int compType, out int compIdx, out int interIntra)
    {
        interp = 0; motionMode = 0; compType = 0; compIdx = 1; interIntra = 0;
        int w4 = T(tab, Av1Tables.MiSizeWide, bsize), h4 = T(tab, Av1Tables.MiSizeHigh, bsize);
        // intrabc (read_intrabc_info) shares this one call site of the MV stack search: references INTRA_FRAME / NONE
        int refs = intrabc ? 0 : ReadRefFrames(ref r, d, ctx, cx, upd, tab, st, fm, mi, aboveMi, leftMi, segment, bsize, skipMode, loc, LCnt);
        rf0 = refs & 0xFF;
        rf1 = (refs >> 8) - 1;
        bool isCompound = rf1 > 0;
        int refType = Av1MvRef.RefFrameType(rf0, rf1);
        var blk = new Av1MvRef.Block
        {
            MiRow = miRow, MiCol = miCol, W4 = w4, H4 = h4, Bsize = bsize, Partition = partition,
            TileRowStart = tileRowStart, TileRowEnd = tileRowEnd, TileColStart = tileColStart, TileColEnd = tileColEnd,
            Up = up, Left = leftAv,
        };
        int s = LMvRef;
        int count = Av1MvRef.Find(st, mi, tab, ref blk, refType, loc, s, out int modeCtx);
        bool allowHp = st[fm + Av1FrameMeta.AllowHp] != 0, forceInt = st[fm + Av1FrameMeta.ForceIntegerMv] != 0;
        // assign_mv's inputs; every coded MV is read by ONE ReadMv call site (shader compilers inline every call)
        int refMv0 = 0, refMv1 = 0, precision = 0, mvCx = cx;
        bool read0 = false, read1 = false;
        mv0 = 0; mv1 = 0;
        if (intrabc)
        {
            // read_intrabc_info: DC_PRED, BILINEAR, the DV from the reference DV (no sub-pel, the ndvc contexts)
            mode = 0; interp = 3 | (3 << 16); motionMode = 0; compType = 0; compIdx = 1; interIntra = 0;
            refMv0 = IntrabcDvRef(st, fm, loc, miRow, tileRowStart);
            read0 = true;
            mvCx = cx + (Av1ContextLayout.NdvcJointsCdf - Av1ContextLayout.NmvcJointsCdf);
            goto AssignMv;
        }
        int refMvIdx = 0;
        if (skipMode) mode = NearestNearestMv;
        else if (SegFeature(st, fm, segment, SegLvlSkip) || SegFeature(st, fm, segment, SegLvlGlobalMv)) mode = GlobalMvMode;
        else
        {
            int mctx = Av1MvRef.ModeContextAnalyzer(modeCtx, rf1);
            if (isCompound)
                mode = NearestNearestMv + Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.InterCompoundModeCdf + mctx * 9, 8, upd);
            else
            {
                // read_inter_mode
                if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.NewmvCdf + (mctx & 7) * 3, upd) == 0) mode = NewMvMode;
                else if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.ZeromvCdf + ((mctx >> 3) & 1) * 3, upd) == 0) mode = GlobalMvMode;
                else mode = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.RefmvCdf + ((mctx >> 4) & 15) * 3, upd) == 0 ? NearestMv : NearMv;
            }
            // read_drl_idx
            if (mode == NewMvMode || mode == NewNewMv)
            {
                for (int idx = 0; idx < 2; ++idx)
                    if (count > idx + 1)
                    {
                        int drl = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.DrlCdf + Av1MvRef.DrlCtx(loc, s, idx) * 3, upd);
                        refMvIdx = idx + drl;
                        if (drl == 0) break;
                    }
            }
            else if (mode == NearMv || mode == NearNearMv || mode == NearNewMv || mode == NewNearMv)   // have_nearmv_in_inter_mode
            {
                for (int idx = 1; idx < 3; ++idx)
                    if (count > idx + 1)
                    {
                        int drl = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.DrlCdf + Av1MvRef.DrlCtx(loc, s, idx) * 3, upd);
                        refMvIdx = idx + drl - 1;
                        if (drl == 0) break;
                    }
            }
        }
        // nearest / near / ref MVs
        int nearest0 = 0, nearest1 = 0, near0 = 0, near1 = 0;
        if (!isCompound && mode != GlobalMvMode)
        {
            // av1_find_best_ref_mvs over mv_ref_list (SCompList)
            nearest0 = Av1Mv.Lower(loc[s + Av1MvRef.SCompList], allowHp, forceInt);
            near0 = Av1Mv.Lower(loc[s + Av1MvRef.SCompList + 1], allowHp, forceInt);
        }
        if (isCompound && mode != GlobalGlobalMv)
        {
            int ri = refMvIdx + 1;
            nearest0 = Av1Mv.Lower(loc[s + Av1MvRef.SThis], allowHp, forceInt);
            nearest1 = Av1Mv.Lower(loc[s + Av1MvRef.SComp], allowHp, forceInt);
            near0 = Av1Mv.Lower(loc[s + Av1MvRef.SThis + ri], allowHp, forceInt);
            near1 = Av1Mv.Lower(loc[s + Av1MvRef.SComp + ri], allowHp, forceInt);
        }
        else if (refMvIdx > 0 && mode == NearMv)
            near0 = loc[s + Av1MvRef.SThis + 1 + refMvIdx];
        refMv0 = nearest0; refMv1 = nearest1;
        if (isCompound)
        {
            int ri = refMvIdx;
            if (mode == NearNewMv || mode == NewNearMv) ri = 1 + refMvIdx;
            if (mode == NewNewMv || mode == NewNearestMv || mode == NewNearMv) refMv0 = loc[s + Av1MvRef.SThis + ri];   // compound_ref0_mode == NEWMV
            if (mode == NewNewMv || mode == NearestNewMv || mode == NearNewMv) refMv1 = loc[s + Av1MvRef.SComp + ri];   // compound_ref1_mode == NEWMV
        }
        else if (mode == NewMvMode && count > 1) refMv0 = loc[s + Av1MvRef.SThis + refMvIdx];
        // assign_mv: the MVs the mode takes from the stack / global motion; the NEWMV halves are read below
        precision = forceInt ? 0 : (allowHp ? 2 : 1);
        read0 = mode == NewMvMode || mode == NewNewMv || mode == NewNearestMv || mode == NewNearMv;
        read1 = mode == NewNewMv || mode == NearestNewMv || mode == NearNewMv;
        if (mode == NearestMv || mode == NearestNearestMv || mode == NearestNewMv) mv0 = nearest0;
        else if (mode == NearMv || mode == NearNearMv || mode == NearNewMv) mv0 = near0;
        else if (mode == GlobalMvMode || mode == GlobalGlobalMv) mv0 = Av1MvRef.GlobalMotionMv(st, tab, rf0, bsize, miRow, miCol);
        if (mode == NearestNearestMv || mode == NewNearestMv) mv1 = nearest1;
        else if (mode == NearNearMv || mode == NewNearMv) mv1 = near1;
        else if (mode == GlobalGlobalMv) mv1 = Av1MvRef.GlobalMotionMv(st, tab, rf1, bsize, miRow, miCol);
    AssignMv:
        for (int k = 0; k < 2; k++)
        {
            if (!(k == 0 ? read0 : read1)) continue;
            int v = ReadMv(ref r, d, ctx, mvCx, upd, k == 0 ? refMv0 : refMv1, precision);
            if (k == 0) mv0 = v; else mv1 = v;
        }
        if (intrabc)
        {
            mv0 = Av1Mv.Make((Av1Mv.Row(mv0) >> 3) * 8, (Av1Mv.Col(mv0) >> 3) * 8);   // DV: whole pixels
            return;
        }
        // inter-intra
        interIntra = 0;
        int sizeGroup = T(tab, Av1Tables.SizeGroupLookup, bsize);
        if (st[fm + Av1FrameMeta.EnableInterintra] != 0 && !skipMode && bsize >= 3 && bsize <= 9
            && mode >= NearestMv && mode <= NewMvMode && rf0 > 0 && rf1 <= 0)
        {
            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.InterintraCdf + sizeGroup * 3, upd) != 0)
            {
                int iiMode = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.InterintraModeCdf + sizeGroup * 5, 4, upd);
                rf1 = 0;   // INTRA_FRAME
                int useWedge = 0, wedgeIdx = 0;
                if (WedgeUsed(tab, bsize))
                {
                    useWedge = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.WedgeInterintraCdf + bsize * 3, upd);
                    if (useWedge != 0) wedgeIdx = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.WedgeIdxCdf + bsize * 17, 16, upd);
                }
                interIntra = iiMode | (useWedge << 4) | (wedgeIdx << 5);
            }
        }
        // motion mode
        motionMode = 0;
        int bw = T(tab, Av1Tables.BlockSizeWide, bsize), bh = T(tab, Av1Tables.BlockSizeHigh, bsize);
        bool motionAllowedBsize = (bw < bh ? bw : bh) >= 8;
        int numProjRef = 0;
        if (motionAllowedBsize && !skipMode && rf1 <= 0)
            numProjRef = FindSamplesCount(st, fm, mi, tab, loc, miRow, miCol, w4, h4, rf0, up, leftAv, tileColEnd, tileRowStart, tileColStart, tileRowEnd,
                st[fm + Av1FrameMeta.Sb128] != 0 ? 15 : 12, partition);
        bool overlappable = motionAllowedBsize && HasOverlappableNeighbor(st, fm, mi, tab, miRow, miCol, w4, h4, up, leftAv);
        if (rf1 != 0 && st[fm + Av1FrameMeta.SwitchableMotionMode] != 0 && !skipMode && overlappable)
        {
            // motion_mode_allowed
            int allowed = 0;
            int gmType = st[fm + Av1FrameMeta.GmType + rf0];
            bool globalBlock = (mode == GlobalMvMode || mode == GlobalGlobalMv) && gmType > 1 && (bw < bh ? bw : bh) >= 8;
            if (forceInt || !globalBlock)
            {
                if (motionAllowedBsize && mode >= NearestMv && rf1 != 0 && rf1 <= 0)
                    allowed = (numProjRef >= 1 && st[fm + Av1FrameMeta.AllowWarpedMotion] != 0 && !forceInt
                               && st[fm + Av1FrameMeta.RefScaled + rf0] == 0) ? 2 : 1;
            }
            if (allowed == 1) motionMode = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.ObmcCdf + bsize * 3, upd);
            else if (allowed == 2) motionMode = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.MotionModeCdf + bsize * 4, 3, upd);
        }
        if (motionMode == 2)
        {
            // WARPED_CAUSAL: the block's local warp model (av1_selectSamples, av1_find_projection), kept by its origin cell
            int np = numProjRef;
            if (np > 1) np = Av1Warp.SelectSamples(loc, LWarpPts, LWarpInref, np, Av1Mv.Row(mv0), Av1Mv.Col(mv0), bw, bh);
            Av1Warp.FindProjection(tab, loc, LWarpPts, LWarpInref, np, bw, bh, Av1Mv.Row(mv0), Av1Mv.Col(mv0), miRow, miCol, st,
                st[fm + Av1FrameMeta.WarpAt] + (miRow * st[fm + Av1FrameMeta.MiCols] + miCol) * Av1Warp.WarpInts);
        }
        // compound type
        int compGroupIdx = 0, compoundIdx = 1;
        compType = 0;   // COMPOUND_AVERAGE (libaom enum: COMPOUND_AVERAGE 0, COMPOUND_DISTWTD 1, COMPOUND_WEDGE 2, COMPOUND_DIFFWTD 3)
        if (rf1 > 0 && !skipMode)
        {
            bool maskedUsed = (bw < bh ? bw : bh) >= 8 && st[fm + Av1FrameMeta.EnableMaskedCompound] != 0;
            if (maskedUsed)
            {
                int gctx = CompGroupIdxCtx(mi, aboveMi, leftMi);
                compGroupIdx = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompGroupIdxCdf + gctx * 3, upd);
            }
            if (compGroupIdx == 0)
            {
                if (st[fm + Av1FrameMeta.EnableDistWtd] != 0)
                {
                    int ictx = CompIndexCtx(st, fm, mi, aboveMi, leftMi, rf0, rf1);
                    compoundIdx = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompoundIndexCdf + ictx * 3, upd);
                    compType = compoundIdx != 0 ? 0 : 1;
                }
            }
            else
            {
                compType = WedgeUsed(tab, bsize)
                    ? 2 + Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.CompoundTypeCdf + bsize * 3, upd)
                    : 3;
                if (compType == 2)
                {
                    int wedgeIdx = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.WedgeIdxCdf + bsize * 17, 16, upd);
                    int sign = Av1SymbolGpu.ReadLiteral(ref r, d, 1);
                    compType |= (wedgeIdx << 4) | (sign << 8);
                }
                else compType |= Av1SymbolGpu.ReadLiteral(ref r, d, 1) << 9;   // MAX_DIFFWTD_MASK_BITS 1
            }
        }
        compIdx = compoundIdx | (compGroupIdx << 1);
        // read_mb_interp_filter
        int frameFilter = st[fm + Av1FrameMeta.InterpFilterFrame];
        bool nontransGlobal = (mode == GlobalMvMode || mode == GlobalGlobalMv) && (w4 < h4 ? w4 : h4) >= 2
            && st[fm + Av1FrameMeta.GmType + rf0] != 1 && (rf1 <= 0 || st[fm + Av1FrameMeta.GmType + rf1] != 1);
        if (skipMode || motionMode == 2 || nontransGlobal)
        {
            int f = frameFilter == 4 ? 0 : frameFilter;
            interp = f | (f << 16);
        }
        else if (frameFilter != 4) interp = frameFilter | (frameFilter << 16);
        else
        {
            int f0 = 0, f1 = 0;
            for (int dir = 0; dir < 2; ++dir)
            {
                int ictx = InterpCtx(mi, aboveMi, leftMi, rf0, rf1, dir);
                int f = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.SwitchableInterpCdf + ictx * 4, 3, upd);
                if (dir == 0) f0 = f; else f1 = f;
                if (st[fm + Av1FrameMeta.EnableDualFilter] == 0) { f1 = f0; break; }
            }
            interp = f0 | (f1 << 16);   // y_filter = ref0_filter[0], x_filter = ref0_filter[1]
        }
    }

    /// <summary>get_comp_group_idx_context.</summary>
    private static int CompGroupIdxCtx(ArrayView<int> mi, int a, int l)
    {
        int ac = 0, lc = 0;
        if (a >= 0) { if (HasSecondRef(mi, a)) ac = mi[a + Av1Mi.CompIdx] >> 1; else if (mi[a + Av1Mi.RefFrame] == AltrefFrame) ac = 3; }
        if (l >= 0) { if (HasSecondRef(mi, l)) lc = mi[l + Av1Mi.CompIdx] >> 1; else if (mi[l + Av1Mi.RefFrame] == AltrefFrame) lc = 3; }
        return ac + lc < 5 ? ac + lc : 5;
    }

    /// <summary>get_comp_index_context.</summary>
    private static int CompIndexCtx(ArrayView<int> st, int fm, ArrayView<int> mi, int a, int l, int rf0, int rf1)
    {
        int cur = st[fm + Av1FrameMeta.CurOrderHint];
        int bck = st[fm + Av1FrameMeta.RefOrderHint + rf0], fwd = st[fm + Av1FrameMeta.RefOrderHint + rf1];
        int fd = Av1MvRef.RelativeDist(st, fwd, cur), bd = Av1MvRef.RelativeDist(st, cur, bck);
        fd = fd < 0 ? -fd : fd;
        bd = bd < 0 ? -bd : bd;
        int ac = 0, lc = 0;
        if (a >= 0) { if (HasSecondRef(mi, a)) ac = mi[a + Av1Mi.CompIdx] & 1; else if (mi[a + Av1Mi.RefFrame] == AltrefFrame) ac = 1; }
        if (l >= 0) { if (HasSecondRef(mi, l)) lc = mi[l + Av1Mi.CompIdx] & 1; else if (mi[l + Av1Mi.RefFrame] == AltrefFrame) lc = 1; }
        return ac + lc + 3 * (fd == bd ? 1 : 0);
    }

    /// <summary>txfm_partition_context.</summary>
    private static int TxfmPartitionCtx(ArrayView<int> tab, int aboveCtx, int leftCtx, int bsize, int tx)
    {
        if (tx <= 0) return 0;
        int above = aboveCtx < T(tab, Av1Tables.TxSizeWide, tx) ? 1 : 0;
        int left = leftCtx < T(tab, Av1Tables.TxSizeHigh, tx) ? 1 : 0;
        int bw = T(tab, Av1Tables.BlockSizeWide, bsize), bh = T(tab, Av1Tables.BlockSizeHigh, bsize);
        int dim = bw > bh ? bw : bh;
        int maxTx = dim >= 64 ? 4 : (dim == 32 ? 3 : (dim == 16 ? 2 : (dim == 8 ? 1 : 0)));   // get_sqr_tx_size
        int category = 0;
        if (maxTx >= 1)
            category = ((T(tab, Av1Tables.TxsizeSqrUpMap, tx) != maxTx && maxTx > 1) ? 1 : 0) + (5 - 1 - maxTx) * 2;
        return category * 3 + above + left;
    }

    /// <summary>set_inter_tx_size over the region of <paramref name="region"/> at (r0, c0), clipped to the frame.</summary>
    private static void SetInterTx(ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> tab, int miRow, int miCol, int r0, int c0, int region, int txs)
    {
        int miRows = st[fm + Av1FrameMeta.MiRows], miCols = st[fm + Av1FrameMeta.MiCols];
        int hU = T(tab, Av1Tables.TxSizeHighUnit, region), wU = T(tab, Av1Tables.TxSizeWideUnit, region);
        for (int y = 0; y < hU; y++)
            for (int x = 0; x < wU; x++)
            {
                int rr = miRow + r0 + y, cc = miCol + c0 + x;
                if (rr < miRows && cc < miCols) mi[MiAt(st, fm, rr, cc) + Av1Mi.InterTxSize] = txs;
            }
    }

    /// <summary>txfm_partition_update: the above / left transform context over the region of txb, set to tx.</summary>
    private static void TxfmPartitionUpdate(ArrayView<int> st, ArrayView<int> tab, int aboveRow, int aw, int left, int miRow, int miCol,
        int r0, int c0, int tx, int txb)
    {
        int bs = T(tab, Av1Tables.TxsizeToBsize, txb);
        int bh = T(tab, Av1Tables.MiSizeHigh, bs), bw = T(tab, Av1Tables.MiSizeWide, bs);
        for (int k = 0; k < bh; k++) st[left + Av1Left.Txfm + ((miRow + r0 + k) & 31)] = T(tab, Av1Tables.TxSizeHigh, tx);
        for (int k = 0; k < bw; k++) st[aboveRow + Av1Above.Txfm * aw + miCol + c0 + k] = T(tab, Av1Tables.TxSizeWide, tx);
    }

    /// <summary>
    /// The transform size of an inter block: read_tx_size_vartx (TX_MODE_SELECT, not skipped, not lossless; depth at most
    /// MAX_VARTX_DEPTH 2, its recursion as nested loops) or read_tx_size + set_txfm_ctxs; inter_tx_size per 4x4. Returns
    /// mbmi->tx_size.
    /// </summary>
    private static int ReadInterTxSize(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> tab, ArrayView<int> st, int fm, ArrayView<int> mi, int aboveRow, int aw, int left,
        int miRow, int miCol, int bsize, int skip, bool lossless, int toRight, int toBottom)
    {
        int w4 = T(tab, Av1Tables.MiSizeWide, bsize), h4 = T(tab, Av1Tables.MiSizeHigh, bsize);
        int txMode = st[fm + Av1FrameMeta.TxMode];
        if (txMode == 2 && bsize > Block4x4 && skip == 0 && !lossless)
        {
            int maxTx = T(tab, Av1Tables.MaxTxsizeRectLookup, bsize);
            int maxBH = (T(tab, Av1Tables.BlockSizeHigh, bsize) + (toBottom < 0 ? toBottom >> 3 : 0)) >> 2;
            int maxBW = (T(tab, Av1Tables.BlockSizeWide, bsize) + (toRight < 0 ? toRight >> 3 : 0)) >> 2;
            int lastTx = maxTx;
            int sh0 = T(tab, Av1Tables.TxSizeHighUnit, maxTx), sw0 = T(tab, Av1Tables.TxSizeWideUnit, maxTx);
            for (int y0 = 0; y0 < h4; y0 += sh0)
                for (int x0 = 0; x0 < w4; x0 += sw0)
                {
                    // depth 0
                    if (y0 >= maxBH || x0 >= maxBW) continue;
                    int c0 = TxfmPartitionCtx(tab, st[aboveRow + Av1Above.Txfm * aw + miCol + x0], st[left + Av1Left.Txfm + ((miRow + y0) & 31)], bsize, maxTx);
                    if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.TxfmPartitionCdf + c0 * 3, upd) == 0)
                    {
                        SetInterTx(st, fm, mi, tab, miRow, miCol, y0, x0, maxTx, maxTx);
                        TxfmPartitionUpdate(st, tab, aboveRow, aw, left, miRow, miCol, y0, x0, maxTx, maxTx);
                        lastTx = maxTx;
                        continue;
                    }
                    int sub1 = T(tab, Av1Tables.SubTxSizeMap, maxTx);
                    if (sub1 == 0)
                    {
                        SetInterTx(st, fm, mi, tab, miRow, miCol, y0, x0, maxTx, 0);
                        TxfmPartitionUpdate(st, tab, aboveRow, aw, left, miRow, miCol, y0, x0, 0, maxTx);
                        lastTx = 0;
                        continue;
                    }
                    int sh1 = T(tab, Av1Tables.TxSizeHighUnit, sub1), sw1 = T(tab, Av1Tables.TxSizeWideUnit, sub1);
                    for (int y1 = 0; y1 < sh0; y1 += sh1)
                        for (int x1 = 0; x1 < sw0; x1 += sw1)
                        {
                            // depth 1
                            int ry1 = y0 + y1, rx1 = x0 + x1;
                            if (ry1 >= maxBH || rx1 >= maxBW) continue;
                            int c1 = TxfmPartitionCtx(tab, st[aboveRow + Av1Above.Txfm * aw + miCol + rx1], st[left + Av1Left.Txfm + ((miRow + ry1) & 31)], bsize, sub1);
                            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.TxfmPartitionCdf + c1 * 3, upd) == 0)
                            {
                                SetInterTx(st, fm, mi, tab, miRow, miCol, ry1, rx1, sub1, sub1);
                                TxfmPartitionUpdate(st, tab, aboveRow, aw, left, miRow, miCol, ry1, rx1, sub1, sub1);
                                lastTx = sub1;
                                continue;
                            }
                            int sub2 = T(tab, Av1Tables.SubTxSizeMap, sub1);
                            if (sub2 == 0)
                            {
                                SetInterTx(st, fm, mi, tab, miRow, miCol, ry1, rx1, sub1, 0);
                                TxfmPartitionUpdate(st, tab, aboveRow, aw, left, miRow, miCol, ry1, rx1, 0, sub1);
                                lastTx = 0;
                                continue;
                            }
                            int sh2 = T(tab, Av1Tables.TxSizeHighUnit, sub2), sw2 = T(tab, Av1Tables.TxSizeWideUnit, sub2);
                            for (int y2 = 0; y2 < sh1; y2 += sh2)
                                for (int x2 = 0; x2 < sw1; x2 += sw2)
                                {
                                    // depth 2 = MAX_VARTX_DEPTH: no more splits
                                    int ry2 = ry1 + y2, rx2 = rx1 + x2;
                                    if (ry2 >= maxBH || rx2 >= maxBW) continue;
                                    SetInterTx(st, fm, mi, tab, miRow, miCol, ry2, rx2, sub2, sub2);
                                    TxfmPartitionUpdate(st, tab, aboveRow, aw, left, miRow, miCol, ry2, rx2, sub2, sub2);
                                    lastTx = sub2;
                                }
                        }
                }
            return lastTx;
        }
        // read_tx_size (inter: TX_MODE_SELECT only when not skipped, which went to var-tx above) + set_txfm_ctxs
        int txSize;
        int maxRect = T(tab, Av1Tables.MaxTxsizeRectLookup, bsize);
        if (lossless) txSize = 0;
        else if (bsize > Block4x4)
        {
            int largest = T(tab, Av1Tables.TxModeToBiggestTxSize, txMode);
            txSize = T(tab, Av1Tables.TxsizeSqrMap, maxRect) <= largest ? maxRect : largest;
        }
        else txSize = maxRect;
        // memset(mbmi->inter_tx_size, tx_size): every 4x4 of the block (inside the frame)
        int miRows = st[fm + Av1FrameMeta.MiRows], miCols = st[fm + Av1FrameMeta.MiCols];
        for (int y = 0; y < h4 && miRow + y < miRows; y++)
            for (int x = 0; x < w4 && miCol + x < miCols; x++) mi[MiAt(st, fm, miRow + y, miCol + x) + Av1Mi.InterTxSize] = txSize;
        int bw = skip != 0 ? w4 * 4 : T(tab, Av1Tables.TxSizeWide, txSize);
        int bh = skip != 0 ? h4 * 4 : T(tab, Av1Tables.TxSizeHigh, txSize);
        for (int k = 0; k < w4; k++) st[aboveRow + Av1Above.Txfm * aw + miCol + k] = bw;
        for (int k = 0; k < h4; k++) st[left + Av1Left.Txfm + ((miRow + k) & 31)] = bh;
        return txSize;
    }


    /// <summary>
    /// decode_token_recon_block's inter branch (not skipped): 64x64 units, planes, and in each the transform blocks of
    /// decode_reconstruct_tx (luma down its var-tx tree to inter_tx_size, chroma at its largest size), each read by
    /// DecodeTxBlock in libaom's order. The recursion is an explicit stack (LTxWalk: tx, row, col, rowEnd, colEnd, next).
    /// </summary>
    private static void DecodeInterCoeffs(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> coef, ArrayView<int> txr, ArrayView<int> loc,
        int ts, int aboveRow, int aw, int left, int miRow, int miCol, int here, int bsize, bool chromaRef, bool lossless,
        int reduced, int segQ, int frameSegQ, int bitDepth, int toRight, int toBottom,
        bool inter, int txSizeIntra, int skip, int yMode, int uvMode, int filterIntra)
    {
        // intra blocks walk the same way with one fixed transform size a plane (no split): decode_token_recon_block's intra
        // loop is this one, and one DecodeTxBlock call site keeps the shader small (compilers inline every call)
        int numPlanes = st[fm + Av1FrameMeta.NumPlanes];
        int ssxC = st[fm + Av1FrameMeta.SsX], ssyC = st[fm + Av1FrameMeta.SsY];
        int maxBW = (T(tab, Av1Tables.BlockSizeWide, bsize) + (toRight < 0 ? toRight >> 3 : 0)) >> 2;
        int maxBH = (T(tab, Av1Tables.BlockSizeHigh, bsize) + (toBottom < 0 ? toBottom >> 3 : 0)) >> 2;
        int muW = maxBW < 16 ? maxBW : 16, muH = maxBH < 16 ? maxBH : 16;
        for (int row = 0; row < maxBH; row += muH)
            for (int col = 0; col < maxBW; col += muW)
                for (int plane = 0; plane < numPlanes; ++plane)
                {
                    if (plane != 0 && !chromaRef) break;
                    int psx = plane > 0 ? ssxC : 0, psy = plane > 0 ? ssyC : 0;
                    int pbs = PlaneBsize(tab, bsize, plane, ssxC, ssyC);
                    int maxRect = T(tab, Av1Tables.MaxTxsizeRectLookup, pbs);
                    int maxTx = lossless ? 0 : (plane == 0 ? (inter ? maxRect : txSizeIntra) : AdjustedTxSize(maxRect));
                    int stepH = T(tab, Av1Tables.TxSizeHighUnit, maxTx), stepW = T(tab, Av1Tables.TxSizeWideUnit, maxTx);
                    int rowsEnd = muH + row < maxBH ? muH + row : maxBH, colsEnd = muW + col < maxBW ? muW + col : maxBW;
                    int unitH = (rowsEnd + (1 << psy) - 1) >> psy, unitW = (colsEnd + (1 << psx) - 1) >> psx;
                    int pRow = plane > 0 ? (miRow >> psy) : miRow, pCol = plane > 0 ? (miCol >> psx) : miCol;
                    int pbw = (T(tab, Av1Tables.BlockSizeWide, pbs) + (toRight < 0 ? toRight >> (3 + psx) : 0)) >> 2;
                    int pbh = (T(tab, Av1Tables.BlockSizeHigh, pbs) + (toBottom < 0 ? toBottom >> (3 + psy) : 0)) >> 2;
                    for (int br = row >> psy; br < unitH; br += stepH)
                        for (int bc = col >> psx; bc < unitW; bc += stepW)
                        {
                            int sp = 0;
                            int f = LTxWalk;
                            loc[f] = maxTx; loc[f + 1] = br; loc[f + 2] = bc; loc[f + 5] = -1;
                            while (sp >= 0)
                            {
                                f = LTxWalk + sp * TxWalkInts;
                                int tx = loc[f], r0 = loc[f + 1], c0 = loc[f + 2];
                                if (loc[f + 5] < 0)
                                {
                                    if (r0 >= pbh || c0 >= pbw) { sp--; continue; }
                                    int planeTx = plane != 0 || !inter ? maxTx : mi[MiAt(st, fm, miRow + r0, miCol + c0) + Av1Mi.InterTxSize];
                                    if (tx == planeTx || plane != 0)
                                    {
                                        DecodeTxBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left,
                                            miRow, miCol, here, plane, pRow, pCol, r0, c0, tx, pbs, pbw, pbh, skip, lossless, reduced,
                                            yMode, uvMode, filterIntra, segQ, frameSegQ, bitDepth, toRight, toBottom, inter);
                                        if (st[fm + Av1FrameMeta.Error] != 0) return;
                                        sp--;
                                        continue;
                                    }
                                    int subTx = T(tab, Av1Tables.SubTxSizeMap, tx);
                                    int re = T(tab, Av1Tables.TxSizeHighUnit, tx), ce = T(tab, Av1Tables.TxSizeWideUnit, tx);
                                    loc[f + 3] = re < pbh - r0 ? re : pbh - r0;
                                    loc[f + 4] = ce < pbw - c0 ? ce : pbw - c0;
                                    loc[f + 5] = 0;
                                }
                                {
                                    int subTx = T(tab, Av1Tables.SubTxSizeMap, tx);
                                    int sh = T(tab, Av1Tables.TxSizeHighUnit, subTx), sw = T(tab, Av1Tables.TxSizeWideUnit, subTx);
                                    int nCols = (loc[f + 4] + sw - 1) / sw;
                                    int idx = loc[f + 5];
                                    int rr = (idx / nCols) * sh, cc = (idx % nCols) * sw;
                                    if (rr >= loc[f + 3]) { sp--; continue; }
                                    loc[f + 5] = idx + 1;
                                    if (sp + 1 >= TxWalkDepth) { SetError(st, fm, Av1DecodeError.StackOverflow); return; }
                                    int ch = LTxWalk + (sp + 1) * TxWalkInts;
                                    loc[ch] = subTx; loc[ch + 1] = r0 + rr; loc[ch + 2] = c0 + cc; loc[ch + 5] = -1;
                                    sp++;
                                }
                            }
                        }
                }
    }

    /// <summary>
    /// read_intrabc_info's reference DV (1/8 pel, whole pixels): from the INTRA_FRAME MV stack at LMvRef (nearest, else
    /// near, after av1_find_best_ref_mvs' lower_mv_precision with allow_hp 0), else av1_find_ref_dv.
    /// </summary>
    private static int IntrabcDvRef(ArrayView<int> st, int fm, ArrayView<int> loc, int miRow, int tileRowStart)
    {
        int nearest = Av1Mv.Lower(loc[LMvRef + Av1MvRef.SCompList], false, false);
        int near = Av1Mv.Lower(loc[LMvRef + Av1MvRef.SCompList + 1], false, false);
        int dvRef = nearest == 0 ? near : nearest;
        if (dvRef == 0)
        {
            // av1_find_ref_dv: one superblock up, or (first superblock row of the tile) one superblock and 256 pixels left
            int mib = 1 << st[fm + Av1FrameMeta.MibSizeLog2];
            dvRef = miRow - mib < tileRowStart ? Av1Mv.Make(0, (-4 * mib - 256) * 8) : Av1Mv.Make(-4 * mib * 8, 0);
        }
        return Av1Mv.Make((Av1Mv.Row(dvRef) >> 3) * 8, (Av1Mv.Col(dvRef) >> 3) * 8);
    }

    /// <summary>The end (mi row) of the tile row starting at <paramref name="rowStart"/>.</summary>
    private static int TileRowEnd(ArrayView<int> st, int fm, int rowStart)
    {
        int n = st[fm + Av1FrameMeta.TileRows];
        for (int i = 0; i < n; i++)
            if (st[fm + Av1FrameMeta.MiRowStarts + i] == rowStart) return st[fm + Av1FrameMeta.MiRowStarts + i + 1];
        return st[fm + Av1FrameMeta.MiRows];
    }

    /// <summary>The end (mi col) of the tile column starting at <paramref name="colStart"/>.</summary>
    private static int TileColEnd(ArrayView<int> st, int fm, int colStart)
    {
        int n = st[fm + Av1FrameMeta.TileCols];
        for (int i = 0; i < n; i++)
            if (st[fm + Av1FrameMeta.MiColStarts + i] == colStart) return st[fm + Av1FrameMeta.MiColStarts + i + 1];
        return st[fm + Av1FrameMeta.MiCols];
    }

    /// <summary>
    /// av1_copy_frame_mvs (inter frames) / intra_copy_frame_mvs (intra frames): the block's motion vector per 8x8 of this
    /// frame's MV field, for later frames' motion field projection.
    /// </summary>
    private static void CopyFrameMvs(ArrayView<int> st, int fm, int miRow, int miCol, int xMis, int yMis,
        bool intraFrame, int rf0, int rf1, int mv0, int mv1)
    {
        if (st[fm + Av1FrameMeta.SeqEnableRefFrameMvs] == 0) return;
        int stride = (st[fm + Av1FrameMeta.MiCols] + 1) >> 1;
        int at = st[fm + Av1FrameMeta.MvsAt] + ((miRow >> 1) * stride + (miCol >> 1)) * 2;
        int xm = (xMis + 1) >> 1, ym = (yMis + 1) >> 1;
        int refFrame = -1, mv = 0;
        if (!intraFrame)
            for (int idx = 0; idx < 2; ++idx)
            {
                int rf = idx == 0 ? rf0 : rf1;
                if (rf <= 0) continue;
                if (st[fm + Av1FrameMeta.RefFrameSide + rf] != 0) continue;
                int m = idx == 0 ? mv0 : mv1;
                int r = Av1Mv.Row(m), c = Av1Mv.Col(m);
                const int Limit = (1 << 12) - 1;   // REFMVS_LIMIT
                if ((r < 0 ? -r : r) > Limit || (c < 0 ? -c : c) > Limit) continue;
                refFrame = rf;
                mv = m;
            }
        for (int h = 0; h < ym; h++)
            for (int w = 0; w < xm; w++)
            {
                st[at + (h * stride + w) * 2] = intraFrame ? 0 : mv;
                st[at + (h * stride + w) * 2 + 1] = refFrame;
            }
    }
}

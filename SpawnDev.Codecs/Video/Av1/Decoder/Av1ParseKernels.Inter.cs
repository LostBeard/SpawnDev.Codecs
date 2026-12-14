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

    private static bool IsInter(ArrayView<int> mi, int m) => mi[m + Av1Mi.RefFrame] > 0;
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
        if (joint == 2 || joint == 3) dr = ReadMvComponent(ref r, d, ctx, cx, upd, 0, precision > 0, precision > 1);   // MV_JOINT_HZVNZ / HNZVNZ
        if (joint == 1 || joint == 3) dc = ReadMvComponent(ref r, d, ctx, cx, upd, 1, precision > 0, precision > 1);   // MV_JOINT_HNZVZ / HNZVNZ
        return Av1Mv.Make(Av1Mv.Row(refMv) + dr, Av1Mv.Col(refMv) + dc);
    }

    /// <summary>av1_get_pred_context_switchable_interp.</summary>
    private static int InterpCtx(ArrayView<int> mi, int a, int l, int rf0, int rf1, int dir)
    {
        int ctx = (rf1 > 0 ? 8 : 0) + (dir & 1) * 4;   // INTER_FILTER_COMP_OFFSET 8, INTER_FILTER_DIR_OFFSET 4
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

    /// <summary>av1_findSamples: the number of warped-motion samples (at most LEAST_SQUARES_SAMPLES_MAX 8).</summary>
    public static int FindSamplesCount(ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> tab, int miRow, int miCol,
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
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { if (++np >= 8) return 8; }
            }
            else
            {
                int lim = w4 < miCols - miCol ? w4 : miCols - miCol;
                for (int i = 0; i < lim; i += sbw)
                {
                    m = MiAt(st, fm, miRow - 1, miCol + i);
                    sbw = T(tab, Av1Tables.MiSizeWide, mi[m + Av1Mi.BSize] - 1);
                    if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { if (++np >= 8) return 8; }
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
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { np++; if (np >= 8) return 8; }
            }
            else
            {
                int lim = h4 < miRows - miRow ? h4 : miRows - miRow;
                for (int i = 0; i < lim; i += sbh)
                {
                    m = MiAt(st, fm, miRow + i, miCol - 1);
                    sbh = T(tab, Av1Tables.MiSizeHigh, mi[m + Av1Mi.BSize] - 1);
                    if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { if (++np >= 8) return 8; }
                }
            }
        }
        if (doTl && left && up)
        {
            int m = MiAt(st, fm, miRow - 1, miCol - 1);
            if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { if (++np >= 8) return 8; }
        }
        if (doTr)
        {
            var b = new Av1MvRef.Block { MiRow = miRow, MiCol = miCol, W4 = w4, H4 = h4, Partition = partition };
            int bs = w4 > h4 ? w4 : h4;
            if (Av1MvRef.HasTopRightPublic(st, ref b, bs)
                && !(miRow - 1 < tileRowStart || miCol + w4 < tileColStart || miRow - 1 >= tileRowEnd || miCol + w4 >= tileColEnd))
            {
                int m = MiAt(st, fm, miRow - 1, miCol + w4);
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { if (++np >= 8) return 8; }
            }
        }
        return np;
    }

    /// <summary>av1_is_wedge_used: av1_wedge_params_lookup[bsize].wedge_types &gt; 0 (Av1Tables.WedgeTypes, from libaom).</summary>
    private static bool WedgeUsed(ArrayView<int> tab, int bsize) => T(tab, Av1Tables.WedgeTypes, bsize) > 0;
}

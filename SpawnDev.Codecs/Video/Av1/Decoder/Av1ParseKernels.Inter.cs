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

    private static bool SegFeature<TTools>(ArrayView<int> st, int fm, int segment, int feature) where TTools : struct, IAv1ParseTools
        => default(TTools).Rare && st[fm + Av1FrameMeta.SegEnabled] != 0 && ((st[fm + Av1FrameMeta.SegFeatureMask + segment] >> feature) & 1) != 0;

    private const int SegLvlRefFrame = 5, SegLvlSkip = 6, SegLvlGlobalMv = 7;

    /// <summary>av1_get_intra_inter_context.</summary>
    internal static int IntraInterCtx(ArrayView<int> mi, int a, int l)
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
    internal static int ReferenceModeCtx(ArrayView<int> mi, int a, int l)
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
    internal static int CompRefTypeCtx(ArrayView<int> mi, int a, int l)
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
    internal static int CountCtx(int x, int y) => x == y ? 1 : (x < y ? 0 : 2);

    internal static int AddOne(ArrayView<int> cnt, int at, ArrayView<int> mi, int m)
    {
        if (m < 0 || !IsInter(mi, m)) return 0;
        cnt[at + mi[m + Av1Mi.RefFrame]]++;
        if (HasSecondRef(mi, m)) cnt[at + mi[m + Av1Mi.RefFrame1]]++;
        return 0;
    }

    /// <summary>read_ref_frames: ref_frame[0] | ref_frame[1] (NONE -1) packed as rf0 | (rf1 + 1) << 8.</summary>
    private static int ReadRefFrames<TTools>(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> tab, ArrayView<int> st, int fm, ArrayView<int> mi, int a, int l, int segment, int bsize, bool skipMode, ArrayView<int> cnt, int cntAt)
        where TTools : struct, IAv1ParseTools
    {
        if (skipMode) return (st[fm + Av1FrameMeta.SkipModeRef0]) | ((st[fm + Av1FrameMeta.SkipModeRef1] + 1) << 8);
        if (SegFeature<TTools>(st, fm, segment, SegLvlRefFrame))
            return st[fm + Av1FrameMeta.SegFeatureData + segment * 8 + SegLvlRefFrame] | (0 << 8);
        if (SegFeature<TTools>(st, fm, segment, SegLvlSkip) || SegFeature<TTools>(st, fm, segment, SegLvlGlobalMv))
            return LastFrame | (0 << 8);
        // av1_collect_neighbors_ref_counts
        for (int i = 0; i < 8; i++) cnt[cntAt + i] = 0;
        AddOne(cnt, cntAt, mi, a);
        AddOne(cnt, cntAt, mi, l);
        int c1 = cnt[cntAt + 1], c2 = cnt[cntAt + 2], c3 = cnt[cntAt + 3], c4 = cnt[cntAt + 4];
        int c5 = cnt[cntAt + 5], c6 = cnt[cntAt + 6], c7 = cnt[cntAt + 7];
        int bw = T(tab, Av1Tables.BlockSizeWide, bsize), bh = T(tab, Av1Tables.BlockSizeHigh, bsize);
        bool compAllowed = (bw < bh ? bw : bh) >= 8 && st[fm + Av1FrameMeta.ReferenceMode] == 2;   // REFERENCE_MODE_SELECT
        // The decision tree of read_ref_frames walked node by node through ONE ReadBool call site (shader compilers inline
        // every call): 0 comp_inter; 1 comp_ref_type; 2..4 uni_comp_ref p0..p2; 5..7 comp_ref p0..p2; 8, 9 comp_bwdref p0,
        // p1; 10..15 single_ref p1, p2, p6, p3, p5, p4.
        int node = compAllowed ? 0 : 10;
        int rf0 = 0, rf1 = -1;
        while (node >= 0)
        {
            int cdf;
            if (node == 0) cdf = Av1ContextLayout.CompInterCdf + ReferenceModeCtx(mi, a, l) * 3;
            else if (node == 1) cdf = Av1ContextLayout.CompRefTypeCdf + CompRefTypeCtx(mi, a, l) * 3;
            else
            {
                // the context from two neighbour reference counts (av1_get_pred_context_* = CountCtx)
                int ca, cb, table, mul, pos;
                if (node == 2) { ca = c1 + c2 + c3 + c4; cb = c5 + c6 + c7; table = Av1ContextLayout.UniCompRefCdf; mul = 3; pos = 0; }
                else if (node == 3) { ca = c2; cb = c3 + c4; table = Av1ContextLayout.UniCompRefCdf; mul = 3; pos = 1; }
                else if (node == 4) { ca = c3; cb = c4; table = Av1ContextLayout.UniCompRefCdf; mul = 3; pos = 2; }
                else if (node == 5) { ca = c1 + c2; cb = c3 + c4; table = Av1ContextLayout.CompRefCdf; mul = 3; pos = 0; }
                else if (node == 6) { ca = c1; cb = c2; table = Av1ContextLayout.CompRefCdf; mul = 3; pos = 1; }
                else if (node == 7) { ca = c3; cb = c4; table = Av1ContextLayout.CompRefCdf; mul = 3; pos = 2; }
                else if (node == 8) { ca = c5 + c6; cb = c7; table = Av1ContextLayout.CompBwdrefCdf; mul = 2; pos = 0; }
                else if (node == 9) { ca = c5; cb = c6; table = Av1ContextLayout.CompBwdrefCdf; mul = 2; pos = 1; }
                else if (node == 10) { ca = c1 + c2 + c3 + c4; cb = c5 + c6 + c7; table = Av1ContextLayout.SingleRefCdf; mul = 6; pos = 0; }
                else if (node == 11) { ca = c5 + c6; cb = c7; table = Av1ContextLayout.SingleRefCdf; mul = 6; pos = 1; }
                else if (node == 12) { ca = c5; cb = c6; table = Av1ContextLayout.SingleRefCdf; mul = 6; pos = 5; }
                else if (node == 13) { ca = c1 + c2; cb = c3 + c4; table = Av1ContextLayout.SingleRefCdf; mul = 6; pos = 2; }
                else if (node == 14) { ca = c3; cb = c4; table = Av1ContextLayout.SingleRefCdf; mul = 6; pos = 4; }
                else { ca = c1; cb = c2; table = Av1ContextLayout.SingleRefCdf; mul = 6; pos = 3; }
                cdf = table + (CountCtx(ca, cb) * mul + pos) * 3;
            }
            int bit = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + cdf, upd);
            int next = -1;
            if (node == 0) next = bit != 0 ? 1 : 10;
            else if (node == 1) next = bit != 0 ? 5 : 2;                                   // BIDIR / UNIDIR
            else if (node == 2) { if (bit != 0) { rf0 = BwdrefFrame; rf1 = AltrefFrame; } else next = 3; }
            else if (node == 3) { if (bit == 0) { rf0 = LastFrame; rf1 = Last2Frame; } else next = 4; }
            else if (node == 4) { rf0 = LastFrame; rf1 = bit != 0 ? GoldenFrame : Last3Frame; }
            else if (node == 5) next = bit != 0 ? 7 : 6;
            else if (node == 6) { rf0 = bit != 0 ? Last2Frame : LastFrame; next = 8; }
            else if (node == 7) { rf0 = bit != 0 ? GoldenFrame : Last3Frame; next = 8; }
            else if (node == 8) { if (bit != 0) rf1 = AltrefFrame; else next = 9; }
            else if (node == 9) rf1 = bit != 0 ? Altref2Frame : BwdrefFrame;
            else if (node == 10) next = bit != 0 ? 11 : 13;
            else if (node == 11) { if (bit != 0) rf0 = AltrefFrame; else next = 12; }
            else if (node == 12) rf0 = bit != 0 ? Altref2Frame : BwdrefFrame;
            else if (node == 13) next = bit != 0 ? 14 : 15;
            else if (node == 14) rf0 = bit != 0 ? GoldenFrame : Last3Frame;
            else rf0 = bit != 0 ? Last2Frame : LastFrame;
            node = next;
        }
        return rf0 | ((rf1 + 1) << 8);
    }

    /// <summary>
    /// read_mv: ref + the coded difference (precision: 0 none, 1 low, 2 high). read_mv and read_mv_component walked through ONE
    /// read site (shader compilers inline every call): 0 the joint; then per coded component (row, then column) 1 sign, 2 class,
    /// 3 the class0 bit or the integer bits (class of them), 4 fraction, 5 high precision bit.
    /// </summary>
    private static int ReadMv(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, int refMv, int precision)
    {
        int dr = 0, dc = 0, joint = 0, comp = 0, node = 0;
        int sign = 0, mvClass = 0, dd = 0, bit = 0, fr = 3, hp = 1;
        while (node >= 0)
        {
            int b = comp == 0 ? 0 : Av1ContextLayout.NmvcC1ClassesCdf - Av1ContextLayout.NmvcC0ClassesCdf;
            bool class0 = mvClass == 0;
            int cdf, nsyms = 2;
            if (node == 0) { cdf = Av1ContextLayout.NmvcJointsCdf; nsyms = 4; }
            else if (node == 1) cdf = b + Av1ContextLayout.NmvcC0SignCdf;
            else if (node == 2) { cdf = b + Av1ContextLayout.NmvcC0ClassesCdf; nsyms = 11; }
            else if (node == 3) cdf = b + (class0 ? Av1ContextLayout.NmvcC0Class0Cdf : Av1ContextLayout.NmvcC0BitsCdf + bit * 3);
            else if (node == 4) { cdf = b + (class0 ? Av1ContextLayout.NmvcC0Class0FpCdf + dd * 5 : Av1ContextLayout.NmvcC0FpCdf); nsyms = 4; }
            else cdf = b + (class0 ? Av1ContextLayout.NmvcC0Class0HpCdf : Av1ContextLayout.NmvcC0HpCdf);
            int v = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + cdf, nsyms, upd);
            bool componentDone = false;
            if (node == 0)
            {
                joint = v;                       // 0 none, 1 column, 2 row, 3 both
                comp = v >= 2 ? 0 : 1;
                node = v != 0 ? 1 : -1;
            }
            else if (node == 1) { sign = v; node = 2; }
            else if (node == 2) { mvClass = v; dd = 0; bit = 0; node = 3; }
            else if (node == 3)
            {
                dd |= v << bit;
                bit++;
                if (bit >= mvClass)
                {
                    node = 4;
                    componentDone = precision <= 0;
                }
            }
            else if (node == 4) { fr = v; node = 5; componentDone = precision <= 1; }
            else { hp = v; componentDone = true; }
            if (componentDone)
            {
                int mag = (mvClass == 0 ? 0 : 2 << (mvClass + 2)) + ((dd << 3) | (fr << 1) | hp) + 1;   // CLASS0_SIZE << (mv_class + 2)
                int diff = sign != 0 ? -mag : mag;
                if (comp == 0) dr = diff; else dc = diff;
                node = comp == 0 && joint == 3 ? 1 : -1;
                comp = 1; fr = 3; hp = 1;
            }
        }
        return Av1Mv.Make(Av1Mv.Row(refMv) + dr, Av1Mv.Col(refMv) + dc);
    }

    /// <summary>av1_get_pred_context_switchable_interp.</summary>
    internal static int InterpCtx(ArrayView<int> mi, int a, int l, int rf0, int rf1, int dir)
    {
        int ctx = (rf1 > 0 ? 4 : 0) + (dir & 1) * 8;   // INTER_FILTER_COMP_OFFSET 4, INTER_FILTER_DIR_OFFSET 8 (libaom filter.h)
        int leftType = 3, aboveType = 3;               // SWITCHABLE_FILTERS
        if (l >= 0 && (mi[l + Av1Mi.RefFrame] == rf0 || mi[l + Av1Mi.RefFrame1] == rf0))
            leftType = (mi[l + Av1Mi.InterpFilter] >> ((dir & 1) * 16)) & 0xFFFF;
        if (a >= 0 && (mi[a + Av1Mi.RefFrame] == rf0 || mi[a + Av1Mi.RefFrame1] == rf0))
            aboveType = (mi[a + Av1Mi.InterpFilter] >> ((dir & 1) * 16)) & 0xFFFF;
        return ctx + InterpTypes(leftType, aboveType);
    }

    /// <summary>The part of <see cref="InterpCtx"/> that the filters to the left and above make (3: none): the one they agree on, else 3.</summary>
    internal static int InterpTypes(int leftType, int aboveType)
        => leftType == aboveType | aboveType == 3 ? leftType : leftType == 3 ? aboveType : 3;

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
    private static void RecordSample(ArrayView<int> mi, ArrayView<int> tab, ArrayView<int> loc, int at, int m, int np,
        int rowOffset, int signR, int colOffset, int signC)
    {
        int bs = mi[m + Av1Mi.BSize] - 1;
        int bw = T(tab, Av1Tables.BlockSizeWide, bs), bh = T(tab, Av1Tables.BlockSizeHigh, bs);
        int x = colOffset * 4 + signC * bw / 2 - 1, y = rowOffset * 4 + signR * bh / 2 - 1;
        int mv = mi[m + Av1Mi.Mv0];
        loc[at + np * 2] = x * 8; loc[at + np * 2 + 1] = y * 8;
        loc[at + SampleInts / 2 + np * 2] = x * 8 + Av1Mv.Col(mv); loc[at + SampleInts / 2 + np * 2 + 1] = y * 8 + Av1Mv.Row(mv);
    }

    /// <summary>av1_findSamples: the warped-motion samples (at most LEAST_SQUARES_SAMPLES_MAX 8) into the <see cref="SampleInts"/> of loc from <paramref name="at"/> on, their count.</summary>
    public static int FindSamplesCount(ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> tab, ArrayView<int> loc, int at, int miRow, int miCol,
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
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, at, m, np, 0, -1, colOffset, 1); if (++np >= 8) return 8; }
            }
            else
            {
                int lim = w4 < miCols - miCol ? w4 : miCols - miCol;
                for (int i = 0; i < lim; i += sbw)
                {
                    m = MiAt(st, fm, miRow - 1, miCol + i);
                    sbw = T(tab, Av1Tables.MiSizeWide, mi[m + Av1Mi.BSize] - 1);
                    if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, at, m, np, 0, -1, i, 1); if (++np >= 8) return 8; }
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
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, at, m, np, rowOffset, 1, 0, -1); np++; if (np >= 8) return 8; }
            }
            else
            {
                int lim = h4 < miRows - miRow ? h4 : miRows - miRow;
                for (int i = 0; i < lim; i += sbh)
                {
                    m = MiAt(st, fm, miRow + i, miCol - 1);
                    sbh = T(tab, Av1Tables.MiSizeHigh, mi[m + Av1Mi.BSize] - 1);
                    if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, at, m, np, i, 1, 0, -1); if (++np >= 8) return 8; }
                }
            }
        }
        if (doTl && left && up)
        {
            int m = MiAt(st, fm, miRow - 1, miCol - 1);
            if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, at, m, np, 0, -1, 0, -1); if (++np >= 8) return 8; }
        }
        if (doTr)
        {
            var b = new Av1MvRef.Block { MiRow = miRow, MiCol = miCol, W4 = w4, H4 = h4, Partition = partition };
            int bs = w4 > h4 ? w4 : h4;
            if (Av1MvRef.HasTopRightPublic(st, ref b, bs)
                && !(miRow - 1 < tileRowStart || miCol + w4 < tileColStart || miRow - 1 >= tileRowEnd || miCol + w4 >= tileColEnd))
            {
                int m = MiAt(st, fm, miRow - 1, miCol + w4);
                if (mi[m + Av1Mi.RefFrame] == rf0 && mi[m + Av1Mi.RefFrame1] == -1) { RecordSample(mi, tab, loc, at, m, np, 0, -1, w4, 1); if (++np >= 8) return 8; }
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

    /// <summary>
    /// read_intra_segment_id / read_inter_segment_id (the inter form writes this frame's map; the intra map is set by the
    /// caller); preskip = the read before the skip flag; segPredicted = seg_id_predicted. One ReadIntraSegmentId and one
    /// PredictedSegmentId site, no early returns (shader compilers inline every call; the WGSL structurizer duplicates the
    /// code after each early exit).
    /// </summary>
    private static int ReadSegmentId(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> st, int fm, ArrayView<int> mi, int miRow, int miCol, int xMis, int yMis, bool up, bool leftAv,
        int aboveMi, int leftMi, bool interFrame, bool preskip, int skip, ref int segPredicted)
    {
        int segment = 0;
        if (st[fm + Av1FrameMeta.SegEnabled] != 0)
        {
            bool update = !interFrame || st[fm + Av1FrameMeta.SegUpdateMap] != 0;
            bool temporal = interFrame && st[fm + Av1FrameMeta.SegTemporalUpdate] != 0;
            // the inter preskip read codes nothing without segment_id_pre_skip (the id comes after skip); intra reads are
            // only called at the coded position
            bool active = !interFrame || !update || !preskip || st[fm + Av1FrameMeta.SegIdPreSkip] != 0;
            if (active)
            {
                bool predicted = !update;
                int skipArg = 0;
                if (!update)
                {
                    // copy_segment_id: the previous map's cells (zero without one), and the predicted id
                    int prev = st[fm + Av1FrameMeta.PrevSegMapAt], at = st[fm + Av1FrameMeta.SegMapAt], miCols = st[fm + Av1FrameMeta.MiCols];
                    for (int y = 0; y < yMis; y++)
                        for (int x = 0; x < xMis; x++)
                            st[at + (miRow + y) * miCols + miCol + x] = prev < 0 ? 0 : st[prev + (miRow + y) * miCols + miCol + x];
                }
                else if (!preskip && skip != 0)
                {
                    if (temporal) segPredicted = 0;
                    skipArg = 1;   // the spatial prediction
                }
                else if (temporal)
                {
                    int pctx = (aboveMi >= 0 ? mi[aboveMi + Av1Mi.SegPredicted] : 0) + (leftMi >= 0 ? mi[leftMi + Av1Mi.SegPredicted] : 0);
                    segPredicted = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SegPredCdf + pctx * 3, upd);
                    predicted = segPredicted != 0;
                }
                segment = predicted ? PredictedSegmentId(st, fm, miRow, miCol, xMis, yMis)
                    : ReadIntraSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, up, leftAv, interFrame ? skipArg : skip);
                if (interFrame && update) SetSegMap(st, fm, miRow, miCol, xMis, yMis, segment);
            }
        }
        return segment;
    }

    /// <summary>read_skip_mode.</summary>
    private static int ReadSkipMode<TTools>(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> tab, ArrayView<int> st, int fm, ArrayView<int> mi, int aboveMi, int leftMi, int segment, int bsize)
        where TTools : struct, IAv1ParseTools
    {
        if (st[fm + Av1FrameMeta.SkipModeFlag] == 0) return 0;
        if (SegFeature<TTools>(st, fm, segment, SegLvlSkip)) return 0;
        int bw = T(tab, Av1Tables.BlockSizeWide, bsize), bh = T(tab, Av1Tables.BlockSizeHigh, bsize);
        if ((bw < bh ? bw : bh) < 8) return 0;
        if (SegFeature<TTools>(st, fm, segment, SegLvlRefFrame) || SegFeature<TTools>(st, fm, segment, SegLvlGlobalMv)) return 0;
        int sctx = (aboveMi >= 0 ? mi[aboveMi + Av1Mi.SkipMode] : 0) + (leftMi >= 0 ? mi[leftMi + Av1Mi.SkipMode] : 0);
        return Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SkipModeCdfs + sctx * 3, upd);
    }

    /// <summary>read_is_inter_block.</summary>
    private static bool ReadIsInter<TTools>(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> st, int fm, ArrayView<int> mi, int aboveMi, int leftMi, int segment)
        where TTools : struct, IAv1ParseTools
    {
        if (SegFeature<TTools>(st, fm, segment, SegLvlRefFrame))
        {
            int frame = st[fm + Av1FrameMeta.SegFeatureData + segment * 8 + SegLvlRefFrame];
            if (frame < LastFrame) return false;
            return frame != 0;
        }
        if (SegFeature<TTools>(st, fm, segment, SegLvlGlobalMv)) return true;
        return Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.IntraInterCdf + IntraInterCtx(mi, aboveMi, leftMi) * 3, upd) != 0;
    }

    /// <summary>The block's inter mode info (read_inter_block_mode_info), returned packed in the out values.</summary>
    private static void ReadInterBlock<TTools>(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> tab, ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> loc, int aboveMi, int leftMi,
        int miRow, int miCol, int bsize, int partition, int segment, bool skipMode, bool up, bool leftAv,
        int tileRowStart, int tileColStart, int tileRowEnd, int tileColEnd, bool intrabc,
        out int rf0, out int rf1, out int mode, out int mv0, out int mv1, out int interp, out int motionMode,
        out int compType, out int compIdx, out int interIntra)
        where TTools : struct, IAv1ParseTools
    {
        interp = 0; motionMode = 0; compType = 0; compIdx = 1; interIntra = 0;
        int w4 = T(tab, Av1Tables.MiSizeWide, bsize), h4 = T(tab, Av1Tables.MiSizeHigh, bsize);
        // intrabc (read_intrabc_info) shares this one call site of the MV stack search: references INTRA_FRAME / NONE
        int refs = intrabc ? 0 : ReadRefFrames<TTools>(ref r, d, ctx, cx, upd, tab, st, fm, mi, aboveMi, leftMi, segment, bsize, skipMode, loc, LCnt);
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
        else if (SegFeature<TTools>(st, fm, segment, SegLvlSkip) || SegFeature<TTools>(st, fm, segment, SegLvlGlobalMv)) mode = GlobalMvMode;
        else
        {
            int mctx = Av1MvRef.ModeContextAnalyzer(modeCtx, rf1);
            // read_inter_compound_mode (one 8-symbol read) / read_inter_mode (newmv, zeromv, refmv flags) through ONE read
            // site; loops have runtime trip counts and no 'break' (ILGPU fully unrolls small constant loops, and the WGSL
            // structurizer duplicates loop bodies at early exits; shader compilers inline every call)
            mode = -1;
            for (int node = 0; mode < 0; node++)
            {
                int cdf = isCompound ? Av1ContextLayout.InterCompoundModeCdf + mctx * 9
                    : node == 0 ? Av1ContextLayout.NewmvCdf + (mctx & 7) * 3
                    : node == 1 ? Av1ContextLayout.ZeromvCdf + ((mctx >> 3) & 1) * 3
                    : Av1ContextLayout.RefmvCdf + ((mctx >> 4) & 15) * 3;
                int sym = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + cdf, isCompound ? 8 : 2, upd);
                if (isCompound) mode = NearestNearestMv + sym;
                else if (node == 0) { if (sym == 0) mode = NewMvMode; }
                else if (node == 1) { if (sym == 0) mode = GlobalMvMode; }
                else mode = sym == 0 ? NearestMv : NearMv;
            }
            // read_drl_idx: NEWMV modes from index 0, have_nearmv_in_inter_mode from index 1
            bool newDrl = mode == NewMvMode || mode == NewNewMv;
            bool nearDrl = mode == NearMv || mode == NearNearMv || mode == NearNewMv || mode == NewNearMv;
            int drlStart = newDrl ? 0 : 1;
            int drlEnd = newDrl || nearDrl ? drlStart + 2 : drlStart;
            bool drlMore = true;
            for (int idx = drlStart; idx < drlEnd; ++idx)
                if (drlMore && count > idx + 1)
                {
                    int drl = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.DrlCdf + Av1MvRef.DrlCtx(loc, s, idx) * 3, upd);
                    refMvIdx = idx + drl - drlStart;
                    drlMore = drl != 0;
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
        // runtime bounds (no unrolling) and no 'continue'
        for (int k = read0 ? 0 : 1; k < (read1 ? 2 : 1); k++)
        {
            int v = ReadMv(ref r, d, ctx, mvCx, upd, k == 0 ? refMv0 : refMv1, precision);
            if (k == 0) mv0 = v; else mv1 = v;
        }
        if (intrabc)
        {
            mv0 = Av1Mv.Make((Av1Mv.Row(mv0) >> 3) * 8, (Av1Mv.Col(mv0) >> 3) * 8);   // DV: whole pixels
            return;
        }
        int bw = T(tab, Av1Tables.BlockSizeWide, bsize), bh = T(tab, Av1Tables.BlockSizeHigh, bsize);
        int minDim = bw < bh ? bw : bh;
        // Inter-intra (one reference) or the compound type (two): a block codes at most one of them, and a compound block codes
        // no motion mode, so both go here through ONE read site (shader compilers inline every call):
        // 0 interintra, 1 interintra_mode, 2 wedge_interintra, 3 its wedge_index; 4 comp_group_idx, 5 compound_idx,
        // 6 compound_type, 7 its wedge_index.
        interIntra = 0;
        compType = 0;   // COMPOUND_AVERAGE (libaom enum: COMPOUND_AVERAGE 0, COMPOUND_DISTWTD 1, COMPOUND_WEDGE 2, COMPOUND_DIFFWTD 3)
        int compGroupIdx = 0, compoundIdx = 1, wedgeIdx = 0;
        int sizeGroup = T(tab, Av1Tables.SizeGroupLookup, bsize);
        bool rare = default(TTools).Rare;
        bool wedgeUsed = WedgeUsed(tab, bsize), distWtd = rare && st[fm + Av1FrameMeta.EnableDistWtd] != 0;
        int tail = -1;
        if (rf1 > 0)
        {
            if (!skipMode) tail = rare && minDim >= 8 && st[fm + Av1FrameMeta.EnableMaskedCompound] != 0 ? 4 : (distWtd ? 5 : -1);
        }
        else if (st[fm + Av1FrameMeta.EnableInterintra] != 0 && !skipMode && bsize >= 3 && bsize <= 9
            && mode >= NearestMv && mode <= NewMvMode && rf0 > 0) tail = 0;
        while (tail >= 0)
        {
            int cdf, nsyms = 2;
            if (tail == 0) cdf = Av1ContextLayout.InterintraCdf + sizeGroup * 3;
            else if (tail == 1) { cdf = Av1ContextLayout.InterintraModeCdf + sizeGroup * 5; nsyms = 4; }
            else if (tail == 2) cdf = Av1ContextLayout.WedgeInterintraCdf + bsize * 3;
            else if (rare && tail == 4) cdf = Av1ContextLayout.CompGroupIdxCdf + CompGroupIdxCtx(mi, aboveMi, leftMi) * 3;
            else if (rare && tail == 5) cdf = Av1ContextLayout.CompoundIndexCdf + CompIndexCtx(st, fm, mi, aboveMi, leftMi, rf0, rf1) * 3;
            else if (rare && tail == 6) cdf = Av1ContextLayout.CompoundTypeCdf + bsize * 3;
            else { cdf = Av1ContextLayout.WedgeIdxCdf + bsize * 17; nsyms = 16; }
            int v = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + cdf, nsyms, upd);
            int next = -1;
            if (tail == 0) next = v != 0 ? 1 : -1;
            else if (tail == 1)
            {
                rf1 = 0;                          // INTRA_FRAME
                interIntra = v;
                next = wedgeUsed ? 2 : -1;
            }
            else if (tail == 2) { interIntra |= v << 4; next = v != 0 ? 3 : -1; }
            else if (tail == 3) interIntra |= v << 5;
            else if (rare && tail == 4)
            {
                compGroupIdx = v;
                if (v == 0) next = distWtd ? 5 : -1;
                else { compType = 3; next = wedgeUsed ? 6 : -1; }
            }
            else if (tail == 5) { compoundIdx = v; compType = v != 0 ? 0 : 1; }
            else if (tail == 6) { compType = 2 + v; next = v == 0 ? 7 : -1; }
            else wedgeIdx = v;
            tail = next;
        }
        if (rare && compGroupIdx != 0)
        {
            int literal = Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u);   // aom_read_literal(1): wedge_sign or mask_type
            compType |= compType == 2 ? (wedgeIdx << 4) | (literal << 8) : literal << 9;
        }
        compIdx = compoundIdx | (compGroupIdx << 1);

        // motion mode: what the block may use
        motionMode = 0;
        bool motionAllowedBsize = minDim >= 8;
        int numProjRef = 0;
        if (motionAllowedBsize && !skipMode && rf1 <= 0)
            numProjRef = FindSamplesCount(st, fm, mi, tab, loc, LWarpPts, miRow, miCol, w4, h4, rf0, up, leftAv, tileColEnd, tileRowStart, tileColStart, tileRowEnd,
                st[fm + Av1FrameMeta.Sb128] != 0 ? 15 : 12, partition);
        bool overlappable = motionAllowedBsize && HasOverlappableNeighbor(st, fm, mi, tab, miRow, miCol, w4, h4, up, leftAv);
        int allowed = 0;
        if (rf1 < 0 && st[fm + Av1FrameMeta.SwitchableMotionMode] != 0 && !skipMode && overlappable)
        {
            // motion_mode_allowed
            int gmType = st[fm + Av1FrameMeta.GmType + rf0];
            bool globalBlock = (mode == GlobalMvMode || mode == GlobalGlobalMv) && gmType > 1 && minDim >= 8;
            if ((forceInt || !globalBlock) && mode >= NearestMv)
                allowed = (numProjRef >= 1 && st[fm + Av1FrameMeta.AllowWarpedMotion] != 0 && !forceInt
                           && st[fm + Av1FrameMeta.RefScaled + rf0] == 0) ? 2 : 1;
        }
        // motion mode (the use_obmc flag or the 3-symbol motion_mode), then read_mb_interp_filter, through ONE read site:
        // 0 motion mode, 1 and 2 the filters of the two directions
        int frameFilter = st[fm + Av1FrameMeta.InterpFilterFrame];
        bool nontransGlobal = (mode == GlobalMvMode || mode == GlobalGlobalMv) && (w4 < h4 ? w4 : h4) >= 2
            && st[fm + Av1FrameMeta.GmType + rf0] != 1 && (rf1 <= 0 || st[fm + Av1FrameMeta.GmType + rf1] != 1);
        bool filterCoded = frameFilter == 4 && !skipMode && !nontransGlobal;   // and not a warped block
        bool dual = rare && st[fm + Av1FrameMeta.EnableDualFilter] != 0;
        int f0 = frameFilter == 4 ? 0 : frameFilter, f1 = f0;
        int step = allowed != 0 ? 0 : (filterCoded ? 1 : 3);
        while (step < 3)
        {
            int cdf = step != 0 ? Av1ContextLayout.SwitchableInterpCdf + InterpCtx(mi, aboveMi, leftMi, rf0, rf1, step - 1) * 4
                : allowed == 1 ? Av1ContextLayout.ObmcCdf + bsize * 3 : Av1ContextLayout.MotionModeCdf + bsize * 4;
            int v = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + cdf, step != 0 ? 3 : allowed + 1, upd);
            if (step == 0) { motionMode = v; step = filterCoded && v != 2 ? 1 : 3; }
            else if (step == 1) { f0 = v; f1 = v; step = dual ? 2 : 3; }
            else { f1 = v; step = 3; }
        }
        interp = f0 | (f1 << 16);   // y_filter = ref0_filter[0], x_filter = ref0_filter[1]
        if (motionMode == 2)
        {
            // WARPED_CAUSAL: the block's local warp model (av1_selectSamples, av1_find_projection), kept by its origin cell
            int np = numProjRef;
            if (np > 1) np = Av1Warp.SelectSamples(loc, LWarpPts, LWarpInref, np, Av1Mv.Row(mv0), Av1Mv.Col(mv0), bw, bh);
            Av1Warp.FindProjection(tab, loc, LWarpPts, LWarpInref, np, bw, bh, Av1Mv.Row(mv0), Av1Mv.Col(mv0), miRow, miCol, st,
                st[fm + Av1FrameMeta.WarpAt] + (miRow * st[fm + Av1FrameMeta.MiCols] + miCol) * Av1Warp.WarpInts);
        }
    }

    /// <summary>get_comp_group_idx_context.</summary>
    internal static int CompGroupIdxCtx(ArrayView<int> mi, int a, int l)
    {
        int ac = 0, lc = 0;
        if (a >= 0) { if (HasSecondRef(mi, a)) ac = mi[a + Av1Mi.CompIdx] >> 1; else if (mi[a + Av1Mi.RefFrame] == AltrefFrame) ac = 3; }
        if (l >= 0) { if (HasSecondRef(mi, l)) lc = mi[l + Av1Mi.CompIdx] >> 1; else if (mi[l + Av1Mi.RefFrame] == AltrefFrame) lc = 3; }
        return ac + lc < 5 ? ac + lc : 5;
    }

    /// <summary>get_comp_index_context.</summary>
    internal static int CompIndexCtx(ArrayView<int> st, int fm, ArrayView<int> mi, int a, int l, int rf0, int rf1)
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
    internal static int TxfmPartitionCtx(ArrayView<int> tab, int aboveCtx, int leftCtx, int bsize, int tx)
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
                // no 'break' / 'continue' / 'return' in these loops: the WGSL structurizer duplicates loop bodies (and so the
                // whole coefficient reader) at each early exit; an error ends the walks through the loop conditions
                for (int plane = 0; plane < (chromaRef ? numPlanes : 1) && st[fm + Av1FrameMeta.Error] == 0; ++plane)
                {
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
                            int sp = st[fm + Av1FrameMeta.Error] == 0 ? 0 : -1;   // an error ends the walks
                            int f = LTxWalk;
                            loc[f] = maxTx; loc[f + 1] = br; loc[f + 2] = bc; loc[f + 5] = -1;
                            while (sp >= 0)
                            {
                                f = LTxWalk + sp * TxWalkInts;
                                int tx = loc[f], r0 = loc[f + 1], c0 = loc[f + 2];
                                int next = sp - 1;   // by default the node is done
                                bool expand = false;
                                if (loc[f + 5] < 0)
                                {
                                    if (r0 < pbh && c0 < pbw)
                                    {
                                        int planeTx = plane != 0 || !inter ? maxTx : mi[MiAt(st, fm, miRow + r0, miCol + c0) + Av1Mi.InterTxSize];
                                        if (tx == planeTx || plane != 0)
                                        {
                                            DecodeTxBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left,
                                                miRow, miCol, here, plane, pRow, pCol, r0, c0, tx, pbs, pbw, pbh, skip, lossless, reduced,
                                                yMode, uvMode, filterIntra, segQ, frameSegQ, bitDepth, toRight, toBottom, inter);
                                            if (st[fm + Av1FrameMeta.Error] != 0) next = -1;
                                        }
                                        else
                                        {
                                            int re = T(tab, Av1Tables.TxSizeHighUnit, tx), ce = T(tab, Av1Tables.TxSizeWideUnit, tx);
                                            loc[f + 3] = re < pbh - r0 ? re : pbh - r0;
                                            loc[f + 4] = ce < pbw - c0 ? ce : pbw - c0;
                                            loc[f + 5] = 0;
                                            expand = true;
                                        }
                                    }
                                }
                                else expand = true;
                                if (expand)
                                {
                                    int subTx = T(tab, Av1Tables.SubTxSizeMap, tx);
                                    int sh = T(tab, Av1Tables.TxSizeHighUnit, subTx), sw = T(tab, Av1Tables.TxSizeWideUnit, subTx);
                                    int nCols = (loc[f + 4] + sw - 1) / sw;
                                    int idx = loc[f + 5];
                                    int rr = (idx / nCols) * sh, cc = (idx % nCols) * sw;
                                    if (rr < loc[f + 3])
                                    {
                                        loc[f + 5] = idx + 1;
                                        if (sp + 1 >= TxWalkDepth)
                                        {
                                            SetError(st, fm, Av1DecodeError.StackOverflow);
                                            next = -1;
                                        }
                                        else
                                        {
                                            int ch = LTxWalk + (sp + 1) * TxWalkInts;
                                            loc[ch] = subTx; loc[ch + 1] = r0 + rr; loc[ch + 2] = c0 + cc; loc[ch + 5] = -1;
                                            next = sp + 1;
                                        }
                                    }
                                }
                                sp = next;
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

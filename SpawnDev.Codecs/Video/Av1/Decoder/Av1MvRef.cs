// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 reference motion vector stack, kernel-callable: port of libaom v3.15.3 av1/common/mvref_common.c (av1_find_mv_refs,
// setup_ref_mv_list, scan_row_mbmi / scan_col_mbmi / scan_blk_mbmi, add_ref_mv_candidate, has_top_right, check_sb_border,
// add_tpl_ref_mv, process_compound_ref_mv_candidate / process_single_ref_mv_candidate, av1_get_mv_projection,
// av1_find_best_ref_mvs), mvref_common.h (av1_set_ref_frame, av1_ref_frame_type, clamp_mv_ref, lower_mv_precision,
// av1_mode_context_analyzer, av1_drl_ctx, get_relative_dist) and mv.h (gm_get_motion_vector, integer_mv_precision).
// A motion vector is libaom's int_mv: row in the low 16 bits, column in the high 16 (as_int compares the same).

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1Mv
{
    public static int Row(int mv) => (short)(mv & 0xFFFF);
    public static int Col(int mv) => mv >> 16;
    public static int Make(int row, int col) => (row & 0xFFFF) | (col << 16);
    public const int Invalid = unchecked((int)0x80008000);

    /// <summary>lower_mv_precision.</summary>
    public static int Lower(int mv, bool allowHp, bool isInteger)
    {
        int r = Row(mv), c = Col(mv);
        if (isInteger)
        {
            r = IntegerPrec(r);
            c = IntegerPrec(c);
        }
        else if (!allowHp)
        {
            if ((r & 1) != 0) r += r > 0 ? -1 : 1;
            if ((c & 1) != 0) c += c > 0 ? -1 : 1;
        }
        return Make(r, c);
    }

    /// <summary>integer_mv_precision of one component (C's % truncates toward zero).</summary>
    private static int IntegerPrec(int v)
    {
        int mod = v % 8;
        if (mod != 0)
        {
            v -= mod;
            if ((mod < 0 ? -mod : mod) > 4) v += mod > 0 ? 8 : -8;
        }
        return v;
    }

    public static int RoundSigned(int v, int n) => v < 0 ? -((-v + (1 << (n - 1))) >> n) : (v + (1 << (n - 1))) >> n;
}

internal static class Av1MvRef
{
    // scratch layout (ints) at sAt: the stack (this / comp / weight), compound lists
    public const int SThis = 0, SComp = 8, SWeight = 16, SRefId = 24, SRefDiff = 28, SCompList = 32, Ints = 40;
    private const int MaxStack = 8, RefCatLevel = 640, MaxCandidates = 2;
    private const int GlobalMvOffset = 3, RefMvOffset = 4;
    private const int NewMv = 16, GlobalMv = 15, GlobalGlobalMv = 23;
    private const int Block8x8 = 3, Block64x64 = 12;

    // ref_frame_map[TOTAL_COMP_REFS][2] of mvref_common.h, flattened: rf0 | rf1 << 4
    private static int CompRefPair(int i)
        => i switch
        {
            0 => 1 | 5 << 4, 1 => 2 | 5 << 4, 2 => 3 | 5 << 4, 3 => 4 | 5 << 4,
            4 => 1 | 6 << 4, 5 => 2 | 6 << 4, 6 => 3 | 6 << 4, 7 => 4 | 6 << 4,
            8 => 1 | 7 << 4, 9 => 2 | 7 << 4, 10 => 3 | 7 << 4, 11 => 4 | 7 << 4,
            12 => 1 | 2 << 4, 13 => 1 | 3 << 4, 14 => 1 | 4 << 4, 15 => 5 | 7 << 4,
            16 => 2 | 3 << 4, 17 => 2 | 4 << 4, 18 => 3 | 4 << 4, 19 => 5 | 6 << 4,
            _ => 6 | 7 << 4,
        };

    /// <summary>av1_ref_frame_type: a single reference, or REF_FRAMES (8) + the compound pair's index.</summary>
    public static int RefFrameType(int rf0, int rf1)
    {
        if (rf1 <= 0) return rf0;
        // get_uni_comp_ref_idx over the unidirectional pairs (indices 12..20 of ref_frame_map)
        if (!(rf0 < 5 && rf1 >= 5))
            for (int i = 0; i < 9; i++)
            {
                int p = CompRefPair(12 + i);
                if ((p & 15) == rf0 && (p >> 4) == rf1) return 8 + 12 + i;
            }
        return 8 + (rf0 - 1) + (rf1 - 5) * 4;   // FWD_RF_OFFSET + BWD_RF_OFFSET * FWD_REFS
    }

    /// <summary>av1_set_ref_frame.</summary>
    public static void SetRefFrame(int type, out int rf0, out int rf1)
    {
        if (type >= 8) { int p = CompRefPair(type - 8); rf0 = p & 15; rf1 = p >> 4; }
        else { rf0 = type; rf1 = -1; }
    }

    /// <summary>get_relative_dist.</summary>
    public static int RelativeDist(ArrayView<int> st, int a, int b)
    {
        if (st[Av1FrameMeta.EnableOrderHint] == 0) return 0;
        int bits = st[Av1FrameMeta.OrderHintBits];
        int diff = a - b;
        int m = 1 << (bits - 1);
        return (diff & (m - 1)) - (diff & m);
    }

    /// <summary>gm_get_motion_vector of reference <paramref name="rf"/> for the block (bsize, mi_row, mi_col).</summary>
    public static int GlobalMotionMv(ArrayView<int> st, ArrayView<int> tab, int rf, int bsize, int miRow, int miCol)
    {
        int type = st[Av1FrameMeta.GmType + rf];
        bool allowHp = st[Av1FrameMeta.AllowHp] != 0, isInt = st[Av1FrameMeta.ForceIntegerMv] != 0;
        int g = Av1FrameMeta.GmParams + rf * 6;
        if (type == 0) return 0;   // IDENTITY
        if (type == 1)
        {
            // TRANSLATION (libaom keeps the spec's row / col swap)
            int mv = Av1Mv.Make(st[g] >> 13, st[g + 1] >> 13);
            return isInt ? Av1Mv.Lower(mv, allowHp, true) : mv;
        }
        int x = miCol * 4 + tab[Av1Tables.BlockSizeWide + bsize] / 2 - 1;
        int y = miRow * 4 + tab[Av1Tables.BlockSizeHigh + bsize] / 2 - 1;
        int xc = (st[g + 2] - (1 << 16)) * x + st[g + 3] * y + st[g];
        int yc = st[g + 4] * x + (st[g + 5] - (1 << 16)) * y + st[g + 1];
        int tx = allowHp ? Av1Mv.RoundSigned(xc, 13) : Av1Mv.RoundSigned(xc, 14) * 2;
        int ty = allowHp ? Av1Mv.RoundSigned(yc, 13) : Av1Mv.RoundSigned(yc, 14) * 2;
        int res = Av1Mv.Make(ty, tx);
        return isInt ? Av1Mv.Lower(res, allowHp, true) : res;
    }

    private static bool IsGlobalMvBlock(ArrayView<int> mi, int m, ArrayView<int> tab, int gmType)
    {
        int mode = mi[m + Av1Mi.YMode];
        int bs = mi[m + Av1Mi.BSize] - 1;
        int w = tab[Av1Tables.BlockSizeWide + bs], h = tab[Av1Tables.BlockSizeHigh + bs];
        return (mode == GlobalMv || mode == GlobalGlobalMv) && gmType > 1 && (w < h ? w : h) >= 8;
    }

    private static bool HaveNewMv(int mode) => mode == NewMv || mode == 24 || (mode >= 19 && mode <= 22);   // NEWMV, NEW_NEWMV, NEAREST_NEW / NEW_NEAREST / NEAR_NEW / NEW_NEAR

    /// <summary>The geometry of the block the stack is built for (MACROBLOCKD).</summary>
    public struct Block
    {
        public int MiRow, MiCol, W4, H4, Bsize, Partition;
        public int TileRowStart, TileRowEnd, TileColStart, TileColEnd;
        public bool Up, Left;
        public int Gm0, Gm1;   // gm_mv_candidates
    }

    private static int MiAt(ArrayView<int> st, int r, int c) => (r * st[Av1FrameMeta.MiStride] + c) * Av1Mi.Stride;

    /// <summary>add_ref_mv_candidate; counters in c: [0] refmv_count, [1] match, [2] newmv.</summary>
    private static void AddCandidate(ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, int m, int rf0, int rf1,
        ArrayView<int> s, int sAt, ref int refmvCount, ref int match, ref int newmv, ref Block b, int weight)
    {
        int c0 = mi[m + Av1Mi.RefFrame], c1 = mi[m + Av1Mi.RefFrame1];
        if (c0 <= 0 && mi[m + Av1Mi.IntraBc] == 0) return;   // !is_inter_block (an intrabc block is one, ref INTRA_FRAME)
        if (rf1 <= 0)
        {
            for (int r = 0; r < 2; ++r)
            {
                if ((r == 0 ? c0 : c1) != rf0) continue;
                int mv = IsGlobalMvBlock(mi, m, tab, st[Av1FrameMeta.GmType + rf0]) ? b.Gm0 : mi[m + (r == 0 ? Av1Mi.Mv0 : Av1Mi.Mv1)];
                int idx = 0;
                for (; idx < refmvCount; ++idx)
                    if (s[sAt + SThis + idx] == mv) { s[sAt + SWeight + idx] += weight; break; }
                if (idx == refmvCount && refmvCount < MaxStack)
                {
                    s[sAt + SThis + idx] = mv;
                    s[sAt + SWeight + idx] = weight;
                    ++refmvCount;
                }
                if (HaveNewMv(mi[m + Av1Mi.YMode])) ++newmv;
                ++match;
            }
        }
        else if (c0 == rf0 && c1 == rf1)
        {
            int mv0 = IsGlobalMvBlock(mi, m, tab, st[Av1FrameMeta.GmType + rf0]) ? b.Gm0 : mi[m + Av1Mi.Mv0];
            int mv1 = IsGlobalMvBlock(mi, m, tab, st[Av1FrameMeta.GmType + rf1]) ? b.Gm1 : mi[m + Av1Mi.Mv1];
            int idx = 0;
            for (; idx < refmvCount; ++idx)
                if (s[sAt + SThis + idx] == mv0 && s[sAt + SComp + idx] == mv1) { s[sAt + SWeight + idx] += weight; break; }
            if (idx == refmvCount && refmvCount < MaxStack)
            {
                s[sAt + SThis + idx] = mv0;
                s[sAt + SComp + idx] = mv1;
                s[sAt + SWeight + idx] = weight;
                ++refmvCount;
            }
            if (HaveNewMv(mi[m + Av1Mi.YMode])) ++newmv;
            ++match;
        }
    }

    private static void ScanRow(ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, ref Block b, int rf0, int rf1,
        int rowOffset, ArrayView<int> s, int sAt, ref int refmvCount, ref int match, ref int newmv, int maxRowOffset, ref int processedRows)
    {
        int miCols = st[Av1FrameMeta.MiCols];
        int endMi = b.W4 < miCols - b.MiCol ? b.W4 : miCols - b.MiCol;
        endMi = endMi < 16 ? endMi : 16;
        int colOffset = 0;
        int ar = rowOffset < 0 ? -rowOffset : rowOffset;
        if (ar > 1)
        {
            colOffset = 1;
            if ((b.MiCol & 1) != 0 && b.W4 < 2) --colOffset;
        }
        bool step16 = b.W4 >= 16;   // use_step_16: xd->width (4x4 units) >= 16
        for (int i = 0; i < endMi;)
        {
            int m = MiAt(st, b.MiRow + rowOffset, b.MiCol + colOffset + i);
            int cbs = mi[m + Av1Mi.BSize] - 1;
            int n4w = tab[Av1Tables.MiSizeWide + cbs];
            int len = b.W4 < n4w ? b.W4 : n4w;
            if (step16) len = len > 4 ? len : 4;
            else if (ar > 1) len = len > 2 ? len : 2;
            int weight = 2;
            if (b.W4 >= 2 && b.W4 <= n4w)
            {
                int inc = -maxRowOffset + rowOffset + 1;
                int ch = tab[Av1Tables.MiSizeHigh + cbs];
                inc = inc < ch ? inc : ch;
                weight = weight > inc ? weight : inc;
                processedRows = inc - rowOffset - 1;
            }
            AddCandidate(st, mi, tab, m, rf0, rf1, s, sAt, ref refmvCount, ref match, ref newmv, ref b, len * weight);
            i += len;
        }
    }

    private static void ScanCol(ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, ref Block b, int rf0, int rf1,
        int colOffset, ArrayView<int> s, int sAt, ref int refmvCount, ref int match, ref int newmv, int maxColOffset, ref int processedCols)
    {
        int miRows = st[Av1FrameMeta.MiRows];
        int endMi = b.H4 < miRows - b.MiRow ? b.H4 : miRows - b.MiRow;
        endMi = endMi < 16 ? endMi : 16;
        int rowOffset = 0;
        int ac = colOffset < 0 ? -colOffset : colOffset;
        if (ac > 1)
        {
            rowOffset = 1;
            if ((b.MiRow & 1) != 0 && b.H4 < 2) --rowOffset;
        }
        bool step16 = b.H4 >= 16;   // use_step_16: xd->height (4x4 units) >= 16
        for (int i = 0; i < endMi;)
        {
            int m = MiAt(st, b.MiRow + rowOffset + i, b.MiCol + colOffset);
            int cbs = mi[m + Av1Mi.BSize] - 1;
            int n4h = tab[Av1Tables.MiSizeHigh + cbs];
            int len = b.H4 < n4h ? b.H4 : n4h;
            if (step16) len = len > 4 ? len : 4;
            else if (ac > 1) len = len > 2 ? len : 2;
            int weight = 2;
            if (b.H4 >= 2 && b.H4 <= n4h)
            {
                int inc = -maxColOffset + colOffset + 1;
                int cw = tab[Av1Tables.MiSizeWide + cbs];
                inc = inc < cw ? inc : cw;
                weight = weight > inc ? weight : inc;
                processedCols = inc - colOffset - 1;
            }
            AddCandidate(st, mi, tab, m, rf0, rf1, s, sAt, ref refmvCount, ref match, ref newmv, ref b, len * weight);
            i += len;
        }
    }

    private static bool Inside(ref Block b, int row, int col)
        => !(b.MiRow + row < b.TileRowStart || b.MiCol + col < b.TileColStart || b.MiRow + row >= b.TileRowEnd || b.MiCol + col >= b.TileColEnd);

    private static void ScanBlk(ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, ref Block b, int rf0, int rf1,
        int rowOffset, int colOffset, ArrayView<int> s, int sAt, ref int refmvCount, ref int match, ref int newmv)
    {
        if (!Inside(ref b, rowOffset, colOffset)) return;
        int m = MiAt(st, b.MiRow + rowOffset, b.MiCol + colOffset);
        AddCandidate(st, mi, tab, m, rf0, rf1, s, sAt, ref refmvCount, ref match, ref newmv, ref b, 2 * 2);
    }

    /// <summary>has_top_right for av1_findSamples (same function).</summary>
    public static bool HasTopRightPublic(ArrayView<int> st, ref Block b, int bs) => HasTopRight(st, ref b, bs);

    /// <summary>has_top_right of mvref_common.c (the MV scan's, not the intra predictor's).</summary>
    private static bool HasTopRight(ArrayView<int> st, ref Block b, int bs)
    {
        int sbMi = st[Av1FrameMeta.Sb128] != 0 ? 32 : 16;
        int maskRow = b.MiRow & (sbMi - 1), maskCol = b.MiCol & (sbMi - 1);
        if (bs > 16) return false;
        bool hasTr = !((maskRow & bs) != 0 && (maskCol & bs) != 0);
        while (bs < sbMi)
        {
            if ((maskCol & bs) != 0)
            {
                if ((maskCol & (2 * bs)) != 0 && (maskRow & (2 * bs)) != 0) { hasTr = false; break; }
            }
            else break;
            bs <<= 1;
        }
        if (b.W4 < b.H4)
        {
            bool isLastVerticalRect = ((b.MiCol + b.W4) & (b.H4 - 1)) == 0;
            if (!isLastVerticalRect) hasTr = true;
        }
        if (b.W4 > b.H4)
        {
            bool isFirstHorizontalRect = (b.MiRow & (b.W4 - 1)) == 0;
            if (!isFirstHorizontalRect) hasTr = false;
        }
        if (b.Partition == 6 && b.W4 == b.H4 && (maskRow & bs) != 0) hasTr = false;   // PARTITION_VERT_A
        return hasTr;
    }

    private static bool CheckSbBorder(int miRow, int miCol, int rowOffset, int colOffset)
    {
        int row = miRow & 15, col = miCol & 15;
        return !(row + rowOffset < 0 || row + rowOffset >= 16 || col + colOffset < 0 || col + colOffset >= 16);
    }

    /// <summary>Row stride (8x8 units) of the projected motion field: libaom's mi_stride (mi_cols aligned to 32) >> 1.</summary>
    public static int TplStride(ArrayView<int> st) => ((st[Av1FrameMeta.MiCols] + 31) & ~31) >> 1;

    /// <summary>av1_get_mv_projection.</summary>
    public static int Projection(ArrayView<int> tab, int mv, int num, int den)
    {
        den = den < 31 ? den : 31;
        num = num > 0 ? (num < 31 ? num : 31) : (num > -31 ? num : -31);
        int dm = tab[Av1Tables.DivMult + den];
        int r = Av1Mv.RoundSigned(Av1Mv.Row(mv) * num * dm, 14);
        int c = Av1Mv.RoundSigned(Av1Mv.Col(mv) * num * dm, 14);
        const int ClampMax = (1 << 14) - 1, ClampMin = -(1 << 14) + 1;
        r = r < ClampMin ? ClampMin : (r > ClampMax ? ClampMax : r);
        c = c < ClampMin ? ClampMin : (c > ClampMax ? ClampMax : c);
        return Av1Mv.Make(r, c);
    }

    /// <summary>add_tpl_ref_mv; returns whether the projected position held a motion vector.</summary>
    private static bool AddTpl(ArrayView<int> st, ArrayView<int> tab, ref Block b, int refFrame, int blkRow, int blkCol,
        ArrayView<int> s, int sAt, ref int refmvCount, ref int modeContext)
    {
        int row = (b.MiRow & 1) != 0 ? blkRow : blkRow + 1;
        int col = (b.MiCol & 1) != 0 ? blkCol : blkCol + 1;
        if (!Inside(ref b, row, col)) return false;
        int tpl = st[Av1FrameMeta.TplAt] + (((b.MiRow + row) >> 1) * TplStride(st) + ((b.MiCol + col) >> 1)) * 2;
        int mfmv = st[tpl];
        if (mfmv == Av1Mv.Invalid) return false;
        int refOffset = st[tpl + 1];
        SetRefFrame(refFrame, out int rf0, out int rf1);
        int cur = st[Av1FrameMeta.CurOrderHint];
        bool allowHp = st[Av1FrameMeta.AllowHp] != 0, isInt = st[Av1FrameMeta.ForceIntegerMv] != 0;
        int off0 = RelativeDist(st, cur, st[Av1FrameMeta.RefOrderHint + rf0]);
        int mv0 = Av1Mv.Lower(Projection(tab, mfmv, off0, refOffset), allowHp, isInt);
        if (rf1 <= 0)
        {
            if (blkRow == 0 && blkCol == 0)
            {
                int dr = Av1Mv.Row(mv0) - Av1Mv.Row(b.Gm0), dc = Av1Mv.Col(mv0) - Av1Mv.Col(b.Gm0);
                if ((dr < 0 ? -dr : dr) >= 16 || (dc < 0 ? -dc : dc) >= 16) modeContext |= 1 << GlobalMvOffset;
            }
            int idx = 0;
            for (; idx < refmvCount; ++idx) if (s[sAt + SThis + idx] == mv0) break;
            if (idx < refmvCount) s[sAt + SWeight + idx] += 2;
            if (idx == refmvCount && refmvCount < MaxStack)
            {
                s[sAt + SThis + idx] = mv0;
                s[sAt + SWeight + idx] = 2;
                ++refmvCount;
            }
        }
        else
        {
            int off1 = RelativeDist(st, cur, st[Av1FrameMeta.RefOrderHint + rf1]);
            int mv1 = Av1Mv.Lower(Projection(tab, mfmv, off1, refOffset), allowHp, isInt);
            if (blkRow == 0 && blkCol == 0)
            {
                int d0r = Av1Mv.Row(mv0) - Av1Mv.Row(b.Gm0), d0c = Av1Mv.Col(mv0) - Av1Mv.Col(b.Gm0);
                int d1r = Av1Mv.Row(mv1) - Av1Mv.Row(b.Gm1), d1c = Av1Mv.Col(mv1) - Av1Mv.Col(b.Gm1);
                if ((d0r < 0 ? -d0r : d0r) >= 16 || (d0c < 0 ? -d0c : d0c) >= 16 || (d1r < 0 ? -d1r : d1r) >= 16 || (d1c < 0 ? -d1c : d1c) >= 16)
                    modeContext |= 1 << GlobalMvOffset;
            }
            int idx = 0;
            for (; idx < refmvCount; ++idx) if (s[sAt + SThis + idx] == mv0 && s[sAt + SComp + idx] == mv1) break;
            if (idx < refmvCount) s[sAt + SWeight + idx] += 2;
            if (idx == refmvCount && refmvCount < MaxStack)
            {
                s[sAt + SThis + idx] = mv0;
                s[sAt + SComp + idx] = mv1;
                s[sAt + SWeight + idx] = 2;
                ++refmvCount;
            }
        }
        return true;
    }

    private static int Negate(int mv) => Av1Mv.Make(-Av1Mv.Row(mv), -Av1Mv.Col(mv));

    private static void ProcessCompound(ArrayView<int> st, ArrayView<int> mi, int m, int rf0, int rf1, ArrayView<int> s, int sAt,
        ref int id0, ref int id1, ref int diff0, ref int diff1)
    {
        for (int r = 0; r < 2; ++r)
        {
            int can = mi[m + (r == 0 ? Av1Mi.RefFrame : Av1Mi.RefFrame1)];
            int cmv = mi[m + (r == 0 ? Av1Mi.Mv0 : Av1Mi.Mv1)];
            // cmp_idx 0
            if (can == rf0 && id0 < 2) { s[sAt + SRefId + id0] = cmv; ++id0; }
            else if (can > 0 && diff0 < 2)
            {
                s[sAt + SRefDiff + diff0] = st[Av1FrameMeta.RefSignBias + can] != st[Av1FrameMeta.RefSignBias + rf0] ? Negate(cmv) : cmv;
                ++diff0;
            }
            // cmp_idx 1
            if (can == rf1 && id1 < 2) { s[sAt + SRefId + 2 + id1] = cmv; ++id1; }
            else if (can > 0 && diff1 < 2)
            {
                s[sAt + SRefDiff + 2 + diff1] = st[Av1FrameMeta.RefSignBias + can] != st[Av1FrameMeta.RefSignBias + rf1] ? Negate(cmv) : cmv;
                ++diff1;
            }
        }
    }

    private static void ProcessSingle(ArrayView<int> st, ArrayView<int> mi, int m, int refFrame, ArrayView<int> s, int sAt, ref int refmvCount)
    {
        for (int r = 0; r < 2; ++r)
        {
            int can = mi[m + (r == 0 ? Av1Mi.RefFrame : Av1Mi.RefFrame1)];
            if (can <= 0) continue;
            int mv = mi[m + (r == 0 ? Av1Mi.Mv0 : Av1Mi.Mv1)];
            if (st[Av1FrameMeta.RefSignBias + can] != st[Av1FrameMeta.RefSignBias + refFrame]) mv = Negate(mv);
            int idx = 0;
            for (; idx < refmvCount; ++idx) if (s[sAt + SThis + idx] == mv) break;
            if (idx == refmvCount)
            {
                s[sAt + SThis + idx] = mv;
                s[sAt + SWeight + idx] = 2;
                ++refmvCount;
            }
        }
    }

    private static int ClampMvRef(int mv, ref Block b, ArrayView<int> st)
    {
        int miRows = st[Av1FrameMeta.MiRows], miCols = st[Av1FrameMeta.MiCols];
        int bw = b.W4 * 4, bh = b.H4 * 4;
        int toLeft = -(b.MiCol * 4 * 8), toRight = (miCols - b.W4 - b.MiCol) * 4 * 8;
        int toTop = -(b.MiRow * 4 * 8), toBottom = (miRows - b.H4 - b.MiRow) * 4 * 8;
        const int MvBorder = 16 << 3;
        int colMin = toLeft - bw * 8 - MvBorder, colMax = toRight + bw * 8 + MvBorder;
        int rowMin = toTop - bh * 8 - MvBorder, rowMax = toBottom + bh * 8 + MvBorder;
        int r = Av1Mv.Row(mv), c = Av1Mv.Col(mv);
        c = c < colMin ? colMin : (c > colMax ? colMax : c);
        r = r < rowMin ? rowMin : (r > rowMax ? rowMax : r);
        return Av1Mv.Make(r, c);
    }

    /// <summary>
    /// av1_find_mv_refs for the block's reference type: the stack in s (count returned), the mode context in
    /// <paramref name="modeContext"/>, and for a single reference the two-entry mv_ref_list at s[SCompList ..].
    /// </summary>
    public static int Find(ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, ref Block b, int refFrame,
        ArrayView<int> s, int sAt, out int modeContext)
    {
        SetRefFrame(refFrame, out int rf0, out int rf1);
        if (refFrame == 0) { b.Gm0 = 0; b.Gm1 = 0; }
        else
        {
            b.Gm0 = GlobalMotionMv(st, tab, rf0, b.Bsize, b.MiRow, b.MiCol);
            b.Gm1 = rf1 > 0 ? GlobalMotionMv(st, tab, rf1, b.Bsize, b.MiRow, b.MiCol) : 0;
        }
        for (int i = 0; i < Ints; i++) s[sAt + i] = 0;
        int bs = b.W4 > b.H4 ? b.W4 : b.H4;
        bool hasTr = HasTopRight(st, ref b, bs);
        int maxRowOffset = 0, maxColOffset = 0;
        int rowAdj = (b.H4 < 2 && (b.MiRow & 1) != 0) ? 1 : 0;
        int colAdj = (b.W4 < 2 && (b.MiCol & 1) != 0) ? 1 : 0;
        int processedRows = 0, processedCols = 0;
        modeContext = 0;
        int refmvCount = 0;
        if (b.Up)
        {
            maxRowOffset = -(3 << 1) + rowAdj;
            if (b.H4 < 2) maxRowOffset = -(2 << 1) + rowAdj;
            int lo = b.TileRowStart - b.MiRow, hi = b.TileRowEnd - b.MiRow - 1;
            maxRowOffset = maxRowOffset < lo ? lo : (maxRowOffset > hi ? hi : maxRowOffset);
        }
        if (b.Left)
        {
            maxColOffset = -(3 << 1) + colAdj;
            if (b.W4 < 2) maxColOffset = -(2 << 1) + colAdj;
            int lo = b.TileColStart - b.MiCol, hi = b.TileColEnd - b.MiCol - 1;
            maxColOffset = maxColOffset < lo ? lo : (maxColOffset > hi ? hi : maxColOffset);
        }
        int colMatch = 0, rowMatch = 0, newmv = 0;
        int absMaxRow = maxRowOffset < 0 ? -maxRowOffset : maxRowOffset, absMaxCol = maxColOffset < 0 ? -maxColOffset : maxColOffset;
        if (absMaxRow >= 1) ScanRow(st, mi, tab, ref b, rf0, rf1, -1, s, sAt, ref refmvCount, ref rowMatch, ref newmv, maxRowOffset, ref processedRows);
        if (absMaxCol >= 1) ScanCol(st, mi, tab, ref b, rf0, rf1, -1, s, sAt, ref refmvCount, ref colMatch, ref newmv, maxColOffset, ref processedCols);
        if (hasTr) ScanBlk(st, mi, tab, ref b, rf0, rf1, -1, b.W4, s, sAt, ref refmvCount, ref rowMatch, ref newmv);
        int nearestMatch = (rowMatch > 0 ? 1 : 0) + (colMatch > 0 ? 1 : 0);
        int nearestCount = refmvCount;
        for (int idx = 0; idx < nearestCount; ++idx) s[sAt + SWeight + idx] += RefCatLevel;
        if (st[Av1FrameMeta.AllowRefFrameMvs] != 0)
        {
            bool isAvailable = false;
            int voffset = b.H4 > 2 ? b.H4 : 2, hoffset = b.W4 > 2 ? b.W4 : 2;
            int rowEnd = b.H4 < 16 ? b.H4 : 16, colEnd = b.W4 < 16 ? b.W4 : 16;
            bool allowExt = b.H4 >= 2 && b.H4 < 16 && b.W4 >= 2 && b.W4 < 16;
            int stepH = b.H4 >= 16 ? 4 : 2, stepW = b.W4 >= 16 ? 4 : 2;
            for (int br = 0; br < rowEnd; br += stepH)
                for (int bc = 0; bc < colEnd; bc += stepW)
                {
                    bool ret = AddTpl(st, tab, ref b, refFrame, br, bc, s, sAt, ref refmvCount, ref modeContext);
                    if (br == 0 && bc == 0) isAvailable = ret;
                }
            if (!isAvailable) modeContext |= 1 << GlobalMvOffset;
            for (int i = 0; i < 3 && allowExt; ++i)
            {
                int br = i == 2 ? voffset - 2 : voffset;
                int bc = i == 0 ? -2 : hoffset;
                if (!CheckSbBorder(b.MiRow, b.MiCol, br, bc)) continue;
                AddTpl(st, tab, ref b, refFrame, br, bc, s, sAt, ref refmvCount, ref modeContext);
            }
        }
        int dummy = 0;
        ScanBlk(st, mi, tab, ref b, rf0, rf1, -1, -1, s, sAt, ref refmvCount, ref rowMatch, ref dummy);
        for (int idx = 2; idx <= 3; ++idx)
        {
            int rowOffset = -(idx << 1) + 1 + rowAdj;
            int colOffset = -(idx << 1) + 1 + colAdj;
            int ar = rowOffset < 0 ? -rowOffset : rowOffset, ac = colOffset < 0 ? -colOffset : colOffset;
            if (ar <= absMaxRow && ar > processedRows)
                ScanRow(st, mi, tab, ref b, rf0, rf1, rowOffset, s, sAt, ref refmvCount, ref rowMatch, ref dummy, maxRowOffset, ref processedRows);
            if (ac <= absMaxCol && ac > processedCols)
                ScanCol(st, mi, tab, ref b, rf0, rf1, colOffset, s, sAt, ref refmvCount, ref colMatch, ref dummy, maxColOffset, ref processedCols);
        }
        int refMatch = (rowMatch > 0 ? 1 : 0) + (colMatch > 0 ? 1 : 0);
        if (nearestMatch == 0)
        {
            if (refMatch >= 1) modeContext |= 1;
            if (refMatch == 1) modeContext |= 1 << RefMvOffset;
            else if (refMatch >= 2) modeContext |= 2 << RefMvOffset;
        }
        else if (nearestMatch == 1)
        {
            modeContext |= newmv > 0 ? 2 : 3;
            if (refMatch == 1) modeContext |= 3 << RefMvOffset;
            else if (refMatch >= 2) modeContext |= 4 << RefMvOffset;
        }
        else
        {
            modeContext |= newmv >= 1 ? 4 : 5;
            modeContext |= 5 << RefMvOffset;
        }
        // stable bubble sorts by weight: the nearest part, then the rest
        BubbleSort(s, sAt, 0, nearestCount);
        BubbleSort(s, sAt, nearestCount, refmvCount);
        int miCols = st[Av1FrameMeta.MiCols], miRows = st[Av1FrameMeta.MiRows];
        int miWidth = b.W4 < 16 ? b.W4 : 16;
        miWidth = miWidth < miCols - b.MiCol ? miWidth : miCols - b.MiCol;
        int miHeight = b.H4 < 16 ? b.H4 : 16;
        miHeight = miHeight < miRows - b.MiRow ? miHeight : miRows - b.MiRow;
        int miSize = miWidth < miHeight ? miWidth : miHeight;
        if (rf1 > 0)
        {
            if (refmvCount < MaxCandidates)
            {
                int id0 = 0, id1 = 0, diff0 = 0, diff1 = 0;
                for (int idx = 0; absMaxRow >= 1 && idx < miSize;)
                {
                    int m = MiAt(st, b.MiRow - 1, b.MiCol + idx);
                    ProcessCompound(st, mi, m, rf0, rf1, s, sAt, ref id0, ref id1, ref diff0, ref diff1);
                    idx += tab[Av1Tables.MiSizeWide + mi[m + Av1Mi.BSize] - 1];
                }
                for (int idx = 0; absMaxCol >= 1 && idx < miSize;)
                {
                    int m = MiAt(st, b.MiRow + idx, b.MiCol - 1);
                    ProcessCompound(st, mi, m, rf0, rf1, s, sAt, ref id0, ref id1, ref diff0, ref diff1);
                    idx += tab[Av1Tables.MiSizeHigh + mi[m + Av1Mi.BSize] - 1];
                }
                // comp_list[2][2] at SCompList: [comp_idx * 2 + idx]
                for (int idx = 0; idx < 2; ++idx)
                {
                    int ci = 0;
                    int idCount = idx == 0 ? id0 : id1, diffCount = idx == 0 ? diff0 : diff1;
                    for (int li = 0; li < idCount && ci < MaxCandidates; ++li, ++ci) s[sAt + SCompList + ci * 2 + idx] = s[sAt + SRefId + idx * 2 + li];
                    for (int li = 0; li < diffCount && ci < MaxCandidates; ++li, ++ci) s[sAt + SCompList + ci * 2 + idx] = s[sAt + SRefDiff + idx * 2 + li];
                    for (; ci < MaxCandidates; ++ci) s[sAt + SCompList + ci * 2 + idx] = idx == 0 ? b.Gm0 : b.Gm1;
                }
                if (refmvCount != 0)
                {
                    int pick = (s[sAt + SCompList] == s[sAt + SThis] && s[sAt + SCompList + 1] == s[sAt + SComp]) ? 1 : 0;
                    s[sAt + SThis + refmvCount] = s[sAt + SCompList + pick * 2];
                    s[sAt + SComp + refmvCount] = s[sAt + SCompList + pick * 2 + 1];
                    s[sAt + SWeight + refmvCount] = 2;
                    ++refmvCount;
                }
                else
                {
                    for (int idx = 0; idx < MaxCandidates; ++idx)
                    {
                        s[sAt + SThis + refmvCount] = s[sAt + SCompList + idx * 2];
                        s[sAt + SComp + refmvCount] = s[sAt + SCompList + idx * 2 + 1];
                        s[sAt + SWeight + refmvCount] = 2;
                        ++refmvCount;
                    }
                }
            }
            for (int idx = 0; idx < refmvCount; ++idx)
            {
                s[sAt + SThis + idx] = ClampMvRef(s[sAt + SThis + idx], ref b, st);
                s[sAt + SComp + idx] = ClampMvRef(s[sAt + SComp + idx], ref b, st);
            }
        }
        else
        {
            for (int idx = 0; absMaxRow >= 1 && idx < miSize && refmvCount < MaxCandidates;)
            {
                int m = MiAt(st, b.MiRow - 1, b.MiCol + idx);
                ProcessSingle(st, mi, m, refFrame, s, sAt, ref refmvCount);
                idx += tab[Av1Tables.MiSizeWide + mi[m + Av1Mi.BSize] - 1];
            }
            for (int idx = 0; absMaxCol >= 1 && idx < miSize && refmvCount < MaxCandidates;)
            {
                int m = MiAt(st, b.MiRow + idx, b.MiCol - 1);
                ProcessSingle(st, mi, m, refFrame, s, sAt, ref refmvCount);
                idx += tab[Av1Tables.MiSizeHigh + mi[m + Av1Mi.BSize] - 1];
            }
            for (int idx = 0; idx < refmvCount; ++idx) s[sAt + SThis + idx] = ClampMvRef(s[sAt + SThis + idx], ref b, st);
            // mv_ref_list[2] at SCompList (the global MV where the stack is short)
            for (int idx = 0; idx < MaxCandidates; ++idx)
                s[sAt + SCompList + idx] = idx < refmvCount ? s[sAt + SThis + idx] : b.Gm0;
        }
        return refmvCount;
    }

    private static void BubbleSort(ArrayView<int> s, int sAt, int start, int end)
    {
        int len = end;
        while (len > start)
        {
            int nrLen = start;
            for (int idx = start + 1; idx < len; ++idx)
            {
                if (s[sAt + SWeight + idx - 1] < s[sAt + SWeight + idx])
                {
                    int t = s[sAt + SThis + idx - 1]; s[sAt + SThis + idx - 1] = s[sAt + SThis + idx]; s[sAt + SThis + idx] = t;
                    t = s[sAt + SComp + idx - 1]; s[sAt + SComp + idx - 1] = s[sAt + SComp + idx]; s[sAt + SComp + idx] = t;
                    t = s[sAt + SWeight + idx - 1]; s[sAt + SWeight + idx - 1] = s[sAt + SWeight + idx]; s[sAt + SWeight + idx] = t;
                    nrLen = idx;
                }
            }
            len = nrLen;
        }
    }

    /// <summary>av1_mode_context_analyzer.</summary>
    public static int ModeContextAnalyzer(int modeContext, int rf1)
    {
        if (rf1 <= 0) return modeContext;
        int newmvCtx = modeContext & 7;
        int refmvCtx = (modeContext >> RefMvOffset) & 15;
        int row = refmvCtx >> 1, col = newmvCtx < 4 ? newmvCtx : 4;
        // compound_mode_ctx_map { 0, 1, 1, 1, 1 }, { 1, 2, 3, 4, 4 }, { 4, 4, 5, 6, 7 }
        if (row == 0) return col == 0 ? 0 : 1;
        if (row == 1) return col == 0 ? 1 : (col == 1 ? 2 : (col == 2 ? 3 : 4));
        return col <= 1 ? 4 : col + 3;
    }

    /// <summary>av1_drl_ctx over the stack's weights.</summary>
    public static int DrlCtx(ArrayView<int> s, int sAt, int refIdx)
    {
        int w0 = s[sAt + SWeight + refIdx], w1 = s[sAt + SWeight + refIdx + 1];
        if (w0 >= RefCatLevel && w1 >= RefCatLevel) return 0;
        if (w0 >= RefCatLevel && w1 < RefCatLevel) return 1;
        if (w0 < RefCatLevel && w1 < RefCatLevel) return 2;
        return 0;
    }
}

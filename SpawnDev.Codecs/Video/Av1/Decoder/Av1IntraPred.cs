// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 intra prediction of one transform block, kernel-callable: port of libaom v3.15.3 av1/common/reconintra.c
// (av1_predict_intra_block, has_top_right / has_bottom_left, the high-bitdepth build_*_intra_predictors, the directional
// zones, intra edge filter / corner / upsampling, filter intra), aom_dsp/intrapred.c (DC and its top / left / 128 forms,
// V, H, smooth, smooth V / H, Paeth: the high-bitdepth C, which at 8 bits equals the 8-bit one; the 8-bit rectangular DC's
// multiply-shift is exact division there) and av1/common/cfl.c (luma subsampling from the reconstructed luma, padding,
// average removal, alpha scaling). Pixels are ints in the frame buffer (fb); reference and destination are the same
// buffer, as in libaom's decoder. Scratch (per thread, ScratchInts): libaom's above / left neighbour arrays, the edge
// filter copy, the upsampling input, the filter-intra buffer and the CfL buffer.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1IntraPred
{
    // scratch layout (ints): above_data / left_data (NUM_INTRA_NEIGHBOUR_PIXELS = 160, row / col at + 16), edge (129),
    // upsample input (MAX_UPSAMPLE_SZ + 3), filter intra buffer (33 x 33), CfL buffer (32 x 32)
    private const int SAbove = 0, SLeft = 160, SEdge = 320, SUps = 449, SFi = 472, SCfl = 1561;
    public const int ScratchInts = 2585;
    private const int Nip = 160;

    private const int NeedLeft = 2, NeedAbove = 4, NeedAboveRight = 8, NeedAboveLeft = 16, NeedBottomLeft = 32;
    private const int DcPred = 0, VPred = 1, HPred = 2, D67Pred = 8, SmoothPred = 9, SmoothVPred = 10, SmoothHPred = 11, PaethPred = 12;
    private const int Block64x64 = 12, PartVertA = 6, PartVertB = 7;

    private static int T(ArrayView<int> tab, int table, int i) => tab[table + i];

    private static int ClipPixel(int v, int bd)
    {
        int max = (1 << bd) - 1;
        return v < 0 ? 0 : (v > max ? max : v);
    }

    /// <summary>
    /// av1_predict_intra_block (+ the CfL / palette forms of av1_predict_intra_block_facade) for one transform block of a
    /// block's plane, into fb at <paramref name="dstAt"/>. Geometry as libaom's MACROBLOCKD: <paramref name="wpx"/> /
    /// <paramref name="hpx"/> = the plane block's size (pd->width / height), <paramref name="colOff"/> /
    /// <paramref name="rowOff"/> = the transform block's offset in 4x4 units of the plane, <paramref name="mbRight"/> /
    /// <paramref name="mbBottom"/> = mb_to_right_edge / mb_to_bottom_edge (1/8 pel), <paramref name="haveTopBlk"/> /
    /// <paramref name="haveLeftBlk"/> = (chroma_)up_available / (chroma_)left_available.
    /// </summary>
    public static void Predict(
        ArrayView<int> fb, int dstAt, int stride, ArrayView<int> tab, ArrayView<int> s, int sAt,
        int tx, int mode, int angleDelta, int filterIntraMode, int plane, int ssx, int ssy, int bd,
        int wpx, int hpx, int colOff, int rowOff, int mbRight, int mbBottom, bool haveTopBlk, bool haveLeftBlk,
        int miRow, int miCol, int bsize, int partition, int sbSize, int tileMiColEnd, int tileMiRowEnd,
        bool enableEdgeFilter, int edgeFilterType)
    {
        int txw = T(tab, Av1Tables.TxSizeWide, tx), txh = T(tab, Av1Tables.TxSizeHigh, tx);
        int x = colOff << 2, y = rowOff << 2;
        bool haveTop = rowOff != 0 || haveTopBlk;
        bool haveLeft = colOff != 0 || haveLeftBlk;
        int xr = (mbRight >> (3 + ssx)) + wpx - x - txw;
        int yd = (mbBottom >> (3 + ssy)) + hpx - y - txh;
        bool useFilterIntra = filterIntraMode >= 0;
        bool isDr = mode >= VPred && mode <= D67Pred;
        int nTop = haveTop ? (txw < xr + txw ? txw : xr + txw) : 0;
        int nLeft = haveLeft ? (txh < yd + txh ? txh : yd + txh) : 0;
        if (!useFilterIntra && !isDr)
        {
            NonDirectional(fb, dstAt, stride, tab, s, sAt, mode, txw, txh, nTop, nLeft, bd);
            return;
        }
        int txwU = T(tab, Av1Tables.TxSizeWideUnit, tx), txhU = T(tab, Av1Tables.TxSizeHighUnit, tx);
        bool rightAvailable = miCol + ((colOff + txwU) << ssx) < tileMiColEnd;
        bool bottomAvailable = yd > 0 && miRow + ((rowOff + txhU) << ssy) < tileMiRowEnd;
        int bs = (ssx != 0 || ssy != 0) ? ScaleChromaBsize(bsize, ssx, ssy) : bsize;
        int pAngle = 0;
        int ext = T(tab, Av1Tables.ExtendModes, mode);
        bool needTopRight = (ext & NeedAboveRight) != 0, needBottomLeft = (ext & NeedBottomLeft) != 0;
        if (useFilterIntra) { needTopRight = false; needBottomLeft = false; }
        if (isDr)
        {
            pAngle = T(tab, Av1Tables.ModeToAngleMap, mode) + angleDelta;
            needTopRight = pAngle < 90;
            needBottomLeft = pAngle > 180;
        }
        int haveTopRight = needTopRight
            ? (HasTopRight(tab, sbSize, bs, miRow, miCol, haveTop, rightAvailable, partition, tx, rowOff, colOff, ssx, ssy) ? 1 : 0) : -1;
        int haveBottomLeft = needBottomLeft
            ? (HasBottomLeft(tab, sbSize, bs, miRow, miCol, bottomAvailable, haveLeft, partition, tx, rowOff, colOff, ssx, ssy) ? 1 : 0) : -1;
        int nTopRight = haveTopRight > 0 ? (txw < xr ? txw : xr) : haveTopRight;
        int nBottomLeft = haveBottomLeft > 0 ? (txh < yd ? txh : yd) : haveBottomLeft;
        DirectionalAndFilter(fb, dstAt, stride, tab, s, sAt, mode, pAngle, filterIntraMode, tx, txw, txh, !enableEdgeFilter,
            nTop, nTopRight, nLeft, nBottomLeft, edgeFilterType, bd);
    }

    /// <summary>
    /// Whether <see cref="Predict"/> reads the pixels below left of a plane's block that is one transform block, for an angle past 180 degrees: it does where the block has them by the coding
    /// order. Elsewhere the last pixel to the left stands for them. The arguments as there.
    /// </summary>
    public static bool ReadsBelowLeft(ArrayView<int> tab, int tx, int ssx, int ssy, int hpx, int mbBottom, bool haveLeft, int miRow, int miCol, int bsize, int partition, int sbSize, int tileMiRowEnd)
    {
        int below = (mbBottom >> (3 + ssy)) + hpx - T(tab, Av1Tables.TxSizeHigh, tx);
        bool bottomAvailable = below > 0 & miRow + (T(tab, Av1Tables.TxSizeHighUnit, tx) << ssy) < tileMiRowEnd;
        return HasBottomLeft(tab, sbSize, (ssx | ssy) != 0 ? ScaleChromaBsize(bsize, ssx, ssy) : bsize, miRow, miCol, bottomAvailable, haveLeft, partition, tx, 0, 0, ssx, ssy);
    }

    /// <summary>scale_chroma_bsize.</summary>
    private static int ScaleChromaBsize(int bsize, int ssx, int ssy)
    {
        // BLOCK_4X4 0, 4X8 1, 8X4 2, 8X8 3, 8X16 4, 16X8 5, 4X16 16, 16X4 17
        if (bsize == 0) return ssx == 1 && ssy == 1 ? 3 : (ssx == 1 ? 2 : (ssy == 1 ? 1 : 0));
        if (bsize == 1) return ssx == 1 ? 3 : 1;
        if (bsize == 2) return ssy == 1 ? 3 : 2;
        if (bsize == 16) return ssx == 1 ? 4 : 16;
        if (bsize == 17) return ssy == 1 ? 5 : 17;
        return bsize;
    }

    private static bool HasTopRight(ArrayView<int> tab, int sbSize, int bsize, int miRow, int miCol, bool topAvailable,
        bool rightAvailable, int partition, int tx, int rowOff, int colOff, int ssx, int ssy)
    {
        if (!topAvailable || !rightAvailable) return false;
        int bwUnit = T(tab, Av1Tables.MiSizeWide, bsize);
        int planeBwUnit = (bwUnit >> ssx) > 1 ? bwUnit >> ssx : 1;
        int trCount = T(tab, Av1Tables.TxSizeWideUnit, tx);
        if (rowOff > 0)
        {
            if (T(tab, Av1Tables.BlockSizeWide, bsize) > 64)
            {
                if (rowOff == (16 >> ssy) && colOff + trCount == (16 >> ssx)) return true;
                int planeBw64 = 16 >> ssx;
                int colOff64 = colOff % planeBw64;
                return colOff64 + trCount < planeBw64;
            }
            return colOff + trCount < planeBwUnit;
        }
        if (colOff + trCount < planeBwUnit) return true;
        int bwLog2 = T(tab, Av1Tables.MiSizeWideLog2, bsize), bhLog2 = T(tab, Av1Tables.MiSizeHighLog2, bsize);
        int sbMi = T(tab, Av1Tables.MiSizeHigh, sbSize);
        int blkRow = (miRow & (sbMi - 1)) >> bhLog2;
        int blkCol = (miCol & (sbMi - 1)) >> bwLog2;
        if (blkRow == 0) return true;
        if (((blkCol + 1) << bwLog2) >= sbMi) return false;
        int idx = (blkRow << (5 - bwLog2)) + blkCol;   // MAX_MIB_SIZE_LOG2 = 5
        int t = (partition == PartVertA || partition == PartVertB) ? T(tab, Av1Tables.HasTrVertAt, bsize) : T(tab, Av1Tables.HasTrAt, bsize);
        return ((tab[t + (idx >> 3)] >> (idx & 7)) & 1) != 0;
    }

    private static bool HasBottomLeft(ArrayView<int> tab, int sbSize, int bsize, int miRow, int miCol, bool bottomAvailable,
        bool leftAvailable, int partition, int tx, int rowOff, int colOff, int ssx, int ssy)
    {
        if (!bottomAvailable || !leftAvailable) return false;
        if (T(tab, Av1Tables.BlockSizeWide, bsize) > 64 && colOff > 0)
        {
            int planeBw64 = 16 >> ssx;
            int colOff64 = colOff % planeBw64;
            if (colOff64 == 0)
            {
                int planeBh64 = 16 >> ssy;
                int rowOff64 = rowOff % planeBh64;
                int bh = T(tab, Av1Tables.MiSizeHigh, bsize) >> ssy;
                int planeBhUnit = bh < planeBh64 ? bh : planeBh64;
                return rowOff64 + T(tab, Av1Tables.TxSizeHighUnit, tx) < planeBhUnit;
            }
        }
        if (colOff > 0) return false;
        int bhUnit = T(tab, Av1Tables.MiSizeHigh, bsize);
        int planeBh = (bhUnit >> ssy) > 1 ? bhUnit >> ssy : 1;
        int blCount = T(tab, Av1Tables.TxSizeHighUnit, tx);
        if (rowOff + blCount < planeBh) return true;
        int bwLog2 = T(tab, Av1Tables.MiSizeWideLog2, bsize), bhLog2 = T(tab, Av1Tables.MiSizeHighLog2, bsize);
        int sbMi = T(tab, Av1Tables.MiSizeHigh, sbSize);
        int blkRow = (miRow & (sbMi - 1)) >> bhLog2;
        int blkCol = (miCol & (sbMi - 1)) >> bwLog2;
        if (blkCol == 0)
        {
            int blkStartRowOff = (blkRow << bhLog2) >> ssy;
            int rowOffInSb = blkStartRowOff + rowOff;
            int sbHeightUnit = sbMi >> ssy;
            return rowOffInSb + blCount < sbHeightUnit;
        }
        if (((blkRow + 1) << bhLog2) >= sbMi) return false;
        int idx = (blkRow << (5 - bwLog2)) + blkCol;
        int t = (partition == PartVertA || partition == PartVertB) ? T(tab, Av1Tables.HasBlVertAt, bsize) : T(tab, Av1Tables.HasBlAt, bsize);
        return ((tab[t + (idx >> 3)] >> (idx & 7)) & 1) != 0;
    }

    private static void Fill(ArrayView<int> s, int at, int n, int v)
    {
        for (int i = 0; i < n; i++) s[at + i] = v;
    }

    private static void FillBlock(ArrayView<int> fb, int dstAt, int stride, int w, int h, int v)
    {
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) fb[dstAt + r * stride + c] = v;
    }

    /// <summary>highbd_build_non_directional_intra_predictors: DC (and its forms), smooth, smooth V / H, Paeth.</summary>
    private static void NonDirectional(ArrayView<int> fb, int at, int stride, ArrayView<int> tab, ArrayView<int> s, int sAt,
        int mode, int txw, int txh, int nTop, int nLeft, int bd)
    {
        int ext = T(tab, Av1Tables.ExtendModes, mode);
        bool needLeft = (ext & NeedLeft) != 0, needAbove = (ext & NeedAbove) != 0, needAboveLeft = (ext & NeedAboveLeft) != 0;
        int bse = 128 << (bd - 8);
        int aboveRef = at - stride, leftRef = at - 1;
        if ((!needAbove && nLeft == 0) || (!needLeft && nTop == 0))
        {
            int val = needLeft ? (nTop > 0 ? fb[aboveRef] : bse + 1) : (nLeft > 0 ? fb[leftRef] : bse - 1);
            FillBlock(fb, at, stride, txw, txh, val);
            return;
        }
        int above = sAt + SAbove + 16, left = sAt + SLeft + 16;
        if (needLeft)
        {
            Fill(s, sAt + SLeft, Nip, bse + 1);
            if (nLeft > 0)
            {
                int i = 0;
                for (; i < nLeft; i++) s[left + i] = fb[leftRef + i * stride];
                for (; i < txh; i++) s[left + i] = s[left + nLeft - 1];
            }
            else if (nTop > 0) Fill(s, left, txh, fb[aboveRef]);
        }
        if (needAbove)
        {
            Fill(s, sAt + SAbove, Nip, bse - 1);
            if (nTop > 0)
            {
                int i = 0;
                for (; i < nTop; i++) s[above + i] = fb[aboveRef + i];
                for (; i < txw; i++) s[above + i] = s[above + nTop - 1];
            }
            else if (nLeft > 0) Fill(s, above, txw, fb[leftRef]);
        }
        if (needAboveLeft)
        {
            int v;
            if (nTop > 0 && nLeft > 0) v = fb[aboveRef - 1];
            else if (nTop > 0) v = fb[aboveRef];
            else if (nLeft > 0) v = fb[leftRef];
            else v = bse;
            s[above - 1] = v;
            s[left - 1] = v;
        }
        if (mode == DcPred)
        {
            int dc;
            if (nLeft > 0 && nTop > 0)
            {
                int sum = 0;
                for (int i = 0; i < txw; i++) sum += s[above + i];
                for (int i = 0; i < txh; i++) sum += s[left + i];
                int count = txw + txh;
                dc = (sum + (count >> 1)) / count;   // the spec's division (libaom's rectangular multiply-shift equals it)
            }
            else if (nLeft > 0)
            {
                int sum = 0;
                for (int i = 0; i < txh; i++) sum += s[left + i];
                dc = (sum + (txh >> 1)) / txh;
            }
            else if (nTop > 0)
            {
                int sum = 0;
                for (int i = 0; i < txw; i++) sum += s[above + i];
                dc = (sum + (txw >> 1)) / txw;
            }
            else dc = bse;
            FillBlock(fb, at, stride, txw, txh, dc);
            return;
        }
        if (mode == PaethPred)
        {
            int tl = s[above - 1];
            for (int r = 0; r < txh; r++)
                for (int c = 0; c < txw; c++)
                {
                    int lft = s[left + r], top = s[above + c];
                    int b = top + lft - tl;
                    int pl = b > lft ? b - lft : lft - b, pt = b > top ? b - top : top - b, ptl = b > tl ? b - tl : tl - b;
                    fb[at + r * stride + c] = (pl <= pt && pl <= ptl) ? lft : (pt <= ptl ? top : tl);
                }
            return;
        }
        int below = s[left + txh - 1], right = s[above + txw - 1];
        int ww = Av1Tables.SmoothWeights + txw - 4, wh = Av1Tables.SmoothWeights + txh - 4;
        for (int r = 0; r < txh; r++)
            for (int c = 0; c < txw; c++)
            {
                int v;
                if (mode == SmoothPred)
                {
                    int whr = tab[wh + r], wwc = tab[ww + c];
                    v = (whr * s[above + c] + (256 - whr) * below + wwc * s[left + r] + (256 - wwc) * right + 256) >> 9;
                }
                else if (mode == SmoothVPred)
                {
                    int whr = tab[wh + r];
                    v = (whr * s[above + c] + (256 - whr) * below + 128) >> 8;
                }
                else
                {
                    int wwc = tab[ww + c];
                    v = (wwc * s[left + r] + (256 - wwc) * right + 128) >> 8;
                }
                fb[at + r * stride + c] = v;
            }
    }

    private static int EdgeFilterStrength(int bs0, int bs1, int delta, int type)
    {
        int d = delta < 0 ? -delta : delta;
        int strength = 0;
        int blkWh = bs0 + bs1;
        if (type == 0)
        {
            if (blkWh <= 8) { if (d >= 56) strength = 1; }
            else if (blkWh <= 12) { if (d >= 40) strength = 1; }
            else if (blkWh <= 16) { if (d >= 40) strength = 1; }
            else if (blkWh <= 24) { if (d >= 8) strength = 1; if (d >= 16) strength = 2; if (d >= 32) strength = 3; }
            else if (blkWh <= 32) { if (d >= 1) strength = 1; if (d >= 4) strength = 2; if (d >= 32) strength = 3; }
            else { if (d >= 1) strength = 3; }
        }
        else
        {
            if (blkWh <= 8) { if (d >= 40) strength = 1; if (d >= 64) strength = 2; }
            else if (blkWh <= 16) { if (d >= 20) strength = 1; if (d >= 48) strength = 2; }
            else if (blkWh <= 24) { if (d >= 4) strength = 3; }
            else { if (d >= 1) strength = 3; }
        }
        return strength;
    }

    private static bool UseUpsample(int bs0, int bs1, int delta, int type)
    {
        int d = delta < 0 ? -delta : delta;
        int blkWh = bs0 + bs1;
        if (d == 0 || d >= 40) return false;
        return type != 0 ? blkWh <= 8 : blkWh <= 16;
    }

    /// <summary>av1_highbd_filter_intra_edge_c over s[p .. p + sz).</summary>
    private static void FilterEdge(ArrayView<int> s, int p, int sz, int strength, int edge)
    {
        if (strength == 0) return;
        for (int i = 0; i < sz; i++) s[edge + i] = s[p + i];
        for (int i = 1; i < sz; i++)
        {
            int sum = 0;
            for (int j = 0; j < 5; j++)
            {
                int k = i - 2 + j;
                k = k < 0 ? 0 : k;
                k = k > sz - 1 ? sz - 1 : k;
                // INTRA_EDGE kernels { 0, 4, 8, 4, 0 }, { 0, 5, 6, 5, 0 }, { 2, 4, 4, 4, 2 }
                int w = strength == 1 ? (j == 1 || j == 3 ? 4 : (j == 2 ? 8 : 0))
                      : strength == 2 ? (j == 1 || j == 3 ? 5 : (j == 2 ? 6 : 0))
                      : (j == 0 || j == 4 ? 2 : 4);
                sum += s[edge + k] * w;
            }
            s[p + i] = (sum + 8) >> 4;
        }
    }

    /// <summary>av1_highbd_upsample_intra_edge_c over s[p - 1 .. p + sz) (writes p - 2 .. p + 2 sz - 2).</summary>
    private static void UpsampleEdge(ArrayView<int> s, int p, int sz, int bd, int tmp)
    {
        s[tmp] = s[p - 1];
        s[tmp + 1] = s[p - 1];
        for (int i = 0; i < sz; i++) s[tmp + i + 2] = s[p + i];
        s[tmp + sz + 2] = s[p + sz - 1];
        s[p - 2] = s[tmp];
        for (int i = 0; i < sz; i++)
        {
            int v = -s[tmp + i] + 9 * s[tmp + i + 1] + 9 * s[tmp + i + 2] - s[tmp + i + 3];
            s[p + 2 * i - 1] = ClipPixel((v + 8) >> 4, bd);
            s[p + 2 * i] = s[tmp + i + 2];
        }
    }

    /// <summary>highbd_build_directional_and_filter_intra_predictors.</summary>
    private static void DirectionalAndFilter(ArrayView<int> fb, int at, int stride, ArrayView<int> tab, ArrayView<int> s, int sAt,
        int mode, int pAngle, int filterIntraMode, int tx, int txw, int txh, bool disableEdgeFilter,
        int nTop, int nTopRight, int nLeft, int nBottomLeft, int edgeType, int bd)
    {
        int ext = T(tab, Av1Tables.ExtendModes, mode);
        bool needLeft = (ext & NeedLeft) != 0, needAbove = (ext & NeedAbove) != 0, needAboveLeft = (ext & NeedAboveLeft) != 0;
        bool isDr = mode >= VPred && mode <= D67Pred;
        bool useFilterIntra = filterIntraMode >= 0;
        int bse = 128 << (bd - 8);
        int aboveRef = at - stride, leftRef = at - 1;
        int above = sAt + SAbove + 16, left = sAt + SLeft + 16;
        Fill(s, sAt + SLeft, Nip, bse + 1);
        Fill(s, sAt + SAbove, Nip, bse - 1);
        if (isDr)
        {
            if (pAngle <= 90) { needAbove = true; needLeft = false; needAboveLeft = true; }
            else if (pAngle < 180) { needAbove = true; needLeft = true; needAboveLeft = true; }
            else { needAbove = false; needLeft = true; needAboveLeft = true; }
        }
        if (useFilterIntra) { needLeft = true; needAbove = true; needAboveLeft = true; }
        // an if / else chain, no early return: the WGSL structurizer duplicated the rest of the body for each early exit
        bool fillOnly = (!needAbove && nLeft == 0) || (!needLeft && nTop == 0);
        if (fillOnly)
        {
            int val = needLeft ? (nTop > 0 ? fb[aboveRef] : bse + 1) : (nLeft > 0 ? fb[leftRef] : bse - 1);
            FillBlock(fb, at, stride, txw, txh, val);
        }
        if (!fillOnly && needLeft)
        {
            int needed = txh + (nBottomLeft >= 0 ? txw : 0);
            int i = 0;
            if (nLeft > 0)
            {
                for (; i < nLeft; i++) s[left + i] = fb[leftRef + i * stride];
                if (nBottomLeft > 0)
                    for (; i < txh + nBottomLeft; i++) s[left + i] = fb[leftRef + i * stride];
                if (i < needed) { int v = s[left + i - 1]; for (; i < needed; i++) s[left + i] = v; }
            }
            else if (nTop > 0) Fill(s, left, needed, fb[aboveRef]);
        }
        if (!fillOnly && needAbove)
        {
            int needed = txw + (nTopRight >= 0 ? txh : 0);
            if (nTop > 0)
            {
                int i = 0;
                for (; i < nTop; i++) s[above + i] = fb[aboveRef + i];
                if (nTopRight > 0)
                    for (; i < txw + nTopRight; i++) s[above + i] = fb[aboveRef + i];
                if (i < needed) { int v = s[above + i - 1]; for (; i < needed; i++) s[above + i] = v; }
            }
            else if (nLeft > 0) Fill(s, above, needed, fb[leftRef]);
        }
        if (!fillOnly && needAboveLeft)
        {
            int v;
            if (nTop > 0 && nLeft > 0) v = fb[aboveRef - 1];
            else if (nTop > 0) v = fb[aboveRef];
            else if (nLeft > 0) v = fb[leftRef];
            else v = bse;
            s[above - 1] = v;
            s[left - 1] = v;
        }
        if (!fillOnly && useFilterIntra) FilterIntra(fb, at, stride, tab, s, sAt, txw, txh, filterIntraMode, bd, above, left);
        bool directional = !fillOnly && !useFilterIntra;
        int upAbove = 0, upLeft = 0;
        if (directional && !disableEdgeFilter)
        {
            bool needRight = pAngle < 90, needBottom = pAngle > 180;
            if (pAngle != 90 && pAngle != 180)
            {
                if (needAbove && needLeft && txw + txh >= 24)
                {
                    // filter_intra_edge_corner
                    int v = (s[left] * 5 + s[above - 1] * 6 + s[above] * 5 + 8) >> 4;
                    s[above - 1] = v;
                    s[left - 1] = v;
                }
                if (needAbove && nTop > 0)
                {
                    int strength = EdgeFilterStrength(txw, txh, pAngle - 90, edgeType);
                    int nPx = nTop + 1 + (needRight ? txh : 0);
                    FilterEdge(s, above - 1, nPx, strength, sAt + SEdge);
                }
                if (needLeft && nLeft > 0)
                {
                    int strength = EdgeFilterStrength(txh, txw, pAngle - 180, edgeType);
                    int nPx = nLeft + 1 + (needBottom ? txw : 0);
                    FilterEdge(s, left - 1, nPx, strength, sAt + SEdge);
                }
            }
            upAbove = UseUpsample(txw, txh, pAngle - 90, edgeType) ? 1 : 0;
            if (needAbove && upAbove != 0) UpsampleEdge(s, above, txw + (needRight ? txh : 0), bd, sAt + SUps);
            upLeft = UseUpsample(txh, txw, pAngle - 180, edgeType) ? 1 : 0;
            if (needLeft && upLeft != 0) UpsampleEdge(s, left, txh + (needBottom ? txw : 0), bd, sAt + SUps);
        }
        if (directional) DrPredict(fb, at, stride, tab, s, above, left, txw, txh, upAbove, upLeft, pAngle);
    }

    /// <summary>highbd_dr_predictor: zones 1 / 2 / 3, V and H.</summary>
    private static void DrPredict(ArrayView<int> fb, int at, int stride, ArrayView<int> tab, ArrayView<int> s, int above, int left,
        int bw, int bh, int upAbove, int upLeft, int angle)
    {
        int dx = angle > 0 && angle < 90 ? T(tab, Av1Tables.DrIntraDerivative, angle)
               : (angle > 90 && angle < 180 ? T(tab, Av1Tables.DrIntraDerivative, 180 - angle) : 1);
        int dy = angle > 90 && angle < 180 ? T(tab, Av1Tables.DrIntraDerivative, angle - 90)
               : (angle > 180 && angle < 270 ? T(tab, Av1Tables.DrIntraDerivative, 270 - angle) : 1);
        if (angle == 90)
        {
            for (int r = 0; r < bh; r++) for (int c = 0; c < bw; c++) fb[at + r * stride + c] = s[above + c];
            return;
        }
        if (angle == 180)
        {
            for (int r = 0; r < bh; r++) for (int c = 0; c < bw; c++) fb[at + r * stride + c] = s[left + r];
            return;
        }
        if (angle < 90)
        {
            int maxBaseX = (bw + bh - 1) << upAbove;
            int fracBits = 6 - upAbove, baseInc = 1 << upAbove;
            int xx = dx;
            for (int r = 0; r < bh; ++r, xx += dx)
            {
                int bse = xx >> fracBits;
                int shift = ((xx << upAbove) & 0x3F) >> 1;
                if (bse >= maxBaseX)
                {
                    for (int i = r; i < bh; ++i)
                        for (int c = 0; c < bw; c++) fb[at + i * stride + c] = s[above + maxBaseX];
                    return;
                }
                for (int c = 0; c < bw; ++c, bse += baseInc)
                {
                    fb[at + r * stride + c] = bse < maxBaseX
                        ? (s[above + bse] * (32 - shift) + s[above + bse + 1] * shift + 16) >> 5
                        : s[above + maxBaseX];
                }
            }
            return;
        }
        if (angle < 180)
        {
            int minBaseX = -(1 << upAbove);
            int fracBitsX = 6 - upAbove, fracBitsY = 6 - upLeft;
            for (int r = 0; r < bh; ++r)
                for (int c = 0; c < bw; ++c)
                {
                    int yy = r + 1;
                    int xx = (c << 6) - yy * dx;
                    int baseX = xx >> fracBitsX;
                    int val;
                    if (baseX >= minBaseX)
                    {
                        int shift = ((xx * (1 << upAbove)) & 0x3F) >> 1;
                        val = (s[above + baseX] * (32 - shift) + s[above + baseX + 1] * shift + 16) >> 5;
                    }
                    else
                    {
                        xx = c + 1;
                        yy = (r << 6) - xx * dy;
                        int baseY = yy >> fracBitsY;
                        int shift = ((yy * (1 << upLeft)) & 0x3F) >> 1;
                        val = (s[left + baseY] * (32 - shift) + s[left + baseY + 1] * shift + 16) >> 5;
                    }
                    fb[at + r * stride + c] = val;
                }
            return;
        }
        {
            int maxBaseY = (bw + bh - 1) << upLeft;
            int fracBits = 6 - upLeft, baseInc = 1 << upLeft;
            int yy = dy;
            for (int c = 0; c < bw; ++c, yy += dy)
            {
                int bse = yy >> fracBits;
                int shift = ((yy << upLeft) & 0x3F) >> 1;
                for (int r = 0; r < bh; ++r, bse += baseInc)
                {
                    if (bse < maxBaseY)
                        fb[at + r * stride + c] = (s[left + bse] * (32 - shift) + s[left + bse + 1] * shift + 16) >> 5;
                    else
                    {
                        for (; r < bh; ++r) fb[at + r * stride + c] = s[left + maxBaseY];
                        break;
                    }
                }
            }
        }
    }

    /// <summary>highbd_filter_intra_predictor (FILTER_INTRA_SCALE_BITS 4).</summary>
    private static void FilterIntra(ArrayView<int> fb, int at, int stride, ArrayView<int> tab, ArrayView<int> s, int sAt,
        int bw, int bh, int mode, int bd, int above, int left)
    {
        int b = sAt + SFi;   // buffer[33][33]
        for (int r = 0; r < bh; ++r) s[b + (r + 1) * 33] = s[left + r];
        for (int c = 0; c <= bw; ++c) s[b + c] = s[above - 1 + c];
        int taps = Av1Tables.FilterIntraTaps + mode * 64;
        for (int r = 1; r < bh + 1; r += 2)
            for (int c = 1; c < bw + 1; c += 4)
            {
                int p0 = s[b + (r - 1) * 33 + c - 1], p1 = s[b + (r - 1) * 33 + c], p2 = s[b + (r - 1) * 33 + c + 1];
                int p3 = s[b + (r - 1) * 33 + c + 2], p4 = s[b + (r - 1) * 33 + c + 3];
                int p5 = s[b + r * 33 + c - 1], p6 = s[b + (r + 1) * 33 + c - 1];
                for (int k = 0; k < 8; ++k)
                {
                    int t = taps + k * 8;
                    int pr = tab[t] * p0 + tab[t + 1] * p1 + tab[t + 2] * p2 + tab[t + 3] * p3 + tab[t + 4] * p4 + tab[t + 5] * p5 + tab[t + 6] * p6;
                    int v = (pr + 8) >> 4;   // ROUND_POWER_OF_TWO (arithmetic shift of a signed sum, as libaom's macro)
                    s[b + (r + (k >> 2)) * 33 + c + (k & 3)] = ClipPixel(v, bd);
                }
            }
        for (int r = 0; r < bh; ++r)
            for (int c = 0; c < bw; ++c) fb[at + r * stride + c] = s[b + (r + 1) * 33 + c + 1];
    }

    /// <summary>
    /// av1_cfl_predict_block over the DC prediction already in fb: the luma of the block (<paramref name="lumaAt"/>, its
    /// stored extent <paramref name="lumaW"/> x <paramref name="lumaH"/>) subsampled to Q3, padded to the transform size,
    /// its average removed, scaled by the plane's alpha (<paramref name="cfl"/> = idx | joint sign &lt;&lt; 8).
    /// </summary>
    public static void Cfl(ArrayView<int> fb, int at, int stride, ArrayView<int> s, int sAt, int lumaAt, int lumaStride,
        int lumaW, int lumaH, int txw, int txh, int ssx, int ssy, int cfl, int plane, int bd)
    {
        int avg = CflLuma(fb, s, sAt, lumaAt, lumaStride, lumaW, lumaH, txw, txh, ssx, ssy);
        CflApply(fb, at, stride, s, sAt, avg, txw, txh, CflAlpha(cfl, plane), bd);
    }

    /// <summary>The plane's scaling factor (-16 .. 16, in eighths) of a block's <paramref name="cfl"/> = idx | joint sign &lt;&lt; 8.</summary>
    public static int CflAlpha(int cfl, int plane)
    {
        int idx = cfl & 255, joint = cfl >> 8;
        int sign = plane == 1 ? (joint + 1) / 3 : (joint + 1) % 3;   // CFL_SIGN_ZERO 0, NEG 1, POS 2
        int abs = plane == 1 ? idx >> 4 : idx & 15;
        return sign == 0 ? 0 : sign == 2 ? abs + 1 : -abs - 1;
    }

    /// <summary>The block's subsampled luma in Q3 at row <paramref name="j"/>, column <paramref name="i"/> after <see cref="CflLuma"/> (its average not removed).</summary>
    public static int CflQ3(ArrayView<int> s, int sAt, int j, int i) => s[sAt + SCfl + j * 32 + i];

    /// <summary>A pixel's prediction: the DC prediction <paramref name="dc"/> plus the luma's difference to its average (Q3) times alpha.</summary>
    public static int CflPixel(int dc, int ac, int alpha, int bd)
    {
        int scaled = alpha * ac;
        return ClipPixel((scaled < 0 ? -((-scaled + 32) >> 6) : (scaled + 32) >> 6) + dc, bd);
    }

    /// <summary>The second half of <see cref="Cfl"/>: the luma <see cref="CflLuma"/> left in the scratch, scaled, over the DC prediction in fb.</summary>
    public static void CflApply(ArrayView<int> fb, int at, int stride, ArrayView<int> s, int sAt, int avg, int txw, int txh, int alpha, int bd)
    {
        for (int j = 0; j < txh; j++)
            for (int i = 0; i < txw; i++)
                fb[at + j * stride + i] = CflPixel(fb[at + j * stride + i], CflQ3(s, sAt, j, i) - avg, alpha, bd);
    }

    /// <summary>
    /// The first half of <see cref="Cfl"/>, the same for both chroma planes: the block's luma subsampled to Q3 and padded to the
    /// transform size in the scratch (<see cref="CflQ3"/>); returns its average. <see cref="Predict"/> leaves that part of the scratch alone.
    /// </summary>
    public static int CflLuma(ArrayView<int> fb, ArrayView<int> s, int sAt, int lumaAt, int lumaStride,
        int lumaW, int lumaH, int txw, int txh, int ssx, int ssy)
    {
        int q = sAt + SCfl;   // [32][32]
        int bw = lumaW >> ssx, bh = lumaH >> ssy;
        for (int j = 0; j < bh; j++)
            for (int i = 0; i < bw; i++)
            {
                int l = lumaAt + (j << ssy) * lumaStride + (i << ssx);
                int v;
                if (ssx != 0 && ssy != 0) v = (fb[l] + fb[l + 1] + fb[l + lumaStride] + fb[l + lumaStride + 1]) << 1;
                else if (ssx != 0) v = (fb[l] + fb[l + 1]) << 2;
                else v = fb[l] << 3;
                s[q + j * 32 + i] = v;
            }
        // cfl_pad
        if (txw > bw)
        {
            int minH = txh - (txh > bh ? txh - bh : 0);
            for (int j = 0; j < minH; j++)
            {
                int last = s[q + j * 32 + bw - 1];
                for (int i = bw; i < txw; i++) s[q + j * 32 + i] = last;
            }
        }
        if (txh > bh)
            for (int j = bh; j < txh; j++)
                for (int i = 0; i < txw; i++) s[q + j * 32 + i] = s[q + (j - 1) * 32 + i];
        // subtract_average (round offset = pels / 2)
        int log2 = 0;
        for (int n = txw * txh; n > 1; n >>= 1) log2++;
        int sum = (txw * txh) >> 1;
        for (int j = 0; j < txh; j++) for (int i = 0; i < txw; i++) sum += s[q + j * 32 + i];
        return sum >> log2;
    }
}

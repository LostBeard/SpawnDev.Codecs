// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 parse kernel, coefficients: port of libaom v3.15.3 av1/decoder/decodetxb.c (read_coeffs_txb, read_golomb,
// read_coeffs_reverse[_2d]), the transform type read (decodemv.c av1_read_tx_type) and av1/common/txb_common.h's contexts
// (get_txb_ctx, get_lower_levels_ctx, get_br_ctx[_eob], get_nz_mag, set_dc_sign), on the tile's serial thread.
// Coefficients are stored as libaom's tcoeffs: index = column * height + row of the (adjusted, <= 32x32) transform, the
// layout libaom's inverse transforms read, dequantized and clamped exactly as read_coeffs_txb does.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static partial class Av1ParseKernels
{
    private const int TxPadHorLog2 = 2, TxPadHor = 4, TxPadVer = 4, TxPadEnd = 16;
    private const int CoeffContextBits = 3, CoeffContextMask = 7;
    private const int NumBaseLevels = 2, BrCdfSize = 4, CoeffBaseRange = 12, MaxBaseBrRange = 15;
    private const int TxClass2d = 0, TxClassHoriz = 1, TxClassVert = 2;
    /// <summary>Levels scratch of one transform: (32 + 4) x (32 + 4) + 16.</summary>
    public const int LevelsSize = (32 + TxPadHor) * (32 + TxPadVer) + TxPadEnd;

    private static int T(ArrayView<int> tab, int table, int i) => tab[table + i];

    /// <summary>av1_get_adjusted_tx_size: the coded size of a 64-sample transform (its outer coefficients are zero).</summary>
    public static int AdjustedTxSize(int tx)
    {
        // TX_64X64 4 -> TX_32X32 3; TX_32X64 11, TX_64X32 12 -> TX_32X32; TX_16X64 17 -> TX_16X32 9; TX_64X16 18 -> TX_32X16 10
        if (tx == 4 || tx == 11 || tx == 12) return 3;
        if (tx == 17) return 9;
        if (tx == 18) return 10;
        return tx;
    }

    /// <summary>get_txb_ctx: txb_skip_ctx | dc_sign_ctx &lt;&lt; 8 from the above / left entropy contexts.</summary>
    public static int TxbCtx(ArrayView<int> tab, ArrayView<int> st, int aAt, int lAt, int planeBsize, int tx, int plane)
    {
        int wUnit = T(tab, Av1Tables.TxSizeWideUnit, tx), hUnit = T(tab, Av1Tables.TxSizeHighUnit, tx);
        int dcSign = 0, top = 0, left = 0, anyA = 0, anyL = 0;
        for (int k = 0; k < wUnit; k++)
        {
            int v = st[aAt + k];
            int sign = (v & 0xFF) >> CoeffContextBits;
            dcSign += sign == 1 ? -1 : (sign == 2 ? 1 : 0);
            top |= v;
            if (v != 0) anyA = 1;
        }
        for (int k = 0; k < hUnit; k++)
        {
            int v = st[lAt + k];
            int sign = (v & 0xFF) >> CoeffContextBits;
            dcSign += sign == 1 ? -1 : (sign == 2 ? 1 : 0);
            left |= v;
            if (v != 0) anyL = 1;
        }
        int dcSignCtx = T(tab, Av1Tables.TxbCtxDcSignContexts, dcSign + 2 * 16);
        int skipCtx;
        if (plane == 0)
        {
            if (planeBsize == T(tab, Av1Tables.TxsizeToBsize, tx)) skipCtx = 0;
            else
            {
                top &= CoeffContextMask;
                left &= CoeffContextMask;
                top = top < 4 ? top : 4;
                left = left < 4 ? left : 4;
                skipCtx = T(tab, Av1Tables.TxbCtxSkipContexts, top * 5 + left);
            }
        }
        else
        {
            int ctxBase = anyA + anyL;
            int ctxOffset = T(tab, Av1Tables.NumPelsLog2Lookup, planeBsize) > T(tab, Av1Tables.NumPelsLog2Lookup, T(tab, Av1Tables.TxsizeToBsize, tx)) ? 10 : 7;
            skipCtx = ctxBase + ctxOffset;
        }
        return skipCtx | (dcSignCtx << 8);
    }

    private static int PaddedIdx(int idx, int bhl) => idx + ((idx >> bhl) << TxPadHorLog2);

    private static int NzMag(ArrayView<int> lv, int p, int bhl, int txClass, ArrayView<int> tab)
    {
        int mag = Clip3(lv[p + (1 << bhl) + TxPadHor]) + Clip3(lv[p + 1]);
        if (txClass == TxClass2d)
        {
            mag += Clip3(lv[p + (1 << bhl) + TxPadHor + 1]);
            mag += Clip3(lv[p + (2 << bhl) + (2 << TxPadHorLog2)]);
            mag += Clip3(lv[p + 2]);
        }
        else if (txClass == TxClassVert)
        {
            mag += Clip3(lv[p + 2]) + Clip3(lv[p + 3]) + Clip3(lv[p + 4]);
        }
        else
        {
            mag += Clip3(lv[p + (2 << bhl) + (2 << TxPadHorLog2)]);
            mag += Clip3(lv[p + (3 << bhl) + (3 << TxPadHorLog2)]);
            mag += Clip3(lv[p + (4 << bhl) + (4 << TxPadHorLog2)]);
        }
        return mag;
    }

    private static int Clip3(int v) => v < 3 ? v : 3;

    /// <summary>get_lower_levels_ctx (2D included): the base-level context of coefficient <paramref name="ci"/> (raster).</summary>
    private static int LowerLevelsCtx(ArrayView<int> lv, int ci, int bhl, int tx, int txClass, ArrayView<int> tab)
    {
        int stats = NzMag(lv, PaddedIdx(ci, bhl), bhl, txClass, tab);
        if ((txClass | ci) == 0) return 0;
        int ctx = (stats + 1) >> 1;
        ctx = ctx < 4 ? ctx : 4;
        if (txClass == TxClass2d)
            return ctx + tab[tab[Av1Tables.NzMapCtxOffsetOffset + tx] + ci];
        int col = ci >> bhl;
        if (txClass == TxClassHoriz) return ctx + T(tab, Av1Tables.NzMapCtxOffset1d, col);
        int row = ci - (col << bhl);
        return ctx + T(tab, Av1Tables.NzMapCtxOffset1d, row);
    }

    /// <summary>get_br_ctx.</summary>
    private static int BrCtx(ArrayView<int> lv, int c, int bhl, int txClass)
    {
        int col = c >> bhl;
        int row = c - (col << bhl);
        int stride = (1 << bhl) + TxPadHor;
        int pos = col * stride + row;
        int mag = lv[pos + 1] + lv[pos + stride];
        if (txClass == TxClass2d)
        {
            mag += lv[pos + stride + 1];
            mag = (mag + 1) >> 1; if (mag > 6) mag = 6;
            if (c == 0) return mag;
            if (row < 2 && col < 2) return mag + 7;
        }
        else if (txClass == TxClassHoriz)
        {
            mag += lv[pos + (stride << 1)];
            mag = (mag + 1) >> 1; if (mag > 6) mag = 6;
            if (c == 0) return mag;
            if (col == 0) return mag + 7;
        }
        else
        {
            mag += lv[pos + 2];
            mag = (mag + 1) >> 1; if (mag > 6) mag = 6;
            if (c == 0) return mag;
            if (row == 0) return mag + 7;
        }
        return mag + 14;
    }

    /// <summary>get_br_ctx_eob.</summary>
    private static int BrCtxEob(int c, int bhl, int txClass)
    {
        int col = c >> bhl;
        int row = c - (col << bhl);
        if (c == 0) return 0;
        if ((txClass == TxClass2d && row < 2 && col < 2) || (txClass == TxClassHoriz && col == 0) || (txClass == TxClassVert && row == 0))
            return 7;
        return 14;
    }

    private static int ReadGolomb(ref Av1RangeDecoderGpuState r, ArrayView<byte> d)
    {
        int x = 1, length = 0, i = 0;
        while (i == 0)
        {
            i = Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u);
            ++length;
            if (length > 20) return 0;   // corrupt (libaom errors); the caller's range decoder error flags it
        }
        for (i = 0; i < length - 1; ++i)
        {
            x <<= 1;
            x += Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u);
        }
        return x - 1;
    }

    /// <summary>
    /// read_coeffs_txb: one transform block. <paramref name="cx"/> = the tile's context base. Returns cul_level (with the DC
    /// sign bits); the eob in <paramref name="eobOut"/>, the transform type (read here for luma) in <paramref name="txTypeOut"/>.
    /// </summary>
    public static int ReadCoeffsTxb(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> coef, int coefAt, ArrayView<int> lv,
        int tx, int plane, int txbCtx, int txType, int dqDc, int dqAc, int bitDepth, out int eobOut)
    {
        eobOut = 0;
        int txsCtx = (T(tab, Av1Tables.TxsizeSqrMap, tx) + T(tab, Av1Tables.TxsizeSqrUpMap, tx) + 1) >> 1;
        int planeType = plane > 0 ? 1 : 0;
        int adj = AdjustedTxSize(tx);
        int bhl = T(tab, Av1Tables.TxSizeHighLog2, adj);
        int width = T(tab, Av1Tables.TxSizeWide, adj);
        int height = T(tab, Av1Tables.TxSizeHigh, adj);
        int skipCtx = txbCtx & 0xFF;
        int allZero = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.TxbSkipCdf + (txsCtx * 13 + skipCtx) * 3, upd);
        if (allZero != 0) return 0;
        return ReadCoeffsTxbAfterSkip(ref r, d, ctx, cx, upd, tab, coef, coefAt, lv, tx, plane, txbCtx, txType, dqDc, dqAc, bitDepth, out eobOut);
    }

    /// <summary>read_coeffs_txb after a coded (not all-zero) all_zero flag: eob, levels, signs, dequantization.</summary>
    public static int ReadCoeffsTxbAfterSkip(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> coef, int coefAt, ArrayView<int> lv,
        int tx, int plane, int txbCtx, int txType, int dqDc, int dqAc, int bitDepth, out int eobOut)
    {
        eobOut = 0;
        int txsCtx = (T(tab, Av1Tables.TxsizeSqrMap, tx) + T(tab, Av1Tables.TxsizeSqrUpMap, tx) + 1) >> 1;
        int planeType = plane > 0 ? 1 : 0;
        int adj = AdjustedTxSize(tx);
        int bhl = T(tab, Av1Tables.TxSizeHighLog2, adj);
        int width = T(tab, Av1Tables.TxSizeWide, adj);
        int height = T(tab, Av1Tables.TxSizeHigh, adj);
        int dcSignCtx = txbCtx >> 8;
        // the block's coefficient area, full size (the in-place inverse transform needs it): zeroed only for a coded block,
        // so a tile never writes past what it counts (CoefCount)
        int fullArea = T(tab, Av1Tables.TxSizeWide, tx) * T(tab, Av1Tables.TxSizeHigh, tx);
        for (int k = 0; k < fullArea; k++) coef[coefAt + k] = 0;

        int txClass = T(tab, Av1Tables.TxTypeToClass, txType);
        int scanAt = tab[Av1Tables.ScanOffset + tx * 16 + txType];
        int eobMultiSize = T(tab, Av1Tables.TxsizeLog2Minus4, tx);
        int eobMultiCtx = txClass == TxClass2d ? 0 : 1;
        int eobPt;
        int pt = planeType * 2 + eobMultiCtx;
        if (eobMultiSize == 0) eobPt = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.EobFlagCdf16 + pt * 6, 5, upd) + 1;
        else if (eobMultiSize == 1) eobPt = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.EobFlagCdf32 + pt * 7, 6, upd) + 1;
        else if (eobMultiSize == 2) eobPt = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.EobFlagCdf64 + pt * 8, 7, upd) + 1;
        else if (eobMultiSize == 3) eobPt = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.EobFlagCdf128 + pt * 9, 8, upd) + 1;
        else if (eobMultiSize == 4) eobPt = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.EobFlagCdf256 + pt * 10, 9, upd) + 1;
        else if (eobMultiSize == 5) eobPt = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.EobFlagCdf512 + pt * 11, 10, upd) + 1;
        else eobPt = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.EobFlagCdf1024 + pt * 12, 11, upd) + 1;

        int eobOffsetBits = T(tab, Av1Tables.EobOffsetBits, eobPt);
        int eobExtra = 0;
        if (eobOffsetBits > 0)
        {
            int eobCtx = eobPt - 3;
            int bit = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.EobExtraCdf + ((txsCtx * 2 + planeType) * 9 + eobCtx) * 3, upd);
            if (bit != 0) eobExtra += 1 << (eobOffsetBits - 1);
            for (int i = 1; i < eobOffsetBits; i++)
                if (Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u) != 0) eobExtra += 1 << (eobOffsetBits - 1 - i);
        }
        int eob = T(tab, Av1Tables.EobGroupStart, eobPt);
        if (eob > 2) eob += eobExtra;
        eobOut = eob;

        int levelsLen = (height + TxPadHor) * (width + TxPadVer) + TxPadEnd;
        for (int i = 0; i < levelsLen; i++) lv[i] = 0;

        // the last non-zero coefficient (scan index eob - 1)
        {
            int c = eob - 1;
            int pos = tab[scanAt + c];
            int coeffCtx = c == 0 ? 0 : (c <= (width << bhl) / 8 ? 1 : (c <= (width << bhl) / 4 ? 2 : 3));
            int level = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.CoeffBaseEobCdf + ((txsCtx * 2 + planeType) * 4 + coeffCtx) * 4, 3, upd) + 1;
            if (level > NumBaseLevels)
            {
                int brCtx = BrCtxEob(pos, bhl, txClass);
                int brAt = cx + Av1ContextLayout.CoeffBrCdf + (((txsCtx < 3 ? txsCtx : 3) * 2 + planeType) * 21 + brCtx) * 5;
                for (int idx = 0; idx < CoeffBaseRange; idx += BrCdfSize - 1)
                {
                    int k = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, brAt, BrCdfSize, upd);
                    level += k;
                    if (k < BrCdfSize - 1) break;
                }
            }
            lv[PaddedIdx(pos, bhl)] = level;
        }
        if (eob > 1)
        {
            int baseAt = cx + Av1ContextLayout.CoeffBaseCdf + (txsCtx * 2 + planeType) * 42 * 5;
            int brBase = cx + Av1ContextLayout.CoeffBrCdf + ((txsCtx < 3 ? txsCtx : 3) * 2 + planeType) * 21 * 5;
            for (int c = eob - 2; c >= 0; --c)
            {
                int pos = tab[scanAt + c];
                int coeffCtx = LowerLevelsCtx(lv, pos, bhl, tx, txClass, tab);
                int level = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, baseAt + coeffCtx * 5, 4, upd);
                if (level > NumBaseLevels)
                {
                    int brAt = brBase + BrCtx(lv, pos, bhl, txClass) * 5;
                    for (int idx = 0; idx < CoeffBaseRange; idx += BrCdfSize - 1)
                    {
                        int k = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, brAt, BrCdfSize, upd);
                        level += k;
                        if (k < BrCdfSize - 1) break;
                    }
                }
                lv[PaddedIdx(pos, bhl)] = level;
            }
        }

        int maxValue = (1 << (7 + bitDepth)) - 1;
        int minValue = -(1 << (7 + bitDepth));
        int shift = TxScale(tx);
        int realH = T(tab, Av1Tables.TxSizeHigh, tx);   // stored column-major with the real height (Av1Itx.Inverse2d)
        int culLevel = 0, dcVal = 0;
        for (int c = 0; c < eob; ++c)
        {
            int pos = tab[scanAt + c];
            int level = lv[PaddedIdx(pos, bhl)];
            if (level == 0) continue;
            int sign;
            if (c == 0) sign = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.DcSignCdf + (planeType * 3 + dcSignCtx) * 3, upd);
            else sign = Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u);
            if (level >= MaxBaseBrRange) level += ReadGolomb(ref r, d);
            if (c == 0) dcVal = sign != 0 ? -level : level;
            level &= 0xFFFFF;
            culLevel += level;
            int dqv = pos == 0 ? dqDc : dqAc;   // get_dqv without a quantizer matrix (pos: libaom passes scan[c])
            long prod = (long)level * dqv;
            int dq = (int)(prod & 0xFFFFFF);
            dq >>= shift;
            if (sign != 0) dq = -dq;
            int col = pos >> bhl;
            coef[coefAt + col * realH + (pos - (col << bhl))] = dq < minValue ? minValue : (dq > maxValue ? maxValue : dq);
        }
        culLevel = culLevel < CoeffContextMask ? culLevel : CoeffContextMask;
        if (dcVal < 0) culLevel |= 1 << CoeffContextBits;
        else if (dcVal > 0) culLevel += 2 << CoeffContextBits;
        return culLevel;
    }

    /// <summary>av1_get_tx_scale: 1 for transforms of 512..1024 samples, 2 for 2048.. (64x64-class), else 0.</summary>
    private static int TxScale(int tx)
    {
        // pels = tx_size_2d: TX_32X32 (1024), 32x64 / 64x32 (2048), 64x64 (4096): scale (pels > 256) + (pels > 1024)
        // tx sizes: 3 32x32, 4 64x64, 9 16x32 (512), 10 32x16 (512), 11 32x64, 12 64x32, 17 16x64 (1024), 18 64x16 (1024)
        if (tx == 4 || tx == 11 || tx == 12) return 2;
        if (tx == 3 || tx == 9 || tx == 10 || tx == 17 || tx == 18) return 1;
        return 0;
    }
}

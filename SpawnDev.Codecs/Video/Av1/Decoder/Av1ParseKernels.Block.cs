// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 parse kernel, one block of an intra frame: port of libaom v3.15.3 decodeframe.c parse_decode_block (+ decode_mbmi_block's
// set_offsets, read_tx_size, decode_token_recon_block's intra transform-block loop, av1_read_coeffs_txb's contexts) and
// decodemv.c read_intra_frame_mode_info (read_intra_segment_id, read_skip_txfm, read_cdef, read_delta_q_params, get_y_mode_cdf,
// read_angle_delta, read_intra_mode_uv, read_cfl_alphas, read_palette_mode_info, read_filter_intra_mode_info) and
// av1_read_tx_type.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static partial class Av1ParseKernels
{
    private const int UvCflPred = 13;      // UV_CFL_PRED
    private const int DcPred = 0, VPred = 1, D67Pred = 8;

    private static int MiAt(ArrayView<int> st, int fm, int miRow, int miCol)
        => (miRow * st[fm + Av1FrameMeta.MiStride] + miCol) * Av1Mi.Stride;

    /// <summary>parse_decode_block for an intra frame.</summary>
    private static void DecodeBlock(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> coef, ArrayView<int> txr, ArrayView<int> loc,
        int ts, int aboveRow, int aw, int left, int miRow, int miCol, int bsize, int tileRow0, int tileCol0, int partition)
    {
        bool interFrame = st[fm + Av1FrameMeta.FrameIsIntra] == 0;
        int miRows = st[fm + Av1FrameMeta.MiRows], miCols = st[fm + Av1FrameMeta.MiCols];
        int numPlanes = st[fm + Av1FrameMeta.NumPlanes];
        int ssx = st[fm + Av1FrameMeta.SsX], ssy = st[fm + Av1FrameMeta.SsY];
        int bw4 = T(tab, Av1Tables.MiSizeWide, bsize), bh4 = T(tab, Av1Tables.MiSizeHigh, bsize);
        int xMis = miCols - miCol < bw4 ? miCols - miCol : bw4;
        int yMis = miRows - miRow < bh4 ? miRows - miRow : bh4;
        bool up = miRow > tileRow0, leftAv = miCol > tileCol0;
        int aboveMi = up ? MiAt(st, fm, miRow - 1, miCol) : -1;
        int leftMi = leftAv ? MiAt(st, fm, miRow, miCol - 1) : -1;
        int toRight = (miCols - bw4 - miCol) * 4 * 8;     // mb_to_right_edge (1/8 pel)
        int toBottom = (miRows - bh4 - miRow) * 4 * 8;
        bool chromaRef = ((miRow & 1) != 0 || (bh4 & 1) == 0 || ssy == 0) && ((miCol & 1) != 0 || (bw4 & 1) == 0 || ssx == 0);
        int here = MiAt(st, fm, miRow, miCol);
        int mib = 1 << st[fm + Av1FrameMeta.MibSizeLog2];

        // ---- read_intra_frame_mode_info ----
        bool segEnabled = st[fm + Av1FrameMeta.SegEnabled] != 0;
        int segment = 0;
        bool preSkip = st[fm + Av1FrameMeta.SegIdPreSkip] != 0;
        int skipMode = 0, segPredicted = 0;
        if (interFrame) segment = ReadInterSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, xMis, yMis, up, leftAv, aboveMi, leftMi, true, 0, ref segPredicted);
        else if (segEnabled && preSkip) segment = ReadIntraSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, up, leftAv, 0);
        if (interFrame) skipMode = ReadSkipMode(ref r, d, ctx, cx, upd, tab, st, fm, mi, aboveMi, leftMi, segment, bsize);
        int skip;
        if (skipMode != 0) skip = 1;
        else if (segEnabled && ((st[fm + Av1FrameMeta.SegFeatureMask + segment] >> 6) & 1) != 0) skip = 1;   // SEG_LVL_SKIP
        else
        {
            int sctx = (aboveMi >= 0 ? mi[aboveMi + Av1Mi.Skip] : 0) + (leftMi >= 0 ? mi[leftMi + Av1Mi.Skip] : 0);
            skip = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SkipTxfmCdfs + sctx * 3, upd);
        }
        if (interFrame) { if (!preSkip) segment = ReadInterSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, xMis, yMis, up, leftAv, aboveMi, leftMi, false, skip, ref segPredicted); }
        else if (segEnabled && !preSkip) segment = ReadIntraSegmentId(ref r, d, ctx, cx, upd, st, fm, mi, miRow, miCol, up, leftAv, skip);
        if (!interFrame && segEnabled) SetSegMap(st, fm, miRow, miCol, xMis, yMis, segment);   // read_intra_segment_id's set_segment_id

        // read_cdef: one strength per 64x64 (per 128x128 superblock: four), coded at its first non-skip block
        if (st[fm + Av1FrameMeta.CodedLossless] == 0 && st[fm + Av1FrameMeta.AllowIntrabc] == 0 && skip == 0)
        {
            int cdefAt = MiAt(st, fm, miRow & ~15, miCol & ~15) + Av1Mi.CdefStrength;
            if (mi[cdefAt] < 0) mi[cdefAt] = Av1SymbolGpu.ReadLiteral(ref r, d, st[fm + Av1FrameMeta.CdefBits]);
        }

        // read_delta_q_params
        int qIndex = st[ts + Av1TileState.CurrentQIndex];
        int deltaLfPacked = 0;
        if (st[fm + Av1FrameMeta.DeltaQPresent] != 0)
        {
            bool first = (miCol & (mib - 1)) == 0 && (miRow & (mib - 1)) == 0;
            int sbSize = st[fm + Av1FrameMeta.Sb128] != 0 ? Block128x128 : Block64x64;
            if ((bsize != sbSize || skip == 0) && first)
            {
                int reducedDq = ReadDeltaValue(ref r, d, ctx, cx + Av1ContextLayout.DeltaQCdf, upd);
                qIndex += reducedDq * st[fm + Av1FrameMeta.DeltaQRes];
                qIndex = qIndex < 1 ? 1 : (qIndex > 255 ? 255 : qIndex);
                st[ts + Av1TileState.CurrentQIndex] = qIndex;
                if (st[fm + Av1FrameMeta.DeltaLfPresent] != 0)
                {
                    int res = st[fm + Av1FrameMeta.DeltaLfRes];
                    if (st[fm + Av1FrameMeta.DeltaLfMulti] != 0)
                    {
                        int count = numPlanes > 1 ? 4 : 2;
                        for (int id = 0; id < count; id++)
                        {
                            int v = st[ts + Av1TileState.DeltaLfMulti + id] + ReadDeltaValue(ref r, d, ctx, cx + Av1ContextLayout.DeltaLfMultiCdf + id * 5, upd) * res;
                            v = v < -63 ? -63 : (v > 63 ? 63 : v);
                            st[ts + Av1TileState.DeltaLfMulti + id] = v;
                        }
                    }
                    else
                    {
                        int v = st[ts + Av1TileState.DeltaLfFromBase] + ReadDeltaValue(ref r, d, ctx, cx + Av1ContextLayout.DeltaLfCdf, upd) * res;
                        v = v < -63 ? -63 : (v > 63 ? 63 : v);
                        st[ts + Av1TileState.DeltaLfFromBase] = v;
                    }
                }
            }
            if (st[fm + Av1FrameMeta.DeltaLfMulti] != 0)
                for (int id = 0; id < 4; id++) deltaLfPacked |= (st[ts + Av1TileState.DeltaLfMulti + id] & 0xFF) << (8 * id);
            else deltaLfPacked = st[ts + Av1TileState.DeltaLfFromBase];
        }

        // read_is_inter_block, and an inter block's mode info (read_inter_block_mode_info)
        bool isInterBlock = interFrame && (skipMode != 0 || ReadIsInter(ref r, d, ctx, cx, upd, st, fm, mi, aboveMi, leftMi, segment));
        int rf0 = 0, rf1 = -1, interMode = 0, mv0 = 0, mv1 = 0, interp = 0, motionMode = 0, compType = 0, compIdx = 1, interIntra = 0;
        // intra frames with allow_intrabc: read_intrabc_info (a block copied from the frame itself, bilinear for chroma)
        bool useIntrabc = false;
        if (!interFrame && st[fm + Av1FrameMeta.AllowIntrabc] != 0)
        {
            useIntrabc = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.IntrabcCdf, upd) != 0;
            if (useIntrabc)
            {
                mv0 = ReadIntrabcDv(ref r, d, ctx, cx, upd, tab, st, fm, mi, loc, miRow, miCol, bsize, partition, up, leftAv,
                    tileRow0, tileCol0, TileRowEnd(st, fm, tileRow0), TileColEnd(st, fm, tileCol0));
                interp = 3 | (3 << 16);   // BILINEAR
            }
        }
        bool interTx = isInterBlock || useIntrabc;   // transform size / type and coefficients as an inter block
        if (isInterBlock)
        {
            ReadInterBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, loc, aboveMi, leftMi, miRow, miCol, bsize, partition, segment,
                skipMode != 0, up, leftAv, tileRow0, tileCol0, TileRowEnd(st, fm, tileRow0), TileColEnd(st, fm, tileCol0),
                out rf0, out rf1, out interMode, out mv0, out mv1, out interp, out motionMode, out compType, out compIdx, out interIntra);
        }

        // y mode (get_y_mode_cdf: above / left modes, DC outside the tile; inter frames: y_mode_cdf[size group])
        int aMode = aboveMi >= 0 ? mi[aboveMi + Av1Mi.YMode] : DcPred;
        int lMode = leftMi >= 0 ? mi[leftMi + Av1Mi.YMode] : DcPred;
        int actx = T(tab, Av1Tables.IntraModeContext, aMode), lctx = T(tab, Av1Tables.IntraModeContext, lMode);
        int yMode;
        if (isInterBlock) yMode = interMode;
        else if (useIntrabc) yMode = DcPred;
        else if (interFrame) yMode = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.YModeCdf + T(tab, Av1Tables.SizeGroupLookup, bsize) * 14, 13, upd);
        else yMode = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.KfYCdf + (actx * 5 + lctx) * 14, 13, upd);
        bool angleOk = bsize >= Block8x8;
        int angleY = 0, angleUv = 0;
        if (angleOk && yMode >= VPred && yMode <= D67Pred)
            angleY = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.AngleDeltaCdf + (yMode - VPred) * 8, 7, upd) - 3;
        int uvMode = 0, cfl = 0;
        if (!interTx && numPlanes > 1 && chromaRef)
        {
            bool cflAllowed = CflAllowed(tab, st, fm, bsize, segment, ssx, ssy);
            int cflIdx = cflAllowed ? 1 : 0;
            uvMode = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.UvModeCdf + (cflIdx * 13 + yMode) * 15, 14 - (cflAllowed ? 0 : 1), upd);
            if (uvMode == UvCflPred)
            {
                int joint = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.CflSignCdf, 8, upd);
                int signU = (joint + 1) / 3, signV = (joint + 1) % 3;   // CFL_SIGN_U / CFL_SIGN_V
                int idx = 0;
                if (signU != 0)
                {
                    int ctxU = (signU - 1) * 3 + signV;                 // CFL_CONTEXT_U
                    idx = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.CflAlphaCdf + ctxU * 17, 16, upd) << 4;
                }
                if (signV != 0)
                {
                    int ctxV = (signV - 1) * 3 + signU;                 // CFL_CONTEXT_V
                    idx += Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.CflAlphaCdf + ctxV * 17, 16, upd);
                }
                cfl = idx | (joint << 8);
            }
            int uvY = UvToY(uvMode);
            if (angleOk && uvY >= VPred && uvY <= D67Pred)
                angleUv = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.AngleDeltaCdf + (uvY - VPred) * 8, 7, upd) - 3;
        }

        // palette (av1_allow_palette)
        int pal = 0;
        if (!interTx && st[fm + Av1FrameMeta.AllowScreenContentTools] != 0 && bsize >= Block8x8
            && T(tab, Av1Tables.BlockSizeWide, bsize) <= 64 && T(tab, Av1Tables.BlockSizeHigh, bsize) <= 64)
            pal = ReadPaletteModeInfo(ref r, d, ctx, cx, upd, tab, st, fm, mi, aboveMi, leftMi, miRow, miCol, bsize, yMode, uvMode, chromaRef,
                loc, LCache, LCached);   // one view and offsets: WGSL rejects aliased pointer arguments

        // filter intra (av1_filter_intra_allowed)
        int filterIntra = 0;
        if (!useIntrabc && st[fm + Av1FrameMeta.EnableFilterIntra] != 0 && yMode == DcPred && (pal & 0xFF) == 0
            && T(tab, Av1Tables.BlockSizeWide, bsize) <= 32 && T(tab, Av1Tables.BlockSizeHigh, bsize) <= 32)
        {
            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.FilterIntraCdfs + bsize * 3, upd) != 0)
                filterIntra = 1 | (Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.FilterIntraModeCdf, 5, upd) << 1);
        }

        // the block's mode info into every 4x4 it covers (set_offsets: xd->mi of all of them is the block's mbmi)
        for (int y = 0; y < yMis; y++)
            for (int x = 0; x < xMis; x++)
            {
                int c = MiAt(st, fm, miRow + y, miCol + x);
                mi[c + Av1Mi.BSize] = bsize + 1;
                mi[c + Av1Mi.YMode] = yMode;
                mi[c + Av1Mi.UvMode] = uvMode;
                mi[c + Av1Mi.Segment] = segment;
                mi[c + Av1Mi.Skip] = skip;
                mi[c + Av1Mi.AngleDelta] = (angleY + 3) | ((angleUv + 3) << 4);
                mi[c + Av1Mi.Cfl] = cfl;
                mi[c + Av1Mi.PaletteSize] = pal;
                mi[c + Av1Mi.FilterIntra] = filterIntra;
                mi[c + Av1Mi.RefFrame] = rf0;      // INTRA_FRAME 0 for intra blocks
                mi[c + Av1Mi.RefFrame1] = rf1;     // NONE_FRAME -1, INTRA_FRAME 0 (inter-intra), or a second reference
                mi[c + Av1Mi.Mv0] = mv0;
                mi[c + Av1Mi.Mv1] = mv1;
                mi[c + Av1Mi.SkipMode] = skipMode;
                mi[c + Av1Mi.InterpFilter] = interp;
                mi[c + Av1Mi.MotionMode] = motionMode;
                mi[c + Av1Mi.CompType] = compType;
                mi[c + Av1Mi.CompIdx] = compIdx;
                mi[c + Av1Mi.InterIntra] = interIntra;
                mi[c + Av1Mi.SegPredicted] = segPredicted;
                mi[c + Av1Mi.IntraBc] = useIntrabc ? 1 : 0;
                mi[c + Av1Mi.QIndex] = qIndex;
                mi[c + Av1Mi.DeltaLf] = deltaLfPacked;
                mi[c + Av1Mi.Origin] = (miRow << 16) | miCol;
                mi[c + Av1Mi.Partition] = partition;
            }

        // the frame's MV field (av1_read_mode_info: av1_copy_frame_mvs / intra_copy_frame_mvs)
        CopyFrameMvs(st, fm, miRow, miCol, xMis, yMis, !interFrame, rf0, rf1, mv0, mv1);

        // palette color maps (av1_visit_palette)
        if ((pal & 0xFF) != 0)
            ParseColorMap(ref r, d, ctx, cx, upd, tab, st, fm, miRow, miCol, bsize, 0, pal & 0xFF, toRight, toBottom, loc);
        if (chromaRef && (pal >> 8) != 0)
            ParseColorMap(ref r, d, ctx, cx, upd, tab, st, fm, miRow, miCol, bsize, 1, pal >> 8, toRight, toBottom, loc);

        bool lossless = st[fm + Av1FrameMeta.Lossless + segment] != 0;
        int txSize;
        if (interTx)
        {
            txSize = ReadInterTxSize(ref r, d, ctx, cx, upd, tab, st, fm, mi, aboveRow, aw, left, miRow, miCol, bsize, skip, lossless, toRight, toBottom);
            for (int y = 0; y < yMis; y++)
                for (int x = 0; x < xMis; x++) mi[MiAt(st, fm, miRow + y, miCol + x) + Av1Mi.TxSize] = txSize;
        }
        else
        {
        // read_tx_size (intra: TX_MODE_SELECT reads a depth)
        int maxRect = T(tab, Av1Tables.MaxTxsizeRectLookup, bsize);
        if (lossless) txSize = 0;
        else if (bsize > Block4x4)
        {
            int txMode = st[fm + Av1FrameMeta.TxMode];
            if (txMode == 2)
            {
                int maxW = T(tab, Av1Tables.TxSizeWide, maxRect), maxH = T(tab, Av1Tables.TxSizeHigh, maxRect);
                int above = st[aboveRow + Av1Above.Txfm * aw + miCol] >= maxW ? 1 : 0;
                int lft = st[left + Av1Left.Txfm + (miRow & 31)] >= maxH ? 1 : 0;
                // get_tx_size_context: an inter neighbour counts by its block size
                if (up && IsInter(mi, aboveMi)) above = T(tab, Av1Tables.BlockSizeWide, mi[aboveMi + Av1Mi.BSize] - 1) >= maxW ? 1 : 0;
                if (leftAv && IsInter(mi, leftMi)) lft = T(tab, Av1Tables.BlockSizeHigh, mi[leftMi + Av1Mi.BSize] - 1) >= maxH ? 1 : 0;
                int tctx = up && leftAv ? above + lft : (up ? above : (leftAv ? lft : 0));
                int cat = TxSizeCat(bsize);
                int maxDepth = bsize <= 3 ? (bsize == 0 ? 0 : 1) : 2;   // bsize_to_max_depth
                int depth = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.TxSizeCdf + (cat * 3 + tctx) * 4, maxDepth + 1, upd);
                txSize = maxRect;
                for (int k = 0; k < depth; k++) txSize = T(tab, Av1Tables.SubTxSizeMap, txSize);
            }
            else
            {
                int largest = T(tab, Av1Tables.TxModeToBiggestTxSize, txMode);
                txSize = T(tab, Av1Tables.TxsizeSqrMap, maxRect) <= largest ? maxRect : largest;
            }
        }
        else txSize = maxRect;
        // set_txfm_ctxs (intra: never the skip form)
        int txW = T(tab, Av1Tables.TxSizeWide, txSize), txH = T(tab, Av1Tables.TxSizeHigh, txSize);
        for (int i = 0; i < bw4; i++) st[aboveRow + Av1Above.Txfm * aw + miCol + i] = txW;
        for (int i = 0; i < bh4; i++) st[left + Av1Left.Txfm + ((miRow + i) & 31)] = txH;
        for (int y = 0; y < yMis; y++)
            for (int x = 0; x < xMis; x++) mi[MiAt(st, fm, miRow + y, miCol + x) + Av1Mi.TxSize] = txSize;

        }

        // dequantizers of this block (parse_decode_block with delta q: av1_get_qindex on the current qindex)
        int segQ = qIndex;
        if (segEnabled && (st[fm + Av1FrameMeta.SegFeatureMask + segment] & 1) != 0)
        {
            segQ = qIndex + st[fm + Av1FrameMeta.SegFeatureData + segment * 8];
            segQ = segQ < 0 ? 0 : (segQ > 255 ? 255 : segQ);
        }
        if (st[fm + Av1FrameMeta.DeltaQPresent] == 0) segQ = st[fm + Av1FrameMeta.SegQIndex + segment];

        // av1_reset_entropy_context for a skipped block
        int nplanes = chromaRef ? numPlanes : 1;
        if (skip != 0)
        {
            for (int p = 0; p < nplanes; p++)
            {
                int pb = PlaneBsize(tab, bsize, p, ssx, ssy);
                int w = T(tab, Av1Tables.MiSizeWide, pb), h = T(tab, Av1Tables.MiSizeHigh, pb);
                int aAt = aboveRow + (Av1Above.EntropyY + p) * aw + (p > 0 ? (miCol >> ssx) : miCol);
                int lAt = left + Av1Left.EntropyY + p * 32 + (p > 0 ? ((miRow & 31) >> ssy) : (miRow & 31));
                for (int i = 0; i < w; i++) st[aAt + i] = 0;
                for (int i = 0; i < h; i++) st[lAt + i] = 0;
            }
        }

        if (interTx)
        {
            // inter-intra (dec_build_inter_predictor: each plane's intra part blended before any residual) and intrabc (the
            // copy from the frame itself): a record per plane ahead of the block's transform blocks, replayed in decode order
            if ((isInterBlock && rf1 == 0) || useIntrabc)
            {
                int ssxI = st[fm + Av1FrameMeta.SsX], ssyI = st[fm + Av1FrameMeta.SsY];
                for (int plane = 0; plane < (chromaRef ? st[fm + Av1FrameMeta.NumPlanes] : 1); plane++)
                {
                    int k = st[ts + Av1TileState.TxBase] + st[ts + Av1TileState.TxCount];
                    st[ts + Av1TileState.TxCount] += 1;
                    int rec = k * Av1TxRec.Stride;
                    int pRow = plane > 0 ? miRow >> ssyI : miRow, pCol = plane > 0 ? miCol >> ssxI : miCol;
                    txr[rec + Av1TxRec.PlaneRowCol] = plane | (pRow << 2) | (pCol << 17);
                    txr[rec + Av1TxRec.SizeType] = Av1TxRec.Valid | Av1TxRec.BlockPred;
                    txr[rec + Av1TxRec.Mi] = here;
                    txr[rec + Av1TxRec.Eob] = -1;
                }
            }
            // decode_token_recon_block, inter: the var-tx walk (a skipped inter block has no transform blocks)
            if (skip == 0)
                DecodeInterCoeffs(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, here,
                    bsize, chromaRef, lossless, st[fm + Av1FrameMeta.ReducedTxSet], segQ, st[fm + Av1FrameMeta.SegQIndex + segment],
                    st[fm + Av1FrameMeta.BitDepth], toRight, toBottom);
            return;
        }
        // decode_token_recon_block (intra): 64x64 units, planes, transform blocks in raster order
        int bitDepth = st[fm + Av1FrameMeta.BitDepth];
        int maxBlocksWide = (T(tab, Av1Tables.BlockSizeWide, bsize) + (toRight < 0 ? toRight >> 3 : 0)) >> 2;
        int maxBlocksHigh = (T(tab, Av1Tables.BlockSizeHigh, bsize) + (toBottom < 0 ? toBottom >> 3 : 0)) >> 2;
        int muW = maxBlocksWide < 16 ? maxBlocksWide : 16, muH = maxBlocksHigh < 16 ? maxBlocksHigh : 16;
        int reduced = st[fm + Av1FrameMeta.ReducedTxSet];
        for (int row = 0; row < maxBlocksHigh; row += muH)
            for (int col = 0; col < maxBlocksWide; col += muW)
                for (int plane = 0; plane < numPlanes; ++plane)
                {
                    if (plane != 0 && !chromaRef) break;
                    int psx = plane > 0 ? ssx : 0, psy = plane > 0 ? ssy : 0;
                    int pb = PlaneBsize(tab, bsize, plane, ssx, ssy);
                    int tx = lossless ? 0 : (plane == 0 ? txSize : MaxUvTxSize(tab, bsize, ssx, ssy));
                    int stepr = T(tab, Av1Tables.TxSizeHighUnit, tx), stepc = T(tab, Av1Tables.TxSizeWideUnit, tx);
                    int rowsEnd = muH + row < maxBlocksHigh ? muH + row : maxBlocksHigh;
                    int colsEnd = muW + col < maxBlocksWide ? muW + col : maxBlocksWide;
                    int unitH = (rowsEnd + (1 << psy) - 1) >> psy;   // ROUND_POWER_OF_TWO
                    int unitW = (colsEnd + (1 << psx) - 1) >> psx;
                    // the plane's 4x4 position of the block (chroma: the 4:2:0 reference block's)
                    int pRow = plane > 0 ? (miRow >> psy) : miRow;
                    int pCol = plane > 0 ? (miCol >> psx) : miCol;
                    int pbw = (T(tab, Av1Tables.BlockSizeWide, pb) + (toRight < 0 ? toRight >> (3 + psx) : 0)) >> 2;   // max_block_wide(plane_bsize)
                    int pbh = (T(tab, Av1Tables.BlockSizeHigh, pb) + (toBottom < 0 ? toBottom >> (3 + psy) : 0)) >> 2;
                    for (int br = row >> psy; br < unitH; br += stepr)
                        for (int bc = col >> psx; bc < unitW; bc += stepc)
                            DecodeTxBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left,
                                miRow, miCol, here, plane, pRow, pCol, br, bc, tx, pb, pbw, pbh, skip, lossless, reduced,
                                yMode, uvMode, filterIntra, segQ, st[fm + Av1FrameMeta.SegQIndex + segment], bitDepth, toRight, toBottom, false);
                }
    }

    private static int UvToY(int uvMode) => uvMode == UvCflPred ? DcPred : uvMode;   // get_uv_mode: UV modes 0..12 equal the Y ones

    private static int TxSizeCat(int bsize)
    {
        // bsize_to_tx_size_cat: depth table - 1
        if (bsize <= 0) return -1;
        if (bsize <= 3) return 0;
        if (bsize <= 6) return 1;
        if (bsize <= 9) return 2;
        if (bsize <= 15) return 3;
        if (bsize <= 17) return 1;   // 4x16, 16x4
        if (bsize <= 19) return 2;   // 8x32, 32x8
        return 3;                    // 16x64, 64x16
    }

    private static int PlaneBsize(ArrayView<int> tab, int bsize, int plane, int ssx, int ssy)
        => plane == 0 ? bsize : T(tab, Av1Tables.SsSizeLookup, bsize * 4 + ssx * 2 + ssy);

    /// <summary>av1_get_max_uv_txsize.</summary>
    private static int MaxUvTxSize(ArrayView<int> tab, int bsize, int ssx, int ssy)
        => AdjustedTxSize(T(tab, Av1Tables.MaxTxsizeRectLookup, PlaneBsize(tab, bsize, 1, ssx, ssy)));

    /// <summary>is_cfl_allowed.</summary>
    private static bool CflAllowed(ArrayView<int> tab, ArrayView<int> st, int fm, int bsize, int segment, int ssx, int ssy)
    {
        if (st[fm + Av1FrameMeta.Lossless + segment] != 0)
            return PlaneBsize(tab, bsize, 1, ssx, ssy) == 0;   // BLOCK_4X4
        return T(tab, Av1Tables.BlockSizeWide, bsize) <= 32 && T(tab, Av1Tables.BlockSizeHigh, bsize) <= 32;
    }

    /// <summary>read_delta_qindex / read_delta_lflevel: the symbol, then the long form above DELTA_*_SMALL (3).</summary>
    private static int ReadDeltaValue(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cdf, int upd)
    {
        int abs = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cdf, 4, upd);
        if (abs >= 3)
        {
            int remBits = Av1SymbolGpu.ReadLiteral(ref r, d, 3) + 1;
            int thr = (1 << remBits) + 1;
            abs = Av1SymbolGpu.ReadLiteral(ref r, d, remBits) + thr;
        }
        int sign = abs != 0 ? Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u) : 1;
        return sign != 0 ? -abs : abs;
    }

    /// <summary>read_intra_segment_id with av1_get_spatial_seg_pred and av1_neg_deinterleave.</summary>
    private static int ReadIntraSegmentId(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd,
        ArrayView<int> st, int fm, ArrayView<int> mi, int miRow, int miCol, bool up, bool leftAv, int skip)
    {
        int ul = -1, u = -1, l = -1;
        if (up && leftAv) ul = mi[MiAt(st, fm, miRow - 1, miCol - 1) + Av1Mi.Segment];
        if (up) u = mi[MiAt(st, fm, miRow - 1, miCol) + Av1Mi.Segment];
        if (leftAv) l = mi[MiAt(st, fm, miRow, miCol - 1) + Av1Mi.Segment];
        int cdfNum;
        if (ul < 0) cdfNum = 0;
        else if (ul == u && ul == l) cdfNum = 2;
        else if (ul == u || ul == l || u == l) cdfNum = 1;
        else cdfNum = 0;
        int pred;
        if (u < 0) pred = l < 0 ? 0 : l;
        else if (l < 0) pred = u;
        else pred = ul == u ? u : l;
        if (skip != 0) return pred;
        int coded = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.SegSpatialPredSegCdf + cdfNum * 9, 8, upd);
        int max = st[fm + Av1FrameMeta.LastActiveSegId] + 1;
        int seg = NegDeinterleave(coded, pred, max);
        if (seg < 0 || seg >= max) { SetError(st, fm, Av1DecodeError.BadSegmentId); seg = 0; }
        return seg;
    }

    private static int NegDeinterleave(int diff, int rf, int max)
    {
        if (rf == 0) return diff;
        if (rf >= max - 1) return max - diff - 1;
        if (2 * rf < max)
        {
            if (diff <= 2 * rf) return (diff & 1) != 0 ? rf + ((diff + 1) >> 1) : rf - (diff >> 1);
            return diff;
        }
        if (diff <= 2 * (max - rf - 1)) return (diff & 1) != 0 ? rf + ((diff + 1) >> 1) : rf - (diff >> 1);
        return max - (diff + 1);
    }

    /// <summary>av1_decode_palette_tokens for one plane (0 = Y, 1 = UV) of the block.</summary>
    private static void ParseColorMap(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, int miRow, int miCol, int bsize, int plane, int n, int toRight, int toBottom, ArrayView<int> loc)
    {
        int ssx = plane > 0 ? st[fm + Av1FrameMeta.SsX] : 0, ssy = plane > 0 ? st[fm + Av1FrameMeta.SsY] : 0;
        int bwPx = T(tab, Av1Tables.BlockSizeWide, bsize), bhPx = T(tab, Av1Tables.BlockSizeHigh, bsize);
        int blockRows = toBottom >= 0 ? bhPx : (toBottom >> 3) + bhPx;
        int blockCols = toRight >= 0 ? bwPx : (toRight >> 3) + bwPx;
        int pw = bwPx >> ssx, ph = bhPx >> ssy;
        int sub8x = plane > 0 && pw < 4 ? 1 : 0, sub8y = plane > 0 && ph < 4 ? 1 : 0;
        int width = pw + 2 * sub8x, height = ph + 2 * sub8y;
        int rows = (blockRows >> ssy) + 2 * sub8y, cols = (blockCols >> ssx) + 2 * sub8x;
        int mapStride = st[fm + Av1FrameMeta.MiCols] * 4;
        int planeArea = mapStride * st[fm + Av1FrameMeta.MiRows] * 4;
        int mapAt = st[fm + Av1FrameMeta.ColorMapAt] + plane * planeArea + ((miRow * 4) >> ssy) * mapStride + ((miCol * 4) >> ssx);
        ReadColorMap(ref r, d, ctx, cx, upd, tab, st, mapAt, mapStride, plane, n, width, height, rows, cols, loc.SubView(LOrder, 16));
    }

    /// <summary>One transform block: its coefficients (unless the block is skipped) and its record for reconstruction.</summary>
    private static void DecodeTxBlock(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> coef, ArrayView<int> txr, ArrayView<int> loc,
        int ts, int aboveRow, int aw, int left, int miRow, int miCol, int here, int plane, int pRow, int pCol, int br, int bc,
        int tx, int planeBsize, int pbw, int pbh, int skip, bool lossless, int reduced, int yMode, int uvMode, int filterIntra,
        int segQ, int frameSegQ, int bitDepth, int toRight, int toBottom, bool inter)
    {
        int ssx = plane > 0 ? st[fm + Av1FrameMeta.SsX] : 0, ssy = plane > 0 ? st[fm + Av1FrameMeta.SsY] : 0;
        int txType = 0;
        int eob = 0;
        int coefAt = st[ts + Av1TileState.CoefBase] + st[ts + Av1TileState.CoefCount];
        if (skip == 0)
        {
            int aAt = aboveRow + (Av1Above.EntropyY + plane) * aw + pCol + bc;
            int lAt = left + Av1Left.EntropyY + plane * 32 + ((pRow + br) & (plane > 0 ? (31 >> ssy) : 31));
            int txbCtx = TxbCtx(tab, st, aAt, lAt, planeBsize, tx, plane);
            // the transform type: luma reads it (after all_zero, inside read_coeffs_txb), chroma derives it
            int sqrUp = T(tab, Av1Tables.TxsizeSqrUpMap, tx);
            int setType = ExtTxSetType(tab, tx, reduced, inter);
            if (plane == 0)
            {
                // all_zero comes first: peek it through ReadCoeffsTxb's own read by passing a pending type of -1
                txType = ReadLumaTxTypeAndCoeffs(ref r, d, ctx, cx, upd, tab, st, fm, coef, coefAt, loc, tx, txbCtx, lossless,
                    reduced, setType, yMode, filterIntra, segQ, frameSegQ, bitDepth, out eob, out int cul, inter);
                SetEntropyContexts(st, aAt, lAt, tab, tx, cul, toRight, toBottom, pbw, pbh, bc, br);
            }
            else
            {
                if (lossless || sqrUp > 3) txType = 0;
                else
                {
                    // intra: from the uv mode; inter: the luma transform type at the co-located 4x4 (av1_get_tx_type)
                    txType = inter ? mi[MiAt(st, fm, miRow + (br << ssy), miCol + (bc << ssx)) + Av1Mi.TxType]
                        : T(tab, Av1Tables.UvModeToTxType, uvMode);
                    if (T(tab, Av1Tables.ExtTxUsed, setType * 16 + txType) == 0) txType = 0;
                }
                int dqDc = DcQ(tab, segQ, plane == 1 ? st[fm + Av1FrameMeta.DeltaQUDc] : st[fm + Av1FrameMeta.DeltaQVDc], bitDepth);
                int dqAc = AcQ(tab, segQ, plane == 1 ? st[fm + Av1FrameMeta.DeltaQUAc] : st[fm + Av1FrameMeta.DeltaQVAc], bitDepth);
                int cul = ReadCoeffsTxb(ref r, d, ctx, cx, upd, tab, coef, coefAt, loc, tx, plane, txbCtx, txType, dqDc, dqAc, bitDepth, out eob);
                SetEntropyContexts(st, aAt, lAt, tab, tx, cul, toRight, toBottom, pbw, pbh, bc, br);
            }
            if (eob > 0)
                st[ts + Av1TileState.CoefCount] += T(tab, Av1Tables.TxSizeWide, tx) * T(tab, Av1Tables.TxSizeHigh, tx);
        }
        if (plane == 0)
        {
            // tx_type_map / tx_skip over the transform block's 4x4s (inside the frame)
            int wU = T(tab, Av1Tables.TxSizeWideUnit, tx), hU = T(tab, Av1Tables.TxSizeHighUnit, tx);
            int miRows = st[fm + Av1FrameMeta.MiRows], miCols = st[fm + Av1FrameMeta.MiCols];
            for (int y = 0; y < hU; y++)
                for (int x = 0; x < wU; x++)
                {
                    int rr = miRow + br + y, cc = miCol + bc + x;
                    if (rr >= miRows || cc >= miCols) continue;
                    int c = MiAt(st, fm, rr, cc);
                    mi[c + Av1Mi.TxType] = txType;
                    mi[c + Av1Mi.TxSkip] = eob == 0 ? 1 : 0;
                }
        }
        // the record the reconstruction replays
        int k = st[ts + Av1TileState.TxBase] + st[ts + Av1TileState.TxCount];
        st[ts + Av1TileState.TxCount] += 1;
        int rec = k * Av1TxRec.Stride;
        txr[rec + Av1TxRec.PlaneRowCol] = plane | ((pRow + br) << 2) | ((pCol + bc) << 17);
        txr[rec + Av1TxRec.SizeType] = tx | (txType << 8) | (eob > 0 ? Av1TxRec.NonZero : 0) | Av1TxRec.Valid | (lossless ? Av1TxRec.Lossless : 0);
        txr[rec + Av1TxRec.Mi] = here;
        txr[rec + Av1TxRec.Eob] = eob > 0 ? coefAt : -1;
    }

    private static int DcQ(ArrayView<int> tab, int q, int delta, int bitDepth)
    {
        int i = q + delta;
        i = i < 0 ? 0 : (i > 255 ? 255 : i);
        return tab[Av1Tables.DcQ + ((bitDepth - 8) >> 1) * 256 + i];
    }

    private static int AcQ(ArrayView<int> tab, int q, int delta, int bitDepth)
    {
        int i = q + delta;
        i = i < 0 ? 0 : (i > 255 ? 255 : i);
        return tab[Av1Tables.AcQ + ((bitDepth - 8) >> 1) * 256 + i];
    }

    /// <summary>av1_get_ext_tx_set_type (intra).</summary>
    private static int ExtTxSetType(ArrayView<int> tab, int tx, int reduced, bool inter)
    {
        int sqrUp = T(tab, Av1Tables.TxsizeSqrUpMap, tx);
        if (sqrUp > 3) return 0;                 // EXT_TX_SET_DCTONLY
        if (sqrUp == 3) return inter ? 1 : 0;    // 32x32: inter EXT_TX_SET_DCT_IDTX, intra DCT only
        if (reduced != 0) return inter ? 1 : 2;  // EXT_TX_SET_DCT_IDTX / EXT_TX_SET_DTT4_IDTX
        int sqr = T(tab, Av1Tables.TxsizeSqrMap, tx);
        return T(tab, Av1Tables.ExtTxSetLookup, (inter ? 1 : 0) * 2 + (sqr == 2 ? 1 : 0));
    }

    /// <summary>
    /// A luma transform block: all_zero, then (when coded) av1_read_tx_type and the coefficients with that type's scan.
    /// Returns the transform type (DCT_DCT for an all-zero block or where none is coded).
    /// </summary>
    private static int ReadLumaTxTypeAndCoeffs(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, ArrayView<int> coef, int coefAt, ArrayView<int> loc, int tx, int txbCtx, bool lossless,
        int reduced, int setType, int yMode, int filterIntra, int segQ, int frameSegQ, int bitDepth, out int eob, out int cul, bool inter)
    {
        eob = 0;
        cul = 0;
        int txsCtx = (T(tab, Av1Tables.TxsizeSqrMap, tx) + T(tab, Av1Tables.TxsizeSqrUpMap, tx) + 1) >> 1;
        // read_coeffs_txb's all_zero, then av1_read_tx_type, then the rest (libaom's order)
        int skipCtx = txbCtx & 0xFF;
        int allZeroAt = cx + Av1ContextLayout.TxbSkipCdf + (txsCtx * 13 + skipCtx) * 3;
        int allZero = Av1SymbolGpu.ReadBool(ref r, d, ctx, allZeroAt, upd);
        if (allZero != 0) return 0;
        int txType = 0;
        int sqrUp = T(tab, Av1Tables.TxsizeSqrUpMap, tx);
        if (frameSegQ != 0)   // av1_read_tx_type: xd->qindex[segment] (the frame's, not the delta-q one)
        {
            int numTypes = T(tab, Av1Tables.NumExtTxSet, setType);
            if (numTypes > 1)
            {
                int eset = T(tab, Av1Tables.ExtTxSetIndex, (inter ? 1 : 0) * 6 + setType);
                int sqr = T(tab, Av1Tables.TxsizeSqrMap, tx);
                int sym;
                if (inter)
                    sym = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.InterExtTxCdf + (eset * 4 + sqr) * 17, numTypes, upd);
                else
                {
                    int mode = (filterIntra & 1) != 0 ? T(tab, Av1Tables.FimodeToIntradir, filterIntra >> 1) : yMode;
                    sym = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.IntraExtTxCdf + ((eset * 4 + sqr) * 13 + mode) * 17, numTypes, upd);
                }
                txType = T(tab, Av1Tables.ExtTxInv, setType * 16 + sym);
            }
        }
        if (lossless || sqrUp > 3) txType = 0;   // av1_get_tx_type
        int dqDc = DcQ(tab, segQ, st[fm + Av1FrameMeta.DeltaQYDc], bitDepth);
        int dqAc = AcQ(tab, segQ, 0, bitDepth);
        cul = ReadCoeffsTxbAfterSkip(ref r, d, ctx, cx, upd, tab, coef, coefAt, loc, tx, 0, txbCtx, txType, dqDc, dqAc, bitDepth, out eob);
        return txType;
    }

    /// <summary>av1_set_entropy_contexts (cul_level, clipped at the right / bottom frame edges).</summary>
    private static void SetEntropyContexts(ArrayView<int> st, int aAt, int lAt, ArrayView<int> tab, int tx, int cul,
        int toRight, int toBottom, int pbw, int pbh, int aoff, int loff)
    {
        int txsW = T(tab, Av1Tables.TxSizeWideUnit, tx), txsH = T(tab, Av1Tables.TxSizeHighUnit, tx);
        int aN = txsW;
        if (cul != 0 && toRight < 0) aN = txsW < pbw - aoff ? txsW : pbw - aoff;
        for (int i = 0; i < txsW; i++) st[aAt + i] = i < aN ? cul : 0;
        int lN = txsH;
        if (cul != 0 && toBottom < 0) lN = txsH < pbh - loff ? txsH : pbh - loff;
        for (int i = 0; i < txsH; i++) st[lAt + i] = i < lN ? cul : 0;
    }
}

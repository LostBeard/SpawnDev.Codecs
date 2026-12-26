// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 reconstruction kernels (Plans/PLAN-AV1-Decoder.md, phase 3). The inverse transforms do not depend on any pixel, so
// they run for every transform block of the frame at once (this kernel), turning each coded block's coefficients into its
// residual in place (Av1Itx); the intra prediction + residual add then runs in decode order per tile.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1ReconKernels
{
    /// <summary>Threads of the inverse transform launch (grid-stride over the records): scratch = Threads * Av1Itx.ScratchInts.</summary>
    public const int ItxThreads = 16384;

    /// <summary>
    /// Inverse transform of every coded transform block (grid-stride over <paramref name="count"/> records): the residual,
    /// in place of the coefficients (Av1TxRec: SizeType valid + nonzero; lossless: the 4x4 Walsh-Hadamard).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void InverseTransformKernel(
        Index1D thread, ArrayView<int> txr, ArrayView<int> coef, ArrayView<int> tab, ArrayView<int> scratch, int count, int bd)
    {
        int sAt = thread * Av1Itx.ScratchInts;
        for (int k = thread; k < count; k += ItxThreads)
        {
            // an if / else chain, no 'continue' (the WGSL structurizer duplicates the loop body at each early exit)
            int st = txr[k * Av1TxRec.Stride + Av1TxRec.SizeType];
            int at = txr[k * Av1TxRec.Stride + Av1TxRec.Eob];
            int tx = st & 31, type = (st >> 8) & 15;
            if ((st & Av1TxRec.Valid) == 0 || (st & Av1TxRec.NonZero) == 0) { }
            else if ((st & Av1TxRec.Lossless) != 0) Av1Itx.Iwht4x4(coef, at);
            else
            {
                int w = tab[Av1Tables.TxSizeWide + tx], h = tab[Av1Tables.TxSizeHigh + tx];
                Av1Itx.Inverse2d(coef, at, tx, w, h, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type], bd, scratch, sAt, 64);
            }
        }
    }

    /// <summary>
    /// One pass of motion_field_projection (av1_setup_motion_field; one thread: later blocks overwrite earlier ones in
    /// libaom's raster order): the start frame's MVs (slotMvs at srcAt, per 8x8: mv, ref_frame) projected onto this frame's
    /// field at TplAt. p (at pAt in st): start_to_current offset, dir, ref_offset[1..7].
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ProjectMotionFieldKernel(Index1D i, ArrayView<int> st, ArrayView<int> tab, ArrayView<int> slotMvs, int srcAt, int pAt)
    {
        if (i != 0) return;
        int miRows = st[Av1FrameMeta.MiRows], miCols = st[Av1FrameMeta.MiCols];
        int startToCur = st[pAt], dir = st[pAt + 1];
        if (dir == 2) startToCur = -startToCur;
        int mvsRows = (miRows + 1) >> 1, mvsCols = (miCols + 1) >> 1;
        int tplStride = Av1MvRef.TplStride(st);
        int tpl = st[Av1FrameMeta.TplAt];
        int absStart = startToCur < 0 ? -startToCur : startToCur;
        for (int br = 0; br < mvsRows; ++br)
            for (int bc = 0; bc < mvsCols; ++bc)
            {
                int at = srcAt + (br * mvsCols + bc) * 2;
                int refFrame = slotMvs[at + 1];
                if (refFrame <= 0) continue;
                int fwd = slotMvs[at];
                int off = st[pAt + 1 + refFrame];
                int absOff = off < 0 ? -off : off;
                if (!(absOff <= 31 && off > 0 && absStart <= 31)) continue;
                int mv = Av1MvRef.Projection(tab, fwd, startToCur, off);
                // get_block_position
                int r = Av1Mv.Row(mv), c = Av1Mv.Col(mv);
                int rowOffset = r >= 0 ? r >> 6 : -((-r) >> 6);
                int colOffset = c >= 0 ? c >> 6 : -((-c) >> 6);
                int row = (dir >> 1) == 1 ? br - rowOffset : br + rowOffset;
                int col = (dir >> 1) == 1 ? bc - colOffset : bc + colOffset;
                if (row < 0 || row >= (miRows >> 1) || col < 0 || col >= (miCols >> 1)) continue;
                int baseRow = (br >> 3) << 3, baseCol = (bc >> 3) << 3;
                if (row < baseRow || row >= baseRow + 8 || col < baseCol - 8 || col >= baseCol + 8 + 8) continue;
                int t = tpl + (row * tplStride + col) * 2;
                st[t] = fwd;
                st[t + 1] = off;
            }
    }

    /// <summary>
    /// Output packing, one thread per output byte: the cropped planes (int samples) into a tight buffer, Y then U then V,
    /// bps bytes a sample (little endian); uAt &lt; 0 = monochrome: grey chroma.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PackOutputKernel(Index1D i, ArrayView<int> src, ArrayView<byte> dst, int w, int h, int cw, int ch,
        int yAt, int uAt, int vAt, int yStride, int uvStride, int bps, int grey)
    {
        int s = i / bps, half = i - s * bps;
        int ySize = w * h, cSize = cw * ch;
        int v;
        if (s < ySize) v = src[yAt + (s / w) * yStride + s % w];
        else
        {
            s -= ySize;
            int plane = s < cSize ? uAt : vAt;
            if (s >= cSize) s -= cSize;
            v = uAt < 0 ? grey : src[plane + (s / cw) * uvStride + s % cw];
        }
        dst[i] = (byte)(half == 0 ? v : v >> 8);
    }

    /// <summary>Fills n ints of a buffer with a value (device-side initialisation).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FillKernel(Index1D i, ArrayView<int> buf, int at, int n, int value)
    {
        if (i < n) buf[at + i] = value;
    }

    /// <summary>av1_reset_cdf_symbol_counters over a context: thread k zeroes the k-th counter entry (Av1Tables.CdfCounters).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ResetCdfCountersKernel(Index1D k, ArrayView<int> ctx, ArrayView<int> tab)
    {
        if (k >= tab[Av1Tables.CdfCounters]) return;
        ctx[tab[Av1Tables.CdfCounters + 1 + k]] = 0;
    }

    private static int MiAt(ArrayView<int> st, int miRow, int miCol) => (miRow * st[Av1FrameMeta.MiStride] + miCol) * Av1Mi.Stride;

    internal static bool IsSmooth(int mode) => mode >= 9 && mode <= 11;   // SMOOTH, SMOOTH_V, SMOOTH_H (Y and UV numbering)

    /// <summary>
    /// Intra reconstruction of superblock row <paramref name="sbRow"/> of every tile (thread = tile): the tile's transform
    /// records of that row in decode order (from its cursor), each predicted (av1_predict_intra_block_facade: palette, CfL,
    /// filter intra, directional, DC / smooth / Paeth) and its residual added (highbd_clip_pixel_add).
    /// </summary>
    /// <summary>
    /// Intrabc (build_inter_predictors_8x8_and_bigger with the intrabc filter, decode order): the plane block copied from
    /// the frame's reconstruction at the block's DV (whole luma pixels; chroma may be half-pel: libaom's 2-tap
    /// av1_convolve_*_sr_intrabc). A 4-wide / 4-high chroma reference block predicts its group's chroma.
    /// </summary>
    private static void IntrabcPredict(ArrayView<int> fb, ArrayView<int> st, ArrayView<int> mi, ArrayView<int> tab, int here,
        int plane, int ssx, int ssy, int dst, int stride, int bMiRow, int bMiCol, int bsize, int miRows, int miCols, int bd)
    {
        int bw4 = tab[Av1Tables.MiSizeWide + bsize], bh4 = tab[Av1Tables.MiSizeHigh + bsize];
        int bwPx = bw4 * 4, bhPx = bh4 * 4;
        int rowStart = (bhPx == 4 && ssy != 0) ? -1 : 0, colStart = (bwPx == 4 && ssx != 0) ? -1 : 0;
        int preX = (bMiCol * 4 + 4 * colStart) >> ssx, preY = (bMiRow * 4 + 4 * rowStart) >> ssy;
        int pbw = bwPx >> ssx, pbh = bhPx >> ssy;
        pbw = pbw < 4 ? 4 : pbw;
        pbh = pbh < 4 ? 4 : pbh;
        int mv = mi[here + Av1Mi.Mv0];
        // clamp_mv_to_umv_border_sb
        int toLeft = -(bMiCol * 32), toRight = (miCols - bw4 - bMiCol) * 32, toTop = -(bMiRow * 32), toBottom = (miRows - bh4 - bMiRow) * 32;
        int spelLeft = (4 + pbw) << 4, spelRight = spelLeft - 16, spelTop = (4 + pbh) << 4, spelBottom = spelTop - 16;
        int mvr = (short)(Av1Mv.Row(mv) * (1 << (1 - ssy))), mvc = (short)(Av1Mv.Col(mv) * (1 << (1 - ssx)));
        int colMin = toLeft * (1 << (1 - ssx)) - spelLeft, colMax = toRight * (1 << (1 - ssx)) + spelRight;
        int rowMin = toTop * (1 << (1 - ssy)) - spelTop, rowMax = toBottom * (1 << (1 - ssy)) + spelBottom;
        mvc = mvc < colMin ? colMin : (mvc > colMax ? colMax : mvc);
        mvr = mvr < rowMin ? rowMin : (mvr > rowMax ? rowMax : mvr);
        bool needX = (mvc & 15) != 0, needY = (mvr & 15) != 0;
        int planeAt = st[Av1FrameMeta.PlaneAt + plane];
        int src = planeAt + (((preY << 4) + mvr) >> 4) * stride + (((preX << 4) + mvc) >> 4);
        // the block starts at (preX, preY), the record's dst at the chroma reference's own position
        int dst0 = planeAt + preY * stride + preX;
        int r0 = 3, r1 = 2 * 7 - 3;   // get_conv_params_no_round, single
        int range = bd + 7 - r0 + 2;
        if (range > 16) { r0 += range - 16; r1 -= range - 16; }
        int offsetBits = bd + 14 - r0;
        int max = (1 << bd) - 1;
        for (int y = 0; y < pbh; y++)
            for (int x = 0; x < pbw; x++)
            {
                int s0 = src + y * stride + x;
                int v;
                if (!needX && !needY) v = fb[s0];
                else if (needX && !needY)
                {
                    int res = (64 * (fb[s0] + fb[s0 + 1]) + ((1 << r0) >> 1)) >> r0;
                    v = (res + ((1 << (7 - r0)) >> 1)) >> (7 - r0);
                }
                else if (!needX) v = (fb[s0] + fb[s0 + stride] + 1) >> 1;
                else
                {
                    int im0 = ((1 << (bd + 6)) + 64 * (fb[s0] + fb[s0 + 1]) + ((1 << r0) >> 1)) >> r0;
                    int im1 = ((1 << (bd + 6)) + 64 * (fb[s0 + stride] + fb[s0 + stride + 1]) + ((1 << r0) >> 1)) >> r0;
                    int sum = (1 << offsetBits) + 64 * ((short)im0 + (short)im1);
                    int res = ((sum + ((1 << r1) >> 1)) >> r1) - ((1 << (offsetBits - r1)) + (1 << (offsetBits - r1 - 1)));
                    int bits = 14 - r0 - r1;
                    v = (res + ((1 << bits) >> 1)) >> bits;
                }
                fb[dst0 + y * stride + x] = v < 0 ? 0 : (v > max ? max : v);
            }
    }

    /// <summary>Scratch a tile: the intra predictor's, then an inter-intra block's inter prediction (32x32).</summary>
    public const int ReconScratchInts = Av1IntraPred.ScratchInts + 32 * 32;

    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ReconSbRowKernel(
        Index1D tile, ArrayView<int> fb, ArrayView<int> st, ArrayView<int> mi, ArrayView<int> coef, ArrayView<int> txr,
        ArrayView<int> tab, ArrayView<int> scratch, int sbRow)
    {
        int t = tile;
        int tileCols = st[Av1FrameMeta.TileCols];
        if (t >= tileCols * st[Av1FrameMeta.TileRows] || st[Av1FrameMeta.Error] != 0) return;
        int tileRow = t / tileCols, tileCol = t - tileRow * tileCols;
        int mibLog2 = st[Av1FrameMeta.MibSizeLog2];
        int rowStart = st[Av1FrameMeta.MiRowStarts + tileRow], rowEnd = st[Av1FrameMeta.MiRowStarts + tileRow + 1];
        int colStart = st[Av1FrameMeta.MiColStarts + tileCol], colEnd = st[Av1FrameMeta.MiColStarts + tileCol + 1];
        int sbMiRow = rowStart + (sbRow << mibLog2);
        if (sbMiRow >= rowEnd) return;
        int rowLimit = sbMiRow + (1 << mibLog2);
        int ts = st[Av1FrameMeta.TileStateAt] + t * Av1TileState.Stride;
        int k = sbRow == 0 ? st[ts + Av1TileState.TxBase] : st[ts + Av1TileState.ReconCursor];
        int end = st[ts + Av1TileState.TxBase] + st[ts + Av1TileState.TxCount];
        int sAt = t * ReconScratchInts;
        int miRows = st[Av1FrameMeta.MiRows], miCols = st[Av1FrameMeta.MiCols];
        int bd = st[Av1FrameMeta.BitDepth];
        int sbSize = st[Av1FrameMeta.Sb128] != 0 ? 15 : 12;
        bool edgeFilter = st[Av1FrameMeta.EnableIntraEdgeFilter] != 0;
        int ssxC = st[Av1FrameMeta.SsX], ssyC = st[Av1FrameMeta.SsY];
        for (; k < end; k++)
        {
            int rec = k * Av1TxRec.Stride;
            int here = txr[rec + Av1TxRec.Mi];
            int origin = mi[here + Av1Mi.Origin];
            int bMiRow = origin >> 16, bMiCol = origin & 0xFFFF;
            if (bMiRow >= rowLimit) break;
            int prc = txr[rec + Av1TxRec.PlaneRowCol];
            int sizeType = txr[rec + Av1TxRec.SizeType];
            int plane = prc & 3, row4 = (prc >> 2) & 0x7FFF, col4 = prc >> 17;
            int tx = sizeType & 31;
            int bsize = mi[here + Av1Mi.BSize] - 1;
            int ssx = plane > 0 ? ssxC : 0, ssy = plane > 0 ? ssyC : 0;
            int bw4 = tab[Av1Tables.MiSizeWide + bsize], bh4 = tab[Av1Tables.MiSizeHigh + bsize];
            int rowOff = row4 - (bMiRow >> ssy), colOff = col4 - (bMiCol >> ssx);
            int wpx = (bw4 * 4) >> ssx, hpx = (bh4 * 4) >> ssy;
            wpx = wpx < 4 ? 4 : wpx;
            hpx = hpx < 4 ? 4 : hpx;
            int mbRight = (miCols - bw4 - bMiCol) * 32, mbBottom = (miRows - bh4 - bMiRow) * 32;
            bool upAv = bMiRow > rowStart, leftAv = bMiCol > colStart;
            bool chromaUp = (ssyC != 0 && bh4 < 2) ? (bMiRow - 1) > rowStart : upAv;
            bool chromaLeft = (ssxC != 0 && bw4 < 2) ? (bMiCol - 1) > colStart : leftAv;
            int stride = st[Av1FrameMeta.PlaneStride + plane];
            int dst = st[Av1FrameMeta.PlaneAt + plane] + (row4 * 4) * stride + col4 * 4;
            int txw = tab[Av1Tables.TxSizeWide + tx], txh = tab[Av1Tables.TxSizeHigh + tx];
            int ang = mi[here + Av1Mi.AngleDelta];
            int mode, angleDelta, fim, pal;
            int uvMode = mi[here + Av1Mi.UvMode];
            if (plane == 0)
            {
                mode = mi[here + Av1Mi.YMode];
                angleDelta = ((ang & 15) - 3) * 3;   // ANGLE_STEP
                int fi = mi[here + Av1Mi.FilterIntra];
                fim = (fi & 1) != 0 ? fi >> 1 : -1;
                pal = mi[here + Av1Mi.PaletteSize] & 0xFF;
            }
            else
            {
                mode = uvMode == 13 ? 0 : uvMode;   // get_uv_mode: UV_CFL_PRED predicts DC first
                angleDelta = ((ang >> 4) - 3) * 3;
                fim = -1;
                pal = mi[here + Av1Mi.PaletteSize] >> 8;
            }
            // the block's prediction: intrabc, inter-intra (the intra part over InterPredKernel's inter prediction), none
            // (inter / intrabc blocks were predicted already: the residual only), palette, or intra. Inter-intra and intra
            // share ONE Av1IntraPred.Predict call site (shader compilers inline every call; an if / else chain, no
            // 'continue': the WGSL structurizer duplicated the loop body for each early exit)
            bool intrabcRec = (sizeType & Av1TxRec.BlockPred) != 0 && mi[here + Av1Mi.IntraBc] != 0;
            bool interIntra = !intrabcRec && (sizeType & Av1TxRec.BlockPred) != 0;
            bool predicted = !intrabcRec && !interIntra && (mi[here + Av1Mi.RefFrame] > 0 || mi[here + Av1Mi.IntraBc] != 0);
            bool palette = !intrabcRec && !interIntra && !predicted && pal != 0;
            bool intra = !intrabcRec && !interIntra && !predicted && !palette;
            // inter-intra (av1_build_interintra_predictor): interintra_to_intra_mode at the block's largest transform size
            int ii = mi[here + Av1Mi.InterIntra];
            int iiMode = ii & 15;
            int pbs = plane == 0 ? bsize : tab[Av1Tables.SsSizeLookup + bsize * 4 + ssx * 2 + ssy];
            int pw = tab[Av1Tables.BlockSizeWide + pbs], ph = tab[Av1Tables.BlockSizeHigh + pbs];
            int saveAt = sAt + Av1IntraPred.ScratchInts;
            if (intrabcRec)
                IntrabcPredict(fb, st, mi, tab, here, plane, ssx, ssy, dst, stride, bMiRow, bMiCol, bsize, miRows, miCols, bd);
            else if (interIntra)
            {
                for (int r = 0; r < ph; r++)
                    for (int c = 0; c < pw; c++) scratch[saveAt + r * pw + c] = fb[dst + r * stride + c];
            }
            else if (palette)
            {
                // palette: dst = palette[color map]
                int mapStride = Av1ParseKernels.ColorMapSide(miCols);
                int mapAt = st[Av1FrameMeta.ColorMapAt] + (plane != 0 ? mapStride * Av1ParseKernels.ColorMapSide(miRows) : 0)
                    + Av1ParseKernels.ColorMapOffset(mapStride, bMiRow, bMiCol, ssx, ssy);
                int colors = Av1ParseKernels.PaletteAt(st, 0, bMiRow, bMiCol) + plane * 8;
                int x0 = colOff * 4, y0 = rowOff * 4;
                for (int r = 0; r < txh; r++)
                    for (int c = 0; c < txw; c++)
                        fb[dst + r * stride + c] = st[colors + st[mapAt + (r + y0) * mapStride + c + x0]];
            }
            if (interIntra || intra)
            {
                // get_intra_edge_filter_type: a smooth neighbour (above / left, chroma: of the chroma reference)
                int edgeType = 0;
                if (plane == 0)
                {
                    if (upAv && IsSmooth(mi[MiAt(st, bMiRow - 1, bMiCol) + Av1Mi.YMode])) edgeType = 1;
                    if (leftAv && IsSmooth(mi[MiAt(st, bMiRow, bMiCol - 1) + Av1Mi.YMode])) edgeType = 1;
                }
                else
                {
                    int baseRow = bMiRow - (bMiRow & ssyC), baseCol = bMiCol - (bMiCol & ssxC);
                    if (chromaUp && IsSmooth(mi[MiAt(st, baseRow - 1, baseCol + ssxC) + Av1Mi.UvMode])) edgeType = 1;
                    if (chromaLeft && IsSmooth(mi[MiAt(st, baseRow + ssyC, baseCol - 1) + Av1Mi.UvMode])) edgeType = 1;
                }
                bool haveTopBlk = ssy != 0 ? chromaUp : upAv;
                bool haveLeftBlk = ssx != 0 ? chromaLeft : leftAv;
                int pTx = interIntra ? tab[Av1Tables.MaxTxsizeRectLookup + pbs] : tx;
                int pMode = interIntra ? (iiMode == 3 ? 9 : iiMode) : mode;   // II_DC, II_V, II_H, II_SMOOTH -> DC, V, H, SMOOTH
                Av1IntraPred.Predict(fb, dst, stride, tab, scratch, sAt, pTx, pMode, interIntra ? 0 : angleDelta,
                    interIntra ? -1 : fim, plane, ssx, ssy, bd, wpx, hpx, interIntra ? 0 : colOff, interIntra ? 0 : rowOff,
                    mbRight, mbBottom, haveTopBlk, haveLeftBlk, bMiRow, bMiCol, bsize,
                    mi[here + Av1Mi.Partition], sbSize, colEnd, rowEnd, edgeFilter, edgeType);
            }
            if (interIntra)
            {
                bool useWedge = ((ii >> 4) & 1) != 0;
                int mAt, mStride;
                bool subw = false, subh = false;
                if (useWedge)
                {
                    // the wedge mask of the luma block (sign 0), subsampled for chroma (2 * mi width == plane width)
                    mAt = Av1Tables.WedgeMaskBuf + tab[Av1Tables.WedgeMaskOffset + (bsize * 2) * 16 + (ii >> 5)];
                    mStride = tab[Av1Tables.BlockSizeWide + bsize];
                    subw = 2 * tab[Av1Tables.MiSizeWide + bsize] == pw;
                    subh = 2 * tab[Av1Tables.MiSizeHigh + bsize] == ph;
                }
                else
                {
                    mAt = Av1Tables.SmoothInterintraMask + (iiMode * 22 + pbs) * 1024;   // [mode][plane bsize][MAX_WEDGE_SQUARE]
                    mStride = pw;
                }
                for (int r = 0; r < ph; r++)
                    for (int c = 0; c < pw; c++)
                    {
                        int m;
                        if (subw && subh)
                            m = (tab[mAt + 2 * r * mStride + 2 * c] + tab[mAt + 2 * r * mStride + 2 * c + 1]
                                 + tab[mAt + (2 * r + 1) * mStride + 2 * c] + tab[mAt + (2 * r + 1) * mStride + 2 * c + 1] + 2) >> 2;
                        else if (subw) m = (tab[mAt + r * mStride + 2 * c] + tab[mAt + r * mStride + 2 * c + 1] + 1) >> 1;
                        else if (subh) m = (tab[mAt + 2 * r * mStride + c] + tab[mAt + (2 * r + 1) * mStride + c] + 1) >> 1;
                        else m = tab[mAt + r * mStride + c];
                        // aom_blend_a64_mask(dst, intra, inter): ROUND_POWER_OF_TWO(m * intra + (64 - m) * inter, 6)
                        fb[dst + r * stride + c] = (m * fb[dst + r * stride + c] + (64 - m) * scratch[saveAt + r * pw + c] + 32) >> 6;
                    }
            }
            if (intra)
            {
                if (plane != 0 && uvMode == 13)
                {
                    // CfL over the DC prediction: the luma the decoder stored (cfl_store_tx) is the reconstructed luma of
                    // the block's transform blocks inside the frame (sub-8x8: the whole 8x8 group), padded beyond
                    int lumaStride = st[Av1FrameMeta.PlaneStride];
                    int lumaRow = (bMiRow >> ssy) << ssy, lumaCol = (bMiCol >> ssx) << ssx;
                    int lumaAt = st[Av1FrameMeta.PlaneAt] + lumaRow * 4 * lumaStride + lumaCol * 4;
                    int lumaW = 0, lumaH = 0;
                    int gy = (ssy != 0 && bh4 == 1) ? 1 : 0, gx = (ssx != 0 && bw4 == 1) ? 1 : 0;
                    for (int dy = 0; dy <= gy; dy++)
                        for (int dx = 0; dx <= gx; dx++)
                        {
                            int mRow = lumaRow + dy, mCol = lumaCol + dx;
                            int m = MiAt(st, mRow, mCol);
                            int mBs = mi[m + Av1Mi.BSize] - 1;
                            int mtx = mi[m + Av1Mi.TxSize];
                            int mbw = tab[Av1Tables.BlockSizeWide + mBs], mbh = tab[Av1Tables.BlockSizeHigh + mBs];
                            int mRight = (miCols - tab[Av1Tables.MiSizeWide + mBs] - mCol) * 32;
                            int mBottom = (miRows - tab[Av1Tables.MiSizeHigh + mBs] - mRow) * 32;
                            int maxW = (mbw + (mRight < 0 ? mRight >> 3 : 0)) >> 2 << 2;
                            int maxH = (mbh + (mBottom < 0 ? mBottom >> 3 : 0)) >> 2 << 2;
                            int ltw = tab[Av1Tables.TxSizeWide + mtx], lth = tab[Av1Tables.TxSizeHigh + mtx];
                            int ew = dx * 4 + ((maxW + ltw - 1) / ltw) * ltw;   // ALIGN_POWER_OF_TWO(max_blocks_wide, tx width)
                            int eh = dy * 4 + ((maxH + lth - 1) / lth) * lth;
                            lumaW = ew > lumaW ? ew : lumaW;
                            lumaH = eh > lumaH ? eh : lumaH;
                        }
                    Av1IntraPred.Cfl(fb, dst, stride, scratch, sAt, lumaAt, lumaStride, lumaW, lumaH, txw, txh, ssx, ssy,
                        mi[here + Av1Mi.Cfl], plane, bd);
                }
            }
            if ((sizeType & Av1TxRec.NonZero) != 0)
            {
                int at = txr[rec + Av1TxRec.Eob];
                int max = (1 << bd) - 1;
                for (int r = 0; r < txh; r++)
                    for (int c = 0; c < txw; c++)
                    {
                        int v = fb[dst + r * stride + c] + coef[at + c * txh + r];
                        fb[dst + r * stride + c] = v < 0 ? 0 : (v > max ? max : v);
                    }
            }
        }
        st[ts + Av1TileState.ReconCursor] = k;
    }
}

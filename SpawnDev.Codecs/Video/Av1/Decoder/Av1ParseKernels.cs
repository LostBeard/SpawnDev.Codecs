// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 parse kernel (Plans/PLAN-AV1-Decoder.md, phase 2): ONE GPU thread per tile, one superblock row of every tile per launch
// (the left contexts reset at each superblock row, so a launch boundary needs to save only the symbol decoder and the tile's
// running values). Port of libaom v3.15.3 decodeframe.c decode_tile / decode_partition (an explicit stack instead of
// recursion) / read_partition / parse_decode_block / decode_token_recon_block (intra) and decodemv.c
// read_intra_frame_mode_info with its helpers (segment id with spatial prediction, skip, CDEF index, delta q / lf, y mode with
// the above / left contexts, angle deltas, uv mode, CfL alphas, palette, filter intra), the transform size, and every
// transform block's coefficients (Av1ParseKernels.Coeffs). Output: the per-4x4 mode-info grid, the luma transform types and
// all-zero flags, the coefficients, the palette colors and color maps, the restoration unit parameters, and one record per
// transform block in decode order (the reconstruction pass replays it). Inter frames and intrabc set Unsupported (phase 4).

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>Above contexts of one tile row (at AboveAt + tileRow * RowStride(miCols)).</summary>
internal static class Av1Above
{
    public static int Width(int miCols) => (miCols + 31) & ~31;
    public static int RowStride(int miCols) => 5 * Width(miCols);
    public const int EntropyY = 0, EntropyU = 1, EntropyV = 2, Partition = 3, Txfm = 4;   // x Width
}

/// <summary>Left contexts of one tile (at LeftAt + tile * Stride), indexed by the row inside the superblock.</summary>
internal static class Av1Left
{
    public const int EntropyY = 0, EntropyU = 32, EntropyV = 64, Partition = 96, Txfm = 128;
    public const int Stride = 160;
}

internal static partial class Av1ParseKernels
{
    // block sizes / partitions (libaom enums)
    private const int Block4x4 = 0, Block8x8 = 3, Block64x64 = 12, Block128x128 = 15;
    private const int PartNone = 0, PartHorz = 1, PartVert = 2, PartSplit = 3, PartHorzA = 4, PartHorzB = 5,
        PartVertA = 6, PartVertB = 7, PartHorz4 = 8, PartVert4 = 9;
    private const int StackDepth = 8, StackInts = 6;   // miRow, miCol, bsize, partition, step, hbs

    // Local scratch layout (ints): levels | palette cache (16) | cached colors (16) | color order (16) | partition cdf (2) | stack
    // | MV stack (Av1MvRef) | reference counts (8) | transform walk stack
    private const int LCache = LevelsSize, LCached = LCache + 16, LOrder = LCached + 16, LPcdf = LOrder + 16, LStack = LPcdf + 4;
    private const int LMvRef = LStack + StackDepth * StackInts, LCnt = LMvRef + Av1MvRef.Ints, LTxWalk = LCnt + 8;
    private const int TxWalkDepth = 6, TxWalkInts = 6;
    private const int LWarpPts = LTxWalk + TxWalkDepth * TxWalkInts, LWarpInref = LWarpPts + 16;   // av1_findSamples: 8 x (x, y)
    public const int LocalInts = LWarpInref + 16;

    /// <summary>
    /// Parse superblock row <paramref name="sbRow"/> of every tile (thread = tile). <paramref name="st"/> holds the frame meta at 0
    /// and the regions it names; <paramref name="ctx"/> one entropy context per tile.
    /// </summary>
    public static void ParseSbRowKernel(
        Index1D tile, ArrayView<byte> data, ArrayView<int> ctx, ArrayView<int> tab, ArrayView<int> st, ArrayView<int> mi,
        ArrayView<int> coef, ArrayView<int> txr, int sbRow)
    {
        const int fm = 0;
        int t = tile;
        int tileCols = st[fm + Av1FrameMeta.TileCols];
        if (t >= tileCols * st[fm + Av1FrameMeta.TileRows]) return;
        if (st[fm + Av1FrameMeta.Error] != 0) return;
        int tileRow = t / tileCols, tileCol = t - tileRow * tileCols;
        int mibLog2 = st[fm + Av1FrameMeta.MibSizeLog2];
        int mib = 1 << mibLog2;
        int rowStart = st[fm + Av1FrameMeta.MiRowStarts + tileRow], rowEnd = st[fm + Av1FrameMeta.MiRowStarts + tileRow + 1];
        int colStart = st[fm + Av1FrameMeta.MiColStarts + tileCol], colEnd = st[fm + Av1FrameMeta.MiColStarts + tileCol + 1];
        int miRow = rowStart + sbRow * mib;
        if (miRow >= rowEnd) return;
        int ts = st[fm + Av1FrameMeta.TileStateAt] + t * Av1TileState.Stride;
        int miCols = st[fm + Av1FrameMeta.MiCols];
        int aboveRow = st[fm + Av1FrameMeta.AboveAt] + tileRow * Av1Above.RowStride(miCols);
        int aw = Av1Above.Width(miCols);
        int left = st[fm + Av1FrameMeta.LeftAt] + t * Av1Left.Stride;
        int cx = t * Av1ContextLayout.Size;
        int upd = st[fm + Av1FrameMeta.UpdateCdf];
        var loc = LocalMemory.Allocate<int>(LocalInts);

        Av1RangeDecoderGpuState r;
        if (sbRow == 0)
        {
            r = Av1RangeDecoderGpu.Init(data, st[ts + Av1TileState.DataOffset], st[ts + Av1TileState.DataLength]);
            // av1_zero_above_context over the tile's columns (aligned to the superblock), loop filter delta / LR refs reset
            int width = ((colEnd - colStart) + mib - 1) & ~(mib - 1);
            int ssx = st[fm + Av1FrameMeta.SsX];
            for (int i = 0; i < width; i++)
            {
                st[aboveRow + Av1Above.EntropyY * aw + colStart + i] = 0;
                st[aboveRow + Av1Above.Partition * aw + colStart + i] = 0;
                st[aboveRow + Av1Above.Txfm * aw + colStart + i] = 64;
            }
            for (int i = 0; i < (width >> ssx); i++)
            {
                st[aboveRow + Av1Above.EntropyU * aw + (colStart >> ssx) + i] = 0;
                st[aboveRow + Av1Above.EntropyV * aw + (colStart >> ssx) + i] = 0;
            }
            st[ts + Av1TileState.DeltaLfFromBase] = 0;
            for (int i = 0; i < 4; i++) st[ts + Av1TileState.DeltaLfMulti + i] = 0;
            ResetLrRefs(st, ts + Av1TileState.LrRefs, tab);
            st[ts + Av1TileState.CurrentQIndex] = st[fm + Av1FrameMeta.BaseQIdx];
            st[ts + Av1TileState.TxCount] = 0;
            st[ts + Av1TileState.CoefCount] = 0;
        }
        else
        {
            r = Av1RangeDecoderGpu.Load(st, ts + Av1TileState.Decoder);
        }
        // av1_zero_left_context
        for (int i = 0; i < 96; i++) st[left + i] = 0;
        for (int i = 0; i < 32; i++) { st[left + Av1Left.Partition + i] = 0; st[left + Av1Left.Txfm + i] = 64; }

        int sbSize = st[fm + Av1FrameMeta.Sb128] != 0 ? Block128x128 : Block64x64;
        int miRows = st[fm + Av1FrameMeta.MiRows];
        for (int miCol = colStart; miCol < colEnd; miCol += mib)
        {
            // CDEF strengths of this superblock's 64x64 units: not coded yet (read_cdef's cdef_transmitted)
            for (int y = 0; y < mib; y += 16)
                for (int x = 0; x < mib; x += 16)
                    if (miRow + y < miRows && miCol + x < miCols)
                        mi[MiAt(st, fm, miRow + y, miCol + x) + Av1Mi.CdefStrength] = -1;
            DecodePartition(ref r, data, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left,
                miRow, miCol, sbSize, rowStart, colStart, rowEnd, colEnd);
            if (st[fm + Av1FrameMeta.Error] != 0) break;
        }
        Av1RangeDecoderGpu.Save(st, ts + Av1TileState.Decoder, ref r);
    }

    private static int SqrIdx(int bsize) => bsize == 0 ? 0 : bsize == 3 ? 1 : bsize == 6 ? 2 : bsize == 9 ? 3 : bsize == 12 ? 4 : 5;

    private static int Subsize(ArrayView<int> tab, int bsize, int partition)
        => T(tab, Av1Tables.SubsizeLookup, partition * 6 + SqrIdx(bsize));

    private static void SetError(ArrayView<int> st, int fm, int e)
    {
        if (st[fm + Av1FrameMeta.Error] == 0) st[fm + Av1FrameMeta.Error] = e;
    }

    /// <summary>decode_partition with an explicit stack (parse + record; the reconstruction pass decodes).</summary>
    private static void DecodePartition(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, ArrayView<int> mi, ArrayView<int> coef, ArrayView<int> txr, ArrayView<int> loc,
        int ts, int aboveRow, int aw, int left, int sbRow0, int sbCol0, int sbSize, int rowStart, int colStart, int rowEnd, int colEnd)
    {
        int miRows = st[fm + Av1FrameMeta.MiRows], miCols = st[fm + Av1FrameMeta.MiCols];
        int sp = 0;
        int f = LStack;
        loc[f + 0] = sbRow0; loc[f + 1] = sbCol0; loc[f + 2] = sbSize; loc[f + 3] = 0; loc[f + 4] = 0; loc[f + 5] = 0;
        while (sp >= 0)
        {
            f = LStack + sp * StackInts;
            int miRow = loc[f + 0], miCol = loc[f + 1], bsize = loc[f + 2], step = loc[f + 4];
            int bw = T(tab, Av1Tables.MiSizeWide, bsize);
            int hbs = bw >> 1;
            if (step == 0)
            {
                if (miRow >= miRows || miCol >= miCols) { sp--; continue; }
                bool hasRows = miRow + hbs < miRows;
                bool hasCols = miCol + hbs < miCols;
                if (bsize == sbSize) ReadSbLr(ref r, d, ctx, cx, upd, tab, st, fm, ts, miRow, miCol, bsize);
                int partition;
                if (bsize < Block8x8) partition = PartNone;
                else partition = ReadPartition(ref r, d, ctx, cx, upd, tab, st, aboveRow, aw, left, miRow, miCol, hasRows, hasCols, bsize, loc);
                int subsize = Subsize(tab, bsize, partition);
                int ssx = st[fm + Av1FrameMeta.SsX], ssy = st[fm + Av1FrameMeta.SsY];
                if (subsize > 21 || T(tab, Av1Tables.SsSizeLookup, subsize * 4 + ssx * 2 + ssy) > 21)
                {
                    SetError(st, fm, Av1DecodeError.BadPartition);
                    return;
                }
                loc[f + 3] = partition;
                if (partition == PartSplit)
                {
                    loc[f + 4] = 1;
                    if (sp + 1 >= StackDepth) { SetError(st, fm, Av1DecodeError.StackOverflow); return; }
                    int c = LStack + (sp + 1) * StackInts;
                    loc[c + 0] = miRow; loc[c + 1] = miCol; loc[c + 2] = subsize; loc[c + 4] = 0;
                    sp++;
                    continue;
                }
                int bsize2 = Subsize(tab, bsize, PartSplit);
                int quarter = bw >> 2;
                if (partition == PartNone) DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, subsize, rowStart, colStart, partition);
                else if (partition == PartHorz)
                {
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, subsize, rowStart, colStart, partition);
                    if (hasRows) DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow + hbs, miCol, subsize, rowStart, colStart, partition);
                }
                else if (partition == PartVert)
                {
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, subsize, rowStart, colStart, partition);
                    if (hasCols) DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol + hbs, subsize, rowStart, colStart, partition);
                }
                else if (partition == PartHorzA)
                {
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, bsize2, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol + hbs, bsize2, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow + hbs, miCol, subsize, rowStart, colStart, partition);
                }
                else if (partition == PartHorzB)
                {
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, subsize, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow + hbs, miCol, bsize2, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow + hbs, miCol + hbs, bsize2, rowStart, colStart, partition);
                }
                else if (partition == PartVertA)
                {
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, bsize2, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow + hbs, miCol, bsize2, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol + hbs, subsize, rowStart, colStart, partition);
                }
                else if (partition == PartVertB)
                {
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol, subsize, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, miCol + hbs, bsize2, rowStart, colStart, partition);
                    DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow + hbs, miCol + hbs, bsize2, rowStart, colStart, partition);
                }
                else if (partition == PartHorz4)
                {
                    for (int i = 0; i < 4; ++i)
                    {
                        int rr = miRow + i * quarter;
                        if (i > 0 && rr >= miRows) break;
                        DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, rr, miCol, subsize, rowStart, colStart, partition);
                    }
                }
                else
                {
                    for (int i = 0; i < 4; ++i)
                    {
                        int cc = miCol + i * quarter;
                        if (i > 0 && cc >= miCols) break;
                        DecodeBlock(ref r, d, ctx, cx, upd, tab, st, fm, mi, coef, txr, loc, ts, aboveRow, aw, left, miRow, cc, subsize, rowStart, colStart, partition);
                    }
                }
                if (st[fm + Av1FrameMeta.Error] != 0) return;
                UpdateExtPartitionContext(tab, st, aboveRow, aw, left, miRow, miCol, subsize, bsize, partition);
                sp--;
            }
            else
            {
                // PARTITION_SPLIT: children 1..3 after child 0 (step = the next child)
                int subsize = Subsize(tab, bsize, PartSplit);
                if (step < 4)
                {
                    loc[f + 4] = step + 1;
                    int c = LStack + (sp + 1) * StackInts;
                    loc[c + 0] = miRow + ((step >> 1) != 0 ? hbs : 0);
                    loc[c + 1] = miCol + ((step & 1) != 0 ? hbs : 0);
                    loc[c + 2] = subsize; loc[c + 4] = 0;
                    sp++;
                    continue;
                }
                UpdateExtPartitionContext(tab, st, aboveRow, aw, left, miRow, miCol, subsize, bsize, PartSplit);
                sp--;
            }
        }
    }

    /// <summary>read_partition, including the 2-symbol gathers at the right / bottom frame edges (not adapted).</summary>
    private static int ReadPartition(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int aboveRow, int aw, int left, int miRow, int miCol, bool hasRows, bool hasCols, int bsize, ArrayView<int> loc)
    {
        int bsl = T(tab, Av1Tables.MiSizeWideLog2, bsize) - 1;   // mi_size_wide_log2[BLOCK_8X8] = 1
        int above = (st[aboveRow + Av1Above.Partition * aw + miCol] >> bsl) & 1;
        int lft = (st[left + Av1Left.Partition + (miRow & 31)] >> bsl) & 1;
        int pctx = lft * 2 + above + bsl * 4;
        if (!hasRows && !hasCols) return PartSplit;
        int cdf = cx + Av1ContextLayout.PartitionCdf + pctx * 11;
        if (hasRows && hasCols)
        {
            int n = bsize <= Block8x8 ? 4 : (bsize == Block128x128 ? 8 : 10);
            return Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cdf, n, upd);
        }
        // cdf_element_prob over libaom's inverse CDF: P(e) = (e > 0 ? icdf[e - 1] : 32768) - icdf[e]
        int sum = 0;
        if (!hasRows)
        {
            // gather_vert_alike: VERT, SPLIT, HORZ_A, VERT_A, VERT_B, (VERT_4)
            sum += Prob(ctx, cdf, PartVert) + Prob(ctx, cdf, PartSplit) + Prob(ctx, cdf, PartHorzA) + Prob(ctx, cdf, PartVertA) + Prob(ctx, cdf, PartVertB);
            if (bsize != Block128x128) sum += Prob(ctx, cdf, PartVert4);
        }
        else
        {
            // gather_horz_alike: HORZ, SPLIT, HORZ_A, HORZ_B, VERT_A, (HORZ_4)
            sum += Prob(ctx, cdf, PartHorz) + Prob(ctx, cdf, PartSplit) + Prob(ctx, cdf, PartHorzA) + Prob(ctx, cdf, PartHorzB) + Prob(ctx, cdf, PartVertA);
            if (bsize != Block128x128) sum += Prob(ctx, cdf, PartHorz4);
        }
        loc[LPcdf] = sum;        // AOM_ICDF(32768 - sum)
        loc[LPcdf + 1] = 0;      // AOM_ICDF(CDF_PROB_TOP)
        uint rngBefore = r.Rng;
        int bit = Av1SymbolGpu.ReadSymbol(ref r, d, loc, LPcdf, 2, 0);
        if (Av1SymbolGpu.Trace) Av1SymbolGpu.TraceRead(ctx, bit, 2, rngBefore, loc[LPcdf], -1);
        if (bit != 0) return PartSplit;
        return !hasRows ? PartHorz : PartVert;
    }

    private static int Prob(ArrayView<int> ctx, int cdf, int e) => (e > 0 ? ctx[cdf + e - 1] : 32768) - ctx[cdf + e];

    private static void UpdatePartitionContext(ArrayView<int> tab, ArrayView<int> st, int aboveRow, int aw, int left, int miRow, int miCol, int subsize, int bsize)
    {
        int bw = T(tab, Av1Tables.MiSizeWide, bsize), bh = T(tab, Av1Tables.MiSizeHigh, bsize);
        int a = T(tab, Av1Tables.PartitionContextLookup, subsize * 2), l = T(tab, Av1Tables.PartitionContextLookup, subsize * 2 + 1);
        for (int i = 0; i < bw; i++) st[aboveRow + Av1Above.Partition * aw + miCol + i] = a;
        for (int i = 0; i < bh; i++) st[left + Av1Left.Partition + ((miRow + i) & 31)] = l;
    }

    private static void UpdateExtPartitionContext(ArrayView<int> tab, ArrayView<int> st, int aboveRow, int aw, int left, int miRow, int miCol, int subsize, int bsize, int partition)
    {
        if (bsize < Block8x8) return;
        int hbs = T(tab, Av1Tables.MiSizeWide, bsize) / 2;
        int bsize2 = Subsize(tab, bsize, PartSplit);
        if (partition == PartSplit && bsize != Block8x8) return;
        if (partition == PartSplit || partition == PartNone || partition == PartHorz || partition == PartVert || partition == PartHorz4 || partition == PartVert4)
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow, miCol, subsize, bsize);
        else if (partition == PartHorzA)
        {
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow, miCol, bsize2, subsize);
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow + hbs, miCol, subsize, subsize);
        }
        else if (partition == PartHorzB)
        {
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow, miCol, subsize, subsize);
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow + hbs, miCol, bsize2, subsize);
        }
        else if (partition == PartVertA)
        {
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow, miCol, bsize2, subsize);
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow, miCol + hbs, subsize, subsize);
        }
        else
        {
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow, miCol, subsize, subsize);
            UpdatePartitionContext(tab, st, aboveRow, aw, left, miRow, miCol + hbs, bsize2, subsize);
        }
    }

    /// <summary>The loop restoration units whose top-left lies in this superblock (av1_loop_restoration_corners_in_sb).</summary>
    private static void ReadSbLr(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, int ts, int miRow, int miCol, int bsize)
    {
        int numPlanes = st[fm + Av1FrameMeta.NumPlanes];
        int mi1Row = miRow + T(tab, Av1Tables.MiSizeHigh, bsize), mi1Col = miCol + T(tab, Av1Tables.MiSizeWide, bsize);
        bool superres = st[fm + Av1FrameMeta.UseSuperres] != 0;
        int denom = st[fm + Av1FrameMeta.SuperresDenom];
        for (int p = 0; p < numPlanes; p++)
        {
            int type = st[fm + Av1FrameMeta.LrType + p];
            if (type == 0) continue;
            int size = st[fm + Av1FrameMeta.LrUnitSize + p];
            int hu = st[fm + Av1FrameMeta.LrUnitCols + p], vu = st[fm + Av1FrameMeta.LrUnitRows + p];
            int ssx = p > 0 ? st[fm + Av1FrameMeta.SsX] : 0, ssy = p > 0 ? st[fm + Av1FrameMeta.SsY] : 0;
            int miSizeX = 4 >> ssx, miSizeY = 4 >> ssy;
            int numX = superres ? miSizeX * denom : miSizeX;
            int denX = superres ? size * 8 : size;
            int c0 = (miCol * numX + denX - 1) / denX, r0 = (miRow * miSizeY + size - 1) / size;
            int c1 = (mi1Col * numX + denX - 1) / denX, r1 = (mi1Row * miSizeY + size - 1) / size;
            c1 = c1 < hu ? c1 : hu;
            r1 = r1 < vu ? r1 : vu;
            for (int rr = r0; rr < r1; rr++)
                for (int cc = c0; cc < c1; cc++)
                {
                    int unitAt = st[fm + Av1FrameMeta.LrUnitsAt + p] + (rr * hu + cc) * Av1LrUnit.Stride;
                    ReadLrUnit(ref r, d, ctx, cx, upd, tab, st, unitAt, ts + Av1TileState.LrRefs, p, type);
                }
        }
    }
}

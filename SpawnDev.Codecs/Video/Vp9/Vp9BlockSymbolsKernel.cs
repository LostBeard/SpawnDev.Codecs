// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The tile symbols of a VP9 frame, key or inter, in parallel, from the decoder's own layouts: the mode info records and
// grid (Vp9Mi), the block table and eobs (Vp9PLayout), the levels at the decoder's coefficient positions. What libvpx's
// decoder reads for a block (parse_block, read_intra_frame_mode_info / read_inter_frame_mode_info, decode_block_tokens),
// written: any partition down to 4x4 blocks, intra and inter blocks (of one reference or two), any transform size, a fixed or
// switchable interpolation filter. Two passes:
//   1. ModeKernel (inter frames), one launch per anti-diagonal of superblocks (row + col = d): each inter block's mode. The
//      choice reads the mode context, i.e. the modes of the first two MV reference candidates, and the candidate MVs
//      (FindMvRefs: neighbours above and left of the block, inside its rows and columns, and the previous frame's map); a block
//      below 8x8 has a mode for each of its parts, which can also take the vectors of the parts before it. It
//      writes the mode into the mode info, the frame's MV map (what the next frame reads as the previous frame's MVs) and the
//      block's NEARESTMV for the MV difference.
//   2. SymbolsKernel, one thread per 8x8 position (count mode, then write mode per coder window): the block that starts there,
//      if one does: the partitions of the nodes it opens, its mode info, its coefficients. Every context comes from the finished
//      layouts, none from what another thread writes: partition contexts from the neighbour blocks' sizes, skip / reference /
//      transform size / mode contexts through the decoder's helpers on the mode info, coefficient contexts from the eobs of the
//      transform blocks above and left (a skipped block's cells are 0, as are the cells past the picture's edge).
// The symbol counts (count mode only) are added with atomics: sums, so the order does not matter.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>Per-launch arguments of <see cref="Vp9BlockSymbols.SymbolsKernel"/>.</summary>
public struct Vp9BlockSymbolParams
{
    /// <summary>0 = count each slot's symbols (and add the frame's symbol counts), 1 = write the window's symbols.</summary>
    public int Write;
    /// <summary>Stream index of the window's first symbol and the window's size.</summary>
    public int WindowBase, WindowSymbols;
    /// <summary>The tile (superblocks): first column and row, width. The thread index is the slot inside the tile.</summary>
    public int SbColStart, SbRowStart, TileSbCols;
}

internal static class Vp9BlockSymbols
{
    /// <summary>Slots of a superblock: its 8x8 positions, in the order the bitstream has them (z-order).</summary>
    public const int SlotsPerSuperblock = 64;

    /// <summary>
    /// Most symbols the mode info of the block at one 8x8 position can take: the segment's prediction and its three bools, skip, is-inter, three reference bools, three transform
    /// size bools, then either five intra modes of at most 7 bools each, or 2 filter bools and four times (the parts of a block below 8x8, which have one reference here) 3 mode
    /// bools and an MV difference (3 joint bools and, for each component, sign, 10 class bools, 10 integer bits, 3 fraction bools and the bit for eighths of a pixel).
    /// </summary>
    private const int MaxModeSymbols = 4 + 8 + 2 + 4 * (3 + 3 + 2 * 25);

    /// <summary>
    /// Most symbols of one superblock with <paramref name="samples"/> samples of <paramref name="depth"/> bits in its three planes (4:2:0: 6144): 3 for each of the 85
    /// partition nodes, the mode info of 64 blocks, an end-of-block symbol for each transform block of 4x4 and for each coefficient at most 22, or 24 and 26 with 10 and 12 bits.
    /// </summary>
    public static int MaxSymbolsPerSuperblock(int samples, int depth) => 3 * 85 + 64 * MaxModeSymbols + samples / 16 + (22 + depth - 8) * samples;

    /// <summary>(row, col) in 8x8 units of position <paramref name="q"/> of a superblock.</summary>
    private static void ZOrder(int q, out int row, out int col)
    {
        row = ((q >> 1) & 1) | ((q >> 2) & 2) | ((q >> 3) & 4);
        col = (q & 1) | ((q >> 1) & 2) | ((q >> 2) & 4);
    }

    /// <summary>The block's place as the decoder's MV search takes it.</summary>
    private static Vp9ParseKernels.BlockPos PositionOf(ArrayView<int> a, ArrayView<int> t, int miRow, int miCol, int bsize)
    {
        Vp9InterEntropy.TileColumns(a, miCol, out int start, out int end);
        return new Vp9ParseKernels.BlockPos
        {
            MiRow = miRow, MiCol = miCol, MiColStart = start, MiColEnd = end,
            ToTop = -(miRow * 8 * 8), ToBottom = (a[Vp9PArg.MiRows] - t[Vp9T.Num8x8BlocksHighLookup + bsize] - miRow) * 8 * 8,
            ToLeft = -(miCol * 8 * 8), ToRight = (a[Vp9PArg.MiCols] - t[Vp9T.Num8x8BlocksWideLookup + bsize] - miCol) * 8 * 8,
        };
    }

    // ---- pass 1: the inter modes, one anti-diagonal of superblocks per launch ----

    /// <summary>
    /// Thread i: the i-th superblock of anti-diagonal <paramref name="diag"/> (row + col = diag, rows from the top), its blocks in coding order. Of the modes
    /// that give the block's MV (with two references both) without coding it the most probable, else NEWMV. <paramref name="nearest"/>: each block's NEARESTMV, at its mode
    /// info record; after those of all records the ones into second references.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ModeKernel(Index1D i, ArrayView<int> mi, ArrayView<int> a, ArrayView<int> ctx, ArrayView<int> t,
        ArrayView<int> maps, ArrayView<int> nearest, int diag)
    {
        int miRows = a[Vp9PArg.MiRows], miCols = a[Vp9PArg.MiCols], sbCols = a[Vp9PArg.SbCols];
        int rMin = diag - (sbCols - 1);
        if (rMin < 0) rMin = 0;
        int sbRow = rMin + i, sbCol = diag - sbRow;
        bool inside = sbRow * 8 < miRows & sbCol >= 0;
        if (!inside) return;
        int grid = a[Vp9PArg.GridOffset];
        for (int q = 0; q < SlotsPerSuperblock; q++)
        {
            ZOrder(q, out int dRow, out int dCol);
            int miRow = sbRow * 8 + dRow, miCol = sbCol * 8 + dCol, rec = miRow * miCols + miCol;
            bool starts = false;
            if (miRow < miRows & miCol < miCols) starts = mi[grid + rec] == rec;
            if (starts) BlockMode(mi, a, ctx, t, maps, nearest, miRow, miCol, miRows, miCols, rec);
        }
    }

    private static void BlockMode(ArrayView<int> mi, ArrayView<int> a, ArrayView<int> ctx, ArrayView<int> t, ArrayView<int> maps, ArrayView<int> nearestBuf,
        int miRow, int miCol, int miRows, int miCols, int rec)
    {
        int b = rec * Vp9Mi.Stride, bsize = mi[b + Vp9Mi.SbType];
        if (mi[b + Vp9Mi.Ref0] > Vp9Mi.IntraFrame)
        {
            var p = PositionOf(a, t, miRow, miCol, bsize);
            int modeProbs = Vp9Ctx.InterMode + ModeContext(mi, a, t, p, bsize) * 3;
            bool sub8 = bsize < Vp9Mi.Block8x8, eighths = a[Vp9PArg.AllowHp] != 0;
            int refs = mi[b + Vp9Mi.Ref1] > Vp9Mi.IntraFrame ? 2 : 1;
            for (int j = -1; j < (sub8 ? 4 : 0); j++)   // the block, then below 8x8 its parts
            {
                bool zero = true, isNearest = true, isNear = true;
                for (int r = 0; r < (j < 0 | PartStarts(bsize, j) ? refs : 0); r++)
                {
                    Vp9ParseKernels.FindMvRefs(mi, maps, a, t, p, bsize, Vp9ParseKernels.NearMv, mi[b + Vp9Mi.Ref0 + r], j, out int l0, out int l1);
                    int nearest, near, mv, parts = b + Vp9Mi.BmiMv0 + 4 * r;
                    if (j < 0)
                    {
                        nearest = Vp9ParseKernels.LowerMvPrecision(l0, eighths);
                        near = Vp9ParseKernels.LowerMvPrecision(l1, eighths);
                        mv = mi[b + Vp9Mi.Mv0 + r];
                        nearestBuf[r * miRows * miCols + rec] = nearest;
                    }
                    else
                    {
                        PartCandidates(mi, parts, j, l0, l1, out nearest, out near);
                        mv = mi[parts + j];
                    }
                    zero &= mv == 0;
                    isNearest &= mv == nearest;
                    isNear &= mv == near;
                }
                int p0 = ctx[modeProbs], p1 = ctx[modeProbs + 1], p2 = ctx[modeProbs + 2];
                int mode = Vp9ParseKernels.NewMv, weight = -1;
                if (zero)
                {
                    mode = Vp9ParseKernels.ZeroMv;
                    weight = p0 * 65536;
                }
                int wNearest = (256 - p0) * p1 * 256, wNear = (256 - p0) * (256 - p1) * p2;
                if (isNearest & wNearest > weight)
                {
                    mode = Vp9ParseKernels.NearestMv;
                    weight = wNearest;
                }
                if (isNear & wNear > weight) mode = Vp9ParseKernels.NearMv;
                if (Vp9ParseKernels.SegFeatureActive(a, mi[b + Vp9Mi.SegmentId], Vp9ParseKernels.SegLvlSkip)) mode = Vp9ParseKernels.ZeroMv;   // not coded: the only one it can have
                if (j < 0) mi[b + Vp9Mi.Mode] = mode;
                else if (PartStarts(bsize, j))
                {
                    mi[b + Vp9Mi.BmiMode + j] = mode;
                    if (bsize == 1) mi[b + Vp9Mi.BmiMode + j + 2] = mode;
                    if (bsize == 2) mi[b + Vp9Mi.BmiMode + j + 1] = mode;
                }
            }
            if (sub8) mi[b + Vp9Mi.Mode] = mi[b + Vp9Mi.BmiMode + 3];   // what the blocks after it see
        }
        int curMv = a[Vp9PArg.CurMvOffset];
        int high = t[Vp9T.Num8x8BlocksHighLookup + bsize], wide = t[Vp9T.Num8x8BlocksWideLookup + bsize];
        if (high > miRows - miRow) high = miRows - miRow;
        if (wide > miCols - miCol) wide = miCols - miCol;
        for (int y = 0; y < high; y++)
            for (int x = 0; x < wide; x++)
            {
                int at = curMv + (rec + y * miCols + x) * Vp9PLayout.MvStride;
                maps[at] = mi[b + Vp9Mi.Ref0];
                maps[at + 1] = mi[b + Vp9Mi.Ref1];
                maps[at + 2] = mi[b + Vp9Mi.Mv0];
                maps[at + 3] = mi[b + Vp9Mi.Mv1];
            }
    }

    /// <summary>Whether quarter <paramref name="j"/> (0 .. 3, in rows) of a block below 8x8 starts one of its parts: BLOCK_4X4 0 all, BLOCK_4X8 1 the upper ones, BLOCK_8X4 2 the left ones.</summary>
    internal static bool PartStarts(int bsize, int j) => j == 0 | bsize == 0 | (bsize == 1 ? j == 1 : j == 2);

    /// <summary>
    /// append_sub8x8_mvs_for_idx: the two vectors that quarter <paramref name="j"/> of a block below 8x8 can take without coding one: first those of the quarters before it (the
    /// block's are at <paramref name="parts"/> in <paramref name="mi"/>), then <paramref name="l0"/> and <paramref name="l1"/>, those from around the block.
    /// </summary>
    internal static void PartCandidates(ArrayView<int> mi, int parts, int j, int l0, int l1, out int nearest, out int near)
    {
        int first = l0, second = l1;
        if (j > 0)
        {
            first = mi[parts + (j == 3 ? 2 : 0)];
            second = l0 != first ? l0 : l1 != first ? l1 : 0;
            if (j == 3)
            {
                if (first != mi[parts + 1]) second = mi[parts + 1];
                else if (first != mi[parts]) second = mi[parts];
            }
        }
        nearest = first;
        near = second;
    }

    /// <summary>Where an inter mode is in its tree: ZERO 0, NEAREST 10, NEAR 110, NEW 111.</summary>
    private static int ModeDepth(int mode) => mode == Vp9ParseKernels.ZeroMv ? 0 : mode == Vp9ParseKernels.NearestMv ? 1 : mode == Vp9ParseKernels.NearMv ? 2 : 3;

    /// <summary>The inter mode context: counter_to_context of the first two candidates' modes.</summary>
    private static int ModeContext(ArrayView<int> mi, ArrayView<int> a, ArrayView<int> t, in Vp9ParseKernels.BlockPos p, int bsize)
    {
        int search = Vp9T.MvRefBlocks + bsize * 16, counter = 0;
        for (int i = 0; i < 2; i++)
        {
            int cand = Vp9ParseKernels.Candidate(mi, a, p, t[search + i * 2], t[search + i * 2 + 1]);
            if (cand >= 0) counter += t[Vp9T.Mode2Counter + mi[cand * Vp9Mi.Stride + Vp9Mi.Mode]];
        }
        return t[Vp9T.CounterToContext + counter];
    }

    // ---- contexts from the finished layouts ----

    /// <summary>The transform size of a plane of the block at <paramref name="b"/> (uv_txsize_lookup).</summary>
    internal static int PlaneTx(ArrayView<int> mi, ArrayView<int> t, int b, int plane, int sx, int sy)
    {
        int tx = mi[b + Vp9Mi.TxSize];
        if (plane != 0) tx = t[Vp9T.UvTxsizeLookup + ((mi[b + Vp9Mi.SbType] * 4 + tx) * 2 + sx) * 2 + sy];
        return tx;
    }

    /// <summary>Transform blocks of a plane from the block's left edge at <paramref name="x4"/> (4 pixel units of the plane) to its right edge or the picture's.</summary>
    internal static int TxAcross(ArrayView<int> t, int bsize, int tx, int sx, int x4, int cols4)
    {
        int wide = (t[Vp9T.Num8x8BlocksWideLookup + bsize] * 2) >> sx;
        if (wide > cols4 - x4) wide = cols4 - x4;
        return (wide + (1 << tx) - 1) >> tx;
    }

    /// <summary>
    /// The coefficient context of the transform block at (<paramref name="x4"/>, <paramref name="y4"/>), 4 pixel units of the plane: whether a transform above it
    /// has a coefficient, plus whether one left of it has. The cells above and left of it are read from the eobs of the transform blocks that hold them; those past
    /// the picture's right / bottom edge, above its first row and left of the tile are 0. <paramref name="sides"/>: which cells count, 1 above, 2 left, 3 both.
    /// </summary>
    internal static int CoefContext(ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> t, int plane, int tx, int x4, int y4, int sx, int sy,
        int miCols, int miRows, int sbCols, int grid, int tileMiCol, int sides = 3)
    {
        int n = 1 << tx, above = 0, left = 0;
        int cols4 = (miCols * 2) >> sx, rows4 = (miRows * 2) >> sy, tileX4 = (tileMiCol * 2) >> sx;
        for (int k = 0; k < 2 * n; k++)
        {
            bool side = k >= n;
            int cx = side ? x4 - 1 : x4 + k, cy = side ? y4 + k - n : y4 - 1;
            bool counts = (sides & (side ? 2 : 1)) != 0, inside = counts & cx >= tileX4 & cy >= 0 & cx < cols4 & cy < rows4;
            int nonzero = 0;
            if (inside)
            {
                int rec = mi[grid + ((cy << sy) >> 1) * miCols + ((cx << sx) >> 1)], b = rec * Vp9Mi.Stride;
                if (mi[b + Vp9Mi.Skip] == 0)
                {
                    int row = rec / miCols, col = rec - row * miCols;
                    int size = PlaneTx(mi, t, b, plane, sx, sy);
                    int bx4 = (col * 2) >> sx, by4 = (row * 2) >> sy;
                    int index = ((cy - by4) >> size) * TxAcross(t, mi[b + Vp9Mi.SbType], size, sx, bx4, cols4) + ((cx - bx4) >> size);
                    int tb = ((row >> 3) * sbCols + (col >> 3)) * Vp9PLayout.SbStride;
                    int first = sbBuf[tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride + Vp9PLayout.BlkEobY + plane];
                    if (sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + first + index] > 0) nonzero = 1;
                }
            }
            if (side) left |= nonzero;
            else above |= nonzero;
        }
        return above + left;
    }

    // ---- pass 2: the symbols ----

    private static void Count(ArrayView<int> counts, int cnt, int at)
    {
        if (cnt >= 0) Atomic.Add(ref counts[cnt + at], 1);
    }

    /// <summary>
    /// Thread = 8x8 position (superblock of the tile * 64 + z-order). Count mode: the slot's symbol count into <paramref name="slotCounts"/>, and the frame's
    /// symbol counts (when the frame adapts). Write mode: the slot's symbols that fall in the coder's window. <paramref name="t"/>: <see cref="Vp9EncT.Tables"/>.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SymbolsKernel(Index1D slot, ArrayView<short> levels, ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> a, ArrayView<int> ctx,
        ArrayView<int> t, ArrayView<int> counts, ArrayView<int> nearest, ArrayView<int> slotCounts, ArrayView<int> offsets, ArrayView<ushort> window,
        Vp9BlockSymbolParams sp)
    {
        int miRows = a[Vp9PArg.MiRows], miCols = a[Vp9PArg.MiCols];
        int sbLocal = slot >> 6, q = slot & 63;
        int sbRowLocal = sbLocal / sp.TileSbCols;
        int sbRow = sp.SbRowStart + sbRowLocal, sbCol = sp.SbColStart + sbLocal - sbRowLocal * sp.TileSbCols;
        ZOrder(q, out int dRow, out int dCol);
        int miRow = sbRow * 8 + dRow, miCol = sbCol * 8 + dCol, rec = miRow * miCols + miCol;
        bool starts = false;
        if (miRow < miRows & miCol < miCols) starts = mi[a[Vp9PArg.GridOffset] + rec] == rec;
        var sink = new Vp8BoolSymbolSink();
        int cnt = -1;
        if (sp.Write != 0)
        {
            int start = offsets[slot];
            int end = start + slotCounts[slot];
            int hi = sp.WindowBase + sp.WindowSymbols;
            bool outside = end <= sp.WindowBase | start >= hi;
            if (outside) return;
            sink.Next = start;
            sink.Lo = sp.WindowBase;
            sink.Hi = hi;
        }
        else if (a[Vp9PArg.CountsOn] != 0) cnt = Vp9InterEntropy.Counts;
        if (slot == 0) Vp8BoolSymbolSink.Put(ref sink, window, 0, 128);   // the marker bit (each tile has a bool coder of its own)
        if (starts)
        {
            int tileMiCol = sp.SbColStart * 8;   // the left neighbours and contexts start here (libvpx decode_tiles)
            int skip = PutModeInfo(ref sink, window, mi, a, ctx, t, counts, cnt, nearest, miRow, miCol, miRows, miCols, rec, tileMiCol);
            if (skip == 0) PutCoefficients(ref sink, window, levels, mi, sbBuf, a, ctx, t, counts, cnt, miRow, miCol, miRows, miCols, rec, tileMiCol);
        }
        if (sp.Write == 0) slotCounts[slot] = sink.Next;
    }

    /// <summary>
    /// The bool that a partition codes with the node's probability <paramref name="k"/>, -1: none. The tree: NONE 0, HORZ 10, VERT 110, SPLIT 111; past an edge
    /// one bool: SPLIT or not (at the corner none).
    /// </summary>
    internal static int PartitionBit(int partition, int k, bool hasRows, bool hasCols)
    {
        bool whole = hasRows & hasCols;
        bool coded = whole ? partition >= k : k == 1 ? hasCols & !hasRows : k == 2 & hasRows & !hasCols;
        bool one = whole ? partition > k : partition == 3;
        return coded ? (one ? 1 : 0) : -1;
    }

    /// <summary>The partition of a block at its own node (NONE 0, HORZ 1, VERT 2, below 8x8 also SPLIT 3), and that node's level (0: 8x8 .. 3: 64x64).</summary>
    internal static int PartitionOf(ArrayView<int> t, int bsize, out int level)
    {
        int wide = t[Vp9T.Num8x8BlocksWideLookup + bsize], high = t[Vp9T.Num8x8BlocksHighLookup + bsize];
        int across = wide > high ? wide : high;
        level = across == 8 ? 3 : across == 4 ? 2 : across == 2 ? 1 : 0;
        return bsize < Vp9Mi.Block8x8 ? 3 - bsize : wide == high ? 0 : high < wide ? 1 : 2;   // BLOCK_4X4 SPLIT, 4X8 VERT, 8X4 HORZ
    }

    /// <summary>The partitions of the nodes the block opens, then its mode info; returns its skip flag.</summary>
    private static int PutModeInfo(ref Vp8BoolSymbolSink sink, ArrayView<ushort> window, ArrayView<int> mi, ArrayView<int> a, ArrayView<int> ctx, ArrayView<int> t,
        ArrayView<int> counts, int cnt, ArrayView<int> nearestBuf, int miRow, int miCol, int miRows, int miCols, int rec, int tileMiCol)
    {
        int b = rec * Vp9Mi.Stride, bsize = mi[b + Vp9Mi.SbType];
        bool key = a[Vp9PArg.IntraOnly] != 0, sub8 = bsize < Vp9Mi.Block8x8;
        int grid = a[Vp9PArg.GridOffset];
        int above = -1, left = -1;
        if (miRow != 0) above = mi[grid + rec - miCols];
        if (miCol > tileMiCol) left = mi[grid + rec - 1];

        // read_partition, from the 64x64 node down to the block's own: a node is coded by the block at its top left corner, SPLIT above the block's own node
        int ownPartition = PartitionOf(t, bsize, out int own);
        int aboveSize = 0, leftSize = 0;
        if (above >= 0) aboveSize = t[Vp9T.PartitionContextLookup + mi[above * Vp9Mi.Stride + Vp9Mi.SbType] * 2];
        if (left >= 0) leftSize = t[Vp9T.PartitionContextLookup + mi[left * Vp9Mi.Stride + Vp9Mi.SbType] * 2 + 1];
        for (int level = 3; level >= own; level--)
        {
            int size = 1 << level, half = size >> 1;
            if (((miRow | miCol) & (size - 1)) == 0)
            {
                int partition = 3;
                if (level == own) partition = ownPartition;
                bool hasRows = miRow + half < miRows, hasCols = miCol + half < miCols;
                int pctx = level * 4 + ((leftSize >> level) & 1) * 2 + ((aboveSize >> level) & 1);
                Count(counts, cnt, Vp9Cnt.Partition + pctx * 4 + partition);   // counted when implied too
                for (int k = 0; k < 3; k++)
                {
                    int bit = PartitionBit(partition, k, hasRows, hasCols);
                    if (bit >= 0) Vp8BoolSymbolSink.Put(ref sink, window, bit, key ? t[Vp9T.KfPartitionProbs + pctx * 3 + k] : ctx[Vp9Ctx.Partition + pctx * 3 + k]);
                }
            }
        }

        // read_intra_segment_id / read_inter_segment_id: whether the segment is the one the last map predicts, else its number
        int segment = mi[b + Vp9Mi.SegmentId];
        if (a[Vp9PArg.SegUpdateMap] != 0)
        {
            int predicted = 0;
            if (a[Vp9PArg.SegTemporal] != 0)
            {
                predicted = mi[b + Vp9Mi.SegIdPredicted];
                Vp8BoolSymbolSink.Put(ref sink, window, predicted, a[Vp9PArg.SegPred + Vp9ParseContexts.SegIdPredContext(mi, above, left)]);
            }
            int node = 0;
            for (int k = 2; k >= 0 & predicted == 0; k--)
            {
                int bit = (segment >> k) & 1;
                Vp8BoolSymbolSink.Put(ref sink, window, bit, a[Vp9PArg.SegTree + node]);
                node = 2 * node + 1 + bit;
            }
        }

        // what a segment decides for its blocks is not coded
        bool still = Vp9ParseKernels.SegFeatureActive(a, segment, Vp9ParseKernels.SegLvlSkip), given = Vp9ParseKernels.SegFeatureActive(a, segment, Vp9ParseKernels.SegLvlRefFrame);
        int skip = mi[b + Vp9Mi.Skip];
        if (!still)
        {
            int skipCtx = Vp9ParseContexts.SkipContext(mi, above, left);
            Vp8BoolSymbolSink.Put(ref sink, window, skip, ctx[Vp9Ctx.Skip + skipCtx]);
            Count(counts, cnt, Vp9Cnt.Skip + skipCtx * 2 + skip);
        }
        int reference = mi[b + Vp9Mi.Ref0];
        bool inter = reference > Vp9Mi.IntraFrame;
        if (!key & !given)
        {
            int c = Vp9ParseContexts.IntraInterContext(mi, above, left), bit = inter ? 1 : 0;
            Vp8BoolSymbolSink.Put(ref sink, window, bit, ctx[Vp9Ctx.IntraInter + c]);
            Count(counts, cnt, Vp9Cnt.IntraInter + c * 2 + bit);
        }
        if (a[Vp9EArg.TxModeSelect] != 0 & !sub8 & !(inter & skip != 0))
        {
            // read_selected_tx_size: unary, at most the block's largest size
            int maxTx = t[Vp9T.MaxTxsizeLookup + bsize], tx = mi[b + Vp9Mi.TxSize];
            int c = Vp9ParseContexts.TxSizeContext(mi, above, left, maxTx);
            int probs = maxTx == 1 ? Vp9Ctx.Tx8 + c : maxTx == 2 ? Vp9Ctx.Tx16 + c * 2 : Vp9Ctx.Tx32 + c * 3;
            for (int k = 0; k < maxTx; k++)
                if (tx >= k) Vp8BoolSymbolSink.Put(ref sink, window, tx > k ? 1 : 0, ctx[probs + k]);
            Count(counts, cnt, (maxTx == 1 ? Vp9Cnt.Tx8 + c * 2 : maxTx == 2 ? Vp9Cnt.Tx16 + c * 3 : Vp9Cnt.Tx32 + c * 4) + tx);
        }
        if (inter) PutInterModes(ref sink, window, mi, a, ctx, t, counts, cnt, nearestBuf, miRow, miCol, rec, above, left, still, given);
        else PutIntraModes(ref sink, window, mi, a, ctx, t, counts, cnt, rec, above, left, key);
        return skip;
    }

    /// <summary>read_intra_frame_mode_info's modes (key frames) or read_intra_block_mode_info's: a luma mode (below 8x8 one for each sub-block), the chroma mode.</summary>
    private static void PutIntraModes(ref Vp8BoolSymbolSink sink, ArrayView<ushort> window, ArrayView<int> mi, ArrayView<int> a, ArrayView<int> ctx, ArrayView<int> t,
        ArrayView<int> counts, int cnt, int rec, int above, int left, bool key)
    {
        int b = rec * Vp9Mi.Stride, bsize = mi[b + Vp9Mi.SbType];
        bool sub8 = bsize < Vp9Mi.Block8x8;
        int sizeGroup = sub8 ? 0 : t[Vp9T.SizeGroupLookup + bsize];
        int mode = mi[b + Vp9Mi.Mode];   // below 8x8 the last sub-block's
        for (int j = 0; j < 5; j++)
        {
            // sub-blocks 0..3 (4X8: 0 and 1, 8X4: 0 and 2), from 8x8 up one; then chroma
            bool uv = j == 4;
            bool coded = uv | j == 0 | (sub8 & (bsize == 0 | (bsize == 1 ? j == 1 : j == 2)));
            if (coded)
            {
                int m = uv ? mi[b + Vp9Mi.UvMode] : sub8 ? mi[b + Vp9Mi.BmiMode + j] : mode;
                int probs = uv ? (key ? Vp9T.KfUvModeProb : Vp9Ctx.UvMode) + mode * 9
                    : key ? Vp9ParseKernels.KfYModeProbs(mi, rec, above, left, j) : Vp9Ctx.YMode + sizeGroup * 9;
                int bits = t[Vp9EncT.ModeTok + m * 2], node = 0;
                for (int k = t[Vp9EncT.ModeTok + m * 2 + 1] - 1; k >= 0; k--)
                {
                    int bit = (bits >> k) & 1;
                    Vp8BoolSymbolSink.Put(ref sink, window, bit, key ? t[probs + (node >> 1)] : ctx[probs + (node >> 1)]);
                    node = t[Vp9T.IntraModeTree + node + bit];
                }
                if (!key) Count(counts, cnt, (uv ? Vp9Cnt.UvMode + mode * 10 : Vp9Cnt.YMode + sizeGroup * 10) + m);
            }
        }
    }

    /// <summary>read_inter_block_mode_info: the references (unless the block's segment has <paramref name="given"/> it), the mode (unless its segment is
    /// <paramref name="still"/>), the filter where it is switchable, the MV difference of each reference; below 8x8 the modes and differences of its parts after the filter.</summary>
    private static void PutInterModes(ref Vp8BoolSymbolSink sink, ArrayView<ushort> window, ArrayView<int> mi, ArrayView<int> a, ArrayView<int> ctx, ArrayView<int> t,
        ArrayView<int> counts, int cnt, ArrayView<int> nearestBuf, int miRow, int miCol, int rec, int above, int left, bool still, bool given)
    {
        int b = rec * Vp9Mi.Stride, bsize = mi[b + Vp9Mi.SbType], reference = mi[b + Vp9Mi.Ref0];
        bool two = mi[b + Vp9Mi.Ref1] > Vp9Mi.IntraFrame;
        // read_ref_frames: 0 whether the block has two references (in a frame where blocks may), 1 which one beside the one all those have, 2 LAST or not, 3 GOLDEN or ALTREF
        int always = a[Vp9EArg.CompoundAlways], step = given ? 4 : a[Vp9EArg.Compound] != 0 ? 0 : 2;
        while (step < 4)
        {
            int c, prob, tally, bit;
            if (step == 0)
            {
                c = Vp9ParseContexts.ReferenceModeContext(mi, above, left, always);
                prob = Vp9Ctx.CompInter + c;
                tally = Vp9Cnt.CompInter + c * 2;
                bit = two ? 1 : 0;
            }
            else if (step == 1)
            {
                int place = a[Vp9PArg.SignBias + always], other = a[Vp9EArg.CompoundOther + 1];
                c = Vp9ParseContexts.CompRefContext(mi, above, left, always, a[Vp9EArg.CompoundOther], other, place);
                prob = Vp9Ctx.CompRef + c;
                tally = Vp9Cnt.CompRef + c * 2;
                bit = mi[b + Vp9Mi.Ref0 + (place == 0 ? 1 : 0)] == other ? 1 : 0;
            }
            else if (step == 2)
            {
                c = Vp9ParseContexts.SingleRefP1Context(mi, above, left);
                prob = Vp9Ctx.SingleRef + c * 2;
                tally = Vp9Cnt.SingleRef + c * 4;
                bit = reference != Vp9Mi.LastFrame ? 1 : 0;
            }
            else
            {
                c = Vp9ParseContexts.SingleRefP2Context(mi, above, left);
                prob = Vp9Ctx.SingleRef + c * 2 + 1;
                tally = Vp9Cnt.SingleRef + c * 4 + 2;
                bit = reference != Vp9Mi.GoldenFrame ? 1 : 0;
            }
            Vp8BoolSymbolSink.Put(ref sink, window, bit, ctx[prob]);
            Count(counts, cnt, tally + bit);
            step = step == 0 ? (two ? 1 : 2) : step == 2 & bit != 0 ? 3 : 4;
        }
        var p = PositionOf(a, t, miRow, miCol, bsize);
        int modeCtx = ModeContext(mi, a, t, p, bsize), mode = mi[b + Vp9Mi.Mode];
        bool sub8 = bsize < Vp9Mi.Block8x8;
        if (!still & !sub8) Count(counts, cnt, Vp9Cnt.InterMode + modeCtx * 4 + (mode - Vp9ParseKernels.NearestMv));
        // the inter mode tree, then the filter's: EIGHTTAP 0, SMOOTH 10, SHARP 11
        int depth = ModeDepth(mode);
        bool switchable = a[Vp9PArg.Interp] == (int)Vp9Interp.Switchable;
        int filter = mi[b + Vp9Mi.Interp], filterCtx = switchable ? Vp9ParseContexts.SwitchableInterpContext(mi, above, left) : 0;
        for (int k = still | sub8 ? 3 : 0; k < (switchable ? 5 : 3); k++)
        {
            bool ofMode = k < 3;
            int value = ofMode ? depth : filter, node = ofMode ? k : k - 3;
            if (value >= node)
                Vp8BoolSymbolSink.Put(ref sink, window, value > node ? 1 : 0, ctx[(ofMode ? Vp9Ctx.InterMode + modeCtx * 3 : Vp9Ctx.SwitchableInterp + filterCtx * 2) + node]);
        }
        if (switchable) Count(counts, cnt, Vp9Cnt.SwitchableInterp + filterCtx * 3 + filter);
        for (int j = 0; j < (sub8 ? 4 : 1); j++)
        {
            bool starts = !sub8 | PartStarts(bsize, j);
            int own = sub8 ? mi[b + Vp9Mi.BmiMode + j] : mode;
            if (sub8 & starts)
            {
                int path = ModeDepth(own);
                for (int k = 0; k < 3; k++)
                    if (path >= k) Vp8BoolSymbolSink.Put(ref sink, window, path > k ? 1 : 0, ctx[Vp9Ctx.InterMode + modeCtx * 3 + k]);
                Count(counts, cnt, Vp9Cnt.InterMode + modeCtx * 4 + (own - Vp9ParseKernels.NearestMv));
            }
            for (int r = 0; r < (!starts | own != Vp9ParseKernels.NewMv ? 0 : two ? 2 : 1); r++)
            {
                int mv = mi[b + (sub8 ? Vp9Mi.BmiMv0 + 4 * r + j : Vp9Mi.Mv0 + r)], nearest = nearestBuf[r * a[Vp9PArg.MiRows] * a[Vp9PArg.MiCols] + rec];
                int dRow = Vp9ParseKernels.MvRow(mv) - Vp9ParseKernels.MvRow(nearest), dCol = Vp9ParseKernels.MvCol(mv) - Vp9ParseKernels.MvCol(nearest);
                int joint = (dRow != 0 ? 2 : 0) | (dCol != 0 ? 1 : 0);
                // the joint tree: ZERO 0, HNZVZ (1) 10, HZVNZ (2) 110, HNZVNZ (3) 111
                for (int k = 0; k < 3; k++)
                    if (joint >= k) Vp8BoolSymbolSink.Put(ref sink, window, joint > k ? 1 : 0, ctx[Vp9Ctx.MvJoints + k]);
                Count(counts, cnt, Vp9Cnt.MvJoints + joint);
                for (int k = 0; k < 2; k++)
                    if ((joint & (2 >> k)) != 0)
                        PutMvComponent(ref sink, window, ctx, t, a, counts, cnt, k, k == 0 ? dRow : dCol, a[Vp9PArg.AllowHp] != 0 & Vp9ParseKernels.UseMvHp(nearest));
            }
        }
    }

    /// <summary>vp9_get_mv_class: the class of a vector component's magnitude - 1.</summary>
    internal static int MvClass(int z)
    {
        int c = 0, x = z >> 3;
        for (int i = 0; i < 10; i++)
            if (x > 1)
            {
                x >>= 1;
                c++;
            }
        return z >= 8192 ? 10 : c;
    }

    /// <summary>
    /// read_mv_component, written; vp9_inc_mv's counts of it. <paramref name="fine"/>: the last bit, for eighths of a pixel, is coded; else decoders take it as 1 (an even
    /// difference), but count it.
    /// </summary>
    private static void PutMvComponent(ref Vp8BoolSymbolSink sink, ArrayView<ushort> window, ArrayView<int> ctx, ArrayView<int> t, ArrayView<int> a,
        ArrayView<int> counts, int cnt, int component, int v, bool fine)
    {
        int comp = Vp9Ctx.MvComp + component * Vp9Ctx.MvCompStride, tally = Vp9Cnt.MvComp + component * Vp9Cnt.MvCompStride;
        int sign = v < 0 ? 1 : 0;
        Vp8BoolSymbolSink.Put(ref sink, window, sign, ctx[comp + Vp9Ctx.MvSign]);
        int z = (v < 0 ? -v : v) - 1;
        int c = MvClass(z);
        int o = z - (c != 0 ? 2 << (c + 2) : 0);
        int d = o >> 3, fr = (o >> 1) & 3;
        int bits = a[Vp9EArg.ClassTok + c * 2];
        int node = 0;
        for (int i = a[Vp9EArg.ClassTok + c * 2 + 1] - 1; i >= 0; i--)
        {
            int bit = (bits >> i) & 1;
            Vp8BoolSymbolSink.Put(ref sink, window, bit, ctx[comp + Vp9Ctx.MvClasses + (node >> 1)]);
            node = t[Vp9T.MvClassTree + node + bit];
        }
        // the integer bits: class 0 has one with a probability of its own
        for (int i = 0; i < (c == 0 ? 1 : c); i++)
        {
            int bit = (d >> i) & 1;
            Vp8BoolSymbolSink.Put(ref sink, window, bit, ctx[comp + (c == 0 ? Vp9Ctx.MvClass0 : Vp9Ctx.MvBits + i)]);
            Count(counts, cnt, tally + (c == 0 ? Vp9Cnt.MvClass0 : Vp9Cnt.MvBits + i * 2) + bit);
        }
        // the fraction tree: 0, 10, 110, 111
        int fp = comp + (c == 0 ? Vp9Ctx.MvClass0Fp + d * 3 : Vp9Ctx.MvFp);
        for (int k = 0; k < 3; k++)
            if (fr >= k) Vp8BoolSymbolSink.Put(ref sink, window, fr > k ? 1 : 0, ctx[fp + k]);
        if (fine) Vp8BoolSymbolSink.Put(ref sink, window, o & 1, ctx[comp + (c == 0 ? Vp9Ctx.MvClass0Hp : Vp9Ctx.MvHp)]);
        else Count(counts, cnt, Vp9InterEntropy.ImpliedCounts - Vp9InterEntropy.Counts + component * 2 + (c == 0 ? 0 : 1));
        Count(counts, cnt, tally + Vp9Cnt.MvSign + sign);
        Count(counts, cnt, tally + Vp9Cnt.MvClasses + c);
        Count(counts, cnt, tally + (c == 0 ? Vp9Cnt.MvClass0Fp + d * 4 : Vp9Cnt.MvFp) + fr);
        Count(counts, cnt, tally + (c == 0 ? Vp9Cnt.MvClass0Hp : Vp9Cnt.MvHp) + (o & 1));
    }

    /// <summary>The coefficient tokens of a block that is not skipped, plane after plane, its transform blocks in raster order (parse_block's order).</summary>
    private static void PutCoefficients(ref Vp8BoolSymbolSink sink, ArrayView<ushort> window, ArrayView<short> levels, ArrayView<int> mi, ArrayView<int> sbBuf,
        ArrayView<int> a, ArrayView<int> ctx, ArrayView<int> t, ArrayView<int> counts, int cnt, int miRow, int miCol, int miRows, int miCols, int rec, int tileMiCol)
    {
        int b = rec * Vp9Mi.Stride, bsize = mi[b + Vp9Mi.SbType];
        int inter = mi[b + Vp9Mi.Ref0] > Vp9Mi.IntraFrame ? 1 : 0;
        int sbCols = a[Vp9PArg.SbCols], grid = a[Vp9PArg.GridOffset];
        int tb = ((miRow >> 3) * sbCols + (miCol >> 3)) * Vp9PLayout.SbStride;
        int e = tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
        // one loop over the planes' transform blocks: one call site of the token writer
        int plane = 0, k = 0;
        while (plane < 3)
        {
            int sx = plane == 0 ? 0 : a[Vp9PArg.SsX], sy = plane == 0 ? 0 : a[Vp9PArg.SsY];
            int tx = PlaneTx(mi, t, b, plane, sx, sy);
            int bx4 = (miCol * 2) >> sx, by4 = (miRow * 2) >> sy;
            int across = TxAcross(t, bsize, tx, sx, bx4, (miCols * 2) >> sx);
            int rows4 = (t[Vp9T.Num8x8BlocksHighLookup + bsize] * 2) >> sy;
            if (rows4 > ((miRows * 2) >> sy) - by4) rows4 = ((miRows * 2) >> sy) - by4;
            int blocks = across * ((rows4 + (1 << tx) - 1) >> tx);
            int down = k / across, x4 = bx4 + ((k - down * across) << tx), y4 = by4 + (down << tx);
            int type = 0;
            if (inter == 0 & plane == 0 & a[Vp9PArg.Lossless] == 0)
            {
                int mode = bsize < Vp9Mi.Block8x8 ? mi[b + Vp9Mi.BmiMode + k] : mi[b + Vp9Mi.Mode];
                type = t[Vp9T.IntraModeToTxTypeLookup + mode];
            }
            int start = CoefContext(mi, sbBuf, t, plane, tx, x4, y4, sx, sy, miCols, miRows, sbCols, grid, tileMiCol);
            int eob = sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane] + k];
            int model = (tx * 2 + (plane == 0 ? 0 : 1)) * 2 + inter;
            PutTokens(ref sink, window, levels, sbBuf[e + Vp9PLayout.BlkDqY + plane] + (k << (2 * tx + 4)), ctx, t, counts, cnt, tx, Vp9PScan.Offset(tx, type), model, start, eob, a[Vp9PArg.BitDepth]);
            k++;
            if (k >= blocks)
            {
                k = 0;
                plane++;
            }
        }
    }

    /// <summary>A coefficient's class for the contexts of later ones (vp9_pt_energy_class of its token).</summary>
    internal static int Energy(int level)
    {
        int m = level < 0 ? -level : level;
        return m < 3 ? m : m < 5 ? 3 : m < 11 ? 4 : 5;
    }

    /// <summary>The token of a magnitude of 2 or more: TWO 2, THREE 3, FOUR 4, CATEGORY1 5 .. CATEGORY6 10.</summary>
    internal static int TokenOf(int magnitude)
        => magnitude < 5 ? magnitude : magnitude < 7 ? 5 : magnitude < 11 ? 6 : magnitude < 19 ? 7 : magnitude < 35 ? 8 : magnitude < 67 ? 9 : 10;

    /// <summary>
    /// The tokens of one transform block (decode_coefs, written): its levels at <paramref name="at"/> in raster order, <paramref name="eob"/> of them in scan
    /// order. The context of a coefficient is made from the levels of its two neighbours, which the scan has passed.
    /// </summary>
    private static void PutTokens(ref Vp8BoolSymbolSink sink, ArrayView<ushort> window, ArrayView<short> levels, int at, ArrayView<int> ctx, ArrayView<int> t,
        ArrayView<int> counts, int cnt, int tx, int scan, int model, int start, int eob, int depth)
    {
        int n = 16 << (2 * tx), probs = Vp9Ctx.Coef + model * 108, tally = Vp9Cnt.Coef + model * 144, branch = Vp9Cnt.EobBranch + model * 36;
        int c = 0;
        bool check = true;   // no end-of-block symbol after a zero
        while (c < n)
        {
            int entry = t[scan + c], context = start;
            if (c > 0) context = (1 + Energy(levels[at + ((entry >> 10) & 1023)]) + Energy(levels[at + (entry >> 20)])) >> 1;
            int cell = Vp9ParseKernels.CoefBand(tx, c) * 6 + context;
            bool more = c < eob;
            if (check)
            {
                Vp8BoolSymbolSink.Put(ref sink, window, more ? 1 : 0, ctx[probs + cell * 3]);
                Count(counts, cnt, branch + cell);
            }
            int seen = 3;   // the model token counted: ZERO 0, ONE 1, TWO and up 2, end of block 3
            if (more)
            {
                int value = levels[at + (entry & 1023)], magnitude = value < 0 ? -value : value;
                seen = magnitude > 1 ? 2 : magnitude;
                Vp8BoolSymbolSink.Put(ref sink, window, magnitude != 0 ? 1 : 0, ctx[probs + cell * 3 + 1]);
                if (magnitude != 0)
                {
                    int pivot = ctx[probs + cell * 3 + 2];
                    Vp8BoolSymbolSink.Put(ref sink, window, magnitude > 1 ? 1 : 0, pivot);
                    // the token under the pivot (its path in vp9_coef_con_tree), then its extra bits, then the sign
                    int token = magnitude > 1 ? TokenOf(magnitude) : 0;
                    if (token != 0) Count(counts, cnt, Vp9InterEntropy.TokenCounts - Vp9InterEntropy.Counts + (model * 36 + cell) * 9 + token - 2);
                    int info = t[Vp9PScan.TokenInfo + token];
                    int extraBits = magnitude > 1 ? (info >> 10) & 15 : 0, extraProbs = info >> 14;
                    if (token == 10 & depth > 8)   // category 6 with 16 or 18 extra bits (decode_coefs)
                    {
                        extraBits = depth == 12 ? 18 : 16;
                        extraProbs = Vp9PScan.Cat6High12 + (depth == 12 ? 0 : 2);
                    }
                    int length = magnitude > 1 ? (token == 2 ? 2 : token <= 6 ? 3 : 4) : 0;
                    int path = token == 2 ? 0 : token <= 6 ? token - 1 : token + 5;
                    int extra = magnitude - ((info >> 3) & 127), row = Vp9T.Pareto8Full + (pivot - 1) * 8, node = 0;
                    for (int k = 0; k <= length + extraBits; k++)
                    {
                        int bit, prob = 128;
                        if (k < length)
                        {
                            bit = (path >> (length - 1 - k)) & 1;
                            prob = t[row + (node >> 1)];
                            node = t[Vp9PScan.CoefConTree + node + bit];
                        }
                        else if (k < length + extraBits)
                        {
                            bit = (extra >> (length + extraBits - 1 - k)) & 1;
                            prob = t[extraProbs + k - length];
                        }
                        else bit = value < 0 ? 1 : 0;
                        Vp8BoolSymbolSink.Put(ref sink, window, bit, prob);
                    }
                }
            }
            Count(counts, cnt, tally + cell * 4 + seen);
            check = seen != 0;
            c = more ? c + 1 : n;
        }
    }
}

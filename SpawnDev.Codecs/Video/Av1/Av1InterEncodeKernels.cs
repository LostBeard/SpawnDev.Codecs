// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 inter frame encoding, milestone M1 (Plans/PLAN-Encoders-Full-Coverage.md, step 1): every block is inter, reference
// LAST_FRAME, mode GLOBALMV (identity global motion: a zero vector) and skipped, so the frame repeats its reference.
//
// Two passes:
//   1. Mode info (one thread per 4x4 cell): the frame's mode-info grid, in the DECODER's layout (Av1Mi).
//   2. Symbols (one thread per 16x16 slot, like the key frame's symbol pass): each block's syntax. Its contexts come from
//      the decoder's own helpers on the finished grid (Av1ParseKernels.IntraInterCtx / AddOne / CountCtx, Av1MvRef.Find),
//      so the encoder and the decoder cannot disagree. The contexts look only at blocks earlier in decode order, whose
//      cells hold the same values the decoder sees, so the slots are independent.
// The key frame's range coder pass (Av1FrameSequentialEncodeKernel.Av1RangeCodeTileKernel) then codes the entries.

using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Kernels of the AV1 inter frame encoder (see the file header).</summary>
internal static class Av1InterEncodeKernels
{
    /// <summary>Constant int buffer: the frame meta (<see cref="Av1FrameMeta"/>), the default CDFs of the frame's q context
    /// (<see cref="Av1ContextLayout"/>), the decoder's tables (<see cref="Av1Tables"/>).</summary>
    public const int MetaAt = 0, CtxAt = Av1FrameMeta.Size, TabAt = CtxAt + Av1ContextLayout.Size;

    /// <summary>Scratch ints per symbol thread: the MV stack search, then the 8 neighbour reference counts.</summary>
    public const int LocInts = Av1MvRef.Ints + 8;

    private const int LastFrame = 1, NoneFrame = -1;
    private const int GlobalMvMode = 15;
    private const int Block8x8 = 3, Block16x16 = 6;
    private const int PartitionNone = 0;

    /// <summary>The constant buffer of a frame (host-built metadata and constant tables, no codec data).</summary>
    public static int[] BuildConstants(Av1FrameSeqEncodeParams p)
    {
        var tables = Av1TableData.Data;
        var c = new int[TabAt + tables.Length];
        c[MetaAt + Av1FrameMeta.MiCols] = p.FrameMiCols;
        c[MetaAt + Av1FrameMeta.MiRows] = p.FrameMiRows;
        c[MetaAt + Av1FrameMeta.MiStride] = p.FrameMiCols;
        c[MetaAt + Av1FrameMeta.MibSizeLog2] = 4;        // 64x64 superblocks
        // zero = what the inter header signals: no order hints, no ref-frame MVs, IDENTITY global motion, no high precision,
        // no integer MVs, no reference sign bias
        int row = Av1DefaultContext.QContext(p.BaseQIndex) * Av1ContextLayout.Size;
        var cdfs = Av1DefaultContext.All;
        for (int i = 0; i < Av1ContextLayout.Size; i++) c[CtxAt + i] = cdfs[row + i];
        Array.Copy(tables, 0, c, TabAt, tables.Length);
        return c;
    }

    /// <summary>A 16x16 position that starts inside the picture is one 16x16 block when all of it is inside, else 8x8 blocks.</summary>
    private static bool Whole16(Av1FrameSeqEncodeParams p, int miRow16, int miCol16)
        => (miRow16 + 2 < p.FrameMiRows) & (miCol16 + 2 < p.FrameMiCols);

    /// <summary>Mode info pass: thread = one mode-info cell (row * FrameMiCols + col).</summary>
    public static void ModeInfoKernel(Index1D i, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        bool whole = Whole16(p, row & ~3, col & ~3);
        int mask = whole ? ~3 : ~1;
        int m = i * Av1Mi.Stride;
        for (int k = 0; k < Av1Mi.Stride; k++) mi[m + k] = 0;
        mi[m + Av1Mi.BSize] = (whole ? Block16x16 : Block8x8) + 1;
        mi[m + Av1Mi.YMode] = GlobalMvMode;
        mi[m + Av1Mi.Skip] = 1;
        mi[m + Av1Mi.TxSize] = whole ? 2 : 1;            // TX_16X16 / TX_8X8 (TX_MODE_LARGEST)
        mi[m + Av1Mi.InterTxSize] = whole ? 2 : 1;
        mi[m + Av1Mi.RefFrame] = LastFrame;
        mi[m + Av1Mi.RefFrame1] = NoneFrame;
        mi[m + Av1Mi.QIndex] = p.BaseQIndex;
        mi[m + Av1Mi.CompIdx] = 1;
        mi[m + Av1Mi.Partition] = PartitionNone;
        mi[m + Av1Mi.Origin] = ((row & mask) << 16) | (col & mask);
    }

    /// <summary>
    /// Symbol pass: working thread t = (tile g = t / WaveSlots, slot waveStart + t % WaveSlots), entries into the thread's
    /// symbol slot (Av1SymbolStreamGpu), as the key frame's Av1SymbolizeKernel does.
    /// </summary>
    public static void SymbolizeKernel(
        Index1D idx,
        ArrayView<ushort> constsUshort, ArrayView<int> constants,
        ArrayView<int> mi, ArrayView<int> sym, ArrayView<int> scratch,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart)
    {
        int t = SerialThreadPlacement.WorkingThread(s.Placement, idx.X);
        if (t < 0) return;
        int g = t / s.WaveSlots;
        int slot = waveStart + (t - g * s.WaveSlots);
        var tp = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        long slotBase = (long)t * Av1SymbolStreamGpu.SlotInts;
        int sbCols = (tp.TileMiColEnd - tp.TileMiColStart + 15) >> 4;
        int sbRows = (tp.TileMiRowEnd - tp.TileMiRowStart + 15) >> 4;
        int n = 0;
        if (slot < sbRows * sbCols * 16)
            SymbolizeSlot(sym, slotBase, ref n, constsUshort, constants, mi,
                scratch.SubView((long)t * LocInts, LocInts), slot, sbCols, tp);
        sym[slotBase] = n;
    }

    /// <summary>The slot's partition syntax (the key frame's: the same block sizes), then its one or up to four blocks.</summary>
    private static void SymbolizeSlot(
        ArrayView<int> sym, long slotBase, ref int n,
        ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi, ArrayView<int> loc,
        int slot, int sbCols, Av1FrameSeqEncodeParams p)
    {
        int sb = slot >> 4, q = slot & 15;
        int sbRow = sb / sbCols, sbCol = sb - sbRow * sbCols;
        int sbMiRow = p.TileMiRowStart + sbRow * 16, sbMiCol = p.TileMiColStart + sbCol * 16;
        int q32 = q >> 2, q16 = q & 3;
        int miRow32 = sbMiRow + (q32 >> 1) * 8, miCol32 = sbMiCol + (q32 & 1) * 8;
        int miRow16 = miRow32 + (q16 >> 1) * 4, miCol16 = miCol32 + (q16 & 1) * 4;

        if (q == 0)
            Av1FrameSequentialEncodeKernel.SymbolizeSplit(sym, slotBase, ref n, constsUshort, p, sbMiRow, sbMiCol, 12, 8);
        if (!((miRow32 < p.FrameMiRows) & (miCol32 < p.FrameMiCols))) return;
        if (q16 == 0)
            Av1FrameSequentialEncodeKernel.SymbolizeSplit(sym, slotBase, ref n, constsUshort, p, miRow32, miCol32, 9, 4);
        if (!((miRow16 < p.FrameMiRows) & (miCol16 < p.FrameMiCols))) return;

        bool whole = Whole16(p, miRow16, miCol16);
        if (whole)
            Av1FrameSequentialEncodeKernel.SymbolizePartition(sym, slotBase, ref n, constsUshort, p, miRow16, miCol16, Block16x16, PartitionNone);
        else
            Av1FrameSequentialEncodeKernel.SymbolizeSplit(sym, slotBase, ref n, constsUshort, p, miRow16, miCol16, Block16x16, 2);

        int blocks = whole ? 1 : 4;
        for (int k = 0; k < blocks; k++)
        {
            int miRow = miRow16 + (k >> 1) * 2, miCol = miCol16 + (k & 1) * 2;
            if ((miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))
            {
                if (!whole)
                    Av1FrameSequentialEncodeKernel.SymbolizePartition(sym, slotBase, ref n, constsUshort, p, miRow, miCol, Block8x8, PartitionNone);
                SymbolizeInterBlock(sym, slotBase, ref n, constants, mi, loc, miRow, miCol, whole ? Block16x16 : Block8x8, whole ? 4 : 2, p);
            }
        }
    }

    /// <summary>
    /// inter_frame_mode_info of a skipped GLOBALMV block on LAST_FRAME: skip, is_inter, single_ref_p1 / p3 / p4, new_mv,
    /// zero_mv. Nothing else is coded: no segmentation, CDEF or delta q; TX_MODE_LARGEST; the frame's filter, SIMPLE motion.
    /// </summary>
    private static void SymbolizeInterBlock(
        ArrayView<int> sym, long slotBase, ref int n,
        ArrayView<int> constants, ArrayView<int> mi, ArrayView<int> loc,
        int miRow, int miCol, int bsize, int size4, Av1FrameSeqEncodeParams p)
    {
        var st = constants.SubView(MetaAt, Av1FrameMeta.Size);
        var tab = constants.SubView(TabAt, constants.IntLength - TabAt);
        bool up = miRow > p.TileMiRowStart, left = miCol > p.TileMiColStart;
        int a = up ? ((miRow - 1) * p.FrameMiCols + miCol) * Av1Mi.Stride : -1;
        int l = left ? (miRow * p.FrameMiCols + miCol - 1) * Av1Mi.Stride : -1;

        int skipCtx = (a >= 0 ? mi[a + Av1Mi.Skip] : 0) + (l >= 0 ? mi[l + Av1Mi.Skip] : 0);
        Bool(sym, slotBase, ref n, constants, Av1ContextLayout.SkipTxfmCdfs + skipCtx * 3, 1);
        Bool(sym, slotBase, ref n, constants, Av1ContextLayout.IntraInterCdf + Av1ParseKernels.IntraInterCtx(mi, a, l) * 3, 1);

        // single_ref_p1, p3, p4 = 0: LAST_FRAME (contexts: the neighbours' reference counts)
        int cnt = Av1MvRef.Ints;
        for (int i = 0; i < 8; i++) loc[cnt + i] = 0;
        Av1ParseKernels.AddOne(loc, cnt, mi, a);
        Av1ParseKernels.AddOne(loc, cnt, mi, l);
        int last12 = loc[cnt + 1] + loc[cnt + 2], last34 = loc[cnt + 3] + loc[cnt + 4];
        int backward = loc[cnt + 5] + loc[cnt + 6] + loc[cnt + 7];
        SingleRef(sym, slotBase, ref n, constants, Av1ParseKernels.CountCtx(last12 + last34, backward), 0);
        SingleRef(sym, slotBase, ref n, constants, Av1ParseKernels.CountCtx(last12, last34), 2);
        SingleRef(sym, slotBase, ref n, constants, Av1ParseKernels.CountCtx(loc[cnt + 1], loc[cnt + 2]), 3);

        // new_mv = 1 (not NEWMV), zero_mv = 0 (GLOBALMV), in the mode context of the MV stack search
        var blk = new Av1MvRef.Block
        {
            MiRow = miRow, MiCol = miCol, W4 = size4, H4 = size4, Bsize = bsize, Partition = PartitionNone,
            TileRowStart = p.TileMiRowStart, TileRowEnd = p.TileMiRowEnd,
            TileColStart = p.TileMiColStart, TileColEnd = p.TileMiColEnd,
            Up = up, Left = left,
        };
        Av1MvRef.Find(st, mi, tab, ref blk, Av1MvRef.RefFrameType(LastFrame, NoneFrame), loc, 0, out int modeCtx);
        int ctx = Av1MvRef.ModeContextAnalyzer(modeCtx, NoneFrame);
        Bool(sym, slotBase, ref n, constants, Av1ContextLayout.NewmvCdf + (ctx & 7) * 3, 1);
        Bool(sym, slotBase, ref n, constants, Av1ContextLayout.ZeromvCdf + ((ctx >> 3) & 1) * 3, 0);
    }

    /// <summary>single_ref_p(pos + 1), value 0.</summary>
    private static void SingleRef(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, int ctx, int pos)
        => Bool(sym, slotBase, ref n, constants, Av1ContextLayout.SingleRefCdf + (ctx * 6 + pos) * 3, 0);

    /// <summary>A two-valued symbol with the default CDF at <paramref name="cdf"/> of the context layout.</summary>
    private static void Bool(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, int cdf, int value)
        => Av1SymbolStreamGpu.Cdf(sym, slotBase, ref n, value, constants, CtxAt + cdf, 2);
}

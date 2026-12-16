// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 inter frame encoding, milestone M3 (Plans/PLAN-Encoders-Full-Coverage.md, step 1): every block is inter on LAST_FRAME:
// GLOBALMV (identity global motion: a zero vector) where its motion vector is zero, else NEWMV, with a DCT_DCT residual of its
// largest transforms, or skipped where nothing is left to code.
//
// Passes:
//   0. Motion vectors, one per 16x16 position: the VP9 encoder's full-pel pyramid search (Vp9MotionSearchKernels; the units
//      and the packing are the same).
//   1. Mode info (one thread per 4x4 cell): the frame's mode-info grid, in the DECODER's layout (Av1Mi). The frame's
//      prediction is then the decoder's own kernel on it (Av1InterPred.InterPredKernel), so both reconstruct the same.
//   2. Residual (one thread per 16x16 position; no block depends on another's reconstruction): source - prediction through the
//      key frame encoder's transform, quantizer and reconstruction (Av1FrameSequentialEncodeKernel.CodeResidual).
//   3. Skip (one thread per cell): the skip flag of every block without a coefficient.
//   4. Symbols (one thread per 16x16 slot, like the key frame's symbol pass): each block's syntax. Its contexts come from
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

    /// <summary>Scratch ints per symbol thread (after the threads' symbol slots, in their buffer: WebGPU binds at most 7 views
    /// next to the two parameter structs): the MV stack search, then the 8 neighbour reference counts.</summary>
    public const int LocInts = Av1MvRef.Ints + 8;

    private const int LastFrame = 1, NoneFrame = -1;
    private const int GlobalMvMode = 15, NewMvMode = 16;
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
        // what the prediction reads: 8-bit 4:2:0, the planes as the key frame encoder's reconstruction has them (the same layout
        // for the frame and its one reference, unscaled, which is read inside the picture: samples past it repeat its edge)
        c[MetaAt + Av1FrameMeta.NumPlanes] = 3;
        c[MetaAt + Av1FrameMeta.SsX] = 1; c[MetaAt + Av1FrameMeta.SsY] = 1;
        c[MetaAt + Av1FrameMeta.BitDepth] = 8;
        for (int plane = 0; plane < 3; plane++)
        {
            int at = plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff, stride = plane == 0 ? p.ReconWidth : p.ReconWidth >> 1;
            c[MetaAt + Av1FrameMeta.PlaneAt + plane] = at; c[MetaAt + Av1FrameMeta.PlaneStride + plane] = stride;
            for (int rf = 1; rf < 8; rf++)
            {
                c[MetaAt + Av1FrameMeta.RefPlaneAt + rf * 3 + plane] = at; c[MetaAt + Av1FrameMeta.RefPlaneStride + rf * 3 + plane] = stride;
                c[MetaAt + Av1FrameMeta.RefPlaneW + rf * 3 + plane] = plane == 0 ? p.Width : p.ChromaWidth;
                c[MetaAt + Av1FrameMeta.RefPlaneH + rf * 3 + plane] = plane == 0 ? p.Height : p.ChromaHeight;
            }
        }
        for (int rf = 0; rf < 8; rf++)
        {
            c[MetaAt + Av1FrameMeta.RefScaleX + rf] = 1 << 14; c[MetaAt + Av1FrameMeta.RefScaleY + rf] = 1 << 14;
            c[MetaAt + Av1FrameMeta.RefStepX + rf] = 1024; c[MetaAt + Av1FrameMeta.RefStepY + rf] = 1024;
        }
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

    /// <summary>16x16 positions across the picture: the motion vectors' stride.</summary>
    public static int Cols16(Av1FrameSeqEncodeParams p) => (p.FrameMiCols + 3) >> 2;

    /// <summary>One thread per sample: a plane set of bytes (the key frame encoder's reconstruction) as the int samples the prediction reads.</summary>
    public static void ToSamplesKernel(Index1D i, ArrayView<byte> src, ArrayView<int> dst) => dst[i] = src[i];

    /// <summary>One thread per pixel of the picture's luma: the reference's, tightly packed (the motion search reads bytes).</summary>
    public static void LumaKernel(Index1D i, ArrayView<int> samples, ArrayView<byte> luma, int width, int stride)
    {
        int y = i / width;
        luma[i] = (byte)samples[y * stride + (i - y * width)];
    }

    /// <summary>One thread per output byte: the picture's planes (Y, U, V, cropped, tightly packed) of a frame's samples.</summary>
    public static void PackKernel(Index1D i, ArrayView<int> samples, ArrayView<byte> dst, Av1FrameSeqEncodeParams p)
    {
        int yLen = p.Width * p.Height, uvLen = p.ChromaWidth * p.ChromaHeight;
        int k = i, at = 0, w = p.Width, stride = p.ReconWidth;
        if (i >= yLen)
        {
            w = p.ChromaWidth; stride = p.ReconWidth >> 1;
            k = i - yLen; at = p.ReconUOff;
            if (k >= uvLen) { k -= uvLen; at = p.ReconVOff; }
        }
        int y = k / w;
        dst[i] = (byte)samples[at + y * stride + (k - y * w)];
    }

    /// <summary>Mode info pass: thread = one mode-info cell (row * FrameMiCols + col); <paramref name="mvs"/> has a vector per 16x16 position.</summary>
    public static void ModeInfoKernel(Index1D i, ArrayView<int> mi, ArrayView<int> mvs, Av1FrameSeqEncodeParams p)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        bool whole = Whole16(p, row & ~3, col & ~3);
        int mask = whole ? ~3 : ~1;
        int m = i * Av1Mi.Stride;
        for (int k = 0; k < Av1Mi.Stride; k++) mi[m + k] = 0;
        mi[m + Av1Mi.BSize] = (whole ? Block16x16 : Block8x8) + 1;
        int mv = mvs[(row >> 2) * Cols16(p) + (col >> 2)];
        mi[m + Av1Mi.YMode] = mv == 0 ? GlobalMvMode : NewMvMode;
        mi[m + Av1Mi.Mv0] = mv;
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

    /// <summary>The tile a 16x16 position is in, its parameters, and the position's slot in the tile's coefficient buffer.</summary>
    private static int SlotOf(Av1FrameSeqEncodeParams p, int miRow, int miCol, int coefStride, out Av1FrameSeqEncodeParams tile, out int slotBase)
    {
        int g = miRow / (p.TileHeightSb * 16) * p.TileCols + miCol / (p.TileWidthSb * 16);
        tile = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        int row = (miRow - tile.TileMiRowStart) >> 2, col = (miCol - tile.TileMiColStart) >> 2;
        int sb = (row >> 2) * SbCols(tile) + (col >> 2);
        int z = (((row >> 1) & 1) * 2 + ((col >> 1) & 1)) * 4 + (row & 1) * 2 + (col & 1);
        slotBase = g * coefStride + (sb * 16 + z) * Av1FrameSequentialEncodeKernel.SlotInts;
        return g;
    }

    private static int SbCols(Av1FrameSeqEncodeParams tile) => (tile.TileMiColEnd - tile.TileMiColStart + 15) >> 4;

    /// <summary>Bytes of prediction scratch per residual thread (one 16x16 block).</summary>
    public const int PredictBytes = 256;

    /// <summary>
    /// Residual pass: thread = one 16x16 position (raster, from <paramref name="start"/>). <paramref name="frame"/> has the
    /// frame's prediction and gets its reconstruction; the coefficients and entropy contexts go to the position's slot of
    /// <paramref name="coefs"/>, laid out as the key frame's transform pass leaves them.
    /// </summary>
    public static void ResidualKernel(
        Index1D i, ArrayView<byte> src, ArrayView<int> frame, ArrayView<int> coefs, ArrayView<short> dcAcQuant,
        ArrayView<byte> xfByte, ArrayView<int> xfInt, ArrayView<short> xfShort,
        Av1FrameSeqEncodeParams p, int start, int coefStride)
    {
        int cols = Cols16(p), pos = start + i;
        int miRow = pos / cols * 4, miCol = (pos - pos / cols * cols) * 4;
        if (!((miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        SlotOf(p, miRow, miCol, coefStride, out _, out int slotBase);
        int qDc = dcAcQuant[p.BaseQIndex], qAc = dcAcQuant[256 + p.BaseQIndex];
        var bytes = xfByte.SubView((long)(int)i * PredictBytes, PredictBytes);
        var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        bool whole = Whole16(p, miRow, miCol);
        int blocks = whole ? 1 : 4;
        for (int k = 0; k < blocks; k++)
        {
            int r = miRow + (k >> 1) * 2, c = miCol + (k & 1) * 2;
            if ((r < p.FrameMiRows) & (c < p.FrameMiCols))
            {
                int coefBase = slotBase + (whole ? 0 : k * Av1FrameSequentialEncodeKernel.CoefsPerLeaf8);
                int ctxBase = slotBase + Av1FrameSequentialEncodeKernel.CoefsPerSlot + (whole ? 0 : k * 3);
                // one call site per transform size, the size a constant (as the key frame's TransformLeaf)
                if (whole) ResidualPlane(src, frame, coefs, coefBase, ctxBase, qDc, qAc, bytes, ints, shorts, r, c, 0, 16, 2, p);
                int last8 = whole ? 2 : 0;
                for (int plane = whole ? 1 : 0; plane <= last8; plane++)
                    ResidualPlane(src, frame, coefs, plane == 0 ? coefBase : coefBase + 256 + (plane - 1) * 64, ctxBase + plane,
                        qDc, qAc, bytes, ints, shorts, r, c, plane, 8, 1, p);
                for (int plane = whole ? 3 : 1; plane <= 2; plane++)
                    ResidualPlane(src, frame, coefs, coefBase + 64 + (plane - 1) * 16, ctxBase + plane,
                        qDc, qAc, bytes, ints, shorts, r, c, plane, 4, 0, p);
            }
        }
    }

    /// <summary>One transform block of an inter block: its prediction out of the frame, the shared residual coding, the reconstruction back.</summary>
    private static void ResidualPlane(
        ArrayView<byte> src, ArrayView<int> frame, ArrayView<int> coefs, int coefBase, int ctxIndex, int qDc, int qAc,
        ArrayView<byte> xfByte, ArrayView<int> xfInt, ArrayView<short> xfShort,
        int miRow, int miCol, int plane, int size, int txSizeIdx, Av1FrameSeqEncodeParams p)
    {
        bool luma = plane == 0;
        int x = luma ? miCol * 4 : miCol * 2, y = luma ? miRow * 4 : miRow * 2;
        int stride = luma ? p.ReconWidth : p.ReconWidth >> 1;
        int at = (luma ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff) + y * stride + x;
        for (int r = 0; r < size; r++)
            for (int c = 0; c < size; c++) xfByte[r * size + c] = (byte)frame[at + r * stride + c];
        Av1FrameSequentialEncodeKernel.CodeResidual(
            src, luma ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff,
            luma ? p.Width : p.ChromaWidth, luma ? p.Width : p.ChromaWidth, luma ? p.Height : p.ChromaHeight,
            xfByte, 0, size, coefs, coefBase, ctxIndex, qDc, qAc, xfByte, 0, xfInt, xfShort, x, y, size, size, txSizeIdx);
        for (int r = 0; r < size; r++)
            for (int c = 0; c < size; c++) frame[at + r * stride + c] = xfByte[r * size + c];
    }

    /// <summary>Skip pass: thread = one mode-info cell; its block's skip flag (no coefficient in any plane).</summary>
    public static void SkipKernel(Index1D i, ArrayView<int> mi, ArrayView<int> coefs, Av1FrameSeqEncodeParams p, int coefStride)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        SlotOf(p, row, col, coefStride, out _, out int slotBase);
        int at = slotBase + Av1FrameSequentialEncodeKernel.CoefsPerSlot;
        if (!Whole16(p, row & ~3, col & ~3)) at += (((row >> 1) & 1) * 2 + ((col >> 1) & 1)) * 3;
        mi[i * Av1Mi.Stride + Av1Mi.Skip] = (coefs[at] | coefs[at + 1] | coefs[at + 2]) == 0 ? 1 : 0;
    }

    /// <summary>
    /// Symbol pass: working thread t = (tile g = t / WaveSlots, slot waveStart + t % WaveSlots), entries into the thread's
    /// symbol slot (Av1SymbolStreamGpu), as the key frame's Av1SymbolizeKernel does.
    /// </summary>
    public static void SymbolizeKernel(
        Index1D idx,
        ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants,
        ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> sym, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart)
    {
        int t = SerialThreadPlacement.WorkingThread(s.Placement, idx.X);
        if (t < 0) return;
        int g = t / s.WaveSlots;
        int slot = waveStart + (t - g * s.WaveSlots);
        var tp = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        tp.LevelsOff = 0;
        long slotBase = (long)t * Av1SymbolStreamGpu.SlotInts;
        long scratchAt = (long)p.TileCols * p.TileRows * s.WaveSlots * Av1SymbolStreamGpu.SlotInts + (long)t * LocInts;
        int sbCols = SbCols(tp);
        int sbRows = (tp.TileMiRowEnd - tp.TileMiRowStart + 15) >> 4;
        int n = 0;
        if (slot < sbRows * sbCols * 16)
            SymbolizeSlot(sym, slotBase, ref n, constsByte, constsUshort, constants, mi, coefs.SubView((long)g * s.CoefStride, s.CoefStride),
                levels.SubView((long)t * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength),
                sym.SubView(scratchAt, LocInts), slot, sbCols, tp);
        sym[slotBase] = n;
    }

    /// <summary>The slot's partition syntax (the key frame's: the same block sizes), then its one or up to four blocks.</summary>
    private static void SymbolizeSlot(
        ArrayView<int> sym, long slotBase, ref int n,
        ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
        ArrayView<int> coefs, ArrayView<byte> levels, ArrayView<int> loc,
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
                if (mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.Skip] == 0)
                    SymbolizeCoefficients(sym, slotBase, ref n, constsByte, constsUshort, coefs,
                        slot * Av1FrameSequentialEncodeKernel.SlotInts + (whole ? 0 : k * Av1FrameSequentialEncodeKernel.CoefsPerLeaf8),
                        levels, sbCols, miRow, miCol, whole, p);
            }
        }
    }

    /// <summary>The three planes' coefficients of a block that is not skipped (as the key frame's SymbolizeLeaf: a call site per transform size).</summary>
    private static void SymbolizeCoefficients(
        ArrayView<int> sym, long slotBase, ref int n, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort,
        ArrayView<int> coefs, int coefBase, ArrayView<byte> levels, int sbCols, int miRow, int miCol, bool whole, Av1FrameSeqEncodeParams p)
    {
        int size = whole ? 4 : 2;
        if (whole)
            Av1FrameSequentialEncodeKernel.SymbolizePlane(sym, slotBase, ref n, constsByte, constsUshort, coefs, coefBase, levels, sbCols,
                miRow, miCol, 0, 2, size, size, p, inter: true);
        int last8 = whole ? 2 : 0;
        for (int plane = whole ? 1 : 0; plane <= last8; plane++)
            Av1FrameSequentialEncodeKernel.SymbolizePlane(sym, slotBase, ref n, constsByte, constsUshort, coefs,
                plane == 0 ? coefBase : coefBase + 256 + (plane - 1) * 64, levels, sbCols, miRow, miCol, plane, 1, size, size, p, inter: true);
        for (int plane = whole ? 3 : 1; plane <= 2; plane++)
            Av1FrameSequentialEncodeKernel.SymbolizePlane(sym, slotBase, ref n, constsByte, constsUshort, coefs,
                coefBase + 64 + (plane - 1) * 16, levels, sbCols, miRow, miCol, plane, 0, size, size, p, inter: true);
    }

    /// <summary>
    /// inter_frame_mode_info of a GLOBALMV or NEWMV block on LAST_FRAME: skip, is_inter, single_ref_p1 / p3 / p4, new_mv,
    /// then zero_mv (GLOBALMV) or drl_mode and the vector (NEWMV). Nothing else is coded: no segmentation, CDEF or delta q; TX_MODE_LARGEST; the frame's filter, SIMPLE motion.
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

        int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        int skipCtx = (a >= 0 ? mi[a + Av1Mi.Skip] : 0) + (l >= 0 ? mi[l + Av1Mi.Skip] : 0);
        Bool(sym, slotBase, ref n, constants, Av1ContextLayout.SkipTxfmCdfs + skipCtx * 3, mi[own + Av1Mi.Skip]);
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

        // new_mv (0: NEWMV), zero_mv (0: GLOBALMV), in the mode context of the MV stack search
        var blk = new Av1MvRef.Block
        {
            MiRow = miRow, MiCol = miCol, W4 = size4, H4 = size4, Bsize = bsize, Partition = PartitionNone,
            TileRowStart = p.TileMiRowStart, TileRowEnd = p.TileMiRowEnd,
            TileColStart = p.TileMiColStart, TileColEnd = p.TileMiColEnd,
            Up = up, Left = left,
        };
        int count = Av1MvRef.Find(st, mi, tab, ref blk, Av1MvRef.RefFrameType(LastFrame, NoneFrame), loc, 0, out int modeCtx);
        int ctx = Av1MvRef.ModeContextAnalyzer(modeCtx, NoneFrame);
        bool newMv = mi[own + Av1Mi.YMode] == NewMvMode;
        Bool(sym, slotBase, ref n, constants, Av1ContextLayout.NewmvCdf + (ctx & 7) * 3, newMv ? 0 : 1);
        if (newMv)
        {
            // the reference vector: the stack's first entry (drl_mode 0 when there is a choice), else mv_ref_list[0]
            if (count > 1) Bool(sym, slotBase, ref n, constants, Av1ContextLayout.DrlCdf + Av1MvRef.DrlCtx(loc, 0, 0) * 3, 0);
            int refMv = count > 1 ? loc[Av1MvRef.SThis] : Av1Mv.Lower(loc[Av1MvRef.SCompList], false, false);
            int mv = mi[own + Av1Mi.Mv0];
            SymbolizeMv(sym, slotBase, ref n, constants, Av1Mv.Row(mv) - Av1Mv.Row(refMv), Av1Mv.Col(mv) - Av1Mv.Col(refMv));
        }
        else Bool(sym, slotBase, ref n, constants, Av1ContextLayout.ZeromvCdf + ((ctx >> 3) & 1) * 3, 0);
    }

    /// <summary>
    /// read_mv inverted: the joint, then per nonzero component (row, then column) the sign, class, integer bits and the
    /// quarter-pel fraction. Differences are even (1/8 pel units without high precision), so the high precision bit, which is
    /// not coded, is the 1 the decoder assumes.
    /// </summary>
    private static void SymbolizeMv(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, int diffRow, int diffCol)
    {
        int joint = (diffCol != 0 ? 1 : 0) | (diffRow != 0 ? 2 : 0);
        Symbol(sym, slotBase, ref n, constants, Av1ContextLayout.NmvcJointsCdf, joint, 4);
        for (int comp = joint >= 2 ? 0 : 1; comp < ((joint & 1) != 0 ? 2 : 1); comp++)
        {
            int b = comp == 0 ? 0 : Av1ContextLayout.NmvcC1ClassesCdf - Av1ContextLayout.NmvcC0ClassesCdf;
            int v = comp == 0 ? diffRow : diffCol;
            int offset = (v < 0 ? -v : v) - 1;
            // class 0: offsets 0 .. 15; class c: 2 << (c + 2) .. (2 << (c + 3)) - 1
            int mvClass = offset < 16 ? 0 : 28 - System.Numerics.BitOperations.LeadingZeroCount((uint)offset);
            int d = offset - (mvClass == 0 ? 0 : 2 << (mvClass + 2));
            int integer = d >> 3, fraction = (d >> 1) & 3;
            Bool(sym, slotBase, ref n, constants, Av1ContextLayout.NmvcC0SignCdf + b, v < 0 ? 1 : 0);
            Symbol(sym, slotBase, ref n, constants, Av1ContextLayout.NmvcC0ClassesCdf + b, mvClass, 11);
            if (mvClass == 0) Bool(sym, slotBase, ref n, constants, Av1ContextLayout.NmvcC0Class0Cdf + b, integer);
            else
                for (int i = 0; i < mvClass; i++)
                    Bool(sym, slotBase, ref n, constants, Av1ContextLayout.NmvcC0BitsCdf + b + i * 3, (integer >> i) & 1);
            Symbol(sym, slotBase, ref n, constants,
                b + (mvClass == 0 ? Av1ContextLayout.NmvcC0Class0FpCdf + integer * 5 : Av1ContextLayout.NmvcC0FpCdf), fraction, 4);
        }
    }

    /// <summary>single_ref_p(pos + 1), value 0.</summary>
    private static void SingleRef(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, int ctx, int pos)
        => Bool(sym, slotBase, ref n, constants, Av1ContextLayout.SingleRefCdf + (ctx * 6 + pos) * 3, 0);

    /// <summary>A two-valued symbol with the default CDF at <paramref name="cdf"/> of the context layout.</summary>
    private static void Bool(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, int cdf, int value)
        => Symbol(sym, slotBase, ref n, constants, cdf, value, 2);

    /// <summary>A symbol of <paramref name="nsyms"/> with the default CDF at <paramref name="cdf"/> of the context layout.</summary>
    private static void Symbol(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, int cdf, int value, int nsyms)
        => Av1SymbolStreamGpu.Cdf(sym, slotBase, ref n, value, constants, CtxAt + cdf, nsyms);
}

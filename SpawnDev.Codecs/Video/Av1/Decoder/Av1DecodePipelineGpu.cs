// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 decode pipeline (Plans/PLAN-AV1-Decoder.md), host side = coordinator: sizes the device buffers for a frame, packs the
// frame meta from the parsed header (Av1FrameHeader: metadata), uploads the temporal unit's bytes (necessary input), gives
// every tile its entropy context, and dispatches the parse kernel one superblock row of every tile per launch. Phase 2:
// intra frames parse; the reconstruction and in-loop filter kernels follow.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>The AV1 decoder's device state and kernels on one accelerator.</summary>
internal sealed class Av1DecodePipelineGpu : IDisposable
{
    private readonly Accelerator _acc;
    private MemoryBuffer1D<int, Stride1D.Dense>? _tab;
    private MemoryBuffer1D<int, Stride1D.Dense>? _defaults;   // the 4 default contexts
    private MemoryBuffer1D<byte, Stride1D.Dense>? _data;
    private MemoryBuffer1D<int, Stride1D.Dense>? _ctx, _st, _mi, _coef, _txr;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _parse;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _itx;
    private MemoryBuffer1D<int, Stride1D.Dense>? _itxScratch;

    public Av1DecodePipelineGpu(Accelerator accelerator) { _acc = accelerator; }

    /// <summary>The mode-info grid of the last parsed frame (MiRows x MiCols cells of <see cref="Av1Mi.Stride"/> ints).</summary>
    public ArrayView1D<int, Stride1D.Dense> ModeInfo => _mi!.View;
    /// <summary>The state buffer (frame meta at 0).</summary>
    public ArrayView1D<int, Stride1D.Dense> State => _st!.View;

    public async Task EnsureKernelsAsync()
    {
        _parse ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1ParseKernels.ParseSbRowKernel));
        _itx ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, int, int>(Av1ReconKernels.InverseTransformKernel));
        _itxScratch ??= _acc.Allocate1D<int>((long)Av1ReconKernels.ItxThreads * Av1Itx.ScratchInts);
        if (_tab == null)
        {
            _tab = _acc.Allocate1D(Av1TableData.Data);
            _defaults = _acc.Allocate1D(Av1DefaultContext.All.Select(v => (int)v).ToArray());   // constant tables (setup, not codec data)
        }
    }

    private static MemoryBuffer1D<T, Stride1D.Dense> Ensure<T>(Accelerator a, ref MemoryBuffer1D<T, Stride1D.Dense>? b, long n) where T : unmanaged
    {
        if (b == null || b.Length < n)
        {
            b?.Dispose();
            b = a.Allocate1D<T>(Math.Max(n, 1));
        }
        return b;
    }

    /// <summary>
    /// Parse one intra frame's tiles on the accelerator. <paramref name="tu"/> = the temporal unit (the tiles' offsets are into
    /// it). Returns the frame meta's error (0 = parsed).
    /// </summary>
    public async Task<int> ParseFrameAsync(ReadOnlyMemory<byte> tu, Av1ParsedFrame frame, Av1SequenceHeader sh)
    {
        await EnsureKernelsAsync();
        var fh = frame.Header;
        int miCols = fh.MiCols, miRows = fh.MiRows;
        int tiles = fh.TileCols * fh.TileRows;
        bool sb128 = sh.Use128x128Superblock;
        int mibLog2 = sb128 ? 5 : 4;

        // ---- the frame meta ----
        var m = new int[Av1FrameMeta.Size];
        m[Av1FrameMeta.MiCols] = miCols; m[Av1FrameMeta.MiRows] = miRows; m[Av1FrameMeta.MiStride] = miCols;
        m[Av1FrameMeta.Sb128] = sb128 ? 1 : 0; m[Av1FrameMeta.MibSizeLog2] = mibLog2;
        m[Av1FrameMeta.NumPlanes] = sh.NumPlanes; m[Av1FrameMeta.SsX] = sh.SubsamplingX; m[Av1FrameMeta.SsY] = sh.SubsamplingY;
        m[Av1FrameMeta.BitDepth] = sh.BitDepth;
        m[Av1FrameMeta.TxMode] = fh.TxMode; m[Av1FrameMeta.ReducedTxSet] = fh.ReducedTxSet ? 1 : 0;
        m[Av1FrameMeta.AllowScreenContentTools] = fh.AllowScreenContentTools ? 1 : 0;
        m[Av1FrameMeta.AllowIntrabc] = fh.AllowIntrabc ? 1 : 0;
        m[Av1FrameMeta.EnableFilterIntra] = sh.EnableFilterIntra ? 1 : 0;
        m[Av1FrameMeta.UpdateCdf] = fh.DisableCdfUpdate ? 0 : 1;
        m[Av1FrameMeta.CodedLossless] = fh.CodedLossless ? 1 : 0;
        m[Av1FrameMeta.FrameIsIntra] = fh.FrameIsIntra ? 1 : 0;
        m[Av1FrameMeta.BaseQIdx] = fh.BaseQIdx;
        m[Av1FrameMeta.DeltaQYDc] = fh.DeltaQYDc; m[Av1FrameMeta.DeltaQUDc] = fh.DeltaQUDc; m[Av1FrameMeta.DeltaQUAc] = fh.DeltaQUAc;
        m[Av1FrameMeta.DeltaQVDc] = fh.DeltaQVDc; m[Av1FrameMeta.DeltaQVAc] = fh.DeltaQVAc;
        m[Av1FrameMeta.UsingQmatrix] = fh.UsingQmatrix ? 1 : 0; m[Av1FrameMeta.QmY] = fh.QmY; m[Av1FrameMeta.QmU] = fh.QmU; m[Av1FrameMeta.QmV] = fh.QmV;
        m[Av1FrameMeta.SegEnabled] = fh.SegmentationEnabled ? 1 : 0;
        m[Av1FrameMeta.SegUpdateMap] = fh.SegmentationUpdateMap ? 1 : 0;
        m[Av1FrameMeta.SegTemporalUpdate] = fh.SegmentationTemporalUpdate ? 1 : 0;
        m[Av1FrameMeta.SegIdPreSkip] = fh.SegIdPreSkip ? 1 : 0;
        m[Av1FrameMeta.LastActiveSegId] = fh.LastActiveSegId;
        for (int s = 0; s < 8; s++)
        {
            int mask = 0;
            for (int j = 0; j < 8; j++)
            {
                if (fh.FeatureEnabled[s, j]) mask |= 1 << j;
                m[Av1FrameMeta.SegFeatureData + s * 8 + j] = fh.FeatureData[s, j];
            }
            m[Av1FrameMeta.SegFeatureMask + s] = mask;
            m[Av1FrameMeta.Lossless + s] = fh.LosslessArray[s] ? 1 : 0;
            m[Av1FrameMeta.SegQIndex + s] = Av1FrameHeaderReader.GetQIndex(fh, true, s, 0);
        }
        m[Av1FrameMeta.CdefBits] = fh.CdefBits;
        m[Av1FrameMeta.DeltaQPresent] = fh.DeltaQPresent ? 1 : 0; m[Av1FrameMeta.DeltaQRes] = 1 << fh.DeltaQRes;
        m[Av1FrameMeta.DeltaLfPresent] = fh.DeltaLfPresent ? 1 : 0; m[Av1FrameMeta.DeltaLfRes] = 1 << fh.DeltaLfRes;
        m[Av1FrameMeta.DeltaLfMulti] = fh.DeltaLfMulti ? 1 : 0;
        m[Av1FrameMeta.UseSuperres] = fh.UseSuperres ? 1 : 0; m[Av1FrameMeta.SuperresDenom] = fh.SuperresDenom;
        m[Av1FrameMeta.QCtx] = Av1DefaultContext.QContext(fh.BaseQIdx);
        m[Av1FrameMeta.TileCols] = fh.TileCols; m[Av1FrameMeta.TileRows] = fh.TileRows;
        m[Av1FrameMeta.TileColsLog2] = fh.TileColsLog2; m[Av1FrameMeta.TileRowsLog2] = fh.TileRowsLog2;
        for (int i = 0; i <= fh.TileCols; i++) m[Av1FrameMeta.MiColStarts + i] = fh.MiColStarts[i];
        for (int i = 0; i <= fh.TileRows; i++) m[Av1FrameMeta.MiRowStarts + i] = fh.MiRowStarts[i];
        m[Av1FrameMeta.ContextUpdateTileId] = fh.ContextUpdateTileId;

        // ---- regions of the state buffer ----
        int at = Av1FrameMeta.Size;
        m[Av1FrameMeta.PalettePoolAt] = at; at += ((miRows + 1) >> 1) * ((miCols + 1) >> 1) * 24;
        m[Av1FrameMeta.ColorMapAt] = at; at += 2 * (miCols * 4) * (miRows * 4);
        for (int p = 0; p < sh.NumPlanes; p++)
        {
            m[Av1FrameMeta.LrType + p] = fh.FrameRestorationType[p];
            if (fh.FrameRestorationType[p] == 0) continue;
            int ssx = p > 0 ? sh.SubsamplingX : 0, ssy = p > 0 ? sh.SubsamplingY : 0;
            int size = fh.LoopRestorationSize[p];
            int pw = (fh.UpscaledWidth + ssx) >> ssx, ph = (fh.FrameHeight + ssy) >> ssy;
            int hu = Math.Max((pw + (size >> 1)) / size, 1), vu = Math.Max((ph + (size >> 1)) / size, 1);
            m[Av1FrameMeta.LrUnitSize + p] = size; m[Av1FrameMeta.LrUnitCols + p] = hu; m[Av1FrameMeta.LrUnitRows + p] = vu;
            m[Av1FrameMeta.LrUnitsAt + p] = at; at += hu * vu * Av1LrUnit.Stride;
        }
        m[Av1FrameMeta.TileStateAt] = at; int tileStateAt = at; at += tiles * Av1TileState.Stride;
        m[Av1FrameMeta.AboveAt] = at; at += fh.TileRows * Av1Above.RowStride(miCols);
        m[Av1FrameMeta.LeftAt] = at; at += tiles * Av1Left.Stride;
        int stInts = at;

        // ---- per tile: its bytes, coefficient region, transform records ----
        var tileState = new int[tiles * Av1TileState.Stride];
        long coefAt = 0, txAt = 0;
        int numPlanesFactor = sh.NumPlanes == 1 ? 1 : 3;   // samples per luma sample bound (4:4:4)
        int maxSbRows = 0;
        foreach (var t in frame.Tiles)
        {
            int tr = t.TileNum / fh.TileCols, tc = t.TileNum % fh.TileCols;
            int b = t.TileNum * Av1TileState.Stride;
            tileState[b + Av1TileState.DataOffset] = t.Offset;
            tileState[b + Av1TileState.DataLength] = t.Length;
            int tMiW = fh.MiColStarts[tc + 1] - fh.MiColStarts[tc], tMiH = fh.MiRowStarts[tr + 1] - fh.MiRowStarts[tr];
            int sbMask = (1 << mibLog2) - 1;   // transform blocks at the frame edge may reach to the superblock's edge
            long px = (long)((tMiW + sbMask) & ~sbMask) * 4 * (((tMiH + sbMask) & ~sbMask) * 4);
            tileState[b + Av1TileState.CoefBase] = checked((int)coefAt); coefAt += px * numPlanesFactor;
            tileState[b + Av1TileState.TxBase] = checked((int)txAt); txAt += (long)tMiW * tMiH * numPlanesFactor;
            maxSbRows = Math.Max(maxSbRows, (tMiH + (1 << mibLog2) - 1) >> mibLog2);
        }

        var stB = Ensure(_acc, ref _st, stInts);
        stB.View.SubView(0, stInts).MemSetToZero();
        stB.View.SubView(0, Av1FrameMeta.Size).CopyFromCPU(m);
        stB.View.SubView(tileStateAt, tileState.Length).CopyFromCPU(tileState);
        var miB = Ensure(_acc, ref _mi, (long)miRows * miCols * Av1Mi.Stride);
        miB.View.SubView(0, (long)miRows * miCols * Av1Mi.Stride).MemSetToZero();
        Ensure(_acc, ref _coef, coefAt);
        var txrB = Ensure(_acc, ref _txr, txAt * Av1TxRec.Stride);
        txrB.View.SubView(0, txAt * Av1TxRec.Stride).MemSetToZero();   // Av1TxRec.Valid marks the records written
        var dataB = Ensure(_acc, ref _data, tu.Length);
        DeviceTransfer.Upload(dataB.View, tu.Span);   // the compressed temporal unit (necessary input)

        // ---- every tile starts from the frame's context (key / primary-ref-none frames: the default for the q context) ----
        var ctxB = Ensure(_acc, ref _ctx, (long)tiles * Av1ContextLayout.Size);
        if (fh.PrimaryRefFrame != Av1FrameHeader.PrimaryRefNone)
            return Av1DecodeError.Unsupported;   // saved contexts of the reference slots: phase 4
        var def = _defaults!.View.SubView((long)m[Av1FrameMeta.QCtx] * Av1ContextLayout.Size, Av1ContextLayout.Size);
        for (int t = 0; t < tiles; t++) ctxB.View.SubView((long)t * Av1ContextLayout.Size, Av1ContextLayout.Size).CopyFrom(def);

        var pacer = new LaunchPacer(_acc);
        for (int row = 0; row < maxSbRows; row++)
        {
            _parse!(tiles, dataB.View, ctxB.View, _tab!.View, stB.View, miB.View, _coef!.View, _txr!.View, row);
            await pacer.LaunchedAsync();
        }
        await _acc.SynchronizeAsync();
        return (await stB.View.SubView(Av1FrameMeta.Error, 1).CopyToHostAsync())[0];
    }

    /// <summary>
    /// The inverse transform of <paramref name="count"/> transform records (Av1TxRec) over <paramref name="coef"/>: each
    /// coded block's residual in place of its coefficients.
    /// </summary>
    public async Task InverseTransformAsync(ArrayView<int> txr, ArrayView<int> coef, int count, int bitDepth)
    {
        await EnsureKernelsAsync();
        _itx!(Av1ReconKernels.ItxThreads, txr, coef, _tab!.View, _itxScratch!.View, count, bitDepth);
    }

    public void Dispose()
    {
        _itxScratch?.Dispose();
        _tab?.Dispose(); _defaults?.Dispose(); _data?.Dispose(); _ctx?.Dispose();
        _st?.Dispose(); _mi?.Dispose(); _coef?.Dispose(); _txr?.Dispose();
    }
}

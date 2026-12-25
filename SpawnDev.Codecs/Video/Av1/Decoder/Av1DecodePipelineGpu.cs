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
    private MemoryBuffer1D<int, Stride1D.Dense>? _ctx, _st, _mi, _coef, _txr, _frameCtx, _slotCtx;
    private Action<Index1D, ArrayView<int>, ArrayView<int>>? _resetCounters;
    private Action<Index1D, ArrayView<int>, int, int, int>? _fill;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, int, int, int, int, int, int, int, int, int, int, int>? _pack;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _project;
    private MemoryBuffer1D<int, Stride1D.Dense>? _slotMvs;
    private int _slotMvsStride, _mvsAt, _mvsInts;
    private readonly int[] _slotMvRows = new int[8], _slotMvCols = new int[8];
    private MemoryBuffer1D<int, Stride1D.Dense>? _slotSeg;
    private readonly int[] _slotSegRows = new int[8], _slotSegCols = new int[8];
    private int _segMapAt, _segCells, _segRows, _segCols;
    private int _slotSegStride;   // mode-info cells of a slot's map: the sequence's largest frame
    private bool _refreshContext;
    private int _contextUpdateTile, _refreshFlags;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _parseKey, _parseInter;
    private Task<Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>>? _parseFull;   // the build: a frame that needs it joins a warm-up that is building it
    /// <summary>The parser with every tool (<see cref="Av1AllTools"/>), built once: by the first frame that needs it or a warm-up that asks for it.</summary>
    internal Task<Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>> EnsureFullParserAsync()
    {
        if (_parseFull == null || _parseFull.IsFaulted || _parseFull.IsCanceled)
            _parseFull = KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1ParseKernels.ParseSbRowKernel));
        return _parseFull;
    }

    /// <summary>Frames parsed with the full parser (the tests' probe).</summary>
    internal int FramesWithAllTools { get; private set; }
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _itx;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _recon;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _deblock;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _interPred;
    // the reference pool: decoded frames (after every loop filter) that reference slots point at; one entry a frame
    private MemoryBuffer1D<int, Stride1D.Dense>? _pool, _diffMask;
    private const int PoolEntries = 9;   // 8 slots + the frame being decoded
    private long _poolEntryInts;
    private readonly int[] _slotEntry = { -1, -1, -1, -1, -1, -1, -1, -1 };
    private readonly int[][] _entryLayout = new int[PoolEntries][];   // planeAt[3], stride[3], w[3], h[3]
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>? _cdef;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _lr;
    private MemoryBuffer1D<int, Stride1D.Dense>? _lrSrc, _srSrc, _debUp;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _superres;
    private bool _useSuperres, _superresRan, _grainRan;
    private Action<Index1D, ArrayView<int>, ArrayView<int>>? _grainSetup;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _grainApply;
    private MemoryBuffer1D<int, Stride1D.Dense>? _grain, _grainOut;
    private bool _cdefRan;
    private readonly int[] _lrType = new int[3];
    private int _upscaledWidth, _frameHeight;
    private MemoryBuffer1D<int, Stride1D.Dense>? _fbSrc, _cdefScratch;
    private bool _doCdef;
    private long _fbInts;
    private readonly int[] _lfLevel = new int[4];
    private int _miRows, _miCols, _ssx, _ssy, _numPlanes;
    private MemoryBuffer1D<int, Stride1D.Dense>? _itxScratch, _reconScratch, _fb;
    private int _tiles, _maxSbRows, _txRecords, _bitDepth;
    private readonly int[] _planeAt = new int[3], _planeStride = new int[3], _planeW = new int[3], _planeH = new int[3], _refW = new int[3];
    private bool _frameIsIntra;

    public Av1DecodePipelineGpu(Accelerator accelerator) { _acc = accelerator; }

    /// <summary>The mode-info grid of the last parsed frame (MiRows x MiCols cells of <see cref="Av1Mi.Stride"/> ints).</summary>
    public ArrayView1D<int, Stride1D.Dense> ModeInfo => _mi!.View;
    /// <summary>Of the last parsed frame, by the tiles' states: the dequantized coefficients of its transform blocks, and the blocks (<see cref="Av1TxRec"/>).</summary>
    internal ArrayView1D<int, Stride1D.Dense> Coefficients => _coef!.View;
    internal ArrayView1D<int, Stride1D.Dense> TransformRecords => _txr!.View;
    /// <summary>The state buffer (frame meta at 0).</summary>
    public ArrayView1D<int, Stride1D.Dense> State => _st!.View;

    /// <summary>
    /// Loads the kernels that are not loaded yet, all started together: a load ends only when the browser has built its
    /// pipeline (createComputePipelineAsync), so loads awaited one by one build the pipelines one after another, and started
    /// together the browser builds them in parallel. The IL compiles still take turns (one thread); on desktop each load
    /// completes as it is called.
    /// </summary>
    public async Task EnsureKernelsAsync()
    {
        await KernelLoadBatch.TogetherAsync(_acc,
            // the longest builds first
            async () => _parseInter ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1ParseKernels.ParseInterSbRowKernel),
            async () => _parseKey ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1ParseKernels.ParseKeySbRowKernel),
            async () => _itx ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, int, int>(Av1ReconKernels.InverseTransformKernel),
            async () => _recon ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1ReconKernels.ReconSbRowKernel),
            async () => _interPred ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1InterPred.InterPredKernel),
            async () => _deblock ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, int, int>(Av1Deblock.DeblockKernel),
            async () => _cdef ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>>(Av1Cdef.CdefKernel),
            async () => _lr ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1LoopRestoration.LrKernel),
            async () => _grainSetup ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Av1FilmGrain.SetupKernel),
            async () => _grainApply ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, int>(Av1FilmGrain.ApplyKernel),
            async () => _superres ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, int>(Av1Superres.UpscaleKernel),
            async () => _project ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, int, int>(Av1ReconKernels.ProjectMotionFieldKernel),
            async () => _pack ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>,
            int, int, int, int, int, int, int, int, int, int, int>(Av1ReconKernels.PackOutputKernel),
            async () => _fill ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, int>(Av1ReconKernels.FillKernel),
            async () => _resetCounters ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>,
            ArrayView<int>>(Av1ReconKernels.ResetCdfCountersKernel));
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
    public async Task<int> ParseFrameAsync(ReadOnlyMemory<byte> tu, Av1ParsedFrame frame, Av1SequenceHeader sh, Av1ReferenceState? refs = null)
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
        m[Av1FrameMeta.EnableIntraEdgeFilter] = sh.EnableIntraEdgeFilter ? 1 : 0;
        m[Av1FrameMeta.FrameWidth] = fh.FrameWidth; m[Av1FrameMeta.FrameHeight] = fh.FrameHeight;
        // the frame buffer: each plane aligned to 128 (every transform block of a superblock fits), one int per sample
        int fbW = (Math.Max(miCols * 4, fh.UpscaledWidth) + 127) & ~127, fbH = (miRows * 4 + 127) & ~127;   // room for superres
        long fbAt = 0;
        for (int p = 0; p < 3; p++)
        {
            int sx = p > 0 ? sh.SubsamplingX : 0, sy = p > 0 ? sh.SubsamplingY : 0;
            _planeAt[p] = checked((int)fbAt); _planeStride[p] = fbW >> sx;
            _planeW[p] = (fh.FrameWidth + sx) >> sx; _planeH[p] = (fh.FrameHeight + sy) >> sy;
            _refW[p] = (fh.UpscaledWidth + sx) >> sx;
            m[Av1FrameMeta.PlaneAt + p] = _planeAt[p]; m[Av1FrameMeta.PlaneStride + p] = _planeStride[p];
            if (p < sh.NumPlanes) fbAt += (long)(fbW >> sx) * (fbH >> sy);
        }
        Ensure(_acc, ref _fb, fbAt);
        _fbInts = fbAt;
        // a pool entry holds the sequence's largest frame in this layout
        {
            int mw = (((sh.MaxFrameWidth + 7) & ~7) + 127) & ~127, mh = (((sh.MaxFrameHeight + 7) & ~7) + 127) & ~127;
            long entry = 0;
            for (int p = 0; p < sh.NumPlanes; p++)
                entry += (long)(mw >> (p > 0 ? sh.SubsamplingX : 0)) * (mh >> (p > 0 ? sh.SubsamplingY : 0));
            entry = Math.Max(entry, fbAt);
            if (entry > _poolEntryInts)
            {
                _pool?.Dispose(); _pool = null; _poolEntryInts = entry;
                Array.Fill(_slotEntry, -1);
            }
        }
        _cdefRan = false; _superresRan = false; _grainRan = false;
        _useSuperres = fh.UseSuperres;
        m[Av1FrameMeta.UpscaledWidth] = fh.UpscaledWidth;
        _upscaledWidth = fh.UpscaledWidth; _frameHeight = fh.FrameHeight;
        for (int p = 0; p < 3; p++) _lrType[p] = p < sh.NumPlanes ? fh.FrameRestorationType[p] : 0;
        m[Av1FrameMeta.CdefDamping] = fh.CdefDamping;
        for (int i = 0; i < 8; i++)
        {
            m[Av1FrameMeta.CdefYPri + i] = fh.CdefYPriStrength[i]; m[Av1FrameMeta.CdefYSec + i] = fh.CdefYSecStrength[i];
            m[Av1FrameMeta.CdefUvPri + i] = fh.CdefUvPriStrength[i]; m[Av1FrameMeta.CdefUvSec + i] = fh.CdefUvSecStrength[i];
        }
        // libaom's do_cdef: !coded_lossless && (cdef_bits || cdef_strengths[0] || cdef_uv_strengths[0])
        _doCdef = !fh.CodedLossless && (fh.CdefBits != 0 || fh.CdefYPriStrength[0] != 0 || fh.CdefYSecStrength[0] != 0
            || fh.CdefUvPriStrength[0] != 0 || fh.CdefUvSecStrength[0] != 0);
        _bitDepth = sh.BitDepth;
        _frameIsIntra = fh.FrameIsIntra;
        _segRows = miRows; _segCols = miCols;
        int maxCells = (2 * ((sh.MaxFrameWidth + 7) >> 3)) * (2 * ((sh.MaxFrameHeight + 7) >> 3));
        if (maxCells > _slotSegStride) { _slotSeg?.Dispose(); _slotSeg = null; _slotSegStride = maxCells; Array.Clear(_slotSegRows); Array.Clear(_slotSegCols); }
        for (int i = 0; i < 4; i++) { m[Av1FrameMeta.LfLevel + i] = fh.LoopFilterLevel[i]; _lfLevel[i] = fh.LoopFilterLevel[i]; }
        m[Av1FrameMeta.LfSharpness] = fh.LoopFilterSharpness;
        m[Av1FrameMeta.LfDeltaEnabled] = fh.LoopFilterDeltaEnabled ? 1 : 0;
        for (int i = 0; i < 8; i++) m[Av1FrameMeta.LfRefDeltas + i] = fh.LoopFilterRefDeltas[i];
        for (int i = 0; i < 2; i++) m[Av1FrameMeta.LfModeDeltas + i] = fh.LoopFilterModeDeltas[i];
        _miRows = miRows; _miCols = miCols; _ssx = sh.SubsamplingX; _ssy = sh.SubsamplingY; _numPlanes = sh.NumPlanes;

        // ---- regions of the state buffer ----
        int at = Av1FrameMeta.Size;
        m[Av1FrameMeta.PalettePoolAt] = at; at += ((miRows + 1) >> 1) * ((miCols + 1) >> 1) * 24;
        m[Av1FrameMeta.ColorMapAt] = at; at += 2 * Av1ParseKernels.ColorMapSide(miCols) * Av1ParseKernels.ColorMapSide(miRows);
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
        // inter frames (phase 4): order hints, sign bias, global motion, skip mode, reference mode, filters, enables
        m[Av1FrameMeta.EnableOrderHint] = sh.EnableOrderHint ? 1 : 0; m[Av1FrameMeta.OrderHintBits] = sh.OrderHintBits;
        m[Av1FrameMeta.CurOrderHint] = fh.OrderHint;
        for (int rf = 0; rf < 8; rf++)
        {
            m[Av1FrameMeta.RefOrderHint + rf] = fh.OrderHints[rf];
            m[Av1FrameMeta.RefSignBias + rf] = fh.RefFrameSignBias[rf];
            m[Av1FrameMeta.GmType + rf] = fh.GmType[rf];
            for (int k = 0; k < 6; k++) m[Av1FrameMeta.GmParams + rf * 6 + k] = fh.GmParams[rf, k];
            if (rf > 0 && !fh.FrameIsIntra && refs != null)
            {
                // av1_setup_scale_factors_for_frame(ref crop size, this frame's size): header metadata
                int si = fh.RefFrameIdx[rf - 1];
                var slot = refs.Slots[si];
                int ow = slot.UpscaledWidth, oh = slot.FrameHeight, tw = fh.FrameWidth, th = fh.FrameHeight;
                if (!(2 * tw >= ow && 2 * th >= oh && tw <= 16 * ow && th <= 16 * oh))
                    throw new InvalidDataException("AV1: a reference frame has invalid dimensions");
                int xfp = (int)((((long)ow << 14) + tw / 2) / tw), yfp = (int)((((long)oh << 14) + th / 2) / th);
                m[Av1FrameMeta.RefScaleX + rf] = xfp; m[Av1FrameMeta.RefScaleY + rf] = yfp;
                m[Av1FrameMeta.RefStepX + rf] = (xfp + 8) >> 4; m[Av1FrameMeta.RefStepY + rf] = (yfp + 8) >> 4;   // ROUND_POWER_OF_TWO(fp, 4)
                m[Av1FrameMeta.RefScaled + rf] = xfp != 1 << 14 || yfp != 1 << 14 ? 1 : 0;   // av1_is_scaled
                int e = _slotEntry[si];
                if (e >= 0)
                    for (int p = 0; p < 3; p++)
                    {
                        var lay = _entryLayout[e];
                        m[Av1FrameMeta.RefPlaneAt + rf * 3 + p] = checked((int)(e * _poolEntryInts)) + lay[p];
                        m[Av1FrameMeta.RefPlaneStride + rf * 3 + p] = lay[3 + p];
                        m[Av1FrameMeta.RefPlaneW + rf * 3 + p] = lay[6 + p];
                        m[Av1FrameMeta.RefPlaneH + rf * 3 + p] = lay[9 + p];
                    }
            }
        }
        // each reference's global motion model with its shear parameters (av1_get_shear_params; read_global_motion marks
        // a model without valid shear invalid): frame-header metadata
        for (int rf = 1; rf < 8; rf++)
        {
            int g = Av1FrameMeta.GmWarp + rf * Av1Warp.WarpInts;
            for (int k = 0; k < 6; k++) m[g + k] = fh.GmParams[rf, k];
            m[g + Av1Warp.Valid] = GmShear(m, g) ? 1 : 0;
        }
        m[Av1FrameMeta.AllowHp] = fh.AllowHighPrecisionMv ? 1 : 0; m[Av1FrameMeta.ForceIntegerMv] = fh.ForceIntegerMv ? 1 : 0;
        m[Av1FrameMeta.AllowRefFrameMvs] = fh.UseRefFrameMvs ? 1 : 0;
        m[Av1FrameMeta.SkipModeFlag] = fh.SkipModePresent ? 1 : 0;
        m[Av1FrameMeta.SkipModeRef0] = fh.SkipModeFrame[0]; m[Av1FrameMeta.SkipModeRef1] = fh.SkipModeFrame[1];
        m[Av1FrameMeta.ReferenceMode] = fh.ReferenceSelect ? 2 : 0;
        m[Av1FrameMeta.InterpFilterFrame] = fh.InterpolationFilter;
        m[Av1FrameMeta.EnableDualFilter] = sh.EnableDualFilter ? 1 : 0;
        m[Av1FrameMeta.EnableInterintra] = sh.EnableInterintraCompound ? 1 : 0;
        m[Av1FrameMeta.EnableMaskedCompound] = sh.EnableMaskedCompound ? 1 : 0;
        m[Av1FrameMeta.EnableDistWtd] = sh.EnableJntComp ? 1 : 0;
        m[Av1FrameMeta.SwitchableMotionMode] = fh.IsMotionModeSwitchable ? 1 : 0;
        m[Av1FrameMeta.AllowWarpedMotion] = fh.AllowWarpedMotion ? 1 : 0;
        // segmentation maps: this frame's, and the primary reference's (libaom last_frame_seg_map: only with matching size)
        int cells = miRows * miCols;
        m[Av1FrameMeta.SegMapAt] = at; _segMapAt = at; _segCells = cells; at += cells;
        int prevSegAt = -1;
        if (fh.SegmentationEnabled && fh.PrimaryRefFrame != Av1FrameHeader.PrimaryRefNone)
        {
            int ps = fh.RefFrameIdx[fh.PrimaryRefFrame];
            if (_slotSegRows[ps] == miRows && _slotSegCols[ps] == miCols) { prevSegAt = at; at += cells; }
        }
        m[Av1FrameMeta.PrevSegMapAt] = prevSegAt;
        // the projected motion field (av1_setup_motion_field, phase 4c): per 8x8 mfmv0 + offset; INVALID_MV until then
        int tplCount = ((miRows + 32) >> 1) * (((miCols + 31) & ~31) >> 1);   // (mi_rows + MAX_MIB_SIZE) >> 1 rows of mi_stride >> 1
        m[Av1FrameMeta.TplAt] = at; int tplAt = at; at += tplCount * 2;
        m[Av1FrameMeta.WarpAt] = at; at += miRows * miCols * Av1Warp.WarpInts;
        // this frame's MV field (av1_copy_frame_mvs) and av1_calculate_ref_frame_side
        m[Av1FrameMeta.SeqEnableRefFrameMvs] = sh.EnableRefFrameMvs ? 1 : 0;
        _mvsInts = ((miRows + 1) >> 1) * ((miCols + 1) >> 1) * 2;
        m[Av1FrameMeta.MvsAt] = at; _mvsAt = at; at += _mvsInts;
        for (int rf = 1; rf < 8; rf++)
        {
            int rel = RelDist(sh, fh.OrderHints[rf], fh.OrderHint);
            m[Av1FrameMeta.RefFrameSide + rf] = !sh.EnableOrderHint ? 0 : (rel > 0 ? 1 : (fh.OrderHints[rf] == fh.OrderHint ? -1 : 0));
        }
        int projAt = at; at += 5 * 9;   // projection pass parameters, 9 a pass (one region a pass: host copies do not wait for kernels)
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
            tileState[b + Av1TileState.TxBase] = checked((int)txAt); txAt += (long)tMiW * tMiH * (numPlanesFactor + 1);   // + inter-intra block records
            maxSbRows = Math.Max(maxSbRows, (tMiH + (1 << mibLog2) - 1) >> mibLog2);
        }

        var stB = Ensure(_acc, ref _st, stInts);
        stB.View.SubView(0, stInts).MemSetToZero();
        stB.View.SubView(0, Av1FrameMeta.Size).CopyFromCPU(m);
        stB.View.SubView(tileStateAt, tileState.Length).CopyFromCPU(tileState);
        _fill!(tplCount * 2, stB.View, tplAt, tplCount * 2, Av1Mv.Invalid);
        if (fh.UseRefFrameMvs && refs != null) SetupMotionField(fh, sh, refs, stB, projAt, miRows, miCols);
        if (prevSegAt >= 0)
            stB.View.SubView(prevSegAt, cells).CopyFrom(_slotSeg!.View.SubView((long)fh.RefFrameIdx[fh.PrimaryRefFrame] * _slotSegStride, cells));
        var miB = Ensure(_acc, ref _mi, (long)miRows * miCols * Av1Mi.Stride);
        miB.View.SubView(0, (long)miRows * miCols * Av1Mi.Stride).MemSetToZero();
        Ensure(_acc, ref _coef, coefAt);
        var txrB = Ensure(_acc, ref _txr, txAt * Av1TxRec.Stride);
        txrB.View.SubView(0, txAt * Av1TxRec.Stride).MemSetToZero();   // Av1TxRec.Valid marks the records written
        var dataB = Ensure(_acc, ref _data, tu.Length);
        DeviceTransfer.Upload(dataB.View, tu.Span);   // the compressed temporal unit (necessary input)

        // ---- every tile starts from the frame's context: primary_ref_frame NONE = the default for the q context, else the
        // context saved with that reference (libaom: *cm->fc = get_primary_ref_frame_buf(cm)->frame_context) ----
        var ctxB = Ensure(_acc, ref _ctx, Av1SymbolGpu.Trace ? Av1SymbolGpu.TraceBase + Av1SymbolGpu.TraceInts : (long)tiles * Av1ContextLayout.Size);
        if (Av1SymbolGpu.Trace) ctxB.View.SubView(Av1SymbolGpu.TraceBase, 1).MemSetToZero();
        var frameCtx = Ensure(_acc, ref _frameCtx, Av1ContextLayout.Size);
        var slotCtx = Ensure(_acc, ref _slotCtx, 8L * Av1ContextLayout.Size);
        var initial = fh.PrimaryRefFrame == Av1FrameHeader.PrimaryRefNone
            ? _defaults!.View.SubView((long)m[Av1FrameMeta.QCtx] * Av1ContextLayout.Size, Av1ContextLayout.Size)
            : slotCtx.View.SubView((long)fh.RefFrameIdx[fh.PrimaryRefFrame] * Av1ContextLayout.Size, Av1ContextLayout.Size);
        frameCtx.View.SubView(0, Av1ContextLayout.Size).CopyFrom(initial);
        for (int t = 0; t < tiles; t++) ctxB.View.SubView((long)t * Av1ContextLayout.Size, Av1ContextLayout.Size).CopyFrom(initial);
        _refreshContext = !fh.DisableCdfUpdate && !fh.DisableFrameEndUpdateCdf;
        _contextUpdateTile = fh.ContextUpdateTileId;
        _refreshFlags = fh.RefreshFrameFlags;

        _tiles = tiles; _maxSbRows = maxSbRows; _txRecords = checked((int)txAt);
        Ensure(_acc, ref _reconScratch, (long)tiles * Av1ReconKernels.ReconScratchInts);
        // the parser for the frame's tools; the one with every tool is built when a stream first needs it
        bool allTools = Av1ParseKernels.NeedsAllTools(m);
        var parse = allTools ? await EnsureFullParserAsync() : fh.FrameIsIntra ? _parseKey! : _parseInter!;
        if (allTools) FramesWithAllTools++;
        var pacer = new LaunchPacer(_acc);
        for (int row = 0; row < maxSbRows; row++)
        {
            parse(tiles, dataB.View, ctxB.View, _tab!.View, stB.View, miB.View, _coef!.View, _txr!.View, row);
            await pacer.LaunchedAsync();
        }
        await _acc.SynchronizeAsync();
        return (await stB.View.SubView(Av1FrameMeta.Error, 1).CopyToHostAsync())[0];
    }

    /// <summary>
    /// The end of a frame's entropy decoding (libaom decodeframe.c): with backward adaptation the frame context becomes the
    /// adapted context of context_update_tile_id with every symbol counter reset (av1_reset_cdf_symbol_counters), else it
    /// stays the context the frame started from; it is saved with every reference slot the frame refreshes.
    /// </summary>
    /// <summary>
    /// The end of a frame (decode order): its entropy context and segmentation map saved with every slot it refreshes.
    /// </summary>
    public void EndFrame()
    {
        SaveFrameContext();
        // the frame (after every loop filter) into a free pool entry, which the refreshed slots then reference (one
        // device-side copy; slots refreshed together share the entry)
        if (_refreshFlags != 0)
        {
            var pool = Ensure(_acc, ref _pool, PoolEntries * _poolEntryInts);
            int e = 0;
            while (Array.IndexOf(_slotEntry, e) >= 0) e++;
            pool.View.SubView(e * _poolEntryInts, _fbInts).CopyFrom(_fb!.View.SubView(0, _fbInts));
            _entryLayout[e] = new[] { _planeAt[0], _planeAt[1], _planeAt[2], _planeStride[0], _planeStride[1], _planeStride[2],
                _refW[0], _refW[1], _refW[2], _planeH[0], _planeH[1], _planeH[2], checked((int)_fbInts) };
            for (int s = 0; s < 8; s++)
                if ((_refreshFlags >> s & 1) != 0) _slotEntry[s] = e;
        }
        if (_mvsInts > _slotMvsStride) { _slotMvs?.Dispose(); _slotMvs = null; _slotMvsStride = Math.Max(_mvsInts, _slotSegStride / 2 + 64); Array.Clear(_slotMvRows); Array.Clear(_slotMvCols); }
        var mvs = Ensure(_acc, ref _slotMvs, 8L * _slotMvsStride);
        for (int s = 0; s < 8; s++)
            if ((_refreshFlags >> s & 1) != 0)
            {
                mvs.View.SubView((long)s * _slotMvsStride, _mvsInts).CopyFrom(_st!.View.SubView(_mvsAt, _mvsInts));
                _slotMvRows[s] = _segRows; _slotMvCols[s] = _segCols;
            }
        var seg = Ensure(_acc, ref _slotSeg, 8L * _slotSegStride);
        for (int s = 0; s < 8; s++)
            if ((_refreshFlags >> s & 1) != 0)
            {
                seg.View.SubView((long)s * _slotSegStride, _segCells).CopyFrom(_st!.View.SubView(_segMapAt, _segCells));
                _slotSegRows[s] = _segRows; _slotSegCols[s] = _segCols;
            }
    }

    /// <summary>av1_get_shear_params of a global motion model (header metadata) at m[g]: alpha .. delta; false = invalid.</summary>
    private static bool GmShear(int[] m, int g)
    {
        static long R64(long v, int n) => (v + ((1L << n) >> 1)) >> n;
        static long RS64(long v, int n) => v < 0 ? -R64(-v, n) : R64(v, n);
        static int RS(int v, int n) => v < 0 ? -((-v + ((1 << n) >> 1)) >> n) : (v + ((1 << n) >> 1)) >> n;
        int m2 = m[g + 2], m3 = m[g + 3], m4 = m[g + 4], m5 = m[g + 5];
        if (m2 <= 0) return false;
        int alpha = Math.Clamp(m2 - (1 << 16), -32768, 32767), beta = Math.Clamp(m3, -32768, 32767);
        int shift = 31 - System.Numerics.BitOperations.LeadingZeroCount((uint)m2);
        int e = m2 - (1 << shift);
        int f = shift > 8 ? (int)R64(e, shift - 8) : e << (8 - shift);
        shift += 14;
        int y = (short)Av1TableData.Data[Av1Tables.DivLut + f];
        int gamma = Math.Clamp((int)RS64((long)m4 * (1 << 16) * y, shift), -32768, 32767);
        int delta = Math.Clamp(m5 - (int)RS64((long)m3 * m4 * y, shift) - (1 << 16), -32768, 32767);
        alpha = (short)(RS(alpha, 6) * 64); beta = (short)(RS(beta, 6) * 64);
        gamma = (short)(RS(gamma, 6) * 64); delta = (short)(RS(delta, 6) * 64);
        m[g + Av1Warp.Alpha] = alpha; m[g + Av1Warp.Beta] = beta; m[g + Av1Warp.Gamma] = gamma; m[g + Av1Warp.Delta] = delta;
        return 4 * Math.Abs(alpha) + 7 * Math.Abs(beta) < (1 << 16) && 4 * Math.Abs(gamma) + 4 * Math.Abs(delta) < (1 << 16);
    }

    private static int RelDist(Av1SequenceHeader sh, int a, int b)
    {
        if (!sh.EnableOrderHint) return 0;
        int bits = sh.OrderHintBits;
        int diff = a - b, m = 1 << (bits - 1);
        return (diff & (m - 1)) - (diff & m);
    }

    /// <summary>
    /// av1_setup_motion_field's choice of projections (order hints and frame types of the reference slots: metadata), each
    /// a ProjectMotionFieldKernel pass over that reference's saved MV field.
    /// </summary>
    private void SetupMotionField(Av1FrameHeader fh, Av1SequenceHeader sh, Av1ReferenceState refs,
        MemoryBuffer1D<int, Stride1D.Dense> stB, int projAt, int miRows, int miCols)
    {
        if (!sh.EnableOrderHint || _slotMvs == null) return;
        int cur = fh.OrderHint;
        int RefHint(int rf) => fh.OrderHints[rf];
        int pass = 0;
        bool Project(int rf, int dir)
        {
            int slot = fh.RefFrameIdx[rf - 1];
            var buf = refs.Slots[slot];
            if (!buf.Valid) return false;
            if (buf.FrameType == Av1FrameType.Key || buf.FrameType == Av1FrameType.IntraOnly) return false;
            if (buf.MiRows != miRows || buf.MiCols != miCols || _slotMvRows[slot] != miRows || _slotMvCols[slot] != miCols) return false;
            // start_to_current, dir, ref_offset[LAST .. ALTREF] (header metadata of the start frame's slot)
            var q = new int[9];
            q[0] = RelDist(sh, buf.OrderHint, cur); q[1] = dir;
            for (int r = 1; r <= 7; r++) q[1 + r] = RelDist(sh, buf.OrderHint, buf.SavedOrderHints[r]);
            int at = projAt + pass * 9;
            stB.View.SubView(at, 9).CopyFromCPU(q);
            _project!(1, stB.View, _tab!.View, _slotMvs!.View, slot * _slotMvsStride, at);
            pass++;
            return true;
        }
        int refStamp = 2;   // MFMV_STACK_SIZE - 1
        if (refs.Slots[fh.RefFrameIdx[0]].Valid)
        {
            int altOfLast = refs.Slots[fh.RefFrameIdx[0]].SavedOrderHints[7];
            bool isLastOverlay = altOfLast == RefHint(4);
            if (!isLastOverlay) Project(1, 2);
            --refStamp;
        }
        if (RelDist(sh, RefHint(5), cur) > 0 && Project(5, 0)) --refStamp;
        if (RelDist(sh, RefHint(6), cur) > 0 && Project(6, 0)) --refStamp;
        if (RelDist(sh, RefHint(7), cur) > 0 && refStamp >= 0 && Project(7, 0)) --refStamp;
        if (refStamp >= 0) Project(2, 2);
    }

    /// <summary>A new stream begins: no slot holds a frame any more.</summary>
    internal void ForgetReferences() => Array.Fill(_slotEntry, -1);

    /// <summary>
    /// show_existing_frame: the frame a slot holds back in the frame buffer (one device copy), so <see cref="FilmGrainAsync"/>,
    /// <see cref="OutputFrame"/> and <see cref="Plane"/> give its output picture.
    /// </summary>
    public void ShowExistingFrame(int slot)
    {
        int e = _slotEntry[slot];
        if (e < 0 || _pool == null) throw new InvalidDataException("AV1: show_existing_frame of an empty reference slot.");
        var lay = _entryLayout[e];
        _fbInts = lay[12];
        var fb = Ensure(_acc, ref _fb, _fbInts);
        fb.View.SubView(0, _fbInts).CopyFrom(_pool.View.SubView(e * _poolEntryInts, _fbInts));
        for (int p = 0; p < 3; p++)
        {
            _planeAt[p] = lay[p]; _planeStride[p] = lay[3 + p]; _planeW[p] = lay[6 + p]; _planeH[p] = lay[9 + p];
        }
        _upscaledWidth = lay[6]; _frameHeight = lay[9];
        _superresRan = false; _grainRan = false; _cdefRan = false;
        // the film grain kernel reads the plane layout from the frame state
        _st!.View.SubView(Av1FrameMeta.PlaneAt, 6).CopyFromCPU(new[] { lay[0], lay[1], lay[2], lay[3], lay[4], lay[5] });
    }

    /// <summary>
    /// The output picture packed tight into dst (Y, then U, then V at the crop size; 8-bit as bytes, deeper as 16-bit
    /// little endian; a monochrome stream's chroma neutral grey, as aomdec writes it).
    /// </summary>
    public void PackOutput(ArrayView1D<byte, Stride1D.Dense> dst, int bitDepth, bool monochrome)
    {
        var (_, _, w, h) = Plane(0);
        int cw = (w + _ssx) >> _ssx, ch = (h + _ssy) >> _ssy;
        int bps = bitDepth > 8 ? 2 : 1;
        long bytes = ((long)w * h + 2L * cw * ch) * bps;
        _pack!(checked((int)bytes), OutputFrame, dst, w, h, cw, ch, _planeAt[0], monochrome ? -1 : _planeAt[1], monochrome ? -1 : _planeAt[2],
            _planeStride[0], monochrome ? 0 : _planeStride[1], bps, 1 << (bitDepth - 1));
    }

    /// <summary>show_existing_frame of a key frame: every slot takes that slot's state (libaom refresh of all frames).</summary>
    public void ShowExistingKeyFrame(int slot)
    {
        var seg = Ensure(_acc, ref _slotSeg, 8L * _slotSegStride);
        var ctx = Ensure(_acc, ref _slotCtx, 8L * Av1ContextLayout.Size);
        for (int s = 0; s < 8; s++)
        {
            if (s == slot) continue;
            ctx.View.SubView((long)s * Av1ContextLayout.Size, Av1ContextLayout.Size).CopyFrom(ctx.View.SubView((long)slot * Av1ContextLayout.Size, Av1ContextLayout.Size));
            seg.View.SubView((long)s * _slotSegStride, _slotSegStride).CopyFrom(seg.View.SubView((long)slot * _slotSegStride, _slotSegStride));
            _slotSegRows[s] = _slotSegRows[slot]; _slotSegCols[s] = _slotSegCols[slot];
            if (_slotMvs != null)
                _slotMvs.View.SubView((long)s * _slotMvsStride, _slotMvsStride).CopyFrom(_slotMvs.View.SubView((long)slot * _slotMvsStride, _slotMvsStride));
            _slotMvRows[s] = _slotMvRows[slot]; _slotMvCols[s] = _slotMvCols[slot];
            _slotEntry[s] = _slotEntry[slot];
        }
    }

    public void SaveFrameContext()
    {
        if (_refreshContext)
        {
            _frameCtx!.View.SubView(0, Av1ContextLayout.Size).CopyFrom(_ctx!.View.SubView((long)_contextUpdateTile * Av1ContextLayout.Size, Av1ContextLayout.Size));
            int counters = Av1TableData.Data[Av1Tables.CdfCounters];   // constant table metadata: the launch size
            _resetCounters!(counters, _frameCtx!.View, _tab!.View);
        }
        for (int s = 0; s < 8; s++)
            if ((_refreshFlags >> s & 1) != 0)
                _slotCtx!.View.SubView((long)s * Av1ContextLayout.Size, Av1ContextLayout.Size).CopyFrom(_frameCtx!.View.SubView(0, Av1ContextLayout.Size));
    }

    /// <summary>The symbol trace of the last parse (<see cref="Av1SymbolGpu.Trace"/>).</summary>
    internal ArrayView1D<int, Stride1D.Dense> SymbolTrace => _ctx!.View.SubView(Av1SymbolGpu.TraceBase, Av1SymbolGpu.TraceInts);

    /// <summary>The entropy context saved by the last <see cref="EndFrame"/> (libaom FRAME_CONTEXT layout, one CDF entry an int).</summary>
    public ArrayView1D<int, Stride1D.Dense> FrameContext => _frameCtx!.View;

    /// <summary>The reconstructed frame (planes at <see cref="Plane"/>).</summary>
    public ArrayView1D<int, Stride1D.Dense> FrameBuffer => _fb!.View;

    /// <summary>The output picture: the frame, or after <see cref="FilmGrainAsync"/> the frame with its film grain.</summary>
    public ArrayView1D<int, Stride1D.Dense> OutputFrame => _grainRan ? _grainOut!.View : _fb!.View;

    /// <summary>
    /// Film grain over the output picture (the frame itself stays the clean reference): the parameter block from the frame
    /// header (metadata), the grain templates / scaling tables / block offsets in one setup thread, then every sample.
    /// </summary>
    public async Task FilmGrainAsync(Av1FilmGrainParams fg, Av1SequenceHeader sh)
    {
        if (!fg.ApplyGrain) return;
        int w = _upscaledWidth, h = _frameHeight;
        var p = new int[Av1Grain.Params];
        p[Av1Grain.Seed] = fg.GrainSeed; p[Av1Grain.NumY] = fg.NumYPoints;
        for (int i = 0; i < 14; i++) { p[Av1Grain.PointYValue + i] = fg.PointYValue[i]; p[Av1Grain.PointYScaling + i] = fg.PointYScaling[i]; }
        p[Av1Grain.Csfl] = fg.ChromaScalingFromLuma ? 1 : 0;
        p[Av1Grain.NumCb] = fg.NumCbPoints; p[Av1Grain.NumCr] = fg.NumCrPoints;
        for (int i = 0; i < 10; i++)
        {
            p[Av1Grain.PointCbValue + i] = fg.PointCbValue[i]; p[Av1Grain.PointCbScaling + i] = fg.PointCbScaling[i];
            p[Av1Grain.PointCrValue + i] = fg.PointCrValue[i]; p[Av1Grain.PointCrScaling + i] = fg.PointCrScaling[i];
        }
        p[Av1Grain.ScalingShift] = fg.GrainScalingMinus8 + 8; p[Av1Grain.ArLag] = fg.ArCoeffLag;
        for (int i = 0; i < 24; i++) p[Av1Grain.ArY + i] = fg.ArCoeffsYPlus128[i];
        for (int i = 0; i < 25; i++) { p[Av1Grain.ArCb + i] = fg.ArCoeffsCbPlus128[i]; p[Av1Grain.ArCr + i] = fg.ArCoeffsCrPlus128[i]; }
        p[Av1Grain.ArShift] = fg.ArCoeffShiftMinus6 + 6; p[Av1Grain.GrainScaleShift] = fg.GrainScaleShift;
        p[Av1Grain.CbMult] = fg.CbMult; p[Av1Grain.CbLumaMult] = fg.CbLumaMult; p[Av1Grain.CbOffset] = fg.CbOffset;
        p[Av1Grain.CrMult] = fg.CrMult; p[Av1Grain.CrLumaMult] = fg.CrLumaMult; p[Av1Grain.CrOffset] = fg.CrOffset;
        p[Av1Grain.Overlap] = fg.OverlapFlag ? 1 : 0; p[Av1Grain.ClipRestricted] = fg.ClipToRestrictedRange ? 1 : 0;
        p[Av1Grain.McIdentity] = sh.MatrixCoefficients == 0 ? 1 : 0;
        p[Av1Grain.BitDepth] = sh.BitDepth; p[Av1Grain.SsX] = sh.SubsamplingX; p[Av1Grain.SsY] = sh.SubsamplingY;
        p[Av1Grain.Width] = (w + 1) & ~1; p[Av1Grain.Height] = (h + 1) & ~1;   // libaom works on the even-extended picture
        p[Av1Grain.NumPlanes] = sh.NumPlanes;
        var gb = Ensure(_acc, ref _grain, Av1Grain.Size(p[Av1Grain.Width], p[Av1Grain.Height]));
        gb.View.SubView(0, Av1Grain.Params).CopyFromCPU(p);
        var outB = Ensure(_acc, ref _grainOut, _fbInts);
        _grainSetup!(1, gb.View, _tab!.View);
        for (int pl = 0; pl < sh.NumPlanes; pl++)
        {
            int sx = pl > 0 ? sh.SubsamplingX : 0, sy = pl > 0 ? sh.SubsamplingY : 0;
            int n = ((p[Av1Grain.Width] + sx) >> sx) * ((p[Av1Grain.Height] + sy) >> sy);
            _grainApply!(n, outB.View, _fb!.View, gb.View, _st!.View, pl);
        }
        _grainRan = true;
        await _acc.SynchronizeAsync();
    }

    /// <summary>Plane <paramref name="p"/> of the frame buffer: first sample, stride, visible width and height.</summary>
    public (int At, int Stride, int Width, int Height) Plane(int p)
        => (_planeAt[p], _planeStride[p], _superresRan ? (_upscaledWidth + (p > 0 ? _ssx : 0)) >> (p > 0 ? _ssx : 0) : _planeW[p], _planeH[p]);

    /// <summary>
    /// Superres: the frame upscaled horizontally (libaom's normative upscale), and with it the deblocked copy loop
    /// restoration takes its stripe boundary lines from (libaom upscales those lines too).
    /// </summary>
    public async Task SuperresAsync()
    {
        if (!_useSuperres) return;
        var src = Ensure(_acc, ref _srSrc, _fbInts);
        src.View.SubView(0, _fbInts).CopyFrom(_fb!.View.SubView(0, _fbInts));
        for (int p = 0; p < _numPlanes; p++)
        {
            int sx = p > 0 ? _ssx : 0, sy = p > 0 ? _ssy : 0;
            int n = ((_upscaledWidth + sx) >> sx) * ((_frameHeight + sy) >> sy);
            _superres!(n, _fb!.View, src.View, _st!.View, _tab!.View, p);
            if (_cdefRan)
            {
                var up = Ensure(_acc, ref _debUp, _fbInts);
                _superres!(n, up.View, _fbSrc!.View, _st!.View, _tab!.View, p);
            }
        }
        _superresRan = true;
        await _acc.SynchronizeAsync();
    }

    /// <summary>
    /// Phase 3: reconstruct the frame <see cref="ParseFrameAsync"/> parsed (intra): every coded block's residual (inverse
    /// transforms, all at once), then prediction + residual per superblock row of every tile. Returns the frame's error.
    /// </summary>
    public async Task<int> ReconstructAsync()
    {
        if (!_frameIsIntra)
        {
            // inter prediction of every inter block (luma first: chroma DIFFWTD blending reads the luma masks)
            var pool = Ensure(_acc, ref _pool, PoolEntries * _poolEntryInts);
            var mask = Ensure(_acc, ref _diffMask, _fbInts);
            for (int p = 0; p < _numPlanes; p++)
            {
                int n = ((_miCols * 4) >> (p > 0 ? _ssx : 0)) * ((_miRows * 4) >> (p > 0 ? _ssy : 0));
                _interPred!(n, _fb!.View, pool.View, _st!.View, _mi!.View, _tab!.View, mask.View, p);
            }
        }
        _itx!(Av1ReconKernels.ItxThreads, _txr!.View, _coef!.View, _tab!.View, _itxScratch!.View, _txRecords, _bitDepth);
        var pacer = new LaunchPacer(_acc);
        for (int row = 0; row < _maxSbRows; row++)
        {
            _recon!(_tiles, _fb!.View, _st!.View, _mi!.View, _coef!.View, _txr!.View, _tab!.View, _reconScratch!.View, row);
            await pacer.LaunchedAsync();
        }
        await _acc.SynchronizeAsync();
        return (await _st!.View.SubView(Av1FrameMeta.Error, 1).CopyToHostAsync())[0];
    }

    /// <summary>
    /// The deblocking filter over the reconstructed frame (libaom's loop_filter_rows: no luma level = no filtering; a chroma
    /// plane without its level is skipped), vertical edges then horizontal edges of each plane.
    /// </summary>
    public async Task DeblockAsync()
    {
        if (_lfLevel[0] == 0 && _lfLevel[1] == 0) return;
        for (int p = 0; p < _numPlanes; p++)
        {
            if (p > 0 && _lfLevel[1 + p] == 0) continue;
            int sx = p > 0 ? _ssx : 0, sy = p > 0 ? _ssy : 0;
            int n = ((_miCols + sx) >> sx) * ((_miRows + sy) >> sy);
            _deblock!(n, _fb!.View, _st!.View, _mi!.View, _tab!.View, p, 0);
            _deblock!(n, _fb!.View, _st!.View, _mi!.View, _tab!.View, p, 1);
        }
        await _acc.SynchronizeAsync();
    }

    /// <summary>CDEF over the deblocked frame (from a copy of it, as libaom's line / column buffers), when the frame uses it.</summary>
    public async Task CdefAsync()
    {
        if (!_doCdef) return;
        var src = Ensure(_acc, ref _fbSrc, _fbInts);
        src.View.SubView(0, _fbInts).CopyFrom(_fb!.View.SubView(0, _fbInts));
        int blocks = ((_miCols + 1) >> 1) * ((_miRows + 1) >> 1);
        Ensure(_acc, ref _cdefScratch, (long)blocks * 128);
        _cdef!(blocks, _fb!.View, src.View, _st!.View, _mi!.View, _cdefScratch!.View);
        _cdefRan = true;
        await _acc.SynchronizeAsync();
    }

    /// <summary>
    /// Loop restoration of every plane that uses it, from a copy of the frame (libaom restores into a second frame), with
    /// the stripe boundary lines from the deblocked frame (CDEF's input copy, or the frame itself when CDEF did not run).
    /// </summary>
    public async Task LoopRestorationAsync()
    {
        if (_lrType[0] == 0 && _lrType[1] == 0 && _lrType[2] == 0) return;
        var src = Ensure(_acc, ref _lrSrc, _fbInts);
        src.View.SubView(0, _fbInts).CopyFrom(_fb!.View.SubView(0, _fbInts));
        // without CDEF the boundary lines are the frame itself: a second copy (CDEF's unused source buffer), as WebGPU binds
        // no buffer to two read_write slots of one kernel
        ArrayView<int> deb;
        if (_cdefRan) deb = _superresRan ? _debUp!.View : _fbSrc!.View;
        else
        {
            var debCopy = Ensure(_acc, ref _fbSrc, _fbInts);
            debCopy.View.SubView(0, _fbInts).CopyFrom(_fb!.View.SubView(0, _fbInts));
            deb = debCopy.View;
        }
        for (int p = 0; p < _numPlanes; p++)
        {
            if (_lrType[p] == 0) continue;
            int sx = p > 0 ? _ssx : 0, sy = p > 0 ? _ssy : 0;
            int n = ((_upscaledWidth + sx) >> sx) * ((_frameHeight + sy) >> sy);
            _lr!(n, _fb!.View, src.View, deb, _st!.View, _tab!.View, p);
        }
        await _acc.SynchronizeAsync();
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
        _frameCtx?.Dispose(); _slotCtx?.Dispose();
        _itxScratch?.Dispose(); _reconScratch?.Dispose(); _fb?.Dispose(); _fbSrc?.Dispose(); _cdefScratch?.Dispose(); _lrSrc?.Dispose(); _srSrc?.Dispose(); _debUp?.Dispose(); _pool?.Dispose(); _diffMask?.Dispose(); _slotMvs?.Dispose(); _slotSeg?.Dispose(); _grain?.Dispose(); _grainOut?.Dispose();
        _tab?.Dispose(); _defaults?.Dispose(); _data?.Dispose(); _ctx?.Dispose();
        _st?.Dispose(); _mi?.Dispose(); _coef?.Dispose(); _txr?.Dispose();
    }
}

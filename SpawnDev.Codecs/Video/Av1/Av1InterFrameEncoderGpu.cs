// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 inter frame encoder, host side (pure coordinator): allocation, constant uploads, dispatch order, one read back of the
// temporal unit. The work is in the VP9 encoder's motion search, Av1InterEncodeKernels (mode info, symbols), the decoder's
// inter prediction kernel (the reconstruction) and the key frame encoder's range coder pass and OBU assembly. Milestone M2
// (Plans/PLAN-Encoders-Full-Coverage.md): whole-pixel motion, no residual. Internal until it codes residuals.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Encodes AV1 inter frames that follow a key frame of <see cref="Av1KeyframeEncoderGpu"/> (see the file header).</summary>
internal sealed class Av1InterFrameEncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Av1ObuAssembleKernel _obu;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _modeInfo;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int> _downsample;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _fullPel;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _predict;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>> _toSamples;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<byte>, int, int> _luma;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams> _pack;
    private readonly Action<Index1D, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int> _symbolize;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int> _rangeCode;
    private readonly int _symbolizeGroup, _rangeCodeGroup;
    private readonly MemoryBuffer1D<ushort, Stride1D.Dense> _constsUshort;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _outLen;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;   // the decoder's, for the prediction (a binding of its own)

    // per picture size, quantizer and tile grid
    private (int, int, int, int, int) _key = (-1, 0, 0, 0, 0);
    private Av1FrameSeqEncodeParams _p;
    private int _blobBOffset, _blobBLen, _tileStride, _scratchIntLen;
    private MemoryBuffer1D<int, Stride1D.Dense>? _constants, _mi, _scratchInt, _tileOff;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _blob, _tile, _out;
    private MemoryBuffer1D<long, Stride1D.Dense>? _tileLen;
    // the reference (the last frame's reconstruction) and the frame being predicted, int samples; the two swap per frame
    private MemoryBuffer1D<int, Stride1D.Dense>? _reference, _frame;
    private bool _hasReference;
    private MemoryBuffer1D<int, Stride1D.Dense>? _meta, _noMask, _mvs, _searchArgs;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _source, _referenceLuma, _half, _quarter;
    private int _halfW, _halfH, _quarterW, _quarterH;
    // the symbol pass, grow only
    private MemoryBuffer1D<int, Stride1D.Dense>? _sym, _loc;

    /// <summary>An encoder on <paramref name="accelerator"/>.</summary>
    public Av1InterFrameEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _acc = accelerator;
        _obu = new Av1ObuAssembleKernel(accelerator);
        _modeInfo = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ModeInfoKernel);
        _downsample = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int>(
            Vp9MotionSearchKernels.DownsampleKernel);
        _fullPel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<int>, ArrayView<int>>(Vp9MotionSearchKernels.FullPelKernel);
        _predict = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, int>(Av1InterPred.InterPredKernel);
        _toSamples = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(Av1InterEncodeKernels.ToSamplesKernel);
        _luma = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, int, int>(Av1InterEncodeKernels.LumaKernel);
        _pack = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.PackKernel);
        _symbolize = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int>(Av1InterEncodeKernels.SymbolizeKernel, out var symInfo);
        _symbolizeGroup = symInfo?.MinGroupSize ?? 1;
        _rangeCode = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
            Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int>(Av1FrameSequentialEncodeKernel.Av1RangeCodeTileKernel, out var rangeInfo);
        _rangeCodeGroup = rangeInfo?.MinGroupSize ?? 1;
        _constsUshort = accelerator.Allocate1D(Av1KeyframeConstantsGpu.BuildUshortConstsBuffer());
        _outLen = accelerator.Allocate1D<int>(1);
        _tables = accelerator.Allocate1D(Av1TableData.Data);
    }

    /// <summary>
    /// Takes a key frame's reconstruction (<see cref="Av1KeyframeEncoderGpu.ReconView"/> of the same picture size, quantizer and
    /// tile grid) as the reference of the next frame.
    /// </summary>
    public void SetReference(ArrayView1D<byte, Stride1D.Dense> recon, int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        Prepare(width, height, baseQIndex, tiles);
        if (recon.Length != _reference!.Length) throw new ArgumentException("The reconstruction has another layout than this picture size.", nameof(recon));
        _toSamples(new Index1D(checked((int)recon.Length)), recon, _reference.View);
        _hasReference = true;
    }

    /// <summary>
    /// The temporal unit of an inter frame predicted from the reference with a whole-pixel motion vector per 16x16 block, found
    /// on the luma plane <paramref name="y"/> (tightly packed). The frame's reconstruction becomes the next frame's reference.
    /// </summary>
    public async Task<byte[]> EncodeFrameAsync(ReadOnlyMemory<byte> y, int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        Prepare(width, height, baseQIndex, tiles);
        if (!_hasReference) throw new InvalidOperationException("No reference: call SetReference with the key frame's reconstruction first.");
        if (y.Length < width * height) throw new ArgumentException("The luma plane is too short.", nameof(y));

        // motion search: the pyramid (source, then reference, in each level's buffer), then coarse to fine
        DeviceTransfer.Upload(_source!.View, y.Span.Slice(0, width * height));
        _luma(new Index1D(width * height), _reference!.View, _referenceLuma!.View, width, _p.ReconWidth);
        int half = _halfW * _halfH, quarter = _quarterW * _quarterH;
        _downsample(new Index1D(half), _source.View, _half!.View, 0, width, width, height, 0, _halfW);
        _downsample(new Index1D(half), _referenceLuma.View, _half.View, 0, width, width, height, half, _halfW);
        // the quarter level reads the half level's buffer and writes its own
        _downsample(new Index1D(quarter), _half.View, _quarter!.View, 0, _halfW, _halfW, _halfH, 0, _quarterW);
        _downsample(new Index1D(quarter), _half.View, _quarter.View, half, _halfW, _halfW, _halfH, quarter, _quarterW);
        _fullPel(new Index1D(checked((int)_mvs!.Length)), _quarter.View, _half.View, _source.View, _referenceLuma.View, _searchArgs!.View, _mvs.View);

        byte[] unit = await EncodeMotionAsync(width, height, tiles);

        // the decoder's own prediction of every block (mode info is final): this frame's reconstruction
        for (int plane = 0; plane < 3; plane++)
            _predict(new Index1D((_p.ReconWidth >> (plane > 0 ? 1 : 0)) * (_p.ReconHeight >> (plane > 0 ? 1 : 0))),
                _frame!.View, _reference.View, _meta!.View, _mi!.View, _tables.View, _noMask!.View, plane);
        await _acc.SynchronizeAsync();
        (_reference, _frame) = (_frame, _reference);
        return unit;
    }

    /// <summary>The last frame's reconstruction: Y, U, V planes cropped to the picture, tightly packed (diagnostics).</summary>
    public async Task<byte[]> ReadReconAsync()
    {
        if (!_hasReference) throw new InvalidOperationException("No frame has been encoded.");
        int length = _p.Width * _p.Height + 2 * _p.ChromaWidth * _p.ChromaHeight;
        using var packed = _acc.Allocate1D<byte>(length);
        _pack(new Index1D(length), _reference!.View, packed.View, _p);
        return await packed.View.CopyToHostAsync();
    }

    /// <summary>The last frame's motion vectors, one per 16x16 position in raster order (diagnostics).</summary>
    public async Task<int[]> ReadMotionAsync() => await (_mvs ?? throw new InvalidOperationException("No frame has been encoded.")).View.CopyToHostAsync();

    /// <summary>
    /// The temporal unit (Temporal Delimiter + Frame OBU) of an inter frame that shows its reference (slot 0: the last frame
    /// coded) again, for a <paramref name="width"/> x <paramref name="height"/> stream coded with the tile grid
    /// <paramref name="tiles"/> and <paramref name="baseQIndex"/>.
    /// </summary>
    public async Task<byte[]> EncodeRepeatFrameAsync(int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        Prepare(width, height, baseQIndex, tiles);
        _mvs!.View.MemSetToZero();
        return await EncodeMotionAsync(width, height, tiles);
    }

    /// <summary>The temporal unit of the frame whose motion vectors are in <c>_mvs</c>; leaves its mode info in <c>_mi</c>.</summary>
    private async Task<byte[]> EncodeMotionAsync(int width, int height, Av1TileLayout tiles)
    {
        _tile!.View.MemSetToZero();
        _tileLen!.View.MemSetToZero();
        _scratchInt!.View.MemSetToZero();

        _modeInfo(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi!.View, _mvs!.View, _p);

        int tileCount = tiles.TileCount;
        var (sbCols, sbRows) = Av1FrameSequentialEncodeKernel.LargestTileSb(_p);
        int slots = sbCols * sbRows * 16;
        int wave = Av1FrameSequentialEncodeKernel.GetWaveSlots(tileCount, slots);
        int threads = checked(tileCount * wave);
        EnsureSymbolBuffers(threads);
        var strides = new Av1FrameBatchStrides { TileStride = _tileStride, ScratchIntStride = _scratchIntLen, WaveSlots = wave };
        var symPlacement = SerialThreadPlacement.Create(_acc, _symbolizeGroup, threads);
        var tilePlacement = SerialThreadPlacement.Create(_acc, _rangeCodeGroup, tileCount);
        var pacer = new LaunchPacer(_acc);
        for (int w = 0; w < slots; w += wave)
        {
            strides.Placement = symPlacement;
            _symbolize(new Index1D(checked((int)symPlacement.Extent)), _constsUshort.View, _constants!.View, _mi.View, _sym!.View, _loc!.View, _p, strides, w);
            await pacer.LaunchedAsync();
            strides.Placement = tilePlacement;
            _rangeCode(new Index1D(checked((int)tilePlacement.Extent)), _tile.View, _tileLen.View, _sym.View, _scratchInt.View, _p, strides, w);
            await pacer.LaunchedAsync();
        }

        int cap = Av1KeyframeEncoderGpu.GetMaxEncodedSize(width, height);
        _obu.Run(_blob!.View, _tile.View, _tileLen.View, _tileOff!.View, _out!.View, _outLen.View, _blobBOffset, _blobBLen, tileCount, _tileStride, cap);
        await _acc.SynchronizeAsync();
        int length = (await _outLen.CopyToHostAsync())[0];
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    private void Prepare(int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        var key = (width, height, baseQIndex, tiles.TileColsLog2, tiles.TileRowsLog2);
        if (key == _key) return;
        DisposeFrameBuffers();
        _p = Av1KeyframeEncoderGpu.BuildParams(width, height, baseQIndex, tiles, out _scratchIntLen);
        _tileStride = Av1KeyframeEncoderGpu.TileCapacity(tiles);
        int tileCount = tiles.TileCount;
        int[] constants = Av1InterEncodeKernels.BuildConstants(_p);
        _constants = _acc.Allocate1D(constants);
        _meta = _acc.Allocate1D(constants.AsSpan(Av1InterEncodeKernels.MetaAt, Av1FrameMeta.Size).ToArray());
        long samples = (long)_p.ReconWidth * _p.ReconHeight * 3 / 2;
        _reference = _acc.Allocate1D<int>(samples);
        _frame = _acc.Allocate1D<int>(samples);
        _noMask = _acc.Allocate1D<int>(1);        // the compound masks' buffer: no compound blocks here
        _mvs = _acc.Allocate1D<int>((long)Av1InterEncodeKernels.Cols16(_p) * ((_p.FrameMiRows + 3) >> 2));
        _halfW = (width + 1) >> 1; _halfH = (height + 1) >> 1;
        _quarterW = (_halfW + 1) >> 1; _quarterH = (_halfH + 1) >> 1;
        _source = _acc.Allocate1D<byte>(width * height);
        _referenceLuma = _acc.Allocate1D<byte>(width * height);
        _half = _acc.Allocate1D<byte>(2L * _halfW * _halfH);
        _quarter = _acc.Allocate1D<byte>(2L * _quarterW * _quarterH);
        // the search's arguments (its mode-info units are 8x8 blocks)
        var a = new int[Vp9MArg.Count];
        a[Vp9RArg.MiCols] = (width + 7) >> 3; a[Vp9RArg.MiRows] = (height + 7) >> 3;
        a[Vp9MArg.Width] = width; a[Vp9MArg.Height] = height; a[Vp9MArg.Stride] = width;
        a[Vp9MArg.HalfW] = _halfW; a[Vp9MArg.HalfH] = _halfH; a[Vp9MArg.QuarterW] = _quarterW; a[Vp9MArg.QuarterH] = _quarterH;
        a[Vp9MArg.LengthCost] = 1 + Av1DequantTables.AcLookup8[baseQIndex] / 32;   // as the VP9 encoder: a bit is worth about one step
        _searchArgs = _acc.Allocate1D(a);
        _blob = _acc.Allocate1D(Av1KeyframeFraming.BuildInterFramingBlob(width, height, baseQIndex, tiles, out _blobBOffset, out _blobBLen));
        _mi = _acc.Allocate1D<int>((long)_p.FrameMiCols * _p.FrameMiRows * Av1Mi.Stride);
        _scratchInt = _acc.Allocate1D<int>((long)tileCount * _scratchIntLen);
        _tileOff = _acc.Allocate1D<int>(Av1ObuAssembleKernel.OffsetsLength(tileCount));
        _tile = _acc.Allocate1D<byte>((long)tileCount * _tileStride);
        _tileLen = _acc.Allocate1D<long>(tileCount);
        _out = _acc.Allocate1D<byte>(Av1KeyframeEncoderGpu.GetMaxEncodedSize(width, height));
        _key = key;
    }

    private void EnsureSymbolBuffers(int threads)
    {
        if (_loc != null && _loc.Length >= (long)threads * Av1InterEncodeKernels.LocInts) return;
        _sym?.Dispose(); _loc?.Dispose();
        _sym = _acc.Allocate1D<int>((long)threads * Av1SymbolStreamGpu.SlotInts);
        _loc = _acc.Allocate1D<int>((long)threads * Av1InterEncodeKernels.LocInts);
    }

    private void DisposeFrameBuffers()
    {
        _constants?.Dispose(); _mi?.Dispose(); _scratchInt?.Dispose(); _tileOff?.Dispose();
        _blob?.Dispose(); _tile?.Dispose(); _out?.Dispose(); _tileLen?.Dispose();
        _constants = _mi = _scratchInt = _tileOff = null;
        _blob = _tile = _out = null;
        _tileLen = null;
        _reference?.Dispose(); _frame?.Dispose(); _meta?.Dispose(); _noMask?.Dispose(); _mvs?.Dispose(); _searchArgs?.Dispose();
        _source?.Dispose(); _referenceLuma?.Dispose(); _half?.Dispose(); _quarter?.Dispose();
        _reference = _frame = _meta = _noMask = _mvs = _searchArgs = null;
        _source = _referenceLuma = _half = _quarter = null;
        _hasReference = false;
        _key = (-1, 0, 0, 0, 0);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        DisposeFrameBuffers();
        _sym?.Dispose(); _loc?.Dispose();
        _constsUshort.Dispose(); _outLen.Dispose(); _tables.Dispose();
    }
}

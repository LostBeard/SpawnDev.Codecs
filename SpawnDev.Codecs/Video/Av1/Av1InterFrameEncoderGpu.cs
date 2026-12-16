// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 inter frame encoder, host side (pure coordinator): allocation, constant uploads, dispatch order, one read back of the
// temporal unit. The work is in Av1InterEncodeKernels (mode info, symbols), the key frame encoder's range coder pass and its
// OBU assembly. Milestone M1 (Plans/PLAN-Encoders-Full-Coverage.md): a frame that repeats its reference. Internal until it
// codes motion and residuals.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Encodes AV1 inter frames that follow a key frame of <see cref="Av1KeyframeEncoderGpu"/> (see the file header).</summary>
internal sealed class Av1InterFrameEncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Av1ObuAssembleKernel _obu;
    private readonly Action<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams> _modeInfo;
    private readonly Action<Index1D, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int> _symbolize;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int> _rangeCode;
    private readonly int _symbolizeGroup, _rangeCodeGroup;
    private readonly MemoryBuffer1D<ushort, Stride1D.Dense> _constsUshort;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _outLen;

    // per picture size, quantizer and tile grid
    private (int, int, int, int, int) _key = (-1, 0, 0, 0, 0);
    private Av1FrameSeqEncodeParams _p;
    private int _blobBOffset, _blobBLen, _tileStride, _scratchIntLen;
    private MemoryBuffer1D<int, Stride1D.Dense>? _constants, _mi, _scratchInt, _tileOff;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _blob, _tile, _out;
    private MemoryBuffer1D<long, Stride1D.Dense>? _tileLen;
    // the symbol pass, grow only
    private MemoryBuffer1D<int, Stride1D.Dense>? _sym, _loc;

    /// <summary>An encoder on <paramref name="accelerator"/>.</summary>
    public Av1InterFrameEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _acc = accelerator;
        _obu = new Av1ObuAssembleKernel(accelerator);
        _modeInfo = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ModeInfoKernel);
        _symbolize = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int>(Av1InterEncodeKernels.SymbolizeKernel, out var symInfo);
        _symbolizeGroup = symInfo?.MinGroupSize ?? 1;
        _rangeCode = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
            Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int>(Av1FrameSequentialEncodeKernel.Av1RangeCodeTileKernel, out var rangeInfo);
        _rangeCodeGroup = rangeInfo?.MinGroupSize ?? 1;
        _constsUshort = accelerator.Allocate1D(Av1KeyframeConstantsGpu.BuildUshortConstsBuffer());
        _outLen = accelerator.Allocate1D<int>(1);
    }

    /// <summary>
    /// The temporal unit (Temporal Delimiter + Frame OBU) of an inter frame that shows its reference (slot 0: the last frame
    /// coded) again, for a <paramref name="width"/> x <paramref name="height"/> stream coded with the tile grid
    /// <paramref name="tiles"/> and <paramref name="baseQIndex"/>.
    /// </summary>
    public async Task<byte[]> EncodeRepeatFrameAsync(int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        Prepare(width, height, baseQIndex, tiles);
        _tile!.View.MemSetToZero();
        _tileLen!.View.MemSetToZero();
        _scratchInt!.View.MemSetToZero();

        _modeInfo(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi!.View, _p);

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
        _constants = _acc.Allocate1D(Av1InterEncodeKernels.BuildConstants(_p));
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
        _key = (-1, 0, 0, 0, 0);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        DisposeFrameBuffers();
        _sym?.Dispose(); _loc?.Dispose();
        _constsUshort.Dispose(); _outLen.Dispose();
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 inter frame encoder, host side (pure coordinator): allocation, constant uploads, dispatch order, one read back of the
// temporal unit. The work is in the VP9 encoder's motion search, Av1InterEncodeKernels (mode info, residual, symbols), the
// decoder's inter prediction kernel and the key frame encoder's residual coding, range coder pass and OBU assembly. Milestone
// M4 (Plans/PLAN-Encoders-Full-Coverage.md): quarter-pixel motion, the neighbours' vectors, the residual, intra blocks. Used by
// VideoFileEncoderGpu, which places the key frames.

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
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int> _symbolize;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, ArrayView<int>,
        ArrayView<short>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int> _residual;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _intra;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _skip;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _deblock;
    private readonly Action<Index1D, ArrayView<int>, int, int> _filterLevels;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, Av1FrameSeqEncodeParams> _rowError;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<long>, int, int> _errorSum;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, int, int> _refine;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _mode;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _applyModes;

    /// <summary>Tests only: false leaves the motion at whole pixels (what sub-pixel motion gains is measured against it).</summary>
    internal bool SubPixelMotion = true;

    /// <summary>Tests only: false codes new picture content as inter blocks with a residual (what intra blocks gain is measured against it).</summary>
    internal bool IntraBlocks = true;

    /// <summary>Tests only: the loop filter level of luma and chroma of every frame; null: the encoder picks them (0: no filter).</summary>
    internal int? LoopFilterLevel;

    /// <summary>The loop filter levels (luma, chroma) of the last frame (diagnostics).</summary>
    internal (int Luma, int Chroma) LastFilterLevels { get; private set; }

    /// <summary>The 16x16 positions the last frame coded as intra blocks (diagnostics).</summary>
    internal int LastIntraPositions { get; private set; }
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int> _rangeCode;
    private readonly int _symbolizeGroup, _rangeCodeGroup;
    private readonly MemoryBuffer1D<ushort, Stride1D.Dense> _constsUshort;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _constsByte;
    private readonly MemoryBuffer1D<short, Stride1D.Dense> _dcAcQuant;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _outLen, _intraCount;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _errors;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;   // the decoder's, for the prediction (a binding of its own)

    // per picture size, quantizer and tile grid
    private (int, int, int, int, int) _key = (-1, 0, 0, 0, 0);
    private Av1FrameSeqEncodeParams _p;
    private int _tileStride, _scratchIntLen;
    private Av1TileLayout _tiles;
    private MemoryBuffer1D<int, Stride1D.Dense>? _constants, _mi, _scratchInt, _tileOff;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _tile, _out;
    // the framing of a frame by its loop filter levels, the only thing in the header that changes from frame to frame
    private readonly Dictionary<(int Luma, int Chroma), (MemoryBuffer1D<byte, Stride1D.Dense> Blob, int BOffset, int BLen)> _blobs = new();
    private MemoryBuffer1D<long, Stride1D.Dense>? _tileLen;
    // the reference (the last frame's reconstruction) and the frame being predicted, int samples; the two swap per frame
    private MemoryBuffer1D<int, Stride1D.Dense>? _reference, _frame;
    // the loop filter's level search: the filtered copy, its rows' errors, and per candidate the luma and the chroma error
    private MemoryBuffer1D<int, Stride1D.Dense>? _trial, _rowErrors;
    private const int FilterCandidates = 5;
    private bool _hasReference;
    private MemoryBuffer1D<int, Stride1D.Dense>? _meta, _noMask, _mvs, _mvsNext, _costs, _searchArgs, _modes, _modeScratch;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _source, _referenceLuma, _half, _quarter;
    private int _halfW, _halfH, _quarterW, _quarterH;
    // the residual pass: coefficients and contexts per tile (the key frame transform pass's layout), and a wave's scratch
    // 16x16 positions a launch (about 5 KB of scratch each); more than any diagonal has (65536 / 16)
    private const int ResidualWave = 4096;
    private MemoryBuffer1D<int, Stride1D.Dense>? _coefs, _xfInt;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _xfByte;
    private MemoryBuffer1D<short, Stride1D.Dense>? _xfShort;
    private int _coefStride;
    // the symbol pass, grow only: the threads' symbol slots, then their scratch
    private MemoryBuffer1D<int, Stride1D.Dense>? _sym;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _levels;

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
        _residual = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<short>,
            ArrayView<byte>, ArrayView<int>, ArrayView<short>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int>(Av1InterEncodeKernels.ResidualKernel);
        _intra = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.IntraKernel);
        _refine = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
            ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1InterEncodeKernels.RefineKernel);
        _mode = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.ModeKernel);
        _applyModes = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ApplyModesKernel);
        _skip = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.SkipKernel);
        _deblock = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Av1Deblock.DeblockKernel);
        _filterLevels = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int>(Av1InterEncodeKernels.FilterLevelsKernel);
        _rowError = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.RowErrorKernel);
        _errorSum = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>, int, int>(Av1InterEncodeKernels.ErrorSumKernel);
        _symbolize = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int>(Av1InterEncodeKernels.SymbolizeKernel, out var symInfo);
        _symbolizeGroup = symInfo?.MinGroupSize ?? 1;
        _rangeCode = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
            Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int>(Av1FrameSequentialEncodeKernel.Av1RangeCodeTileKernel, out var rangeInfo);
        _rangeCodeGroup = rangeInfo?.MinGroupSize ?? 1;
        _constsUshort = accelerator.Allocate1D(Av1KeyframeConstantsGpu.BuildUshortConstsBuffer());
        _constsByte = accelerator.Allocate1D(Av1KeyframeConstantsGpu.BuildByteConstsBuffer());
        var dcAc = new short[512];   // the key frame encoder's table: DC, then AC steps of 8-bit content
        for (int i = 0; i < 256; i++) { dcAc[i] = Av1DequantTables.DcLookup8[i]; dcAc[256 + i] = Av1DequantTables.AcLookup8[i]; }
        _dcAcQuant = accelerator.Allocate1D(dcAc);
        _outLen = accelerator.Allocate1D<int>(1);
        _intraCount = accelerator.Allocate1D<int>(1);
        _errors = accelerator.Allocate1D<long>(FilterCandidates * 2);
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
    /// The temporal unit (Temporal Delimiter + Frame OBU) of an inter frame: a quarter-pixel motion vector per 16x16 block, found on
    /// the luma, and the residual. The planes are 8-bit 4:2:0, tightly packed. The frame's reconstruction becomes the next
    /// frame's reference.
    /// </summary>
    public async Task<byte[]> EncodeFrameAsync(
        ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        Prepare(width, height, baseQIndex, tiles);
        int yLen = width * height, uvLen = _p.ChromaWidth * _p.ChromaHeight;
        if (y.Length < yLen || u.Length < uvLen || v.Length < uvLen) throw new ArgumentException("A plane is too short.");
        DeviceTransfer.Upload(_source!.View.SubView(_p.YPlaneOff, yLen), y.Span.Slice(0, yLen));
        DeviceTransfer.Upload(_source.View.SubView(_p.UPlaneOff, uvLen), u.Span.Slice(0, uvLen));
        DeviceTransfer.Upload(_source.View.SubView(_p.VPlaneOff, uvLen), v.Span.Slice(0, uvLen));
        int length = await EncodeSourceAsync(baseQIndex, tiles, _out!.View, 100);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// The same for planes on the accelerator, into <paramref name="output"/> (at least
    /// <see cref="Av1KeyframeEncoderGpu.GetMaxEncodedSize"/> bytes) on the accelerator; returns the temporal unit's length. 0, with
    /// nothing encoded and the reference kept: more than <paramref name="maxIntraPercent"/> percent of the picture is new (a scene
    /// cut), which the caller codes better as a key frame.
    /// </summary>
    public async Task<int> EncodeFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int baseQIndex, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output, int maxIntraPercent = 100)
    {
        Prepare(width, height, baseQIndex, tiles);
        int yLen = width * height, uvLen = _p.ChromaWidth * _p.ChromaHeight;
        if (y.Length < yLen || u.Length < uvLen || v.Length < uvLen) throw new ArgumentException("A plane is too short.");
        if (output.Length < Av1KeyframeEncoderGpu.GetMaxEncodedSize(width, height)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        _source!.View.SubView(_p.YPlaneOff, yLen).CopyFrom(y.SubView(0, yLen));
        _source.View.SubView(_p.UPlaneOff, uvLen).CopyFrom(u.SubView(0, uvLen));
        _source.View.SubView(_p.VPlaneOff, uvLen).CopyFrom(v.SubView(0, uvLen));
        return await EncodeSourceAsync(baseQIndex, tiles, output, maxIntraPercent);
    }

    /// <summary>Encodes the planes in <c>_source</c> into <paramref name="output"/>; returns the temporal unit's length (0: see <c>maxIntraPercent</c> above).</summary>
    private async Task<int> EncodeSourceAsync(int baseQIndex, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output, int maxIntraPercent)
    {
        if (!_hasReference) throw new InvalidOperationException("No reference: call SetReference with the key frame's reconstruction first.");
        int width = _p.Width, height = _p.Height;
        // motion search: the pyramid (source, then reference, in each level's buffer), then coarse to fine
        _luma(new Index1D(width * height), _reference!.View, _referenceLuma!.View, width, _p.ReconWidth);
        int half = _halfW * _halfH, quarter = _quarterW * _quarterH;
        _downsample(new Index1D(half), _source!.View, _half!.View, 0, width, width, height, 0, _halfW);
        _downsample(new Index1D(half), _referenceLuma.View, _half.View, 0, width, width, height, half, _halfW);
        // the quarter level reads the half level's buffer and writes its own
        _downsample(new Index1D(quarter), _half.View, _quarter!.View, 0, _halfW, _halfW, _halfH, 0, _quarterW);
        _downsample(new Index1D(quarter), _half.View, _quarter.View, half, _halfW, _halfW, _halfH, quarter, _quarterW);
        _fullPel(new Index1D(checked((int)_mvs!.Length)), _quarter.View, _half.View, _source.View, _referenceLuma.View, _searchArgs!.View, _mvs.View);

        // half pixels, quarter pixels, then the neighbours' vectors, each pass from the last one's result
        int newMvCost = Av1DequantTables.AcLookup8[baseQIndex] * 3 / 2;   // as the VP9 encoder's cost of a coded vector
        for (int pass = SubPixelMotion ? Av1InterEncodeKernels.RefineHalf : Av1InterEncodeKernels.RefineMerge; pass < Av1InterEncodeKernels.RefinePasses; pass++)
        {
            _refine(new Index1D(checked((int)_mvs.Length)), _reference.View, _meta!.View, _tables.View, _source.View, _mvs.View, _mvsNext!.View,
                _costs!.View, _p, pass, newMvCost);
            (_mvs, _mvsNext) = (_mvsNext, _mvs);
        }

        // where the picture is new: intra blocks
        LastIntraPositions = 0;
        if (IntraBlocks)
        {
            _intraCount.View.MemSetToZero();
            _intra(new Index1D(checked((int)_mvs.Length)), _source.View, _mvs.View, _costs!.View, _intraCount.View, _p, newMvCost);
            LastIntraPositions = (await _intraCount.CopyToHostAsync())[0];
            if (100L * LastIntraPositions > (long)maxIntraPercent * _mvs.Length) return 0;
        }

        // the decoder's own prediction of every inter block, then the residual on it: this frame's reconstruction
        await DecideModesAsync();
        for (int plane = 0; plane < 3; plane++)
            _predict(new Index1D((_p.ReconWidth >> (plane > 0 ? 1 : 0)) * (_p.ReconHeight >> (plane > 0 ? 1 : 0))),
                _frame!.View, _reference.View, _meta!.View, _mi.View, _tables.View, _noMask!.View, plane);
        int positions = checked((int)_mvs.Length), wave = checked((int)(_xfByte!.Length / Av1InterEncodeKernels.PredictBytes));
        var pacer = new LaunchPacer(_acc);
        for (int at = 0; at < positions; at += wave)
        {
            _residual(new Index1D(Math.Min(wave, positions - at)), _source.View, _frame!.View, _coefs!.View, _dcAcQuant.View,
                _xfByte.View, _xfInt!.View, _xfShort!.View, _mvs.View, _p, at, _coefStride, -1);
            await pacer.LaunchedAsync();
        }
        // then the intra blocks: each predicts from the blocks above it and to its left
        int cols16 = Av1InterEncodeKernels.Cols16(_p), rows16 = positions / cols16;
        for (int d = 0; LastIntraPositions > 0 && d < cols16 + rows16 - 1; d++)
        {
            int count = Math.Min(d, rows16 - 1) - Math.Max(0, d - (cols16 - 1)) + 1;
            _residual(new Index1D(count), _source.View, _frame!.View, _coefs!.View, _dcAcQuant.View,
                _xfByte.View, _xfInt!.View, _xfShort!.View, _mvs.View, _p, 0, _coefStride, d);
            await pacer.LaunchedAsync();
        }
        _skip(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi.View, _coefs!.View, _p, _coefStride);
        await FilterAsync(baseQIndex);

        int length = await EncodeSymbolsAsync(width, height, tiles, output);
        (_reference, _frame) = (_frame, _reference);
        return length;
    }

    /// <summary>
    /// The loop filter on the reconstruction in <c>_frame</c>, at the levels <see cref="LastFilterLevels"/> then has: of none and a few
    /// levels around the one libaom takes from the quantizer, the luma and the chroma level whose result is closest to the source.
    /// </summary>
    private async Task FilterAsync(int baseQIndex)
    {
        if (LoopFilterLevel is int fixedLevel) LastFilterLevels = (fixedLevel, fixedLevel);
        else
        {
            // libaom av1_pick_filter_level, LPF_PICK_FROM_Q, an 8-bit inter frame
            int guess = Math.Clamp((int)((Av1DequantTables.AcLookup8[baseQIndex] * 6017L + 650707 + (1 << 17)) >> 18), 1, 63);
            var levels = new[] { 0, guess, guess * 2, guess * 4, guess * 8 };
            for (int k = 0; k < FilterCandidates; k++)
            {
                levels[k] = Math.Min(levels[k], 63);
                _trial!.View.CopyFrom(_frame!.View);
                if (k > 0) Deblock(_trial.View, levels[k], levels[k]);
                _rowError(new Index1D(checked((int)_rowErrors!.Length)), _trial.View, _source!.View, _rowErrors.View, _p);
                _errorSum(new Index1D(2), _rowErrors.View, _errors.View, k, _p.Height);
            }
            long[] errors = await _errors.CopyToHostAsync();
            int luma = 0, chroma = 0;
            for (int k = 1; k < FilterCandidates; k++)
            {
                if (errors[k * 2] < errors[luma * 2]) luma = k;
                if (errors[k * 2 + 1] < errors[chroma * 2 + 1]) chroma = k;
            }
            LastFilterLevels = luma == 0 ? (0, 0) : (levels[luma], levels[chroma]);   // without a luma level the header has no chroma level
        }
        if (LastFilterLevels.Luma > 0) Deblock(_frame!.View, LastFilterLevels.Luma, LastFilterLevels.Chroma);
    }

    /// <summary>The decoder's deblocking passes over <paramref name="frame"/>: every plane's vertical edges, then its horizontal ones.</summary>
    private void Deblock(ArrayView1D<int, Stride1D.Dense> frame, int luma, int chroma)
    {
        _filterLevels(new Index1D(4), _meta!.View, luma, chroma);
        for (int plane = 0; plane < (chroma > 0 ? 3 : 1); plane++)
            for (int dir = 0; dir < 2; dir++)
                _deblock(new Index1D(plane == 0 ? _p.FrameMiCols * _p.FrameMiRows : ((_p.FrameMiCols + 1) >> 1) * ((_p.FrameMiRows + 1) >> 1)),
                    frame, _meta.View, _mi!.View, _tables.View, plane, dir);
    }

    /// <summary>The framing blob of a frame with the levels <see cref="LastFilterLevels"/>.</summary>
    private (MemoryBuffer1D<byte, Stride1D.Dense> Blob, int BOffset, int BLen) Framing()
    {
        if (_blobs.TryGetValue(LastFilterLevels, out var framing)) return framing;
        byte[] blob = Av1KeyframeFraming.BuildInterFramingBlob(_p.Width, _p.Height, _p.BaseQIndex, _tiles, out int bOffset, out int bLen,
            LastFilterLevels.Luma, LastFilterLevels.Chroma);
        return _blobs[LastFilterLevels] = (_acc.Allocate1D(blob), bOffset, bLen);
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

    /// <summary>The last frame's motion vectors, one per 16x16 position in raster order (Av1InterEncodeKernels.IntraBlock: intra; diagnostics).</summary>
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
        await DecideModesAsync();   // every block skipped
        LastFilterLevels = (0, 0);
        int length = await EncodeSymbolsAsync(width, height, tiles, _out!.View);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>The mode-info grid of the vectors in <c>_mvs</c>, every block skipped so far, with each block's mode.</summary>
    private async Task DecideModesAsync()
    {
        int cells = _p.FrameMiCols * _p.FrameMiRows, units = cells / 4, wave = checked((int)(_modeScratch!.Length / Av1InterEncodeKernels.LocInts));
        _modeInfo(new Index1D(cells), _mi!.View, _mvs!.View, _p);
        var pacer = new LaunchPacer(_acc);
        for (int at = 0; at < units; at += wave)
        {
            _mode(new Index1D(Math.Min(wave, units - at)), _constants!.View, _mi.View, _modes!.View, _modeScratch.View, _p, at);
            await pacer.LaunchedAsync();
        }
        _applyModes(new Index1D(cells), _mi.View, _modes!.View, _p);
    }

    /// <summary>The temporal unit of the frame whose mode info is in <c>_mi</c> and whose coefficients are in <c>_coefs</c>.</summary>
    private async Task<int> EncodeSymbolsAsync(int width, int height, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output)
    {
        _tile!.View.MemSetToZero();
        _tileLen!.View.MemSetToZero();
        _scratchInt!.View.MemSetToZero();

        int tileCount = tiles.TileCount;
        var (sbCols, sbRows) = Av1FrameSequentialEncodeKernel.LargestTileSb(_p);
        int slots = sbCols * sbRows * 16;
        int wave = Av1FrameSequentialEncodeKernel.GetWaveSlots(tileCount, slots);
        int threads = checked(tileCount * wave);
        EnsureSymbolBuffers(threads);
        var strides = new Av1FrameBatchStrides { TileStride = _tileStride, ScratchIntStride = _scratchIntLen, WaveSlots = wave, CoefStride = _coefStride };
        var symPlacement = SerialThreadPlacement.Create(_acc, _symbolizeGroup, threads);
        var tilePlacement = SerialThreadPlacement.Create(_acc, _rangeCodeGroup, tileCount);
        var pacer = new LaunchPacer(_acc);
        for (int w = 0; w < slots; w += wave)
        {
            strides.Placement = symPlacement;
            _symbolize(new Index1D(checked((int)symPlacement.Extent)), _constsByte.View, _constsUshort.View, _constants!.View, _mi!.View, _coefs!.View, _sym!.View, _levels!.View, _p, strides, w);
            await pacer.LaunchedAsync();
            strides.Placement = tilePlacement;
            _rangeCode(new Index1D(checked((int)tilePlacement.Extent)), _tile.View, _tileLen.View, _sym.View, _scratchInt.View, _p, strides, w);
            await pacer.LaunchedAsync();
        }

        int cap = Av1KeyframeEncoderGpu.GetMaxEncodedSize(width, height);
        var (blob, bOffset, bLen) = Framing();
        _obu.Run(blob.View, _tile.View, _tileLen.View, _tileOff!.View, output, _outLen.View, bOffset, bLen, tileCount, _tileStride, cap);
        await _acc.SynchronizeAsync();
        return (await _outLen.CopyToHostAsync())[0];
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
        _trial = _acc.Allocate1D<int>(samples);
        _rowErrors = _acc.Allocate1D<int>(height + 2 * _p.ChromaHeight);
        _noMask = _acc.Allocate1D<int>(1);        // the compound masks' buffer: no compound blocks here
        _mvs = _acc.Allocate1D<int>((long)Av1InterEncodeKernels.Cols16(_p) * ((_p.FrameMiRows + 3) >> 2));
        _mvsNext = _acc.Allocate1D<int>(_mvs.Length);
        _costs = _acc.Allocate1D<int>(_mvs.Length);
        int units = _p.FrameMiCols * _p.FrameMiRows / 4;   // 8x8 units
        _modes = _acc.Allocate1D<int>(units);
        _modeScratch = _acc.Allocate1D<int>((long)Math.Min(units, 1 << 16) * Av1InterEncodeKernels.LocInts);
        _halfW = (width + 1) >> 1; _halfH = (height + 1) >> 1;
        _quarterW = (_halfW + 1) >> 1; _quarterH = (_halfH + 1) >> 1;
        _source = _acc.Allocate1D<byte>(width * height + 2 * _p.ChromaWidth * _p.ChromaHeight);
        _referenceLuma = _acc.Allocate1D<byte>(width * height);
        _half = _acc.Allocate1D<byte>(2L * _halfW * _halfH);
        _quarter = _acc.Allocate1D<byte>(2L * _quarterW * _quarterH);
        var (sbCols, sbRows) = Av1FrameSequentialEncodeKernel.LargestTileSb(_p);
        _coefStride = checked(sbCols * sbRows * 16 * Av1FrameSequentialEncodeKernel.SlotInts);
        _coefs = _acc.Allocate1D<int>((long)tileCount * _coefStride);
        long wave = Math.Min(ResidualWave, _mvs.Length);
        _xfByte = _acc.Allocate1D<byte>(wave * Av1InterEncodeKernels.PredictBytes);
        _xfInt = _acc.Allocate1D<int>(wave * Av1FrameSequentialEncodeKernel.XfIntLength);
        _xfShort = _acc.Allocate1D<short>(wave * Av1FrameSequentialEncodeKernel.XfShortLength);
        // the search's arguments (its mode-info units are 8x8 blocks)
        var a = new int[Vp9MArg.Count];
        a[Vp9RArg.MiCols] = (width + 7) >> 3; a[Vp9RArg.MiRows] = (height + 7) >> 3;
        a[Vp9MArg.Width] = width; a[Vp9MArg.Height] = height; a[Vp9MArg.Stride] = width;
        a[Vp9MArg.HalfW] = _halfW; a[Vp9MArg.HalfH] = _halfH; a[Vp9MArg.QuarterW] = _quarterW; a[Vp9MArg.QuarterH] = _quarterH;
        a[Vp9MArg.LengthCost] = 1 + Av1DequantTables.AcLookup8[baseQIndex] / 32;   // as the VP9 encoder: a bit is worth about one step
        _searchArgs = _acc.Allocate1D(a);
        _tiles = tiles;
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
        if (_levels != null && _levels.Length >= (long)threads * Av1FrameSequentialEncodeKernel.LevelsLength) return;
        _sym?.Dispose(); _levels?.Dispose();
        _sym = _acc.Allocate1D<int>((long)threads * (Av1SymbolStreamGpu.SlotInts + Av1InterEncodeKernels.LocInts));
        _levels = _acc.Allocate1D<byte>((long)threads * Av1FrameSequentialEncodeKernel.LevelsLength);
    }

    private void DisposeFrameBuffers()
    {
        _constants?.Dispose(); _mi?.Dispose(); _scratchInt?.Dispose(); _tileOff?.Dispose();
        foreach (var framing in _blobs.Values) framing.Blob.Dispose();
        _blobs.Clear();
        _trial?.Dispose(); _rowErrors?.Dispose();
        _trial = _rowErrors = null;
        _tile?.Dispose(); _out?.Dispose(); _tileLen?.Dispose();
        _constants = _mi = _scratchInt = _tileOff = null;
        _tile = _out = null;
        _tileLen = null;
        _reference?.Dispose(); _frame?.Dispose(); _meta?.Dispose(); _noMask?.Dispose(); _mvs?.Dispose(); _searchArgs?.Dispose();
        _mvsNext?.Dispose(); _costs?.Dispose(); _modes?.Dispose(); _modeScratch?.Dispose();
        _source?.Dispose(); _referenceLuma?.Dispose(); _half?.Dispose(); _quarter?.Dispose();
        _reference = _frame = _meta = _noMask = _mvs = _mvsNext = _costs = _searchArgs = _modes = _modeScratch = null;
        _coefs?.Dispose(); _xfInt?.Dispose(); _xfByte?.Dispose(); _xfShort?.Dispose();
        _coefs = _xfInt = null; _xfByte = null; _xfShort = null;
        _source = _referenceLuma = _half = _quarter = null;
        _hasReference = false;
        _key = (-1, 0, 0, 0, 0);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        DisposeFrameBuffers();
        _sym?.Dispose(); _levels?.Dispose();
        _constsUshort.Dispose(); _constsByte.Dispose(); _dcAcQuant.Dispose(); _outLen.Dispose(); _intraCount.Dispose(); _errors.Dispose(); _tables.Dispose();
    }
}

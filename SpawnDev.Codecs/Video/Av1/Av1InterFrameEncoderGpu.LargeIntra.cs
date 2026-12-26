// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// Av1InterFrameEncoderGpu's intra blocks of 32x32, 32x16, 16x32, 32x8 and 8x32 in key frames and pictures (Av1LargeIntraKernels).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

internal sealed partial class Av1InterFrameEncoderGpu
{
    /// <summary>
    /// Key frames, intra-only frames and pictures: an area of 32x32 is one intra block where that costs less than its four quarters, each with its own choice of blocks. Needs <see cref="IntraTrim"/>,
    /// <see cref="SmallBlocks"/> and the real prices of the intra syntax.
    /// </summary>
    internal bool LargeIntraBlocks { get; set; }

    private bool UsesLargeIntra => LargeIntraBlocks & IntraModes & PricesIntra & IntraTrim & SmallBlocks;

    /// <summary>With <see cref="LargeIntraBlocks"/>: such an area may also be two blocks of 32x16 or 16x32, or four of 32x8 or 8x32 (with 4:2:2 not those higher than wide, which it does not have).</summary>
    internal bool LargeIntraShapes { get; set; }

    private bool UsesLargeIntraShapes => UsesLargeIntra & LargeIntraShapes;

    /// <summary>The most blocks of 32x32 in one launch, for the size of the candidates' buffer (35 MB with 4:2:0, 69 MB with full chroma), and threads by candidate, each with its own scratch.</summary>
    private const int MostLargeIntra = 256, MostLargeIntraThreads = 1024;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _largeIntraResidual = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int> _largeIntraTransform = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1ResidualArgs> _largeIntraCost = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _largeIntraChoose = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _largeIntraReconstruct = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _largeIntraPick = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int> _partResidual = null!, _partChoose = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int, int> _partTransform = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1ResidualArgs, int> _partCost = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int> _partReconstruct = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _largeIntraShape = null!;
    private Task? _largeIntraLoad, _inverseLoad, _coefficientsLoad;

    private MemoryBuffer1D<int, Stride1D.Dense>? _largeIntraWork, _largeIntraBlocks, _largeIntraScratch, _largeIntraRecords, _largeIntraInverse, _largeIntraAreas;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _largeIntraLevels;
    private int _largeIntraWave, _largeIntraThreads;

    private Task LoadLargeIntraAsync()
    {
        var a = _acc;
        _cosines ??= a.Allocate1D(Av1LargeTransformKernels.Cosines());
        if (_largeIntraLoad is { IsFaulted: false, IsCanceled: false }) return _largeIntraLoad;
        return _largeIntraLoad = KernelLoadBatch.TogetherAsync(a,
            async () => _largeIntraResidual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, Av1ResidualArgs>(Av1LargeIntraKernels.ResidualKernel),
            async () => _largeIntraTransform = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int>(
                Av1LargeIntraKernels.TransformKernel),
            async () => _largeIntraCost = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
                Av1ResidualArgs>(Av1LargeIntraKernels.CostKernel),
            async () => _largeIntraChoose = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, Av1ResidualArgs>(Av1LargeIntraKernels.ChooseKernel),
            async () => _largeIntraReconstruct = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs>(Av1LargeIntraKernels.ReconstructKernel),
            async () => _largeIntraPick = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs>(Av1LargeIntraKernels.PickKernel),
            async () =>
            {
                if (LargeIntraShapes) _partResidual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                    ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int>(Av1LargeIntraKernels.PartResidualKernel);
            },
            async () =>
            {
                if (LargeIntraShapes) _partTransform = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int, int>(
                    Av1LargeIntraKernels.PartTransformKernel);
            },
            async () =>
            {
                if (LargeIntraShapes) _partCost = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1ResidualArgs, int>(
                    Av1LargeIntraKernels.PartCostKernel);
            },
            async () =>
            {
                if (LargeIntraShapes) _partChoose = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                    ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int>(Av1LargeIntraKernels.PartChooseKernel);
            },
            async () =>
            {
                if (LargeIntraShapes) _partReconstruct = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs, int>(
                    Av1LargeIntraKernels.PartReconstructKernel);
            },
            async () =>
            {
                if (LargeIntraShapes) _largeIntraShape = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                    Av1ResidualArgs>(Av1LargeIntraKernels.ShapeKernel);
            },
            LoadInverseAsync,
            LoadCoefficientsAsync);
    }

    /// <summary>The decoder's inverse transform, for large blocks of either kind.</summary>
    private Task LoadInverseAsync()
    {
        return _inverseLoad ??= Load();
        async Task Load() => _inverse = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
            Av1ReconKernels.InverseTransformKernel);
    }

    /// <summary>The symbols of the levels of large blocks of either kind.</summary>
    private Task LoadCoefficientsAsync()
    {
        return _coefficientsLoad ??= Load();
        async Task Load()
        {
            _coefficients = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
                Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1LargeTransformKernels.CoefficientsKernel);
            _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
                Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1LargeTransformKernels.CoefficientsKernel, out var info);   // from the accelerator's cache: for its group size
            _coefficientsGroup = info?.MinGroupSize ?? 1;
        }
    }

    /// <summary>The buffers of the frame size's waves, and how many blocks of 32x32 a launch has at most.</summary>
    private void AllocateLargeIntra()
    {
        if (_largeIntraWork != null) return;
        int cols = (Av1InterEncodeKernels.IntraTile(_p, out int rows) + 1) / 2;
        _largeIntraWave = Math.Min(Math.Min(_intraThreads, MostLargeIntra), _p.TileCols * _p.TileRows * Math.Min((rows + 1) / 2, (cols + 1) / 2));
        _largeIntraThreads = Math.Min(_largeIntraWave * Av1LargeIntraKernels.Candidates, MostLargeIntraThreads);
        int lanes = UsesLargeIntraShapes ? _largeIntraWave * Av1LargeIntraKernels.Shapes : 0, records = Math.Max(_largeIntraWave, lanes) * 3;
        _largeIntraWork = _acc.Allocate1D<int>(2L * Math.Max((long)_largeIntraWave * Av1LargeIntraKernels.CandidateIntsOf(_p), (long)lanes * Av1LargeIntraKernels.LaneInts(_p)));
        if (lanes > 0) _largeIntraAreas = _acc.Allocate1D<int>((long)lanes * Av1LargeIntraKernels.LaneAreaInts(_p));
        _largeIntraBlocks = _acc.Allocate1D<int>(_largeIntraWave * Av1LargeIntraKernels.BlockInts);
        _largeIntraScratch = _acc.Allocate1D<int>((long)_largeIntraThreads * Av1LargeIntraKernels.ScratchInts);
        _largeIntraLevels = _acc.Allocate1D<byte>((long)_largeIntraThreads * Av1FrameSequentialEncodeKernel.LevelsLength);
        _largeIntraRecords = _acc.Allocate1D<int>(records * Av1TxRec.Stride);
        _largeIntraInverse = _acc.Allocate1D<int>((long)Math.Min(records, Av1ReconKernels.ItxThreads) * Av1Itx.ScratchInts);
    }

    private void DisposeLargeIntra()
    {
        _largeIntraWork?.Dispose(); _largeIntraBlocks?.Dispose(); _largeIntraScratch?.Dispose(); _largeIntraRecords?.Dispose(); _largeIntraInverse?.Dispose();
        _largeIntraLevels?.Dispose(); _largeIntraAreas?.Dispose();
        _largeIntraLevels = null;
        _largeIntraAreas = null;
        _largeIntraWork = _largeIntraBlocks = _largeIntraScratch = _largeIntraRecords = _largeIntraInverse = null;
    }

    /// <summary>Of a wave's <paramref name="blocks"/> areas of 32x32 from args.Start on, whose quarters are coded: which are one block instead.</summary>
    private async Task ChooseLargeIntraAsync(LaunchPacer pacer, Av1ResidualArgs args, int blocks)
    {
        int threads = blocks * Av1LargeIntraKernels.Candidates, samples = blocks * Av1LargeIntraKernels.CandidateIntsOf(_p), records = blocks * 3;
        args.LevelsAt = _levelsAt;
        args.Half = checked((int)(_largeIntraWork!.Length / 2));
        for (args.FirstStep = 0; args.FirstStep < threads; args.FirstStep += _largeIntraThreads)
        {
            _largeIntraResidual(new Index1D(Math.Min(_largeIntraThreads, threads - args.FirstStep)), _source!.View, _frame!.View, _largeIntraWork.View, _largeIntraBlocks!.View, _intraTables.View,
                _mi!.View, _largeIntraScratch!.View, args);
            await pacer.LaunchedAsync();
        }
        for (int pass = 0; pass < 2; pass++)
        {
            _largeIntraTransform(new Index1D(samples), _largeIntraWork.View, _cosines!.View, _largeIntraBlocks!.View, _intraTables.View, args, pass);
            await pacer.LaunchedAsync();
        }
        for (args.FirstStep = 0; args.FirstStep < threads; args.FirstStep += _largeIntraThreads)
        {
            _largeIntraCost(new Index1D(Math.Min(_largeIntraThreads, threads - args.FirstStep)), _largeIntraWork.View, _largeIntraBlocks!.View, _intraTables.View, _coefs!.View, _largeIntraLevels!.View, args);
            await pacer.LaunchedAsync();
        }
        if ((args.Modes & Av1InterEncodeKernels.WithDepths) != 0)
        {
            _largeIntraPick(new Index1D(blocks), _largeIntraBlocks!.View, _intraTables.View, _mi!.View, _xfInt!.View, args);
            await pacer.LaunchedAsync();
            (args.FirstStep, args.LastStep, args.Quarter) = (Av1InterEncodeKernels.IntraSteps, Av1InterEncodeKernels.IntraSteps + 1, 1);
            _intraResidual(new Index1D(blocks), _source!.View, _frame!.View, _coefs!.View, _xfInt.View, _xfShort!.View, _intraTables.View, _mi.View, _intraLevels!.View, args);
            await pacer.LaunchedAsync();
        }
        _largeIntraChoose(new Index1D(blocks), _frame!.View, _coefs!.View, _largeIntraWork.View, _largeIntraBlocks!.View, _largeIntraRecords!.View, _intraTables.View, _mi!.View, _xfInt!.View, args);
        await pacer.LaunchedAsync();
        _inverse(new Index1D(Math.Min(records, Av1ReconKernels.ItxThreads)), _largeIntraRecords.View, _largeIntraWork.View, _tables.View, _largeIntraInverse!.View, records, _p.BitDepth);
        await pacer.LaunchedAsync();
        _largeIntraReconstruct(new Index1D(blocks * Av1LargeIntraKernels.SamplesOf(_p)), _frame.View, _largeIntraWork.View, _largeIntraBlocks.View, args);
        await pacer.LaunchedAsync();
        if (UsesLargeIntraShapes) await ChooseLargeIntraShapesAsync(pacer, args, blocks);
    }

    /// <summary>Then which of them are two halves or four strips instead: the four ways side by side, each part after the one before it.</summary>
    private async Task ChooseLargeIntraShapesAsync(LaunchPacer pacer, Av1ResidualArgs args, int blocks)
    {
        int lanes = blocks * Av1LargeIntraKernels.Shapes, threads = lanes * Av1LargeIntraKernels.Candidates, records = lanes * 3;
        for (int part = 0; part < 4; part++)
        {
            for (args.FirstStep = 0; args.FirstStep < threads; args.FirstStep += _largeIntraThreads)
            {
                _partResidual(new Index1D(Math.Min(_largeIntraThreads, threads - args.FirstStep)), _source!.View, _frame!.View, _largeIntraWork!.View, _largeIntraBlocks!.View, _largeIntraAreas!.View,
                    _intraTables.View, _mi!.View, _largeIntraScratch!.View, args, part);
                await pacer.LaunchedAsync();
            }
            for (int pass = 0; pass < 2; pass++)
            {
                _partTransform(new Index1D(lanes * Av1LargeIntraKernels.LaneInts(_p)), _largeIntraWork!.View, _cosines!.View, _largeIntraBlocks!.View, _intraTables.View, args, part, pass);
                await pacer.LaunchedAsync();
            }
            for (args.FirstStep = 0; args.FirstStep < threads; args.FirstStep += _largeIntraThreads)
            {
                _partCost(new Index1D(Math.Min(_largeIntraThreads, threads - args.FirstStep)), _largeIntraWork!.View, _largeIntraBlocks!.View, _intraTables.View, _coefs!.View, _largeIntraLevels!.View, args, part);
                await pacer.LaunchedAsync();
            }
            _partChoose(new Index1D(lanes), _frame!.View, _largeIntraAreas!.View, _largeIntraWork!.View, _largeIntraBlocks!.View, _largeIntraRecords!.View, _intraTables.View, _mi!.View, _largeIntraScratch!.View,
                args, part);
            await pacer.LaunchedAsync();
            _inverse(new Index1D(Math.Min(records, Av1ReconKernels.ItxThreads)), _largeIntraRecords.View, _largeIntraWork.View, _tables.View, _largeIntraInverse!.View, records, _p.BitDepth);
            await pacer.LaunchedAsync();
            _partReconstruct(new Index1D(lanes * (Av1LargeIntraKernels.SamplesOf(_p) / 2)), _largeIntraAreas.View, _largeIntraWork.View, _largeIntraBlocks.View, args, part);
            await pacer.LaunchedAsync();
        }
        _largeIntraShape(new Index1D(blocks), _frame!.View, _coefs!.View, _largeIntraAreas!.View, _largeIntraBlocks!.View, _intraTables.View, _mi!.View, args);
        await pacer.LaunchedAsync();
    }
}

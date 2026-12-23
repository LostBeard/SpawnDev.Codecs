// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>
/// A frame's loop restoration as its header codes it: per plane which filters its units may use (0 none, 1 Wiener, 2 self-guided, 3 any of them,
/// chosen per unit), and the width and height of a luma unit (a chroma unit has half of it).
/// </summary>
internal readonly record struct Av1RestorationChoice(int Y, int U, int V, int UnitSize)
{
    /// <summary>Some plane has a filter.</summary>
    public bool Any => (Y | U | V) != 0;
}

/// <summary>
/// Loop restoration of the AV1 encoder, host side (pure coordinator; Av1RestorationEncodeKernels): fits a Wiener and a self-guided filter to every
/// restoration unit, filters the frame with each by the decoder's own kernel (Av1LoopRestoration.LrKernel), keeps the cheapest per unit and restores
/// the frame with those. The units' filters stay behind the frame's constants, where the symbol pass codes them from.
/// </summary>
internal sealed class Av1RestorationGpu : IDisposable
{
    /// <summary>
    /// The self-guided parameter sets tried, of sixteen: strong to weak with both radii, then two of the small radius and one of the large one alone.
    /// </summary>
    internal static readonly int[] ParameterSets = { 0, 3, 6, 9, 11, 13, 14 };
    private static readonly int[] EveryParameterSet = Enumerable.Range(0, 16).ToArray();

    /// <summary>Fits of the Wiener filter: vertical, horizontal, and both once more, each with the other one fixed.</summary>
    private const int WienerPasses = 4;

    private readonly Accelerator _acc;
    private readonly LaunchPacer _pacer;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _types;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _filter = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<long>, Av1FrameSeqEncodeParams, int> _wienerRow = null!, _guidedRow = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int> _wienerSolve = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, int, int> _guidedSolve = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _take = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<long>, Av1FrameSeqEncodeParams> _errorRow = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<long>, int> _errorUnit = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, int> _decide = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _references = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _frameTypes = null!;
    private MemoryBuffer1D<int, Stride1D.Dense>? _deblocked, _src, _trial, _cand;
    private MemoryBuffer1D<long, Stride1D.Dense>? _sums, _best, _errors;

    private Av1RestorationGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _types = accelerator.Allocate1D<int>(3);
    }

    /// <summary>One with its kernels loaded (started together: the browser builds their pipelines side by side).</summary>
    public static async Task<Av1RestorationGpu> CreateAsync(Accelerator accelerator)
    {
        var r = new Av1RestorationGpu(accelerator);
        var a = accelerator;
        try
        {
            await KernelLoadBatch.TogetherAsync(a,
                async () => r._filter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1LoopRestoration.LrKernel),
                async () => r._wienerRow = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<long>,
                    Av1FrameSeqEncodeParams, int>(Av1RestorationEncodeKernels.WienerRowKernel),
                async () => r._wienerSolve = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(Av1RestorationEncodeKernels.WienerSolveKernel),
                async () => r._guidedRow = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<long>,
                    Av1FrameSeqEncodeParams, int>(Av1RestorationEncodeKernels.SelfGuidedRowKernel),
                async () => r._guidedSolve = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, int, int>(
                    Av1RestorationEncodeKernels.SelfGuidedSolveKernel),
                async () => r._take = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Av1RestorationEncodeKernels.TakeKernel),
                async () => r._errorRow = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<long>, Av1FrameSeqEncodeParams>(
                    Av1RestorationEncodeKernels.ErrorRowKernel),
                async () => r._errorUnit = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<long>, int>(Av1RestorationEncodeKernels.ErrorUnitKernel),
                async () => r._decide = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(Av1RestorationEncodeKernels.DecideKernel),
                async () => r._references = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1RestorationEncodeKernels.ReferenceKernel),
                async () => r._frameTypes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Av1RestorationEncodeKernels.FrameTypesKernel));
            return r;
        }
        catch { r.Dispose(); throw; }
    }

    private static MemoryBuffer1D<T, Stride1D.Dense> Ensure<T>(Accelerator acc, ref MemoryBuffer1D<T, Stride1D.Dense>? buffer, long length) where T : unmanaged
    {
        if (buffer == null || buffer.Length != length)
        {
            buffer?.Dispose();
            buffer = null;
            buffer = acc.Allocate1D<T>(length);
        }
        return buffer;
    }

    /// <summary>Notes the deblocked frame, before CDEF: the filters read the rows around each stripe of 64 rows from it.</summary>
    public void KeepDeblocked(ArrayView1D<int, Stride1D.Dense> frame) => Ensure(_acc, ref _deblocked, frame.Length).View.CopyFrom(frame);

    /// <summary>A frame without restoration: its planes' types in <paramref name="constants"/> become 0, so no superblock codes a unit.</summary>
    public void Clear(ArrayView1D<int, Stride1D.Dense> constants) => _frameTypes(new Index1D(1), constants, _types.View, 0);

    /// <summary>
    /// Restores <paramref name="frame"/> (deblocked: <see cref="KeepDeblocked"/>, then CDEF's) towards <paramref name="source"/> (Y, U, V, tightly packed)
    /// and leaves its units' filters in <paramref name="constants"/> (Av1RestorationEncodeKernels.AddUnits, for the same <paramref name="unitSize"/>).
    /// <paramref name="everySet"/>: the self-guided filter tries all sixteen parameter sets, not <see cref="ParameterSets"/>.
    /// </summary>
    public async Task<Av1RestorationChoice> RunAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<byte, Stride1D.Dense> source,
        ArrayView1D<int, Stride1D.Dense> constants, ArrayView1D<int, Stride1D.Dense> tables, Av1FrameSeqEncodeParams p, int qAc, int unitSize, bool everySet)
    {
        var (units, rows) = Av1RestorationEncodeKernels.Counts(p, unitSize);
        int[] sets = everySet ? EveryParameterSet : ParameterSets;
        var deb = (_deblocked ?? throw new InvalidOperationException("KeepDeblocked first.")).View;
        var src = Ensure(_acc, ref _src, frame.Length).View;
        var trial = Ensure(_acc, ref _trial, frame.Length).View;
        var cand = Ensure(_acc, ref _cand, (long)units * Av1RestorationEncodeKernels.CandidateStride).View;
        var sums = Ensure(_acc, ref _sums, (long)rows * Av1RestorationEncodeKernels.Sums).View;
        var best = Ensure(_acc, ref _best, units).View;
        var errors = Ensure(_acc, ref _errors, (long)units * 3).View;
        src.CopyFrom(frame);
        cand.MemSetToZero();   // the first vertical fit has no horizontal filter
        for (int pass = 0; pass < WienerPasses; pass++)
        {
            _wienerRow(new Index1D(rows), src, deb, source, constants, cand, sums, p, pass);
            await _pacer.LaunchedAsync();
            _wienerSolve(new Index1D(units), constants, tables, cand, sums, pass);
            await _pacer.LaunchedAsync();
        }
        for (int k = 0; k < sets.Length; k++)
        {
            _guidedRow(new Index1D(rows), src, deb, source, constants, tables, sums, p, sets[k]);
            await _pacer.LaunchedAsync();
            _guidedSolve(new Index1D(units), constants, tables, cand, sums, best, sets[k], k == 0 ? 1 : 0);
            await _pacer.LaunchedAsync();
        }
        await ErrorsAsync(src, source, constants, sums, errors, p, rows, units, 0);
        for (int which = 0; which < 2; which++)
        {
            _take(new Index1D(units), constants, cand, which);
            await FilterAsync(trial, src, deb, constants, tables, p, 1, 1, 1);
            await ErrorsAsync(trial, source, constants, sums, errors, p, rows, units, which + 1);
        }
        _decide(new Index1D(units), constants, cand, errors, qAc);
        _references(new Index1D(p.TileCols * p.TileRows), constants, tables, p);
        _frameTypes(new Index1D(1), constants, _types.View, 1);
        await _pacer.LaunchedAsync();
        int[] types = await _types.CopyToHostAsync();
        await FilterAsync(frame, src, deb, constants, tables, p, types[0], types[1], types[2]);
        return new Av1RestorationChoice(types[0], types[1], types[2], unitSize);
    }

    /// <summary>The decoder's filter over the planes whose type is not 0.</summary>
    private async Task FilterAsync(ArrayView1D<int, Stride1D.Dense> to, ArrayView1D<int, Stride1D.Dense> src, ArrayView1D<int, Stride1D.Dense> deb,
        ArrayView1D<int, Stride1D.Dense> constants, ArrayView1D<int, Stride1D.Dense> tables, Av1FrameSeqEncodeParams p, int y, int u, int v)
    {
        for (int plane = 0; plane < 3; plane++)
        {
            if ((plane == 0 ? y : plane == 1 ? u : v) == 0) continue;
            _filter(new Index1D(plane == 0 ? p.Width * p.Height : p.ChromaWidth * p.ChromaHeight), to, src, deb, constants, tables, plane);
            await _pacer.LaunchedAsync();
        }
    }

    /// <summary>Every unit's squared error of <paramref name="frame"/>, to its slot <paramref name="slot"/>.</summary>
    private async Task ErrorsAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<byte, Stride1D.Dense> source, ArrayView1D<int, Stride1D.Dense> constants,
        ArrayView1D<long, Stride1D.Dense> sums, ArrayView1D<long, Stride1D.Dense> errors, Av1FrameSeqEncodeParams p, int rows, int units, int slot)
    {
        _errorRow(new Index1D(rows), frame, source, constants, sums, p);
        await _pacer.LaunchedAsync();
        _errorUnit(new Index1D(units), constants, sums, errors, slot);
        await _pacer.LaunchedAsync();
    }

    public void Dispose()
    {
        _types.Dispose();
        _deblocked?.Dispose(); _src?.Dispose(); _trial?.Dispose(); _cand?.Dispose(); _sums?.Dispose(); _best?.Dispose(); _errors?.Dispose();
    }
}

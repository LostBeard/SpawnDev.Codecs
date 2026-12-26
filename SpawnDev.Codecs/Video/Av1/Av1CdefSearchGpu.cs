// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// The search for several CDEF strength sets, host side (pure coordinator): Av1CdefSearchKernels. The host reads the errors of 1, 2, 4 and 8 sets once and decides
// how many are worth their bits.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

internal sealed partial class Av1CdefGpu
{
    private static readonly int[] EverySecondary = { 0, 1, 2, 4 };
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _unitError;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _bestSet = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, int> _setTotals = null!;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>, int, int, int> _takeSet = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _chooseSet = null!;
    private MemoryBuffer1D<int, Stride1D.Dense>? _unitErrors, _best, _sets;
    private MemoryBuffer1D<long, Stride1D.Dense>? _totals, _costs;

    private async Task LoadSearchAsync()
    {
        if (_unitError != null) return;
        Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> unitError = null!;
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => unitError = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(
                Av1CdefSearchKernels.UnitErrorsKernel),
            async () => _bestSet = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(Av1CdefSearchKernels.BestKernel),
            async () => _setTotals = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(Av1CdefSearchKernels.TotalsKernel),
            async () => _takeSet = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>, int, int, int>(Av1CdefSearchKernels.TakeKernel),
            async () => _chooseSet = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1CdefSearchKernels.ChooseKernel));
        _sets ??= _acc.Allocate1D<int>(Av1CdefSearchKernels.SetsLength);
        _totals ??= _acc.Allocate1D<long>(Av1CdefSearchKernels.Candidates * Av1CdefSearchKernels.Candidates);
        _costs ??= _acc.Allocate1D<long>(4);
        _unitError = unitError;
    }

    /// <summary>
    /// Up to <paramref name="most"/> strength sets (1, 2, 4 or 8): as many as are worth their bits at the AC quantizer step <paramref name="qAc"/>. <see cref="MarkUnits"/> first;
    /// afterwards <paramref name="mi"/> says which one each unit takes and which block codes that.
    /// </summary>
    public async Task<Av1CdefChoice> PickSetsAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> source, ArrayView1D<int, Stride1D.Dense> mi,
        ArrayView1D<int, Stride1D.Dense> meta, Av1FrameSeqEncodeParams p, int most, int qAc)
    {
        await LoadSearchAsync();
        EnsureBuffers(frame.Length, p);
        int units = Av1CdefSearchKernels.Units(p), damping = Av1CdefChoice.DampingFor(p.BaseQIndex);
        if (_best == null || _best.Length != units)
        {
            _best?.Dispose(); _unitErrors?.Dispose();
            _best = _acc.Allocate1D<int>(units);
            _unitErrors = _acc.Allocate1D<int>((long)units * 2 * Av1CdefSearchKernels.Candidates);
        }
        _sets!.View.MemSetToZero();
        for (int k = 0; k < Av1CdefSearchKernels.Candidates; k++)
        {
            await FilterTrialAsync(frame, mi, meta, p, Choice(damping, k, k));
            _unitError!(new Index1D(units), _trial!.View, source, mi, _unitErrors!.View, _sets.View, p, k);
            await _pacer.LaunchedAsync();
        }
        for (int size = 1, log2 = 0; size <= most; size *= 2, log2++)
        {
            for (int s = size / 2; s < size; s++) await TakeAsync(units, size, log2, s, count: s, without: -1);
            for (int s = 0; s < size & size > 1; s++) await TakeAsync(units, size, log2, s, count: size, without: s);   // against the ones that came later
        }
        int[] sets = await _sets.CopyToHostAsync();
        long[] costs = await _costs!.CopyToHostAsync();
        // squared error plus lambda times bits, with the intra mode decision's lambda in pixels (as loop restoration), in 8-bit samples
        double lambda = (double)qAc * qAc / 2048 / (1 << 2 * (p.BitDepth - 8)), least = double.MaxValue;
        int chosen = 1;
        for (int size = 1, log2 = 0; size <= most; size *= 2, log2++)
        {
            double cost = costs[log2] + lambda * (size * (p.Monochrome != 0 ? 6 : 12) + sets[Av1CdefSearchKernels.CodedAt] * log2);
            if (cost < least) (least, chosen) = (cost, size);
        }
        _chooseSet(new Index1D(units), mi, _unitErrors!.View, _sets.View, p, chosen);
        await _pacer.LaunchedAsync();
        var choices = sets.AsSpan(chosen - 1, chosen).ToArray().Select(set => Choice(damping, set >> 8, set & 255)).ToArray();
        return chosen == 1 ? choices[0] : choices[0] with { Others = choices[1..] };
    }

    /// <summary>The set of luma strength <paramref name="luma"/> and chroma strength <paramref name="chroma"/> of the ones that are tried.</summary>
    private static Av1CdefChoice Choice(int damping, int luma, int chroma)
        => new(damping, Primaries[luma >> 2], EverySecondary[luma & 3], Primaries[chroma >> 2], EverySecondary[chroma & 3]);

    /// <summary>The best set beside the first <paramref name="count"/> but <paramref name="without"/> becomes number <paramref name="place"/>.</summary>
    private async Task TakeAsync(int units, int size, int log2, int place, int count, int without)
    {
        _bestSet(new Index1D(units), _unitErrors!.View, _sets!.View, _best!.View, units, size, count, without);
        await _pacer.LaunchedAsync();
        _setTotals(new Index1D(Av1CdefSearchKernels.Candidates * Av1CdefSearchKernels.Candidates), _unitErrors.View, _best.View, _totals!.View, units);
        await _pacer.LaunchedAsync();
        _takeSet(new Index1D(1), _totals.View, _sets.View, _costs!.View, size, log2, place);
        await _pacer.LaunchedAsync();
    }

    private void DisposeSearch()
    {
        _unitErrors?.Dispose(); _best?.Dispose(); _sets?.Dispose(); _totals?.Dispose(); _costs?.Dispose();
    }
}

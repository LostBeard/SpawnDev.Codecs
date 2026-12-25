// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// The loop filter of the AV1 encoders, host side (pure coordinator): the decoder's deblocking kernel (Av1Deblock.DeblockKernel) over
// a frame's reconstruction, at the levels whose result is closest to the source. The errors are summed on the accelerator; the host
// reads them and picks.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Picks and applies a frame's loop filter levels (see the file header).</summary>
internal sealed class Av1LoopFilterGpu : IDisposable
{
    private const int Candidates = 5;
    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _deblock = null!;
    private Action<Index1D, ArrayView<int>, int, int, int, int> _filterLevels = null!;
    private readonly LaunchPacer _pacer;   // every candidate is seven launches over the whole picture
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _rowError = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, int, int> _errorSum = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, int, int, int>? _planeErrorSum;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _errors;   // per candidate the luma and the chroma error
    private MemoryBuffer1D<long, Stride1D.Dense>? _planeErrors;      // with rounds: per candidate that of Y, U and V
    private MemoryBuffer1D<int, Stride1D.Dense>? _trial, _rowErrors;

    /// <summary>
    /// How many times <see cref="PickAsync"/> looks closer around the best level: other ones for vertical than for horizontal edges and for U than for V, at first a quarter away, then an eighth.
    /// A round is six filtered pictures. 0: one level for luma and one for chroma, among the five.
    /// </summary>
    public int Rounds;

    private Av1LoopFilterGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _errors = accelerator.Allocate1D<long>(Candidates * 2);
    }

    /// <summary>One with its kernels loaded (started together: the browser builds their pipelines side by side).</summary>
    public static async Task<Av1LoopFilterGpu> CreateAsync(Accelerator accelerator)
    {
        var filter = new Av1LoopFilterGpu(accelerator);
        try
        {
            await KernelLoadBatch.TogetherAsync(accelerator,
                async () => filter._deblock = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Av1Deblock.DeblockKernel),
                async () => filter._filterLevels = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, int, int>(Av1InterEncodeKernels.FilterLevelsKernel),
                async () => filter._rowError = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.RowErrorKernel),
                async () => filter._errorSum = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, int, int>(Av1InterEncodeKernels.ErrorSumKernel));
            return filter;
        }
        catch { filter.Dispose(); throw; }
    }

    /// <summary>
    /// The luma and the chroma level (0: no filter) of none and four levels around libaom's guess from the quantizer whose result is
    /// closest to <paramref name="source"/> (Y, U, V, tightly packed). <paramref name="frame"/> (int samples in the layout of
    /// <paramref name="p"/>) is only read; <paramref name="mi"/>, <paramref name="meta"/>, <paramref name="tables"/>: as the decoder's kernel takes them.
    /// </summary>
    public async Task<Av1FilterLevels> PickAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> source,
        ArrayView1D<int, Stride1D.Dense> mi, ArrayView1D<int, Stride1D.Dense> meta, ArrayView1D<int, Stride1D.Dense> tables,
        Av1FrameSeqEncodeParams p, bool keyFrame, Av1FilterOptions? options = null)
    {
        int rows = p.Height + 2 * p.ChromaHeight;
        if (_trial == null || _trial.Length != frame.Length || _rowErrors!.Length != rows)
        {
            _trial?.Dispose(); _rowErrors?.Dispose();
            _trial = _acc.Allocate1D<int>(frame.Length);
            _rowErrors = _acc.Allocate1D<int>(rows);
        }
        // libaom av1_pick_filter_level, LPF_PICK_FROM_Q
        long q = Av1DequantTables.AcQuantQtx(p.BaseQIndex, 0, p.BitDepth);
        int wanted = p.BitDepth == 8 ? (int)(((keyFrame ? q * 17563 - 421574 : q * 6017 + 650707) + (1 << 17)) >> 18)
            : (int)(p.BitDepth == 10 ? (q * 20723 + 4060632 + (1 << 19)) >> 20 : (q * 20723 + 16242526 + (1 << 21)) >> 22) - (keyFrame ? 4 : 0);
        int guess = Math.Clamp(wanted, keyFrame ? 2 : 1, 63);
        var levels = keyFrame ? new[] { 0, guess / 2, guess, guess * 2, guess * 4 } : new[] { 0, guess, guess * 2, guess * 4, guess * 8 };
        for (int k = 0; k < Candidates; k++)
        {
            levels[k] = Math.Min(levels[k], 63);
            _trial.View.CopyFrom(frame);
            if (k > 0) await ApplyAsync(_trial.View, mi, meta, tables, p, Av1FilterLevels.Of(levels[k], levels[k], options));
            _rowError(new Index1D(rows), _trial.View, source, _rowErrors.View, p);
            await _pacer.LaunchedAsync();
            _errorSum(new Index1D(2), _rowErrors.View, _errors.View, k, p.Height);
            await _pacer.LaunchedAsync();
        }
        long[] errors = await _errors.CopyToHostAsync();
        int luma = 0, chroma = 0;
        for (int k = 1; k < Candidates; k++)
        {
            if (errors[k * 2] < errors[luma * 2]) luma = k;
            if (errors[k * 2 + 1] < errors[chroma * 2 + 1]) chroma = k;
        }
        if (luma == 0) return Av1FilterLevels.Of(0, 0, options);   // without a luma level the header has no chroma level
        var best = Av1FilterLevels.Of(levels[luma], levels[chroma], options);
        if (Rounds == 0) return best;
        long yError = errors[luma * 2], uError = long.MaxValue, vError = long.MaxValue;
        _planeErrorSum ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, int, int, int>(Av1InterEncodeKernels.PlaneErrorSumKernel);
        const int around = 6;
        _planeErrors ??= _acc.Allocate1D<long>(around * 3);
        for (int round = 0, part = 4; round < Rounds; round++, part *= 2)
        {
            int dy = Math.Max(1, (best.Vertical + best.Horizontal) / 2 / part), du = Math.Max(1, best.U / part), dv = Math.Max(1, best.V / part);
            // (luma's directions belong together, U and V are apart from them and from each other: one trial has a change of each. The first one of all has the chroma levels as they are)
            var moves = new (int V, int H, int C)[] { (0, dy, 0), (dy, 0, 1), (0, -dy, -1), (-dy, 0, 2), (dy, dy, -2), (-dy, -dy, 3) };
            var trials = moves.Select(m => best with
            {
                Vertical = Math.Clamp(best.Vertical + m.V, 0, 63), Horizontal = Math.Clamp(best.Horizontal + m.H, 0, 63),
                U = Math.Clamp(best.U + m.C * du, 0, 63), V = Math.Clamp(best.V + m.C * dv, 0, 63),
            }).ToArray();
            for (int k = 0; k < around; k++)
            {
                _trial!.View.CopyFrom(frame);
                await ApplyAsync(_trial.View, mi, meta, tables, p, trials[k]);
                _rowError(new Index1D(rows), _trial.View, source, _rowErrors!.View, p);
                await _pacer.LaunchedAsync();
                _planeErrorSum(new Index1D(3), _rowErrors.View, _planeErrors.View, k, p.Height, p.ChromaHeight);
                await _pacer.LaunchedAsync();
            }
            long[] found = await _planeErrors.CopyToHostAsync();
            var from = best;
            for (int k = 0; k < around; k++)
            {
                if (found[k * 3] < yError && !trials[k].IsOff) (yError, best) = (found[k * 3], best with { Vertical = trials[k].Vertical, Horizontal = trials[k].Horizontal });
                if (!trials[k].IsOff && found[k * 3 + 1] < uError) (uError, best) = (found[k * 3 + 1], best with { U = trials[k].U });
                if (!trials[k].IsOff && found[k * 3 + 2] < vError) (vError, best) = (found[k * 3 + 2], best with { V = trials[k].V });
            }
            if (best == from && dy == 1 && du == 1 && dv == 1) break;
        }
        return best;
    }

    /// <summary>The decoder's deblocking passes over <paramref name="frame"/>: every plane's vertical edges, then its horizontal ones.</summary>
    public async Task ApplyAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> mi, ArrayView1D<int, Stride1D.Dense> meta,
        ArrayView1D<int, Stride1D.Dense> tables, Av1FrameSeqEncodeParams p, Av1FilterLevels levels)
    {
        if (levels.IsOff) return;
        var (a, b, c, d) = levels.Packed();
        _filterLevels(new Index1D(16), meta, a, b, c, d);
        for (int plane = 0; plane < 3; plane++)
        {
            if (plane == 1 && levels.U == 0 || plane == 2 && levels.V == 0) continue;
            int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane);
            for (int dir = 0; dir < 2; dir++)
            {
                _deblock(new Index1D(((p.FrameMiCols + ssx) >> ssx) * ((p.FrameMiRows + ssy) >> ssy)), frame, meta, mi, tables, plane, dir);
                await _pacer.LaunchedAsync();
            }
        }
    }

    public void Dispose()
    {
        _trial?.Dispose(); _rowErrors?.Dispose(); _errors.Dispose(); _planeErrors?.Dispose();
    }
}

/// <summary>
/// A frame's CDEF parameters as its header codes them: one strength set for the whole frame, or with <paramref name="Others"/> (1, 3 or 7 more, of the same damping) one of 2, 4 or 8 for
/// each 64x64 unit. Secondary strengths are 0, 1, 2 or 4 (coded 3).
/// </summary>
internal readonly record struct Av1CdefChoice(int Damping, int YPri, int YSec, int UvPri, int UvSec, Av1CdefChoice[]? Others = null)
{
    /// <summary>Every strength set, in the order of their indices.</summary>
    public Av1CdefChoice[] Sets => Others == null ? new[] { this } : Others.Prepend(this with { Others = null }).ToArray();

    /// <summary>cdef_bits: those of a unit's index.</summary>
    public int Bits => System.Numerics.BitOperations.Log2((uint)Sets.Length);

    /// <summary>No strength filters anything.</summary>
    public bool IsOff => Sets.All(s => (s.YPri | s.YSec | s.UvPri | s.UvSec) == 0);

    /// <summary>libaom's damping for a quantizer: 3 + base_qindex / 64.</summary>
    public static int DampingFor(int baseQIndex) => 3 + (baseQIndex >> 6);

    /// <summary>No filtering, at the damping of <paramref name="baseQIndex"/>.</summary>
    public static Av1CdefChoice Off(int baseQIndex) => new(DampingFor(baseQIndex), 0, 0, 0, 0);
}

/// <summary>
/// CDEF of the AV1 encoders, host side (pure coordinator): the decoder's kernel (Av1Cdef.CdefKernel) over a deblocked
/// reconstruction, at the strengths whose result is closest to the source. Luma and chroma are chosen apart (the filter of one does
/// not change the other: the direction comes from the unfiltered luma), in two stages: the primary strength without a secondary
/// one, then the secondary strengths with the best primary. The errors are summed on the accelerator; the host reads them twice
/// and picks.
/// </summary>
internal sealed partial class Av1CdefGpu : IDisposable
{
    private static readonly int[] Primaries = { 0, 1, 2, 3, 5, 7, 10, 15 };
    private static readonly int[] Secondaries = { 1, 2, 4 };
    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _cdef = null!;
    private Action<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int> _units = null!;
    private readonly LaunchPacer _pacer;   // every candidate is a few launches over the whole picture
    private Action<Index1D, ArrayView<int>, int, int, int, int, int, int> _strengths = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _rowError = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, int, int> _errorSum = null!;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _errors;   // per candidate the luma and the chroma error
    private MemoryBuffer1D<int, Stride1D.Dense>? _trial, _src, _scratch, _rowErrors;

    private Av1CdefGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _errors = accelerator.Allocate1D<long>(Primaries.Length * 2);
    }

    /// <summary>One with its kernels loaded (started together: the browser builds their pipelines side by side).</summary>
    public static async Task<Av1CdefGpu> CreateAsync(Accelerator accelerator)
    {
        var cdef = new Av1CdefGpu(accelerator);
        try
        {
            await KernelLoadBatch.TogetherAsync(accelerator,
                async () => cdef._cdef = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Av1Cdef.CdefKernel),
                async () => cdef._units = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.CdefUnitsKernel),
                async () => cdef._strengths = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, int, int, int, int>(Av1InterEncodeKernels.CdefStrengthsKernel),
                async () => cdef._rowError = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.RowErrorKernel),
                async () => cdef._errorSum = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, int, int>(Av1InterEncodeKernels.ErrorSumKernel));
            return cdef;
        }
        catch { cdef.Dispose(); throw; }
    }

    private static int Blocks(Av1FrameSeqEncodeParams p) => ((p.FrameMiCols + 1) >> 1) * ((p.FrameMiRows + 1) >> 1);

    /// <summary>
    /// Marks each 64x64 unit of <paramref name="mi"/> with its strength index, as the decoder's parse leaves it. The skip flags must be
    /// final; <paramref name="keyFrame"/>: every block is first marked not skipped (key frame blocks code skip = 0).
    /// </summary>
    public void MarkUnits(ArrayView1D<int, Stride1D.Dense> mi, Av1FrameSeqEncodeParams p, bool keyFrame)
        => _units(new Index1D(((p.FrameMiCols + 15) >> 4) * ((p.FrameMiRows + 15) >> 4)), mi, p, keyFrame ? 1 : 0);

    private void EnsureBuffers(long frameLength, Av1FrameSeqEncodeParams p)
    {
        int rows = p.Height + 2 * p.ChromaHeight;
        if (_trial != null && _trial.Length == frameLength && _rowErrors!.Length == rows && _scratch!.Length == (long)Blocks(p) * 128) return;
        _trial?.Dispose(); _src?.Dispose(); _rowErrors?.Dispose(); _scratch?.Dispose();
        _trial = _acc.Allocate1D<int>(frameLength);
        _src = _acc.Allocate1D<int>(frameLength);
        _rowErrors = _acc.Allocate1D<int>(rows);
        _scratch = _acc.Allocate1D<int>((long)Blocks(p) * 128);
    }

    /// <summary>
    /// The strengths whose result is closest to <paramref name="source"/> (Y, U, V, tightly packed); <see cref="MarkUnits"/> first.
    /// <paramref name="frame"/> (int samples in the layout of <paramref name="p"/>) is only read.
    /// </summary>
    public async Task<Av1CdefChoice> PickAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> source,
        ArrayView1D<int, Stride1D.Dense> mi, ArrayView1D<int, Stride1D.Dense> meta, Av1FrameSeqEncodeParams p)
    {
        EnsureBuffers(frame.Length, p);
        int damping = Av1CdefChoice.DampingFor(p.BaseQIndex);
        // stage 1: primary strengths alone (candidate 0: no filter)
        for (int k = 0; k < Primaries.Length; k++)
            await TrialAsync(frame, source, mi, meta, p, new Av1CdefChoice(damping, Primaries[k], 0, Primaries[k], 0), k);
        long[] first = await _errors.CopyToHostAsync();
        int yBest = 0, uvBest = 0;
        for (int k = 1; k < Primaries.Length; k++)
        {
            if (first[k * 2] < first[yBest * 2]) yBest = k;
            if (first[k * 2 + 1] < first[uvBest * 2 + 1]) uvBest = k;
        }
        int yPri = Primaries[yBest], uvPri = Primaries[uvBest];
        // stage 2: the secondary strengths with those primaries
        for (int k = 0; k < Secondaries.Length; k++)
            await TrialAsync(frame, source, mi, meta, p, new Av1CdefChoice(damping, yPri, Secondaries[k], uvPri, Secondaries[k]), k);
        long[] second = await _errors.CopyToHostAsync();
        long yErr = first[yBest * 2], uvErr = first[uvBest * 2 + 1];
        int ySec = 0, uvSec = 0;
        for (int k = 0; k < Secondaries.Length; k++)
        {
            if (second[k * 2] < yErr) { yErr = second[k * 2]; ySec = Secondaries[k]; }
            if (second[k * 2 + 1] < uvErr) { uvErr = second[k * 2 + 1]; uvSec = Secondaries[k]; }
        }
        return new Av1CdefChoice(damping, yPri, ySec, uvPri, uvSec);
    }

    /// <summary>One candidate's filtered frame (in the trial buffer) and its errors, to slot <paramref name="slot"/>.</summary>
    private async Task TrialAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> source, ArrayView1D<int, Stride1D.Dense> mi,
        ArrayView1D<int, Stride1D.Dense> meta, Av1FrameSeqEncodeParams p, Av1CdefChoice c, int slot)
    {
        await FilterTrialAsync(frame, mi, meta, p, c);
        _rowError(new Index1D((int)_rowErrors!.Length), _trial!.View, source, _rowErrors.View, p);
        await _pacer.LaunchedAsync();
        _errorSum(new Index1D(2), _rowErrors.View, _errors.View, slot, p.Height);
        await _pacer.LaunchedAsync();
    }

    /// <summary>The frame as one strength set, at index 0, filters it: to the trial buffer.</summary>
    private async Task FilterTrialAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> mi, ArrayView1D<int, Stride1D.Dense> meta, Av1FrameSeqEncodeParams p, Av1CdefChoice c)
    {
        _trial!.View.CopyFrom(frame);
        SetStrengths(meta, c);
        _cdef(new Index1D(Blocks(p)), _trial.View, frame, meta, mi, _scratch!.View);
        await _pacer.LaunchedAsync();
    }

    private void SetStrengths(ArrayView1D<int, Stride1D.Dense> meta, Av1CdefChoice c)
    {
        var sets = c.Sets;
        for (int s = 0; s < sets.Length; s++) _strengths(new Index1D(1), meta, s, c.Damping, sets[s].YPri, sets[s].YSec, sets[s].UvPri, sets[s].UvSec);
    }

    /// <summary>CDEF over <paramref name="frame"/> at <paramref name="c"/> (from a copy of it); <see cref="MarkUnits"/> first.</summary>
    public async Task ApplyAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> mi, ArrayView1D<int, Stride1D.Dense> meta,
        Av1FrameSeqEncodeParams p, Av1CdefChoice c)
    {
        if (c.IsOff) return;
        EnsureBuffers(frame.Length, p);
        _src!.View.CopyFrom(frame);
        SetStrengths(meta, c);
        _cdef(new Index1D(Blocks(p)), frame, _src.View, meta, mi, _scratch!.View);
        await _pacer.LaunchedAsync();
    }

    public void Dispose()
    {
        _trial?.Dispose(); _src?.Dispose(); _scratch?.Dispose(); _rowErrors?.Dispose(); _errors.Dispose();
        DisposeSearch();
    }
}

/// <summary>
/// The loop filter and CDEF of a key frame: its reconstruction (bytes) as samples, a mode info grid of its blocks (all intra, not
/// skipped, the largest transforms), <see cref="Av1LoopFilterGpu"/>, <see cref="Av1CdefGpu"/>, and the filtered samples back into the
/// reconstruction.
/// </summary>
internal sealed class Av1KeyFrameFilterGpu : IDisposable
{
    private readonly Accelerator _acc;
    private Av1LoopFilterGpu _filter = null!;
    private Av1CdefGpu? _cdef;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _toSamples = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>> _toBytes = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _modeInfo = null!;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;
    private (int, int) _size;
    private MemoryBuffer1D<int, Stride1D.Dense>? _frame, _mi, _meta, _source;

    private Av1KeyFrameFilterGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        _tables = accelerator.Allocate1D(Av1TableData.Data);
    }

    /// <summary>One with its kernels loaded (started together: the browser builds their pipelines side by side).</summary>
    public static async Task<Av1KeyFrameFilterGpu> CreateAsync(Accelerator accelerator)
    {
        var filter = new Av1KeyFrameFilterGpu(accelerator);
        try
        {
            await KernelLoadBatch.TogetherAsync(accelerator,
                async () => filter._filter = await Av1LoopFilterGpu.CreateAsync(accelerator),
                async () => filter._toSamples = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(Av1InterEncodeKernels.ToSamplesKernel),
                async () => filter._toBytes = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>>(Av1InterEncodeKernels.ToBytesKernel),
                async () => filter._modeInfo = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ModeInfoKernel));
            return filter;
        }
        catch { filter.Dispose(); throw; }
    }

    /// <summary>
    /// Filters <paramref name="recon"/> in place: the loop filter when <paramref name="deblock"/>, then CDEF when <paramref name="cdef"/>.
    /// Returns what its header must signal: the loop filter levels (0, 0: not filtered) and CDEF's parameters (null: CDEF off).
    /// </summary>
    public async Task<((int Luma, int Chroma) Levels, Av1CdefChoice? Cdef)> RunAsync(ArrayView1D<byte, Stride1D.Dense> recon,
        ArrayView1D<byte, Stride1D.Dense> sourceBytes, Av1FrameSeqEncodeParams p, bool deblock, bool cdef)
    {
        int sourceLength = p.Width * p.Height + 2 * p.ChromaWidth * p.ChromaHeight;
        if (_size != (p.Width, p.Height))
        {
            DisposeFrameBuffers();
            _frame = _acc.Allocate1D<int>(recon.Length);
            _source = _acc.Allocate1D<int>(sourceLength);
            _mi = _acc.Allocate1D<int>((long)p.FrameMiCols * p.FrameMiRows * Av1Mi.Stride);
            _meta = _acc.Allocate1D(Av1InterEncodeKernels.BuildConstants(p).AsSpan(Av1InterEncodeKernels.MetaAt, Av1FrameMeta.Size).ToArray());
            var intra = new int[Av1InterEncodeKernels.Cols16(p) * ((p.FrameMiRows + 3) >> 2)];
            Array.Fill(intra, Av1InterEncodeKernels.IntraBlock);
            using var blocks = _acc.Allocate1D(intra);
            using var units = _acc.Allocate1D<int>(1);   // no position is split
            _modeInfo(new Index1D(p.FrameMiCols * p.FrameMiRows), _mi.View, blocks.View, units.View, p);
            await _acc.SynchronizeAsync();   // before the blocks' buffer goes
            _size = (p.Width, p.Height);
        }
        _toSamples(new Index1D(checked((int)recon.Length)), recon, _frame!.View);
        _toSamples(new Index1D(sourceLength), sourceBytes, _source!.View);
        var source = _source.View;
        var filter = deblock ? await _filter.PickAsync(_frame.View, source, _mi!.View, _meta!.View, _tables.View, p, keyFrame: true) : default;
        await _filter.ApplyAsync(_frame.View, _mi!.View, _meta!.View, _tables.View, p, filter);
        (int Luma, int Chroma) levels = (filter.Vertical, filter.U);
        Av1CdefChoice? strengths = null;
        if (cdef)
        {
            _cdef ??= await Av1CdefGpu.CreateAsync(_acc);
            _cdef.MarkUnits(_mi.View, p, keyFrame: true);
            strengths = await _cdef.PickAsync(_frame.View, source, _mi.View, _meta.View, p);
            await _cdef.ApplyAsync(_frame.View, _mi.View, _meta.View, p, strengths.Value);
        }
        if (levels.Luma != 0 || strengths is { YPri: > 0 } or { YSec: > 0 } or { UvPri: > 0 } or { UvSec: > 0 })
            _toBytes(new Index1D(checked((int)recon.Length)), _frame.View, recon);
        return (levels, strengths);
    }

    private void DisposeFrameBuffers()
    {
        _frame?.Dispose(); _mi?.Dispose(); _meta?.Dispose(); _source?.Dispose();
        _frame = _mi = _meta = _source = null;
        _size = default;
    }

    public void Dispose()
    {
        DisposeFrameBuffers();
        _filter?.Dispose(); _cdef?.Dispose(); _tables.Dispose();
    }
}

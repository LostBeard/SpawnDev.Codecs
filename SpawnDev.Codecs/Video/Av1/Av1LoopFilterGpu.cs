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
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _deblock;
    private readonly Action<Index1D, ArrayView<int>, int, int> _filterLevels;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, Av1FrameSeqEncodeParams> _rowError;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<long>, int, int> _errorSum;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _errors;   // per candidate the luma and the chroma error
    private MemoryBuffer1D<int, Stride1D.Dense>? _trial, _rowErrors;

    public Av1LoopFilterGpu(Accelerator accelerator)
    {
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _acc = accelerator;
        _deblock = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Av1Deblock.DeblockKernel);
        _filterLevels = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int>(Av1InterEncodeKernels.FilterLevelsKernel);
        _rowError = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.RowErrorKernel);
        _errorSum = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>, int, int>(Av1InterEncodeKernels.ErrorSumKernel);
        _errors = accelerator.Allocate1D<long>(Candidates * 2);
    }

    /// <summary>
    /// The luma and the chroma level (0: no filter) of none and four levels around libaom's guess from the quantizer whose result is
    /// closest to <paramref name="source"/> (Y, U, V, tightly packed). <paramref name="frame"/> (int samples in the layout of
    /// <paramref name="p"/>) is only read; <paramref name="mi"/>, <paramref name="meta"/>, <paramref name="tables"/>: as the decoder's kernel takes them.
    /// </summary>
    public async Task<(int Luma, int Chroma)> PickAsync(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<byte, Stride1D.Dense> source,
        ArrayView1D<int, Stride1D.Dense> mi, ArrayView1D<int, Stride1D.Dense> meta, ArrayView1D<int, Stride1D.Dense> tables,
        Av1FrameSeqEncodeParams p, bool keyFrame)
    {
        int rows = p.Height + 2 * p.ChromaHeight;
        if (_trial == null || _trial.Length != frame.Length || _rowErrors!.Length != rows)
        {
            _trial?.Dispose(); _rowErrors?.Dispose();
            _trial = _acc.Allocate1D<int>(frame.Length);
            _rowErrors = _acc.Allocate1D<int>(rows);
        }
        // libaom av1_pick_filter_level, LPF_PICK_FROM_Q, 8 bits
        long q = Av1DequantTables.AcLookup8[p.BaseQIndex];
        int guess = Math.Clamp((int)(((keyFrame ? q * 17563 - 421574 : q * 6017 + 650707) + (1 << 17)) >> 18), keyFrame ? 2 : 1, 63);
        var levels = keyFrame ? new[] { 0, guess / 2, guess, guess * 2, guess * 4 } : new[] { 0, guess, guess * 2, guess * 4, guess * 8 };
        for (int k = 0; k < Candidates; k++)
        {
            levels[k] = Math.Min(levels[k], 63);
            _trial.View.CopyFrom(frame);
            if (k > 0) Apply(_trial.View, mi, meta, tables, p, levels[k], levels[k]);
            _rowError(new Index1D(rows), _trial.View, source, _rowErrors.View, p);
            _errorSum(new Index1D(2), _rowErrors.View, _errors.View, k, p.Height);
        }
        long[] errors = await _errors.CopyToHostAsync();
        int luma = 0, chroma = 0;
        for (int k = 1; k < Candidates; k++)
        {
            if (errors[k * 2] < errors[luma * 2]) luma = k;
            if (errors[k * 2 + 1] < errors[chroma * 2 + 1]) chroma = k;
        }
        return luma == 0 ? (0, 0) : (levels[luma], levels[chroma]);   // without a luma level the header has no chroma level
    }

    /// <summary>The decoder's deblocking passes over <paramref name="frame"/>: every plane's vertical edges, then its horizontal ones.</summary>
    public void Apply(ArrayView1D<int, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> mi, ArrayView1D<int, Stride1D.Dense> meta,
        ArrayView1D<int, Stride1D.Dense> tables, Av1FrameSeqEncodeParams p, int luma, int chroma)
    {
        if (luma == 0) return;
        _filterLevels(new Index1D(4), meta, luma, chroma);
        for (int plane = 0; plane < (chroma > 0 ? 3 : 1); plane++)
            for (int dir = 0; dir < 2; dir++)
                _deblock(new Index1D(plane == 0 ? p.FrameMiCols * p.FrameMiRows : ((p.FrameMiCols + 1) >> 1) * ((p.FrameMiRows + 1) >> 1)),
                    frame, meta, mi, tables, plane, dir);
    }

    public void Dispose()
    {
        _trial?.Dispose(); _rowErrors?.Dispose(); _errors.Dispose();
    }
}

/// <summary>
/// The loop filter of a key frame: its reconstruction (bytes) as samples, a mode info grid of its blocks (all intra, not skipped, the
/// largest transforms), <see cref="Av1LoopFilterGpu"/>, and the filtered samples back into the reconstruction.
/// </summary>
internal sealed class Av1KeyFrameFilterGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Av1LoopFilterGpu _filter;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>> _toSamples;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<byte>> _toBytes;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _modeInfo;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;
    private (int, int) _size;
    private MemoryBuffer1D<int, Stride1D.Dense>? _frame, _mi, _meta;

    public Av1KeyFrameFilterGpu(Accelerator accelerator)
    {
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _acc = accelerator;
        _filter = new Av1LoopFilterGpu(accelerator);
        _toSamples = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(Av1InterEncodeKernels.ToSamplesKernel);
        _toBytes = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>>(Av1InterEncodeKernels.ToBytesKernel);
        _modeInfo = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ModeInfoKernel);
        _tables = accelerator.Allocate1D(Av1TableData.Data);
    }

    /// <summary>Filters <paramref name="recon"/> in place; returns the levels its header must signal (0, 0: not filtered).</summary>
    public async Task<(int Luma, int Chroma)> RunAsync(ArrayView1D<byte, Stride1D.Dense> recon, ArrayView1D<byte, Stride1D.Dense> source, Av1FrameSeqEncodeParams p)
    {
        if (_size != (p.Width, p.Height))
        {
            DisposeFrameBuffers();
            _frame = _acc.Allocate1D<int>(recon.Length);
            _mi = _acc.Allocate1D<int>((long)p.FrameMiCols * p.FrameMiRows * Av1Mi.Stride);
            _meta = _acc.Allocate1D(Av1InterEncodeKernels.BuildConstants(p).AsSpan(Av1InterEncodeKernels.MetaAt, Av1FrameMeta.Size).ToArray());
            var intra = new int[Av1InterEncodeKernels.Cols16(p) * ((p.FrameMiRows + 3) >> 2)];
            Array.Fill(intra, Av1InterEncodeKernels.IntraBlock);
            using var blocks = _acc.Allocate1D(intra);
            _modeInfo(new Index1D(p.FrameMiCols * p.FrameMiRows), _mi.View, blocks.View, p);
            await _acc.SynchronizeAsync();   // before the blocks' buffer goes
            _size = (p.Width, p.Height);
        }
        _toSamples(new Index1D(checked((int)recon.Length)), recon, _frame!.View);
        var levels = await _filter.PickAsync(_frame.View, source, _mi!.View, _meta!.View, _tables.View, p, keyFrame: true);
        if (levels.Luma == 0) return levels;
        _filter.Apply(_frame.View, _mi.View, _meta.View, _tables.View, p, levels.Luma, levels.Chroma);
        _toBytes(new Index1D(checked((int)recon.Length)), _frame.View, recon);
        return levels;
    }

    private void DisposeFrameBuffers()
    {
        _frame?.Dispose(); _mi?.Dispose(); _meta?.Dispose();
        _frame = _mi = _meta = null;
        _size = default;
    }

    public void Dispose()
    {
        DisposeFrameBuffers();
        _filter.Dispose(); _tables.Dispose();
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Exact-colour discovery on the accelerator, shared by the palette encoders (GIF, indexed BMP): decides whether
// an image has at most N distinct opaque colours and, if so, produces the palette (sorted ascending by
// 0xRRGGBB, so the result does not depend on thread scheduling).
//
//   1. ScanAlpha  (1 thread per pixel)  flags whether any pixel is transparent (alpha < threshold).
//   2. SetLimit   (1 thread)            limit = maxColors - (transparent ? 1 : 0)  (one index is reserved).
//   3. Insert     (1 thread per pixel)  lock-free open-addressing hash set of 24-bit colours (CAS insert,
//                                       gives up as soon as more than `limit` distinct colours exist).
//   4. Finish     (1 thread)            counts the set (1024 slots), writes Exact / PaletteCount;
//                 (1 thread per slot)   when exact, every colour goes to its rank (number of smaller colours):
//                                       the sorted palette, without a serial sort.
//
// The set has 1024 slots, so it never fills while it holds at most 256 colours; the insert loop is bounded.
// Colours are accumulated across several Insert calls (multi-frame global palette) until the next Reset.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images;

/// <summary>Slots of the exact-palette state block.</summary>
internal static class ExactPaletteState
{
    public const int Size = 8;
    /// <summary>Distinct opaque colours inserted so far (stops growing once above the limit).</summary>
    public const int Distinct = 0;
    /// <summary>1 when an insert could not find a free slot.</summary>
    public const int Overflow = 1;
    /// <summary>1 when the image has at most <see cref="Limit"/> opaque colours (palette in <c>Palette</c>).</summary>
    public const int Exact = 2;
    /// <summary>Entries in the palette when <see cref="Exact"/> is 1.</summary>
    public const int PaletteCount = 3;
    /// <summary>1 when any pixel has alpha below the threshold.</summary>
    public const int HasTransparent = 4;
    /// <summary>Largest number of opaque colours the palette may hold.</summary>
    public const int Limit = 5;
}

internal sealed class ExactPaletteBuilder : IDisposable
{
    public const int TableSlots = 1024;
    public const int MaxPalette = 256;

    private readonly Accelerator _accelerator;
    // Loaded lazily by EnsureKernelsAsync (awaited loads; the constructor compiles nothing).
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int> _scanAlpha = null!;
    private Action<Index1D, ArrayView<int>, int> _setLimit = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _setLimitFrom = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _insert = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _finishCount = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _finishRank = null!;
    private Task? _kernelsLoad;

    private readonly MemoryBuffer1D<int, Stride1D.Dense> _table;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _palette;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _state;

    public ExactPaletteBuilder(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _table = accelerator.Allocate1D<int>(TableSlots);
        _palette = accelerator.Allocate1D<int>(MaxPalette);
        _state = accelerator.Allocate1D<int>(ExactPaletteState.Size);
    }

    /// <summary>Load the kernels once (awaited loads: each compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _scanAlpha = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int>(ScanAlphaKernel),
            async () => _setLimit = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(SetLimitKernel),
            async () => _setLimitFrom = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(SetLimitFromKernel),
            async () => _insert = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(InsertKernel),
            async () => _finishCount = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(FinishCountKernel),
            async () => _finishRank = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(FinishRankKernel));
    }

    /// <summary>Sorted palette (0xRRGGBB per entry); valid when <c>State[Exact] == 1</c>.</summary>
    public ArrayView1D<int, Stride1D.Dense> Palette => _palette.View;

    /// <summary>The state block (see <see cref="ExactPaletteState"/>).</summary>
    public ArrayView1D<int, Stride1D.Dense> State => _state.View;

    /// <summary>Forget everything (empty set, no transparency seen).</summary>
    public void Reset()
    {
        _table.View.MemSetToZero();
        _state.View.MemSetToZero();
    }

    /// <summary>Record whether any of <paramref name="pixelCount"/> RGBA pixels has alpha &lt; <paramref name="alphaThreshold"/>.</summary>
    public void ScanAlpha(ArrayView<byte> rgba, int pixelCount, int alphaThreshold)
    {
        if (pixelCount > 0) _scanAlpha(pixelCount, rgba, _state.View, alphaThreshold);
    }

    /// <summary>Fix the colour limit: <paramref name="maxColors"/> minus one reserved index when a transparent pixel was seen.</summary>
    public void SetLimit(int maxColors)
    {
        _setLimit(1, _state.View, maxColors);
    }

    /// <summary>
    /// Like <see cref="SetLimit"/>, but the reserved transparent index is decided by a flag that lives on the
    /// accelerator (<paramref name="flags"/>[<paramref name="flagIndex"/>] != 0), e.g. "some frame of the animation
    /// has a transparent pixel". Lets a per-frame builder follow an animation-wide decision without a host readback.
    /// </summary>
    public void SetLimitFrom(ArrayView<int> flags, int flagIndex, int maxColors)
    {
        _setLimitFrom(1, _state.View, flags, flagIndex, maxColors);
    }

    /// <summary>Pixels per insert launch (one launch over a whole large picture was 17 ms on CUDA: hash probes contend).</summary>
    public const int InsertPixelsPerLaunch = 1 << 16;

    /// <summary>Add the opaque colours of <paramref name="pixelCount"/> RGBA pixels (alpha &gt;= threshold) to the set.</summary>
    public void Insert(ArrayView<byte> rgba, int pixelCount, int alphaThreshold)
    {
        for (int first = 0; first < pixelCount; first += InsertPixelsPerLaunch)
            _insert(Math.Min(InsertPixelsPerLaunch, pixelCount - first), rgba, _table.View, _state.View, alphaThreshold, first);
    }

    /// <summary>Produce the sorted palette and the Exact / PaletteCount verdict.</summary>
    public void Finish()
    {
        _finishCount(1, _table.View, _state.View);
        _finishRank(TableSlots, _table.View, _palette.View, _state.View);
    }

    private static void ScanAlphaKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> state, int threshold)
    {
        int a = rgba[index.X * 4 + 3];
        if (a < threshold) state[ExactPaletteState.HasTransparent] = 1;
    }

    private static void SetLimitKernel(Index1D _, ArrayView<int> state, int maxColors)
    {
        state[ExactPaletteState.Limit] = maxColors - state[ExactPaletteState.HasTransparent];
    }

    private static void SetLimitFromKernel(Index1D _, ArrayView<int> state, ArrayView<int> flags, int flagIndex, int maxColors)
    {
        int reserved = 0;
        if (flags[flagIndex] != 0) reserved = 1;
        state[ExactPaletteState.Limit] = maxColors - reserved;
    }

    private static void InsertKernel(
        Index1D index, ArrayView<byte> rgba, ArrayView<int> table, ArrayView<int> state, int threshold, int first)
    {
        int p = (first + index.X) * 4;
        int a = rgba[p + 3];
        int limit = state[ExactPaletteState.Limit];
        bool opaque = a >= threshold;
        bool room = state[ExactPaletteState.Distinct] <= limit;
        bool wanted = opaque & room;
        if (wanted)
        {
            // Bit 24 is a marker so the key is never 0 (0 = empty slot).
            int key = 0x1000000 | (rgba[p] << 16) | (rgba[p + 1] << 8) | rgba[p + 2];
            int slot = (int)(((uint)key * 2654435761u) >> 22);
            int step = 0;
            bool done = false;
            // Loop condition as a bool local built with non-short-circuit operators (WebGPU hangs on `a && b`).
            bool go = (!done) & (step < TableSlots);
            while (go)
            {
                int seen = Atomic.CompareExchange(ref table[slot], 0, key);
                if (seen == 0)
                {
                    Atomic.Add(ref state[ExactPaletteState.Distinct], 1);
                    done = true;
                }
                else if (seen == key)
                {
                    done = true;
                }
                else
                {
                    slot = (slot + 1) & (TableSlots - 1);
                    step++;
                    // Once over the limit the verdict is "not exact"; stop probing.
                    if (state[ExactPaletteState.Distinct] > limit) done = true;
                }
                go = (!done) & (step < TableSlots);
            }
            if (!done) state[ExactPaletteState.Overflow] = 1;
        }
    }

    private static void FinishCountKernel(Index1D _, ArrayView<int> table, ArrayView<int> state)
    {
        int limit = state[ExactPaletteState.Limit];
        int n = 0;
        for (int s = 0; s < TableSlots; s++)
        {
            if (table[s] != 0) n++;
        }
        bool exact = (state[ExactPaletteState.Overflow] == 0) & (n <= limit) & (n <= MaxPalette);
        state[ExactPaletteState.Exact] = exact ? 1 : 0;
        state[ExactPaletteState.PaletteCount] = exact ? n : 0;
    }

    /// <summary>
    /// Slot <c>index</c>: when the set is exact, its colour goes to palette[number of smaller colours] (the colours are
    /// distinct): the palette sorted ascending, whatever the thread schedule. Nothing is written when it is not exact.
    /// </summary>
    private static void FinishRankKernel(Index1D index, ArrayView<int> table, ArrayView<int> palette, ArrayView<int> state)
    {
        int k = table[index.X];
        bool live = (state[ExactPaletteState.Exact] != 0) & (k != 0);
        if (live)
        {
            int rank = 0;
            for (int s = 0; s < TableSlots; s++)
            {
                int o = table[s];
                // Bit 24 marks every key, so comparing keys compares colours; 0 (empty) is below every key.
                bool smaller = (o != 0) & (o < k);
                if (smaller) rank++;
            }
            palette[rank] = k & 0xFFFFFF;
        }
    }

    public void Dispose()
    {
        _table.Dispose();
        _palette.Dispose();
        _state.Dispose();
    }
}

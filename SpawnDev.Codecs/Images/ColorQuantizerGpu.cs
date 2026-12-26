// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Reduces pictures to a palette on the accelerator (PNG, GIF, BMP): finds up to 256 colours, alpha included, with the least
// squared error, and maps the pixels to them, with ordered dithering or Floyd-Steinberg error diffusion if wanted.
//
//   Points   A pixel is (r, g, b, a) with the colours multiplied by alpha. Its error is half the sum of the squared differences
//            seen over black and over white: the plain squared distance for opaque pixels. Pixels are gathered in bins (64 x 64
//            x 64 for opaque ones, 32 x 32 x 32 x 32 for the others); every occupied bin is a point, the mean of its pixels in
//            sixteenths, with a weight (about 2^18 for all points together).
//   Entries  Free, Solid (opaque: the only ones an opaque pixel may take; the first one always stays) or Clear (transparent
//            black, never moved): opaque pixels stay opaque and transparent ones transparent.
//   Search   k-means. It starts with one entry of each needed kind and doubles them: every entry with an error is split along the
//            axis of its largest variance. Then rounds in which up to 32 entries that are worth least move to where the error is
//            largest, and at last four rounds over the pixels themselves (an even sample of at most about 2^18).
//
//   Count    (1 thread per pixel)   bins: pixels, and the sums of the bits a bin's number does not have
//   Lanes, Shift, LanePoints, LaneStarts, Points   the occupied bins, packed (1 thread per 256 bins, 1 thread for the sums)
//   NearestPoint / NearestPixel (1 thread per point / sampled pixel)   the entry it takes, added up for that entry
//   Update, Rank, Move          (1 thread per entry)   the means; who is dear and who is cheap; splits and moves
//   Keys, First, Place, Premultiply (1 thread per entry)   the palette: 0xAARRGGBB, ascending, each colour once
//   Remap / Diffuse             (1 thread per pixel / per row of a wave)   the picture in the palette's colours
//
// Everything is computed in integers of 32 bits, and the few floats that are compared are exact, so every backend gives the same
// palette: that of scripts/images/color_quantizer.py. No launch is serial over the picture; a palette of 256 colours takes about
// 110 launches, most of them with one thread per entry.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images;

/// <summary>How a picture is drawn with a palette that does not have all its colours.</summary>
public enum PaletteDither
{
    /// <summary>Every pixel takes the nearest colour.</summary>
    None = 0,
    /// <summary>An 8x8 pattern, as strong as the palette's colours are apart: even areas get a regular texture, and equal areas of an animation look equal in every frame.</summary>
    Ordered = 1,
    /// <summary>Floyd and Steinberg's error diffusion (weights 7, 3, 5 and 1): what a pixel lacks goes to its neighbours. The finest look, and the largest files.</summary>
    FloydSteinberg = 2,
}

/// <summary>A palette (0xAARRGGBB, ascending as unsigned numbers) and how far ordered dithering goes with it, in sixteenths of a level.</summary>
internal sealed record ReducedPalette(int[] Colours, int Strength)
{
    /// <summary>The first opaque entry: the opaque ones are the last.</summary>
    public int FirstOpaque
    {
        get
        {
            int k = 0;
            while (k < Colours.Length && (uint)Colours[k] >> 24 != 255) k++;
            return k;
        }
    }
}

internal sealed class ColorQuantizerGpu : IDisposable
{
    public const int MaxColours = 256;

    private const int Unused = 0, Free = 1, Solid = 2, Clear = 3;                 // kinds of entries
    private const int SolidSlots = 1 << 18, FreeSlots = 1 << 20, SlotInts = 5;    // bins: pixels, sums of the low bits of r, g, b, a
    private const int LaneSlots = 256;
    private const int SplitRounds = 2, MoveRounds = 9, RestRounds = 3, PixelMoveRounds = 2, PixelRounds = 2, Moves = 32;
    private const int Far = 1 << 30;

    // the state
    private const int SeenClear = 0, SeenSolid = 1, SeenFree = 2, Population = 3, WeightShift = 4, PointCount = 5, StateInts = 8;
    // an entry's sums: weight, r, g, b, a, squared deviations of the four, what the points would lose without the entry, points without another one
    private const int SumWeight = 0, SumR = 1, SumDev = 5, SumLoss = 9, SumLonely = 10, SumInts = 11;
    // what Update, Rank and Keys know of an entry
    private const int Axis = 0, Spread = 1, Gain = 2, Loss = 3, Dear = 4, Cheap = 5, ByLoss = 6, Weight = 7, Error = 8, Key = 9, IsUsed = 10, IsFirst = 11, InfoInts = 12;
    // the result: the number of colours, then 256 each of colours, weights, errors
    private const int ResultInts = 1 + 3 * MaxColours;

    /// <summary>The weight of all points together, the pixels that are counted, those of the last rounds, the threads of a launch: at most (tests lower them).</summary>
    internal (int Weight, int Counted, int Sample, int Launch) Limits = (1 << 18, 1 << 25, 1 << 18, 1 << 22);

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly StageBuffer<int> _bins, _lanes, _points, _errors;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _state, _entries, _sums, _info, _result, _premultiplied;
    private ReducedPalette? _palette;

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int> _count = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _lanePopulation = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _shift = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _lanePoints = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _laneStarts = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _pack = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _nearestPoint = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int> _nearestPixel = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _update = null!;
    private Action<Index1D, ArrayView<int>, int> _rank = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int> _move = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _keys = null!;
    private Action<Index1D, ArrayView<int>> _first = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _place = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _premultiply = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int> _remap = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int> _diffuse = null!;
    private Task? _kernelsLoad, _remapLoad;

    public ColorQuantizerGpu(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _bins = new StageBuffer<int>(accelerator);
        _lanes = new StageBuffer<int>(accelerator);
        _points = new StageBuffer<int>(accelerator);
        _errors = new StageBuffer<int>(accelerator);
        _state = accelerator.Allocate1D<int>(StateInts);
        _entries = accelerator.Allocate1D<int>(MaxColours * 2);
        _sums = accelerator.Allocate1D<int>(MaxColours * SumInts);
        _info = accelerator.Allocate1D<int>(MaxColours * InfoInts);
        _result = accelerator.Allocate1D<int>(ResultInts);
        _premultiplied = accelerator.Allocate1D<int>(MaxColours);
    }

    /// <summary>The palette that <see cref="FindPaletteAsync"/> found: the number of colours, then the colours (0xAARRGGBB, ascending).</summary>
    public ArrayView1D<int, Stride1D.Dense> Result => _result.View;

    /// <summary>Loads the search's kernels once, together, and with <paramref name="remap"/> those that draw the pictures with the palette.</summary>
    public async Task EnsureKernelsAsync(bool remap)
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadSearchAsync);
        await _kernelsLoad;
        if (!remap) return;
        if (_remapLoad == null || _remapLoad.IsFaulted || _remapLoad.IsCanceled) _remapLoad = KernelLoadBatch.RunAsync(_accelerator, LoadRemapAsync);
        await _remapLoad;
    }

    private async Task LoadSearchAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _count = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int>(CountKernel),
            async () => _lanePopulation = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(LanePopulationKernel),
            async () => _shift = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(ShiftKernel),
            async () => _lanePoints = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(LanePointsKernel),
            async () => _laneStarts = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(LaneStartsKernel),
            async () => _pack = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(PackPointsKernel),
            async () => _nearestPoint = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(NearestPointKernel),
            async () => _nearestPixel = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(NearestPixelKernel),
            async () => _update = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(UpdateKernel),
            async () => _rank = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(RankKernel),
            async () => _move = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(MoveKernel),
            async () => _keys = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(KeysKernel),
            async () => _first = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(FirstKernel),
            async () => _place = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(PlaceKernel));
    }

    private async Task LoadRemapAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _premultiply = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(PremultiplyKernel),
            async () => _remap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int>(RemapKernel),
            async () => _diffuse = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int>(DiffuseKernel));
    }

    /// <summary>
    /// One palette of at most <paramref name="colours"/> colours for all pictures. It also stays on the accelerator (<see cref="Result"/>) for
    /// <see cref="RemapAsync"/>, until the next call.
    /// </summary>
    /// <param name="pictures">Views of the pictures and the pixel each begins at.</param>
    /// <param name="pixels">Pixels of each.</param>
    /// <param name="inBpp">Input bytes per pixel: 4, or 8 for 16-bit samples (which count as the nearest of 8 bits).</param>
    /// <param name="colours">1 to 256.</param>
    /// <param name="alphaThreshold">
    /// -1: the palette has alpha as the pictures do. Otherwise pixels with alpha below this are left out, and all others count as opaque.
    /// </param>
    public async Task<ReducedPalette> FindPaletteAsync(IReadOnlyList<(ArrayView1D<byte, Stride1D.Dense> View, int First)> pictures, int pixels, int inBpp, int colours, int alphaThreshold = -1)
    {
        if (colours < 1 || colours > MaxColours) throw new ArgumentOutOfRangeException(nameof(colours));
        await EnsureKernelsAsync(remap: false);

        // ---- bins ----
        int slots = alphaThreshold < 0 ? SolidSlots + FreeSlots : SolidSlots, lanes = slots / LaneSlots;
        var bins = _bins.Ensure((long)slots * SlotInts).SubView(0, (long)slots * SlotInts);
        var laneSums = _lanes.Ensure(lanes);
        bins.MemSetToZero();
        _state.View.MemSetToZero();
        _sums.View.MemSetToZero();
        _entries.View.MemSetToZero();
        long total = (long)pixels * pictures.Count;
        int countStep = (int)Math.Max(1, (total + Limits.Counted - 1) / Limits.Counted);
        foreach (var (view, first) in pictures)
            foreach (var (at, n) in Parts(pixels / countStep))
            {
                // (the first pixel of a part is that of its first step: PixelAt adds the hash of the number within the part)
                _count(n, view, bins, _state.View, first + at * countStep, countStep, inBpp, alphaThreshold);
                await _pacer.LaunchedAsync();
            }
        _lanePopulation(lanes, bins, laneSums);
        _shift(1, laneSums, _state.View, lanes, Limits.Weight);
        _lanePoints(lanes, bins, laneSums, _state.View);
        _laneStarts(1, laneSums, _state.View, lanes);
        await _accelerator.SynchronizeAsync();
        int[] state = await _state.View.CopyToHostAsync();
        int points = state[PointCount];
        if (points > 0)
        {
            var packed = _points.Ensure((long)points * 3);
            _pack(lanes, bins, laneSums, _state.View, packed);
        }

        // ---- the first entries ----
        var seeds = new List<int>();
        void Seed(int c, int a, int kind) { if (seeds.Count < 2 * colours) { seeds.Add(c | (c << 16)); seeds.Add(c | (a << 12) | (kind << 24)); } }
        if (state[SeenSolid] != 0) Seed(2040, 4080, Solid);
        if (state[SeenClear] != 0) Seed(0, 0, Clear);
        if (state[SeenFree] != 0) Seed(1020, 2040, Free);
        if (seeds.Count == 0) return _palette = new ReducedPalette([], 0);
        int[] start = seeds.ToArray();
        _entries.View.SubView(0, start.Length).CopyFromCPU(ref start[0], start.Length);
        int bound = start.Length / 2;

        // ---- the search ----
        if (points > 0)
        {
            while (bound < colours)
            {
                for (int r = 0; r < SplitRounds; r++)
                {
                    await AddPointsAsync(points, bound);
                    await UpdateAsync(bound, colours, split: r == SplitRounds - 1, moves: 0);
                }
                bound += Math.Min(bound, colours - bound);
            }
            int moves = Math.Min(Moves, bound / 4);
            for (int r = 0; r < MoveRounds + RestRounds; r++)
            {
                await AddPointsAsync(points, bound);
                await UpdateAsync(bound, colours, split: false, moves: r < MoveRounds ? moves : 0);
            }
            // the pixels themselves: as many as there are, or about Limits.Sample of those that count
            long counting = (long)state[Population] * countStep;
            int step = (int)Math.Max(1, (counting + Limits.Sample - 1) / Limits.Sample);
            for (int r = 0; r < PixelMoveRounds + PixelRounds; r++)
            {
                foreach (var (view, first) in pictures)
                    foreach (var (at, n) in Parts(pixels / step))
                    {
                        _nearestPixel(n, view, _entries.View, _sums.View, first + at * step, step, inBpp, alphaThreshold, bound);
                        await _pacer.LaunchedAsync();
                    }
                await UpdateAsync(bound, colours, split: false, moves: r < PixelMoveRounds ? moves : 0);
            }
        }

        // ---- the palette ----
        _keys(MaxColours, _entries.View, _info.View, bound);
        _first(MaxColours, _info.View);
        _place(MaxColours, _info.View, _result.View, bound);
        await _accelerator.SynchronizeAsync();
        int[] result = await _result.View.CopyToHostAsync();
        // colours a step S apart have the variance S * S / 12, and dithering by up to S / 2 fills the gap: the root of 3 variances
        long weight = 0, error = 0;
        for (int k = 0; k < bound; k++)
        {
            weight += result[1 + MaxColours + k];
            error += (long)result[1 + MaxColours + k] * result[1 + 2 * MaxColours + k];
        }
        int strength = points > 0 && weight > 0 ? Root(16 * error / weight) : 0;
        return _palette = new ReducedPalette(result.AsSpan(1, result[0]).ToArray(), strength);
    }

    /// <summary>The launches for <paramref name="count"/> threads.</summary>
    private IEnumerable<(int At, int Count)> Parts(int count)
    {
        for (int at = 0; at < count; at += Limits.Launch) yield return (at, Math.Min(Limits.Launch, count - at));
    }

    private static int Root(long v)
    {
        long r = (long)Math.Sqrt(v);
        while (r * r > v) r--;
        while ((r + 1) * (r + 1) <= v) r++;
        return (int)r;
    }

    private async ValueTask AddPointsAsync(int points, int bound)
    {
        _nearestPoint(points, _points.View, _entries.View, _sums.View, bound);
        await _pacer.LaunchedAsync();
    }

    private async ValueTask UpdateAsync(int bound, int colours, bool split, int moves)
    {
        _update(bound, _entries.View, _sums.View, _info.View, bound);
        await _pacer.LaunchedAsync();
        if (!split && moves == 0) return;
        _rank(bound, _info.View, bound);
        await _pacer.LaunchedAsync();
        _move(bound, _entries.View, _info.View, bound, colours, moves);
        await _pacer.LaunchedAsync();
    }

    /// <summary>
    /// A picture in the colours of the palette <see cref="FindPaletteAsync"/> found, as RGBA with 8 bits a sample. Opaque pixels take opaque colours only, and pixels of alpha 0
    /// take the transparent one, if the palette has them.
    /// </summary>
    /// <param name="source">The picture, from pixel <paramref name="first"/> on.</param>
    /// <param name="first">The pixel of <paramref name="source"/> the picture begins at.</param>
    /// <param name="width">Picture width.</param>
    /// <param name="height">Picture height.</param>
    /// <param name="inBpp">Input bytes per pixel, 4 or 8.</param>
    /// <param name="target">Receives <c>width * height * 4</c> bytes from <paramref name="targetFirst"/> on.</param>
    /// <param name="targetFirst">The pixel of <paramref name="target"/> to begin at.</param>
    /// <param name="dither">Dithering.</param>
    /// <param name="ignoreAlpha">Every pixel counts as opaque.</param>
    public async Task RemapAsync(ArrayView1D<byte, Stride1D.Dense> source, int first, int width, int height, int inBpp,
        ArrayView1D<byte, Stride1D.Dense> target, int targetFirst, PaletteDither dither, bool ignoreAlpha = false)
    {
        var palette = _palette ?? throw new InvalidOperationException("FindPaletteAsync has not been called.");
        if (palette.Colours.Length == 0) throw new InvalidOperationException("The palette has no colours.");
        await EnsureKernelsAsync(remap: true);
        _premultiply(MaxColours, _result.View, _premultiplied.View);
        int pixels = width * height, count = palette.Colours.Length, firstOpaque = palette.FirstOpaque;
        if (firstOpaque == count) firstOpaque = 0;     // no opaque colour: any will do
        int opaque = ignoreAlpha ? 1 : 0;
        if (dither != PaletteDither.FloydSteinberg)
        {
            int strength = dither == PaletteDither.Ordered ? palette.Strength : 0;
            foreach (var (at, n) in Parts(pixels))
            {
                _remap(n, source, target, _result.View, _premultiplied.View, at, first * inBpp, targetFirst * 4, inBpp | (opaque << 4), width, count | (firstOpaque << 16), strength);
                await _pacer.LaunchedAsync();
            }
            return;
        }
        // The pixels x + 2 y = wave depend only on earlier waves.
        var errors = _errors.EnsureQueued((long)pixels * 2);
        for (int wave = 0; wave < width + 2 * (height - 1); wave++)
        {
            int top = Math.Max(0, (wave - width + 2) >> 1), bottom = Math.Min(height - 1, wave >> 1);
            if (bottom < top) continue;
            _diffuse(bottom - top + 1, source, target, errors, _result.View, _premultiplied.View, first * inBpp, targetFirst * 4, inBpp | (opaque << 4), width, count | (firstOpaque << 16), wave, top);
            await _pacer.LaunchedAsync();
        }
    }

    // ------------------------------------------------------------------
    // Pixels and bins
    // ------------------------------------------------------------------

    /// <summary>The sample at <paramref name="at"/> with 8 bits (16-bit ones rounded to the nearest).</summary>
    private static int Sample(ArrayView<byte> rgba, int at, int k, int inBpp)
    {
        int v;
        if (inBpp == 8) v = ((rgba[at + 2 * k] | (rgba[at + 2 * k + 1] << 8)) * 255 + 32767) / 65535;
        else v = rgba[at + k];
        return v;
    }

    private static int Multiplied(int c, int a) => (c * a + 127) / 255;

    /// <summary>The number of the pixel that thread <paramref name="i"/> looks at when only one of <paramref name="step"/> is: evenly spread, but in no pattern.</summary>
    private static int PixelAt(int i, int step) => i * step + (int)((((uint)i * 2654435761u) >> 16) % (uint)step);

    /// <summary>The weight of a bin of <paramref name="count"/> pixels: rounded up as often as the fraction says, by a hash of the bin's number.</summary>
    private static int BinWeight(int count, int slot, int shift)
    {
        int dice = (int)((((uint)slot * 2654435761u) >> 1) >> (31 - shift));
        return (count + dice) >> shift;
    }

    private static void CountKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> bins, ArrayView<int> state, int first, int step, int inBpp, int threshold)
    {
        int at = (first + PixelAt(index.X, step)) * inBpp;
        int a = Sample(rgba, at, 3, inBpp);
        if (threshold >= 0) a = a < threshold ? -1 : 255;
        if (a > 0)
        {
            int r = Multiplied(Sample(rgba, at, 0, inBpp), a);
            int g = Multiplied(Sample(rgba, at, 1, inBpp), a);
            int b = Multiplied(Sample(rgba, at, 2, inBpp), a);
            int slot, low;
            if (a == 255)
            {
                state[SeenSolid] = 1;
                slot = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
                low = 3;
            }
            else
            {
                state[SeenFree] = 1;
                slot = SolidSlots + (((r >> 3) << 15) | ((g >> 3) << 10) | ((b >> 3) << 5) | (a >> 3));
                low = 7;
            }
            int s = slot * SlotInts;
            Atomic.Add(ref bins[s], 1);
            Atomic.Add(ref bins[s + 1], r & low);
            Atomic.Add(ref bins[s + 2], g & low);
            Atomic.Add(ref bins[s + 3], b & low);
            if (a != 255) Atomic.Add(ref bins[s + 4], a & low);
        }
        else if (a == 0)
        {
            state[SeenClear] = 1;
        }
    }

    private static void LanePopulationKernel(Index1D index, ArrayView<int> bins, ArrayView<int> lanes)
    {
        int sum = 0, at = index.X * LaneSlots * SlotInts;
        for (int j = 0; j < LaneSlots; j++) sum += bins[at + j * SlotInts];
        lanes[index.X] = sum;
    }

    /// <summary>One thread: how many pixels there are, and the shift that makes at most <paramref name="most"/> of them.</summary>
    private static void ShiftKernel(Index1D _, ArrayView<int> lanes, ArrayView<int> state, int count, int most)
    {
        int sum = 0;
        for (int j = 0; j < count; j++) sum += lanes[j];
        int shift = 0;
        for (int j = 0; j < 24; j++) shift += (sum >> shift) > most ? 1 : 0;
        state[Population] = sum;
        state[WeightShift] = shift;
    }

    private static void LanePointsKernel(Index1D index, ArrayView<int> bins, ArrayView<int> lanes, ArrayView<int> state)
    {
        int shift = state[WeightShift], count = 0, first = index.X * LaneSlots;
        for (int j = 0; j < LaneSlots; j++)
        {
            int pixels = bins[(first + j) * SlotInts];
            count += BinWeight(pixels, first + j, shift) > 0 ? 1 : 0;      // (an empty bin has no weight: the hash alone stays below 1)
        }
        lanes[index.X] = count;
    }

    /// <summary>One thread: where each lane's points begin.</summary>
    private static void LaneStartsKernel(Index1D _, ArrayView<int> lanes, ArrayView<int> state, int count)
    {
        int sum = 0;
        for (int j = 0; j < count; j++)
        {
            int n = lanes[j];
            lanes[j] = sum;
            sum += n;
        }
        state[PointCount] = sum;
    }

    /// <summary>The mean of <paramref name="count"/> values, in sixteenths, whose high bits are <paramref name="high"/> and whose low bits have the sum <paramref name="low"/>.</summary>
    private static int Mean(int high, int low, int count) => high * 16 + (int)(((uint)low * 16u + (uint)count / 2u) / (uint)count);

    /// <summary>A point is three numbers: r and g, b and a (12 bits each), the weight.</summary>
    private static void PackPointsKernel(Index1D index, ArrayView<int> bins, ArrayView<int> lanes, ArrayView<int> state, ArrayView<int> points)
    {
        int shift = state[WeightShift], at = lanes[index.X] * 3, first = index.X * LaneSlots;
        for (int j = 0; j < LaneSlots; j++)
        {
            int slot = first + j, s = slot * SlotInts;
            int pixels = bins[s];
            int weight = BinWeight(pixels, slot, shift);
            if (weight > 0)
            {
                int n = Math.Max(1, pixels);
                int r, g, b, a;
                if (slot < SolidSlots)
                {
                    r = Mean((slot >> 12) << 2, bins[s + 1], n);
                    g = Mean(((slot >> 6) & 63) << 2, bins[s + 2], n);
                    b = Mean((slot & 63) << 2, bins[s + 3], n);
                    a = 4080;
                }
                else
                {
                    int f = slot - SolidSlots;
                    r = Mean((f >> 15) << 3, bins[s + 1], n);
                    g = Mean(((f >> 10) & 31) << 3, bins[s + 2], n);
                    b = Mean(((f >> 5) & 31) << 3, bins[s + 3], n);
                    a = Mean((f & 31) << 3, bins[s + 4], n);
                }
                points[at] = r | (g << 16);
                points[at + 1] = b | (a << 12);
                points[at + 2] = weight;
                at += 3;
            }
        }
    }

    // ------------------------------------------------------------------
    // The search. An entry is two numbers: r and g; b, a (12 bits each, sixteenths) and its kind.
    // ------------------------------------------------------------------

    /// <summary>Deviations are added up capped, in 32ths while an entry can have nearly the whole weight (fewer than 16 entries).</summary>
    private static uint Part(uint weight, int value, int bound) =>
        bound < 16 ? (weight * ((uint)Math.Min(value, 65535) >> 3) + 2u) >> 2 : weight * (uint)Math.Min(value, 4095);

    private static void Take(ArrayView<int> entries, ArrayView<int> sums, int r, int g, int b, int a, int weight, int bound)
    {
        bool opaque = a == 4080;
        int least = Far, second = Far, near = 0;
        for (int j = 0; j < bound; j++)
        {
            int x = entries[2 * j], y = entries[2 * j + 1];
            int kind = y >> 24;
            int e = a - ((y >> 12) & 4095);
            int dr = r - (x & 4095), dg = g - (x >> 16), db = b - (y & 4095);
            int d = (dr * dr + (dr - e) * (dr - e) + dg * dg + (dg - e) * (dg - e) + db * db + (db - e) * (db - e)) >> 1;
            bool allowed = (kind != Unused) & (!opaque | (kind == Solid));
            d = allowed ? d : Far;
            bool nearer = d < least;
            second = nearer ? least : Math.Min(second, d);
            near = nearer ? j : near;
            least = nearer ? d : least;
        }
        int xn = entries[2 * near], yn = entries[2 * near + 1];
        int vr = r - (xn & 4095), vg = g - (xn >> 16), vb = b - (yn & 4095), va = a - ((yn >> 12) & 4095);
        uint w = (uint)weight;
        int s = near * SumInts;
        Atomic.Add(ref sums[s + SumWeight], weight);
        Atomic.Add(ref sums[s + SumR], (int)(w * (uint)r));
        Atomic.Add(ref sums[s + SumR + 1], (int)(w * (uint)g));
        Atomic.Add(ref sums[s + SumR + 2], (int)(w * (uint)b));
        Atomic.Add(ref sums[s + SumR + 3], (int)(w * (uint)a));
        Atomic.Add(ref sums[s + SumDev], (int)Part(w, (vr * vr) >> 8, bound));
        Atomic.Add(ref sums[s + SumDev + 1], (int)Part(w, (vg * vg) >> 8, bound));
        Atomic.Add(ref sums[s + SumDev + 2], (int)Part(w, (vb * vb) >> 8, bound));
        Atomic.Add(ref sums[s + SumDev + 3], (int)Part(w, (va * va) >> 8, bound));
        bool lonely = second >= Far;
        Atomic.Add(ref sums[s + SumLoss], lonely ? 0 : (int)Part(w, (second - least) >> 8, bound));
        Atomic.Add(ref sums[s + SumLonely], lonely ? 1 : 0);
    }

    private static void NearestPointKernel(Index1D index, ArrayView<int> points, ArrayView<int> entries, ArrayView<int> sums, int bound)
    {
        int at = index.X * 3;
        int x = points[at], y = points[at + 1];
        Take(entries, sums, x & 4095, x >> 16, y & 4095, y >> 12, points[at + 2], bound);
    }

    private static void NearestPixelKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> entries, ArrayView<int> sums, int first, int step, int inBpp, int threshold, int bound)
    {
        int at = (first + PixelAt(index.X, step)) * inBpp;
        int a = Sample(rgba, at, 3, inBpp);
        if (threshold >= 0) a = a < threshold ? 0 : 255;
        if (a > 0)
        {
            Take(entries, sums, Multiplied(Sample(rgba, at, 0, inBpp), a) * 16, Multiplied(Sample(rgba, at, 1, inBpp), a) * 16, Multiplied(Sample(rgba, at, 2, inBpp), a) * 16,
                a * 16, 1, bound);
        }
    }

    /// <summary>The largest whole number whose square is not above <paramref name="v"/> (below 2^26).</summary>
    private static int RootOf(int v)
    {
        int r = 0;
        for (int k = 12; k >= 0; k--)
        {
            int t = r + (1 << k);
            r = t * t <= v ? t : r;
        }
        return r;
    }

    /// <summary><paramref name="v"/> with its 12 highest bits only: a product of two such numbers is exact in a float.</summary>
    private static uint Top12(uint v)
    {
        int s = Math.Max(0, 20 - System.Numerics.BitOperations.LeadingZeroCount(v | 1u));
        return (v >> s) << s;
    }

    /// <summary>An entry's points are added up: it moves to their mean, and learns how far they spread and along which axis. Its sums are zero again afterwards.</summary>
    private static void UpdateKernel(Index1D index, ArrayView<int> entries, ArrayView<int> sums, ArrayView<int> info, int bound)
    {
        int j = index.X, s = j * SumInts, o = j * InfoInts;
        int x = entries[2 * j], y = entries[2 * j + 1];
        int kind = y >> 24;
        uint n = (uint)sums[s + SumWeight];
        uint some = Math.Max(n, 1u);
        bool moves = (n > 0) & ((kind == Free) | (kind == Solid));
        uint scale = bound < 16 ? 512u : 16u;
        int axis = 0, largest = -1, error = 0, nx = 0, ny = 0;
        for (int c = 0; c < 4; c++)
        {
            int old = c == 0 ? x & 4095 : c == 1 ? x >> 16 : c == 2 ? y & 4095 : (y >> 12) & 4095;
            int mean = moves ? (int)(((uint)sums[s + SumR + c] + some / 2u) / some) : old;
            if ((c == 3) & (kind == Solid)) mean = 4080;
            uint dev = (uint)sums[s + SumDev + c];
            int v = (int)(dev / some * scale + dev % some * scale / some) - (((mean - old) * (mean - old)) >> 4);
            v = moves ? Math.Max(v, 0) : 0;
            axis = v > largest ? c : axis;
            largest = Math.Max(largest, v);
            error += c < 3 ? v : 0;
            if (c < 2) nx |= mean << (16 * c);
            else ny |= mean << (12 * (c - 2));
        }
        entries[2 * j] = nx;
        entries[2 * j + 1] = ny | (kind << 24);
        float gain = (float)Top12(n) * (float)Top12((uint)largest);
        bool stays = (sums[s + SumLonely] != 0) | (kind == Clear) | ((j == 0) & (kind == Solid));
        info[o + Axis] = axis;
        info[o + Spread] = Math.Max(1, RootOf(largest << 4));
        info[o + Gain] = (int)Interop.FloatAsInt(gain);
        info[o + Loss] = stays ? -1 : sums[s + SumLoss];
        info[o + Weight] = (int)n;
        info[o + Error] = Math.Min(65535, error);
        for (int k = 0; k < SumInts; k++) sums[s + k] = 0;
    }

    /// <summary>How many entries have more error to gain, and how many are worth less (equal ones: those before it).</summary>
    private static void RankKernel(Index1D index, ArrayView<int> info, int bound)
    {
        int j = index.X, o = j * InfoInts;
        int gain = info[o + Gain];
        uint loss = (uint)info[o + Loss];
        int dear = 0, cheap = 0;
        for (int k = 0; k < bound; k++)
        {
            int g = info[k * InfoInts + Gain];
            uint l = (uint)info[k * InfoInts + Loss];
            bool before = k < j;
            dear += (g > gain) | ((g == gain) & before) ? 1 : 0;
            cheap += (l < loss) | ((l == loss) & before) ? 1 : 0;
        }
        info[o + Dear] = dear;
        info[o + Cheap] = cheap;
        info[cheap * InfoInts + ByLoss] = j;
    }

    /// <summary>
    /// The entries that gain most get a twin along their axis: without <paramref name="moves"/> a new one behind the others, as many as there is room for; else the i-th
    /// dearest gets the i-th cheapest, if that pays.
    /// </summary>
    private static void MoveKernel(Index1D index, ArrayView<int> entries, ArrayView<int> info, int bound, int colours, int moves)
    {
        int j = index.X, o = j * InfoInts;
        int dear = info[o + Dear], gain = info[o + Gain];
        int to = -1;
        if (moves == 0)
        {
            if ((dear < Math.Min(bound, colours - bound)) & (gain > 0)) to = bound + dear;
        }
        else if ((dear < moves) & (gain > 0) & (info[o + Cheap] >= moves))
        {
            int cheap = info[dear * InfoInts + ByLoss];
            int loss = info[cheap * InfoInts + Loss];
            int price = (int)Interop.FloatAsInt(8192f * (float)((uint)loss >> 8));      // (32 times the loss; positive floats compare as their bits do)
            if ((info[cheap * InfoInts + Dear] >= moves) & (loss != -1) & (gain > price)) to = cheap;
        }
        if (to >= 0)
        {
            int x = entries[2 * j], y = entries[2 * j + 1];
            int axis = info[o + Axis], spread = info[o + Spread], kind = y >> 24;
            if ((axis == 3) & (kind == Solid))
            {
                // opaque points have one alpha, so this is about others: an entry that is not opaque for them
                entries[2 * to] = x;
                entries[2 * to + 1] = (y & 4095) | (Math.Max(0, 4080 - 2 * spread) << 12) | (Free << 24);
            }
            else
            {
                int part = axis < 2 ? x : y;
                int shift = (axis & 1) * (axis < 2 ? 16 : 12);
                int v = (part >> shift) & 4095;
                int rest = part & ~(4095 << shift);
                int up = rest | (Math.Min(4080, v + spread) << shift), down = rest | (Math.Max(0, v - spread) << shift);
                entries[2 * to] = axis < 2 ? up : x;
                entries[2 * to + 1] = axis < 2 ? y : up;
                entries[2 * j] = axis < 2 ? down : x;
                entries[2 * j + 1] = axis < 2 ? y : down;
            }
        }
    }

    // ------------------------------------------------------------------
    // The palette
    // ------------------------------------------------------------------

    private static void KeysKernel(Index1D index, ArrayView<int> entries, ArrayView<int> info, int bound)
    {
        int j = index.X, o = j * InfoInts;
        int x = entries[2 * j], y = entries[2 * j + 1];
        int kind = j < bound ? y >> 24 : Unused;
        int a16 = (y >> 12) & 4095, key = 0;
        if (kind == Solid)
        {
            key = (255 << 24) | (Math.Min(255, ((x & 4095) + 8) >> 4) << 16) | (Math.Min(255, ((x >> 16) + 8) >> 4) << 8) | Math.Min(255, ((y & 4095) + 8) >> 4);
        }
        else
        {
            int a = Math.Min(254, (a16 + 8) >> 4);
            if (a > 0)
            {
                int d = Math.Max(1, a16);
                key = (a << 24) | (Math.Min(255, ((x & 4095) * 255 + d / 2) / d) << 16) | (Math.Min(255, ((x >> 16) * 255 + d / 2) / d) << 8) | Math.Min(255, ((y & 4095) * 255 + d / 2) / d);
            }
        }
        info[o + Key] = key;
        info[o + IsUsed] = kind != Unused ? 1 : 0;
    }

    private static void FirstKernel(Index1D index, ArrayView<int> info)
    {
        int j = index.X, o = j * InfoInts;
        int key = info[o + Key], same = 0;
        for (int k = 0; k < j; k++) same += (info[k * InfoInts + IsUsed] != 0) & (info[k * InfoInts + Key] == key) ? 1 : 0;
        info[o + IsFirst] = (info[o + IsUsed] != 0) & (same == 0) ? 1 : 0;
    }

    private static void PlaceKernel(Index1D index, ArrayView<int> info, ArrayView<int> result, int bound)
    {
        int j = index.X, o = j * InfoInts;
        uint key = (uint)info[o + Key];
        int rank = 0, count = 0;
        for (int k = 0; k < MaxColours; k++)
        {
            bool first = info[k * InfoInts + IsFirst] != 0;
            count += first ? 1 : 0;
            rank += first & ((uint)info[k * InfoInts + Key] < key) ? 1 : 0;
        }
        if (info[o + IsFirst] != 0) result[1 + rank] = (int)key;
        if (j == 0) result[0] = count;
        result[1 + MaxColours + j] = j < bound ? info[o + Weight] : 0;
        result[1 + 2 * MaxColours + j] = j < bound ? info[o + Error] : 0;
    }

    // ------------------------------------------------------------------
    // The pictures in the palette's colours
    // ------------------------------------------------------------------

    /// <summary>The palette with its colours multiplied by alpha (0xAARRGGBB).</summary>
    private static void PremultiplyKernel(Index1D index, ArrayView<int> result, ArrayView<int> multiplied)
    {
        int c = index.X < result[0] ? result[1 + index.X] : 0;
        int a = (c >> 24) & 255;
        multiplied[index.X] = (a << 24) | (Multiplied((c >> 16) & 255, a) << 16) | (Multiplied((c >> 8) & 255, a) << 8) | Multiplied(c & 255, a);
    }

    /// <summary>The nearest colour: opaque pixels look at the entries from <paramref name="firstOpaque"/> on. The first of equal ones.</summary>
    private static int Nearest(ArrayView<int> multiplied, int r, int g, int b, int a, int count, int firstOpaque)
    {
        int least = int.MaxValue, near = 0;
        for (int k = a == 255 ? firstOpaque : 0; k < count; k++)
        {
            int c = multiplied[k];
            int e = a - ((c >> 24) & 255);
            int dr = r - ((c >> 16) & 255), dg = g - ((c >> 8) & 255), db = b - (c & 255);
            int d = (dr * dr + (dr - e) * (dr - e) + dg * dg + (dg - e) * (dg - e) + db * db + (db - e) * (db - e)) >> 1;
            near = d < least ? k : near;
            least = Math.Min(least, d);
        }
        return near;
    }

    private static void Store(ArrayView<byte> target, int at, int colour)
    {
        target[at] = (byte)(colour >> 16);
        target[at + 1] = (byte)(colour >> 8);
        target[at + 2] = (byte)colour;
        target[at + 3] = (byte)(colour >> 24);
    }

    /// <summary>The value (0..63) of the 8x8 Bayer matrix at (x, y).</summary>
    private static int Bayer8(int x, int y)
    {
        int xy = x ^ y;
        return ((xy & 1) << 5) | ((y & 1) << 4) | ((xy & 2) << 2) | ((y & 2) << 1) | ((xy & 4) >> 1) | ((y & 4) >> 2);
    }

    /// <param name="index">The pixel, from <paramref name="from"/> on.</param>
    /// <param name="source">The picture.</param>
    /// <param name="target">Receives it.</param>
    /// <param name="result">The palette: the number of colours, then the colours.</param>
    /// <param name="multiplied">The palette, multiplied by alpha.</param>
    /// <param name="from">The launch's first pixel.</param>
    /// <param name="sourceAt">The picture's first byte.</param>
    /// <param name="targetAt">The first byte written.</param>
    /// <param name="input">Bytes per pixel, plus 16 if every pixel counts as opaque.</param>
    /// <param name="width">Picture width.</param>
    /// <param name="counts">The number of colours, and the first opaque one in the upper half.</param>
    /// <param name="strength">Ordered dithering: sixteenths of a level up and down.</param>
    private static void RemapKernel(Index1D index, ArrayView<byte> source, ArrayView<byte> target, ArrayView<int> result, ArrayView<int> multiplied,
        int from, int sourceAt, int targetAt, int input, int width, int counts, int strength)
    {
        int p = from + index.X;
        int inBpp = input & 15, at = sourceAt + p * inBpp;
        int a = (input & 16) != 0 ? 255 : Sample(source, at, 3, inBpp);
        // -63 .. 63 of 64 times the strength (in sixteenths) times alpha (255 counts as 256), rounded
        int t = ((2 * Bayer8(p % width, p / width) - 63) * strength * (a + (a >> 7)) + (1 << 17)) >> 18;
        int r = Math.Min(a, Math.Max(0, Multiplied(Sample(source, at, 0, inBpp), a) + t));
        int g = Math.Min(a, Math.Max(0, Multiplied(Sample(source, at, 1, inBpp), a) + t));
        int b = Math.Min(a, Math.Max(0, Multiplied(Sample(source, at, 2, inBpp), a) + t));
        int k = Nearest(multiplied, r, g, b, a, counts & 0xFFFF, counts >> 16);
        Store(target, targetAt + p * 4, result[1 + k]);
    }

    /// <summary>Error diffusion: row <c>top + index</c> of the wave, the pixel x = wave - 2 y. The errors of a pixel are two numbers: r and g, b and a (16 bits each).</summary>
    private static void DiffuseKernel(Index1D index, ArrayView<byte> source, ArrayView<byte> target, ArrayView<int> errors, ArrayView<int> result, ArrayView<int> multiplied,
        int sourceAt, int targetAt, int input, int width, int counts, int wave, int top)
    {
        int y = top + index.X, x = wave - 2 * y;
        int p = y * width + x;
        int inBpp = input & 15, at = sourceAt + p * inBpp;
        int a = (input & 16) != 0 ? 255 : Sample(source, at, 3, inBpp);
        int count = counts & 0xFFFF, firstOpaque = counts >> 16;
        int rg = 0, ba = 0, k;
        if (a == 0)
        {
            k = Nearest(multiplied, 0, 0, 0, 0, count, firstOpaque);
        }
        else
        {
            int sr = 8, sg = 8, sb = 8, sa = 8;
            for (int j = 0; j < 4; j++)
            {
                // to the left 7; above: to the right 3, straight 5, to the left 1
                int nx = x + (j == 1 ? 1 : j == 2 ? 0 : -1), ny = j == 0 ? y : y - 1;
                int weight = j == 0 ? 7 : j == 1 ? 3 : j == 2 ? 5 : 1;
                if ((nx >= 0) & (nx < width) & (ny >= 0))
                {
                    int e = errors[(ny * width + nx) * 2], f = errors[(ny * width + nx) * 2 + 1];
                    sr += weight * ((e << 16) >> 16);
                    sg += weight * (e >> 16);
                    sb += weight * ((f << 16) >> 16);
                    sa += weight * (f >> 16);
                }
            }
            int alpha = a == 255 ? 255 : Math.Min(254, Math.Max(0, a + (sa >> 4)));
            int r = Math.Min(alpha, Math.Max(0, Multiplied(Sample(source, at, 0, inBpp), a) + (sr >> 4)));
            int g = Math.Min(alpha, Math.Max(0, Multiplied(Sample(source, at, 1, inBpp), a) + (sg >> 4)));
            int b = Math.Min(alpha, Math.Max(0, Multiplied(Sample(source, at, 2, inBpp), a) + (sb >> 4)));
            k = Nearest(multiplied, r, g, b, alpha, count, firstOpaque);
            int c = multiplied[k];
            rg = ((r - ((c >> 16) & 255)) & 0xFFFF) | ((g - ((c >> 8) & 255)) << 16);
            ba = ((b - (c & 255)) & 0xFFFF) | ((alpha - ((c >> 24) & 255)) << 16);
        }
        errors[2 * p] = rg;
        errors[2 * p + 1] = ba;
        Store(target, targetAt + p * 4, result[1 + k]);
    }

    public void Dispose()
    {
        _bins.Dispose();
        _lanes.Dispose();
        _points.Dispose();
        _errors.Dispose();
        _state.Dispose();
        _entries.Dispose();
        _sums.Dispose();
        _info.Dispose();
        _result.Dispose();
        _premultiplied.Dispose();
    }
}

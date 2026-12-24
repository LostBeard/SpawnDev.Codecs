// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// How a PNG file stores its samples when that is not simply the input's layout: palettes, gray of 1, 2 or 4 bits, a
// transparent colour, 8 bits from 16 and the other way round. The kernels load with the first picture that needs them:
//
//   Scan        (1 thread per pixel)  what the pixels allow: opaque, gray, 16-bit samples that fit 8 bits, gray that fits
//                                     4, 2 or 1 bit, alpha that is only 0 or 1, the range of the transparent pixels' colours.
//   KeyUsed     (1 thread per pixel)  is the transparent pixels' one colour also an opaque pixel's?
//   Insert      (1 thread per pixel)  hash set of the 32-bit colours (compare and exchange; gives up above 256).
//   FinishCount (1 thread), FinishRank (1 thread per slot)   the number of colours; the palette, sorted.
//   PackSamples (1 thread per byte of the unfiltered scanlines)
//
// The palette is sorted by 0xAARRGGBB: the result does not depend on the threads' order, and the opaque colours come last, so
// that the tRNS chunk ends with the last colour that needs it.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Png;

/// <summary>The colour type and bit depth of a file, with its palette (0xAARRGGBB, ascending) or the colour that is transparent (0xRRGGBB of 8 bits, -1: none).</summary>
internal sealed record PngSampleType(int ColorType, int Depth, int[]? Palette = null, int Key = -1)
{
    public const int Gray = 0, Rgb = 2, Indexed = 3, GrayAlpha = 4, Rgba = 6;

    public int Channels => ColorType switch { Rgb => 3, GrayAlpha => 2, Rgba => 4, _ => 1 };
    public int BitsPerPixel => Channels * Depth;

    /// <summary>The fewest bits that number <paramref name="colours"/> palette entries.</summary>
    public static int DepthFor(int colours) => colours <= 2 ? 1 : colours <= 4 ? 2 : colours <= 16 ? 4 : 8;

    /// <summary>Palette entries that are not opaque: they come first.</summary>
    public int TransparentEntries => Palette is null ? 0 : Palette.Count(c => (uint)c >> 24 != 255);

    /// <summary>Bytes of the PLTE and tRNS chunks.</summary>
    public long ChunkBytes => Palette is not null
        ? 12 + 3 * Palette.Length + (TransparentEntries > 0 ? 12 + TransparentEntries : 0)
        : Key < 0 ? 0 : 12 + 2 * Channels;
}

/// <summary>Loads and launches the kernels for the sample types above.</summary>
internal sealed class PngSampleKernels : IDisposable
{
    /// <summary>What <see cref="Scan"/> finds out: each starts at 1 and is cleared by a pixel that says otherwise.</summary>
    public const int Opaque = 0, IsGray = 1, FitsEight = 2, FitsFour = 3, FitsTwo = 4, FitsOne = 5, AlphaIsBinary = 6, KeyIsFree = 7, Flags = 8;

    public const int MaxColours = 256;
    private const int TableSlots = 1024;   // slot TableSlots stands for the colour 0 (transparent black), which marks an empty slot elsewhere
    private const int Distinct = 0, Overflow = 1, Count = 2, StateInts = 4;
    private const int InsertPixelsPerLaunch = 1 << 16;

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _scan = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int, int> _keyUsed = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _insert = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _finishCount = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _finishRank = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _pack = null!;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _flags, _bounds, _table, _state, _palette;
    private Task? _kernelsLoad;

    public PngSampleKernels(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _flags = accelerator.Allocate1D<int>(Flags);
        _bounds = accelerator.Allocate1D<int>(2);
        _table = accelerator.Allocate1D<int>(TableSlots + 1);
        _state = accelerator.Allocate1D<int>(StateInts);
        _palette = accelerator.Allocate1D<int>(MaxColours);
        _palette.View.MemSetToZero();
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
        await KernelLoadBatch.TogetherAsync(a,
            async () => _scan = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(ScanKernel),
            async () => _keyUsed = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int, int>(KeyUsedKernel),
            async () => _insert = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(InsertKernel),
            async () => _finishCount = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(FinishCountKernel),
            async () => _finishRank = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(FinishRankKernel),
            async () => _pack = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(PackSamplesKernel));
    }

    /// <summary>
    /// Looks at every pixel of the pictures: the flags above, and the colour (0xRRGGBB) of the transparent pixels if they all have one and alpha is only 0 or 1,
    /// else -1. The colour is one no opaque pixel has when <see cref="KeyIsFree"/> is set.
    /// </summary>
    /// <param name="pictures">Views of the pictures and the pixel each begins at.</param>
    /// <param name="pixels">Pixels of each.</param>
    /// <param name="inBpp">Input bytes per pixel, 4 or 8.</param>
    public async Task<(int[] Flags, int Key)> ScanAsync(IReadOnlyList<(ArrayView1D<byte, Stride1D.Dense> View, int First)> pictures, int pixels, int inBpp)
    {
        var flags = new int[Flags];
        System.Array.Fill(flags, 1);
        _flags.View.CopyFromCPU(ref flags[0], flags.Length);
        var bounds = new[] { int.MaxValue, -1 };
        _bounds.View.CopyFromCPU(ref bounds[0], bounds.Length);
        foreach (var (view, first) in pictures)
        {
            _scan(pixels, view, _flags.View, _bounds.View, first, inBpp);
            await _pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();
        flags = await _flags.View.CopyToHostAsync();
        bounds = await _bounds.View.CopyToHostAsync();
        int key = flags[Opaque] == 0 && flags[AlphaIsBinary] != 0 && bounds[0] == bounds[1] ? bounds[0] : -1;
        if (key >= 0)
        {
            foreach (var (view, first) in pictures)
            {
                _keyUsed(pixels, view, _flags.View, first, inBpp, key);
                await _pacer.LaunchedAsync();
            }
            await _accelerator.SynchronizeAsync();
            flags = await _flags.View.CopyToHostAsync();
        }
        return (flags, key);
    }

    /// <summary>
    /// The colours of all pictures (16-bit samples rounded to 8), sorted by 0xAARRGGBB, or null if there are more than <see cref="MaxColours"/>. They stay on the
    /// accelerator for <see cref="Pack"/>.
    /// </summary>
    public async Task<int[]?> FindPaletteAsync(IReadOnlyList<(ArrayView1D<byte, Stride1D.Dense> View, int First)> pictures, int pixels, int inBpp)
    {
        _table.View.MemSetToZero();
        _state.View.MemSetToZero();
        bool looked = false;
        foreach (var (view, first) in pictures)
        {
            for (int at = 0; at < pixels; at += InsertPixelsPerLaunch)
            {
                _insert(Math.Min(InsertPixelsPerLaunch, pixels - at), view, _table.View, _state.View, first + at, inBpp);
                await _pacer.LaunchedAsync();
                if (looked) continue;
                // most pictures with too many colours show it at once
                looked = true;
                await _accelerator.SynchronizeAsync();
                if ((await _state.View.CopyToHostAsync())[Distinct] > MaxColours) return null;
            }
        }
        _finishCount(1, _table.View, _state.View);
        await _accelerator.SynchronizeAsync();
        int[] state = await _state.View.CopyToHostAsync();
        int count = state[Count];
        if (state[Overflow] != 0 || count > MaxColours) return null;
        _finishRank(TableSlots + 1, _table.View, _palette.View, _state.View);
        await _accelerator.SynchronizeAsync();
        return (await _palette.View.CopyToHostAsync()).AsSpan(0, count).ToArray();
    }

    /// <summary>The scanlines (filter byte 0 and the samples) of one pass of a picture: <paramref name="bytes"/> bytes, described by <paramref name="meta"/> (<see cref="PngEncMeta"/>).</summary>
    public void Pack(ArrayView<byte> rgba, ArrayView<byte> raw, ArrayView<int> meta, int bytes) => _pack(bytes, rgba, raw, meta, _palette.View);

    // ------------------------------------------------------------------

    /// <summary>Sample <paramref name="k"/> of the pixel at <paramref name="o"/> as 16 bits (8-bit samples times 257).</summary>
    private static uint Sixteen(ArrayView<byte> rgba, int o, int k, int inBpp)
    {
        uint v;
        if (inBpp == 8) v = (uint)(rgba[o + 2 * k] | (rgba[o + 2 * k + 1] << 8));
        else v = rgba[o + k] * 257u;
        return v;
    }

    /// <summary>A 16-bit sample as one of <paramref name="depth"/> bits: the nearest of its levels.</summary>
    private static uint Level(uint v, int depth) => (v * ((1u << depth) - 1u) + 32767u) / 65535u;

    /// <summary>The pixel at <paramref name="o"/> as 0xAARRGGBB.</summary>
    private static uint Colour(ArrayView<byte> rgba, int o, int inBpp) =>
        (Level(Sixteen(rgba, o, 3, inBpp), 8) << 24) | (Level(Sixteen(rgba, o, 0, inBpp), 8) << 16) |
        (Level(Sixteen(rgba, o, 1, inBpp), 8) << 8) | Level(Sixteen(rgba, o, 2, inBpp), 8);

    private static void ScanKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> flags, ArrayView<int> bounds, int first, int inBpp)
    {
        int o = (first + index.X) * inBpp;
        uint r = Sixteen(rgba, o, 0, inBpp);
        uint g = Sixteen(rgba, o, 1, inBpp);
        uint b = Sixteen(rgba, o, 2, inBpp);
        uint a = Sixteen(rgba, o, 3, inBpp);
        if (a != 65535u) flags[Opaque] = 0;
        if ((r != g) | (g != b)) flags[IsGray] = 0;
        bool eight = ((r >> 8) == (r & 255u)) & ((g >> 8) == (g & 255u)) & ((b >> 8) == (b & 255u)) & ((a >> 8) == (a & 255u));
        if (!eight) flags[FitsEight] = 0;
        // a gray level of n bits is a multiple of 65535 / (2^n - 1)
        if (r % 4369u != 0) flags[FitsFour] = 0;
        if (r % 21845u != 0) flags[FitsTwo] = 0;
        if (r % 65535u != 0) flags[FitsOne] = 0;
        if ((a != 0) & (a != 65535u)) flags[AlphaIsBinary] = 0;
        if (a == 0)
        {
            int colour = (int)(((r >> 8) << 16) | ((g >> 8) << 8) | (b >> 8));
            Atomic.Min(ref bounds[0], colour);
            Atomic.Max(ref bounds[1], colour);
        }
    }

    private static void KeyUsedKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> flags, int first, int inBpp, int key)
    {
        uint c = Colour(rgba, (first + index.X) * inBpp, inBpp);
        if (((c >> 24) != 0) & ((c & 0xFFFFFFu) == (uint)key)) flags[KeyIsFree] = 0;
    }

    private static void InsertKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> table, ArrayView<int> state, int first, int inBpp)
    {
        int key = (int)Colour(rgba, (first + index.X) * inBpp, inBpp);
        bool room = state[Distinct] <= MaxColours;
        if (room & (key == 0))
        {
            if (Atomic.CompareExchange(ref table[TableSlots], 0, 1) == 0) Atomic.Add(ref state[Distinct], 1);
        }
        else if (room)
        {
            int slot = (int)(((uint)key * 2654435761u) >> 22);
            int step = 0;
            bool done = false;
            bool go = true;
            while (go)
            {
                int seen = Atomic.CompareExchange(ref table[slot], 0, key);
                if (seen == 0)
                {
                    Atomic.Add(ref state[Distinct], 1);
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
                    // too many colours: nobody needs the rest
                    if (state[Distinct] > MaxColours) done = true;
                }
                go = (!done) & (step < TableSlots);
            }
            if (!done) state[Overflow] = 1;
        }
    }

    private static void FinishCountKernel(Index1D _, ArrayView<int> table, ArrayView<int> state)
    {
        int n = 0;
        for (int s = 0; s <= TableSlots; s++)
            if (table[s] != 0) n++;
        state[Count] = n;
    }

    /// <summary>Slot <c>index</c>'s colour to palette[number of smaller colours]: they are all different.</summary>
    private static void FinishRankKernel(Index1D index, ArrayView<int> table, ArrayView<int> palette, ArrayView<int> state)
    {
        int k = table[index.X];
        bool zero = index.X == TableSlots;
        if ((k != 0) & (state[Count] <= MaxColours))
        {
            if (zero)
            {
                palette[0] = 0;
            }
            else
            {
                int rank = table[TableSlots] != 0 ? 1 : 0;
                for (int s = 0; s < TableSlots; s++)
                {
                    int o = table[s];
                    if ((o != 0) & ((uint)o < (uint)k)) rank++;
                }
                palette[rank] = k;
            }
        }
    }

    /// <summary>Sample <paramref name="c"/> of pixel (<paramref name="x"/>, <paramref name="y"/>) of the pass, as it stands in the file.</summary>
    private static uint FileSample(ArrayView<byte> rgba, ArrayView<int> meta, ArrayView<int> palette, int x, int y, int c)
    {
        int inBpp = meta[PngEncMeta.InputBytesPerPixel];
        int colorType = meta[PngEncMeta.ColorType];
        int row = meta[PngEncMeta.PassY] + y * meta[PngEncMeta.PassDy];
        int column = meta[PngEncMeta.PassX] + x * meta[PngEncMeta.PassDx];
        int o = (meta[PngEncMeta.SourceFirst] + row * meta[PngEncMeta.SourceStride] + column) * inBpp;
        uint v;
        if (colorType == PngSampleType.Indexed)
        {
            uint colour = Colour(rgba, o, inBpp);
            int lo = 0;
            int hi = meta[PngEncMeta.PaletteCount] - 1;
            while (lo < hi)
            {
                int mid = (lo + hi) >> 1;
                if ((uint)palette[mid] < colour) lo = mid + 1;
                else hi = mid;
            }
            v = (uint)lo;
        }
        else
        {
            int k = (colorType == PngSampleType.GrayAlpha) & (c == 1) ? 3 : c;
            v = Level(Sixteen(rgba, o, k, inBpp), meta[PngEncMeta.BitDepth]);
        }
        return v;
    }

    /// <summary>Thread per byte of the pass's scanlines: a filter byte (0), a byte of a sample, or the byte's 2, 4 or 8 samples.</summary>
    private static void PackSamplesKernel(Index1D index, ArrayView<byte> rgba, ArrayView<byte> raw, ArrayView<int> meta, ArrayView<int> palette)
    {
        int stride = meta[PngEncMeta.RowBytes] + 1;
        int depth = meta[PngEncMeta.BitDepth];
        int channels = meta[PngEncMeta.Channels];
        int y = index.X / stride;
        int at = index.X - y * stride - 1;
        uint value = 0;
        if (at >= 0)
        {
            if (depth >= 8)
            {
                int sampleBytes = depth >> 3;
                int sample = at / sampleBytes;
                int low = at - sample * sampleBytes;
                int x = sample / channels;
                value = FileSample(rgba, meta, palette, x, y, sample - x * channels);
                if ((depth == 16) & (low == 0)) value >>= 8;
            }
            else
            {
                int each = 8 / depth;
                int width = meta[PngEncMeta.Width];
                for (int k = 0; k < each; k++)
                {
                    int x = at * each + k;
                    value <<= depth;
                    if (x < width) value |= FileSample(rgba, meta, palette, x, y, 0);
                }
            }
        }
        raw[meta[PngEncMeta.RawStart] + index.X] = (byte)(value & 255u);
    }

    public void Dispose()
    {
        _flags.Dispose();
        _bounds.Dispose();
        _table.Dispose();
        _state.Dispose();
        _palette.Dispose();
    }
}

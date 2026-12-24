// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The samples of a PSD / PSB file, on the accelerator.
//
//   1. Run lengths: the file has a list with the length of every compressed row. Its prefix sums (in chunks of 256 rows) tell each row where it begins; then every row is
//      a thread of its own, in every channel at once. Rows that are not compressed are copied by the same kernel.
//   2. zlib: one thread for each stream, InflateGpu's bounded steps; then every row is a thread that also takes the differences back.
//   Either way a channel ends as rows of whole ints ("planes"): 8 bits in the file's order, 16 bits as two little-endian values an int, 32 bits as a float each.
//   3. One thread for each pixel turns the planes into RGBA.
//
// Whole ints, because a store of a byte is an atomic operation on WebGPU.

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;

namespace SpawnDev.Codecs.Images.Psd;

/// <summary>What the kernels have to know about one decode: ints, written by the host.</summary>
internal static class PsdJob
{
    public const int Width = 0, Height = 1, RowBytes = 2, RowInts = 3, Depth = 4;
    /// <summary>Bytes of a row's length in the lists of the run lengths.</summary>
    public const int LengthBytes = 5;
    public const int Mode = 6;
    /// <summary>The plane with the transparency; -1: none.</summary>
    public const int Alpha = 7;
    /// <summary>1: the colours lie on white.</summary>
    public const int Matted = 8;
    /// <summary>The transparent entry of the palette; -1: none.</summary>
    public const int Transparent = 9;
    /// <summary>1: 16 bits out.</summary>
    public const int Wide = 10;

    /// <summary>The planes to make, <see cref="PlaneInts"/> each.</summary>
    public const int Planes = 16;
    public const int PlaneInts = 8, MaxPlanes = 5;
    /// <summary><see cref="PsdCompression"/>; where its data begins and ends; its first row in the list of row starts; 1: its rows follow those of the channels before it.</summary>
    public const int Compression = 0, Data = 1, End = 2, FirstRow = 3, Chained = 4;

    /// <summary>Where the list of the row lengths of each channel is; -1: it has none.</summary>
    public const int Lists = Planes + PlaneInts * MaxPlanes;
    public const int MaxLists = 56;

    /// <summary>zlib streams: where each begins, its length, where its bytes go, how many they are.</summary>
    public const int Streams = Lists + MaxLists;
    public const int StreamInts = 4;

    /// <summary>The palette: red, green and blue of an entry in one int.</summary>
    public const int Palette = Streams + StreamInts * MaxPlanes;
    public const int Ints = Palette + 256;

    /// <summary>The status buffer: flags of rows that lie outside of their channel's data, then what each zlib stream gave.</summary>
    public const int StatusInts = 1 + MaxPlanes;
}

/// <summary>Kernels of <see cref="PsdDecoderGpu"/>.</summary>
internal sealed class PsdDecodeKernels
{
    private const int Chunk = 256;
    private const uint Most = 0x7fffffff;
    /// <summary>Bytes of rows one launch writes at most.</summary>
    private const int LaunchBytes = 1 << 25;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private Task? _rowsLoad, _zipLoad, _wholeLoad, _realLoad, _samplesLoad, _pickLoad;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int> _sums = null!;
    private Action<Index1D, ArrayView<int>, int> _prefix = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _starts = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _unpack = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _inflateInit = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _inflateStep = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int> _unzip = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>> _whole = null!, _real = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>> _samples = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _pick = null!;

    public PsdDecodeKernels(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
    }

    private Task LoadRowsAsync() => KernelLoadBatch.Once(ref _rowsLoad, _accelerator,
        async () => _sums = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int>(LengthSumsKernel),
        async () => _prefix = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(PrefixKernel),
        async () => _starts = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(RowStartsKernel),
        async () => _unpack = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(UnpackKernel));

    private Task LoadZipAsync() => KernelLoadBatch.Once(ref _zipLoad, _accelerator,
        async () => _inflateInit = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(InflateInitKernel),
        async () => _inflateStep = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(InflateStepKernel),
        async () => _unzip = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int>(UnzipKernel));

    private Task LoadWholeAsync() => KernelLoadBatch.Once(ref _wholeLoad, _accelerator,
        async () => _whole = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>>(WholeKernel));

    private Task LoadRealAsync() => KernelLoadBatch.Once(ref _realLoad, _accelerator,
        async () => _real = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>>(RealKernel));

    private Task LoadSamplesAsync() => KernelLoadBatch.Once(ref _samplesLoad, _accelerator,
        async () => _samples = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>>(SamplesKernel));

    private Task LoadPickAsync() => KernelLoadBatch.Once(ref _pickLoad, _accelerator,
        async () => _pick = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(PickKernel));

    /// <summary>Load every kernel, side by side.</summary>
    public Task WarmUpAsync() => KernelLoadBatch.TogetherAsync(_accelerator, LoadRowsAsync, LoadZipAsync, LoadWholeAsync, LoadRealAsync, LoadSamplesAsync, LoadPickAsync);

    // ------------------------------------------------------------------
    // Launches
    // ------------------------------------------------------------------

    /// <summary>The 16-bit words of a file at the positions in <paramref name="at"/>, in their place.</summary>
    public async Task PickAsync(ArrayView<byte> file, ArrayView<int> at)
    {
        await LoadPickAsync();
        _pick((int)at.Length, file, at);
    }

    /// <summary>Ints of the lists that <see cref="UnpackAsync"/> needs for <paramref name="rows"/> rows.</summary>
    public static (int Sums, int Starts) ListInts(int rows) => ((rows + Chunk - 1) / Chunk, rows + 1);

    /// <summary>The planes that are packed as run lengths or not at all. <paramref name="listed"/>: rows in the lists of row lengths (0: none is packed); <paramref name="rows"/>: of all planes.</summary>
    public async Task UnpackAsync(ArrayView<byte> file, ArrayView<int> job, ArrayView<int> sums, ArrayView<int> starts, ArrayView<int> planes, ArrayView<int> status, int listed, int rows, int rowBytes)
    {
        await LoadRowsAsync();
        if (listed > 0)
        {
            int chunks = (listed + Chunk - 1) / Chunk;
            _sums(chunks, file, job, sums, listed);
            await _pacer.LaunchedAsync();
            _prefix(1, sums, chunks);
            await _pacer.LaunchedAsync();
            _starts(chunks, file, job, sums, starts, listed);
            await _pacer.LaunchedAsync();
        }
        int band = Math.Max(1, LaunchBytes / rowBytes);
        for (int first = 0; first < rows; first += band)
        {
            _unpack(Math.Min(band, rows - first), file, job, starts, planes, status, first);
            await _pacer.LaunchedAsync();
        }
    }

    /// <summary>The planes that are zlib streams. <paramref name="steps"/>: <see cref="InflateGpu.MaxSteps"/> of the longest.</summary>
    public async Task UnzipAsync(ArrayView<byte> file, ArrayView<byte> bytes, ArrayView<int> job, ArrayView<int> scratch, ArrayView<int> planes, ArrayView<int> status, int streams, int steps, int rows, int rowBytes)
    {
        await LoadZipAsync();
        _inflateInit(streams, file, job, scratch);
        for (int i = 0; i < steps; i++)
        {
            _inflateStep(streams, file, bytes, scratch, status);
            await _pacer.LaunchedAsync();
        }
        int band = Math.Max(1, LaunchBytes / rowBytes);
        for (int first = 0; first < rows; first += band)
        {
            _unzip(Math.Min(band, rows - first), bytes, job, planes, first);
            await _pacer.LaunchedAsync();
        }
    }

    /// <summary>RGBA of the planes; <paramref name="real"/>: Lab or 32 bits.</summary>
    public async Task ConvertAsync(ArrayView<int> planes, ArrayView<int> job, ArrayView<byte> output, int pixels, bool real)
    {
        await (real ? LoadRealAsync() : LoadWholeAsync());
        (real ? _real : _whole)(pixels, planes, job, output);
        await _pacer.LaunchedAsync();
    }

    /// <summary>The samples of plane 0 as they are, without gaps.</summary>
    public async Task SamplesAsync(ArrayView<int> planes, ArrayView<int> job, ArrayView<byte> output, int pixels)
    {
        await LoadSamplesAsync();
        _samples(pixels, planes, job, output);
        await _pacer.LaunchedAsync();
    }

    // ------------------------------------------------------------------
    // Rows
    // ------------------------------------------------------------------

    private static void PickKernel(Index1D index, ArrayView<byte> file, ArrayView<int> at)
    {
        int p = at[index];
        at[index] = file[p] << 8 | file[p + 1];
    }

    /// <summary>The length of row <paramref name="row"/> in the file's lists.</summary>
    private static uint RowLength(ArrayView<byte> file, ArrayView<int> job, int row)
    {
        int height = job[PsdJob.Height];
        int channel = row / height;
        int list = job[PsdJob.Lists + channel];
        uint n = 0;
        if (list >= 0)
        {
            int size = job[PsdJob.LengthBytes];
            int p = list + (row - channel * height) * size;
            n = (uint)(file[p] << 8 | file[p + 1]);
            if (size == 4) n = n << 16 | (uint)(file[p + 2] << 8 | file[p + 3]);
        }
        return IntrinsicMath.Min(n, Most);
    }

    // (a sum that is larger than any file stays that large)
    private static uint Add(uint a, uint b) => IntrinsicMath.Min(a + b, Most);

    private static void LengthSumsKernel(Index1D chunk, ArrayView<byte> file, ArrayView<int> job, ArrayView<int> sums, int rows)
    {
        int from = chunk * Chunk;
        int count = IntrinsicMath.Min(Chunk, rows - from);
        uint sum = 0;
        for (int i = 0; i < count; i++) sum = Add(sum, RowLength(file, job, from + i));
        sums[chunk] = (int)sum;
    }

    private static void PrefixKernel(Index1D _, ArrayView<int> sums, int chunks)
    {
        uint sum = 0;
        for (int c = 0; c < chunks; c++)
        {
            uint own = (uint)sums[c];
            sums[c] = (int)sum;
            sum = Add(sum, own);
        }
    }

    private static void RowStartsKernel(Index1D chunk, ArrayView<byte> file, ArrayView<int> job, ArrayView<int> sums, ArrayView<int> starts, int rows)
    {
        int from = chunk * Chunk;
        int count = IntrinsicMath.Min(Chunk, rows - from);
        uint sum = (uint)sums[chunk];
        for (int i = 0; i < count; i++)
        {
            starts[from + i] = (int)sum;
            sum = Add(sum, RowLength(file, job, from + i));
        }
        if (from + count == rows) starts[rows] = (int)sum;
    }

    /// <summary>What turns the place of a byte in an int around: the samples are big endian in the file.</summary>
    private static int Swap(int depth) => depth == 32 ? 3 : depth == 16 ? 1 : 0;

    /// <summary>Row <paramref name="row"/> of the planes, unless it is in a zlib stream.</summary>
    private static void UnpackKernel(Index1D index, ArrayView<byte> file, ArrayView<int> job, ArrayView<int> starts, ArrayView<int> planes, ArrayView<int> status, int first)
    {
        int row = index + first;
        int height = job[PsdJob.Height], rowBytes = job[PsdJob.RowBytes], swap = Swap(job[PsdJob.Depth]);
        int plane = row / height, y = row - plane * height;
        int d = PsdJob.Planes + plane * PsdJob.PlaneInts;
        int compression = job[d + PsdJob.Compression], data = job[d + PsdJob.Data];
        int to = row * job[PsdJob.RowInts];
        if (compression == (int)PsdCompression.Raw)
            CopyRow(file, data + y * rowBytes, planes, to, rowBytes, swap, 0);
        else if (compression == (int)PsdCompression.Rle)
        {
            int list = job[d + PsdJob.FirstRow];
            uint origin = job[d + PsdJob.Chained] != 0 ? 0u : (uint)starts[list];
            uint begin = (uint)starts[list + y] - origin, end = (uint)starts[list + y + 1] - origin;
            if (end > (uint)(job[d + PsdJob.End] - data))
            {
                Atomic.Or(ref status[0], 1);
                begin = end = 0;
            }
            UnpackRow(file, data + (int)begin, data + (int)end, planes, to, rowBytes, swap);
        }
    }

    /// <summary>
    /// PackBits: n = 0..127 copies n + 1 bytes, 129..255 repeats the next one 257 - n times, 128 does nothing. What a row's instructions leave out is 0, what they have
    /// beyond its end is dropped.
    /// </summary>
    private static void UnpackRow(ArrayView<byte> file, int p, int end, ArrayView<int> planes, int to, int rowBytes, int swap)
    {
        int o = 0, left = 0, copy = 0;
        uint value = 0, word = 0;
        while (o < rowBytes)
        {
            if (left == 0)
            {
                if (p >= end)
                {
                    left = rowBytes - o;
                    copy = 0;
                    value = 0;
                }
                else
                {
                    int n = file[p];
                    p++;
                    if (n < 128)
                    {
                        left = n + 1;
                        copy = 1;
                    }
                    else if (n > 128)
                    {
                        left = 257 - n;
                        copy = 0;
                        value = 0;
                        if (p < end) value = file[p];
                        p++;
                    }
                }
            }
            else
            {
                uint b = value;
                if (copy != 0)
                {
                    b = 0;
                    if (p < end) b = file[p];
                    p++;
                }
                word |= b << (((o & 3) ^ swap) << 3);
                if ((o & 3) == 3)
                {
                    planes[to + (o >> 2)] = (int)word;
                    word = 0;
                }
                o++;
                left--;
            }
        }
        if ((rowBytes & 3) != 0) planes[to + (rowBytes >> 2)] = (int)word;
    }

    /// <summary>A row as it is, or (<paramref name="keep"/> = 255 instead of 0) every byte as the sum of all up to it.</summary>
    private static void CopyRow(ArrayView<byte> bytes, int p, ArrayView<int> planes, int to, int rowBytes, int swap, uint keep)
    {
        uint word = 0, sum = 0;
        for (int o = 0; o < rowBytes; o++)
        {
            sum = (sum & keep) + bytes[p + o] & 255u;
            word |= sum << (((o & 3) ^ swap) << 3);
            if ((o & 3) == 3)
            {
                planes[to + (o >> 2)] = (int)word;
                word = 0;
            }
        }
        if ((rowBytes & 3) != 0) planes[to + (rowBytes >> 2)] = (int)word;
    }

    // ------------------------------------------------------------------
    // zlib
    // ------------------------------------------------------------------

    private static void InflateInitKernel(Index1D stream, ArrayView<byte> file, ArrayView<int> job, ArrayView<int> scratch)
    {
        int s = PsdJob.Streams + stream * PsdJob.StreamInts;
        InflateGpu.InitZlib(file, job[s], job[s + 1], job[s + 2], job[s + 3], scratch, stream * InflateGpu.ScratchInts, true);
    }

    private static void InflateStepKernel(Index1D stream, ArrayView<byte> file, ArrayView<byte> bytes, ArrayView<int> scratch, ArrayView<int> status)
    {
        InflateGpu.Step(file, bytes, scratch, stream * InflateGpu.ScratchInts, InflateGpu.StepInputBytes, InflateGpu.StepOutputBytes);
        status[1 + stream] = InflateGpu.Result(scratch, stream * InflateGpu.ScratchInts);
    }

    /// <summary>Row <paramref name="first"/> + index of the planes, if it is in a zlib stream.</summary>
    private static void UnzipKernel(Index1D index, ArrayView<byte> bytes, ArrayView<int> job, ArrayView<int> planes, int first)
    {
        int row = index + first;
        int height = job[PsdJob.Height], rowBytes = job[PsdJob.RowBytes], depth = job[PsdJob.Depth];
        int plane = row / height;
        int d = PsdJob.Planes + plane * PsdJob.PlaneInts;
        int compression = job[d + PsdJob.Compression];
        int p = job[d + PsdJob.Data] + (row - plane * height) * rowBytes;
        int to = row * job[PsdJob.RowInts];
        if (compression == (int)PsdCompression.Zip | (compression == (int)PsdCompression.ZipPrediction & depth == 8))
            CopyRow(bytes, p, planes, to, rowBytes, Swap(depth), compression == (int)PsdCompression.Zip ? 0u : 255u);
        else if (compression == (int)PsdCompression.ZipPrediction)
        {
            if (depth == 16) SumWords(bytes, p, planes, to, rowBytes >> 1);
            else SumFloats(bytes, p, planes, to, rowBytes >> 2);
        }
    }

    /// <summary>16 bits: every sample is the sum of all up to it.</summary>
    private static void SumWords(ArrayView<byte> bytes, int p, ArrayView<int> planes, int to, int width)
    {
        uint word = 0, sum = 0;
        for (int x = 0; x < width; x++)
        {
            sum = sum + (uint)(bytes[p + 2 * x] << 8 | bytes[p + 2 * x + 1]) & 0xffffu;
            word |= sum << ((x & 1) << 4);
            if ((x & 1) == 1)
            {
                planes[to + (x >> 1)] = (int)word;
                word = 0;
            }
        }
        if ((width & 1) != 0) planes[to + (width >> 1)] = (int)word;
    }

    /// <summary>32 bits: the row is the first byte of every sample, then every second one ..., and each byte is the sum of all up to it.</summary>
    private static void SumFloats(ArrayView<byte> bytes, int p, ArrayView<int> planes, int to, int width)
    {
        // the sums up to where the second, third and fourth bytes begin
        uint a = 0, b = 0, c = 0;
        for (int x = 0; x < width; x++)
        {
            a += bytes[p + x];
            b += bytes[p + width + x];
            c += bytes[p + 2 * width + x];
        }
        uint s0 = 0, s1 = a, s2 = a + b, s3 = a + b + c;
        for (int x = 0; x < width; x++)
        {
            s0 += bytes[p + x];
            s1 += bytes[p + width + x];
            s2 += bytes[p + 2 * width + x];
            s3 += bytes[p + 3 * width + x];
            planes[to + x] = (int)((s0 & 255) << 24 | (s1 & 255) << 16 | (s2 & 255) << 8 | s3 & 255);
        }
    }

    // ------------------------------------------------------------------
    // Pixels
    // ------------------------------------------------------------------

    /// <summary>Sample <paramref name="x"/> of the row that begins at <paramref name="row"/>; 1 bit as 0 (black) or 1.</summary>
    private static uint Sample(ArrayView<int> planes, int row, int x, int depth)
    {
        int shift = depth == 8 ? 2 : depth == 16 ? 1 : depth == 32 ? 0 : 5;
        uint word = (uint)planes[row + (x >> shift)];
        uint v = word;
        if (depth == 8) v = word >> ((x & 3) << 3) & 255u;
        if (depth == 16) v = word >> ((x & 1) << 4) & 0xffffu;
        if (depth == 1) v = (word >> ((x & 24) + 7 - (x & 7)) & 1u) ^ 1u;
        return v;
    }

    /// <summary>n / d, rounded to the nearest value (halves up).</summary>
    private static uint Nearest(uint n, uint d)
    {
        uint q = n / d;
        return n - q * d >= d - d / 2 ? q + 1 : q;
    }

    private static void Store(ArrayView<byte> output, int pixel, int wide, uint r, uint g, uint b, uint a)
    {
        if (wide == 0)
        {
            int o = pixel * 4;
            output[o] = (byte)r;
            output[o + 1] = (byte)g;
            output[o + 2] = (byte)b;
            output[o + 3] = (byte)a;
        }
        else
        {
            int o = pixel * 8;
            output[o] = (byte)r;
            output[o + 1] = (byte)(r >> 8);
            output[o + 2] = (byte)g;
            output[o + 3] = (byte)(g >> 8);
            output[o + 4] = (byte)b;
            output[o + 5] = (byte)(b >> 8);
            output[o + 6] = (byte)a;
            output[o + 7] = (byte)(a >> 8);
        }
    }

    /// <summary>A gray, RGB or CMYK value (max 1, 255 or 65535) as 0 to <paramref name="o"/>; <paramref name="black"/> is a CMYK picture's, else max.</summary>
    private static uint Colour(uint v, uint black, uint max, uint o, int cmyk)
    {
        uint n = v * o, d = max;
        if (cmyk != 0)
        {
            // stored inverted: 0 is full ink. v * black / max / max of 0 to o, in 32 bits
            n = v * black;
            d = max;
            if (max == 255)
            {
                n *= o;
                d = 65025;
            }
            else if (o == 255) d = 16842495;     // 65535 * 65535 / 255
        }
        return Nearest(n, d);
    }

    /// <summary>The colour that gave <paramref name="v"/> when it was laid on white with the opacity <paramref name="a"/>.</summary>
    private static uint Unmatte(uint v, uint a, uint max, uint o) => Nearest((v + a > max ? v + a - max : 0u) * o, a);

    private static void WholeKernel(Index1D pixel, ArrayView<int> planes, ArrayView<int> job, ArrayView<byte> output)
    {
        int width = job[PsdJob.Width], depth = job[PsdJob.Depth], mode = job[PsdJob.Mode], wide = job[PsdJob.Wide], alpha = job[PsdJob.Alpha];
        int y = pixel / width, x = pixel - y * width;
        int rowInts = job[PsdJob.RowInts], plane = job[PsdJob.Height] * rowInts, row = y * rowInts;
        uint o = wide != 0 ? 65535u : 255u;
        uint max = depth == 8 ? 255u : depth == 16 ? 65535u : 1u;
        uint first = Sample(planes, row, x, depth);
        uint a = max, r, g, b;
        if (alpha >= 0) a = Sample(planes, alpha * plane + row, x, depth);
        uint aOut = Nearest(a * o, max);
        if (mode == (int)PsdColorMode.Indexed)
        {
            uint entry = (uint)job[PsdJob.Palette + (int)first];
            uint scale = wide != 0 ? 257u : 1u;
            r = (entry & 255) * scale;
            g = (entry >> 8 & 255) * scale;
            b = (entry >> 16 & 255) * scale;
            if ((int)first == job[PsdJob.Transparent]) aOut = 0;
        }
        else
        {
            uint second = first, third = first, black = max;
            int cmyk = mode == (int)PsdColorMode.Cmyk ? 1 : 0;
            if (cmyk != 0 | mode == (int)PsdColorMode.Rgb)
            {
                second = Sample(planes, plane + row, x, depth);
                third = Sample(planes, 2 * plane + row, x, depth);
            }
            if (cmyk != 0) black = Sample(planes, 3 * plane + row, x, depth);
            if (job[PsdJob.Matted] != 0 & a != 0)
            {
                r = Unmatte(first, a, max, o);
                g = Unmatte(second, a, max, o);
                b = Unmatte(third, a, max, o);
            }
            else
            {
                r = Colour(first, black, max, o, cmyk);
                g = Colour(second, black, max, o, cmyk);
                b = Colour(third, black, max, o, cmyk);
            }
        }
        Store(output, pixel, wide, r, g, b, aOut);
    }

    /// <summary>A sample of Lab or 32 bits as it stands for: 0 to 1. (What is not a number is 0. The bits say it: a shader may take a comparison for granted.)</summary>
    private static float Real(ArrayView<int> planes, int row, int x, int depth)
    {
        uint v = Sample(planes, row, x, depth);
        float f;
        if (depth == 32) f = (v & 0x7fffffffu) > 0x7f800000u ? 0f : Interop.IntAsFloat(v);
        else f = v / (depth == 8 ? 255f : 65535f);
        return f;
    }

    /// <summary>v to the power of 5/12, the sRGB curve's: made of the cube root (a guess from the bits and three of Newton's steps), so that no backend's power function is needed.</summary>
    private static float Power(float v)
    {
        float c = Interop.IntAsFloat(Interop.FloatAsInt(v) / 3 + 709921077u);
        c = (2f * c + v / (c * c)) * (1f / 3f);
        c = (2f * c + v / (c * c)) * (1f / 3f);
        c = (2f * c + v / (c * c)) * (1f / 3f);
        return c * XMath.Sqrt(XMath.Sqrt(c));
    }

    private static float Unit(float v) => v > 0f ? v < 1f ? v : 1f : 0f;

    private static uint Integer(float v, float o) => (uint)(Unit(v) * o + 0.5f);

    /// <summary>The sRGB curve.</summary>
    private static float Curve(float linear)
    {
        float v = Unit(linear);
        return v <= 0.0031308f ? 12.92f * v : 1.055f * Power(v) - 0.055f;
    }

    private static float Cube(float f) => f * f * f > 216f / 24389f ? f * f * f : (116f * f - 16f) * (27f / 24389f);

    /// <summary>Lab, and 32 bits, which are linear light.</summary>
    private static void RealKernel(Index1D pixel, ArrayView<int> planes, ArrayView<int> job, ArrayView<byte> output)
    {
        int width = job[PsdJob.Width], depth = job[PsdJob.Depth], mode = job[PsdJob.Mode], wide = job[PsdJob.Wide], alpha = job[PsdJob.Alpha];
        int y = pixel / width, x = pixel - y * width;
        int rowInts = job[PsdJob.RowInts], plane = job[PsdJob.Height] * rowInts, row = y * rowInts;
        float o = wide != 0 ? 65535f : 255f;
        float r = Real(planes, row, x, depth), g = r, b = r, a = 1f;
        if (mode == (int)PsdColorMode.Rgb | mode == (int)PsdColorMode.Cmyk | mode == (int)PsdColorMode.Lab)
        {
            g = Real(planes, plane + row, x, depth);
            b = Real(planes, 2 * plane + row, x, depth);
        }
        if (alpha >= 0) a = Real(planes, alpha * plane + row, x, depth);
        if (mode == (int)PsdColorMode.Cmyk)
        {
            float black = Real(planes, 3 * plane + row, x, depth);
            r *= black;
            g *= black;
            b *= black;
        }
        else
        {
            if (mode == (int)PsdColorMode.Lab)
            {
                // CIE L*a*b* of D50; to the sRGB primaries and D65 in one matrix (Bruce Lindbloom's numbers)
                float half = depth == 16 ? 65535f / 256f : 255f;
                float fy = (r * 100f + 16f) / 116f, fx = fy + (g * half - 128f) / 500f, fz = fy - (b * half - 128f) / 200f;
                float cx = Cube(fx) * 0.96422f, cy = Cube(fy), cz = Cube(fz) * 0.82521f;
                r = 3.1338561f * cx - 1.6168667f * cy - 0.4906146f * cz;
                g = -0.9787684f * cx + 1.9161415f * cy + 0.0334540f * cz;
                b = 0.0719453f * cx - 0.2289914f * cy + 1.4052427f * cz;
            }
            else if (job[PsdJob.Matted] != 0 & a > 0f)
            {
                // (1 first: a colour under little alpha is close to white, and that difference is exact)
                r = (r - 1f + a) / a;
                g = (g - 1f + a) / a;
                b = (b - 1f + a) / a;
            }
            r = Curve(r);
            g = Curve(g);
            b = Curve(b);
        }
        Store(output, pixel, wide, Integer(r, o), Integer(g, o), Integer(b, o), Integer(a, o));
    }

    /// <summary>The samples of plane 0; 1 bit as 0 and 255.</summary>
    private static void SamplesKernel(Index1D pixel, ArrayView<int> planes, ArrayView<int> job, ArrayView<byte> output)
    {
        int width = job[PsdJob.Width], depth = job[PsdJob.Depth];
        int y = pixel / width, x = pixel - y * width;
        uint v = Sample(planes, y * job[PsdJob.RowInts], x, depth);
        if (depth == 1) v = v * 255;
        int size = depth == 32 ? 4 : depth == 16 ? 2 : 1;
        int o = pixel * size;
        output[o] = (byte)v;
        if (size > 1) output[o + 1] = (byte)(v >> 8);
        if (size > 2)
        {
            output[o + 2] = (byte)(v >> 16);
            output[o + 3] = (byte)(v >> 24);
        }
    }
}

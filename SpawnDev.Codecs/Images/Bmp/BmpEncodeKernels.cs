// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels that write BMP files. The host makes the header (some 100 bytes) and says where everything goes; the pixels never leave the accelerator.
//
//   EncodeKernel    (1 thread per byte)       header, palette, the padded rows of an uncompressed file, colour profile. Each thread stores its own byte, so this runs on
//                                             WebGL too.
//   RLE4 and RLE8:
//   RleCodeKernel   (1 thread per chunk)      a chunk is at most 255 pixels of a row, the longest run or literal the format has. The thread finds the shortest coding there
//                                             is of its chunk: for every pixel the bytes that the codes so far need if it ends a run, stands in a literal, or closes one, and
//                                             which of them came before.
//   RleLanesKernel  (1 thread per 256 chunks), RleStartsKernel (1 thread)   where each chunk's bytes end
//   RleWriteKernel  (1 thread per chunk)      goes back along the choices and writes the codes from the last to the first; the end-of-line and end-of-picture codes.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Bmp;

/// <summary>Slots of a launch's parameters.</summary>
internal static class BmpEncodeParam
{
    /// <summary>Bits per pixel of the file.</summary>
    public const int Bits = 0;
    public const int Width = 1;
    public const int Height = 2;
    /// <summary>Bytes before the palette: they are copied, and the colour profile that follows them.</summary>
    public const int HeaderBytes = 3;
    /// <summary>Where the pixels begin.</summary>
    public const int DataStart = 4;
    /// <summary>Bytes of an uncompressed row.</summary>
    public const int Stride = 5;
    public const int Colours = 6;
    /// <summary>1: the first row of the file is the picture's first.</summary>
    public const int TopDown = 7;
    /// <summary>16 and 32 bits per pixel: the bits of blue, which are the lowest; green, red and alpha follow.</summary>
    public const int BlueBits = 8;
    public const int GreenBits = 9;
    public const int RedBits = 10;
    public const int AlphaBits = 11;
    /// <summary>1: the pixels are RLE codes, which other kernels write.</summary>
    public const int Compressed = 12;
    /// <summary>Where the pixels end and the colour profile begins.</summary>
    public const int DataEnd = 13;
    /// <summary>Ints that hold the choices for a chunk: a byte for each of its pixels.</summary>
    public const int ChoiceInts = 14;
    public const int Size = 15;
}

/// <summary>Loads and launches the kernels that write BMP files.</summary>
internal sealed class BmpEncodeKernels
{
    /// <summary>The most pixels of a run or a literal: a row is coded in chunks of so many.</summary>
    public const int ChunkPixels = 255;
    public const int LaneChunks = 256;
    private const int ChunksPerLaunch = 1 << 14;
    private const int Never = 1 << 20;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>> _encode = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _rleCode = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _rleLanes = null!;
    private Action<Index1D, ArrayView<int>, int> _rleStarts = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int> _rleWrite = null!;
    private Task? _kernelsLoad, _rleLoad;

    public BmpEncodeKernels(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
    }

    /// <summary>Loads the kernels once; those for RLE only when they are wanted.</summary>
    public async Task EnsureKernelsAsync(bool rle)
    {
        var a = _accelerator;
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(a, async () => _encode = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>>(EncodeKernel));
        await _kernelsLoad;
        if (!rle) return;
        if (_rleLoad == null || _rleLoad.IsFaulted || _rleLoad.IsCanceled)
            _rleLoad = KernelLoadBatch.RunAsync(a, () => KernelLoadBatch.TogetherAsync(a,
                async () => _rleCode = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(RleCodeKernel),
                async () => _rleLanes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(RleLanesKernel),
                async () => _rleStarts = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(RleStartsKernel),
                async () => _rleWrite = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int>(RleWriteKernel)));
        await _rleLoad;
    }

    /// <summary>A file of so many bytes: the header, the palette, the rows (zeros where RLE codes are to come), the colour profile, which <paramref name="header"/> has behind the header.</summary>
    public void Encode(ArrayView<byte> rgba, ArrayView<byte> output, ArrayView<int> palette, ArrayView<int> p, ArrayView<byte> header, int bytes)
        => _encode(bytes, rgba, output, palette, p, header);

    /// <summary>
    /// Finds the codes of <paramref name="chunks"/> chunks. Behind it <paramref name="ends"/> has where each ends, counted from its lane's beginning, <paramref name="lanes"/>
    /// where the lanes begin, and after the last one the bytes of all.
    /// </summary>
    public async Task CodeRleAsync(ArrayView<byte> rgba, ArrayView<int> palette, ArrayView<int> p, ArrayView<int> choices, ArrayView<int> ends, ArrayView<int> lanes, int chunks)
    {
        for (int from = 0; from < chunks; from += ChunksPerLaunch)
        {
            _rleCode(Math.Min(ChunksPerLaunch, chunks - from), rgba, palette, p, choices, ends, from);
            await _pacer.LaunchedAsync();
        }
        int laneCount = Lanes(chunks);
        _rleLanes(laneCount, ends, lanes, chunks);
        _rleStarts(1, lanes, laneCount);
    }

    public static int Lanes(int chunks) => (chunks + LaneChunks - 1) / LaneChunks;

    /// <summary>Writes the codes that <see cref="CodeRleAsync"/> found.</summary>
    public async Task WriteRleAsync(ArrayView<byte> rgba, ArrayView<int> palette, ArrayView<int> p, ArrayView<int> choices, ArrayView<int> ends, ArrayView<int> lanes,
        ArrayView<byte> output, int chunks)
    {
        for (int from = 0; from < chunks; from += ChunksPerLaunch)
        {
            _rleWrite(Math.Min(ChunksPerLaunch, chunks - from), rgba, palette, p, choices, ends, lanes, output, from);
            await _pacer.LaunchedAsync();
        }
    }

    // ------------------------------------------------------------------

    /// <summary>The number of a pixel's colour in the sorted palette, which has it.</summary>
    private static int IndexOf(ArrayView<byte> rgba, int pixel, ArrayView<int> palette, int colours)
    {
        int o = pixel * 4;
        int c = (rgba[o] << 16) | (rgba[o + 1] << 8) | rgba[o + 2];
        int lo = 0, hi = colours - 1;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (palette[mid] < c) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    /// <summary>A sample of 8 bits as the nearest one of <paramref name="bits"/> bits.</summary>
    private static int Level(int v, int bits) => (v * ((1 << bits) - 1) + 127) / 255;

    private static void EncodeKernel(Index1D index, ArrayView<byte> rgba, ArrayView<byte> output, ArrayView<int> palette, ArrayView<int> p, ArrayView<byte> header)
    {
        int i = index.X;
        int value = 0;
        if (i < p[BmpEncodeParam.HeaderBytes])
        {
            value = header[i];
        }
        else if (i < p[BmpEncodeParam.DataStart])
        {
            // blue, green, red, 0
            int k = i - p[BmpEncodeParam.HeaderBytes];
            value = (palette[k >> 2] >> ((k & 3) * 8)) & 0xFF;
        }
        else if (i >= p[BmpEncodeParam.DataEnd])
        {
            value = header[p[BmpEncodeParam.HeaderBytes] + i - p[BmpEncodeParam.DataEnd]];
        }
        else if (p[BmpEncodeParam.Compressed] == 0)
        {
            int bits = p[BmpEncodeParam.Bits], w = p[BmpEncodeParam.Width], h = p[BmpEncodeParam.Height], stride = p[BmpEncodeParam.Stride];
            int o = i - p[BmpEncodeParam.DataStart];
            int row = o / stride;
            int col = o - row * stride;
            int first = (p[BmpEncodeParam.TopDown] != 0 ? row : h - 1 - row) * w;
            if (bits <= 8)
            {
                int perByte = 8 / bits, x = col * perByte;
                for (int k = 0; k < perByte; k++)
                {
                    int c = x + k < w ? IndexOf(rgba, first + x + k, palette, p[BmpEncodeParam.Colours]) : 0;
                    value = (value << bits) | c;
                }
            }
            else if (bits == 24)
            {
                int x = col / 3;
                if (x < w) value = rgba[(first + x) * 4 + 2 - (col - x * 3)];
            }
            else
            {
                int x = bits == 32 ? col >> 2 : col >> 1;
                int at = bits == 32 ? col & 3 : col & 1;
                if (x < w)
                {
                    int s = (first + x) * 4;
                    int b = p[BmpEncodeParam.BlueBits], g = p[BmpEncodeParam.GreenBits], r = p[BmpEncodeParam.RedBits], a = p[BmpEncodeParam.AlphaBits];
                    int v = Level(rgba[s + 2], b) | (Level(rgba[s + 1], g) << b) | (Level(rgba[s], r) << (b + g)) | (a == 0 ? 0 : Level(rgba[s + 3], a) << (b + g + r));
                    value = (v >> (at * 8)) & 0xFF;
                }
            }
        }
        output[i] = (byte)value;
    }

    /// <summary>
    /// What a coding of the pixels so far costs, by how it goes on. A run is 2 bytes for up to 255 pixels: of one colour (RLE8), or of two that take turns (RLE4). A literal
    /// is 2 bytes and the pixels' numbers, 3 or more of them, in whole words of 2 bytes, each of which holds 2 (RLE8) or 4 (RLE4). A choice is a byte: bit 0, the run had one
    /// pixel before this one; bit 1, this is a literal's third pixel; above them what ends here if the next pixel begins something new: 0 a run of one pixel, 1 a longer
    /// one, 2 to 5 a literal whose last word has 1 to 4 numbers.
    /// </summary>
    private static void RleCodeKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> palette, ArrayView<int> p, ArrayView<int> choices, ArrayView<int> ends, int from)
    {
        int chunk = from + index.X;
        int w = p[BmpEncodeParam.Width], h = p[BmpEncodeParam.Height], colours = p[BmpEncodeParam.Colours];
        bool four = p[BmpEncodeParam.Bits] == 4;
        int perRow = (w + ChunkPixels - 1) / ChunkPixels;
        int row = chunk / perRow, left = (chunk - row * perRow) * ChunkPixels;
        int n = Math.Min(ChunkPixels, w - left);
        int first = (h - 1 - row) * w + left;

        int closed = 0;                                                        // nothing is open
        int one = Never, run = Never;                                          // a run of one pixel, of more
        int literal1 = Never, literal2 = Never;                                // a literal too short to end
        int word1 = Never, word2 = Never, word3 = Never, word4 = Never;        // one with 1 to 4 numbers in its last word
        int before = -1, older = -1, packed = 0;
        for (int i = 0; i < n; i++)
        {
            int v = IndexOf(rgba, first + i, palette, colours);
            int fromOne = four | (v == before) ? one : Never;
            int fromRun = v == (four ? older : before) ? run : Never;
            int choice = fromOne <= fromRun ? 1 : 0;
            run = Math.Min(fromOne, fromRun);

            int next1 = (four ? word4 : word2) + 2, next2 = word1, next3 = four ? word2 : Never, next4 = four ? word3 : Never;
            int third = four ? literal2 : literal2 + 2;                        // the third number opens the second word of an RLE8 literal
            bool begins = third <= (four ? next3 : next1);
            choice |= begins ? 2 : 0;
            word1 = begins & !four ? third : next1;
            word2 = next2;
            word3 = begins & four ? third : next3;
            word4 = next4;
            literal2 = literal1;
            literal1 = closed + 4;
            one = closed + 2;

            int ending = 0;
            closed = one;
            if (run < closed) { closed = run; ending = 1; }
            if (word1 < closed) { closed = word1; ending = 2; }
            if (word2 < closed) { closed = word2; ending = 3; }
            if (word3 < closed) { closed = word3; ending = 4; }
            if (word4 < closed) { closed = word4; ending = 5; }
            choice |= ending << 2;
            packed |= choice << ((i & 3) * 8);
            if (((i & 3) == 3) | (i == n - 1))
            {
                choices[chunk * p[BmpEncodeParam.ChoiceInts] + (i >> 2)] = packed;
                packed = 0;
            }
            older = before;
            before = v;
        }
        ends[chunk] = closed + (left + n == w ? 2 : 0);      // (the end of the line)
    }

    private static void RleLanesKernel(Index1D index, ArrayView<int> ends, ArrayView<int> lanes, int chunks)
    {
        int first = index.X * LaneChunks, sum = 0;
        int count = Math.Min(LaneChunks, chunks - first);
        for (int j = 0; j < count; j++)
        {
            sum += ends[first + j];
            ends[first + j] = sum;
        }
        lanes[index.X] = sum;
    }

    private static void RleStartsKernel(Index1D _, ArrayView<int> lanes, int count)
    {
        int sum = 0;
        for (int j = 0; j < count; j++)
        {
            int bytes = lanes[j];
            lanes[j] = sum;
            sum += bytes;
        }
        lanes[count] = sum;
    }

    private static int Choice(ArrayView<int> choices, int from, int pixel) => (choices[from + (pixel >> 2)] >> ((pixel & 3) * 8)) & 0xFF;

    private static void RleWriteKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> palette, ArrayView<int> p, ArrayView<int> choices, ArrayView<int> ends,
        ArrayView<int> lanes, ArrayView<byte> output, int from)
    {
        int chunk = from + index.X;
        int w = p[BmpEncodeParam.Width], h = p[BmpEncodeParam.Height], colours = p[BmpEncodeParam.Colours];
        bool four = p[BmpEncodeParam.Bits] == 4;
        int perRow = (w + ChunkPixels - 1) / ChunkPixels;
        int row = chunk / perRow, left = (chunk - row * perRow) * ChunkPixels;
        int n = Math.Min(ChunkPixels, w - left);
        int first = (h - 1 - row) * w + left;
        int perByte = four ? 2 : 1, perWord = four ? 4 : 2, thirdEnds = four ? 4 : 2;
        int choicesAt = chunk * p[BmpEncodeParam.ChoiceInts];

        int at = p[BmpEncodeParam.DataStart] + lanes[chunk / LaneChunks] + ends[chunk];
        if (left + n == w)
        {
            at -= 2;
            output[at] = 0;
            output[at + 1] = (byte)(row == h - 1 ? 1 : 0);      // the end of the picture, or of a line
        }
        int end = n;
        while (end > 0)
        {
            int ending = Choice(choices, choicesAt, end - 1) >> 2;
            int start = end - 1, stage = ending;
            bool more = (ending != 0) & (start > 0);
            while (more)
            {
                int choice = Choice(choices, choicesAt, start);
                if (ending == 1)
                {
                    more = (choice & 1) == 0;
                    start--;
                }
                else
                {
                    bool third = (stage == thirdEnds) & ((choice & 2) != 0);
                    more = !third;
                    start -= third ? 2 : 1;
                    stage = stage == 2 ? perWord + 1 : stage - 1;
                }
                more = more & (start > 0);
            }
            start = Math.Max(0, start);

            int count = end - start;
            bool isRun = ending <= 1;
            int bytes = isRun ? 1 : 2 * ((count + perWord - 1) / perWord), lead = isRun ? 1 : 2;
            at -= lead + bytes;
            output[at] = (byte)(isRun ? count : 0);
            if (!isRun) output[at + 1] = (byte)count;
            for (int k = 0; k < bytes; k++)
            {
                int value = 0;
                for (int t = 0; t < perByte; t++)
                {
                    int pixel = start + k * perByte + t;
                    int c = pixel < end ? IndexOf(rgba, first + pixel, palette, colours) : 0;
                    value = (value << 4) | c;
                }
                output[at + lead + k] = (byte)value;
            }
            end = start;
        }
    }
}

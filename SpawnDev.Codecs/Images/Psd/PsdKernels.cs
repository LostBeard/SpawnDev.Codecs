// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The PSD writer's kernels (PsdEncoderGpu). Every pixel byte of the file is written here; the host prepares the file's metadata
// (header, resources, layer records) and knows the sizes the kernels return.
//
// The planes of a batch are first laid out as the file has them uncompressed (Gather): samples big endian, matted over white where Photoshop does
// that, eight pixels a byte in a bitmap, differences for "zlib with prediction". Each way of packing works from those bytes:
//   raw   CopyRows.
//   RLE   CountRows (each packed row's length), ChunkSums and Prefix (their sums, 256 rows a thread), then RowTable (the list of lengths in the file)
//         and EmitRows.
//   zlib  DeflateBlockRunner codes the blocks of all streams together; StreamTotals, StreamLayout and CopyBlocks put them into the file.
// No launch grows with the picture: rows run in bounded batches, and a thread walks at most 256 rows, 1172 sums (300,000 rows) or the blocks of
// one stream.
//
// PackBits (Adobe / TIFF run length): a control byte n >= 0 is followed by n + 1 literal bytes, n = 257 - k is a byte repeated k times
// (k = 2..128; the writer uses repeats of 3 or more and literals up to 128). Any stream is valid PackBits; the writer's choice is greedy.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;

namespace SpawnDev.Codecs.Images.Psd;

/// <summary>Where the numbers are that the writer's kernels get.</summary>
internal static class PsdWrite
{
    /// <summary>
    /// Planes of one source that are laid out together: the source's width, samples a pixel, bytes a sample; bits a sample, bytes a row and rows in the
    /// file; which sample of a pixel the first plane is; the sample that is transparency when the colours are laid over white, else -1; 1 for differences;
    /// the first plane's place, the way to the next one's, and how many planes of the source came before.
    /// </summary>
    public const int Width = 0, Components = 1, SampleBytes = 2, Bits = 3, RowBytes = 4, Rows = 5, Rotate = 6, Alpha = 7, Predict = 8, At = 9, Stride = 10, First = 11, JobInts = 12;

    /// <summary>A plane: its place among the bytes, bytes a row, rows, its first row and chunk in the lists of all planes, and where the list of row lengths and the data go in the file.</summary>
    public const int From = 0, PlaneRowBytes = 1, PlaneRows = 2, RowStart = 3, ChunkStart = 4, TableAt = 5, DataAt = 6, PlaneInts = 8;

    /// <summary>A zlib stream: its first block, its blocks, and where it goes in the file.</summary>
    public const int BlockStart = 0, Blocks = 1, StreamAt = 2, StreamInts = 4;

    /// <summary>Rows whose lengths one thread sums.</summary>
    public const int Chunk = 256;
}

/// <summary>Loads and launches the PSD writer's kernels.</summary>
internal sealed class PsdKernels
{
    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int> _gather = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>> _words = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, int, int> _copyRows = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _countRows = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _chunkSums = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _prefix = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> _rowTable = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> _emitRows = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _streamTotals = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>> _streamLayout = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> _copyBlocks = null!;
    private Task? _commonLoad, _rawLoad, _rleLoad, _zipLoad;

    /// <summary>Bind to <paramref name="accelerator"/>. Compiles nothing: await the loads first.</summary>
    public PsdKernels(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
    }

    /// <summary>What every file needs.</summary>
    public Task LoadCommonAsync() => KernelLoadBatch.Once(ref _commonLoad, _accelerator,
        async () => _gather = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int>(GatherKernel),
        async () => _words = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>>(WordsKernel));

    /// <summary>For planes that are not compressed.</summary>
    public Task LoadRawAsync() => KernelLoadBatch.Once(ref _rawLoad, _accelerator,
        async () => _copyRows = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, int, int>(CopyRowsKernel));

    /// <summary>For run lengths.</summary>
    public Task LoadRleAsync() => KernelLoadBatch.Once(ref _rleLoad, _accelerator,
        async () => _countRows = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(CountRowsKernel),
        async () => _chunkSums = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(ChunkSumsKernel),
        async () => _prefix = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(PrefixKernel),
        async () => _rowTable = await _accelerator.LoadAutoGroupedStreamKernelAsync<
            Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(RowTableKernel),
        async () => _emitRows = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(EmitRowsKernel));

    /// <summary>For zlib, besides those of the <see cref="DeflateBlockRunner"/>.</summary>
    public Task LoadZipAsync() => KernelLoadBatch.Once(ref _zipLoad, _accelerator,
        async () => _streamTotals = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(StreamTotalsKernel),
        async () => _streamLayout = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>>(StreamLayoutKernel),
        async () => _copyBlocks = await _accelerator.LoadAutoGroupedStreamKernelAsync<
            Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(CopyBlocksKernel));

    // ------------------------------------------------------------------ launches

    /// <summary>Lay out <paramref name="count"/> bytes from byte <paramref name="first"/> on of the planes of job <paramref name="job"/>, one after the other without gaps in between.</summary>
    public void Gather(int count, ArrayView<byte> source, ArrayView<byte> bytes, ArrayView<int> jobs, int job, int first) => _gather(count, source, bytes, jobs, job, first);

    /// <summary>16-bit words into the file: pairs of place and value.</summary>
    public void Words(int count, ArrayView<int> words, ArrayView<byte> output) => _words(count, words, output);

    /// <summary>Rows as they are into the file.</summary>
    public void CopyRows(int count, ArrayView<byte> bytes, ArrayView<int> planes, ArrayView<byte> output, int planeCount, int first) => _copyRows(count, bytes, planes, output, planeCount, first);

    /// <summary>The packed length of rows, counted through all planes.</summary>
    public void CountRows(int count, ArrayView<byte> bytes, ArrayView<int> planes, ArrayView<int> lengths, int planeCount, int first) => _countRows(count, bytes, planes, lengths, planeCount, first);

    /// <summary>The sum of every <see cref="PsdWrite.Chunk"/> rows of a plane.</summary>
    public void ChunkSums(int chunks, ArrayView<int> planes, ArrayView<int> lengths, ArrayView<int> sums, int planeCount) => _chunkSums(chunks, planes, lengths, sums, planeCount);

    /// <summary>The sums become what is before each chunk in its plane; the planes' totals.</summary>
    public void Prefix(int planeCount, ArrayView<int> planes, ArrayView<int> sums, ArrayView<int> totals) => _prefix(planeCount, planes, sums, totals);

    /// <summary>The list of row lengths into the file (2 bytes each, or 4), and where every row goes.</summary>
    public void RowTable(int chunks, ArrayView<int> planes, ArrayView<int> lengths, ArrayView<int> sums, ArrayView<int> offsets, ArrayView<byte> output, int planeCount, int entry) =>
        _rowTable(chunks, planes, lengths, sums, offsets, output, planeCount, entry);

    /// <summary>Packed rows into the file.</summary>
    public void EmitRows(int count, ArrayView<byte> bytes, ArrayView<int> planes, ArrayView<int> offsets, ArrayView<byte> output, int planeCount, int first) =>
        _emitRows(count, bytes, planes, offsets, output, planeCount, first);

    /// <summary>The length of every zlib stream; -1 for one with a block that did not fit its slot.</summary>
    public void StreamTotals(int count, ArrayView<int> streams, ArrayView<int> blocks, ArrayView<int> totals) => _streamTotals(count, streams, blocks, totals);

    /// <summary>The two bytes before and the checksum behind every stream, and where each block goes.</summary>
    public void StreamLayout(int count, ArrayView<int> streams, ArrayView<int> blocks, ArrayView<int> blockAt, ArrayView<byte> output) => _streamLayout(count, streams, blocks, blockAt, output);

    /// <summary>Blocks from their slots into the file.</summary>
    public void CopyBlocks(int count, ArrayView<byte> slots, ArrayView<int> blocks, ArrayView<int> blockAt, ArrayView<byte> output, int slotBytes, int firstBlock) =>
        _copyBlocks(count * slotBytes, slots, blocks, blockAt, output, slotBytes, firstBlock);

    // ------------------------------------------------------------------ the planes' bytes

    private static uint Read(ArrayView<byte> source, int at, int bytes)
    {
        uint v = source[at];
        if (bytes > 1) v |= (uint)source[at + 1] << 8;
        if (bytes > 2) v |= ((uint)source[at + 2] << 16) | ((uint)source[at + 3] << 24);
        return v;
    }

    /// <summary>A sample as the file has it, in the low bits: laid over white (32-bit samples are linear light and may be anything, the others are rounded) if the job says so.</summary>
    private static uint Sample(ArrayView<byte> source, ArrayView<int> jobs, int j, int component, int row, int x)
    {
        int bytes = jobs[j + PsdWrite.SampleBytes];
        int pixel = (row * jobs[j + PsdWrite.Width] + x) * jobs[j + PsdWrite.Components];
        uint v = Read(source, (pixel + component) * bytes, bytes);
        int alpha = jobs[j + PsdWrite.Alpha];
        if (alpha >= 0 & alpha != component)
        {
            uint a = Read(source, (pixel + alpha) * bytes, bytes);
            if (bytes == 4)
            {
                float t = Interop.IntAsFloat(a);
                v = Interop.FloatAsInt(Interop.IntAsFloat(v) * t + (1f - t));
            }
            else
            {
                uint most = bytes == 1 ? 255u : 65535u;
                v = (v * a + most * (most - a) + most / 2) / most;
            }
        }
        return v;
    }

    /// <summary>
    /// Byte <paramref name="k"/> of a row: samples most significant byte first. With prediction samples of 8 and 16 bits are differences to their left
    /// neighbour; of 32 bits first every sample's first byte, then every second one ..., each byte as the difference to the one before.
    /// </summary>
    private static int ByteOf(ArrayView<byte> source, ArrayView<int> jobs, int j, int component, int row, int k)
    {
        int bytes = jobs[j + PsdWrite.SampleBytes], width = jobs[j + PsdWrite.Width], predict = jobs[j + PsdWrite.Predict];
        int x = k / bytes;
        int part = k - x * bytes;
        int before = -1, partBefore = part;
        bool planar = predict != 0 & bytes == 4;
        if (planar)
        {
            part = k / width;
            x = k - part * width;
            if (k > 0)
            {
                partBefore = (k - 1) / width;
                before = k - 1 - partBefore * width;
            }
        }
        else if (predict != 0) before = x - 1;
        uint v = Sample(source, jobs, j, component, row, x);
        uint w = 0;
        if (before >= 0) w = Sample(source, jobs, j, component, row, before);
        int shift = 8 * (bytes - 1 - part);
        uint d;
        if (planar) d = (v >> shift) - (w >> (8 * (bytes - 1 - partBefore)));
        else d = (v - w) >> shift;
        return (int)(d & 255u);
    }

    /// <summary>Eight pixels of a bitmap, the leftmost one in the highest bit; 1 is black.</summary>
    private static int ByteOfBits(ArrayView<byte> source, int width, int row, int k)
    {
        int bits = 0;
        for (int p = 0; p < 8; p++)
        {
            int x = 8 * k + p;
            if (x < width)
            {
                if (source[row * width + x] < 128) bits |= 128 >> p;
            }
        }
        return bits;
    }

    private static void GatherKernel(Index1D i, ArrayView<byte> source, ArrayView<byte> bytes, ArrayView<int> jobs, int job, int first)
    {
        int j = job * PsdWrite.JobInts;
        int rowBytes = jobs[j + PsdWrite.RowBytes];
        int planeBytes = rowBytes * jobs[j + PsdWrite.Rows];
        int at = first + i;
        int plane = at / planeBytes;
        int inPlane = at - plane * planeBytes;
        int row = inPlane / rowBytes;
        int k = inPlane - row * rowBytes;
        int value;
        if (jobs[j + PsdWrite.Bits] == 1) value = ByteOfBits(source, jobs[j + PsdWrite.Width], row, k);
        else value = ByteOf(source, jobs, j, (plane + jobs[j + PsdWrite.First] + jobs[j + PsdWrite.Rotate]) % jobs[j + PsdWrite.Components], row, k);
        bytes[jobs[j + PsdWrite.At] + plane * jobs[j + PsdWrite.Stride] + inPlane] = (byte)value;
    }

    // ------------------------------------------------------------------ PackBits

    /// <summary>Length of the PackBits stream of the n bytes of a row.</summary>
    private static int PackedLength(ArrayView<byte> bytes, int at, int n)
    {
        int length = 0;
        int i = 0;
        while (i < n)
        {
            int run = RunLength(bytes, at, n, i);
            if (run >= 3) { length += 2; i += run; }
            else
            {
                int lit = LiteralLength(bytes, at, n, i);
                length += lit + 1;
                i += lit;
            }
        }
        return length;
    }

    /// <summary>Equal values from position i, at most 128.</summary>
    private static int RunLength(ArrayView<byte> bytes, int at, int n, int i)
    {
        int v = bytes[at + i];
        int run = 1;
        while (i + run < n && run < 128 && bytes[at + i + run] == v) run++;
        return run;
    }

    /// <summary>Literal values from position i (at least 1, at most 128): up to where 3 equal values start.</summary>
    private static int LiteralLength(ArrayView<byte> bytes, int at, int n, int i)
    {
        int lit = 0;
        while (i + lit < n && lit < 128)
        {
            if (lit > 0 && i + lit + 2 < n)
            {
                int v = bytes[at + i + lit];
                if (bytes[at + i + lit + 1] == v && bytes[at + i + lit + 2] == v) break;
            }
            lit++;
        }
        return lit;
    }

    /// <summary>The plane that entry <paramref name="value"/> of a list belongs to; <paramref name="field"/> is where each plane begins in it.</summary>
    private static int Find(ArrayView<int> planes, int count, int field, int value)
    {
        int low = 0, high = count;
        while (high - low > 1)
        {
            int middle = (low + high) >> 1;
            if (planes[middle * PsdWrite.PlaneInts + field] <= value) low = middle;
            else high = middle;
        }
        return low * PsdWrite.PlaneInts;
    }

    private static void CopyRowsKernel(Index1D i, ArrayView<byte> bytes, ArrayView<int> planes, ArrayView<byte> output, int planeCount, int first)
    {
        int g = first + i;
        int p = Find(planes, planeCount, PsdWrite.RowStart, g);
        int rowBytes = planes[p + PsdWrite.PlaneRowBytes];
        int skip = (g - planes[p + PsdWrite.RowStart]) * rowBytes;
        int from = planes[p + PsdWrite.From] + skip, to = planes[p + PsdWrite.DataAt] + skip;
        for (int k = 0; k < rowBytes; k++) output[to + k] = bytes[from + k];
    }

    private static void CountRowsKernel(Index1D i, ArrayView<byte> bytes, ArrayView<int> planes, ArrayView<int> lengths, int planeCount, int first)
    {
        int g = first + i;
        int p = Find(planes, planeCount, PsdWrite.RowStart, g);
        int rowBytes = planes[p + PsdWrite.PlaneRowBytes];
        lengths[g] = PackedLength(bytes, planes[p + PsdWrite.From] + (g - planes[p + PsdWrite.RowStart]) * rowBytes, rowBytes);
    }

    private static void ChunkSumsKernel(Index1D chunk, ArrayView<int> planes, ArrayView<int> lengths, ArrayView<int> sums, int planeCount)
    {
        int p = Find(planes, planeCount, PsdWrite.ChunkStart, chunk);
        int from = (chunk - planes[p + PsdWrite.ChunkStart]) * PsdWrite.Chunk;
        int count = IntrinsicMath.Min(PsdWrite.Chunk, planes[p + PsdWrite.PlaneRows] - from);
        int g = planes[p + PsdWrite.RowStart] + from;
        int sum = 0;
        for (int r = 0; r < count; r++) sum += lengths[g + r];
        sums[chunk] = sum;
    }

    private static void PrefixKernel(Index1D plane, ArrayView<int> planes, ArrayView<int> sums, ArrayView<int> totals)
    {
        int p = plane * PsdWrite.PlaneInts;
        int from = planes[p + PsdWrite.ChunkStart];
        int chunks = (planes[p + PsdWrite.PlaneRows] + PsdWrite.Chunk - 1) / PsdWrite.Chunk;
        int total = 0;
        for (int c = 0; c < chunks; c++)
        {
            int sum = sums[from + c];
            sums[from + c] = total;
            total += sum;
        }
        totals[plane] = total;
    }

    private static void RowTableKernel(Index1D chunk, ArrayView<int> planes, ArrayView<int> lengths, ArrayView<int> sums, ArrayView<int> offsets, ArrayView<byte> output, int planeCount, int entry)
    {
        int p = Find(planes, planeCount, PsdWrite.ChunkStart, chunk);
        int from = (chunk - planes[p + PsdWrite.ChunkStart]) * PsdWrite.Chunk;
        int count = IntrinsicMath.Min(PsdWrite.Chunk, planes[p + PsdWrite.PlaneRows] - from);
        int g = planes[p + PsdWrite.RowStart] + from;
        int table = planes[p + PsdWrite.TableAt] + from * entry;
        int to = planes[p + PsdWrite.DataAt] + sums[chunk];
        for (int r = 0; r < count; r++)
        {
            int length = lengths[g + r];
            offsets[g + r] = to;
            to += length;
            for (int b = 0; b < entry; b++) output[table + r * entry + b] = (byte)(length >> (8 * (entry - 1 - b)));
        }
    }

    private static void EmitRowsKernel(Index1D i, ArrayView<byte> bytes, ArrayView<int> planes, ArrayView<int> offsets, ArrayView<byte> output, int planeCount, int first)
    {
        int g = first + i;
        int p = Find(planes, planeCount, PsdWrite.RowStart, g);
        int n = planes[p + PsdWrite.PlaneRowBytes];
        int from = planes[p + PsdWrite.From] + (g - planes[p + PsdWrite.RowStart]) * n;
        int o = offsets[g];
        int x = 0;
        while (x < n)
        {
            int run = RunLength(bytes, from, n, x);
            if (run >= 3)
            {
                output[o] = (byte)(257 - run);
                output[o + 1] = bytes[from + x];
                o += 2;
                x += run;
            }
            else
            {
                int lit = LiteralLength(bytes, from, n, x);
                output[o] = (byte)(lit - 1);
                for (int k = 0; k < lit; k++) output[o + 1 + k] = bytes[from + x + k];
                o += lit + 1;
                x += lit;
            }
        }
    }

    private static void WordsKernel(Index1D i, ArrayView<int> words, ArrayView<byte> output)
    {
        int at = words[2 * i], value = words[2 * i + 1];
        output[at] = (byte)(value >> 8);
        output[at + 1] = (byte)value;
    }

    // ------------------------------------------------------------------ zlib streams

    // blocks: per block its bytes in the slot, Adler-32 (a and b) and input bytes, as DeflateKernels leaves them

    private static void StreamTotalsKernel(Index1D stream, ArrayView<int> streams, ArrayView<int> blocks, ArrayView<int> totals)
    {
        int s = stream * PsdWrite.StreamInts;
        int from = streams[s + PsdWrite.BlockStart], count = streams[s + PsdWrite.Blocks];
        int total = 6, failed = 0;     // (the two bytes before the blocks and the checksum)
        for (int b = 0; b < count; b++)
        {
            int length = blocks[(from + b) * 4];
            if (length < 0) failed = 1;
            total += length;
        }
        totals[stream] = failed != 0 ? -1 : total;
    }

    private static void StreamLayoutKernel(Index1D stream, ArrayView<int> streams, ArrayView<int> blocks, ArrayView<int> blockAt, ArrayView<byte> output)
    {
        const uint Base = 65521u;
        int s = stream * PsdWrite.StreamInts;
        int from = streams[s + PsdWrite.BlockStart], count = streams[s + PsdWrite.Blocks], at = streams[s + PsdWrite.StreamAt];
        output[at] = 0x78;
        output[at + 1] = 0x01;
        at += 2;
        uint a = 1, b = 0;
        for (int i = 0; i < count; i++)
        {
            int r = (from + i) * 4;
            blockAt[from + i] = at;
            at += blocks[r];
            // Adler-32 combine: blocks were summed from the initial state a = 1, b = 0
            uint a2 = (uint)blocks[r + 1], b2 = (uint)blocks[r + 2], length = (uint)blocks[r + 3] % Base;
            b = (b + b2 + length * ((a + Base - 1u) % Base)) % Base;
            a = (a + a2 + Base - 1u) % Base;
        }
        uint adler = (b << 16) | a;
        for (int k = 0; k < 4; k++) output[at + k] = (byte)(adler >> (24 - 8 * k));
    }

    private static void CopyBlocksKernel(Index1D i, ArrayView<byte> slots, ArrayView<int> blocks, ArrayView<int> blockAt, ArrayView<byte> output, int slotBytes, int firstBlock)
    {
        int block = (int)i / slotBytes;
        int k = (int)i - block * slotBytes;
        block += firstBlock;
        if (k < blocks[block * 4]) output[blockAt[block] + k] = slots[block * slotBytes + k];
    }
}

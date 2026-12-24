// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The second half of writing a Huffman coded JPEG scan with many threads: every code to its place, bytes after 0xFF, restart markers. The first half, which knows
// what the codes are, is JpegParallelEncoderKernels (blocks) or JpegLosslessEncoderKernels (samples). They cut each restart segment into chunks and
//
//   count the bits of each chunk                (their own kernel; the results go into "chunks")
//   Group     (1 thread / 256 chunks)           bits before each chunk in its group, and the group's sum.
//   Segments  (1 thread)                        where each group and each restart segment starts; segments start at a 32-bit word.
//   write the codes into 32-bit words           (their own kernel, with JpegWordWriter: each word is written once, by the chunk that has its first bit)
//   Pack      (1 thread / 64 words)             counts, and in a second run writes, the bytes with a zero after each 0xFF and the markers between the segments;
//   Group and Total                             add the counts up in between.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>Where a thread is in the words of a scan. A thread goes on into the next chunks until its last word is full, so that each word is written by one thread.</summary>
internal struct JpegWordWriter
{
    public int Word;
    /// <summary>Bits of the word before the next code.</summary>
    public int Filled;
    public uint Current;
    /// <summary>1 = the first bit of the word is this thread's.</summary>
    public int Mine;

    /// <summary>The writer for the codes of a chunk.</summary>
    public static JpegWordWriter At(ArrayView<int> chunks, ArrayView<int> groups, int chunk, int chunksPerSegment, int groupsPerSegment)
    {
        int seg = chunk / chunksPerSegment;
        int inside = chunk - seg * chunksPerSegment;
        int group = (seg * groupsPerSegment + inside / JpegBitPackerKernels.GroupSize) * JpegBitPackerKernels.GroupStride;
        int bit = groups[group + 2] + chunks[chunk];
        var w = new JpegWordWriter();
        w.Word = groups[group + 1] + (bit >> 5);
        w.Filled = bit & 31;
        w.Mine = w.Filled == 0 ? 1 : 0;
        return w;
    }

    /// <summary>Append <paramref name="size"/> bits (0 to 31). <paramref name="last"/>: the segment ends with them. True when they filled the word.</summary>
    public static bool Put(ref JpegWordWriter w, ArrayView<uint> words, uint value, int size, bool last)
    {
        int space = 32 - w.Filled;
        bool full = size >= space;
        if (full) w.Current |= value >> (size - space);
        else if (size > 0) w.Current |= value << (space - size);
        if ((w.Mine != 0) & (full | last)) words[w.Word] = w.Current;
        if (full)
        {
            w.Filled = size - space;
            w.Current = w.Filled > 0 ? value << (32 - w.Filled) : 0u;
            w.Word++;
            w.Mine = 1;
        }
        else
        {
            w.Filled += size;
        }
        return full;
    }
}

/// <summary>Loads and launches the kernels that put the codes of a scan together.</summary>
internal sealed class JpegBitPackerKernels
{
    /// <summary>Members of a group.</summary>
    public const int GroupSize = 256;
    /// <summary>Words of a block of the last stage.</summary>
    public const int BlockWords = 64;
    /// <summary>Ints of a group: its sum, then its start (words and bits; in the last stage the byte in the file).</summary>
    public const int GroupStride = 3;
    /// <summary>Ints of a segment: its first word, its words, the bytes used of the last one.</summary>
    public const int SegmentStride = 3;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _group = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _segments = null!;
    private Action<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int> _pack = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _total = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _end = null!;

    private readonly Accelerator _accelerator;
    private Task? _kernelsLoad;

    public JpegBitPackerKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load the kernels once.</summary>
    public Task EnsureKernelsAsync()
    {
        var a = _accelerator;
        return KernelLoadBatch.Once(ref _kernelsLoad, a,
            async () => _group = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(GroupKernel),
            async () => _segments = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(SegmentsKernel),
            async () => _pack = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int>(PackKernel),
            async () => _total = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(TotalKernel),
            async () => _end = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(JpegScanEncoderKernels.EoiKernel));
    }

    /// <summary>Turn the members of each group into the sums of those before them. A parent's members start a group of their own.</summary>
    public void Group(ArrayView<int> values, ArrayView<int> groups, int parents, int perParent)
        => _group(parents * GroupsOf(perParent), values, groups, perParent, GroupsOf(perParent));

    /// <summary>Starts of the groups and segments, and the number of words in all (<see cref="JpegEncMeta.ScanWords"/>).</summary>
    public void Segments(ArrayView<int> groups, ArrayView<int> segments, ArrayView<int> meta, int segmentCount, int groupsPerSegment)
        => _segments(1, groups, segments, meta, segmentCount, groupsPerSegment);

    /// <summary>Count the file's bytes of each block of words, or (<paramref name="write"/>) put them into the file.</summary>
    public void Pack(ArrayView<uint> words, ArrayView<int> segments, ArrayView<int> blocks, ArrayView<int> groups, ArrayView<byte> output, ArrayView<int> meta,
        int segmentCount, int wordCount, bool write)
        => _pack((wordCount + BlockWords - 1) / BlockWords, words, segments, blocks, groups, output, meta, segmentCount, wordCount, write ? 1 : 0);

    /// <summary>Places of the groups of blocks in the file, and its new length.</summary>
    public void Total(ArrayView<int> groups, ArrayView<int> meta, int groupCount) => _total(1, groups, meta, groupCount);

    /// <summary>Write the EOI marker and the total length.</summary>
    public void End(ArrayView<byte> output, ArrayView<int> meta) => _end(1, output, meta);

    /// <summary>Groups for <paramref name="members"/>.</summary>
    public static int GroupsOf(int members) => (members + GroupSize - 1) / GroupSize;

    // =================================================================================================================

    private static void GroupKernel(Index1D index, ArrayView<int> values, ArrayView<int> groups, int perParent, int groupsPerParent)
    {
        int parent = index.X / groupsPerParent;
        int first = parent * perParent + (index.X - parent * groupsPerParent) * GroupSize;
        int end = first + GroupSize;
        if (end > (parent + 1) * perParent) end = (parent + 1) * perParent;
        int sum = 0;
        for (int i = first; i < end; i++)
        {
            int v = values[i];
            values[i] = sum;
            sum += v;
        }
        groups[index.X * GroupStride] = sum;
    }

    private static void SegmentsKernel(Index1D _, ArrayView<int> groups, ArrayView<int> segments, ArrayView<int> meta, int segmentCount, int groupsPerSegment)
    {
        int start = 0;
        for (int s = 0; s < segmentCount; s++)
        {
            int word = 0;
            int bit = 0;
            for (int g = 0; g < groupsPerSegment; g++)
            {
                int at = (s * groupsPerSegment + g) * GroupStride;
                groups[at + 1] = start + word;
                groups[at + 2] = bit;
                bit += groups[at];
                word += bit >> 5;
                bit &= 31;
            }
            int bytes = 4;
            if (bit > 0)
            {
                word++;
                bytes = (bit + 7) >> 3;
            }
            segments[s * SegmentStride] = start;
            segments[s * SegmentStride + 1] = word;
            segments[s * SegmentStride + 2] = bytes;
            start += word;
        }
        meta[JpegEncMeta.ScanWords] = start;
    }

    private static void PackKernel(Index1D index, ArrayView<uint> words, ArrayView<int> segments, ArrayView<int> blocks, ArrayView<int> groups,
        ArrayView<byte> output, ArrayView<int> meta, int segmentCount, int wordCount, int write)
    {
        int first = index.X * BlockWords;
        int end = first + BlockWords;
        if (end > wordCount) end = wordCount;
        // the segment of the first word
        int seg = 0;
        int high = segmentCount - 1;
        while (seg < high)
        {
            int middle = (seg + high + 1) >> 1;
            if (segments[middle * SegmentStride] <= first) seg = middle;
            else high = middle - 1;
        }
        int segFirst = segments[seg * SegmentStride];
        int segWords = segments[seg * SegmentStride + 1];

        bool put = (write != 0) & (meta[JpegEncMeta.Error] == 0);
        int pos = 0;
        if (put) pos = groups[index.X / GroupSize * GroupStride + 1] + blocks[index.X];
        for (int w = first; w < end; w++)
        {
            if (w - segFirst == segWords)
            {
                seg++;
                segFirst = w;
                segWords = segments[seg * SegmentStride + 1];
            }
            if ((w == segFirst) & (seg > 0))
            {
                if (put)
                {
                    output[pos] = 0xFF;
                    output[pos + 1] = (byte)(0xD0 + ((seg - 1) & 7));
                }
                pos += 2;
            }
            int bytes = 4;
            if (w - segFirst == segWords - 1) bytes = segments[seg * SegmentStride + 2];
            uint v = words[w];
            for (int b = 0; b < bytes; b++)
            {
                int value = (int)(v >> (24 - 8 * b)) & 0xFF;
                if (put) output[pos] = (byte)value;
                pos++;
                if (value == 0xFF)
                {
                    if (put) output[pos] = 0;
                    pos++;
                }
            }
        }
        if (write == 0) blocks[index.X] = pos;
    }

    private static void TotalKernel(Index1D _, ArrayView<int> groups, ArrayView<int> meta, int groupCount)
    {
        int pos = meta[JpegEncMeta.ScanDataStart];
        int bound = meta[JpegEncMeta.OutBound] - 2;
        bool fits = true;
        for (int g = 0; g < groupCount; g++)
        {
            int n = groups[g * GroupStride];
            groups[g * GroupStride + 1] = pos;
            if (n > bound - pos) fits = false;
            if (fits) pos += n;
        }
        meta[JpegEncMeta.OutPos] = pos;
        if (!fits) meta[JpegEncMeta.Error] = 1;
    }
}

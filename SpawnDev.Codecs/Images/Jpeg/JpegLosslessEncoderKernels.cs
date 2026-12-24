// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Lossless JPEG files (T.81's process 14, SOF3): prediction from the neighbours and Huffman coding of the differences. The files are
// the same byte for byte as those of libjpeg-turbo (jclossls.c, jclhuff.c), but nothing here runs one sample after the other: the
// source is at hand, so every difference is known at once, and with the lengths of the codes added up every code's place in the file.
//
//   Difference  (1 thread / sample)            the sample minus its prediction, in the order of the scan.
//   Histogram   (1 thread / 64 samples)        how often each category occurs; JpegScanEncoderKernels makes the tables from it.
//   Lengths     (1 thread / chunk of 64 MCUs)  bits of the chunk.
//   Group       (1 thread / 256 chunks)        bits before each chunk in its group, and the group's sum.
//   Segments    (1 thread)                     where each group and each restart segment starts; segments start at a 32-bit word.
//   Emit        (1 thread / chunk)             the words whose first bit is in the chunk: a thread goes on into the next chunks until its last
//                                              word is full, so each word is written once, by one thread.
//   Pack        (1 thread / 64 words)          counts, and in a second run writes, the bytes with a zero after each 0xFF and the markers
//                                              between the segments (Group and Total add the counts up in between).

using System.Numerics;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>What the kernels for lossless files need to know about a scan.</summary>
public struct JpegLosslessScan
{
    /// <summary>Number of the scan in the metadata block.</summary>
    public int Scan;
    /// <summary>Components of the scan: an MCU is one sample of each.</summary>
    public int Components;
    /// <summary>One bit for each component of the scan: its Huffman table.</summary>
    public int Tables;
    /// <summary>Width of the picture: MCUs in a row.</summary>
    public int Width;
    /// <summary>MCUs of the scan.</summary>
    public int Mcus;
    /// <summary>MCUs of a restart segment (all of them when there are no restart markers).</summary>
    public int Interval;
    /// <summary>Rows of a restart segment.</summary>
    public int RestartRows;
    /// <summary>Restart segments.</summary>
    public int Segments;
    /// <summary>Chunks of a segment.</summary>
    public int ChunksPerSegment;
    /// <summary>Groups of chunks of a segment.</summary>
    public int GroupsPerSegment;
    /// <summary>The predictor, 1 to 7.</summary>
    public int Predictor;
    /// <summary>Bits left out at the bottom of each sample.</summary>
    public int PointTransform;
    /// <summary>The prediction of a segment's first sample.</summary>
    public int Middle;
}

/// <summary>Counts of up to 255 for 36 categories.</summary>
internal struct JpegLosslessCounts
{
    public uint C0, C1, C2, C3, C4, C5, C6, C7, C8;
}

/// <summary>Loads and launches the kernels that write lossless files.</summary>
internal sealed class JpegLosslessEncoderKernels
{
    /// <summary>MCUs of a chunk.</summary>
    public const int ChunkMcus = 64;
    /// <summary>Members of a group.</summary>
    public const int GroupSize = 256;
    /// <summary>Words of a block of the last stage.</summary>
    public const int BlockWords = 64;
    /// <summary>Samples a thread of the histogram counts.</summary>
    public const int RunSamples = 64;
    /// <summary>Ints of a group: its sum, then its start (words and bits; in the last stage the byte in the file).</summary>
    public const int GroupStride = 3;
    /// <summary>Ints of a segment: its first word, its words, the bytes used of the last one.</summary>
    public const int SegmentStride = 3;

    private Action<Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>, JpegLosslessScan> _difference = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, JpegLosslessScan> _histogram = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegLosslessScan> _lengths = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _group = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, JpegLosslessScan> _segments = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, JpegLosslessScan> _emit = null!;
    private Action<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int> _pack = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _total = null!;

    private readonly Accelerator _accelerator;
    private Task? _kernelsLoad;

    public JpegLosslessEncoderKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load the kernels once.</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _difference = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>, JpegLosslessScan>(DifferenceKernel),
            async () => _histogram = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, JpegLosslessScan>(HistogramKernel),
            async () => _lengths = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegLosslessScan>(LengthsKernel),
            async () => _group = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(GroupKernel),
            async () => _segments = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, JpegLosslessScan>(SegmentsKernel),
            async () => _emit = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, JpegLosslessScan>(EmitKernel),
            async () => _pack = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int>(PackKernel),
            async () => _total = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(TotalKernel));
    }

    /// <summary>The samples' differences from their predictions.</summary>
    public void Difference(ArrayView<short> planes, ArrayView<short> differences, ArrayView<int> meta, JpegLosslessScan p)
        => _difference(p.Mcus * p.Components, planes, differences, meta, p);

    /// <summary>Counts of the categories, added to the (cleared) symbol counts of the tables.</summary>
    public void Histogram(ArrayView<short> differences, ArrayView<int> hist, JpegLosslessScan p)
        => _histogram((p.Mcus * p.Components + RunSamples - 1) / RunSamples, differences, hist, p);

    /// <summary>Bits of each chunk.</summary>
    public void Lengths(ArrayView<short> differences, ArrayView<int> tabs, ArrayView<int> chunks, JpegLosslessScan p)
        => _lengths(p.Segments * p.ChunksPerSegment, differences, tabs, chunks, p);

    /// <summary>Turn the members of each group into the sums of those before them. A parent's members start a group of their own.</summary>
    public void Group(ArrayView<int> values, ArrayView<int> groups, int parents, int perParent)
        => _group(parents * GroupsOf(perParent), values, groups, perParent, GroupsOf(perParent));

    /// <summary>Starts of the groups and segments, and the number of words in all (<see cref="JpegEncMeta.ScanWords"/>).</summary>
    public void Segments(ArrayView<int> groups, ArrayView<int> segments, ArrayView<int> meta, JpegLosslessScan p) => _segments(1, groups, segments, meta, p);

    /// <summary>Write the codes.</summary>
    public void Emit(ArrayView<short> differences, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> groups, ArrayView<int> segments,
        ArrayView<uint> words, JpegLosslessScan p)
        => _emit(p.Segments * p.ChunksPerSegment, differences, tabs, chunks, groups, segments, words, p);

    /// <summary>Count the file's bytes of each block of words, or (<paramref name="write"/>) put them into the file.</summary>
    public void Pack(ArrayView<uint> words, ArrayView<int> segments, ArrayView<int> blocks, ArrayView<int> groups, ArrayView<byte> output, ArrayView<int> meta,
        int segmentCount, int wordCount, bool write)
        => _pack((wordCount + BlockWords - 1) / BlockWords, words, segments, blocks, groups, output, meta, segmentCount, wordCount, write ? 1 : 0);

    /// <summary>Places of the groups of blocks in the file, and its new length.</summary>
    public void Total(ArrayView<int> groups, ArrayView<int> meta, int groupCount) => _total(1, groups, meta, groupCount);

    /// <summary>Groups for <paramref name="members"/>.</summary>
    public static int GroupsOf(int members) => (members + GroupSize - 1) / GroupSize;

    // =================================================================================================================

    private static int Sample(ArrayView<short> planes, int at, int shift) => (planes[at] & 0xFFFF) >> shift;

    private static void DifferenceKernel(Index1D index, ArrayView<short> planes, ArrayView<short> differences, ArrayView<int> meta, JpegLosslessScan p)
    {
        int i = index.X;
        int mcu = i / p.Components;
        int c = i - mcu * p.Components;
        int y = mcu / p.Width;
        int x = mcu - y * p.Width;
        int component = meta[JpegEncMeta.Scans + p.Scan * JpegEncMeta.ScanStride + JpegEncMeta.SComp + c];
        int at = meta[JpegEncMeta.Comp + component * JpegEncMeta.CompStride + JpegEncMeta.CPlaneOffset] + mcu;
        bool above = y % p.RestartRows != 0;       // a segment's first row does not look at the one above
        int a = 0;
        int b = 0;
        int d = 0;
        if (x > 0) a = Sample(planes, at - 1, p.PointTransform);
        if (above)
        {
            b = Sample(planes, at - p.Width, p.PointTransform);
            if (x > 0) d = Sample(planes, at - p.Width - 1, p.PointTransform);
        }
        int predicted = a;
        if (!above)
        {
            if (x == 0) predicted = p.Middle;
        }
        else if (x == 0)
        {
            predicted = b;
        }
        else
        {
            if (p.Predictor == 2) predicted = b;
            if (p.Predictor == 3) predicted = d;
            if (p.Predictor == 4) predicted = a + b - d;
            if (p.Predictor == 5) predicted = a + ((b - d) >> 1);
            if (p.Predictor == 6) predicted = b + ((a - d) >> 1);
            if (p.Predictor == 7) predicted = (a + b) >> 1;
        }
        differences[i] = (short)(Sample(planes, at, p.PointTransform) - predicted);       // modulo 2^16
    }

    /// <summary>The number of bits of a difference's magnitude; 16 for -32768, which stands for 32768 and has no further bits.</summary>
    private static int Category(int difference)
    {
        int v = difference < 0 ? -difference : difference;
        return 32 - BitOperations.LeadingZeroCount((uint)v);
    }

    private static void Count(ref JpegLosslessCounts n, int bin)
    {
        int word = bin >> 2;
        uint one = 1u << (8 * (bin & 3));
        if (word == 0) n.C0 += one;
        if (word == 1) n.C1 += one;
        if (word == 2) n.C2 += one;
        if (word == 3) n.C3 += one;
        if (word == 4) n.C4 += one;
        if (word == 5) n.C5 += one;
        if (word == 6) n.C6 += one;
        if (word == 7) n.C7 += one;
        if (word == 8) n.C8 += one;
    }

    private static int CountOf(ref JpegLosslessCounts n, int bin)
    {
        int word = bin >> 2;
        uint v = n.C0;
        if (word == 1) v = n.C1;
        if (word == 2) v = n.C2;
        if (word == 3) v = n.C3;
        if (word == 4) v = n.C4;
        if (word == 5) v = n.C5;
        if (word == 6) v = n.C6;
        if (word == 7) v = n.C7;
        if (word == 8) v = n.C8;
        return (int)(v >> (8 * (bin & 3))) & 0xFF;
    }

    private static void HistogramKernel(Index1D index, ArrayView<short> differences, ArrayView<int> hist, JpegLosslessScan p)
    {
        int first = index.X * RunSamples;
        int end = first + RunSamples;
        int all = p.Mcus * p.Components;
        if (end > all) end = all;
        int c = first % p.Components;
        var counts = new JpegLosslessCounts();
        for (int i = first; i < end; i++)
        {
            Count(ref counts, ((p.Tables >> c) & 1) * 17 + Category(differences[i]));
            c++;
            if (c == p.Components) c = 0;
        }
        for (int bin = 0; bin < 34; bin++)
        {
            int n = CountOf(ref counts, bin);
            int table = bin >= 17 ? 1 : 0;
            if (n != 0) Atomic.Add(ref hist[table * JpegEncMeta.HistStride + bin - 17 * table], n);
        }
    }

    private static void LengthsKernel(Index1D index, ArrayView<short> differences, ArrayView<int> tabs, ArrayView<int> chunks, JpegLosslessScan p)
    {
        int chunk = index.X;
        int seg = chunk / p.ChunksPerSegment;
        int segEnd = (seg + 1) * p.Interval;
        if (segEnd > p.Mcus) segEnd = p.Mcus;
        int first = seg * p.Interval + (chunk - seg * p.ChunksPerSegment) * ChunkMcus;
        int end = first + ChunkMcus;
        if (end > segEnd) end = segEnd;             // (the last segment may be shorter: its last chunks are empty)
        int c = 0;
        int bits = 0;
        for (int i = first * p.Components; i < end * p.Components; i++)
        {
            int category = Category(differences[i]);
            bits += tabs[((p.Tables >> c) & 1) * JpegEncMeta.TabStride + JpegEncMeta.TabCodes + category] >> 16;
            if (category < 16) bits += category;
            c++;
            if (c == p.Components) c = 0;
        }
        chunks[chunk] = bits;
    }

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

    private static void SegmentsKernel(Index1D _, ArrayView<int> groups, ArrayView<int> segments, ArrayView<int> meta, JpegLosslessScan p)
    {
        int start = 0;
        for (int s = 0; s < p.Segments; s++)
        {
            int word = 0;
            int bit = 0;
            for (int g = 0; g < p.GroupsPerSegment; g++)
            {
                int at = (s * p.GroupsPerSegment + g) * GroupStride;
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

    private static void EmitKernel(Index1D index, ArrayView<short> differences, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> groups,
        ArrayView<int> segments, ArrayView<uint> words, JpegLosslessScan p)
    {
        int chunk = index.X;
        int seg = chunk / p.ChunksPerSegment;
        int inside = chunk - seg * p.ChunksPerSegment;
        int segEnd = (seg + 1) * p.Interval;
        if (segEnd > p.Mcus) segEnd = p.Mcus;
        int i = seg * p.Interval + inside * ChunkMcus;
        int end = i + ChunkMcus;
        if (end > segEnd) end = segEnd;
        i *= p.Components;
        end *= p.Components;
        segEnd *= p.Components;

        int group = (seg * p.GroupsPerSegment + inside / GroupSize) * GroupStride;
        int bit = groups[group + 2] + chunks[chunk];
        int word = groups[group + 1] + (bit >> 5);
        int filled = bit & 31;
        bool mine = filled == 0;                     // a word belongs to the chunk that has its first bit
        uint current = 0;
        int c = 0;
        bool go = i < end;
        while (go)
        {
            bool last = i >= segEnd;
            uint value = 0;
            int size = 0;
            if (last)
            {
                size = (8 - (filled & 7)) & 7;       // the segment's last byte is filled with ones
                value = (1u << size) - 1u;
            }
            else
            {
                int d = differences[i];
                int category = Category(d);
                int code = tabs[((p.Tables >> c) & 1) * JpegEncMeta.TabStride + JpegEncMeta.TabCodes + category];
                int extra = category < 16 ? category : 0;
                int low = d < 0 ? d - 1 : d;
                size = (code >> 16) + extra;         // at most 16 + 15
                value = ((uint)(code & 0xFFFF) << extra) | ((uint)low & ((1u << extra) - 1u));
            }
            int space = 32 - filled;
            bool full = size >= space;
            if (full) current |= value >> (size - space);
            else current |= value << (space - size);
            if (mine & (full | last)) words[word] = current;
            if (full)
            {
                filled = size - space;
                current = filled > 0 ? value << (32 - filled) : 0u;
                word++;
                mine = true;
            }
            else
            {
                filled += size;
            }
            bool beyond = i >= end;                  // the code of a following chunk
            i++;
            c++;
            if (c == p.Components) c = 0;
            go = !last & !(beyond & full);
            if ((i >= end) & (!mine | (filled == 0))) go = false;
        }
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

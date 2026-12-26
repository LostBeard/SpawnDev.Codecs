// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Lossless JPEG files (T.81's process 14, SOF3): prediction from the neighbours and Huffman coding of the differences. The files are
// the same byte for byte as those of libjpeg-turbo (jclossls.c, jclhuff.c), but nothing here runs one sample after the other: the
// source is at hand, so every difference is known at once, and with the lengths of the codes added up every code's place in the file.
//
//   Difference  (1 thread / sample)            the sample minus its prediction, in the order of the scan.
//   Histogram   (1 thread / 64 samples)        how often each category occurs; JpegScanEncoderKernels makes the tables from it.
//   Lengths     (1 thread / chunk of 64 MCUs)  bits of the chunk.
//   Emit        (1 thread / chunk)             the codes, in 32-bit words (see JpegBitPackerKernels for the stages in between and after).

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
    /// <summary>Samples a thread of the histogram counts.</summary>
    public const int RunSamples = 64;

    private Action<Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>, JpegLosslessScan> _difference = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, JpegLosslessScan> _histogram = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegLosslessScan> _lengths = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, JpegLosslessScan> _emit = null!;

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
            async () => _emit = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, JpegLosslessScan>(EmitKernel));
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

    /// <summary>Write the codes.</summary>
    public void Emit(ArrayView<short> differences, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> groups, ArrayView<uint> words, JpegLosslessScan p)
        => _emit(p.Segments * p.ChunksPerSegment, differences, tabs, chunks, groups, words, p);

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

    private static void EmitKernel(Index1D index, ArrayView<short> differences, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> groups,
        ArrayView<uint> words, JpegLosslessScan p)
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

        var w = JpegWordWriter.At(chunks, groups, chunk, p.ChunksPerSegment, p.GroupsPerSegment);
        int c = 0;
        bool go = i < end;
        while (go)
        {
            bool last = i >= segEnd;
            uint value = 0;
            int size = 0;
            if (last)
            {
                size = (8 - (w.Filled & 7)) & 7;       // the segment's last byte is filled with ones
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
            bool full = JpegWordWriter.Put(ref w, words, value, size, last);
            bool beyond = i >= end;                  // the code of a following chunk
            i++;
            c++;
            if (c == p.Components) c = 0;
            go = !last & !(beyond & full);
            if ((i >= end) & ((w.Mine == 0) | (w.Filled == 0))) go = false;
        }
    }
}

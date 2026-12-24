// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Huffman coding of a scan of blocks with many threads, for scans with long stretches between restart markers. JpegScanEncoderKernels and JpegEncoderKernels code a
// restart segment with one thread; the codes here are the same, bit for bit. All coefficients are at hand, so a thread can begin anywhere if it knows what the blocks
// before leave behind. A segment is cut into chunks of a few MCUs, one thread each:
//
//   Sequential scans and scans of DC values: the DC value of each component's last block before the chunk, which is in the MCU before.
//
//   Progressive scans of AC coefficients: a run of blocks that end without a further coefficient is one code, and in refinement scans it is followed by the correction
//   bits of all its blocks. A run ends for certain at a block with a new coefficient. So a thread begins at the first such block of its chunk (or at the start of the
//   segment) and goes on until it reaches one behind its chunk; a chunk without such a block has nothing of its own. "Classify" finds these blocks beforehand and marks
//   the chunks in which nothing at all is coded, which a run passes in one step.
//
//   Classify  (1 thread / chunk)   AC scans: for each block the last new coefficient and the number of correction bits behind it.
//   Count     (1 thread / chunk)   how often each symbol occurs; JpegScanEncoderKernels makes the tables from it.
//   Lengths   (1 thread / chunk)   bits of the chunk.
//   Emit      (1 thread / chunk)   the codes, in 32-bit words (see JpegBitPackerKernels for the stages in between and after).
//
// A thread codes one symbol with its extra bits, or up to 16 correction bits, in each step of its loop: the one that counts and the one that writes take the same steps.
//
// Only pictures in which thousands of blocks in succession have correction bits and nothing new (a pattern repeated without the least change) would keep one thread busy
// for long: Lengths gives up then (JpegEncMeta.LongRuns), and the scan is coded by one thread in several launches.

using System.Numerics;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>What the kernels for coding a scan with many threads need to know about it.</summary>
public struct JpegParallelScan
{
    /// <summary>Number of the scan in the metadata block.</summary>
    public int Scan;
    /// <summary>JpegEncMeta.SKind: 0 sequential, 1 DC first, 2 DC refinement, 3 AC first, 4 AC refinement.</summary>
    public int Kind;
    /// <summary>Components of the scan.</summary>
    public int Components;
    /// <summary>MCUs in a row.</summary>
    public int McusX;
    /// <summary>MCUs of the scan (blocks, in a scan of one component).</summary>
    public int Mcus;
    /// <summary>MCUs of a restart segment (all of them when there are no restart markers).</summary>
    public int Interval;
    /// <summary>Restart segments.</summary>
    public int Segments;
    /// <summary>MCUs of a chunk.</summary>
    public int ChunkMcus;
    /// <summary>Chunks of a segment.</summary>
    public int ChunksPerSegment;
    /// <summary>Groups of chunks of a segment.</summary>
    public int GroupsPerSegment;
    /// <summary>First and last coefficient.</summary>
    public int Ss, Se;
    /// <summary>Bits left out at the bottom.</summary>
    public int Al;
    /// <summary>AC scans: the component's first coefficient in the coefficient buffer.</summary>
    public int Coefs;
    /// <summary>AC scans: the Huffman table.</summary>
    public int Table;
}

/// <summary>Loads and launches the kernels that code a scan of blocks with many threads.</summary>
internal sealed class JpegParallelEncoderKernels
{
    /// <summary>Blocks one thread of Lengths looks at behind its chunk, one by one, before it gives up.</summary>
    public const int MaxWalk = 4096;
    /// <summary>The longest run of blocks a code can have.</summary>
    private const int MaxRun = 0x7FFF;
    /// <summary>A run is written when it has more correction bits than this (jcphuff.c: MAX_CORR_BITS - DCTSIZE2 + 1).</summary>
    private const int MaxCorrections = 1000 - 64 + 1;

    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegParallelScan> _classify = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegParallelScan> _count = null!, _countRuns = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, JpegParallelScan> _lengths = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, JpegParallelScan> _lengthsRuns = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, JpegParallelScan> _emit = null!, _emitRuns = null!;

    private readonly Accelerator _accelerator;
    private Task? _sequentialLoad, _countLoad, _runsLoad;

    public JpegParallelEncoderKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load the kernels for sequential scans and scans of DC values, once.</summary>
    public Task EnsureSequentialAsync()
    {
        var a = _accelerator;
        return KernelLoadBatch.Once(ref _sequentialLoad, a,
            async () => _lengths = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, JpegParallelScan>(LengthsKernel),
            async () => _emit = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, JpegParallelScan>(EmitKernel));
    }

    /// <summary>Load the kernel that counts the symbols of such scans, once: files with the usual tables do without it.</summary>
    public Task EnsureCountAsync()
    {
        var a = _accelerator;
        return KernelLoadBatch.Once(ref _countLoad, a,
            async () => _count = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegParallelScan>(CountKernel));
    }

    /// <summary>Load the kernels for progressive scans of AC coefficients, once.</summary>
    public Task EnsureRunsAsync()
    {
        var a = _accelerator;
        return KernelLoadBatch.Once(ref _runsLoad, a,
            async () => _classify = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegParallelScan>(ClassifyKernel),
            async () => _countRuns = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, JpegParallelScan>(CountRunsKernel),
            async () => _lengthsRuns = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, JpegParallelScan>(LengthsRunsKernel),
            async () => _emitRuns = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, JpegParallelScan>(EmitRunsKernel));
    }

    /// <summary>Whether <paramref name="kind"/> is a scan of AC coefficients: it needs <see cref="Classify"/> first.</summary>
    public static bool HasRuns(int kind) => kind >= 3;

    /// <summary>Ints of the buffer that <see cref="Classify"/> fills: one for each block, one for each chunk.</summary>
    public static long InfoInts(JpegParallelScan p) => (long)p.Mcus + p.Segments * p.ChunksPerSegment;

    /// <summary>AC scans: what each block has to code.</summary>
    public void Classify(ArrayView<short> coefs, ArrayView<int> info, ArrayView<int> meta, JpegParallelScan p)
        => _classify(p.Segments * p.ChunksPerSegment, coefs, info, meta, p);

    /// <summary>Add the symbols of the scan to the (cleared) counts.</summary>
    public void Count(ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> info, ArrayView<int> hist, JpegParallelScan p)
    {
        int chunks = p.Segments * p.ChunksPerSegment;
        if (HasRuns(p.Kind)) _countRuns(chunks, coefs, info, hist, p);
        else _count(chunks, coefs, meta, hist, p);
    }

    /// <summary>Bits of each chunk.</summary>
    public void Lengths(ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> info, ArrayView<int> tabs, ArrayView<int> chunks, JpegParallelScan p)
    {
        int n = p.Segments * p.ChunksPerSegment;
        if (HasRuns(p.Kind)) _lengthsRuns(n, coefs, info, tabs, chunks, meta, p);
        else _lengths(n, coefs, meta, tabs, chunks, p);
    }

    /// <summary>Write the codes.</summary>
    public void Emit(ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> info, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> groups,
        ArrayView<uint> words, JpegParallelScan p)
    {
        int n = p.Segments * p.ChunksPerSegment;
        if (HasRuns(p.Kind)) _emitRuns(n, coefs, info, tabs, chunks, groups, words, p);
        else _emit(n, coefs, meta, tabs, chunks, groups, words, p);
    }

    /// <summary>Bits of a magnitude.</summary>
    private static int Category(int magnitude) => 32 - BitOperations.LeadingZeroCount((uint)magnitude);

    /// <summary>The code of a symbol and the extra bits behind it, as one number of <paramref name="size"/> bits (at most 31).</summary>
    private static uint Code(ArrayView<int> tabs, int table, int symbol, int extra, int extraSize, out int size)
    {
        int code = 0;
        if (symbol >= 0) code = tabs[table * JpegEncMeta.TabStride + JpegEncMeta.TabCodes + symbol];
        size = (code >> 16) + extraSize;
        return ((uint)(code & 0xFFFF) << extraSize) | ((uint)extra & ((1u << extraSize) - 1u));
    }

    // =================================================================================================================
    // Sequential scans, and the DC values of progressive files
    // =================================================================================================================

    /// <summary>A place between two codes, and the code before it.</summary>
    private struct Place
    {
        /// <summary>The MCU, and the ones where the chunk and the segment end.</summary>
        public int Mcu, OwnEnd, End;
        /// <summary>Component of the scan, block of its part of the MCU.</summary>
        public int Member, Bx, By;
        /// <summary>Next coefficient (0 = the block has not begun) and the zeros before it.</summary>
        public int K, Zeros;
        /// <summary>The block's coefficients, or -1: a block that only fills the MCU up.</summary>
        public int Block;
        /// <summary>The DC values of the components' last blocks.</summary>
        public int Dc0, Dc1, Dc2, Dc3;
        /// <summary>The component.</summary>
        public int H, V, Width, Height, Coefs, DcTable, AcTable;
        /// <summary>The code: table and symbol (-1 = none), extra bits and their number.</summary>
        public int Table, Symbol, Extra, ExtraSize;
    }

    private static void Component(ref Place at, ArrayView<int> meta, int member, JpegParallelScan p)
    {
        int c = JpegEncMeta.Comp + meta[JpegEncMeta.Scans + p.Scan * JpegEncMeta.ScanStride + JpegEncMeta.SComp + member] * JpegEncMeta.CompStride;
        at.H = 1;
        at.V = 1;
        if (p.Components > 1)
        {
            at.H = meta[c + JpegEncMeta.CH];
            at.V = meta[c + JpegEncMeta.CV];
        }
        at.Width = meta[c + JpegEncMeta.CWidthInBlocks];
        at.Height = meta[c + JpegEncMeta.CHeightInBlocks];
        at.Coefs = meta[c + JpegEncMeta.CCoefOffset];
        at.DcTable = meta[c + JpegEncMeta.CDcTbl];
        at.AcTable = 2 + meta[c + JpegEncMeta.CAcTbl];
    }

    /// <summary>Where the coefficients of a block of the loaded component are, or -1 when the picture does not have it.</summary>
    private static int BlockAt(ref Place at, int mcu, int bx, int by, int mcusX)
    {
        int row = mcu / mcusX;
        int col = mcu - row * mcusX;
        row = row * at.V + by;
        col = col * at.H + bx;
        return (row < at.Height) & (col < at.Width) ? at.Coefs + (row * at.Width + col) * 64 : -1;
    }

    private static void SetDc(ref Place at, int member, int dc)
    {
        if (member == 0) at.Dc0 = dc;
        if (member == 1) at.Dc1 = dc;
        if (member == 2) at.Dc2 = dc;
        if (member == 3) at.Dc3 = dc;
    }

    /// <summary>The start of a chunk. False when it is empty.</summary>
    private static bool Begin(ref Place at, int chunk, ArrayView<short> coefs, ArrayView<int> meta, JpegParallelScan p)
    {
        int seg = chunk / p.ChunksPerSegment;
        int first = seg * p.Interval;
        at.End = first + p.Interval;
        if (at.End > p.Mcus) at.End = p.Mcus;
        at.Mcu = first + (chunk - seg * p.ChunksPerSegment) * p.ChunkMcus;
        at.OwnEnd = at.Mcu + p.ChunkMcus;
        if (at.OwnEnd > at.End) at.OwnEnd = at.End;
        bool any = at.Mcu < at.End;
        if (any & (at.Mcu > first))
        {
            for (int member = 0; member < p.Components; member++)
            {
                Component(ref at, meta, member, p);
                // the last block the picture has in the MCU before (it always has the first)
                int t = at.H * at.V - 1;
                int block = -1;
                while (block < 0)
                {
                    int by = t / at.H;
                    block = BlockAt(ref at, at.Mcu - 1, t - by * at.H, by, p.McusX);
                    t--;
                    if (t < 0) block = block < 0 ? at.Coefs : block;
                }
                SetDc(ref at, member, coefs[block] >> p.Al);
            }
        }
        return any;
    }

    /// <summary>Go on by one code.</summary>
    private static void Next(ref Place at, ArrayView<short> coefs, ArrayView<int> meta, JpegParallelScan p)
    {
        bool blockEnds = false;
        if (at.K == 0)
        {
            Component(ref at, meta, at.Member, p);
            at.Block = BlockAt(ref at, at.Mcu, at.Bx, at.By, p.McusX);
            int before = at.Dc0;
            if (at.Member == 1) before = at.Dc1;
            if (at.Member == 2) before = at.Dc2;
            if (at.Member == 3) before = at.Dc3;
            int dc = before;                             // a block that fills up repeats the one before
            if (at.Block >= 0) dc = coefs[at.Block] >> p.Al;
            SetDc(ref at, at.Member, dc);
            if (p.Kind == 2)
            {
                at.Symbol = -1;
                at.Extra = dc;
                at.ExtraSize = 1;
            }
            else
            {
                int d = dc - before;
                int n = Category(d < 0 ? -d : d);
                at.Table = at.DcTable;
                at.Symbol = n;
                at.Extra = d < 0 ? d - 1 : d;
                at.ExtraSize = n;
            }
            blockEnds = p.Kind != 0;
            at.K = 1;
            at.Zeros = 0;
        }
        else
        {
            int k = at.K;
            int zeros = at.Zeros;
            int v = 0;
            bool look = (at.Block >= 0) & (k < 64);
            while (look)
            {
                v = coefs[at.Block + k];
                if (v == 0)
                {
                    zeros++;
                    k++;
                }
                look = (v == 0) & (k < 64);
            }
            at.Table = at.AcTable;
            at.ExtraSize = 0;
            at.Extra = 0;
            if (v == 0)
            {
                at.Symbol = 0;                           // nothing more in this block
                blockEnds = true;
            }
            else if (zeros > 15)
            {
                at.Symbol = 0xF0;
                at.K = k;
                at.Zeros = zeros - 16;
            }
            else
            {
                int n = Category(v < 0 ? -v : v);
                at.Symbol = (zeros << 4) + n;
                at.Extra = v < 0 ? v - 1 : v;
                at.ExtraSize = n;
                at.K = k + 1;
                at.Zeros = 0;
                blockEnds = k == 63;
            }
        }
        if (blockEnds)
        {
            at.K = 0;
            at.Bx++;
            if (at.Bx == at.H)
            {
                at.Bx = 0;
                at.By++;
                if (at.By == at.V)
                {
                    at.By = 0;
                    at.Member++;
                    if (at.Member == p.Components)
                    {
                        at.Member = 0;
                        at.Mcu++;
                    }
                }
            }
        }
    }

    private static void CountKernel(Index1D index, ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> hist, JpegParallelScan p)
    {
        var at = new Place();
        bool go = Begin(ref at, index.X, coefs, meta, p);
        while (go)
        {
            Next(ref at, coefs, meta, p);
            if (at.Symbol >= 0) Atomic.Add(ref hist[at.Table * JpegEncMeta.HistStride + at.Symbol], 1);
            go = at.Mcu < at.OwnEnd;
        }
    }

    private static void LengthsKernel(Index1D index, ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> tabs, ArrayView<int> chunks, JpegParallelScan p)
    {
        var at = new Place();
        bool go = Begin(ref at, index.X, coefs, meta, p);
        int bits = 0;
        while (go)
        {
            Next(ref at, coefs, meta, p);
            Code(tabs, at.Table, at.Symbol, at.Extra, at.ExtraSize, out int size);
            bits += size;
            go = at.Mcu < at.OwnEnd;
        }
        chunks[index.X] = bits;
    }

    private static void EmitKernel(Index1D index, ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> groups,
        ArrayView<uint> words, JpegParallelScan p)
    {
        var at = new Place();
        bool go = Begin(ref at, index.X, coefs, meta, p);
        var w = JpegWordWriter.At(chunks, groups, index.X, p.ChunksPerSegment, p.GroupsPerSegment);
        while (go)
        {
            bool last = at.Mcu >= at.End;
            bool beyond = at.Mcu >= at.OwnEnd;           // the code of a following chunk
            int size = (8 - (w.Filled & 7)) & 7;         // the segment's last byte is filled with ones
            uint value = (1u << size) - 1u;
            if (!last)
            {
                Next(ref at, coefs, meta, p);
                value = Code(tabs, at.Table, at.Symbol, at.Extra, at.ExtraSize, out size);
            }
            bool full = JpegWordWriter.Put(ref w, words, value, size, last);
            go = !last & !(beyond & full);
            if ((at.Mcu >= at.OwnEnd) & ((w.Mine == 0) | (w.Filled == 0))) go = false;
        }
    }

    // =================================================================================================================
    // AC coefficients of progressive files
    // =================================================================================================================

    /// <summary>What comes next: a block, a code in a block with new coefficients, a run of blocks that begins at the block, correction bits of the run.</summary>
    private const int AtBlock = 0, InBlock = 1, AtRun = 2, InRun = 3;

    /// <summary>A place between two codes, and the code before it.</summary>
    private struct RunPlace
    {
        /// <summary>The block, and the ones where the chunk and the segment begin and end.</summary>
        public int Block, OwnEnd, End, First, FirstChunk;
        public int Phase;
        /// <summary>Next coefficient, the zeros before it, the block's last new coefficient, the first coefficient whose correction bit is not written yet.</summary>
        public int K, Zeros, Last, Open;
        /// <summary>The last block of the run.</summary>
        public int RunEnd;
        /// <summary>Correction bits to be written: of which block, which coefficients.</summary>
        public int BitsBlock, Bits, BitsEnd;
        /// <summary>Blocks passed one by one in runs.</summary>
        public int Walk;
        /// <summary>The code: symbol (-1 = none), extra bits and their number.</summary>
        public int Symbol, Extra, ExtraSize;
    }

    private static int Magnitude(int v, int al) => (v < 0 ? -v : v) >> al;

    /// <summary>
    /// For each block the last coefficient that is new in this scan (Ss - 1 = none), and from bit 8 on the number of correction bits behind it. For each chunk, behind the
    /// blocks: 1 = no new coefficient and no correction bit in it.
    /// </summary>
    private static void ClassifyKernel(Index1D index, ArrayView<short> coefs, ArrayView<int> info, ArrayView<int> meta, JpegParallelScan p)
    {
        if (index.X == 0) meta[JpegEncMeta.LongRuns] = 0;
        int seg = index.X / p.ChunksPerSegment;
        int segEnd = (seg + 1) * p.Interval;
        if (segEnd > p.Mcus) segEnd = p.Mcus;
        int first = seg * p.Interval + (index.X - seg * p.ChunksPerSegment) * p.ChunkMcus;
        int end = first + p.ChunkMcus;
        if (end > segEnd) end = segEnd;
        int blank = 1;
        for (int b = first; b < end; b++)
        {
            int last = p.Ss - 1;
            int bits = 0;
            for (int k = p.Ss; k <= p.Se; k++)
            {
                int m = Magnitude(coefs[p.Coefs + b * 64 + k], p.Al);
                if ((m == 1) | ((p.Kind == 3) & (m > 0)))
                {
                    last = k;
                    bits = 0;
                }
                else if (m > 1)
                {
                    bits++;
                }
            }
            info[b] = last | (bits << 8);
            if ((last >= p.Ss) | (bits > 0)) blank = 0;
        }
        info[p.Mcus + index.X] = blank;
    }

    private static bool HasNew(ArrayView<int> info, int block, int ss) => (info[block] & 0xFF) >= ss;

    /// <summary>The first place that is a chunk's own. False when it has none.</summary>
    private static bool BeginRuns(ref RunPlace at, int chunk, ArrayView<int> info, JpegParallelScan p)
    {
        int seg = chunk / p.ChunksPerSegment;
        at.First = seg * p.Interval;
        at.FirstChunk = seg * p.ChunksPerSegment;
        at.End = at.First + p.Interval;
        if (at.End > p.Mcus) at.End = p.Mcus;
        at.Block = at.First + (chunk - at.FirstChunk) * p.ChunkMcus;
        at.OwnEnd = at.Block + p.ChunkMcus;
        if (at.OwnEnd > at.End) at.OwnEnd = at.End;
        bool search = (at.Block < at.OwnEnd) & (at.Block > at.First);
        while (search)
        {
            if (HasNew(info, at.Block, p.Ss)) search = false;
            else at.Block++;
            if (at.Block >= at.OwnEnd) search = false;
        }
        return at.Block < at.OwnEnd;
    }

    /// <summary>Whether everything that is the chunk's own is coded.</summary>
    private static bool Past(ref RunPlace at, ArrayView<int> info, JpegParallelScan p)
    {
        bool past = false;
        if ((at.Phase == AtBlock) & (at.Bits >= at.BitsEnd) & (at.Block >= at.OwnEnd))
        {
            past = at.Block >= at.End;
            if (!past) past = HasNew(info, at.Block, p.Ss);
        }
        return past;
    }

    private static bool AtSegmentEnd(ref RunPlace at) => (at.Phase == AtBlock) & (at.Bits >= at.BitsEnd) & (at.Block >= at.End);

    /// <summary>1 when a run can pass the chunk that begins at <paramref name="block"/> in one step.</summary>
    private static int CanPass(ref RunPlace at, ArrayView<int> info, int block, JpegParallelScan p)
    {
        int inside = block - at.First;
        int chunk = inside / p.ChunkMcus;
        int pass = 0;
        if ((chunk * p.ChunkMcus == inside) & (block + p.ChunkMcus <= at.End)) pass = info[p.Mcus + at.FirstChunk + chunk];
        return pass;
    }

    /// <summary>Go on by one step: at most one code or up to 16 correction bits.</summary>
    private static void NextOfRuns(ref RunPlace at, ArrayView<short> coefs, ArrayView<int> info, JpegParallelScan p)
    {
        at.Symbol = -1;
        at.Extra = 0;
        at.ExtraSize = 0;
        if (at.Bits < at.BitsEnd)
        {
            int block = p.Coefs + at.BitsBlock * 64;
            bool more = true;
            while (more)
            {
                int m = Magnitude(coefs[block + at.Bits], p.Al);
                if (m > 1)
                {
                    at.Extra = (at.Extra << 1) | (m & 1);
                    at.ExtraSize++;
                }
                at.Bits++;
                more = (at.Bits < at.BitsEnd) & (at.ExtraSize < 16);
            }
        }
        else if (at.Phase == AtBlock)
        {
            at.Last = info[at.Block] & 0xFF;
            at.K = p.Ss;
            at.Open = p.Ss;
            at.Zeros = 0;
            at.Phase = at.Last >= p.Ss ? InBlock : AtRun;
        }
        else if (at.Phase == InBlock)
        {
            int block = p.Coefs + at.Block * 64;
            int k = at.K;
            int zeros = at.Zeros;
            int v = 0;
            int m = 0;
            bool look = true;
            while (look)
            {
                v = coefs[block + k];
                m = Magnitude(v, p.Al);
                if (m == 0) zeros++;
                // a coefficient of an earlier scan only has a correction bit; but 16 zeros before it are written first
                look = (m == 0) | ((p.Kind == 4) & (m > 1) & (zeros < 16));
                if (look) k++;
            }
            if (p.Kind == 4)
            {
                at.BitsBlock = at.Block;
                at.Bits = at.Open;
                at.BitsEnd = k;
            }
            if (zeros > 15)
            {
                at.Symbol = 0xF0;
                at.Zeros = zeros - 16;
                at.K = k;
                at.Open = k;
            }
            else
            {
                int n = 1;
                at.Extra = v < 0 ? 0 : 1;
                if (p.Kind == 3)
                {
                    n = Category(m);
                    at.Extra = v < 0 ? ~m : m;
                }
                at.ExtraSize = n;
                at.Symbol = (zeros << 4) + n;
                at.Zeros = 0;
                at.K = k + 1;
                at.Open = k + 1;
                if (k == at.Last)
                {
                    at.Phase = AtRun;
                    if (k == p.Se)
                    {
                        at.Phase = AtBlock;
                        at.Block++;
                    }
                }
            }
        }
        else if (at.Phase == AtRun)
        {
            int b = at.Block;
            int run = 1;
            int bits = info[b] >> 8;
            bool more = true;
            while (more)
            {
                more = false;
                if ((b + 1 < at.End) & (run < MaxRun) & (bits <= MaxCorrections))
                {
                    int pass = 0;
                    if (run + p.ChunkMcus < MaxRun) pass = CanPass(ref at, info, b + 1, p);
                    if (pass != 0)
                    {
                        b += p.ChunkMcus;
                        run += p.ChunkMcus;
                        more = true;
                    }
                    else
                    {
                        int next = info[b + 1];
                        if ((next & 0xFF) < p.Ss)
                        {
                            b++;
                            run++;
                            bits += next >> 8;
                            at.Walk++;
                            more = at.Walk <= MaxWalk;
                        }
                    }
                }
            }
            int n = Category(run) - 1;
            at.Symbol = n << 4;
            at.Extra = run;
            at.ExtraSize = n;
            at.RunEnd = b;
            at.Phase = InRun;
            if (bits == 0)
            {
                at.Phase = AtBlock;
                at.Block = b + 1;
            }
        }
        else
        {
            // the correction bits of one block of the run after the other
            int pass = 0;
            if (at.Block + p.ChunkMcus - 1 <= at.RunEnd) pass = CanPass(ref at, info, at.Block, p);
            if (pass != 0)
            {
                at.Block += p.ChunkMcus;
            }
            else
            {
                int known = info[at.Block];
                if (known >> 8 != 0)
                {
                    at.BitsBlock = at.Block;
                    at.Bits = (known & 0xFF) + 1;
                    at.BitsEnd = p.Se + 1;
                }
                at.Block++;
            }
            if (at.Block > at.RunEnd) at.Phase = AtBlock;
        }
    }

    private static void CountRunsKernel(Index1D index, ArrayView<short> coefs, ArrayView<int> info, ArrayView<int> hist, JpegParallelScan p)
    {
        var at = new RunPlace();
        bool go = BeginRuns(ref at, index.X, info, p);
        while (go)
        {
            NextOfRuns(ref at, coefs, info, p);
            if (at.Symbol >= 0) Atomic.Add(ref hist[p.Table * JpegEncMeta.HistStride + at.Symbol], 1);
            go = !Past(ref at, info, p) & (at.Walk <= MaxWalk);
        }
    }

    private static void LengthsRunsKernel(Index1D index, ArrayView<short> coefs, ArrayView<int> info, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> meta,
        JpegParallelScan p)
    {
        var at = new RunPlace();
        bool go = BeginRuns(ref at, index.X, info, p);
        int bits = 0;
        while (go)
        {
            NextOfRuns(ref at, coefs, info, p);
            Code(tabs, p.Table, at.Symbol, at.Extra, at.ExtraSize, out int size);
            bits += size;
            go = !Past(ref at, info, p) & (at.Walk <= MaxWalk);
        }
        chunks[index.X] = bits;
        if (at.Walk > MaxWalk) meta[JpegEncMeta.LongRuns] = 1;
    }

    private static void EmitRunsKernel(Index1D index, ArrayView<short> coefs, ArrayView<int> info, ArrayView<int> tabs, ArrayView<int> chunks, ArrayView<int> groups,
        ArrayView<uint> words, JpegParallelScan p)
    {
        var at = new RunPlace();
        bool go = BeginRuns(ref at, index.X, info, p);
        var w = JpegWordWriter.At(chunks, groups, index.X, p.ChunksPerSegment, p.GroupsPerSegment);
        bool past = false;
        while (go)
        {
            bool last = AtSegmentEnd(ref at);
            bool beyond = past;                          // the code of a following chunk
            int size = (8 - (w.Filled & 7)) & 7;         // the segment's last byte is filled with ones
            uint value = (1u << size) - 1u;
            if (!last)
            {
                at.Walk = 0;                             // (Lengths has seen to it that no run is too long)
                NextOfRuns(ref at, coefs, info, p);
                value = Code(tabs, p.Table, at.Symbol, at.Extra, at.ExtraSize, out size);
            }
            bool full = JpegWordWriter.Put(ref w, words, value, size, last);
            if (!past) past = Past(ref at, info, p);
            go = !last & !(beyond & full);
            if (past & ((w.Mine == 0) | (w.Filled == 0))) go = false;
        }
    }
}

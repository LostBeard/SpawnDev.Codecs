// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Huffman decoding of a scan without restart markers on many threads. Nearly every JPEG file is one: cameras, phones and web
// tools write no restart markers, so nothing in the file says where a second thread could begin.
//
// The data is cut into parts of some hundred bytes, one thread each. A thread that begins in the middle of a code reads
// nonsense at first, but variable-length codes find back: after some symbols it reads the same codes as a decoder that came
// from the front ("self-synchronization"; used for JPEG by Klein & Wiseman, "Parallel Huffman Decoding with Applications to
// JPEG Files", 2003, and on GPUs by Weissenberger & Schmidt, 2018 and 2021). The kernels are our own:
//
//   Sync     (1 thread / part) decodes a part from a guess, without output, and notes where it ends: how many bits into the
//            next part, which block of the MCU and which coefficient comes next, and how many blocks ended in the part. Then
//            rounds: a part whose predecessor ended elsewhere than the part began is decoded again from there. When a round
//            changes nothing, every part begins where the one before ends, which is what one thread would have decoded: by
//            induction from the first part, whose beginning is no guess.
//   Count    (1 thread / group of parts) and Prefix (1 thread): the blocks that end before each group.
//   Write    (1 thread / part) decodes once more, now with the block each symbol belongs to, and stores the coefficients; DC as
//            the difference the file has.
//   Dc       (1 thread / group of MCUs and component) sums the differences, and after Prefix makes them the DC values.
//
// Works for sequential scans, for the first scans of a progressive file (DC, and AC bands: a block that an end-of-band run
// covers has no bits, so the run only adds to the number of blocks), and for lossless files, whose "blocks" are samples of one
// DC code each. A refinement scan's bits depend on the coefficients that are there already: those stay with one thread
// (JpegKernels.DecodeScan).
//
// Components that use the same tables look the same from the inside: a thread that takes blue for red reads the same codes and
// would never notice. So the parts agree on the place in the shortest repeating sequence of tables only (RGB files and most
// lossless ones: a sequence of one), and the component follows from the number of blocks before.
//
// Simulated for 14 files (a photo at qualities 50 to 95, frames of video at 352x288 and 2560x1440, screens with text, a flat
// picture) with 128 bytes a part: photos settle after 1 to 10 rounds, and all rounds together decode 2 to 2.8 times the data; a
// 1920x1080 screen takes up to 35 rounds and 4.5 times. Rounds with few parts left cost next to nothing. The DC scans of
// progressive photos settle in 3 or 4 rounds; in a drawn picture whose DC codes are all alike it took more than 100, because
// nothing there tells one component from another.
//
// Damage: whatever is irregular on the way that counts (a bit pattern that is no code, a run out of the block, 0xFF without its
// zero, too few blocks, bits past the end) only raises a flag, and the caller decodes the file with the one-thread path, which
// alone decides what is wrong with it. So both ways report the same errors.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>Where a part's thread is in the data, and what its last symbol was.</summary>
internal struct JpegPartState
{
    /// <summary>The next byte, the end of the data, and the first byte of the next part.</summary>
    public int Pos, End, Limit;
    /// <summary>Bit buffer: the low <see cref="Cnt"/> bits are valid, the newest lowest.</summary>
    public uint Buf;
    /// <summary>Valid bits in <see cref="Buf"/>.</summary>
    public int Cnt;
    /// <summary>Bits loaded from behind the part: the part is done when no others are left, and those already used are the next one's beginning.</summary>
    public int Over;
    /// <summary>1 when a 0xFF without its zero ended the data.</summary>
    public int Odd;
    /// <summary>What comes next: the block's place in the sequence of tables, and the coefficient in zigzag order.</summary>
    public int Turn, K;
    /// <summary>The last symbol: the coefficient it gave (-1: none) and its value, the blocks that ended with it, 1 when it cannot be.</summary>
    public int At, Value, Ended, Bad;
}

/// <summary>Loads and launches the kernels that decode a scan without restart markers on many threads.</summary>
internal sealed class JpegParallelKernels : IDisposable
{
    /// <summary>Parts one launch covers, and the part size a scan starts with; larger scans get larger parts, up to <see cref="MaxPartBytes"/>.</summary>
    public const int PartsPerDispatch = 16384, MinPartBytes = 128, MaxPartBytes = 1024;
    /// <summary>Rounds after which a scan that does not settle is left to the one-thread path.</summary>
    public const int MaxRounds = 256;
    /// <summary>Rounds queued before the host looks whether one changed nothing: the first time, and at most.</summary>
    private const int FirstBatch = 4, RoundFlags = 16;
    /// <summary>Parts whose blocks are counted together, and MCUs whose DC differences are summed by one thread.</summary>
    private const int PartGroup = 128, DcGroup = 64;

    // ---- the plan: what the kernels need to know about each scan, written by the host once a file ----
    internal const int PlanStride = 96;
    /// <summary>First byte and end of the data, bytes of a part, number of parts, blocks of an MCU, MCUs in a row, blocks of the scan.</summary>
    internal const int First = 0, End = 1, PartBytes = 2, Parts = 3, McuBlocks = 4, McusX = 5, TotalBlocks = 6;
    /// <summary>First and last coefficient, the shift of the values, 1 when end-of-band runs exist.</summary>
    internal const int Ss = 7, Se = 8, Al = 9, Runs = 10;
    /// <summary>Blocks after which the tables repeat (<see cref="McuBlocks"/> at most), and the components whose DC differences must be summed (0: none).</summary>
    internal const int Turns = 11, DcSums = 12;
    /// <summary>For each block of an MCU: its DC and AC table, the place of its first coefficient, and the steps from there to the next row of MCUs and the next MCU.</summary>
    internal const int Blocks = 16, BlockInts = 8;

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _sync = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _count = null!;
    private Action<Index1D, ArrayView<int>, int, int, int> _prefix = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, int, int> _write = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, int, int, int> _dc = null!;

    private readonly Accelerator _accelerator;
    private readonly StageBuffer<int> _plan, _parts, _sums;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _changed;
    private Task? _kernelsLoad;

    public JpegParallelKernels(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _plan = new StageBuffer<int>(accelerator);
        _parts = new StageBuffer<int>(accelerator);
        _sums = new StageBuffer<int>(accelerator);
        _changed = accelerator.Allocate1D<int>(RoundFlags);
    }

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
            async () => _sync = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(SyncKernel),
            async () => _count = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(CountKernel),
            async () => _prefix = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<int>, int, int, int>(PrefixKernel),
            async () => _write = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, int, int>(WriteKernel),
            async () => _dc = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, int, int, int>(DcKernel));
    }

    /// <summary>Bytes of a part for a scan of <paramref name="bytes"/>: as small as one launch allows, because more threads are faster until all are busy, and larger parts are less work.</summary>
    public static int PartBytesFor(int bytes) => Math.Clamp((bytes / PartsPerDispatch + MinPartBytes - 1) / MinPartBytes * MinPartBytes, MinPartBytes, MaxPartBytes);

    /// <summary>
    /// Start a file: <paramref name="plan"/> holds <see cref="PlanStride"/> ints for each of its scans; those with 0 parts are not for this class. Nothing of an earlier file
    /// may be queued any more.
    /// </summary>
    public void Begin(int[] plan)
    {
        long parts = 1, sums = 1;
        for (int p = 0; p < plan.Length; p += PlanStride)
        {
            if (plan[p + Parts] == 0) continue;
            parts = Math.Max(parts, 4L * plan[p + Parts]);
            // the groups of parts, and of MCUs for each of up to four components
            sums = Math.Max(sums, Math.Max(plan[p + Parts] / PartGroup + 2, (long)plan[p + DcSums] * (plan[p + TotalBlocks] / plan[p + McuBlocks] / DcGroup + 2)));
        }
        _parts.Ensure(parts);
        _sums.Ensure(sums);
        _plan.Ensure(plan.Length).SubView(0, plan.Length).CopyFromCPU(plan);
    }

    /// <summary>
    /// Decode scan <paramref name="scan"/>, whose plan <paramref name="plan"/> has at that place, into <paramref name="coef"/>. Returns the rounds it took to settle, or -1
    /// when it did not: then nothing has been written.
    /// </summary>
    public async Task<int> DecodeScanAsync(ArrayView<byte> file, ArrayView<short> coef, ArrayView<int> meta, ArrayView<int> huff, ArrayView<int> consts, int[] plan, int scan,
        LaunchPacer pacer)
    {
        int p = scan * PlanStride, parts = plan[p + Parts], components = plan[p + DcSums];
        int rounds = 0, queued = 0;
        for (int batch = FirstBatch; rounds == 0; batch = Math.Min(2 * batch, RoundFlags))
        {
            if (queued >= MaxRounds) return -1;
            _changed.View.MemSetToZero();
            for (int r = 0; r < batch; r++, queued++)
                for (int first = 0; first < parts; first += PartsPerDispatch)
                {
                    _sync(Math.Min(PartsPerDispatch, parts - first), file, huff, meta, _plan.View, _parts.View, _changed.View, scan, first, queued, r);
                    await pacer.LaunchedAsync();
                }
            // the first round in which no part began elsewhere than before
            int[] changed = await _changed.View.CopyToHostAsync();
            int still = System.Array.IndexOf(changed, 0, 0, batch);
            if (still >= 0) rounds = queued - batch + still + 1;
        }

        int groups = (parts + PartGroup - 1) / PartGroup;
        _count(groups, _plan.View, _parts.View, _sums.View, scan);
        _prefix(1, _sums.View, 1, groups, plan[p + TotalBlocks]);
        for (int first = 0; first < parts; first += PartsPerDispatch)
        {
            _write(Math.Min(PartsPerDispatch, parts - first), file, huff, meta, consts, _plan.View, _parts.View, _sums.View, coef, scan, first);
            await pacer.LaunchedAsync();
        }
        if (components > 0)
        {
            int mcuGroups = (plan[p + TotalBlocks] / plan[p + McuBlocks] + DcGroup - 1) / DcGroup;
            _dc(mcuGroups * components, coef, meta, _sums.View, scan, plan[p + Al], 0);
            _prefix(1, _sums.View, components, mcuGroups, 0);
            _dc(mcuGroups * components, coef, meta, _sums.View, scan, plan[p + Al], 1);
            await pacer.LaunchedAsync();
        }
        return rounds;
    }

    public void Dispose()
    {
        _plan.Dispose();
        _parts.Dispose();
        _sums.Dispose();
        _changed.Dispose();
    }

    // ------------------------------------------------------------------
    // A part's bits and symbols
    // ------------------------------------------------------------------

    // Between two parts: bits of the part that the one before used (up to 30: a code of 16 bits and 15 more that began with the
    // last bit), place in the sequence of tables << 5, coefficient << 9.
    private const int TurnShift = 5, KShift = 9;

    /// <summary>Set <paramref name="st"/> to the beginning of part <paramref name="part"/>; returns the bits (0 to 7) to drop after the first <see cref="Fill"/>.</summary>
    private static int Start(ref JpegPartState st, ArrayView<byte> file, ArrayView<int> plan, int p, int part, int entry)
    {
        int first = plan[p + First], bytes = plan[p + PartBytes];
        st.End = plan[p + End];
        st.Pos = first + part * bytes;
        // the last part takes the rest, so a symbol never reaches over a whole part
        st.Limit = part < plan[p + Parts] - 1 ? st.Pos + bytes : st.End;
        // the zero behind a 0xFF belongs to the part before
        if (part > 0) st.Pos += file[st.Pos - 1] == 0xFF ? 1 : 0;
        st.Turn = (entry >> TurnShift) & 15;
        st.K = entry >> KShift;
        int used = entry & 31;
        for (int i = 0; i < (used >> 3); i++) st.Pos += file[st.Pos] == 0xFF ? 2 : 1;
        return used & 7;
    }

    /// <summary>Top the bit buffer up to more than 24 bits; zeros behind the end of the data.</summary>
    private static void Fill(ref JpegPartState st, ArrayView<byte> file)
    {
        while (st.Cnt <= 24)
        {
            int b = 0, over = 8;
            if (st.Pos < st.End)
            {
                b = file[st.Pos];
                if (st.Pos < st.Limit) over = 0;
                int step = 1;
                if (b == 0xFF)
                {
                    step = 0;
                    if (st.Pos + 1 < st.End) step = file[st.Pos + 1] == 0 ? 2 : 0;
                }
                if (step == 0)
                {
                    // as in JpegEntropyGpu.Fill: the data ends here
                    st.Odd = 1;
                    st.Pos = st.End;
                    b = 0;
                    over = 8;
                }
                st.Pos += step;
            }
            st.Buf = (st.Buf << 8) | (uint)b;
            st.Cnt += 8;
            st.Over += over;
        }
    }

    /// <summary>
    /// The next symbol with its bits (more than 24 are in the buffer). What cannot be is noted in <see cref="JpegPartState.Bad"/> and ends the block, a bit pattern that is no
    /// code after one bit: on the way to the right place that is as good as anything else.
    /// </summary>
    private static void Step(ref JpegPartState st, ArrayView<byte> file, ArrayView<int> huff, ArrayView<int> plan, int p, int ss, int se, int runs, int turns)
    {
        bool dc = (ss == 0) & (st.K == 0);
        int table = plan[p + Blocks + st.Turn * BlockInts + (dc ? 0 : 1)];
        int found = huff[table + JpegMeta.HuffLookup + (int)((st.Buf >> (st.Cnt - 9)) & 0x1FFu)];
        int length = found >> 8, symbol = found & 0xFF;
        if (found == 0)
        {
            int next = (int)((st.Buf >> (st.Cnt - 16)) & 0xFFFFu);
            for (int l = 10; l <= 16; l++)
            {
                if (length == 0)
                {
                    int code = next >> (16 - l);
                    if (code <= huff[table + JpegMeta.HuffMaxCode + l])
                    {
                        length = l;
                        symbol = huff[table + JpegMeta.HuffSymbols + huff[table + JpegMeta.HuffValOffset + l] + code];
                    }
                }
            }
        }
        st.Bad = length == 0 ? 1 : 0;
        st.Cnt -= length == 0 ? 1 : length;

        int run = symbol >> 4, size = symbol & 15;
        bool endOfBand = !dc & (size == 0) & (run < 15);
        int bits = endOfBand ? (runs != 0 ? run : 0) : size;
        if (st.Bad != 0) bits = 0;
        if (st.Cnt < bits) Fill(ref st, file);
        st.Cnt -= bits;
        int raw = (int)((st.Buf >> st.Cnt) & ((1u << bits) - 1u));

        st.At = -1;
        st.Value = 0;
        st.Ended = 0;
        int k = st.K;
        if (st.Bad != 0)
        {
            st.Ended = 1;
        }
        else if (dc)
        {
            st.At = 0;
            st.Value = symbol == 16 ? 32768 : JpegEntropyGpu.Extend(raw, bits);     // 16, which has no bits: lossless files only
            k = 1;
        }
        else if (endOfBand)
        {
            st.Ended = runs != 0 ? (1 << run) + raw : 1;
        }
        else
        {
            // sixteen zeros, or some zeros and a value
            k += size == 0 ? 16 : run;
            if (size != 0)
            {
                if (k <= se)
                {
                    st.At = k;
                    st.Value = JpegEntropyGpu.Extend(raw, bits);
                }
                k++;
            }
            if (k > se + 1) st.Bad = 1;
        }
        if (k > se) st.Ended = IntrinsicMath.Max(st.Ended, 1);
        if (st.Ended != 0)
        {
            k = ss;
            st.Turn = st.Turn + 1 < turns ? st.Turn + 1 : 0;
        }
        st.K = k;
    }

    // ------------------------------------------------------------------
    // Kernels
    // ------------------------------------------------------------------

    // `parts`, n parts: where each began (n), where it ended in the last round and in the one before (2 n), the blocks that ended in it (n)

    private static void SyncKernel(Index1D index, ArrayView<byte> file, ArrayView<int> huff, ArrayView<int> meta, ArrayView<int> plan, ArrayView<int> parts, ArrayView<int> changed,
        int scan, int firstPart, int round, int flag)
    {
        if (meta[JpegMeta.Error] != 0) return;          // (an earlier stage's error: the tables cannot be trusted)
        int p = scan * PlanStride, i = firstPart + index.X, n = plan[p + Parts], ss = plan[p + Ss];
        int before = (round & 1) != 0 ? n : 2 * n, now = 3 * n - before;
        int entry = ss << KShift;
        if ((round > 0) & (i > 0)) entry = parts[before + i - 1];
        bool same = round > 0;
        if (round > 0) same = parts[i] == entry;
        if (same)
        {
            parts[now + i] = parts[before + i];
        }
        else
        {
            int se = plan[p + Se], runs = plan[p + Runs], turns = plan[p + Turns], total = plan[p + TotalBlocks];
            var st = new JpegPartState();
            int drop = Start(ref st, file, plan, p, i, entry), blocks = 0;
            bool go = true;
            while (go)
            {
                Fill(ref st, file);
                st.Cnt -= drop;
                drop = 0;
                go = st.Over < st.Cnt;
                if (go)
                {
                    Step(ref st, file, huff, plan, p, ss, se, runs, turns);
                    blocks = IntrinsicMath.Min(blocks + st.Ended, total);
                }
            }
            parts[i] = entry;
            parts[now + i] = (st.Over - st.Cnt) | (st.Turn << TurnShift) | (st.K << KShift);
            parts[3 * n + i] = blocks;
            changed[flag] = 1;
        }
    }

    /// <summary>The blocks that end in each group of parts, behind a place for the sum before the first group.</summary>
    private static void CountKernel(Index1D index, ArrayView<int> plan, ArrayView<int> parts, ArrayView<int> sums, int scan)
    {
        int p = scan * PlanStride, n = plan[p + Parts], total = plan[p + TotalBlocks];
        int first = index.X * PartGroup, end = IntrinsicMath.Min(first + PartGroup, n), sum = 0;
        for (int i = first; i < end; i++) sum = IntrinsicMath.Min(sum + parts[3 * n + i], total);
        sums[1 + index.X] = sum;
    }

    /// <summary>One thread: rows of <paramref name="columns"/> sums become the sums of all rows before, up to <paramref name="most"/> unless it is 0.</summary>
    private static void PrefixKernel(Index1D index, ArrayView<int> sums, int columns, int rows, int most)
    {
        for (int c = 0; c < columns; c++)
        {
            int sum = index.X;          // 0: the only thread
            sums[c] = sum;
            for (int r = 1; r <= rows; r++)
            {
                sum += sums[r * columns + c];
                if ((most > 0) & (sum > most)) sum = most;
                sums[r * columns + c] = sum;
            }
        }
    }

    private static int Place(ArrayView<int> plan, int p, int block, int mcuBlocks, int mcusX)
    {
        int mcu = block / mcuBlocks, row = mcu / mcusX, at = p + Blocks + (block - mcu * mcuBlocks) * BlockInts;
        return plan[at + 2] + row * plan[at + 3] + (mcu - row * mcusX) * plan[at + 4];
    }

    private static void WriteKernel(Index1D index, ArrayView<byte> file, ArrayView<int> huff, ArrayView<int> meta, ArrayView<int> consts, ArrayView<int> plan, ArrayView<int> parts,
        ArrayView<int> sums, ArrayView<short> coef, int scan, int firstPart)
    {
        if (meta[JpegMeta.Error] != 0) return;
        int p = scan * PlanStride, i = firstPart + index.X, n = plan[p + Parts], total = plan[p + TotalBlocks];
        int ss = plan[p + Ss], se = plan[p + Se], al = plan[p + Al], runs = plan[p + Runs], turns = plan[p + Turns], mcuBlocks = plan[p + McuBlocks], mcusX = plan[p + McusX];
        int group = i / PartGroup, block = sums[group];
        for (int j = group * PartGroup; j < i; j++) block = IntrinsicMath.Min(block + parts[3 * n + j], total);
        if (block < total)
        {
            var st = new JpegPartState();
            int drop = Start(ref st, file, plan, p, i, parts[i]), bad = 0;
            int at = Place(plan, p, block, mcuBlocks, mcusX);
            bool go = true;
            while (go)
            {
                Fill(ref st, file);
                st.Cnt -= drop;
                drop = 0;
                go = st.Over < st.Cnt;
                if (go)
                {
                    Step(ref st, file, huff, plan, p, ss, se, runs, turns);
                    // a DC difference is shifted after the summing
                    if (st.At >= 0) coef[at + consts[JpegMeta.KZigZag + st.At]] = (short)(st.At > 0 ? st.Value << al : st.Value);
                    bad |= st.Bad;
                    if (st.Ended != 0)
                    {
                        block = IntrinsicMath.Min(block + st.Ended, total);
                        go = block < total;
                        if (go) at = Place(plan, p, block, mcuBlocks, mcusX);
                    }
                }
            }
            // The data ends before the picture or in the middle of its last symbol: in the last part, or wherever a 0xFF has no zero.
            bool ends = (i == n - 1) | (st.Odd != 0);
            if (ends & ((block < total) | (st.Over > st.Cnt))) bad = 1;
            if (bad != 0) meta[JpegMeta.Irregular] = 1;
        }
    }

    /// <summary>One thread for each component of <see cref="DcGroup"/> MCUs: the sum of its differences, or (<paramref name="add"/>) the values from the sum before it.</summary>
    private static void DcKernel(Index1D index, ArrayView<short> coef, ArrayView<int> meta, ArrayView<int> sums, int scan, int al, int add)
    {
        int sb = JpegMeta.Scans + scan * JpegMeta.ScanStride, ns = meta[sb + JpegMeta.ScNs];
        int group = index.X / ns, component = index.X - group * ns;
        JpegKernels.SegmentMcus(meta, sb, 0, 8, out int mcusX, out _, out int mcus);
        int cb = JpegMeta.CompLayout + meta[sb + JpegMeta.ScComp + component] * JpegMeta.CompLayoutStride;
        int h = 1, v = 1;
        if (ns > 1)
        {
            h = meta[cb + JpegMeta.ClH];
            v = meta[cb + JpegMeta.ClV];
        }
        int blocksPerLine = meta[cb + JpegMeta.ClBlocksPerLine], first = meta[cb + JpegMeta.ClCoefOffset];
        int end = IntrinsicMath.Min((group + 1) * DcGroup, mcus), value = 0;
        if (add != 0) value = sums[index.X];
        for (int mcu = group * DcGroup; mcu < end; mcu++)
        {
            int row = mcu / mcusX * v, col = (mcu - mcu / mcusX * mcusX) * h;
            for (int b = 0; b < h * v; b++)
            {
                int at = first + ((row + b / h) * blocksPerLine + col + b % h) * 64;
                value += coef[at];
                if (add != 0) coef[at] = (short)(value << al);
            }
        }
        if (add == 0) sums[ns + index.X] = value;
    }
}

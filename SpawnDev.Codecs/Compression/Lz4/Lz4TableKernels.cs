// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// LZ4's compressors that find matches with a table of the last positions: the fast one (lz4.c, LZ4_compress_generic_validated) for blocks that are larger than
// 64 KB or refer to those before them, and level 2 (lz4hc.c, LZ4MID_compress). Both follow LZ4 1.10.0 (Copyright (c) Yann Collet, BSD 2-Clause); the
// arrangement for many threads is this library's. (Lz4FrameCompressorGpu has a kernel of its own for the fast levels with blocks of 64 KB.)
//
// What is in the table depends on the way taken, so a segment can only be right once the one before it is. All segments of 64 KB begin at once, with an empty
// table and as if a match had just ended before them. In each round a segment that began with another table or another position than the one before it has
// ended with starts again with those. Matches reach 65535 bytes back, so a table forgets quickly what it began with: after a few rounds nothing changes any
// more, and then everything is as LZ4 has it. (With incompressible data and large blocks each round only settles one segment, but there are few steps in one.)
//
// With linked blocks there is one thing more: LZ4 gives a block up at the sequence where it finds that the block does not shrink, and the next block begins with
// the table as it is then. So once the sequences are known, the segment where that happens is told to stop there, and what follows starts again.
//
// A dictionary is a table that the blocks begin with, and the positions before their start (the origin). Level 2 has two ways: in a frame it looks into the chains of
// levels 3 to 12 (Lz4RepeatKernels), for up to two candidates, where it finds nothing in the block; for a block without a frame it has a table like the others.
//
//   tables   two for each segment, one more pair in front for the segment before the wave: positions, as LZ4 has them (fast: from the block's start on, 0 where
//            there was none, and with a dictionary from 64 KB before it; level 2: absolute, -1)
//   lists    a segment's sequences: start, length, offset

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.Lz4.Lz4Meta;

namespace SpawnDev.Codecs.Compression.Lz4;

internal static class Lz4TableKernels
{
    public const int SegmentBits = 16, Segment = 1 << SegmentBits;
    /// <summary>Entries of a table: the fast levels', level 2's (one half for the hash of four bytes, one for that of seven).</summary>
    public const int FastTable = 1 << 13, MiddleTable = 1 << 15;
    private const int MiddleHalf = MiddleTable / 2;
    /// <summary>Table entries a thread takes on.</summary>
    public const int Chunk = 256;
    /// <summary>Sequences of a segment: no two start within four bytes.</summary>
    public const int MaxSequences = Segment / 4 + 8;
    public const int ListInts = 3;

    // Where a segment can begin and end: at the block's first byte, in the middle of a search, behind a match, at the block's end, where LZ4 has given the block up.
    private const int First = 0, Search = 1, Behind = 2, BlockEnd = 3, GivenUp = 4;
    private const int Label = 0, Ip = 1, Anchor = 2, Stride = 3, Searches = 4, EntryInts = 5;
    private const int Entry = 0, Exit = EntryInts;
    /// <summary>The position behind the last one the exit's table has.</summary>
    private const int LeftAt = 10;
    /// <summary>The sequence at which LZ4 gives the block up (-1: none here); 1 = start again; 1 = the segment has started in this round.</summary>
    private const int StopAt = 11, Again = 12, Fresh = 13;
    private const int Run = 14;
    private const int Count = 5, MatchAt = 6, From = 7, Compared = 8, Length = 9, Return = 10, Attempts = 11, RunInts = 12;
    public const int StateInts = Run + RunInts;

    // The other phases; the first ones are the labels.
    private const int PBack = 5, PCompare = 6, PWrite = 7, PLong = 8, PShort = 9, PNext = 10, PDictionary = 11, PDone = 15;

    private static uint MulHigh(uint a, uint b)
    {
        uint al = a & 0xFFFF, ah = a >> 16, bl = b & 0xFFFF, bh = b >> 16;
        uint ll = al * bl, lh = al * bh, hl = ah * bl;
        uint middle = (ll >> 16) + (lh & 0xFFFF) + (hl & 0xFFFF);
        return ah * bh + (lh >> 16) + (hl >> 16) + (middle >> 16);
    }

    /// <summary>LZ4_hash5 with 12 bits (the bytes times 889523592379, bits 28 to 39), or LZ4_hash4 with 13.</summary>
    private static int FastHash(ArrayView<byte> d, int p, bool wide)
    {
        uint v = Lz4RepeatKernels.Read32(d, p);
        uint h = (v * 2654435761u) >> 19;
        if (wide)
        {
            uint high = MulHigh(v, 0x1BBCDCBBu) + v * 0xCFu + d[p + 4] * 0x1BBCDCBBu;
            h = ((v * 0x1BBCDCBBu) >> 28) | ((high & 0xFFu) << 4);
        }
        return (int)h;
    }

    /// <summary>LZ4MID_hash8: seven bytes times 58295818150454627, bits 42 to 55.</summary>
    private static int LongHash(ArrayView<byte> d, int p)
    {
        uint v = Lz4RepeatKernels.Read32(d, p);
        uint w = (uint)d[p + 4] | ((uint)d[p + 5] << 8) | ((uint)d[p + 6] << 16);
        uint high = MulHigh(v, 0xDCBFA563u) + v * 0xCF1BBCu + w * 0xDCBFA563u;
        return MiddleHalf + (int)((high & 0xFFFFFFu) >> 10);
    }

    private static int ShortHash(ArrayView<byte> d, int p) => Lz4RepeatKernels.Hash(d, p, 14);

    /// <summary>The position that a table of the fast levels counts from.</summary>
    private static int Basis(ArrayView<int> meta, int origin) => meta[M.Dictionary] != 0 ? origin - Segment : origin;

    /// <summary>
    /// A thread for each segment of the wave: it begins at the block's start, or as if a match had just ended before it; at the start of a wave within a block, from the last wave's exit.
    /// </summary>
    public static void InitKernel(Index1D i, ArrayView<int> state, ArrayView<int> meta, int wave)
    {
        int at = (i.X + 1) * StateInts;
        int start = wave + (i.X << SegmentBits);
        for (int k = 0; k < StateInts; k++) state[at + k] = 0;
        bool first = (start & ((1 << meta[M.BlockShift]) - 1)) == 0;
        int label = first ? First : Search;
        state[at + Entry + Label] = label;
        state[at + Entry + Ip] = start;
        state[at + Entry + Anchor] = start;
        if (!first & (meta[M.Middle] == 0))
        {
            state[at + Entry + Stride] = 1;
            state[at + Entry + Searches] = meta[M.Acceleration] << 6;
        }
        if ((i.X == 0) & !first)
        {
            for (int k = 0; k < EntryInts; k++) state[at + Entry + k] = state[Exit + k];
        }
        state[at + StopAt] = -1;
        for (int k = 0; k < EntryInts; k++) state[at + Run + k] = state[at + Entry + k];
        // the segment before the wave is finished
        if (i.X == 0)
        {
            state[Run + Label] = PDone;
            state[StopAt] = -1;
        }
    }

    private static int Remembered(int entry, int least, int none) => entry < least ? none : entry;

    /// <summary>
    /// A thread for so many entries of the wave's tables: they are empty, but the first segment begins with what the wave before has left if blocks are linked or its block goes on.
    /// </summary>
    public static void ClearKernel(Index1D i, ArrayView<int> entering, ArrayView<int> leaving, ArrayView<int> state, ArrayView<int> meta, int wave)
    {
        int size = meta[M.TableSize];
        bool middle = meta[M.Middle] != 0;
        int none = middle ? -1 : 0;
        bool goesOn = (i.X < size / Chunk) & (wave > 0) & ((meta[M.Linked] != 0) | ((wave & ((1 << meta[M.BlockShift]) - 1)) != 0));
        int least = state[LeftAt] - M.MaxDistance;
        if (!middle) least -= Basis(meta, 0);
        int at = size + i.X * Chunk;
        for (int k = 0; k < Chunk; k++)
        {
            int entry = none;
            if (goesOn) entry = Remembered(leaving[i.X * Chunk + k], least, none);
            entering[at + k] = entry;
            leaving[at + k] = entry;
        }
    }

    /// <summary>A thread for so many entries of the wave's tables: if a segment and the one before it are finished, it gets that one's table, without what is out of reach.</summary>
    public static void PassKernel(Index1D i, ArrayView<int> entering, ArrayView<int> leaving, ArrayView<int> state, ArrayView<int> differs, ArrayView<int> meta, int wave)
    {
        int size = meta[M.TableSize];
        int s = i.X / (size / Chunk);
        int start = wave + (s << SegmentBits);
        int blockStart = start & ~((1 << meta[M.BlockShift]) - 1);
        bool linked = meta[M.Linked] != 0;
        if ((start == blockStart) & (!linked | (start == 0))) return;
        if (state[(s + 1) * StateInts + Run + Label] != PDone) return;
        if (state[s * StateInts + Run + Label] != PDone) return;
        bool middle = meta[M.Middle] != 0;
        int none = middle ? -1 : 0;
        int least = state[s * StateInts + LeftAt] - M.MaxDistance;
        if (!middle) least -= Basis(meta, linked ? 0 : blockStart);
        int from = i.X * Chunk;
        bool changed = false;
        for (int k = 0; k < Chunk; k++)
        {
            int entry = Remembered(leaving[from + k], least, none);
            if (entering[size + from + k] != entry)
            {
                entering[size + from + k] = entry;
                changed = true;
            }
        }
        if (changed) Atomic.Max(ref differs[s], 1);
    }

    /// <summary>A thread for each segment: if it is finished, but has to begin with something else, it starts again.</summary>
    public static void EnterKernel(Index1D i, ArrayView<int> state, ArrayView<int> differs, ArrayView<int> signals, ArrayView<int> meta, int wave, int round)
    {
        int s = i.X;
        int at = (s + 1) * StateInts, before = s * StateInts;
        bool active = state[at + Run + Label] != PDone;
        // the first round: the tables are as they have to be
        int fresh = 0;
        if (!active)
        {
            bool again = (differs[s] != 0) | (state[at + Again] != 0);
            int start = wave + (s << SegmentBits);
            if (((start & ((1 << meta[M.BlockShift]) - 1)) != 0) & (state[before + Run + Label] == PDone))
            {
                for (int k = 0; k < EntryInts; k++)
                {
                    int v = state[before + Exit + k];
                    if (state[at + Entry + k] != v)
                    {
                        state[at + Entry + k] = v;
                        again = true;
                    }
                }
            }
            if (again)
            {
                fresh = 1;
                active = true;
                state[at + Again] = 0;
                for (int k = 0; k < RunInts; k++) state[at + Run + k] = 0;
                for (int k = 0; k < EntryInts; k++) state[at + Run + k] = state[at + Entry + k];
            }
        }
        state[at + Fresh] = fresh;
        differs[s] = 0;
        if (active) Atomic.Max(ref signals[M.Active], round);
    }

    /// <summary>A thread for so many entries of the wave's tables: a segment that has just started gets its table.</summary>
    public static void OpenKernel(Index1D i, ArrayView<int> entering, ArrayView<int> leaving, ArrayView<int> state, ArrayView<int> meta)
    {
        int size = meta[M.TableSize];
        int s = i.X / (size / Chunk);
        if (state[(s + 1) * StateInts + Fresh] == 0) return;
        int at = size + i.X * Chunk;
        for (int k = 0; k < Chunk; k++) leaving[at + k] = entering[at + k];
    }

    private static void Leave(ArrayView<int> state, int at, int label, int ip, int anchor, int stride, int searches, int blockEnd)
    {
        bool goes = label < BlockEnd;
        state[at + Exit + Label] = label;
        state[at + Exit + Ip] = goes ? ip : 0;
        state[at + Exit + Anchor] = goes ? anchor : 0;
        state[at + Exit + Stride] = label == Search ? stride : 0;
        state[at + Exit + Searches] = label == Search ? searches : 0;
        state[at + LeftAt] = ip < blockEnd ? ip : blockEnd;
    }

    /// <summary>A thread for each segment, for about <paramref name="budget"/> steps of the fast levels.</summary>
    public static void FastKernel(Index1D i, ArrayView<byte> data, ArrayView<int> tables, ArrayView<int> lists, ArrayView<int> state, ArrayView<int> meta, int wave, int budget)
        => Fast(i, data, data, tables, lists, state, meta, wave, budget, false);

    /// <inheritdoc cref="FastKernel"/>
    public static void FastDictionaryKernel(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> tables, ArrayView<int> lists, ArrayView<int> state, ArrayView<int> meta,
        int wave, int budget)
        => Fast(i, data, dictionary, tables, lists, state, meta, wave, budget, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Fast(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> tables, ArrayView<int> lists, ArrayView<int> state, ArrayView<int> meta, int wave,
        int budget, bool with)
    {
        int s = i.X;
        int at = (s + 1) * StateInts;
        int phase = state[at + Run + Label];
        if (phase == PDone) return;
        int ip = state[at + Run + Ip], anchor = state[at + Run + Anchor], stride = state[at + Run + Stride], searches = state[at + Run + Searches];
        int count = state[at + Run + Count], matchAt = state[at + Run + MatchAt], from = state[at + Run + From], n = state[at + Run + Compared];

        int block = 1 << meta[M.BlockShift], length = meta[M.Length];
        int start = wave + (s << SegmentBits);
        int blockStart = start & ~(block - 1);
        int blockEnd = length - blockStart < block ? length : blockStart + block;
        int end = blockEnd - start < Segment ? blockEnd : start + Segment;
        bool linked = meta[M.Linked] != 0;
        int origin = linked ? 0 : blockStart, basis = origin, dictionaryStart = origin;
        if (with)
        {
            basis = origin - Segment;
            dictionaryStart = origin - meta[M.Dictionary];
        }
        // LZ4_64Klimit: smaller blocks of their own have a finer table
        bool wide = linked | with | (blockEnd - blockStart >= 65536 + 11);
        int searchEnd = blockEnd - M.MatchFindLimit + 1, matchEnd = blockEnd - M.LastLiterals;
        int table = (s + 1) * FastTable, list = s * MaxSequences * ListInts;
        int stopAt = state[at + StopAt];
        int firstSearches = meta[M.Acceleration] << 6;

        // when nothing of the block is left, the segment hands on what it has got
        int leaves = (phase == BlockEnd) | (phase == GivenUp) ? phase : -1;
        int work = 0;
        while ((leaves < 0) & (work < budget))
        {
            work++;
            if (phase == Search)
            {
                if (ip >= end) leaves = Search;
                else
                {
                    int next = ip + stride;
                    stride = searches >> 6;
                    searches++;
                    if (next > searchEnd) leaves = BlockEnd;
                    else
                    {
                        int h = table + FastHash(data, ip, wide);
                        int entry = tables[h];
                        tables[h] = ip - basis;
                        bool same = entry + M.MaxDistance >= ip - basis;
                        if (same) same = Lz4RepeatKernels.Read32At(data, dictionary, basis + entry, origin, with) == Lz4RepeatKernels.Read32(data, ip);
                        if (same)
                        {
                            matchAt = ip;
                            from = basis + entry;
                            phase = PBack;
                        }
                        else ip = next;
                    }
                }
            }
            else if (phase == PBack)
            {
                bool same = true;
                int floor = from < origin ? dictionaryStart : origin;
                while (same & (matchAt > anchor) & (from > floor) & (work < budget))
                {
                    work++;
                    if (data[matchAt - 1] == Lz4RepeatKernels.ByteAt(data, dictionary, from - 1, origin, with))
                    {
                        matchAt--;
                        from--;
                    }
                    else same = false;
                }
                if (!same | (matchAt <= anchor) | (from <= floor))
                {
                    n = M.MinMatch;
                    phase = PCompare;
                }
            }
            else if (phase == PCompare)
            {
                bool same = true;
                while (same & (matchAt + n < matchEnd) & (work < budget))
                {
                    work++;
                    if (data[matchAt + n] == Lz4RepeatKernels.ByteAt(data, dictionary, from + n, origin, with)) n++;
                    else same = false;
                }
                if (!same | (matchAt + n >= matchEnd)) phase = PWrite;
            }
            else if (phase == PWrite)
            {
                int to = list + count * ListInts;
                lists[to] = matchAt;
                lists[to + 1] = n;
                lists[to + 2] = matchAt - from;
                count++;
                if (count - 1 == stopAt) leaves = GivenUp;
                else
                {
                    ip = matchAt + n;
                    anchor = ip;
                    if (ip >= searchEnd) leaves = BlockEnd;
                    phase = Behind;
                }
            }
            else if (phase == Behind)
            {
                if (ip >= end) leaves = Behind;
                else
                {
                    tables[table + FastHash(data, ip - 2, wide)] = ip - 2 - basis;
                    int h = table + FastHash(data, ip, wide);
                    int entry = tables[h];
                    tables[h] = ip - basis;
                    bool same = entry + M.MaxDistance >= ip - basis;
                    if (same) same = Lz4RepeatKernels.Read32At(data, dictionary, basis + entry, origin, with) == Lz4RepeatKernels.Read32(data, ip);
                    if (same)
                    {
                        matchAt = ip;
                        from = basis + entry;
                        n = M.MinMatch;
                        phase = PCompare;
                    }
                    else
                    {
                        ip++;
                        stride = 1;
                        searches = firstSearches;
                        phase = Search;
                    }
                }
            }
            else
            {
                // the block's first byte
                if (blockEnd - blockStart < M.MatchFindLimit + 1) leaves = BlockEnd;
                else
                {
                    tables[table + FastHash(data, ip, wide)] = ip - basis;
                    ip++;
                    stride = 1;
                    searches = firstSearches;
                    phase = Search;
                }
            }
        }
        if (leaves >= 0)
        {
            Leave(state, at, leaves, ip, anchor, stride, searches, blockEnd);
            phase = PDone;
        }
        state[at + Run + Label] = phase;
        state[at + Run + Ip] = ip;
        state[at + Run + Anchor] = anchor;
        state[at + Run + Stride] = stride;
        state[at + Run + Searches] = searches;
        state[at + Run + Count] = count;
        state[at + Run + MatchAt] = matchAt;
        state[at + Run + From] = from;
        state[at + Run + Compared] = n;
    }

    /// <summary>A thread for each segment, for about <paramref name="budget"/> steps of level 2.</summary>
    public static void MiddleKernel(Index1D i, ArrayView<byte> data, ArrayView<int> tables, ArrayView<int> lists, ArrayView<int> state, ArrayView<int> meta, int wave, int budget)
        => Middle(i, data, data, meta, tables, lists, state, meta, wave, budget, false);

    /// <inheritdoc cref="MiddleKernel"/>
    public static void MiddleDictionaryKernel(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> kept, ArrayView<int> tables, ArrayView<int> lists, ArrayView<int> state,
        ArrayView<int> meta, int wave, int budget)
        => Middle(i, data, dictionary, kept, tables, lists, state, meta, wave, budget, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Middle(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> kept, ArrayView<int> tables, ArrayView<int> lists, ArrayView<int> state,
        ArrayView<int> meta, int wave, int budget, bool with)
    {
        int s = i.X;
        int at = (s + 1) * StateInts;
        int phase = state[at + Run + Label];
        if (phase == PDone) return;
        // foundAt: the position the match was looked for at; found: its length so far; n bytes of ip + ahead against from are equal
        int ip = state[at + Run + Ip], anchor = state[at + Run + Anchor], ahead = state[at + Run + Stride], distance = state[at + Run + Searches];
        int count = state[at + Run + Count], foundAt = state[at + Run + MatchAt], from = state[at + Run + From], n = state[at + Run + Compared];
        int found = state[at + Run + Length], ret = state[at + Run + Return], attempts = state[at + Run + Attempts];

        int block = 1 << meta[M.BlockShift], length = meta[M.Length];
        int start = wave + (s << SegmentBits);
        int blockStart = start & ~(block - 1);
        int blockEnd = length - blockStart < block ? length : blockStart + block;
        int end = blockEnd - start < Segment ? blockEnd : start + Segment;
        int prefix = meta[M.Linked] != 0 ? 0 : blockStart;
        int lastSearch = blockEnd - M.MatchFindLimit, matchEnd = blockEnd - M.LastLiterals;
        int table = (s + 1) * MiddleTable, list = s * MaxSequences * ListInts;
        int stopAt = state[at + StopAt];
        if (blockEnd - blockStart <= M.MatchFindLimit) lastSearch = blockStart - 1;

        int leaves = (phase == BlockEnd) | (phase == GivenUp) ? phase : -1;
        int work = 0;
        while ((leaves < 0) & (work < budget))
        {
            work++;
            if (phase <= Search)
            {
                if (ip > lastSearch) leaves = BlockEnd;
                else if (ip >= end) leaves = Search;
                else
                {
                    foundAt = ip;
                    int h = table + LongHash(data, ip);
                    from = tables[h];
                    tables[h] = ip;
                    n = 0;
                    ahead = 0;
                    ret = PLong;
                    phase = (from != -1) & (ip - from <= M.MaxDistance) ? PCompare : PLong;
                }
            }
            else if (phase == PCompare)
            {
                int here = ip + ahead, stop = matchEnd;
                if (with)
                {
                    // matches end with the dictionary
                    if (from < prefix) stop = Math.Min(matchEnd, here + prefix - from);
                }
                bool same = true;
                while (same & (here + n < stop) & (work < budget))
                {
                    work++;
                    if (data[here + n] == Lz4RepeatKernels.ByteAt(data, dictionary, from + n, prefix, with)) n++;
                    else same = false;
                }
                if (!same | (here + n >= stop)) phase = ret;
            }
            else if (phase == PLong)
            {
                if (n >= M.MinMatch)
                {
                    found = n;
                    distance = ip - from;
                    phase = PBack;
                }
                else
                {
                    int h = table + ShortHash(data, ip);
                    from = tables[h];
                    tables[h] = ip;
                    n = 0;
                    ret = PShort;
                    phase = (from != -1) & (ip - from <= M.MaxDistance) ? PCompare : PShort;
                }
            }
            else if (phase == PShort)
            {
                if (n < M.MinMatch)
                {
                    bool looks = false;
                    if (with)
                    {
                        looks = (meta[M.Context] != 0) & (ip - prefix < M.MaxDistance - 8);
                        if (looks)
                        {
                            found = M.MinMatch - 1;
                            attempts = 0;
                            from = kept[2 * Segment + Lz4RepeatKernels.Hash(data, ip, Lz4RepeatKernels.HashBits)];
                            from = from == -1 ? ip - 2 * Segment : prefix + from;
                            n = 0;
                            ret = PDictionary;
                            phase = ip - from <= M.MaxDistance ? PCompare : PDictionary;
                        }
                    }
                    if (!looks)
                    {
                        ip += 1 + ((ip - anchor) >> 9);
                        phase = Search;
                    }
                }
                else
                {
                    found = n;
                    distance = ip - from;
                    phase = PBack;
                    // perhaps the next position has a longer one
                    bool looks = ip < lastSearch;
                    if (with) looks = looks & (from >= prefix);
                    from = tables[table + LongHash(data, ip + 1)];
                    if (with) looks = looks & (from >= prefix);
                    if ((from != -1) & (ip + 1 - from <= M.MaxDistance) & looks)
                    {
                        n = 0;
                        ahead = 1;
                        ret = PNext;
                        phase = PCompare;
                    }
                }
            }
            else if (with & (phase == PDictionary))
            {
                // one of up to two candidates in the dictionary's chain
                if (n > found)
                {
                    found = n;
                    distance = ip - from;
                }
                attempts++;
                n = 0;
                if (ip - from <= M.MaxDistance)
                {
                    int link = kept[Segment + from - prefix] & 0xFFFF;
                    from -= link == 0 ? Segment : link;
                }
                if ((attempts < 2) & (ip - from <= M.MaxDistance)) phase = PCompare;
                else if (found >= M.MinMatch) phase = PBack;
                else
                {
                    ip += 1 + ((ip - anchor) >> 9);
                    phase = Search;
                }
            }
            else if (phase == PNext)
            {
                if (n > found)
                {
                    tables[table + LongHash(data, ip + 1)] = ip + 1;
                    found = n;
                    distance = ip + 1 - from;
                    ip++;
                }
                phase = PBack;
            }
            else if (phase == PBack)
            {
                bool same = true;
                while (same & (ip > anchor) & (ip - prefix > distance) & (work < budget))
                {
                    work++;
                    if (data[ip - 1] == data[ip - distance - 1])
                    {
                        ip--;
                        found++;
                    }
                    else same = false;
                }
                if (!same | (ip <= anchor) | (ip - prefix <= distance)) phase = PWrite;
            }
            else
            {
                // LZ4 stores these positions under the hashes of the ones the match has been extended back to
                tables[table + LongHash(data, ip + 1)] = foundAt + 1;
                tables[table + LongHash(data, ip + 2)] = foundAt + 2;
                tables[table + ShortHash(data, ip + 1)] = foundAt + 1;
                int to = list + count * ListInts;
                lists[to] = ip;
                lists[to + 1] = found;
                lists[to + 2] = distance;
                count++;
                if (count - 1 == stopAt) leaves = GivenUp;
                else
                {
                    ip += found;
                    anchor = ip;
                    if (ip - 2 < blockEnd - 8)
                    {
                        if (ip - prefix > 5) tables[table + LongHash(data, ip - 5)] = ip - 5;
                        tables[table + LongHash(data, ip - 3)] = ip - 3;
                        tables[table + LongHash(data, ip - 2)] = ip - 2;
                        tables[table + ShortHash(data, ip - 2)] = ip - 2;
                        tables[table + ShortHash(data, ip - 1)] = ip - 1;
                    }
                    phase = Search;
                }
            }
        }
        if (leaves >= 0)
        {
            Leave(state, at, leaves, ip, anchor, 0, 0, blockEnd);
            phase = PDone;
        }
        state[at + Run + Label] = phase;
        state[at + Run + Ip] = ip;
        state[at + Run + Anchor] = anchor;
        state[at + Run + Stride] = ahead;
        state[at + Run + Searches] = distance;
        state[at + Run + Count] = count;
        state[at + Run + MatchAt] = foundAt;
        state[at + Run + From] = from;
        state[at + Run + Compared] = n;
        state[at + Run + Length] = found;
        state[at + Run + Return] = ret;
        state[at + Run + Attempts] = attempts;
    }

    /// <summary>A thread for each segment: its sequences.</summary>
    public static void CountKernel(Index1D i, ArrayView<int> state, ArrayView<int> firsts) => firsts[i.X] = state[(i.X + 1) * StateInts + Run + Count];

    /// <summary>A thread for each segment: its sequences into the wave's list.</summary>
    public static void GatherKernel(Index1D i, ArrayView<int> lists, ArrayView<int> firsts, ArrayView<int> sequences)
    {
        int from = i.X * MaxSequences * ListInts;
        int count = firsts[i.X + 1] - firsts[i.X];
        int to = firsts[i.X] * Lz4SequenceKernels.SequenceInts;
        for (int k = 0; k < count; k++)
        {
            for (int j = 0; j < ListInts; j++) sequences[to + j] = lists[from + j];
            from += ListInts;
            to += Lz4SequenceKernels.SequenceInts;
        }
    }

    /// <summary>
    /// A thread for each block, once its sequences are known: the segment in which LZ4 gives the block up has to stop there. <paramref name="pass"/> goes to the signals if a segment
    /// has to start again.
    /// </summary>
    public static void StopKernel(Index1D i, ArrayView<int> state, ArrayView<int> firsts, ArrayView<int> stops, ArrayView<int> signals, ArrayView<int> meta, int wave, int segments, int pass)
    {
        int block = 1 << meta[M.BlockShift];
        int perBlock = block >> SegmentBits;
        // nothing comes behind the last block
        bool matters = meta[M.Length] - wave - i.X * block > block;
        int stop = stops[i.X];
        bool changed = false;
        for (int s = i.X * perBlock; (s < (i.X + 1) * perBlock) & (s < segments); s++)
        {
            int want = -1;
            if (matters & (stop >= firsts[s]) & (stop < firsts[s + 1])) want = stop - firsts[s];
            int at = (s + 1) * StateInts;
            if (state[at + StopAt] != want)
            {
                state[at + StopAt] = want;
                state[at + Again] = 1;
                changed = true;
            }
        }
        if (changed) Atomic.Max(ref signals[M.Changed], pass);
    }

    /// <summary>A thread for each entry of a table: what the wave's last segment has left, and where, is what the next wave begins with.</summary>
    public static void KeepKernel(Index1D i, ArrayView<int> leaving, ArrayView<int> state, ArrayView<int> meta, int segments)
    {
        leaving[i.X] = leaving[segments * meta[M.TableSize] + i.X];
        if (i.X == 0)
        {
            for (int k = 0; k < StateInts; k++) state[k] = state[segments * StateInts + k];
        }
    }

    /// <summary>
    /// A thread for each position of the dictionary (64 KB, which end with it): the positions that LZ4 has in its table. Which one of a hash's positions it is, is decided by the largest number.
    /// </summary>
    public static void DictionaryKernel(Index1D i, ArrayView<byte> dictionary, ArrayView<int> table, ArrayView<int> meta)
    {
        int size = meta[M.Dictionary];
        int p = i.X, first = Segment - size, last = Segment - 8;
        if ((p < first) | (p > last)) return;
        int order = (p - first) % 3;
        if (meta[M.Middle] == 0)
        {
            // LZ4_loadDictSlow: of every third position the last one; where there is none, the first one of all. Position 0 is none.
            int key = Segment - p;
            if (order == 0) key = Segment + p;
            if (p > 0) Atomic.Max(ref table[FastHash(dictionary, p, true)], key);
        }
        else
        {
            // LZ4MID_fillHTable: for four bytes the last one of every third position; for seven the last one of the last 32 KB, or of the ones behind those
            if ((order == 0) & (p < last)) Atomic.Max(ref table[ShortHash(dictionary, p)], p + 1);
            int from = size > 32768 + 8 ? last - 32768 : first;
            int key = 0;
            if (order == 1) key = p + 1;
            if ((p >= from) & (p < last)) key = 2 * Segment + p + 1;
            if (key != 0) Atomic.Max(ref table[LongHash(dictionary, p)], key);
        }
    }

    /// <summary>A thread for each entry of the dictionary's table: from those numbers to positions as the kernels have them.</summary>
    public static void DictionaryEntriesKernel(Index1D i, ArrayView<int> table, ArrayView<int> meta)
    {
        int key = table[i.X];
        int entry;
        if (meta[M.Middle] == 0)
        {
            entry = key;
            if (key > Segment) entry = key - Segment;
            else if (key > 0) entry = Segment - key;
        }
        else
        {
            if (key > 2 * Segment) key -= 2 * Segment;
            entry = key == 0 ? -1 : key - 1 - Segment;
        }
        table[i.X] = entry;
    }

    /// <summary>A thread for so many entries of the wave's tables: segments at the start of a block, in front of which the dictionary is, begin with its table.</summary>
    public static void OpenDictionaryKernel(Index1D i, ArrayView<int> table, ArrayView<int> entering, ArrayView<int> leaving, ArrayView<int> meta, int wave)
    {
        int size = meta[M.TableSize];
        int s = i.X / (size / Chunk);
        int start = wave + (s << SegmentBits);
        int mask = meta[M.Linked] != 0 ? -1 : (1 << meta[M.BlockShift]) - 1;
        if ((start & mask) != 0) return;
        int at = size + i.X * Chunk, from = (i.X - s * (size / Chunk)) * Chunk;
        for (int k = 0; k < Chunk; k++)
        {
            int entry = table[from + k];
            entering[at + k] = entry;
            leaving[at + k] = entry;
        }
    }
}

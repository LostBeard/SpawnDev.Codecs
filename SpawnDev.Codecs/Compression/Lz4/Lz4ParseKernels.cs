// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Which matches LZ4 takes at levels 3 to 12. The decisions follow lz4hc.c of LZ4 1.10.0 (Copyright (c) Yann Collet, BSD 2-Clause): LZ4HC_InsertAndGetWiderMatch,
// LZ4HC_compress_hashChain and LZ4HC_compress_optimal. The arrangement for many threads is this library's.
//
// LZ4 goes through a block from match to match, and where it stands decides what it looks at next. Here a block is cut into segments and each has a thread. All
// begin at once, as if a match had just ended before their segment. When a thread leaves its segment, what it is in the middle of is the segment's exit. A
// thread whose entry is not the exit of the segment before starts again from there - and stops as soon as it comes to a position where its earlier way has been
// (Tops): from there on both are the same. Mostly that is after a few matches. Once no entry differs, the matches are LZ4's.
//
// A block without a frame goes on from wave to wave: the exit of the last segment is kept in front of the states (the slot of the segment before the wave).
// Matches and searches go on behind the wave's end there, where nothing is known but the data. The links and repeats reach a little further than the wave (Beyond),
// which is enough for levels 10 to 12. The others look for a better match at the end of the one they have, however long that is: from there the thread itself goes
// back through the data to the last position with the same hash (PHop). How far the data go on to repeat there at some distance is written down in a table (behind
// the links) that all segments and all later waves read, for a repeat can be as long as the whole input.
//
// With a dictionary, positions before the block's start (the origin) are the dictionary's, and mostly the search simply goes on there. But LZ4 has three habits:
//   - the dictionary's last three positions are in no chain: a search that gets there is over, and no match begins there
//   - in the dictionary a match that is only as long as the best one also makes it change to another chain (levels 10 to 12)
//   - in frames, blocks of up to 4 KB of their own are searched first, and then the dictionary with the attempts that are left (Repeat = Inside), without any of
//     the shortcuts, and matches end at the dictionary's end.
//
// A thread's way is a machine with the Phases below, so that a launch can end at any point. Comparing bytes is one phase that the others go to and come back from.
//   Slots   a segment's sequences, by the position they start at (two never start within four bytes), the last ones behind the segment's end:
//           length, and offset | (start & 3) << 16. What an earlier way has left is cleared as the thread goes along.
//   Prices  levels 10 to 12: for each position of up to 4096 the cheapest way there: its price, the literals before it, offset | length << 16.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.Lz4.Lz4Meta;

namespace SpawnDev.Codecs.Compression.Lz4;

internal static class Lz4ParseKernels
{
    // Where a segment can end: at the top (nothing pending), with one match and the one before it, with two matches, with a match that is sure.
    private const int None = -1, Top = 0, Second = 1, Third = 2, Sure = 3, BlockEnd = 4;

    // What an entry and an exit consist of, and the thread's own state behind them.
    private const int Label = 0, Ip = 1, Anchor = 2, Length1 = 3, Offset1 = 4, Start2 = 5, Length2 = 6, Offset2 = 7, Start0 = 8, Length0 = 9, Offset0 = 10, EntryInts = 11;
    private const int Entry = 0, Exit = EntryInts, Run = 2 * EntryInts;
    private const int Phase = 11, TopsClear = 12, SlotsClear = 13, SearchAt = 14, Low = 15, Longest = 16, Offset = 17, Back = 18, Candidate = 19, Left = 20, ChainPosition = 21,
        Repeat = 22, SourceRun = 23, Ahead = 24, Return = 25, CompareA = 26, CompareB = 27, Compared = 28, CompareLimit = 29, CompareStep = 30, CompareReturn = 31,
        Current = 32, Last = 33, BestAt = 34, BestLength = 35, BestOffset = 36, Known = 37, KnownExact = 38, KnownBack = 39, KnownBackExact = 40;
    // Behind what has links: the last long comparison (its distance, where it began and ended), and what is new for the table: a distance and how far it goes on.
    private const int LastGap = 41, LastFrom = 42, LastEnd = 43, FarGap = 44, FarReach = 45;
    private const int RunInts = 46;
    /// <summary>Ints of a segment's state.</summary>
    public const int StateInts = Run + RunInts;

    // The phases. The first ones are the search, the frequent ones first.
    private const int PCompare = 0, PCandidate = 1, PCompared = 2, PAhead = 3, PBack = 4, PSource = 5, PRun = 6, PRunAhead = 7, PRunBack = 8;
    private const int PTop = 9, PFirst = 10, PSearch2 = 11, PFound2 = 12, PSearch3 = 13, PFound3 = 14, PSure = 15;
    private const int PPrices = 16, PNext = 17, PBetter = 18, PWay = 19, PWrite = 20, PLeave = 21, PDone = 22, PHop = 23;

    // Repeat: not looked at yet, the search's position is in a run of one byte, it is not, the search is inside a small block's dictionary.
    private const int Untested = 0, InRun = 1, NoRun = 2, Inside = 3;

    /// <summary>LZ4_OPT_NUM, and entries of a segment's prices.</summary>
    public const int Window = 4096;
    public const int PriceInts = 3 * (Window + 4);
    /// <summary>Places for sequences behind a segment's end: all of a window's, or the one or two that are pending.</summary>
    public const int OptimalOverhang = Window / 4 + 2, Overhang = 16;
    /// <summary>Positions behind a wave that get links and repeats too if the block goes on there: more than a window, and whole chunks.</summary>
    public const int Beyond = 8 * Lz4RepeatKernels.Chunk;

    // LZ4's prices, in bytes.
    private static int LiteralsPrice(int literals)
    {
        int price = literals;
        if (literals >= 15) price += 1 + (literals - 15) / 255;
        return price;
    }

    private static int SequencePrice(int literals, int length)
    {
        int price = 3 + LiteralsPrice(literals);
        if (length >= 19) price += 1 + (length - 19) / 255;
        return price;
    }

    private static int Distance(int link)
    {
        int d = link & 0xFFFF;
        // no predecessor: one step further than any match
        return d == 0 ? M.MaxDistance + 1 : d;
    }

    private static void Start(ArrayView<int> state, int at, int start)
    {
        for (int k = 0; k < EntryInts; k++) state[at + Run + k] = state[at + Entry + k];
        for (int k = EntryInts; k < RunInts; k++) state[at + Run + k] = 0;
        int label = state[at + Entry + Label];
        int phase = PLeave;
        if (label == Top) phase = PTop;
        else if (label == Second) phase = PSearch2;
        else if (label == Third) phase = PSearch3;
        else if (label == Sure) phase = PSure;
        state[at + Run + Phase] = phase;
        state[at + Run + TopsClear] = start;
    }

    /// <summary>
    /// A thread for each segment from <paramref name="first"/> on: it begins as if a match had just ended before it, or, at the start of a wave within a block, from the last wave's exit.
    /// </summary>
    public static void InitKernel(Index1D i, ArrayView<int> state, ArrayView<int> meta, int wave, int first)
    {
        int s = first + i.X;
        int at = (s + 1) * StateInts;
        int start = wave + (s << meta[M.SegmentShift]);
        if ((s == 0) & ((start & ((1 << meta[M.BlockShift]) - 1)) != 0))
        {
            for (int k = 0; k < EntryInts; k++) state[at + Entry + k] = state[Exit + k];
        }
        else
        {
            for (int k = 0; k < EntryInts; k++) state[at + Entry + k] = 0;
            state[at + Entry + Ip] = start;
            if (meta[M.Optimal] != 0) state[at + Entry + Anchor] = start;
        }
        state[at + Exit + Label] = None;
        Start(state, at, start);
    }

    /// <summary>A thread for each number of an exit: that of the wave's last segment is where the next wave goes on.</summary>
    public static void KeepKernel(Index1D i, ArrayView<int> state, int segments) => state[Exit + i.X] = state[segments * StateInts + Exit + i.X];

    /// <summary>Threads of <see cref="KeepKernel"/>.</summary>
    public const int KeptInts = EntryInts;

    /// <summary>A thread for each position from <paramref name="from"/> on: no way has been here.</summary>
    public static void ClearKernel(Index1D i, ArrayView<int> tops, int from) => tops[from + i.X] = 0;

    /// <summary>A thread for each segment: if it is finished, but the segment before has another exit than it began with, it starts again from there.</summary>
    public static void EnterKernel(Index1D i, ArrayView<int> state, ArrayView<int> signals, ArrayView<int> meta, int wave, int round)
    {
        int s = i.X;
        int at = (s + 1) * StateInts;
        bool active = state[at + Run + Phase] != PDone;
        if (!active)
        {
            int start = wave + (s << meta[M.SegmentShift]);
            // a block's first segment always begins at the top
            if ((start & ((1 << meta[M.BlockShift]) - 1)) != 0)
            {
                int before = at - StateInts + Exit;
                if (state[before + Label] != None)
                {
                    bool differs = false;
                    for (int k = 0; k < EntryInts; k++)
                    {
                        if (state[before + k] != state[at + Entry + k]) differs = true;
                    }
                    if (differs)
                    {
                        for (int k = 0; k < EntryInts; k++) state[at + Entry + k] = state[before + k];
                        Start(state, at, start);
                        active = true;
                    }
                }
            }
        }
        if (active) Atomic.Max(ref signals[M.Active], round);
    }

    /// <summary>A thread for each segment: how far the data repeat behind the wave, into the table for each distance that is at <paramref name="farAt"/> of the links.</summary>
    public static void FarKernel(Index1D i, ArrayView<int> state, ArrayView<int> links, int farAt)
    {
        int at = (i.X + 1) * StateInts + Run;
        int gap = state[at + FarGap];
        if (gap != 0) Atomic.Max(ref links[farAt + gap], state[at + FarReach]);
    }

    /// <summary>
    /// A thread for each segment, for about <paramref name="budget"/> steps. Blocks that begin before <paramref name="favorUntil"/> are written for decompression speed.
    /// Positions from <paramref name="covered"/> on have no links and repeats.
    /// </summary>
    public static void StepKernel(Index1D i, ArrayView<byte> data, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> tops, ArrayView<int> slots, ArrayView<int> prices,
        ArrayView<int> state, ArrayView<int> meta, int wave, int favorUntil, int budget, int covered)
        => Step(i, data, data, links, runs, tops, slots, prices, state, meta, wave, favorUntil, budget, covered, false);

    /// <inheritdoc cref="StepKernel"/>
    public static void StepDictionaryKernel(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> tops, ArrayView<int> slots,
        ArrayView<int> prices, ArrayView<int> state, ArrayView<int> meta, int wave, int favorUntil, int budget, int covered)
        => Step(i, data, dictionary, links, runs, tops, slots, prices, state, meta, wave, favorUntil, budget, covered, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Step(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> tops, ArrayView<int> slots,
        ArrayView<int> prices, ArrayView<int> state, ArrayView<int> meta, int wave, int favorUntil, int budget, int covered, bool with)
    {
        int s = i.X;
        int at = (s + 1) * StateInts + Run;
        int phase = state[at + Phase];
        if (phase == PDone) return;

        int label = state[at + Label], ip = state[at + Ip], anchor = state[at + Anchor];
        int length1 = state[at + Length1], offset1 = state[at + Offset1];
        int start2 = state[at + Start2], length2 = state[at + Length2], offset2 = state[at + Offset2];
        int start0 = state[at + Start0], length0 = state[at + Length0], offset0 = state[at + Offset0];
        int topsClear = state[at + TopsClear], slotsClear = state[at + SlotsClear];
        int searchAt = state[at + SearchAt], low = state[at + Low], longest = state[at + Longest], offset = state[at + Offset], back = state[at + Back];
        int candidate = state[at + Candidate], left = state[at + Left], chainPosition = state[at + ChainPosition];
        int repeat = state[at + Repeat], sourceRun = state[at + SourceRun], ahead = state[at + Ahead], ret = state[at + Return];
        int a = state[at + CompareA], b = state[at + CompareB], n = state[at + Compared], limit = state[at + CompareLimit], step = state[at + CompareStep];
        int compareReturn = state[at + CompareReturn];
        int current = state[at + Current], last = state[at + Last], bestAt = state[at + BestAt], bestLength = state[at + BestLength], bestOffset = state[at + BestOffset];
        int known = state[at + Known], knownExact = state[at + KnownExact], knownBack = state[at + KnownBack], knownBackExact = state[at + KnownBackExact];
        int lastGap = state[at + LastGap], lastFrom = state[at + LastFrom], lastEnd = state[at + LastEnd], farGap = 0, farReach = 0;

        int segment = 1 << meta[M.SegmentShift], block = 1 << meta[M.BlockShift], length = meta[M.Length];
        int start = wave + s * segment;
        int blockStart = start & ~(block - 1);
        int blockEnd = length - blockStart < block ? length : blockStart + block;
        int end = blockEnd - start < segment ? blockEnd : start + segment;
        // where the data begin that lie together with the block's, and the first position that a search may reach
        int origin = meta[M.Linked] != 0 ? 0 : blockStart;
        int prefix = origin, dictionaryStart = origin, dictionaryHeads = 0;
        bool small = false;
        if (with)
        {
            dictionaryStart = origin - meta[M.Dictionary];
            dictionaryHeads = meta[M.DictionaryHeads];
            small = (meta[M.Context] != 0) & (meta[M.Linked] == 0) & (blockEnd - blockStart <= M.SmallBlock);
            if (!small) prefix = dictionaryStart;
        }
        int lastSearch = blockEnd - M.MatchFindLimit, matchEnd = blockEnd - M.LastLiterals;
        int attempts = meta[M.Attempts], sufficient = meta[M.Sufficient];
        // levels 3 to 9 leave a block of up to 12 bytes alone, the others only one of up to 11
        if ((meta[M.Optimal] == 0) & (blockEnd - blockStart <= M.MatchFindLimit)) lastSearch = blockStart - 1;
        bool optimal = meta[M.Optimal] != 0, full = meta[M.Full] != 0, pattern = meta[M.Pattern] != 0;
        int favor = optimal & (start < favorUntil) ? 1 : 0;
        int slotCount = meta[M.SlotsPerSegment];
        int slotAt = s * slotCount * 2;
        int priceAt = s * PriceInts;
        int linkAt = Lz4RepeatKernels.Segment - wave, farAt = meta[M.Far];

        int work = 0;
        while ((phase != PDone) & (work < budget))
        {
            work++;
            int writeAt = 0, writeLength = 0, writeOffset = 0;
            bool search = false;
            // how far back the next candidate is, or the position whose link says it
            int move = 0, hop = -1;
            if (phase == PCompare)
            {
                // the bytes at a, a + step, ... against those at b, b + step, ...; a lies behind b
                int gap = a - b, period = gap, reach = 0;
                bool same = true, looked = false;
                while (same & (n < limit) & (work < budget))
                {
                    int p = a + step * n;
                    work++;
                    int jump = 0;
                    if (p < covered)
                    {
                        if ((n & 15) == 0)
                        {
                            int index = Lz4RepeatKernels.LinkIndex(p, origin, linkAt, with);
                            int run = runs[index];
                            int distance = run & 0xFFFF;
                            if (distance != 0)
                            {
                                if (gap % distance == 0)
                                {
                                    // all the bytes between are in the repeat if it goes back far enough
                                    int room = (int)((uint)links[index] >> 16) - (gap - distance);
                                    if (room >= 0) jump = step > 0 ? (int)((uint)run >> 16) : room + 1;
                                }
                            }
                        }
                    }
                    else
                    {
                        if (!looked)
                        {
                            // the repeat at the end of what has links goes on for as long at each multiple of its distance
                            looked = true;
                            int index = linkAt + covered - 1;
                            int distance = runs[index] & 0xFFFF;
                            if (distance != 0)
                            {
                                if ((gap % distance == 0) & ((int)((uint)links[index] >> 16) >= gap - distance)) period = distance;
                            }
                            reach = links[farAt + period];
                        }
                        if (p < reach) jump = step > 0 ? reach - p : p - covered + 1;
                        else
                        {
                            if ((step > 0) & (p < lastEnd))
                            {
                                if ((gap % lastGap == 0) & (p - gap + lastGap >= lastFrom)) jump = lastEnd - p;
                            }
                            if ((jump == 0) & (n + 16 <= limit))
                            {
                                int first = step > 0 ? p : p - 15;
                                bool all = true;
                                for (int k = 0; k < 16; k += 4)
                                {
                                    if (Lz4RepeatKernels.Read32(data, first + k) != Lz4RepeatKernels.Read32(data, first + k - gap)) all = false;
                                }
                                if (all) jump = 16;
                            }
                        }
                    }
                    if (jump != 0) n += jump;
                    else if (Lz4RepeatKernels.ByteAt(data, dictionary, p, origin, with) == Lz4RepeatKernels.ByteAt(data, dictionary, p - gap, origin, with)) n++;
                    else same = false;
                }
                if (n > limit) n = limit;
                if (!same | (n >= limit)) phase = compareReturn;
                if (looked & (step > 0))
                {
                    int until = a + n;
                    if (until > lastEnd)
                    {
                        lastGap = gap;
                        lastFrom = a;
                        lastEnd = until;
                    }
                    if ((until > reach) & (until > farReach) & (a <= Math.Max(covered, reach)))
                    {
                        farGap = period;
                        farReach = until;
                    }
                }
            }
            else if (phase == PCandidate)
            {
                int floor = prefix;
                if (with)
                {
                    if (small & (repeat != Inside) & (candidate < origin) & (left > 0))
                    {
                        // nothing more in the block: now the dictionary's own chain
                        int head = links[dictionaryHeads + Lz4RepeatKernels.Hash(data, searchAt, Lz4RepeatKernels.HashBits)];
                        candidate = head == -1 ? origin - 2 * Lz4RepeatKernels.Segment : origin + head;
                        repeat = Inside;
                        chainPosition = 0;
                        known = 0;
                        knownExact = 0;
                        knownBack = 0;
                        knownBackExact = 0;
                    }
                    if (repeat == Inside) floor = dictionaryStart;
                }
                int lowest = searchAt - M.MaxDistance;
                if (lowest < floor) lowest = floor;
                if ((candidate < lowest) | (left <= 0)) phase = ret;
                else
                {
                    left--;
                    ahead = 0;
                    phase = PCompared;
                    bool usable = (favor == 0) | (searchAt - candidate >= 8), inside = false;
                    if (with)
                    {
                        inside = candidate < origin;
                        if (repeat == Inside) usable = true;
                        if (inside & (candidate >= origin - 3)) usable = false;
                    }
                    if (usable)
                    {
                        // LZ4 looks at the two bytes that would make the match longer first; not in a dictionary, where one that is as long counts as well
                        int here = low + longest - 1, there = candidate - (searchAt - low) + longest - 1;
                        bool may = data[here] == Lz4RepeatKernels.ByteAt(data, dictionary, there, origin, with);
                        if (may & !inside) may = data[here + 1] == Lz4RepeatKernels.ByteAt(data, dictionary, there + 1, origin, with);
                        if (may) may = Lz4RepeatKernels.Read32(data, searchAt) == Lz4RepeatKernels.Read32At(data, dictionary, candidate, origin, with);
                        if (may)
                        {
                            a = searchAt;
                            b = candidate;
                            step = 1;
                            limit = matchEnd - searchAt;
                            if (with)
                            {
                                if (repeat == Inside) limit = Math.Min(limit, origin - candidate);
                            }
                            n = known > M.MinMatch ? known : M.MinMatch;
                            compareReturn = PAhead;
                            phase = knownExact != 0 ? PAhead : PCompare;
                        }
                    }
                }
            }
            else if (phase == PAhead)
            {
                ahead = n;
                known = n;
                knownExact = 1;
                a = searchAt - 1;
                b = candidate - 1;
                step = -1;
                limit = Math.Min(searchAt - low, candidate - (candidate < origin ? dictionaryStart : origin));
                n = Math.Min(knownBack, limit);
                compareReturn = PBack;
                phase = knownBackExact != 0 ? PBack : PCompare;
            }
            else if (phase == PBack)
            {
                ahead += n;
                knownBack = n;
                knownBackExact = (n < candidate - (candidate < origin ? dictionaryStart : origin)) | (n == searchAt - low) ? 1 : 0;
                if (ahead > longest)
                {
                    longest = ahead;
                    offset = searchAt - candidate;
                    back = n;
                }
                phase = PCompared;
            }
            else if (phase == PCompared)
            {
                phase = PCandidate;
                if (optimal & (ahead == longest) & (candidate + longest <= searchAt) & (repeat != Inside))
                {
                    // LZ4HC_chainSwap: go on in the chain of the position that leads furthest back. In a repeat none leads further than its distance.
                    int run = runs[Lz4RepeatKernels.LinkIndex(candidate, origin, linkAt, with)];
                    int farthest = (int)((uint)run >> 16) >= longest ? run & 0xFFFF : M.MaxDistance + 1;
                    if (with)
                    {
                        // but behind the dictionary's end some do, for its last three positions are in no chain
                        if ((candidate - farthest < origin) & (candidate + longest - 3 - farthest > origin - 3)) farthest = M.MaxDistance + 1;
                    }
                    int most = 1, accelerate = 16, k = 0;
                    while ((k < longest - 3) & (most < farthest))
                    {
                        int distance = Distance(links[Lz4RepeatKernels.LinkIndex(candidate + k, origin, linkAt, with)]);
                        if (small & (candidate + k - distance < origin)) distance = M.MaxDistance + 1;
                        int by = accelerate >> 4;
                        accelerate++;
                        if (distance > most)
                        {
                            most = distance;
                            chainPosition = k;
                            accelerate = 16;
                        }
                        k += by;
                        work++;
                    }
                    if (most > 1) move = most;
                }
                if (move == 0)
                {
                    bool follow = true;
                    if (pattern & (chainPosition == 0) & (repeat != Inside))
                    {
                        bool near;
                        if (candidate < covered) near = Distance(links[Lz4RepeatKernels.LinkIndex(candidate, origin, linkAt, with)]) == 1;
                        else near = Lz4RepeatKernels.Hash(data, candidate, Lz4RepeatKernels.HashBits) == Lz4RepeatKernels.Hash(data, candidate - 1, Lz4RepeatKernels.HashBits);
                        if (near)
                        {
                            if (repeat == Untested)
                            {
                                repeat = NoRun;
                                int v = data[searchAt];
                                if ((v == data[searchAt + 1]) & (v == data[searchAt + 2]) & (v == data[searchAt + 3]))
                                {
                                    repeat = InRun;
                                    follow = false;
                                    a = searchAt + 1;
                                    b = searchAt;
                                    step = 1;
                                    n = 3;
                                    limit = matchEnd - searchAt - 1;
                                    compareReturn = PSource;
                                    phase = PCompare;
                                }
                            }
                            else if (repeat == InRun)
                            {
                                phase = PRun;
                                follow = false;
                            }
                        }
                    }
                    if (follow)
                    {
                        int from = candidate + chainPosition;
                        if (from >= covered) hop = from;
                        else move = Distance(links[Lz4RepeatKernels.LinkIndex(from, origin, linkAt, with)]);
                        // the end of the search
                        if (with & (from < origin) & (from >= origin - 3)) move = 2 * Lz4RepeatKernels.Segment;
                    }
                }
            }
            else if (phase == PSource)
            {
                sourceRun = n + 1;
                phase = PRun;
            }
            else if (phase == PRun)
            {
                // the byte before the candidate: is a run of the same byte there?
                int c = candidate - 1;
                int lowest = searchAt - M.MaxDistance;
                if (lowest < prefix) lowest = prefix;
                bool same = c >= lowest;
                if (with & (c < origin) & (c >= origin - 3)) same = false;
                if (same) same = Lz4RepeatKernels.Read32At(data, dictionary, c, origin, with) == Lz4RepeatKernels.Read32(data, searchAt);
                if (same)
                {
                    a = c + 1;
                    b = c;
                    step = 1;
                    n = 3;
                    limit = Math.Min(matchEnd - c, sourceRun + 1) - 1;
                    compareReturn = PRunAhead;
                    phase = PCompare;
                }
                else
                {
                    int from = candidate + chainPosition;
                    phase = PCandidate;
                    if (from >= covered) hop = from;
                    else move = Distance(links[Lz4RepeatKernels.LinkIndex(from, origin, linkAt, with)]);
                }
            }
            else if (phase == PRunAhead)
            {
                int c = candidate - 1;
                int lowest = searchAt - M.MaxDistance;
                if (lowest < prefix) lowest = prefix;
                ahead = n + 1;
                a = c;
                b = c - 1;
                step = -1;
                n = 0;
                limit = c - lowest;
                compareReturn = PRunBack;
                phase = PCompare;
            }
            else if (phase == PRunBack)
            {
                int c = candidate - 1;
                phase = PCandidate;
                known = 0;
                knownExact = 0;
                knownBack = 0;
                knownBackExact = 0;
                if ((n + ahead >= sourceRun) & (ahead <= sourceRun))
                {
                    candidate = c + ahead - sourceRun;
                    if (with & (candidate < origin) & (candidate >= origin - 3)) candidate = origin;
                }
                else
                {
                    c -= n;
                    if (with & (c < origin) & (c >= origin - 3)) c = origin;
                    else if (low == searchAt)
                    {
                        int m = Math.Min(n + ahead, sourceRun);
                        if (longest < m)
                        {
                            longest = m;
                            offset = searchAt - c;
                        }
                        if (c >= covered) hop = c;
                        else c -= Distance(links[Lz4RepeatKernels.LinkIndex(c, origin, linkAt, with)]);
                    }
                    candidate = c;
                }
            }
            else if (phase == PHop)
            {
                // the position is a, and n have been looked at
                int hash = Lz4RepeatKernels.Hash(data, a, Lz4RepeatKernels.HashBits);
                bool found = false;
                while (!found & (work < budget))
                {
                    n++;
                    work++;
                    found = n > M.MaxDistance;
                    if (!found) found = Lz4RepeatKernels.Hash(data, a - n, Lz4RepeatKernels.HashBits) == hash;
                }
                if (found)
                {
                    candidate = a - n;
                    phase = PCandidate;
                }
            }
            else if (phase == PTop)
            {
                int inside = Math.Min(ip, end);
                while (topsClear < inside)
                {
                    tops[topsClear - wave] = 0;
                    topsClear++;
                    work++;
                }
                int slot = Math.Min((ip - start) >> 2, slotCount);
                while (slotsClear < slot)
                {
                    slots[slotAt + 2 * slotsClear] = 0;
                    slotsClear++;
                }
                if ((slotsClear == slot) & (slot < slotCount))
                {
                    // the slot of this position: what starts here or behind may still count
                    if (((slots[slotAt + 2 * slot + 1] >> 16) & 3) < (ip & 3)) slots[slotAt + 2 * slot] = 0;
                }
                if (ip > lastSearch)
                {
                    label = BlockEnd;
                    phase = PLeave;
                }
                else if (ip >= end)
                {
                    label = Top;
                    phase = PLeave;
                }
                else if (tops[ip - wave] == anchor + 1)
                {
                    // the earlier way was here: its sequences and its exit stand
                    phase = PDone;
                }
                else
                {
                    tops[ip - wave] = anchor + 1;
                    topsClear = ip + 1;
                    search = true;
                    searchAt = ip;
                    low = ip;
                    longest = M.MinMatch - 1;
                    ret = optimal ? PPrices : PFirst;
                }
            }
            else if (phase == PFirst)
            {
                if (longest < M.MinMatch)
                {
                    ip++;
                    phase = PTop;
                }
                else
                {
                    start0 = ip;
                    length0 = longest;
                    offset0 = offset;
                    length1 = longest;
                    offset1 = offset;
                    phase = PSearch2;
                }
            }
            else if (phase == PSearch2)
            {
                if (start0 >= end)
                {
                    label = Second;
                    phase = PLeave;
                }
                else
                {
                    ret = PFound2;
                    if (ip + length1 <= lastSearch)
                    {
                        search = true;
                        searchAt = ip + length1 - 2;
                        low = ip;
                        longest = length1;
                    }
                    else
                    {
                        longest = 0;
                        phase = PFound2;
                    }
                }
            }
            else if (phase == PFound2)
            {
                if (longest <= length1)
                {
                    writeAt = ip;
                    writeLength = length1;
                    writeOffset = offset1;
                    ip += length1;
                    phase = PTop;
                }
                else
                {
                    start2 = searchAt - back;
                    length2 = longest;
                    offset2 = offset;
                    if ((start0 < ip) & (start2 < ip + length0))
                    {
                        ip = start0;
                        length1 = length0;
                        offset1 = offset0;
                    }
                    if (start2 - ip < 3)
                    {
                        ip = start2;
                        length1 = length2;
                        offset1 = offset2;
                        phase = PSearch2;
                    }
                    else phase = PSearch3;
                }
            }
            else if (phase == PSearch3)
            {
                if (ip >= end)
                {
                    label = Third;
                    phase = PLeave;
                }
                else
                {
                    if (start2 - ip < 18)
                    {
                        int taken = Math.Min(length1, 18);
                        if (ip + taken > start2 + length2 - 4) taken = start2 - ip + length2 - 4;
                        int correction = taken - (start2 - ip);
                        if (correction > 0)
                        {
                            start2 += correction;
                            length2 -= correction;
                        }
                    }
                    ret = PFound3;
                    if (start2 + length2 <= lastSearch)
                    {
                        search = true;
                        searchAt = start2 + length2 - 3;
                        low = start2;
                        longest = length2;
                    }
                    else
                    {
                        longest = 0;
                        phase = PFound3;
                    }
                }
            }
            else if (phase == PFound3)
            {
                int start3 = searchAt - back;
                if (longest <= length2)
                {
                    // no better one: both are taken
                    if (start2 < ip + length1) length1 = start2 - ip;
                    writeAt = ip;
                    writeLength = length1;
                    writeOffset = offset1;
                    ip = start2;
                    length1 = length2;
                    offset1 = offset2;
                    phase = PSure;
                }
                else if (start3 < ip + length1 + 3)
                {
                    // not enough room for the second one: it goes
                    if (start3 >= ip + length1)
                    {
                        if (start2 < ip + length1)
                        {
                            int correction = ip + length1 - start2;
                            start2 += correction;
                            length2 -= correction;
                            if (length2 < M.MinMatch)
                            {
                                start2 = start3;
                                length2 = longest;
                                offset2 = offset;
                            }
                        }
                        writeAt = ip;
                        writeLength = length1;
                        writeOffset = offset1;
                        ip = start3;
                        length1 = longest;
                        offset1 = offset;
                        start0 = start2;
                        length0 = length2;
                        offset0 = offset2;
                        phase = PSearch2;
                    }
                    else
                    {
                        start2 = start3;
                        length2 = longest;
                        offset2 = offset;
                        phase = PSearch3;
                    }
                }
                else
                {
                    // three in a row: the first one is taken
                    if (start2 < ip + length1)
                    {
                        if (start2 - ip < 18)
                        {
                            if (length1 > 18) length1 = 18;
                            if (ip + length1 > start2 + length2 - 4) length1 = start2 - ip + length2 - 4;
                            int correction = length1 - (start2 - ip);
                            if (correction > 0)
                            {
                                start2 += correction;
                                length2 -= correction;
                            }
                        }
                        else length1 = start2 - ip;
                    }
                    writeAt = ip;
                    writeLength = length1;
                    writeOffset = offset1;
                    ip = start2;
                    length1 = length2;
                    offset1 = offset2;
                    start2 = start3;
                    length2 = longest;
                    offset2 = offset;
                    phase = PSearch3;
                }
            }
            else if (phase == PSure)
            {
                if (ip >= end)
                {
                    label = Sure;
                    phase = PLeave;
                }
                else
                {
                    writeAt = ip;
                    writeLength = length1;
                    writeOffset = offset1;
                    ip += length1;
                    phase = PTop;
                }
            }
            else if (phase == PPrices)
            {
                // the first match of a window
                int found = longest;
                if ((favor != 0) & (found > 18) & (found <= 36)) found = 18;
                if (longest < M.MinMatch)
                {
                    ip++;
                    phase = PTop;
                }
                else if (found > sufficient)
                {
                    writeAt = ip;
                    writeLength = found;
                    writeOffset = offset;
                    ip += found;
                    anchor = ip;
                    phase = PTop;
                }
                else
                {
                    int literals = ip - anchor;
                    for (int m = 0; m < found + 4; m++)
                    {
                        int price, before, way;
                        if (m > found)
                        {
                            price = SequencePrice(literals, found) + LiteralsPrice(m - found);
                            before = m - found;
                            way = 1 << 16;
                        }
                        else if (m < M.MinMatch)
                        {
                            price = LiteralsPrice(literals + m);
                            before = literals + m;
                            way = 1 << 16;
                        }
                        else
                        {
                            price = SequencePrice(literals, m);
                            before = literals;
                            way = (m << 16) | offset;
                        }
                        prices[priceAt + 3 * m] = price;
                        prices[priceAt + 3 * m + 1] = before;
                        prices[priceAt + 3 * m + 2] = way;
                    }
                    work += found;
                    last = found;
                    current = 1;
                    phase = PNext;
                }
            }
            else if (phase == PNext)
            {
                if ((current >= last) | (ip + current > lastSearch))
                {
                    int way = prices[priceAt + 3 * last + 2];
                    bestLength = way >> 16;
                    bestOffset = way & 0xFFFF;
                    bestAt = last - bestLength;
                    phase = PWay;
                }
                else
                {
                    int price = prices[priceAt + 3 * current];
                    bool skip = prices[priceAt + 3 * (current + 1)] <= price;
                    if (full & skip) skip = prices[priceAt + 3 * (current + 4)] < price + 3;
                    if (skip) current++;
                    else
                    {
                        search = true;
                        searchAt = ip + current;
                        low = searchAt;
                        longest = full ? M.MinMatch - 1 : last - current;
                        ret = PBetter;
                    }
                }
            }
            else if (phase == PBetter)
            {
                int found = longest;
                phase = PNext;
                if (found <= (full ? M.MinMatch - 1 : last - current)) current++;
                else
                {
                    if ((favor != 0) & (found > 18) & (found <= 36)) found = 18;
                    if ((found > sufficient) | (found + current >= Window))
                    {
                        // long enough: the window ends with it
                        bestLength = found;
                        bestOffset = offset;
                        bestAt = current;
                        last = current + 1;
                        phase = PWay;
                    }
                    else
                    {
                        int price = prices[priceAt + 3 * current], literals = prices[priceAt + 3 * current + 1];
                        bool behindLiterals = prices[priceAt + 3 * current + 2] >> 16 == 1;
                        int withoutLiterals = price - LiteralsPrice(literals);
                        for (int m = 1; m < M.MinMatch; m++)
                        {
                            int to = priceAt + 3 * (current + m);
                            int p = withoutLiterals + LiteralsPrice(literals + m);
                            if (p < prices[to])
                            {
                                prices[to] = p;
                                prices[to + 1] = literals + m;
                                prices[to + 2] = 1 << 16;
                            }
                        }
                        int before = 0;
                        if (behindLiterals)
                        {
                            before = literals;
                            price = 0;
                            if (current > literals) price = prices[priceAt + 3 * (current - literals)];
                        }
                        int priced = last + 3;
                        for (int m = M.MinMatch; m <= found; m++)
                        {
                            int position = current + m;
                            int to = priceAt + 3 * position;
                            int p = price + SequencePrice(before, m);
                            bool better = position > priced;
                            if (!better) better = p <= prices[to] - favor;
                            if (better)
                            {
                                if ((m == found) & (last < position)) last = position;
                                prices[to] = p;
                                prices[to + 1] = before;
                                prices[to + 2] = (m << 16) | offset;
                            }
                        }
                        price = prices[priceAt + 3 * last];
                        for (int m = 1; m < M.MinMatch; m++)
                        {
                            int to = priceAt + 3 * (last + m);
                            prices[to] = price + LiteralsPrice(m);
                            prices[to + 1] = m;
                            prices[to + 2] = 1 << 16;
                        }
                        work += found;
                        current++;
                    }
                }
            }
            else if (phase == PWay)
            {
                // back along the cheapest way; then the entries on it say where it goes on
                int k = bestAt;
                int carry = prices[priceAt + 3 * k + 2];
                int by = carry >> 16;
                while (by <= k)
                {
                    k -= by;
                    int next = prices[priceAt + 3 * k + 2];
                    prices[priceAt + 3 * k + 2] = carry;
                    carry = next;
                    by = carry >> 16;
                    work++;
                }
                current = 0;
                phase = PWrite;
            }
            else if (phase == PWrite)
            {
                if (current >= last) phase = PTop;
                else
                {
                    int way = prices[priceAt + 3 * current + 2];
                    int found = way >> 16, from = way & 0xFFFF;
                    if (current == bestAt)
                    {
                        found = bestLength;
                        from = bestOffset;
                    }
                    current += found;
                    if (found == 1) ip++;
                    else
                    {
                        writeAt = ip;
                        writeLength = found;
                        writeOffset = from;
                        ip += found;
                        anchor = ip;
                    }
                }
            }
            else
            {
                // PLeave: nothing of an earlier way is left, and the exit
                while (topsClear < end)
                {
                    tops[topsClear - wave] = 0;
                    topsClear++;
                }
                while (slotsClear < slotCount)
                {
                    slots[slotAt + 2 * slotsClear] = 0;
                    slotsClear++;
                }
                int exit = at - Run + Exit;
                bool goes = label != BlockEnd, one = goes & (label != Top), two = label == Third, zero = label == Second;
                state[exit + Label] = label;
                state[exit + Ip] = goes ? ip : 0;
                state[exit + Anchor] = goes ? anchor : 0;
                state[exit + Length1] = one ? length1 : 0;
                state[exit + Offset1] = one ? offset1 : 0;
                state[exit + Start2] = two ? start2 : 0;
                state[exit + Length2] = two ? length2 : 0;
                state[exit + Offset2] = two ? offset2 : 0;
                state[exit + Start0] = zero ? start0 : 0;
                state[exit + Length0] = zero ? length0 : 0;
                state[exit + Offset0] = zero ? offset0 : 0;
                phase = PDone;
            }

            if (writeLength != 0)
            {
                int slot = (writeAt - start) >> 2;
                while (slotsClear < slot)
                {
                    slots[slotAt + 2 * slotsClear] = 0;
                    slotsClear++;
                }
                slots[slotAt + 2 * slot] = writeLength;
                slots[slotAt + 2 * slot + 1] = writeOffset | ((writeAt & 3) << 16);
                slotsClear = slot + 1;
            }
            if (move != 0)
            {
                // Around the next candidate are the same bytes as around this one, as far as the repeat goes: that many need not be compared again.
                if (((known >= 16) | (knownBack >= 16)) & (repeat != Inside))
                {
                    int index = Lz4RepeatKernels.LinkIndex(candidate, origin, linkAt, with);
                    int run = runs[index];
                    int reach = 0, behind = 0;
                    if ((run & 0xFFFF) == move)
                    {
                        reach = (int)((uint)run >> 16);
                        behind = (int)((uint)links[index] >> 16);
                    }
                    if (known >= reach)
                    {
                        known = reach;
                        knownExact = 0;
                    }
                    if (knownBack >= behind)
                    {
                        knownBack = behind;
                        knownBackExact = 0;
                    }
                }
                else
                {
                    known = 0;
                    knownExact = 0;
                    knownBack = 0;
                    knownBackExact = 0;
                }
                candidate -= move;
            }
            if (search)
            {
                known = 0;
                knownExact = 0;
                knownBack = 0;
                knownBackExact = 0;
                if (searchAt >= covered) hop = searchAt;
                else candidate = searchAt - Distance(links[linkAt + searchAt]);
                left = attempts;
                offset = 0;
                back = 0;
                chainPosition = 0;
                repeat = Untested;
                phase = PCandidate;
            }
            if (hop >= 0)
            {
                known = 0;
                knownExact = 0;
                knownBack = 0;
                knownBackExact = 0;
                a = hop;
                n = 0;
                phase = PHop;
            }
        }

        state[at + Label] = label;
        state[at + Ip] = ip;
        state[at + Anchor] = anchor;
        state[at + Length1] = length1;
        state[at + Offset1] = offset1;
        state[at + Start2] = start2;
        state[at + Length2] = length2;
        state[at + Offset2] = offset2;
        state[at + Start0] = start0;
        state[at + Length0] = length0;
        state[at + Offset0] = offset0;
        state[at + Phase] = phase;
        state[at + TopsClear] = topsClear;
        state[at + SlotsClear] = slotsClear;
        state[at + SearchAt] = searchAt;
        state[at + Low] = low;
        state[at + Longest] = longest;
        state[at + Offset] = offset;
        state[at + Back] = back;
        state[at + Candidate] = candidate;
        state[at + Left] = left;
        state[at + ChainPosition] = chainPosition;
        state[at + Repeat] = repeat;
        state[at + SourceRun] = sourceRun;
        state[at + Ahead] = ahead;
        state[at + Return] = ret;
        state[at + CompareA] = a;
        state[at + CompareB] = b;
        state[at + Compared] = n;
        state[at + CompareLimit] = limit;
        state[at + CompareStep] = step;
        state[at + CompareReturn] = compareReturn;
        state[at + Current] = current;
        state[at + Last] = last;
        state[at + BestAt] = bestAt;
        state[at + BestLength] = bestLength;
        state[at + BestOffset] = bestOffset;
        state[at + Known] = known;
        state[at + KnownExact] = knownExact;
        state[at + KnownBack] = knownBack;
        state[at + KnownBackExact] = knownBackExact;
        state[at + LastGap] = lastGap;
        state[at + LastFrom] = lastFrom;
        state[at + LastEnd] = lastEnd;
        state[at + FarGap] = farGap;
        state[at + FarReach] = farReach;
    }

    /// <summary>A thread for each segment: its sequences.</summary>
    public static void CountKernel(Index1D i, ArrayView<int> slots, ArrayView<int> firsts, ArrayView<int> meta)
    {
        int count = meta[M.SlotsPerSegment];
        int at = i.X * count * 2;
        int found = 0;
        for (int k = 0; k < count; k++)
        {
            if (slots[at + 2 * k] != 0) found++;
        }
        firsts[i.X] = found;
    }

    /// <summary>A thread for each segment: its sequences into the wave's list.</summary>
    public static void GatherKernel(Index1D i, ArrayView<int> slots, ArrayView<int> firsts, ArrayView<int> sequences, ArrayView<int> meta, int wave)
    {
        int count = meta[M.SlotsPerSegment];
        int at = i.X * count * 2;
        int start = wave + (i.X << meta[M.SegmentShift]);
        int to = firsts[i.X] * Lz4SequenceKernels.SequenceInts;
        for (int k = 0; k < count; k++)
        {
            int length = slots[at + 2 * k];
            if (length != 0)
            {
                int v = slots[at + 2 * k + 1];
                sequences[to] = start + 4 * k + (v >> 16);
                sequences[to + 1] = length;
                sequences[to + 2] = v & 0xFFFF;
                to += Lz4SequenceKernels.SequenceInts;
            }
        }
    }
}

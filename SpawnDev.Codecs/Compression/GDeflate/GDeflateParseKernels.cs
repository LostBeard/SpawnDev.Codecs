// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// GDeflate, the second half of a tile: which matches are used, and where a block ends. A port of NVIDIA's libdeflate (deflate_compress.c, Copyright 2016 Eric Biggers, MIT)
// into kernels, byte for byte.
//
// Levels 1 to 7 take the matches in order, greedy or lazy: a thread for each tile. The same thread finds the ends of the blocks: libdeflate counts what a block is made of,
// and begins another one when the last 512 symbols and more look different.
//
// Levels 8 to 12 find the ends of the blocks first, from the longest matches. Then they look for the cheapest path through a block, from its end to its start: at each position
// the cheapest of a literal and all lengths of all matches, each with what the rest costs from there. The prices come from the codes that the path before leads to; so a block
// takes one to four passes, and begins with prices that lie between the last block's and the usual ones.
//   Side by side: a price only says something in comparison to others, and the best way from a position hardly depends on what comes a few hundred bytes later. So each
// segment of 512 bytes has a thread that counts from its own end, and takes the segments behind it as they were in the last round. When one of them changed where it was read,
// the segment runs again. The last segment is right from the start, and when nothing changes any more so are the others. That mostly takes two rounds.

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using B = SpawnDev.Codecs.Compression.GDeflate.GDeflateBlockKernels;
using M = SpawnDev.Codecs.Compression.GDeflate.GDeflateMeta;

namespace SpawnDev.Codecs.Compression.GDeflate;

internal static class GDeflateParseKernels
{
    /// <summary>No position has changed.</summary>
    public const int Never = int.MaxValue;
    /// <summary>What a byte costs before anything is known.</summary>
    private const int Guess = 20;
    /// <summary>libdeflate ends a block when it has remembered so many matches.</summary>
    private const int MostEntries = 1500000;

    /// <summary>A thread for each tile: at its start.</summary>
    public static void InitKernel(Index1D i, ArrayView<int> state, ArrayView<int> job, int first)
    {
        int s = i.X * M.StateInts;
        for (int k = 0; k < M.Starts; k++) state[s + k] = 0;
        state[s + M.Starts] = 0;
        state[s + M.Starts + 1] = 0;
        state[s + M.Blocks] = 1;
        int plain = job[M.Plain];
        if (plain != 0)
        {
            int n = M.TileLength(job, first + i.X);
            state[s + M.Starts + 2] = n;
            state[s + M.Starts + 3] = plain == M.PlainCodes ? n : 0;
            state[s + M.Phase] = M.Done;
        }
    }

    /// <summary>A thread for each byte of the wave: a token of its own, when no matches are looked for.</summary>
    public static void LiteralsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> tokens, ArrayView<int> job, int first)
    {
        int slot = i.X >> M.TileBits, p = i.X & (M.Tile - 1), tile = first + slot;
        if (p < M.TileLength(job, tile)) tokens[i.X] = data[(tile << M.TileBits) + p];
    }

    // ------------------------------------------------------------------ the ends of the blocks

    private static void Observe(ArrayView<int> state, int s, int kind)
    {
        state[s + M.New + kind] = state[s + M.New + kind] + 1;
        state[s + M.NewCount] = state[s + M.NewCount] + 1;
    }

    private static int LiteralKind(int value) => ((value >> 5) & 6) | (value & 1);

    /// <summary>True if the block ends after <paramref name="length"/> bytes, with <paramref name="rest"/> bytes behind it in the tile.</summary>
    private static bool EndsBlock(ArrayView<int> state, int s, int length, int rest)
    {
        bool ends = false;
        int added = state[s + M.NewCount];
        if (added >= 512 & length >= 10000 & rest >= 10000)
        {
            int before = state[s + M.OldCount];
            if (before > 0)
            {
                uint delta = 0;
                for (int k = 0; k < M.Kinds; k++)
                {
                    uint expected = (uint)state[s + M.Old + k] * (uint)added, actual = (uint)state[s + M.New + k] * (uint)before;
                    delta += actual > expected ? actual - expected : expected - actual;
                }
                ends = delta + (uint)(length >> 12) * (uint)before >= 200u * (uint)before;
            }
            if (!ends)
            {
                for (int k = 0; k < M.Kinds; k++)
                {
                    state[s + M.Old + k] = state[s + M.Old + k] + state[s + M.New + k];
                    state[s + M.New + k] = 0;
                }
                state[s + M.OldCount] = before + added;
                state[s + M.NewCount] = 0;
            }
        }
        return ends;
    }

    /// <summary>The next block begins at byte <paramref name="p"/> of the tile, with token <paramref name="token"/>.</summary>
    private static void NextBlock(ArrayView<int> state, int s, int p, int token)
    {
        int block = state[s + M.Blocks];
        state[s + M.Starts + 2 * block] = p;
        state[s + M.Starts + 2 * block + 1] = token;
        state[s + M.Blocks] = block + 1;
        for (int k = 0; k < 2 * M.Kinds; k++) state[s + M.New + k] = 0;
        state[s + M.NewCount] = 0;
        state[s + M.OldCount] = 0;
    }

    // ------------------------------------------------------------------ levels 1 to 7

    /// <summary>
    /// A thread for each tile: the matches in order, greedy or lazy, into tokens (a literal, or length &lt;&lt; 16 | distance), which take the place of the matches: no token stands
    /// behind the position that it is made from. Goes on in the next launch after about <paramref name="budget"/> steps.
    /// </summary>
    public static void WalkKernel(Index1D i, ArrayView<byte> data, ArrayView<int> tokens, ArrayView<int> second, ArrayView<int> state, ArrayView<int> signals, ArrayView<int> job,
        int first, int round, int budget)
    {
        int s = i.X * M.StateInts;
        if (state[s + M.Phase] == M.Walking)
        {
            int tile = first + i.X, at = i.X << M.TileBits, start = tile << M.TileBits;
            int n = M.TileLength(job, tile), nice = job[M.Nice];
            bool lazy = job[M.Lazy] != 0;
            int p = state[s + M.Position], t = state[s + M.Tokens];
            int begin = state[s + M.Starts + 2 * state[s + M.Blocks] - 2];
            int steps = 0;
            bool going = p < n;
            while (going)
            {
                int match = tokens[at + p];
                int length = match >> 16, distance = match & 0xFFFF;
                if (length < 3)
                {
                    int value = data[start + p];
                    tokens[at + t] = value;
                    Observe(state, s, LiteralKind(value));
                    p++;
                }
                else
                {
                    bool looking = true;
                    while (looking)
                    {
                        looking = false;
                        int enough = IntrinsicMath.Min(nice, n - p);
                        if (length >= enough)
                        {
                            int whole = M.Common(data, start + p - distance, start + p, length, n - p);
                            steps += (whole - length) >> 2;
                            length = whole;
                        }
                        Observe(state, s, length >= 9 ? 9 : 8);
                        if (lazy & length < enough & p + 1 < n)
                        {
                            int other = second[at + p + 1];
                            int longer = (other >> 16) & 0xFF;
                            // a match of three bytes only gives way if the next position has one before it with the same hash of three
                            bool counts = length > 3 | (other >> 24) == 0;
                            if (longer > length & counts)
                            {
                                tokens[at + t] = data[start + p];
                                t++;
                                p++;
                                length = longer;
                                distance = other & 0xFFFF;
                                looking = true;
                            }
                        }
                        steps++;
                    }
                    tokens[at + t] = (length << 16) | distance;
                    p += length;
                }
                t++;
                steps++;
                if (p < n)
                {
                    if (EndsBlock(state, s, p - begin, n - p))
                    {
                        NextBlock(state, s, p, t);
                        begin = p;
                    }
                }
                going = p < n & steps < budget;
            }
            state[s + M.Position] = p;
            state[s + M.Tokens] = t;
            if (p < n) Atomic.Max(ref signals[M.Unfinished], round);
            else
            {
                int blocks = state[s + M.Blocks], end = s + M.Starts + 2 * blocks;
                state[end] = n;
                state[end + 1] = t;
                state[s + M.Phase] = M.Done;
                Atomic.Max(ref signals[M.MostBlocks], blocks);
            }
        }
    }

    // ------------------------------------------------------------------ levels 8 to 12

    /// <summary>
    /// A thread for each tile: the ends of its blocks. Inside a match of the level's "nice" length and more libdeflate looks for no others: their slots become 0, the first one
    /// the match's whole length &lt;&lt; 8.
    /// </summary>
    public static void BlocksKernel(Index1D i, ArrayView<byte> data, ArrayView<int> slots, ArrayView<int> pool, ArrayView<int> state, ArrayView<int> signals, ArrayView<int> job,
        int first, int round, int budget)
    {
        int s = i.X * M.StateInts;
        if (state[s + M.Phase] == M.Walking)
        {
            int tile = first + i.X, at = i.X << M.TileBits, start = tile << M.TileBits, poolAt = i.X * job[M.Pool];
            int n = M.TileLength(job, tile), nice = job[M.Nice];
            int p = state[s + M.Position], observe = state[s + M.NextObservation], entries = state[s + M.Entries];
            int begin = state[s + M.Starts + 2 * state[s + M.Blocks] - 2];
            int steps = 0;
            bool going = p < n;
            while (going)
            {
                int enough = IntrinsicMath.Min(nice, n - p);
                int best = 0, count = 0;
                if (n - p < 5) slots[at + p] = 0;
                else
                {
                    int slot = slots[at + p];
                    count = slot & 255;
                    best = 3;
                    if (count > 0)
                    {
                        int match = pool[poolAt + (slot >> 8) + count - 1];
                        best = match >> 16;
                        if (best >= enough) best = M.Common(data, start + p - (match & 0xFFFF), start + p, best, n - p);
                    }
                }
                if (p >= observe)
                {
                    if (best >= 4)
                    {
                        Observe(state, s, best >= 9 ? 9 : 8);
                        observe = p + best;
                    }
                    else
                    {
                        Observe(state, s, LiteralKind(data[start + p]));
                        observe = p + 1;
                    }
                }
                entries += count + 1;
                p++;
                if (best >= 5 & best >= enough)
                {
                    slots[at + p] = best << 8;
                    for (int k = 1; k < best - 1; k++) slots[at + p + k] = 0;
                    p += best - 1;
                    entries += best - 1;
                    steps += best >> 1;
                }
                steps++;
                if (p < n)
                {
                    bool ends = entries >= MostEntries;
                    if (!ends) ends = EndsBlock(state, s, p - begin, n - p);
                    if (ends)
                    {
                        NextBlock(state, s, p, 0);
                        begin = p;
                        observe = p;
                        entries = 0;
                    }
                }
                going = p < n & steps < budget;
            }
            state[s + M.Position] = p;
            state[s + M.NextObservation] = observe;
            state[s + M.Entries] = entries;
            if (p < n) Atomic.Max(ref signals[M.Unfinished], round);
            else
            {
                int blocks = state[s + M.Blocks];
                state[s + M.Starts + 2 * blocks] = n;
                Atomic.Max(ref signals[M.MostBlocks], blocks);
                StartBlock(state, s, 0);
                state[s + M.Phase] = M.OnPath;
            }
        }
    }

    /// <summary>A thread for each position of the wave: prices before the first round.</summary>
    public static void GuessKernel(Index1D i, ArrayView<int> prices) => prices[i.X] = Guess * (M.Segment - (i.X & (M.Segment - 1)));

    /// <summary>The first prices of a block, and all its segments are to run.</summary>
    private static void StartBlock(ArrayView<int> state, int s, int block)
    {
        for (int k = 0; k < 256; k++) StartPrice(state, s + M.LiteralPrice + k, 66, block);
        for (int k = 0; k < 29; k++) StartPrice(state, s + M.LengthPrice + k, 60 + 8 * M.LengthExtra(k), block);
        for (int k = 0; k < 32; k++) StartPrice(state, s + M.DistancePrice + k, 39 + 8 * M.DistanceExtra(k), block);
        state[s + M.Block] = block;
        state[s + M.Pass] = 0;
        int from = state[s + M.Starts + 2 * block], to = state[s + M.Starts + 2 * block + 2];
        for (int j = from >> M.SegmentBits; j <= (to - 1) >> M.SegmentBits; j++)
        {
            // as GuessKernel left the prices of the positions
            int end = (j + 1) << M.SegmentBits;
            int start = IntrinsicMath.Max(from, j << M.SegmentBits);
            state[s + M.Dirty + j] = 1;
            state[s + M.OldBase + j] = Guess * (end - start);
            state[s + M.OldLow + j] = Guess;
            state[s + M.OldLowAt + j] = end - 1;
        }
    }

    private static void StartPrice(ArrayView<int> state, int at, int usual, int block)
    {
        int price = usual;
        if (block > 0) price = state[at] + ((usual - state[at]) >> 1);
        state[at] = price;
    }

    /// <summary>
    /// A thread for each segment of each tile: the cheapest way from each of its positions to the end of the segment and on, if it has to run. <paramref name="known"/> are the
    /// prices of the other segments' positions, <paramref name="prices"/> the new ones, both counted from the end of their own segment. <paramref name="items"/>: length | distance &lt;&lt; 16
    /// (length 1 = a literal); <paramref name="exits"/>: where the way leaves the segment.
    /// </summary>
    public static void PathKernel(Index1D i, ArrayView<byte> data, ArrayView<int> slots, ArrayView<int> pool, ArrayView<int> known, ArrayView<int> prices, ArrayView<int> items,
        ArrayView<int> exits, ArrayView<int> state, ArrayView<int> job, int first)
    {
        int slot = i.X / M.Segments, j = i.X - slot * M.Segments;
        int s = slot * M.StateInts;
        bool runs = false;
        if (state[s + M.Phase] == M.OnPath) runs = state[s + M.Dirty + j] != 0;
        if (runs)
        {
            int tile = first + slot, at = slot << M.TileBits, start = tile << M.TileBits, poolAt = slot * job[M.Pool];
            int n = M.TileLength(job, tile), nice = job[M.Nice];
            int block = s + M.Starts + 2 * state[s + M.Block];
            int blockEnd = state[block + 2];
            int from = IntrinsicMath.Max(state[block], j << M.SegmentBits), end = IntrinsicMath.Min(blockEnd, (j + 1) << M.SegmentBits);
            int high = 0, low = int.MaxValue, lowAt = 0;
            int behind = 0;
            for (int p = end - 1; p >= from; p--)
            {
                int best = state[s + M.LiteralPrice + data[start + p]] + behind;
                int item = 1;
                int found = slots[at + p], count = found & 255;
                if (count > 0)
                {
                    int enough = IntrinsicMath.Min(nice, n - p);
                    int length = 3, slotEnd = 2, lengthPrice = 0;
                    // what the first position of the segment that a match reaches costs, counted from this segment's end; behind that position: the end of that segment
                    int beyond = 0;
                    if (p + 3 > end & end < blockEnd) beyond = -known[at + end];
                    for (int k = 0; k < count; k++)
                    {
                        int match = pool[poolAt + (found >> 8) + k];
                        int distance = match & 0xFFFF, longest = match >> 16;
                        if (longest >= enough) longest = slots[at + p + 1] >> 8;
                        longest = IntrinsicMath.Min(longest, blockEnd - p);
                        int distancePrice = state[s + M.DistancePrice + DeflateGpu.DistSymbol(distance)];
                        while (length <= longest)
                        {
                            if (length > slotEnd)
                            {
                                int symbol = M.LengthSlot(length);
                                lengthPrice = state[s + M.LengthPrice + symbol];
                                slotEnd = SlotEnd(symbol);
                            }
                            int q = p + length, use = length, next = length + 1;
                            int rest;
                            if (q < end) rest = prices[at + q];
                            else if (q == blockEnd) rest = beyond;
                            else
                            {
                                int price = known[at + q];
                                rest = price + beyond;
                                if ((q & (M.Segment - 1)) == 0)
                                {
                                    rest = beyond;
                                    beyond -= price;
                                    // all lengths up to the end of the segment cost the same but for where they lead, and the first of the cheapest places wins
                                    if (length >= 258 & q + M.Segment <= p + longest)
                                    {
                                        int other = s + (q >> M.SegmentBits);
                                        rest = state[other + M.OldLow] + beyond;
                                        use = state[other + M.OldLowAt] - p;
                                        next = length + M.Segment;
                                    }
                                }
                            }
                            int total = distancePrice + lengthPrice + rest;
                            if (total < best)
                            {
                                best = total;
                                item = use | (distance << 16);
                            }
                            length = next;
                        }
                    }
                    if (length > 3) high = IntrinsicMath.Max(high, p + length - 1);
                }
                prices[at + p] = best;
                items[at + p] = item;
                int to = p + (item & 0xFFFF);
                if (to < end) to = exits[at + to];
                exits[at + p] = to;
                // the first of the lowest ones: libdeflate takes a longer match only if it is cheaper
                if (best <= low)
                {
                    low = best;
                    lowAt = p;
                }
                behind = best;
            }
            state[s + M.High + j] = high;
            state[s + M.Base + j] = behind;
            state[s + M.Low + j] = low;
            state[s + M.LowAt + j] = lowAt;
        }
    }

    /// <summary>The longest match of a length slot.</summary>
    private static int SlotEnd(int slot)
    {
        int end = slot + 3;
        if (slot >= 28) end = M.Tile;
        else if (slot >= 8)
        {
            int extra = (slot >> 2) - 1;
            end = 2 + (((slot & 3) + 5) << extra);
            if (slot == 27) end = 257;
        }
        return end;
    }

    /// <summary>
    /// A thread for each position of the wave: the new prices for the other segments. <paramref name="changed"/> gets the first position of each segment that is no longer
    /// as much dearer or cheaper than the segment's first one as it was.
    /// </summary>
    public static void PublishKernel(Index1D i, ArrayView<int> known, ArrayView<int> prices, ArrayView<int> state, ArrayView<int> changed)
    {
        int slot = i.X >> M.TileBits, p = i.X & (M.Tile - 1), j = p >> M.SegmentBits;
        int s = slot * M.StateInts;
        bool runs = false;
        if (state[s + M.Phase] == M.OnPath) runs = state[s + M.Dirty + j] != 0;
        if (runs)
        {
            int block = s + M.Starts + 2 * state[s + M.Block];
            if (p >= state[block] & p < state[block + 2])
            {
                int price = prices[i.X];
                if (price - state[s + M.Base + j] != known[i.X] - state[s + M.OldBase + j]) Atomic.Min(ref changed[slot * M.Segments + j], p);
                known[i.X] = price;
            }
        }
    }

    /// <summary>Threads of a group of <see cref="TurnKernel"/>, at most.</summary>
    public const int TurnLanes = M.Segments;

    // Shared memory of TurnKernel: the counts of all symbols, the lengths of their codes, and what making them takes; then whether the path is there, and whether it is the last.
    private const int Lengths = B.Counted, LiteralAt = Lengths + B.Counted, DistanceAt = LiteralAt + B.LiteralScratch, Found = DistanceAt + B.DistanceScratch, Last = Found + 1, TurnInts = Last + 1;

    /// <summary>
    /// A group for each tile, after each round: finds the segments that have to run again. If there are none it follows the path, and either takes the prices of the next pass from
    /// the codes that it leads to, or writes its tokens and goes on with the next block.
    /// </summary>
    public static void TurnKernel(ArrayView<byte> data, ArrayView<int> items, ArrayView<int> exits, ArrayView<int> state, ArrayView<int> changed, ArrayView<int> signals, ArrayView<int> job,
        int first, int round)
    {
        var h = SharedMemory.Allocate<int>(TurnInts);
        int lane = Group.IdxX, lanes = Group.DimX, slot = Grid.IdxX;
        int s = slot * M.StateInts, at = slot << M.TileBits, start = (first + slot) << M.TileBits;
        if (lane == 0)
        {
            h[Found] = 0;
            h[Last] = 0;
            if (state[s + M.Phase] == M.OnPath)
            {
                if (Settled(state, s, changed, slot * M.Segments))
                {
                    h[Found] = 1;
                    if (state[s + M.Pass] == job[M.Passes] - 1) h[Last] = 1;
                    Enter(exits, at, state, s);
                }
            }
        }
        Group.Barrier();
        bool found = Group.BarrierAnd(h[Found] != 0), last = Group.BarrierAnd(h[Last] != 0);
        if (found)
        {
            for (int k = lane; k < B.Counted; k += lanes) h[k] = 0;
            Group.Barrier();
            for (int j = lane; j < M.Segments; j += lanes)
            {
                int p = state[s + M.Entry + j], count = 0;
                if (p >= 0)
                {
                    int end = SegmentEnd(state, s, j);
                    while (p < end)
                    {
                        int item = items[at + p], length = item & 0xFFFF;
                        if (length == 1) Atomic.Add(ref h[(int)data[start + p]], 1);
                        else
                        {
                            Atomic.Add(ref h[257 + M.LengthSlot(length)], 1);
                            Atomic.Add(ref h[M.LiteralSymbols + DeflateGpu.DistSymbol(item >>> 16)], 1);
                        }
                        p += length;
                        count++;
                    }
                }
                state[s + M.Count + j] = count;
            }
            Group.Barrier();
            if (!last)
            {
                B.Rank(h, 0, M.LiteralSymbols, LiteralAt, lane, lanes);
                B.Rank(h, M.LiteralSymbols, M.DistanceSymbols, DistanceAt, lane, lanes);
                Group.Barrier();
                if (lane == 0)
                {
                    B.Lengths(h, 0, M.LiteralSymbols, 14, Lengths, LiteralAt);
                    B.Lengths(h, M.LiteralSymbols, M.DistanceSymbols, 15, Lengths + M.LiteralSymbols, DistanceAt);
                    NextPass(h, state, s);
                }
            }
            else
            {
                if (lane == 0)
                {
                    int t = state[s + M.Tokens];
                    state[s + M.Starts + 2 * state[s + M.Block] + 1] = t;
                    for (int j = 0; j < M.Segments; j++)
                    {
                        int count = state[s + M.Count + j];
                        state[s + M.Count + j] = t;
                        t += count;
                    }
                    state[s + M.Tokens] = t;
                }
                Group.Barrier();
                // The tokens go where the exits are. This block's have been used, and those of the next one lie behind.
                for (int j = lane; j < M.Segments; j += lanes)
                {
                    int p = state[s + M.Entry + j], t = state[s + M.Count + j];
                    if (p >= 0)
                    {
                        int end = SegmentEnd(state, s, j);
                        while (p < end)
                        {
                            int item = items[at + p], length = item & 0xFFFF;
                            exits[at + t] = length == 1 ? data[start + p] : (length << 16) | (item >>> 16);
                            t++;
                            p += length;
                        }
                    }
                }
                Group.Barrier();
                if (lane == 0)
                {
                    int next = state[s + M.Block] + 1;
                    if (next < state[s + M.Blocks]) StartBlock(state, s, next);
                    else
                    {
                        state[s + M.Starts + 2 * next + 1] = state[s + M.Tokens];
                        state[s + M.Phase] = M.Done;
                    }
                }
            }
        }
        if (lane == 0)
        {
            if (state[s + M.Phase] == M.OnPath) Atomic.Max(ref signals[M.Unfinished], round);
        }
    }

    /// <summary>Where a segment ends, or the block in it.</summary>
    private static int SegmentEnd(ArrayView<int> state, int s, int j)
        => IntrinsicMath.Min(state[s + M.Starts + 2 * state[s + M.Block] + 2], (j + 1) << M.SegmentBits);

    /// <summary>Sets which segments of the block run in the next round; true if none does.</summary>
    private static bool Settled(ArrayView<int> state, int s, ArrayView<int> changed, int changedAt)
    {
        int block = s + M.Starts + 2 * state[s + M.Block];
        int from = state[block] >> M.SegmentBits, blockEnd = state[block + 2], to = (blockEnd - 1) >> M.SegmentBits;
        bool settled = true;
        for (int j = from; j <= to; j++)
        {
            int high = state[s + M.High + j], dirty = 0;
            int reached = IntrinsicMath.Min(high >> M.SegmentBits, to);
            for (int k = j + 1; k <= reached; k++)
            {
                if (changed[changedAt + k] <= high) dirty = 1;
                // a match that goes further counts with the whole segment
                if (IntrinsicMath.Min(blockEnd, (k + 1) << M.SegmentBits) <= high)
                {
                    if (state[s + M.Base + k] != state[s + M.OldBase + k]) dirty = 1;
                }
            }
            state[s + M.Dirty + j] = dirty;
            if (dirty != 0) settled = false;
        }
        for (int j = from; j <= to; j++)
        {
            state[s + M.OldBase + j] = state[s + M.Base + j];
            state[s + M.OldLow + j] = state[s + M.Low + j];
            state[s + M.OldLowAt + j] = state[s + M.LowAt + j];
            changed[changedAt + j] = Never;
        }
        return settled;
    }

    /// <summary>The path's first position in each segment, -1 where a match goes past the whole segment or the block does not reach.</summary>
    private static void Enter(ArrayView<int> exits, int at, ArrayView<int> state, int s)
    {
        int block = s + M.Starts + 2 * state[s + M.Block];
        int p = state[block], blockEnd = state[block + 2];
        for (int j = 0; j < M.Segments; j++)
        {
            int entry = -1;
            if (p < blockEnd & p < (j + 1) << M.SegmentBits)
            {
                entry = p;
                p = exits[at + p];
            }
            state[s + M.Entry + j] = entry;
        }
    }

    /// <summary>The prices from the lengths of the codes; a symbol that has none costs as much as a rare one.</summary>
    private static void NextPass(ArrayView<int> h, ArrayView<int> state, int s)
    {
        for (int k = 0; k < 256; k++)
        {
            int bits = h[Lengths + k];
            if (bits == 0) bits = 13;
            state[s + M.LiteralPrice + k] = bits << 3;
        }
        for (int k = 0; k < 29; k++)
        {
            int bits = h[Lengths + 257 + k];
            if (bits == 0) bits = 13;
            state[s + M.LengthPrice + k] = (bits + M.LengthExtra(k)) << 3;
        }
        for (int k = 0; k < 32; k++)
        {
            int bits = h[Lengths + M.LiteralSymbols + k];
            if (bits == 0) bits = 10;
            state[s + M.DistancePrice + k] = (bits + M.DistanceExtra(k)) << 3;
        }
        state[s + M.Pass] = state[s + M.Pass] + 1;
        int block = s + M.Starts + 2 * state[s + M.Block];
        for (int j = state[block] >> M.SegmentBits; j <= (state[block + 2] - 1) >> M.SegmentBits; j++) state[s + M.Dirty + j] = 1;
    }
}

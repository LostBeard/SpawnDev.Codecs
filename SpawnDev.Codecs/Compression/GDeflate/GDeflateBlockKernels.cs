// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// GDeflate, the blocks of a tile and its bytes: a port of NVIDIA's libdeflate (deflate_compress.c, Copyright 2016 Eric Biggers, MIT; the 32 streams: Copyright 2020-2022
// NVIDIA, Apache 2.0) into kernels, byte for byte.
//   Plan     a group of threads for each block: the codes of its symbols, their lengths in the block's header, and the cheapest of the three kinds of block.
//   Emit     32 threads for each tile, one for each of its streams.
//   Layout   one thread, a step a tile: where each one goes. Then a thread for each byte takes them there.
//
// A decoder reads the 32 streams side by side, 32 bits at a time, and asks for the next ones when it has fewer left. So the words stand in the order in which it asks: a writer
// has to know what the decoder does. The symbols go around the streams. One that got a match writes its distance the next time around, and the others take the next symbols.
// For each time around, a sum over the threads tells each of them its symbol, and a second one where its next word goes.

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using M = SpawnDev.Codecs.Compression.GDeflate.GDeflateMeta;

namespace SpawnDev.Codecs.Compression.GDeflate;

internal static class GDeflateBlockKernels
{
    // ------------------------------------------------------------------ codes, made in shared memory

    /// <summary>The symbols of both alphabets, which are counted side by side.</summary>
    public const int Counted = M.LiteralSymbols + M.DistanceSymbols;
    /// <summary>Lengths of codes that exist, and two more.</summary>
    private const int Levels = 18;
    /// <summary>Ints that making the code of the literals and lengths takes, and that of the distances.</summary>
    public const int LiteralScratch = M.LiteralSymbols + Levels, DistanceScratch = M.DistanceSymbols + 2 * Levels;
    private const int PreScratch = M.PreSymbols + 2 * Levels;

    /// <summary>All threads: the symbols that occur, count &lt;&lt; 10 | symbol, rare ones first and equal ones in their order, to <paramref name="at"/>. The counts must be there.</summary>
    public static void Rank(ArrayView<int> h, int countsAt, int symbols, int at, int lane, int lanes)
    {
        for (int i = lane; i < symbols; i += lanes)
        {
            int count = h[countsAt + i];
            if (count > 0)
            {
                int place = 0;
                for (int j = 0; j < symbols; j++)
                {
                    int other = h[countsAt + j];
                    if (other > 0 & (other < count | (other == count & j < i))) place++;
                }
                h[at + place] = (count << 10) | i;
            }
        }
    }

    /// <summary>
    /// One thread, after <see cref="Rank"/>: the lengths of the codes (0 = the symbol does not occur). libdeflate makes Huffman's tree in place; where a code would become
    /// longer than <paramref name="limit"/>, it splits the longest one that is shorter.
    /// </summary>
    public static void Lengths(ArrayView<int> h, int countsAt, int symbols, int limit, int lengthsAt, int at)
    {
        int used = 0, only = 0;
        for (int k = 0; k < symbols; k++)
        {
            h[lengthsAt + k] = 0;
            if (h[countsAt + k] > 0)
            {
                used++;
                only = k;
            }
        }
        if (used == 1)
        {
            // a code of two symbols all the same
            h[lengthsAt] = 1;
            h[lengthsAt + (only == 0 ? 1 : only)] = 1;
        }
        if (used > 1)
        {
            // The inner nodes take the places of the symbols that are in the tree. A node's upper bits are its count, then its parent, then its depth.
            int leaf = 0, inner = 0, made = 0;
            while (made < used - 1)
            {
                int sum = 0;
                for (int side = 0; side < 2; side++)
                {
                    bool takesLeaf = false;
                    if (leaf < used)
                    {
                        takesLeaf = inner == made;
                        if (!takesLeaf) takesLeaf = h[at + leaf] >> 10 <= h[at + inner] >> 10;
                    }
                    int node = takesLeaf ? leaf : inner;
                    if (takesLeaf) leaf++;
                    else inner++;
                    sum += h[at + node] >> 10;
                    h[at + node] = (h[at + node] & 1023) | (made << 10);
                }
                h[at + made] = (h[at + made] & 1023) | (sum << 10);
                made++;
            }

            int levels = at + symbols;
            for (int k = 0; k < Levels; k++) h[levels + k] = 0;
            h[levels + 1] = 2;
            int root = used - 2;
            h[at + root] = h[at + root] & 1023;
            for (int node = root - 1; node >= 0; node--)
            {
                int own = h[at + node];
                int depth = (h[at + (own >> 10)] >> 10) + 1;
                h[at + node] = (own & 1023) | (depth << 10);
                int level = depth;
                if (level >= limit)
                {
                    level = limit - 1;
                    while (h[levels + level] == 0) level--;
                }
                h[levels + level] = h[levels + level] - 1;
                h[levels + level + 1] = h[levels + level + 1] + 2;
            }
            int place = 0;
            for (int level = limit; level > 0; level--)
            {
                int codes = h[levels + level];
                for (int k = 0; k < codes; k++) h[lengthsAt + (h[at + place + k] & 1023)] = level;
                place += codes;
            }
        }
    }

    /// <summary>One thread: the codes that belong to the lengths, as they are written (first bit lowest) | length &lt;&lt; 16.</summary>
    private static void Codes(ArrayView<int> h, int lengthsAt, int symbols, int at, ArrayView<int> codes, int to)
    {
        for (int k = 0; k < 2 * Levels; k++) h[at + k] = 0;
        for (int k = 0; k < symbols; k++)
        {
            int length = h[lengthsAt + k];
            if (length > 0) h[at + length] = h[at + length] + 1;
        }
        int next = at + Levels;
        for (int length = 2; length < Levels - 1; length++) h[next + length] = (h[next + length - 1] + h[at + length - 1]) << 1;
        for (int k = 0; k < symbols; k++)
        {
            int length = h[lengthsAt + k], code = 0;
            if (length > 0)
            {
                int value = h[next + length];
                h[next + length] = value + 1;
                code = (int)DeflateGpu.ReverseBits((uint)value, length) | (length << 16);
            }
            codes[to + k] = code;
        }
    }

    // ------------------------------------------------------------------ the plan of a block

    /// <summary>Threads of a group of <see cref="PlanKernel"/>, at most.</summary>
    public const int PlanLanes = 256;

    private const int LengthsAt = Counted, LiteralAt = LengthsAt + Counted, DistanceAt = LiteralAt + LiteralScratch, PreCounts = DistanceAt + DistanceScratch, PreLengthsAt = PreCounts + M.PreSymbols,
        PreAt = PreLengthsAt + M.PreSymbols, PlanInts = PreAt + PreScratch;

    /// <summary>A group for each block (<paramref name="blocks"/> to a tile) of the wave: its codes, and its kind.</summary>
    public static void PlanKernel(ArrayView<int> tokens, ArrayView<int> state, ArrayView<int> codes, int blocks)
    {
        var h = SharedMemory.Allocate<int>(PlanInts);
        int lane = Group.IdxX, lanes = Group.DimX;
        int slot = Grid.IdxX / blocks, block = Grid.IdxX - slot * blocks;
        int s = slot * M.StateInts;
        bool active = Group.BarrierAnd(block < state[s + M.Blocks]);
        if (active)
        {
            int at = slot << M.TileBits, start = s + M.Starts + 2 * block;
            int bytes = state[start + 2] - state[start];
            int from = state[start + 1], to = state[start + 3];
            for (int k = lane; k < PlanInts; k += lanes) h[k] = 0;
            Group.Barrier();
            for (int t = from + lane; t < to; t += lanes)
            {
                int token = tokens[at + t];
                if ((uint)token < 256) Atomic.Add(ref h[token], 1);
                else
                {
                    Atomic.Add(ref h[257 + M.LengthSlot(token >>> 16)], 1);
                    Atomic.Add(ref h[M.LiteralSymbols + DeflateGpu.DistSymbol(token & 0xFFFF)], 1);
                }
            }
            if (lane == 0) Atomic.Add(ref h[256], 1);
            Group.Barrier();
            Rank(h, 0, M.LiteralSymbols, LiteralAt, lane, lanes);
            Rank(h, M.LiteralSymbols, M.DistanceSymbols, DistanceAt, lane, lanes);
            Group.Barrier();
            if (lane == 0) Choose(h, codes, Grid.IdxX * M.CodeInts, bytes);
        }
    }

    private static void Choose(ArrayView<int> h, ArrayView<int> codes, int b, int bytes)
    {
        const int DistanceLengthsAt = LengthsAt + M.LiteralSymbols;
        Lengths(h, 0, M.LiteralSymbols, 14, LengthsAt, LiteralAt);
        Lengths(h, M.LiteralSymbols, M.DistanceSymbols, 15, DistanceLengthsAt, DistanceAt);

        // the lengths in the header: those behind the last one that is used are left out
        int literals = M.LiteralSymbols, distances = M.DistanceSymbols;
        while (literals > 257 & h[LengthsAt + literals - 1] == 0) literals--;
        while (distances > 1 & h[DistanceLengthsAt + distances - 1] == 0) distances--;
        int items = 0, all = literals + distances, r = 0;
        while (r < all)
        {
            int length = HeaderLength(h, r, literals), end = r + 1;
            while (end < all & HeaderLength(h, end, literals) == length) end++;
            if (length == 0)
            {
                while (end - r >= 11)
                {
                    int more = IntrinsicMath.Min(end - r - 11, 127);
                    AddItem(h, codes, b, ref items, 18, more);
                    r += 11 + more;
                }
                if (end - r >= 3)
                {
                    int more = IntrinsicMath.Min(end - r - 3, 7);
                    AddItem(h, codes, b, ref items, 17, more);
                    r += 3 + more;
                }
            }
            else if (end - r >= 4)
            {
                AddItem(h, codes, b, ref items, length, 0);
                r++;
                while (end - r >= 3)
                {
                    int more = IntrinsicMath.Min(end - r - 3, 3);
                    AddItem(h, codes, b, ref items, 16, more);
                    r += 3 + more;
                }
            }
            while (r < end)
            {
                AddItem(h, codes, b, ref items, length, 0);
                r++;
            }
        }
        Rank(h, PreCounts, M.PreSymbols, PreAt, 0, 1);
        Lengths(h, PreCounts, M.PreSymbols, 7, PreLengthsAt, PreAt);
        int preLengths = M.PreSymbols;
        while (preLengths > 4 & h[PreLengthsAt + InflateGpu.CodeLengthOrder(preLengths - 1)] == 0) preLengths--;

        // what each kind takes, without the three bits that they all begin with
        int own = 14 + 3 * preLengths, given = 0;
        for (int k = 0; k < M.PreSymbols; k++) own += h[PreCounts + k] * (h[PreLengthsAt + k] + PreExtra(k));
        for (int k = 0; k < M.LiteralSymbols; k++)
        {
            int extra = k >= 257 & k < 286 ? M.LengthExtra(k - 257) : 0;
            own += h[k] * (h[LengthsAt + k] + extra);
            given += h[k] * (DeflateGpu.FixedLitLength(k) + extra);
        }
        for (int k = 0; k < M.DistanceSymbols; k++)
        {
            int count = h[M.LiteralSymbols + k], extra = M.DistanceExtra(k);
            own += count * (h[DistanceLengthsAt + k] + extra);
            given += count * (5 + extra);
        }
        int stored = 16 + 40 * ((bytes + 65534) / 65535 - 1) + 8 * bytes;
        int kind = 0;
        if (own < given & own < stored) kind = 2;
        else if (given < stored) kind = 1;

        if (kind == 1)
        {
            for (int k = 0; k < M.LiteralSymbols; k++) h[LengthsAt + k] = DeflateGpu.FixedLitLength(k);
            for (int k = 0; k < M.DistanceSymbols; k++) h[DistanceLengthsAt + k] = 5;
        }
        if (kind != 0)
        {
            Codes(h, LengthsAt, M.LiteralSymbols, LiteralAt, codes, b + M.LiteralCode);
            Codes(h, DistanceLengthsAt, M.DistanceSymbols, DistanceAt, codes, b + M.DistanceCode);
        }
        if (kind == 2) Codes(h, PreLengthsAt, M.PreSymbols, PreAt, codes, b + M.PreCode);
        codes[b + M.Kind] = kind;
        codes[b + M.LiteralLengths] = literals;
        codes[b + M.DistanceLengths] = distances;
        codes[b + M.PreLengths] = preLengths;
        codes[b + M.Items] = items;
    }

    private static int HeaderLength(ArrayView<int> h, int k, int literals) => h[LengthsAt + (k < literals ? k : M.LiteralSymbols + k - literals)];

    private static void AddItem(ArrayView<int> h, ArrayView<int> codes, int b, ref int items, int symbol, int extra)
    {
        h[PreCounts + symbol] = h[PreCounts + symbol] + 1;
        codes[b + M.Item + items] = symbol | (extra << 5);
        items++;
    }

    /// <summary>Bits behind the symbols that repeat a length.</summary>
    private static int PreExtra(int symbol) => symbol < 16 ? 0 : symbol == 16 ? 2 : symbol == 17 ? 3 : 7;

    // ------------------------------------------------------------------ the writer

    /// <summary>Streams of a tile, and threads of <see cref="EmitKernel"/>.</summary>
    public const int Streams = 32;

    // Of each stream: the bits that are not written yet, their number, where the next words go (-1 = not known yet), what the decoder has of it, the distance that waits, and
    // since when; and a place for the sums. Then the end of what is written, whether that was too much, and the stream whose turn it is when one thread writes for all.
    private const int Low = 0, High = Low + Streams, Bits = High + Streams, Word = Bits + Streams, NextWord = Word + Streams, Input = NextWord + Streams, Waiting = Input + Streams,
        WaitingBits = Waiting + Streams, WaitingSince = WaitingBits + Streams, Sums = WaitingSince + Streams, End = Sums + Streams, Overflow = End + 1, Turn = End + 2, WriterInts = End + 3;

    /// <summary>Bytes that a tile of <paramref name="length"/> bytes can become: stored, with the headers of its blocks, and two words that are not full for each stream.</summary>
    public static int MostBytes(int length) => length + 3 * (length / 65535 + 1) + 8 * Streams + 64;

    /// <summary>A stream while its thread writes to it.</summary>
    private struct Stream
    {
        public uint Low, High;
        public int Bits, Input, Word, NextWord;
    }

    /// <summary>A group for each tile of the wave: its bytes, into its slot of <paramref name="slotBytes"/> (a multiple of 4: a word of the output belongs to one thread).</summary>
    public static void EmitKernel(ArrayView<byte> data, [ExclusiveWordWrites] ArrayView<byte> slots, ArrayView<int> tokens, ArrayView<int> state, ArrayView<int> codes, ArrayView<int> job, int first, int most, int slotBytes)
    {
        var w = SharedMemory.Allocate<int>(WriterInts);
        int lane = Group.IdxX, slot = Grid.IdxX;
        int s = slot * M.StateInts, at = slot << M.TileBits, start = (first + slot) << M.TileBits;
        int from = slot * slotBytes, end = from + slotBytes;
        int overflow = 0;
        // the decoder begins with a word of each stream
        w[Low + lane] = 0;
        w[High + lane] = 0;
        w[Bits + lane] = 0;
        w[Word + lane] = from + 4 * lane;
        w[NextWord + lane] = -1;
        w[Input + lane] = 32;
        w[WaitingSince + lane] = 0;
        if (lane == 0)
        {
            w[End] = from + 4 * Streams;
            w[Overflow] = 0;
            w[Turn] = 0;
        }
        Group.Barrier();
        int blocks = state[s + M.Blocks], block = 0;
        bool going = Group.BarrierOr(block < blocks);
        while (going)
        {
            int b = (slot * most + block) * M.CodeInts, place = s + M.Starts + 2 * block;
            int last = block == blocks - 1 ? 1 : 0;
            int kind = 0;
            if (job[M.Plain] != M.PlainStored) kind = codes[b + M.Kind];
            bool stored = Group.BarrierAnd(kind == 0);
            if (stored) Store(data, start + state[place], state[place + 2] - state[place], slots, w, lane, end, last);
            else
            {
                if (lane == 0) Header(slots, codes, b, w, end, last);
                Group.Barrier();
                Symbols(slots, tokens, at + state[place + 1], state[place + 3] - state[place + 1], codes, b, w, lane, end);
            }
            Group.Barrier();
            block++;
            going = Group.BarrierOr(block < blocks);
        }
        PutWord(slots, w[Word + lane], (uint)w[Low + lane], end, ref overflow);
        if (overflow != 0) w[Overflow] = 1;
        Group.Barrier();
        if (lane == 0) state[s + M.OutLength] = w[Overflow] != 0 ? -1 : w[End] - from;
    }

    /// <summary>Thread 0: what stands in front of a block's symbols. The lengths and the items go around the streams.</summary>
    private static void Header(ArrayView<byte> o, ArrayView<int> codes, int b, ArrayView<int> w, int end, int last)
    {
        int kind = codes[b + M.Kind];
        w[Turn] = 0;
        AddSerial(w, o, (uint)last, 1, end);
        AddSerial(w, o, (uint)kind, 2, end);
        if (kind == 2)
        {
            int lengths = codes[b + M.PreLengths], items = codes[b + M.Items];
            AddSerial(w, o, (uint)(codes[b + M.LiteralLengths] - 257), 5, end);
            AddSerial(w, o, (uint)(codes[b + M.DistanceLengths] - 1), 5, end);
            AddSerial(w, o, (uint)(lengths - 4), 4, end);
            for (int k = 0; k < lengths; k++)
            {
                w[Turn] = k & (Streams - 1);
                AddSerial(w, o, (uint)codes[b + M.PreCode + InflateGpu.CodeLengthOrder(k)] >> 16, 3, end);
            }
            for (int k = 0; k < items; k++)
            {
                w[Turn] = k & (Streams - 1);
                int item = codes[b + M.Item + k], symbol = item & 31, code = codes[b + M.PreCode + symbol];
                AddSerial(w, o, (uint)code & 0xFFFF, code >> 16, end);
                if (symbol >= 16) AddSerial(w, o, (uint)item >> 5, PreExtra(symbol), end);
            }
        }
        w[Turn] = 0;
    }

    /// <summary>The symbols of a block, the one that ends it, and the distances that wait then.</summary>
    private static void Symbols(ArrayView<byte> o, ArrayView<int> tokens, int at, int count, ArrayView<int> codes, int b, ArrayView<int> w, int lane, int end)
    {
        int round = 1, taken = 0;
        bool going = true;
        while (going)
        {
            bool waited = w[WaitingSince + lane] != 0;
            bool free = !waited & taken <= count;
            int all = 0;
            int t = taken + Sum(w, lane, free ? 1 : 0, ref all);
            taken += all;

            uint first = 0, second = 0;
            int firstBits = 0, secondBits = 0, since = 0;
            if (waited)
            {
                first = (uint)w[Waiting + lane];
                firstBits = w[WaitingBits + lane];
            }
            else if (free & t <= count)
            {
                int token = 256;
                if (t < count) token = tokens[at + t];
                if ((uint)token <= 256)
                {
                    int code = codes[b + M.LiteralCode + token];
                    first = (uint)code & 0xFFFF;
                    firstBits = code >> 16;
                }
                else
                {
                    int length = token >>> 16, distance = token & 0xFFFF;
                    int lengthSlot = M.LengthSlot(length), code = codes[b + M.LiteralCode + 257 + lengthSlot];
                    first = (uint)code & 0xFFFF;
                    firstBits = code >> 16;
                    second = (uint)(lengthSlot == 28 ? length - 3 : DeflateGpu.LengthExtraValue(length));
                    secondBits = M.LengthExtra(lengthSlot);
                    int distanceSlot = DeflateGpu.DistSymbol(distance), distanceCode = codes[b + M.DistanceCode + distanceSlot];
                    int bits = distanceCode >> 16;
                    w[Waiting + lane] = (int)(((uint)distanceCode & 0xFFFF) | ((uint)DeflateGpu.DistExtraValue(distance) << bits));
                    w[WaitingBits + lane] = bits + M.DistanceExtra(distanceSlot);
                    since = round;
                }
            }
            w[WaitingSince + lane] = since;
            Add(o, w, lane, end, first, firstBits, second, secondBits);
            round++;
            going = Group.BarrierOr(taken <= count | since != 0);
        }
    }

    /// <summary>A stored block, in parts of 65535 bytes at most: a byte for each stream, around and around.</summary>
    private static void Store(ArrayView<byte> data, int from, int length, ArrayView<byte> o, ArrayView<int> w, int lane, int end, int last)
    {
        int done = 0;
        bool more = Group.BarrierOr(done < length);
        while (more)
        {
            int part = IntrinsicMath.Min(length - done, 65535);
            if (lane == 0)
            {
                w[Turn] = 0;
                AddSerial(w, o, done + part == length ? (uint)last : 0u, 1, end);
                AddSerial(w, o, 0, 2, end);
                AddSerial(w, o, (uint)part, 16, end);
            }
            Group.Barrier();
            int k = 0;
            bool rounds = Group.BarrierOr(k < part);
            while (rounds)
            {
                bool has = k + lane < part;
                uint value = 0;
                if (has) value = data[from + done + k + lane];
                Add(o, w, lane, end, value, has ? 8 : 0, 0, 0);
                k += Streams;
                rounds = Group.BarrierOr(k < part);
            }
            done += part;
            more = Group.BarrierOr(done < length);
        }
    }

    /// <summary>
    /// Every thread writes up to two values to its stream. First without writing, to see how many words the decoder will ask for; then it knows from the sum over the streams
    /// before it where they go.
    /// </summary>
    private static void Add(ArrayView<byte> o, ArrayView<int> w, int lane, int end, uint first, int firstBits, uint second, int secondBits)
    {
        var stream = new Stream
        {
            Low = (uint)w[Low + lane], High = (uint)w[High + lane], Bits = w[Bits + lane], Input = w[Input + lane], Word = w[Word + lane], NextWord = w[NextWord + lane],
        };
        var trial = stream;
        int words = 0, overflow = 0, all = 0;
        if (firstBits > 0) AddBits(ref trial, o, first, firstBits, false, ref words, 0, end, ref overflow);
        if (secondBits > 0) AddBits(ref trial, o, second, secondBits, false, ref words, 0, end, ref overflow);
        int next = w[End];
        int place = next + 4 * Sum(w, lane, words, ref all);
        words = 0;
        if (firstBits > 0) AddBits(ref stream, o, first, firstBits, true, ref words, place, end, ref overflow);
        if (secondBits > 0) AddBits(ref stream, o, second, secondBits, true, ref words, place, end, ref overflow);
        w[Low + lane] = (int)stream.Low;
        w[High + lane] = (int)stream.High;
        w[Bits + lane] = stream.Bits;
        w[Input + lane] = stream.Input;
        w[Word + lane] = stream.Word;
        w[NextWord + lane] = stream.NextWord;
        if (overflow != 0) w[Overflow] = 1;
        if (lane == 0) w[End] = next + 4 * all;
    }

    /// <summary>One thread for all streams: a value to the one whose turn it is.</summary>
    private static void AddSerial(ArrayView<int> w, ArrayView<byte> o, uint value, int bits, int end)
    {
        int lane = w[Turn], words = 0, overflow = 0;
        var stream = new Stream
        {
            Low = (uint)w[Low + lane], High = (uint)w[High + lane], Bits = w[Bits + lane], Input = w[Input + lane], Word = w[Word + lane], NextWord = w[NextWord + lane],
        };
        AddBits(ref stream, o, value, bits, true, ref words, w[End], end, ref overflow);
        w[Low + lane] = (int)stream.Low;
        w[High + lane] = (int)stream.High;
        w[Bits + lane] = stream.Bits;
        w[Input + lane] = stream.Input;
        w[Word + lane] = stream.Word;
        w[NextWord + lane] = stream.NextWord;
        w[End] = w[End] + 4 * words;
        if (overflow != 0) w[Overflow] = 1;
    }

    /// <summary>Up to 32 bits more. A full word goes to its place; and if the decoder has fewer than 32 bits of the stream then, the next one's place is fixed.</summary>
    private static void AddBits(ref Stream stream, ArrayView<byte> o, uint value, int bits, bool write, ref int words, int place, int end, ref int overflow)
    {
        if (stream.Bits == 0) stream.Low |= value;
        else
        {
            stream.Low |= value << stream.Bits;
            stream.High |= value >> (32 - stream.Bits);
        }
        stream.Bits += bits;
        stream.Input -= bits;
        if (stream.Bits >= 32)
        {
            if (write) PutWord(o, stream.Word, stream.Low, end, ref overflow);
            stream.Low = stream.High;
            stream.High = 0;
            stream.Bits -= 32;
            stream.Word = stream.NextWord;
            stream.NextWord = -1;
        }
        if (stream.Input < 32 & stream.NextWord < 0)
        {
            stream.NextWord = place + 4 * words;
            words++;
            // in case nothing follows
            if (write) PutWord(o, stream.NextWord, 0, end, ref overflow);
            stream.Input += 32;
        }
    }

    private static void PutWord(ArrayView<byte> o, int at, uint value, int end, ref int overflow)
    {
        if (at >= 0 & at + 4 <= end) PutInt(o, at, (int)value);
        else overflow = 1;
    }

    private static void PutInt(ArrayView<byte> o, int at, int value)
    {
        o[at] = (byte)value;
        o[at + 1] = (byte)(value >> 8);
        o[at + 2] = (byte)(value >> 16);
        o[at + 3] = (byte)(value >> 24);
    }

    /// <summary>The sum of the values of the threads before this one, and of all.</summary>
    private static int Sum(ArrayView<int> w, int lane, int value, ref int all)
    {
        w[Sums + lane] = value;
        Group.Barrier();
        int before = 0, sum = 0;
        for (int k = 0; k < Streams; k++)
        {
            int other = w[Sums + k];
            sum += other;
            if (k < lane) before += other;
        }
        Group.Barrier();
        all = sum;
        return before;
    }

    // ------------------------------------------------------------------ the tiles in the output

    /// <summary>One thread: the header of a stream of tiles: the format's number, 4, and its complement; the number of tiles; 1 for tiles of 64 KB; and the last tile's length.</summary>
    public static void HeaderKernel(Index1D _, ArrayView<byte> output, ArrayView<int> job)
    {
        int tiles = job[M.Tiles], last = job[M.Length] & (M.Tile - 1);
        output[0] = (byte)GDeflateDecompressorGpu.CodecId;
        output[1] = (byte)(GDeflateDecompressorGpu.CodecId ^ 0xFF);
        output[2] = (byte)tiles;
        output[3] = (byte)(tiles >> 8);
        PutInt(output, 4, 1 | (last << 2));
    }

    /// <summary>
    /// One thread: places the tiles of the wave behind each other, and writes the table: for the first tile the last one's length, for the others where they are.
    /// Then <paramref name="state"/> has their places in <see cref="M.Position"/>.
    /// </summary>
    public static void LayoutKernel(Index1D _, ArrayView<byte> output, ArrayView<int> state, ArrayView<int> job, int first, int count)
    {
        int tiles = job[M.Tiles], position = job[M.OutPosition], failed = job[M.Failed];
        int begin = 8 + 4 * tiles;
        for (int k = 0; k < count; k++)
        {
            int s = k * M.StateInts, tile = first + k;
            int length = state[s + M.OutLength];
            if (length < 0)
            {
                failed = 1;
                length = 0;
                state[s + M.OutLength] = 0;
            }
            state[s + M.Position] = position;
            if (tile > 0) PutInt(output, 8 + 4 * tile, position - begin);
            if (tile == tiles - 1) PutInt(output, 8, length);
            position += length;
        }
        job[M.OutPosition] = position;
        job[M.Failed] = failed;
    }

    /// <summary>A thread for each byte of the wave's slots.</summary>
    public static void CopyKernel(Index1D i, ArrayView<byte> slots, ArrayView<byte> output, ArrayView<int> state, int slotBytes)
    {
        int slot = i.X / slotBytes, k = i.X - slot * slotBytes;
        int s = slot * M.StateInts;
        if (k < state[s + M.OutLength]) output[state[s + M.Position] + k] = slots[i.X];
    }
}

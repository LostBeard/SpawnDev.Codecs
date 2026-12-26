// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The blocks of a DEFLATE stream as zlib 1.3.1 writes them: a port of trees.c (Copyright (C) 1995-2024 Jean-loup Gailly, zlib licence) for many blocks at
// once. A block is a fixed number of symbols, so all blocks of a wave are known as soon as its symbols are:
//   Count    a group of threads for each block: how often each code is used.
//   Trees    a thread for each block: zlib's three Huffman codes (the order in which its heap gives out equal ones included), the code lengths in the
//            block's header, and the cheapest of the three kinds of block by zlib's own estimate.
//   Place    one thread, a step a block: the bit where each block starts.
//   Emit     a group of threads for each block: they add up the bits of their share of the symbols, and write them at their places.
//   Output   a thread for each byte; the bits that do not fill a byte wait for the next batch (Advance).

using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.DeflateMeta;

namespace SpawnDev.Codecs.Compression;

internal static class DeflateBlockKernels
{
    // ---- a block's working memory, in ints ----
    private const int LitFrequency = 0, DistFrequency = 288, LenFrequency = 320;
    private const int LitLength = 344, DistLength = 632, LenLength = 664;
    private const int LitCode = 688, DistCode = 976, LenCode = 1008;
    /// <summary>The code lengths of the header: symbol | extra &lt;&lt; 8.</summary>
    private const int Sequence = 1032;
    private const int State = 1352;
    // for the code that is being built: the frequencies, zlib's dad or length of each node, its heap and the depths
    private const int NodeFrequency = 1376, NodeParent = 1952, Heap = 2528, Depth = 3104;
    /// <summary>Ints of working memory of a block.</summary>
    public const int BlockInts = 3680;

    private const int Kind = State, Bits = State + 1, HeaderBits = State + 2, From = State + 3, Bytes = State + 4, Last = State + 5, SequenceCount = State + 6, LenCodes = State + 7,
        LitCodes = State + 8, DistCodes = State + 9, FirstBit = State + 10;
    private const int Stored = 0, Fixed = 1, Dynamic = 2;

    private const int LitSymbols = 286, DistSymbols = 30, LenSymbols = 19, HeapSize = 573, EndOfBlock = 256;

    /// <summary>Threads of a group, at most.</summary>
    public const int Lanes = 256;
    private const int CountInts = LitSymbols + DistSymbols;

    /// <summary>Symbols of block <paramref name="block"/> of the wave.</summary>
    private static int SymbolsOf(ArrayView<int> meta, int block, int symbols)
    {
        int full = meta[M.SymbolsPerBlock];
        int n = symbols - block * full;
        if (n > full) n = full;
        if (n < 0) n = 0;
        return n;
    }

    /// <summary>A group for each block from <paramref name="firstBlock"/> on, of the wave's <paramref name="symbols"/> symbols.</summary>
    public static void CountKernel(ArrayView<int> stream, ArrayView<int> blocks, ArrayView<int> meta, int firstBlock, int symbols)
    {
        var counts = SharedMemory.Allocate<int>(CountInts);
        int lane = Group.IdxX, lanes = Group.DimX;
        int block = firstBlock + Grid.IdxX;
        int b = Grid.IdxX * BlockInts;
        int at = block * meta[M.SymbolsPerBlock];
        int n = SymbolsOf(meta, block, symbols);
        for (int i = lane; i < CountInts; i += lanes) counts[i] = 0;
        Group.Barrier();
        for (int i = lane; i < n; i += lanes)
        {
            int symbol = stream[at + i];
            int lit = symbol;
            if (symbol > 255)
            {
                lit = DeflateGpu.LengthSymbol(symbol >> 16);
                Atomic.Add(ref counts[LitSymbols + DeflateGpu.DistSymbol(symbol & 0xFFFF)], 1);
            }
            Atomic.Add(ref counts[lit], 1);
        }
        Group.Barrier();
        for (int i = lane; i < LitSymbols; i += lanes) blocks[b + LitFrequency + i] = counts[i] + (i == EndOfBlock ? 1 : 0);
        for (int i = lane; i < DistSymbols; i += lanes) blocks[b + DistFrequency + i] = counts[LitSymbols + i];
    }

    /// <summary>Bits of a symbol in the format's own codes.</summary>
    private static int FixedLength(int alphabet, int symbol) => alphabet == 0 ? DeflateGpu.FixedLitLength(symbol) : 5;

    /// <summary>Bits behind a symbol's code: the rest of a length or distance, or a repeat count.</summary>
    private static int ExtraBits(int alphabet, int symbol)
    {
        int extra = 0;
        if (alphabet == 0)
        {
            if ((symbol >= 265) & (symbol < 285)) extra = (symbol - 261) >> 2;
        }
        else if (alphabet == 1)
        {
            if (symbol >= 4) extra = (symbol >> 1) - 1;
        }
        else if (symbol >= 16)
        {
            extra = symbol == 16 ? 2 : symbol == 17 ? 3 : 7;
        }
        return extra;
    }

    /// <summary>zlib's order of nodes: the rarer one first, then the one with the shallower tree below it.</summary>
    private static bool Smaller(ArrayView<int> t, int b, int n, int m)
    {
        int fn = t[b + NodeFrequency + n], fm = t[b + NodeFrequency + m];
        bool smaller = fn < fm;
        if (fn == fm) smaller = t[b + Depth + n] <= t[b + Depth + m];
        return smaller;
    }

    /// <summary>pqdownheap: the node at place <paramref name="k"/> of the heap sinks to where it belongs.</summary>
    private static void Sink(ArrayView<int> t, int b, int count, int k)
    {
        int heap = b + Heap;
        int v = t[heap + k];
        int j = k << 1;
        while (j <= count)
        {
            int son = t[heap + j];
            if (j < count)
            {
                int other = t[heap + j + 1];
                if (Smaller(t, b, other, son))
                {
                    j++;
                    son = other;
                }
            }
            if (Smaller(t, b, v, son))
            {
                j = count + 1;
            }
            else
            {
                t[heap + k] = son;
                k = j;
                j <<= 1;
            }
        }
        t[heap + k] = v;
    }

    /// <summary>
    /// build_tree and gen_bitlen: the code lengths for the frequencies of an alphabet (0 literals and lengths, 1 distances, 2 code lengths). Returns the highest symbol used;
    /// adds the bits of the data to <paramref name="own"/> and, for the first two, those with the format's codes to <paramref name="fixedBits"/>.
    /// </summary>
    private static int BuildLengths(ArrayView<int> t, int b, ArrayView<int> perLength, int alphabet, ref int own, ref int fixedBits)
    {
        int symbols = alphabet == 0 ? LitSymbols : alphabet == 1 ? DistSymbols : LenSymbols;
        int frequencyAt = b + (alphabet == 0 ? LitFrequency : alphabet == 1 ? DistFrequency : LenFrequency);
        int lengthAt = b + (alphabet == 0 ? LitLength : alphabet == 1 ? DistLength : LenLength);
        int longest = alphabet == 2 ? 7 : 15;
        int nodes = b + NodeFrequency, parents = b + NodeParent, heap = b + Heap, depths = b + Depth;
        int count = 0, highest = -1;
        for (int i = 0; i < symbols; i++)
        {
            int f = t[frequencyAt + i];
            t[nodes + i] = f;
            t[lengthAt + i] = 0;
            if (f != 0)
            {
                count++;
                t[heap + count] = i;
                t[depths + i] = 0;
                highest = i;
            }
        }
        // a code has two symbols at least; the bit such a symbol will be counted with is taken off beforehand
        while (count < 2)
        {
            int node = 0;
            if (highest < 2)
            {
                highest++;
                node = highest;
            }
            count++;
            t[heap + count] = node;
            t[nodes + node] = 1;
            t[depths + node] = 0;
            own--;
            if (alphabet != 2) fixedBits -= FixedLength(alphabet, node);
        }

        // One loop for all that sinks into the heap: first the places from count / 2 to 1, which orders it (step 0); then, pair by pair, the last node after it was put in
        // place of the rarest one (step 1), and the pair's new node in place of the second one (step 2).
        int next = symbols, sorted = HeapSize;
        int place = count >> 1, step = 0, rarest = 0;
        bool going = true;
        while (going)
        {
            Sink(t, b, count, place);
            if (step == 1)
            {
                int second = t[heap + 1];
                sorted--;
                t[heap + sorted] = rarest;
                sorted--;
                t[heap + sorted] = second;
                t[nodes + next] = t[nodes + rarest] + t[nodes + second];
                int d1 = t[depths + rarest], d2 = t[depths + second];
                t[depths + next] = (d1 >= d2 ? d1 : d2) + 1;
                t[parents + rarest] = next;
                t[parents + second] = next;
                t[heap + 1] = next;
                next++;
                step = 2;
            }
            else if (place > 1)
            {
                place--;
            }
            else if (count >= 2)
            {
                rarest = t[heap + 1];
                t[heap + 1] = t[heap + count];
                count--;
                step = 1;
            }
            else
            {
                going = false;
            }
        }
        sorted--;
        t[heap + sorted] = t[heap + 1];

        // gen_bitlen: from the root on, a node is one bit longer than its parent (whose place in the array has its length by then)
        for (int i = 0; i < 16; i++) perLength[i] = 0;
        t[parents + t[heap + sorted]] = 0;
        int over = 0;
        int first = sorted + 1;
        for (int h = first; h < HeapSize; h++)
        {
            int n = t[heap + h];
            int bits = t[parents + t[parents + n]] + 1;
            if (bits > longest)
            {
                bits = longest;
                over++;
            }
            t[parents + n] = bits;
            if (n <= highest)
            {
                perLength[bits] = perLength[bits] + 1;
                int f = t[nodes + n];
                int extra = ExtraBits(alphabet, n);
                own += f * (bits + extra);
                if (alphabet != 2) fixedBits += f * (FixedLength(alphabet, n) + extra);
            }
        }
        if (over > 0)
        {
            while (over > 0)
            {
                int bits = longest - 1;
                while (perLength[bits] == 0) bits--;
                perLength[bits] = perLength[bits] - 1;
                perLength[bits + 1] = perLength[bits + 1] + 2;
                perLength[longest] = perLength[longest] - 1;
                over -= 2;
            }
            int h = HeapSize;
            for (int bits = longest; bits != 0; bits--)
            {
                int n = perLength[bits];
                while (n != 0)
                {
                    h--;
                    int m = t[heap + h];
                    if (m <= highest)
                    {
                        int was = t[parents + m];
                        if (was != bits)
                        {
                            own += (bits - was) * t[nodes + m];
                            t[parents + m] = bits;
                        }
                        n--;
                    }
                }
            }
        }
        for (int i = 0; i <= highest; i++)
        {
            if (t[nodes + i] != 0) t[lengthAt + i] = t[parents + i];
        }
        return highest;
    }

    /// <summary>gen_codes: the codes for an alphabet's lengths, first bit lowest.</summary>
    private static void BuildCodes(ArrayView<int> t, int lengthAt, int codeAt, int symbols, ArrayView<int> perLength)
    {
        for (int i = 0; i < 16; i++) perLength[i] = 0;
        for (int i = 0; i < symbols; i++)
        {
            int length = t[lengthAt + i];
            if (length != 0) perLength[length] = perLength[length] + 1;
        }
        // the number of codes of each length becomes the first code of that length
        int code = 0, before = 0;
        for (int i = 1; i < 16; i++)
        {
            code = (code + before) << 1;
            before = perLength[i];
            perLength[i] = code;
        }
        for (int i = 0; i < symbols; i++)
        {
            int length = t[lengthAt + i];
            int c = 0;
            if (length != 0)
            {
                int value = perLength[length];
                perLength[length] = value + 1;
                c = (int)DeflateGpu.ReverseBits((uint)value, length);
            }
            t[codeAt + i] = c;
        }
    }

    /// <summary>scan_tree: the code lengths of an alphabet with repeats, behind the <paramref name="count"/> entries there are; counts what they need.</summary>
    private static void AddLengths(ArrayView<int> t, int b, int lengthAt, int highest, ref int count)
    {
        int before = -1, next = t[lengthAt], n = 0;
        int most = next == 0 ? 138 : 7, least = next == 0 ? 3 : 4;
        for (int i = 0; i <= highest; i++)
        {
            int length = next;
            next = i == highest ? 0xFFFF : t[lengthAt + i + 1];
            n++;
            bool goesOn = (n < most) & (length == next);
            if (!goesOn)
            {
                int entry = -1;
                int single = 0;
                if (n < least)
                {
                    single = n;
                }
                else if (length != 0)
                {
                    if (length != before)
                    {
                        single = 1;
                        n--;
                    }
                    entry = 16 | (n - 3) << 8;
                }
                else
                {
                    entry = n <= 10 ? 17 | (n - 3) << 8 : 18 | (n - 11) << 8;
                }
                for (int k = 0; k < single; k++)
                {
                    t[b + Sequence + count] = length;
                    count++;
                }
                t[b + LenFrequency + length] = t[b + LenFrequency + length] + single;
                if (entry >= 0)
                {
                    t[b + Sequence + count] = entry;
                    count++;
                    int symbol = entry & 255;
                    t[b + LenFrequency + symbol] = t[b + LenFrequency + symbol] + 1;
                }
                n = 0;
                before = length;
                if (next == 0)
                {
                    most = 138;
                    least = 3;
                }
                else
                {
                    most = length == next ? 6 : 7;
                    least = length == next ? 3 : 4;
                }
            }
        }
    }

    /// <summary>
    /// The first position in zlib's window when it is at position <paramref name="top"/>: the window moves on by its size when it is nearly full. A block can only be stored
    /// if all of it is still there.
    /// </summary>
    private static int WindowStart(ArrayView<int> meta, int top)
    {
        int window = meta[M.WindowSize];
        int nearEnd = 2 * window - DeflateMatchKernels.MinLookahead;
        int moves = 0;
        if (top >= nearEnd)
        {
            moves = (top - nearEnd) / window + 1;
            int filled = (moves + 1) * window;
            if (filled > meta[M.End]) filled = meta[M.End];
            if (filled - top >= meta[M.FillBelow]) moves--;
        }
        return moves * window;
    }

    /// <summary>_tr_flush_block, a thread for each block from <paramref name="firstBlock"/> on; <paramref name="lastBlock"/> is the stream's last one (-1: not in this wave).</summary>
    public static void TreesKernel(Index1D i, ArrayView<int> blocks, ArrayView<int> bounds, ArrayView<int> meta, int firstBlock, int lastBlock)
    {
        int block = firstBlock + i.X;
        int b = i.X * BlockInts;
        var perLength = LocalMemory.Allocate<int>(16);
        int from = bounds[2 * block];
        int to = meta[M.End], top = to;
        bool last = block == lastBlock;
        if (!last)
        {
            to = bounds[2 * block + 2];
            top = bounds[2 * block + 3];
        }
        int own = 0, fixedBits = 0;
        int count = 0;
        for (int k = 0; k < LenSymbols; k++) blocks[b + LenFrequency + k] = 0;
        for (int alphabet = 0; alphabet < 3; alphabet++)
        {
            int highest = BuildLengths(blocks, b, perLength, alphabet, ref own, ref fixedBits);
            if (alphabet < 2)
            {
                blocks[b + LitCodes + alphabet] = highest + 1;
                AddLengths(blocks, b, b + (alphabet == 0 ? LitLength : DistLength), highest, ref count);
            }
        }
        // the lengths of the code lengths' codes are written in an order in which the last ones are often 0
        int lenCodes = 0;
        for (int k = 0; k < LenSymbols; k++)
        {
            if (blocks[b + LenLength + InflateGpu.CodeLengthOrder(k)] != 0) lenCodes = k + 1;
        }
        if (lenCodes < 4) lenCodes = 4;
        own += 3 * lenCodes + 14;

        int ownBytes = (own + 10) >> 3, fixedBytes = (fixedBits + 10) >> 3;
        int bytes = ownBytes;
        if ((fixedBytes <= ownBytes) | (meta[M.FixedCodes] != 0)) bytes = fixedBytes;
        int length = to - from;
        int kind = bytes == fixedBytes ? Fixed : Dynamic;
        if (length + 4 <= bytes)
        {
            if (from >= WindowStart(meta, top)) kind = Stored;
        }

        int headerBits = 3;
        if (kind == Fixed)
        {
            for (int k = 0; k < LitSymbols; k++)
            {
                int bits = DeflateGpu.FixedLitLength(k);
                blocks[b + LitLength + k] = bits;
                blocks[b + LitCode + k] = (int)DeflateGpu.ReverseBits((uint)DeflateGpu.FixedLitCode(k), bits);
            }
            for (int k = 0; k < DistSymbols; k++)
            {
                blocks[b + DistLength + k] = 5;
                blocks[b + DistCode + k] = (int)DeflateGpu.ReverseBits((uint)k, 5);
            }
        }
        else if (kind == Dynamic)
        {
            for (int alphabet = 0; alphabet < 3; alphabet++)
            {
                BuildCodes(blocks, b + (alphabet == 0 ? LitLength : alphabet == 1 ? DistLength : LenLength), b + (alphabet == 0 ? LitCode : alphabet == 1 ? DistCode : LenCode),
                    alphabet == 0 ? LitSymbols : alphabet == 1 ? DistSymbols : LenSymbols, perLength);
            }
            headerBits += 14 + 3 * lenCodes;
            for (int k = 0; k < count; k++)
            {
                int symbol = blocks[b + Sequence + k] & 255;
                headerBits += blocks[b + LenLength + symbol] + ExtraBits(2, symbol);
            }
        }
        blocks[b + Kind] = kind;
        blocks[b + Bits] = 3 + (kind == Fixed ? fixedBits : own);
        blocks[b + HeaderBits] = headerBits;
        blocks[b + From] = from;
        blocks[b + Bytes] = length;
        blocks[b + Last] = last ? 1 : 0;
        blocks[b + SequenceCount] = count;
        blocks[b + LenCodes] = lenCodes;
    }

    /// <summary>A thread for each word of a batch.</summary>
    public static void ClearWordsKernel(Index1D i, ArrayView<uint> words) => words[i.X] = 0;

    /// <summary>One thread: where each of the batch's <paramref name="count"/> blocks starts, behind the bits that wait; those are the first ones of the words.</summary>
    public static void PlaceKernel(Index1D _, ArrayView<int> blocks, ArrayView<uint> words, ArrayView<int> meta, int count)
    {
        int bit = meta[M.PendingBits];
        words[0] = (uint)meta[M.Pending];
        for (int k = 0; k < count; k++)
        {
            int b = k * BlockInts;
            blocks[b + FirstBit] = bit;
            if (blocks[b + Kind] == Stored) bit = ((bit + 3 + 7) & ~7) + 32 + 8 * blocks[b + Bytes];
            else bit += blocks[b + Bits];
            if (blocks[b + Last] != 0) bit = (bit + 7) & ~7;
        }
        meta[M.EndBit] = bit;
    }

    /// <summary>Bits of a symbol.</summary>
    private static int BitsOf(ArrayView<int> t, int b, int symbol)
    {
        int bits;
        if (symbol < 256)
        {
            bits = t[b + LitLength + symbol];
        }
        else
        {
            int length = symbol >> 16, distance = symbol & 0xFFFF;
            bits = t[b + LitLength + DeflateGpu.LengthSymbol(length)] + DeflateGpu.LengthExtraBits(length)
                + t[b + DistLength + DeflateGpu.DistSymbol(distance)] + DeflateGpu.DistExtraBits(distance);
        }
        return bits;
    }

    /// <summary>Adds bits behind those in <paramref name="held"/>; full words go to <paramref name="words"/>.</summary>
    private static void Put(ArrayView<uint> words, ref int word, ref uint held, ref int count, uint value, int bits)
    {
        held |= value << count;
        count += bits;
        if (count >= 32)
        {
            Atomic.Or(ref words[word], held);
            word++;
            count -= 32;
            held = count == 0 ? 0u : value >> (bits - count);
        }
    }

    /// <summary>A group for each block from <paramref name="firstBlock"/> on writes it into the words of the batch.</summary>
    public static void EmitKernel(ArrayView<byte> data, ArrayView<int> stream, ArrayView<int> blocks, ArrayView<uint> words, ArrayView<int> meta, int firstBlock, int symbols)
    {
        var shares = SharedMemory.Allocate<int>(Lanes);
        int lane = Group.IdxX, lanes = Group.DimX;
        int block = firstBlock + Grid.IdxX;
        int b = Grid.IdxX * BlockInts;
        int kind = blocks[b + Kind];
        int at = block * meta[M.SymbolsPerBlock];
        int n = kind == Stored ? 0 : SymbolsOf(meta, block, symbols);
        int share = (n + lanes - 1) / lanes;
        int from = lane * share, to = from + share;
        if (from > n) from = n;
        if (to > n) to = n;
        int bits = 0;
        for (int i = from; i < to; i++) bits += BitsOf(blocks, b, stream[at + i]);
        shares[lane] = bits;
        Group.Barrier();
        int before = 0, all = 0;
        for (int i = 0; i < lanes; i++)
        {
            int x = shares[i];
            all += x;
            if (i < lane) before += x;
        }

        int first = blocks[b + FirstBit];
        int head = (kind << 1) | blocks[b + Last];
        if (kind == Stored)
        {
            int length = blocks[b + Bytes], source = blocks[b + From];
            int dataAt = ((first + 3 + 7) & ~7) + 32;
            if (lane == 0)
            {
                DeflateGpu.OrWordBits(words, 0, first, (uint)head, 3);
                DeflateGpu.OrWordBits(words, 0, dataAt - 32, (uint)length, 16);
                DeflateGpu.OrWordBits(words, 0, dataAt - 16, (uint)(length ^ 0xFFFF), 16);
            }
            for (int i = lane; i < length; i += lanes) DeflateGpu.OrWordBits(words, 0, dataAt + 8 * i, data[source + i], 8);
        }
        else
        {
            // the symbols of this thread's share
            int bit = first + blocks[b + HeaderBits] + before;
            int word = bit >> 5, count = bit & 31;
            uint held = 0;
            for (int i = from; i < to; i++)
            {
                int symbol = stream[at + i];
                int lit = symbol, extra = 0, distance = 0;
                bool match = symbol > 255;
                if (match)
                {
                    int length = symbol >> 16;
                    distance = symbol & 0xFFFF;
                    lit = DeflateGpu.LengthSymbol(length);
                    extra = DeflateGpu.LengthExtraValue(length);
                }
                // a code and what follows it are at most 15 + 13 bits
                int codeBits = blocks[b + LitLength + lit];
                Put(words, ref word, ref held, ref count, (uint)(blocks[b + LitCode + lit] | (extra << codeBits)), codeBits + ExtraBits(0, lit));
                if (match)
                {
                    int code = DeflateGpu.DistSymbol(distance);
                    codeBits = blocks[b + DistLength + code];
                    Put(words, ref word, ref held, ref count, (uint)(blocks[b + DistCode + code] | (DeflateGpu.DistExtraValue(distance) << codeBits)), codeBits + ExtraBits(1, code));
                }
            }
            if (count > 0) Atomic.Or(ref words[word], held);
            if (lane == 0)
            {
                int end = first + blocks[b + HeaderBits] + all;
                DeflateGpu.OrWordBits(words, 0, end, (uint)blocks[b + LitCode + EndOfBlock], blocks[b + LitLength + EndOfBlock]);
                WriteHeader(blocks, b, words, first, kind, head);
            }
        }
    }

    /// <summary>The three bits every block starts with and, with codes of its own, send_all_trees.</summary>
    private static void WriteHeader(ArrayView<int> t, int b, ArrayView<uint> words, int bit, int kind, int head)
    {
        int word = bit >> 5, count = bit & 31;
        uint held = 0;
        Put(words, ref word, ref held, ref count, (uint)head, 3);
        if (kind == Dynamic)
        {
            int lenCodes = t[b + LenCodes];
            int counts = (t[b + LitCodes] - 257) | (t[b + DistCodes] - 1) << 5 | (lenCodes - 4) << 10;
            Put(words, ref word, ref held, ref count, (uint)counts, 14);
            int entries = t[b + SequenceCount];
            for (int i = 0; i < lenCodes + entries; i++)
            {
                int value, bits;
                if (i < lenCodes)
                {
                    value = t[b + LenLength + InflateGpu.CodeLengthOrder(i)];
                    bits = 3;
                }
                else
                {
                    int entry = t[b + Sequence + i - lenCodes];
                    int symbol = entry & 255;
                    bits = t[b + LenLength + symbol];
                    value = t[b + LenCode + symbol] | (entry >> 8) << bits;
                    bits += ExtraBits(2, symbol);
                }
                Put(words, ref word, ref held, ref count, (uint)value, bits);
            }
        }
        if (count > 0) Atomic.Or(ref words[word], held);
    }

    /// <summary>A thread for each byte the batch may have.</summary>
    public static void OutputKernel(Index1D i, ArrayView<uint> words, ArrayView<byte> output, ArrayView<int> meta)
    {
        int k = i.X;
        if (k < meta[M.EndBit] >> 3) output[meta[M.OutPosition] + k] = (byte)(words[k >> 2] >> (8 * (k & 3)));
    }

    /// <summary>One thread: the next batch goes on behind this one.</summary>
    public static void AdvanceKernel(Index1D _, ArrayView<uint> words, ArrayView<int> meta)
    {
        int bit = meta[M.EndBit];
        int pending = bit & 7;
        int value = 0;
        if (pending != 0) value = (int)((words[bit >> 5] >> (bit & 24)) & ((1u << pending) - 1));
        meta[M.OutPosition] = meta[M.OutPosition] + (bit >> 3);
        meta[M.PendingBits] = pending;
        meta[M.Pending] = value;
    }

    // ---- level 0 ----

    /// <summary>Bytes of a stored block.</summary>
    public const int StoredBytes = 65535;

    /// <summary>A thread for each block of level 0: its five bytes before the data.</summary>
    public static void StoredHeaderKernel(Index1D i, ArrayView<byte> output, ArrayView<int> meta, int blocks)
    {
        int length = meta[M.End] - meta[M.Start] - i.X * StoredBytes;
        if (length > StoredBytes) length = StoredBytes;
        int at = meta[M.OutPosition] + i.X * (StoredBytes + 5);
        output[at] = (byte)(i.X == blocks - 1 ? 1 : 0);
        output[at + 1] = (byte)length;
        output[at + 2] = (byte)(length >> 8);
        output[at + 3] = (byte)(length ^ 0xFF);
        output[at + 4] = (byte)((length >> 8) ^ 0xFF);
    }

    /// <summary>A thread for each byte of level 0.</summary>
    public static void StoredDataKernel(Index1D i, ArrayView<byte> data, ArrayView<byte> output, ArrayView<int> meta, int from)
    {
        int k = from + i.X;
        output[meta[M.OutPosition] + k + 5 * (k / StoredBytes + 1)] = data[meta[M.Start] + k];
    }

    /// <summary>One thread: the output goes on <paramref name="bytes"/> bytes later.</summary>
    public static void SkipKernel(Index1D _, ArrayView<int> meta, int bytes) => meta[M.OutPosition] = meta[M.OutPosition] + bytes;

    // ---- around the data ----

    /// <summary>A thread for each byte: from the start of one buffer to <paramref name="at"/> in the other.</summary>
    public static void CopyKernel(Index1D i, ArrayView<byte> from, ArrayView<byte> to, int at) => to[at + i.X] = from[i.X];

    /// <summary>One thread: the first block of the stream starts at the input's first byte.</summary>
    public static void FirstBoundKernel(Index1D _, ArrayView<int> bounds, ArrayView<int> meta) => bounds[0] = meta[M.Start];

    /// <summary>One thread: the bits that wait, the checksum, and for gzip the length.</summary>
    public static void FinishKernel(Index1D _, ArrayView<byte> output, ArrayView<int> meta)
    {
        int at = meta[M.OutPosition];
        uint sum = (uint)meta[M.Checksum];
        int container = meta[M.Container];
        int trailer = 0;
        if (container == (int)DeflateContainer.Zlib)
        {
            sum = (sum >> 24) | ((sum >> 8) & 0xFF00) | ((sum << 8) & 0xFF0000) | (sum << 24);
            trailer = 4;
        }
        else if (container == (int)DeflateContainer.GZip)
        {
            trailer = 8;
        }
        uint length = (uint)(meta[M.End] - meta[M.Start]);
        for (int i = 0; i < trailer; i++) output[at + i] = (byte)((i < 4 ? sum : length) >> (8 * (i & 3)));
        meta[M.Total] = at + trailer;
    }
}

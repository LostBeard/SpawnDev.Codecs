// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// zlib's choice among the matches, by many threads. The behaviour follows deflate_slow, deflate_fast, deflate_rle and deflate_huff of zlib 1.3.1 (Copyright
// (C) 1995-2024 Jean-loup Gailly and Mark Adler, zlib licence); the arrangement is this library's.
//
// zlib goes through the input with one match pending: if the match at the next position is longer, the pending one becomes a literal, otherwise it is
// taken. So all there is to know at a position is whether it is reached with nothing pending (then its own match becomes pending) and, if its match is
// already pending, which of its two searches found it. That makes two states a position, and what follows from each is found without knowing whether the
// parse ever gets there:
//   Resolve  a thread for each chunk of 4096 positions, from its end to its start: from both states of each position, where the parse enters the next
//            chunk, in which state, and how many symbols that takes. A symbol is at most 258 bytes long, so only the last 512 positions are kept.
//   Entries  one thread, a step a chunk: where the parse really enters each chunk, and the number of its first symbol.
//   Walk     a thread for each chunk writes its symbols.
// Levels 1 to 3 remember only some positions: those where a symbol starts, and the inside of short matches. Their matches depend on all choices before
// them. They are found in rounds: assume which positions are remembered (at first all), find the matches and the parse from that, and with it which
// positions are remembered really (Flags). Up to the first position where that differs from the assumption everything is as zlib has it, so each round gets
// further, and when nothing differs the parse is zlib's. Filtered photos take 3 to 6 rounds. Data on which they hardly advance are parsed by one thread
// for a while (Serial).

using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.DeflateMeta;

namespace SpawnDev.Codecs.Compression;

internal static class DeflateParseKernels
{
    /// <summary>Positions of a chunk.</summary>
    public const int Chunk = 4096;
    /// <summary>Ints of a chunk's working memory: two states of 512 positions.</summary>
    public const int RingInts = 1024;
    /// <summary>Ints of a chunk's entry: position, state, symbols before it.</summary>
    public const int EntryInts = 3;
    /// <summary>Positions that the flags of a wave have behind it: a match that starts in it may be so long.</summary>
    public const int FlagsBehind = 512;

    /// <summary>
    /// What zlib does at position <paramref name="p"/> in state <paramref name="kind"/>: the match it takes, or 0 for a literal, and where and in which state it goes on.
    /// <paramref name="matches"/> has the wave's first position second.
    /// </summary>
    private static int Next(ArrayView<int> matches, int wave, ref int p, ref int kind, int good, int lazy)
    {
        int at = 2 * (p - wave + 1);
        int match = matches[at + kind];
        int length = match >> 16;
        int symbol = 0;
        int nextKind = 0;
        if (length >= 3)
        {
            bool take = length >= lazy;
            if (!take)
            {
                int k = length >= good ? 1 : 0;
                if ((matches[at + 2 + k] >> 16) <= length) take = true;
                else nextKind = k;
            }
            if (take) symbol = match;
        }
        p += symbol != 0 ? length : 1;
        kind = nextKind;
        return symbol;
    }

    /// <summary>
    /// A thread for each chunk of the positions <paramref name="from"/> to <paramref name="to"/>, from <paramref name="firstChunk"/> on. <paramref name="ring"/>: for each position
    /// and state of the chunk's first 512 positions, how far into the next chunk the parse enters it (9 bits), in which state (1 bit) and the symbols until then.
    /// </summary>
    public static void ResolveKernel(Index1D i, ArrayView<int> matches, ArrayView<int> ring, ArrayView<int> meta, int wave, int from, int to, int firstChunk)
    {
        int chunk = firstChunk + i.X;
        int start = from + chunk * Chunk;
        int end = start + Chunk;
        if (end > to) end = to;
        int ringAt = chunk * RingInts;
        int good = meta[M.Good], lazy = meta[M.Lazy];
        for (int p = end - 1; p >= start; p--)
        {
            for (int k = 0; k < 2; k++)
            {
                // the second state is only for a match that a short search found
                if ((k == 0) | (matches[2 * (p - wave + 1) + k] != 0))
                {
                    int q = p, kind = k;
                    Next(matches, wave, ref q, ref kind, good, lazy);
                    int r = (q - end) | (kind << 9);
                    if (q < end) r = ring[ringAt + 2 * (q & 511) + kind];
                    ring[ringAt + 2 * (p & 511) + k] = r + (1 << 10);
                }
            }
        }
    }

    /// <summary>One thread: the entries of the chunks from <paramref name="firstChunk"/> on; it begins with the state in <paramref name="meta"/>, or with the entry of <paramref name="firstChunk"/> if that is not 0.</summary>
    public static void EntriesKernel(Index1D _, ArrayView<int> ring, ArrayView<int> entries, ArrayView<int> meta, int from, int to, int firstChunk)
    {
        int chunks = (to - from + Chunk - 1) / Chunk;
        int p = meta[M.Position], kind = meta[M.Kind], count = 0;
        if (firstChunk > 0)
        {
            p = entries[firstChunk * EntryInts];
            kind = entries[firstChunk * EntryInts + 1];
            count = entries[firstChunk * EntryInts + 2];
        }
        for (int c = firstChunk; c < chunks; c++)
        {
            int end = from + (c + 1) * Chunk;
            if (end > to) end = to;
            entries[c * EntryInts] = p;
            entries[c * EntryInts + 1] = kind;
            entries[c * EntryInts + 2] = count;
            if (p < end)
            {
                int r = ring[c * RingInts + 2 * (p & 511) + kind];
                p = end + (r & 511);
                kind = (r >> 9) & 1;
                count += r >> 10;
            }
        }
        // the state behind the chunks: an entry of its own, as a wave may be entered more than once (levels 1 to 3)
        entries[chunks * EntryInts] = p;
        entries[chunks * EntryInts + 1] = kind;
        entries[chunks * EntryInts + 2] = count;
    }

    /// <summary>One thread: the wave's parse is final, the next one goes on behind it.</summary>
    public static void AcceptKernel(Index1D _, ArrayView<int> entries, ArrayView<int> symbols, ArrayView<int> meta, int chunks, int carried)
    {
        int count = entries[chunks * EntryInts + 2];
        meta[M.Position] = entries[chunks * EntryInts];
        meta[M.Kind] = entries[chunks * EntryInts + 1];
        meta[M.Symbols] = count;
        int last = -1;
        if (count > 0) last = symbols[carried + count - 1];
        meta[M.LastSymbol] = last;
    }

    /// <summary>
    /// A thread for each chunk writes its symbols (a byte, or a match) behind the <paramref name="carried"/> ones before the wave. <paramref name="bounds"/>: behind the start of the first
    /// block, for each block that is full, its end and the position at which zlib writes it.
    /// </summary>
    public static void WalkKernel(Index1D i, ArrayView<byte> data, ArrayView<int> matches, ArrayView<int> entries, ArrayView<int> symbols, ArrayView<int> bounds, ArrayView<int> meta,
        int wave, int from, int to, int carried)
    {
        int chunk = i.X;
        int end = from + (chunk + 1) * Chunk;
        if (end > to) end = to;
        int p = entries[chunk * EntryInts], kind = entries[chunk * EntryInts + 1];
        int at = carried + entries[chunk * EntryInts + 2];
        int good = meta[M.Good], lazy = meta[M.Lazy], full = meta[M.SymbolsPerBlock], late = meta[M.Late];
        while (p < end)
        {
            int start = p;
            int symbol = Next(matches, wave, ref p, ref kind, good, lazy);
            if (symbol == 0) symbol = data[start];
            symbols[at] = symbol;
            at++;
            if (at % full == 0)
            {
                int block = at / full;
                bounds[2 * block] = p;
                bounds[2 * block + 1] = start + late;
            }
        }
    }

    /// <summary>Z_HUFFMAN_ONLY, a thread for each byte: it is the symbol. zlib writes a block right behind its last byte.</summary>
    public static void LiteralsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> symbols, ArrayView<int> bounds, ArrayView<int> meta, int from, int carried)
    {
        int p = from + i.X;
        int at = carried + i.X;
        symbols[at] = data[p];
        int full = meta[M.SymbolsPerBlock];
        if ((at + 1) % full == 0)
        {
            int block = (at + 1) / full;
            bounds[2 * block] = p + 1;
            bounds[2 * block + 1] = p;
        }
    }

    // ---- levels 1 to 3 ----

    /// <summary>A thread for each position of the wave and those behind it: remembered, unless the parse before the wave has settled it.</summary>
    public static void AssumeKernel(Index1D i, ArrayView<int> inserted, ArrayView<int> meta, int wave)
    {
        int p = wave + i.X;
        if ((p < meta[M.Start]) | (p >= meta[M.Position])) inserted[i.X] = 1;
    }

    /// <summary>
    /// A thread for each chunk from <paramref name="firstChunk"/> on: which of its positions, and of those its last match covers, are remembered. <paramref name="differs"/>: the first position
    /// where that is not what was assumed.
    /// </summary>
    public static void FlagsKernel(Index1D i, ArrayView<int> matches, ArrayView<int> entries, ArrayView<int> inserted, ArrayView<int> differs, ArrayView<int> meta, int wave, int from, int to, int firstChunk)
    {
        int chunk = firstChunk + i.X;
        int end = from + (chunk + 1) * Chunk;
        if (end > to) end = to;
        int p = entries[chunk * EntryInts];
        int limit = meta[M.InsertLimit], stop = meta[M.End];
        int first = int.MaxValue;
        while (p < end)
        {
            int length = matches[2 * (p - wave + 1)] >> 16;
            if (length < 3) length = 1;
            int inside = (length <= limit) & (stop - p - length >= 3) ? 1 : 0;
            for (int j = 0; j < length; j++)
            {
                int flag = j == 0 ? 1 : inside;
                if (inserted[p - wave + j] != flag)
                {
                    inserted[p - wave + j] = flag;
                    if (p + j < first) first = p + j;
                }
            }
            p += length;
        }
        if (first != int.MaxValue) Atomic.Min(ref differs[0], first);
    }

    /// <summary>One thread: nothing differs yet.</summary>
    public static void ResetKernel(Index1D _, ArrayView<int> differs) => differs[0] = int.MaxValue;

    /// <summary>
    /// A thread for each hash: the table of the segment before segment <paramref name="segment"/>, for <see cref="SerialKernel"/>. One of them sets its position to the segment's first one.
    /// </summary>
    public static void SerialTableKernel(Index1D i, ArrayView<int> heads, ArrayView<int> table, ArrayView<int> meta, int wave, int segment)
    {
        table[i.X] = heads[(segment << meta[M.HashBits]) + i.X];
        if (i.X == 0) meta[M.SerialPosition] = wave + segment * DeflateMatchKernels.Segment;
    }

    /// <summary>
    /// One thread, for <paramref name="budget"/> positions and steps of its searches: up to the entry of <paramref name="chunk"/> it puts the positions that are remembered into the table; from
    /// there on it does what zlib does, up to position <paramref name="to"/>.
    /// </summary>
    public static void SerialKernel(Index1D _, ArrayView<byte> data, ArrayView<int> prev, ArrayView<int> table, ArrayView<int> inserted, ArrayView<int> entries, ArrayView<int> meta,
        int wave, int chunk, int to, int budget)
    {
        int entry = entries[chunk * EntryInts];
        int bits = meta[M.HashBits], stop = meta[M.End], limit = meta[M.InsertLimit];
        int prevAt = DeflateMatchKernels.Segment - wave;
        int p = meta[M.SerialPosition];
        int work = 0;
        while ((p < to) & (work < budget))
        {
            bool known = p < entry;
            int length = 1, inside = 1;
            int ahead = stop - p;
            if (!known)
            {
                // the search, before the position enters the table
                if (ahead >= 3)
                {
                    int match = DeflateMatchKernels.Longest(data, prev, prevAt, p, table[DeflateMatchKernels.Hash(data, p, bits)], ahead, meta[M.WindowSize], 2, meta[M.Nice], meta[M.Chain], ref work);
                    if (match != 0) length = match >> 16;
                }
                inside = (length <= limit) & (ahead - length >= 3) ? 1 : 0;
            }
            for (int j = 0; j < length; j++)
            {
                int q = p + j;
                int flag = j == 0 ? 1 : inside;
                if (known) flag = inserted[q - wave];
                else inserted[q - wave] = flag;
                if ((flag != 0) & (q < stop - 2))
                {
                    int h = DeflateMatchKernels.Hash(data, q, bits);
                    prev[prevAt + q] = table[h];
                    table[h] = q;
                }
            }
            p += length;
            work += length;
        }
        meta[M.SerialPosition] = p;
    }

    // ---- levels 4 to 9 with a lazy limit above the nice length ----

    /// <summary>One thread: <see cref="PendingKernel"/> begins where the wave's parse does.</summary>
    public static void PendingStartKernel(Index1D _, ArrayView<int> meta)
    {
        meta[M.SerialPosition] = meta[M.Position];
        meta[M.SerialKind] = meta[M.Kind];
    }

    /// <summary>
    /// zlib ends a search as soon as a match is nice, but it only looks at those longer than the pending one. If that is nice already and a better one is still looked for (no level's own
    /// limits do that), the search depends on the pending match. One thread goes through the parse up to position <paramref name="to"/>, <paramref name="budget"/> positions and steps a
    /// launch, and puts right what those searches find.
    /// </summary>
    public static void PendingKernel(Index1D _, ArrayView<byte> data, ArrayView<int> prev, ArrayView<int> matches, ArrayView<int> meta, int wave, int to, int budget)
    {
        int good = meta[M.Good], lazy = meta[M.Lazy], nice = meta[M.Nice], stop = meta[M.End];
        int prevAt = DeflateMatchKernels.Segment - wave;
        int p = meta[M.SerialPosition], kind = meta[M.SerialKind];
        int work = 0;
        while ((p < to) & (work < budget))
        {
            int length = matches[2 * (p - wave + 1) + kind] >> 16;
            if ((length >= nice) & (length < lazy))
            {
                int q = p + 1;
                int ahead = stop - q;
                int found = 0;
                if ((length < ahead) & (length < DeflateMatchKernels.MaxMatch))
                {
                    int chain = meta[length >= good ? M.ShortChain : M.Chain];
                    found = DeflateMatchKernels.Longest(data, prev, prevAt, q, prev[prevAt + q], ahead, meta[M.WindowSize], length, nice, chain, ref work);
                    found = DeflateMatchKernels.Allowed(found, meta);
                }
                matches[2 * (q - wave + 1) + (length >= good ? 1 : 0)] = found;
            }
            Next(matches, wave, ref p, ref kind, good, lazy);
            work++;
        }
        meta[M.SerialPosition] = p;
        meta[M.SerialKind] = kind;
    }

    /// <summary>A thread for each int: the parts of the wave that the next one needs, to where it expects them.</summary>
    public static void CarryKernel(Index1D i, ArrayView<int> prev, ArrayView<int> heads, ArrayView<int> matches, ArrayView<int> inserted, ArrayView<int> meta, int positions)
    {
        int k = i.X;
        int table = 1 << meta[M.HashBits];
        if (k < DeflateMatchKernels.Segment) prev[k] = prev[positions + k];
        if (k < table) heads[k] = heads[(positions / DeflateMatchKernels.Segment) * table + k];
        if (k < 2) matches[k] = matches[2 * positions + k];
        if ((k < FlagsBehind) & (meta[M.InsertLimit] > 0)) inserted[k] = inserted[positions + k];
    }

    /// <summary>One thread: the next wave's first block starts where this one's full blocks end.</summary>
    public static void CarryBoundKernel(Index1D _, ArrayView<int> bounds, int blocks) => bounds[0] = bounds[2 * blocks];

    /// <summary>A thread for each symbol of a block that is not full yet: from the end of one buffer to the start of the other.</summary>
    public static void CarrySymbolsKernel(Index1D i, ArrayView<int> from, ArrayView<int> to, int at) => to[i.X] = from[at + i.X];
}

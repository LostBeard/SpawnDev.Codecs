// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// zlib's choice among the matches, by many threads. The behaviour follows deflate_slow, deflate_rle and deflate_huff of zlib 1.3.1 (Copyright (C) 1995-2024
// Jean-loup Gailly and Mark Adler, zlib licence); the arrangement is this library's.
//
// zlib goes through the input with one match pending: if the match at the next position is longer, the pending one becomes a literal, otherwise it is
// taken. So all there is to know at a position is whether it is reached with nothing pending (then its own match becomes pending) and, if its match is
// already pending, which of its two searches found it. That makes two states a position, and what follows from each is found without knowing whether the
// parse ever gets there:
//   Resolve  a thread for each chunk of 4096 positions, from its end to its start: from both states of each position, where the parse enters the next
//            chunk, in which state, and how many symbols that takes. A symbol is at most 258 bytes long, so only the last 512 positions are kept.
//   Entries  one thread, a step a chunk: where the parse really enters each chunk, and the number of its first symbol.
//   Walk     a thread for each chunk writes its symbols.
// At levels 1 to 3 the matches depend on the choices: DeflateFastKernels finds both, and the entries, and Walk writes the symbols.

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
    /// A thread for each chunk of the positions <paramref name="from"/> to <paramref name="to"/>. <paramref name="ring"/>: for each position and state of the chunk's first 512
    /// positions, how far into the next chunk the parse enters it (9 bits), in which state (1 bit) and the symbols until then.
    /// </summary>
    public static void ResolveKernel(Index1D i, ArrayView<int> matches, ArrayView<int> ring, ArrayView<int> meta, int wave, int from, int to)
    {
        int chunk = i.X;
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

    /// <summary>One thread: the entries of the chunks; it begins with the state in <paramref name="meta"/>.</summary>
    public static void EntriesKernel(Index1D _, ArrayView<int> ring, ArrayView<int> entries, ArrayView<int> meta, int from, int to)
    {
        int chunks = (to - from + Chunk - 1) / Chunk;
        int p = meta[M.Position], kind = meta[M.Kind], count = 0;
        for (int c = 0; c < chunks; c++)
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
        // the state behind the chunks: an entry of its own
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
    public static void CarryKernel(Index1D i, ArrayView<int> prev, ArrayView<int> heads, ArrayView<int> matches, ArrayView<int> meta, int positions)
    {
        int k = i.X;
        int table = 1 << meta[M.HashBits];
        if (k < DeflateMatchKernels.Segment) prev[k] = prev[positions + k];
        if (k < table) heads[k] = heads[(positions / DeflateMatchKernels.Segment) * table + k];
        if (k < 2) matches[k] = matches[2 * positions + k];
    }

    /// <summary>One thread: the next wave's first block starts where this one's full blocks end.</summary>
    public static void CarryBoundKernel(Index1D _, ArrayView<int> bounds, int blocks) => bounds[0] = bounds[2 * blocks];

    /// <summary>A thread for each symbol of a block that is not full yet: from the end of one buffer to the start of the other.</summary>
    public static void CarrySymbolsKernel(Index1D i, ArrayView<int> from, ArrayView<int> to, int at) => to[i.X] = from[at + i.X];
}

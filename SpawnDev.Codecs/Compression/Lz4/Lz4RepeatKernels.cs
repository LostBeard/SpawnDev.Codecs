// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What the search of LZ4's levels 3 to 12 needs to know about each position. The behaviour follows lz4hc.c of LZ4 1.10.0 (Copyright (c) Yann Collet,
// BSD 2-Clause); the arrangement for many threads and the repeats are this library's.
//
// LZ4 puts every position into the chain of its 4-byte hash before it searches there, whatever the matches are, so all chains can be built first.
//   links   distance to the last position with the same hash (0: none within 65535 bytes) | how far the position's repeat goes back << 16
//   runs    distance of the repeat the position is in (0: none) | bytes from here on << 16
// A repeat is a stretch in which each byte equals the one a fixed distance before it: a run of one byte, an area of one colour, equal rows of a picture. LZ4
// compares such bytes again for each candidate, which one thread of an accelerator could not do in reasonable time. With the repeats a comparison jumps over
// them: when a - b is a multiple of the repeat's distance and all the bytes between are in it, the bytes at a and b are equal to its end.
//
// All arrays have the 65536 positions before the wave in front, for blocks that refer to those before them. A dictionary is put there as well, so that it ends where
// the block begins; with blocks of their own it is in front of each of them: positions before the block's start (the origin) are the dictionary's then.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.Lz4.Lz4Meta;

namespace SpawnDev.Codecs.Compression.Lz4;

internal static class Lz4RepeatKernels
{
    /// <summary>Positions a group chains; as many are kept from before the wave.</summary>
    public const int Segment = 65536;
    public const int HashBits = 15;
    public const int ChainLanes = 32;
    /// <summary>Positions a thread looks through for repeats, and how far before them it begins, so that it is in the same repeat as the thread before it.</summary>
    public const int Chunk = 1024, Before = 256;
    /// <summary>Ints of a chunk's edges: distance and end of the repeat at its first position, distance and start of the one at its last.</summary>
    public const int EdgeInts = 4;

    public static uint Read32(ArrayView<byte> d, int at) => (uint)d[at] | ((uint)d[at + 1] << 8) | ((uint)d[at + 2] << 16) | ((uint)d[at + 3] << 24);

    // Kernels come in two forms, without and with a dictionary: "with" is a constant, so the first ones have nothing of it left.

    /// <summary>The byte at a position; those before <paramref name="origin"/> are the dictionary's (64 KB, which end there).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ByteAt(ArrayView<byte> data, ArrayView<byte> dictionary, int p, int origin, bool with)
    {
        int v;
        if (with)
        {
            if (p < origin) v = dictionary[Segment + p - origin];
            else v = data[p];
        }
        else v = data[p];
        return v;
    }

    /// <summary>The four bytes at a position; never some of the dictionary's and some of the data's.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static uint Read32At(ArrayView<byte> data, ArrayView<byte> dictionary, int p, int origin, bool with)
    {
        uint v;
        if (with)
        {
            if (p < origin) v = Read32(dictionary, Segment + p - origin);
            else v = Read32(data, p);
        }
        else v = Read32(data, p);
        return v;
    }

    /// <summary>Where the links and runs of a position are.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int LinkIndex(int p, int origin, int linkAt, bool with)
    {
        int at = linkAt + p;
        if (with)
        {
            if (p < origin) at = Segment + p - origin;
        }
        return at;
    }

    /// <summary>Bits that are all 0 in a position in front of which the dictionary is: at the start of every block, or of the first one only.</summary>
    private static int OriginMask(ArrayView<int> meta) => meta[M.Linked] != 0 ? -1 : (1 << meta[M.BlockShift]) - 1;

    /// <summary>LZ4's hash of four bytes.</summary>
    public static int Hash(ArrayView<byte> d, int at, int bits) => (int)((Read32(d, at) * 2654435761u) >> (32 - bits));

    /// <summary>A thread for each hash of the segments from <paramref name="from"/> on: no position yet.</summary>
    public static void ClearHeadsKernel(Index1D i, ArrayView<int> heads, int from) => heads[from + i.X] = -1;

    /// <summary>A group for each segment: the distance to the last position with the same hash in the segment, and the segment's last position of each hash.</summary>
    public static void ChainsKernel(ArrayView<byte> data, ArrayView<int> links, ArrayView<int> heads, ArrayView<int> meta, int wave)
    {
        var hashes = SharedMemory.Allocate<int>(ChainLanes);
        int lane = Group.IdxX, lanes = Group.DimX;
        int segment = Grid.IdxX;
        int from = wave + segment * Segment;
        int length = meta[M.Length];
        int to = length - from < Segment ? length : from + Segment;
        int headAt = (segment + 1) << HashBits, first = meta[M.First];
        int linkAt = Segment - wave;
        int c = from;
        bool going = Group.BarrierOr(c < to);
        while (going)
        {
            int p = c + lane;
            bool has = p < to;
            // the input's last three positions have no four bytes
            bool enters = p < to & p < length - 3 & p >= first;
            int h = -1;
            if (enters) h = Hash(data, p, HashBits);
            hashes[lane] = h;
            Group.Barrier();
            bool last = enters;
            int distance = 0;
            if (enters)
            {
                int before = -1;
                for (int j = 0; j < lanes; j++)
                {
                    if (hashes[j] == h)
                    {
                        if (j < lane) before = c + j;
                        else if (j > lane) last = false;
                    }
                }
                if (before < 0) before = heads[headAt + h];
                if (before >= 0) distance = p - before;
            }
            if (has) links[linkAt + p] = distance;
            // every thread has read the table before any of them writes to it
            Group.Barrier();
            if (last) heads[headAt + h] = p;
            Group.Barrier();
            c += lanes;
            going = Group.BarrierOr(c < to);
        }
    }

    /// <summary>A thread for each position of the wave: those without a predecessor find it in the segment before, or in the dictionary.</summary>
    public static void LinkKernel(Index1D i, ArrayView<byte> data, ArrayView<int> links, ArrayView<int> heads, ArrayView<int> meta, int wave)
    {
        int p = wave + i.X;
        if (p < meta[M.Length] - 3)
        {
            if (links[Segment + i.X] == 0)
            {
                int slot = i.X / Segment, origin = 0;
                int start = wave + slot * Segment;
                if (meta[M.Dictionary] != 0)
                {
                    if ((start & OriginMask(meta)) == 0)
                    {
                        // the dictionary's positions count from its end
                        slot = 0;
                        origin = start;
                    }
                }
                int before = heads[(slot << HashBits) + Hash(data, p, HashBits)];
                if (before != -1)
                {
                    int distance = p - origin - before;
                    if (distance <= M.MaxDistance) links[Segment + i.X] = distance;
                }
            }
        }
    }

    /// <summary>
    /// A thread for each chunk: the distance of the repeat at each position, and the chunk's edges. A repeat goes on while the bytes are equal; behind its end the next one begins with
    /// the distance of the position's chain, if the byte there is equal.
    /// </summary>
    public static void ScanKernel(Index1D i, ArrayView<byte> data, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> edges, ArrayView<int> meta, int wave)
        => Scan(i, data, data, links, runs, edges, meta, wave, false);

    /// <inheritdoc cref="ScanKernel"/>
    public static void ScanDictionaryKernel(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> edges, ArrayView<int> meta,
        int wave)
        => Scan(i, data, dictionary, links, runs, edges, meta, wave, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Scan(Index1D i, ArrayView<byte> data, ArrayView<byte> dictionary, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> edges, ArrayView<int> meta, int wave,
        bool with)
    {
        int from = wave + i.X * Chunk;
        int length = meta[M.Length];
        int to = length - from < Chunk ? length : from + Chunk;
        int at = Segment - wave;
        int p = from - Before;
        if (p < 0) p = 0;
        int distance = 0, start = from, firstDistance = 0, firstEnd = from, origin = 0;
        if (with)
        {
            int mask = OriginMask(meta);
            origin = from & ~mask;
            if (from == origin)
            {
                // the first chunk goes on with the repeat at the dictionary's end
                p = from;
                distance = runs[Segment - 1] & 0xFFFF;
            }
        }
        while (p < to)
        {
            bool goes = false;
            if (distance != 0) goes = data[p] == ByteAt(data, dictionary, p - distance, origin, with);
            if (!goes)
            {
                distance = links[at + p] & 0xFFFF;
                if (distance != 0)
                {
                    if (data[p] != ByteAt(data, dictionary, p - distance, origin, with)) distance = 0;
                }
                start = p;
            }
            if (p >= from)
            {
                runs[at + p] = distance;
                if (p == from) firstDistance = distance;
                if (start <= from) firstEnd = p + 1;
            }
            p++;
        }
        int e = (i.X + 1) * EdgeInts;
        edges[e] = firstDistance;
        edges[e + 1] = firstEnd;
        edges[e + 2] = distance;
        edges[e + 3] = start < from ? from : start;
    }

    /// <summary>One thread, over the wave's <paramref name="chunks"/>: how far the repeats at their edges go in the chunks behind and before them.</summary>
    public static void JoinKernel(Index1D _, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> edges, ArrayView<int> meta, int wave, int chunks)
    {
        bool dictionary = meta[M.Dictionary] != 0;
        int mask = OriginMask(meta);
        // the position before the wave, or the dictionary's last one
        edges[0] = 0;
        edges[1] = 0;
        edges[2] = 0;
        edges[3] = 0;
        if ((wave > 0) | dictionary)
        {
            edges[2] = runs[Segment - 1] & 0xFFFF;
            edges[3] = wave - 1 - (int)((uint)links[Segment - 1] >> 16);
        }
        int behind = (chunks + 1) * EdgeInts;
        edges[behind] = 0;
        edges[behind + 1] = 0;
        edges[behind + 2] = 0;
        edges[behind + 3] = 0;
        for (int c = chunks - 1; c >= 1; c--)
        {
            int e = c * EdgeInts;
            int distance = edges[e];
            // the repeat fills the chunk
            if ((distance != 0) & (edges[e + 1] == wave + c * Chunk))
            {
                if (edges[e + EdgeInts] == distance) edges[e + 1] = edges[e + EdgeInts + 1];
            }
        }
        for (int c = 1; c <= chunks; c++)
        {
            int e = c * EdgeInts;
            int distance = edges[e + 2], from = wave + (c - 1) * Chunk;
            if ((distance != 0) & (edges[e + 3] == from))
            {
                if (dictionary & ((from & mask) == 0))
                {
                    if (edges[2] == distance) edges[e + 3] = from - wave + edges[3];
                }
                else if (edges[e - EdgeInts + 2] == distance) edges[e + 3] = edges[e - EdgeInts + 3];
            }
        }
    }

    /// <summary>A thread for each chunk: how far each position's repeat goes on and back (65535 at most).</summary>
    public static void ReachKernel(Index1D i, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> edges, ArrayView<int> meta, int wave)
    {
        int from = wave + i.X * Chunk;
        int length = meta[M.Length];
        int to = length - from < Chunk ? length : from + Chunk;
        int at = Segment - wave;
        int e = i.X * EdgeInts;
        int last = edges[e + 2], start = edges[e + 3];
        if (meta[M.Dictionary] != 0)
        {
            if ((from & OriginMask(meta)) == 0)
            {
                last = edges[2];
                start = from - wave + edges[3];
            }
        }
        for (int p = from; p < to; p++)
        {
            int distance = runs[at + p];
            if (distance != last) start = p;
            if (distance != 0)
            {
                int back = p - start;
                if (back > 65535) back = 65535;
                links[at + p] |= back << 16;
            }
            last = distance;
        }
        last = edges[e + 2 * EdgeInts];
        int end = edges[e + 2 * EdgeInts + 1];
        for (int p = to - 1; p >= from; p--)
        {
            int distance = runs[at + p];
            if (distance != last) end = p + 1;
            if (distance != 0)
            {
                int ahead = end - p;
                if (ahead > 65535) ahead = 65535;
                runs[at + p] = distance | (ahead << 16);
            }
            last = distance;
        }
    }

    /// <summary>A thread for each position of a segment: the wave's last segment becomes the one before the next wave.</summary>
    public static void KeepKernel(Index1D i, ArrayView<int> links, ArrayView<int> runs, int positions)
    {
        links[i.X] = links[positions + i.X];
        runs[i.X] = runs[positions + i.X];
    }

    /// <summary>A thread for each hash: so do its last positions.</summary>
    public static void KeepHeadsKernel(Index1D i, ArrayView<int> heads, int segments) => heads[i.X] = heads[(segments << HashBits) + i.X];

    /// <summary>Ints that are kept of a dictionary: links, runs, and the last position of each hash, counted from the dictionary's end (-1: none).</summary>
    public const int DictionaryInts = 2 * Segment + (1 << HashBits);

    /// <summary>A thread for each position of the dictionary, whose chains and repeats have been made as those of a first wave.</summary>
    public static void KeepDictionaryKernel(Index1D i, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> heads, ArrayView<int> kept)
    {
        int link = links[Segment + i.X];
        // The last three positions are in no chain. LZ4 has a distance of 0 there, which never leads further back than another.
        if (i.X >= Segment - 3) link = (link & ~0xFFFF) | 1;
        kept[i.X] = link;
        kept[Segment + i.X] = runs[Segment + i.X];
        if (i.X < 1 << HashBits)
        {
            int head = heads[(1 << HashBits) + i.X];
            kept[2 * Segment + i.X] = head < 0 ? -1 : head - Segment;
        }
    }

    /// <summary>A thread for each position of the dictionary: it comes before the first wave.</summary>
    public static void LoadDictionaryKernel(Index1D i, ArrayView<int> kept, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> heads, int headsAt)
    {
        links[i.X] = kept[i.X];
        runs[i.X] = kept[Segment + i.X];
        if (i.X < 1 << HashBits)
        {
            int head = kept[2 * Segment + i.X];
            heads[i.X] = head;
            links[headsAt + i.X] = head;
        }
    }
}

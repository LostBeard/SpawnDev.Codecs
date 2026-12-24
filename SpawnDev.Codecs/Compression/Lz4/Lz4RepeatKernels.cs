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
// All arrays have the 65536 positions before the wave in front, for blocks that refer to those before them.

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
        int headAt = (segment + 1) << HashBits;
        int linkAt = Segment - wave;
        int c = from;
        bool going = Group.BarrierOr(c < to);
        while (going)
        {
            int p = c + lane;
            bool has = p < to;
            // the input's last three positions have no four bytes
            bool enters = p < to & p < length - 3;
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

    /// <summary>A thread for each position of the wave: those without a predecessor find it in the segment before.</summary>
    public static void LinkKernel(Index1D i, ArrayView<byte> data, ArrayView<int> links, ArrayView<int> heads, ArrayView<int> meta, int wave)
    {
        int p = wave + i.X;
        if (p < meta[M.Length] - 3)
        {
            if (links[Segment + i.X] == 0)
            {
                int before = heads[((i.X / Segment) << HashBits) + Hash(data, p, HashBits)];
                if (before >= 0)
                {
                    int distance = p - before;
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
    {
        int from = wave + i.X * Chunk;
        int length = meta[M.Length];
        int to = length - from < Chunk ? length : from + Chunk;
        int at = Segment - wave;
        int p = from - Before;
        if (p < 0) p = 0;
        int distance = 0, start = from, firstDistance = 0, firstEnd = from;
        while (p < to)
        {
            bool goes = false;
            if (distance != 0) goes = data[p] == data[p - distance];
            if (!goes)
            {
                distance = links[at + p] & 0xFFFF;
                if (distance != 0)
                {
                    if (data[p] != data[p - distance]) distance = 0;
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
    public static void JoinKernel(Index1D _, ArrayView<int> links, ArrayView<int> runs, ArrayView<int> edges, int wave, int chunks)
    {
        // the position before the wave
        edges[0] = 0;
        edges[1] = 0;
        edges[2] = 0;
        edges[3] = 0;
        if (wave > 0)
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
            int distance = edges[e + 2];
            if ((distance != 0) & (edges[e + 3] == wave + (c - 1) * Chunk))
            {
                if (edges[e - EdgeInts + 2] == distance) edges[e + 3] = edges[e - EdgeInts + 3];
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
}

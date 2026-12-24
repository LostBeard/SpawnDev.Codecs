// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// zlib's hash chains and its match search for every position at once. The behaviour follows deflate.c of zlib 1.3.1 (Copyright (C) 1995-2024 Jean-loup
// Gailly and Mark Adler, zlib licence); the arrangement for many threads is this library's.
//
// zlib puts each position into the chain of its 3-byte hash before it searches there, so the chain a search follows is "the latest earlier position with
// this hash", again and again. At levels 4 to 9 every position is in the chains, whatever the matches are: nothing depends on the choices made before.
//   Chains   groups of 32 threads, one group for 32768 positions (a segment): each position's predecessor within its segment, and the segment's last
//            position of every hash.
//   Link     a thread for each position without one: the last position of its hash in the segment before. The window is at most 32768 bytes, so no
//            search gets further back than that.
//   Search   a thread for each position: the walk along the chain. What a search finds depends on the choices before it in one way only: behind a match
//            that is "good" already it takes a quarter of the steps. So each position gets both results, from one walk. (It also starts from the length
//            of the match before it, but what is not longer than that is not used.)
// The first position of all is never matched, as in zlib, where 0 means "none".

using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.DeflateMeta;

namespace SpawnDev.Codecs.Compression;

internal static class DeflateMatchKernels
{
    /// <summary>Positions of a segment (at least the largest window).</summary>
    public const int Segment = 32768;
    /// <summary>Threads that build a segment's chains, at most.</summary>
    public const int ChainLanes = 32;
    /// <summary>zlib's MIN_LOOKAHEAD: matches reach back the window's size less this.</summary>
    public const int MinLookahead = 262;
    public const int MaxMatch = 258;
    /// <summary>zlib's TOO_FAR.</summary>
    private const int TooFar = 4096;

    /// <summary>zlib's hash of three bytes.</summary>
    public static int Hash(ArrayView<byte> data, int p, int bits)
    {
        int shift = (bits + 2) / 3;
        return ((data[p] << (2 * shift)) ^ (data[p + 1] << shift) ^ data[p + 2]) & ((1 << bits) - 1);
    }

    /// <summary>A thread for each hash of the segments from <paramref name="from"/> on: no position yet.</summary>
    public static void ClearHeadsKernel(Index1D i, ArrayView<int> heads, int from) => heads[from + i.X] = -1;

    /// <summary>
    /// A group for each segment from <paramref name="firstSegment"/> on, of the wave that begins at position <paramref name="wave"/>. <paramref name="heads"/> has one table more
    /// than the wave has segments, the first one is that of the segment before the wave; so has <paramref name="prev"/>. With <paramref name="masked"/> only the positions with
    /// a flag in <paramref name="inserted"/> are in the chains (levels 1 to 3).
    /// </summary>
    public static void ChainsKernel(ArrayView<byte> data, ArrayView<int> prev, ArrayView<int> heads, ArrayView<int> inserted, ArrayView<int> meta, int wave, int firstSegment, int masked)
    {
        var hashes = SharedMemory.Allocate<int>(ChainLanes);
        int lane = Group.IdxX, lanes = Group.DimX;
        int segment = firstSegment + Grid.IdxX;
        int bits = meta[M.HashBits];
        int from = wave + segment * Segment;
        int to = from + Segment;
        // the last two positions have no three bytes
        int end = meta[M.End] - 2;
        if (to > end) to = end;
        int headAt = (segment + 1) << bits;
        int prevAt = Segment - wave;
        int c = from;
        bool going = Group.BarrierOr(c < to);
        while (going)
        {
            int p = c + lane;
            bool has = p < to;
            int h = -1;
            bool enters = has;
            if (has)
            {
                h = Hash(data, p, bits);
                if (masked != 0) enters = inserted[p - wave] != 0;
            }
            hashes[lane] = enters ? h : -1;
            Group.Barrier();
            bool last = enters;
            if (has)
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
                prev[prevAt + p] = before;
            }
            // every thread has read the table before any of them writes to it
            Group.Barrier();
            if (last) heads[headAt + h] = p;
            Group.Barrier();
            c += lanes;
            going = Group.BarrierOr(c < to);
        }
    }

    /// <summary>A thread for each position from <paramref name="from"/> (counted in the wave) on: a predecessor in the segment before.</summary>
    public static void LinkKernel(Index1D i, ArrayView<byte> data, ArrayView<int> prev, ArrayView<int> heads, ArrayView<int> meta, int wave, int from)
    {
        int k = from + i.X;
        int p = wave + k;
        if (p < meta[M.End] - 2)
        {
            if (prev[Segment + k] < 0)
            {
                int bits = meta[M.HashBits];
                prev[Segment + k] = heads[((k / Segment) << bits) + Hash(data, p, bits)];
            }
        }
    }

    /// <summary>
    /// A thread for each position from <paramref name="from"/> (counted in the wave) on: the match of a search and that of a short one, as length &lt;&lt; 16 | distance or 0, into
    /// <paramref name="matches"/>, where the wave's first position is the second one.
    /// </summary>
    public static void SearchKernel(Index1D i, ArrayView<byte> data, ArrayView<int> prev, ArrayView<int> matches, ArrayView<int> meta, int wave, int from)
    {
        int k = from + i.X;
        int p = wave + k;
        int ahead = meta[M.End] - p;
        int found = 0, shortFound = 0;
        if ((ahead >= 3) & (meta[M.NoMatches] == 0))
        {
            int window = meta[M.WindowSize];
            int farthest = window - MinLookahead;
            int limit = ahead < MaxMatch ? ahead : MaxMatch;
            int nice = meta[M.Nice];
            if (nice > ahead) nice = ahead;
            int chain = meta[M.Chain], shortChain = meta[M.ShortChain];
            int best = 2, bestAt = 0, steps = 0;
            int want = data[p + 2];
            bool full = false, quick = false;
            int c = prev[Segment + k];
            int distance = p - c;
            bool going = (c > 0) & (distance <= farthest);
            // At the very end of the input zlib may just have moved its window; the window's first position is then not matched.
            if ((distance == farthest) & (ahead < MinLookahead))
            {
                if (c % window == 0) going = false;
            }
            while (going)
            {
                if (best < limit)
                {
                    if (data[c + best] == want)
                    {
                        int n = 0, stop = limit;
                        while (n < stop)
                        {
                            if (data[c + n] != data[p + n]) stop = n;
                            else n++;
                        }
                        if (n > best)
                        {
                            best = n;
                            bestAt = c;
                            if (n < limit) want = data[p + n];
                        }
                    }
                }
                steps++;
                if (best >= nice)
                {
                    going = false;
                }
                else
                {
                    if (steps == shortChain)
                    {
                        shortFound = Pack(best, p - bestAt);
                        quick = true;
                    }
                    if (steps == chain)
                    {
                        found = Pack(best, p - bestAt);
                        full = true;
                    }
                    c = prev[Segment + c - wave];
                    // only the first one may be as far away as the window allows
                    going = (c > 0) & (p - c < farthest) & !(full & quick);
                }
            }
            if (!quick) shortFound = Pack(best, p - bestAt);
            if (!full) found = Pack(best, p - bestAt);
            found = Allowed(found, meta);
            shortFound = Allowed(shortFound, meta);
        }
        matches[2 * (k + 1)] = found;
        matches[2 * (k + 1) + 1] = shortFound;
    }

    /// <summary>
    /// For threads that parse alone: the match a search from position <paramref name="c"/> on finds at <paramref name="p"/>, as length &lt;&lt; 16 | distance, or 0 if none is longer than
    /// <paramref name="best"/> (2 at least, and less than what is ahead). <paramref name="prev"/> has position 0 at <paramref name="prevAt"/>. <paramref name="steps"/> goes up by the steps.
    /// </summary>
    public static int Longest(ArrayView<byte> data, ArrayView<int> prev, int prevAt, int p, int c, int ahead, int window, int best, int nice, int chain, ref int steps)
    {
        int farthest = window - MinLookahead;
        int most = ahead < MaxMatch ? ahead : MaxMatch;
        if (nice > ahead) nice = ahead;
        int bestAt = 0, taken = 0;
        int distance = p - c;
        bool going = (c > 0) & (distance <= farthest);
        if ((distance == farthest) & (ahead < MinLookahead))
        {
            if (c % window == 0) going = false;
        }
        while (going)
        {
            int n = 0, stop = most;
            while (n < stop)
            {
                if (data[c + n] != data[p + n]) stop = n;
                else n++;
            }
            bool longer = n > best;
            if (longer)
            {
                best = n;
                bestAt = c;
            }
            taken++;
            going = !(longer & (n >= nice)) & (taken != chain);
            if (going)
            {
                c = prev[prevAt + c];
                going = (c > 0) & (p - c < farthest);
            }
        }
        steps += taken;
        return bestAt > 0 ? (best << 16) | (p - bestAt) : 0;
    }

    private static int Pack(int length, int distance) => length < 3 ? 0 : (length << 16) | distance;

    /// <summary>zlib's rules for short matches at levels 4 to 9.</summary>
    public static int Allowed(int match, ArrayView<int> meta)
    {
        int length = match >> 16;
        bool dropped = (length <= 5) & (meta[M.Filtered] != 0);
        dropped |= (length == 3) & ((match & 0xFFFF) > TooFar) & (meta[M.DropFar] != 0);
        return dropped ? 0 : match;
    }

    /// <summary>Z_RLE, a thread for each position from <paramref name="from"/> (counted in the wave) on: how often the byte before it goes on.</summary>
    public static void RunsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> matches, ArrayView<int> meta, int wave, int from)
    {
        int k = from + i.X;
        int p = wave + k;
        int limit = meta[M.End] - p;
        if (limit > MaxMatch) limit = MaxMatch;
        int n = 0;
        if (p > 0)
        {
            int b = data[p - 1];
            while (n < limit)
            {
                if (data[p + n] != b) limit = n;
                else n++;
            }
        }
        matches[2 * (k + 1)] = Pack(n, 1);
        matches[2 * (k + 1) + 1] = 0;
    }
}

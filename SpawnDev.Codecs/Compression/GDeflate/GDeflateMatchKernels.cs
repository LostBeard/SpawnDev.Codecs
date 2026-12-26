// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// GDeflate, the first half of a tile: which matches there are. A port of the match finders of NVIDIA's libdeflate (hc_matchfinder.h and bt_matchfinder.h,
// Copyright 2016 Eric Biggers, MIT) into kernels.
//
// libdeflate goes through a tile byte by byte and enters every position into its tables, also those inside a match. So what it finds at a position does not depend on
// what it chose before, and can be found for all positions at once:
//   levels 1 to 7     the positions with the same hash of four bytes form a chain; a thread for each position goes back along it
//   levels 8 to 12    they form a binary tree, sorted by what follows. Entering a position changes the tree, so the positions of one hash need an order - but no other
//                     hash has a part in it: a thread for each hash that occurs.
// The search ends at a match of the level's "nice" length, whatever its full length is; that is looked up later, only for the matches that are used.
//
// Two habits of libdeflate matter for the bytes: a tile's first position is entered under hash 0 instead of its own, and the last four are not entered at all.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.GDeflate.GDeflateMeta;

namespace SpawnDev.Codecs.Compression.GDeflate;

internal static class GDeflateMatchKernels
{
    /// <summary>Threads of a tile, and positions of a step, when the chains are made.</summary>
    public const int ChainLanes = 32;
    /// <summary>The last position of each hash of three bytes, then of four bytes. 0 = none, or the first position in the place of hash 0.</summary>
    public const int HeadInts = 2 << 16;
    /// <summary>Most matches of a position: one of three bytes, and one for each step of the longest search.</summary>
    private const int MaxMatches = 104;
    /// <summary>In a list of hashes: this one is through.</summary>
    private const int Through = unchecked((int)0xFFFF0000);

    private static int Hash(uint bytes, int bits) => (int)((bytes * 0x1E35A7BDu) >> (32 - bits));

    /// <summary>
    /// A group for each tile: the last position before with the same hash of three bytes (low half; the position itself if there is none) and of four (high half).
    /// </summary>
    public static void ChainsKernel(ArrayView<byte> data, ArrayView<int> links, ArrayView<int> heads, ArrayView<int> job, int first, int from)
        => Chains(data, links, links, links, heads, links, job, first, from, false);

    /// <summary>
    /// The same for the levels with trees: the position before with the same hash of three bytes, the next one with the same hash of four (0 = none), and a list of the hashes
    /// that occur: first position | the same &lt;&lt; 16, and their number at its end.
    /// </summary>
    public static void TreeChainsKernel(ArrayView<byte> data, ArrayView<int> links, ArrayView<int> next, ArrayView<int> list, ArrayView<int> heads, ArrayView<int> signals, ArrayView<int> job,
        int first, int from)
        => Chains(data, links, next, list, heads, signals, job, first, from, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Chains(ArrayView<byte> data, ArrayView<int> links, ArrayView<int> next, ArrayView<int> list, ArrayView<int> heads, ArrayView<int> signals, ArrayView<int> job,
        int first, int from, bool tree)
    {
        // both hashes of each thread's position, and the number of hashes so far
        var hashes = SharedMemory.Allocate<int>(2 * ChainLanes + 1);
        int lane = Group.IdxX, lanes = Group.DimX;
        int slot = from + Grid.IdxX, tile = first + slot;
        int n = M.TileLength(job, tile), start = tile << M.TileBits, at = slot << M.TileBits;
        int bits3 = job[M.Hash3Bits];
        int head3 = Grid.IdxX * HeadInts, head4 = head3 + HeadInts / 2;
        if (lane == 0) hashes[2 * ChainLanes] = 0;
        int c = 0;
        bool going = Group.BarrierOr(c < n);
        while (going)
        {
            int p = c + lane;
            bool has = p < n, enters = p + 5 <= n;
            int h3 = -1, h4 = -1;
            if (enters)
            {
                h3 = 0;
                h4 = 0;
                if (p > 0)
                {
                    uint bytes = M.Read32(data, start + p);
                    h3 = Hash(bytes & 0xFFFFFF, bits3);
                    h4 = Hash(bytes, 16);
                }
            }
            hashes[lane] = h3;
            hashes[ChainLanes + lane] = h4;
            if (tree)
            {
                if (has) next[at + p] = 0;
            }
            Group.Barrier();
            int before3 = p, before4 = p;
            bool last3 = enters, last4 = enters;
            if (enters)
            {
                for (int j = 0; j < lanes; j++)
                {
                    if (hashes[j] == h3)
                    {
                        if (j < lane) before3 = c + j;
                        else if (j > lane) last3 = false;
                    }
                    if (hashes[ChainLanes + j] == h4)
                    {
                        if (j < lane) before4 = c + j;
                        else if (j > lane) last4 = false;
                    }
                }
                if (before3 == p & p > 0)
                {
                    int head = heads[head3 + h3];
                    if (head != 0 | h3 == 0) before3 = head;
                }
                if (before4 == p & p > 0)
                {
                    int head = heads[head4 + h4];
                    if (head != 0 | h4 == 0) before4 = head;
                }
            }
            if (has) links[at + p] = tree ? before3 : before3 | (before4 << 16);
            if (tree)
            {
                if (enters)
                {
                    if (before4 != p) next[at + before4] = p;
                    else
                    {
                        int k = Atomic.Add(ref hashes[2 * ChainLanes], 1);
                        list[at + k] = p | (p << 16);
                    }
                }
            }
            // every thread has read the table before any of them writes to it
            Group.Barrier();
            if (last3) heads[head3 + h3] = p;
            if (last4) heads[head4 + h4] = p;
            Group.Barrier();
            c += lanes;
            going = Group.BarrierOr(c < n);
        }
        if (tree)
        {
            if (lane == 0)
            {
                int buckets = hashes[2 * ChainLanes];
                list[at + M.Tile - 1] = buckets;
                Atomic.Max(ref signals[M.MostBuckets], buckets);
            }
        }
    }

    /// <summary>
    /// A thread for each position (<paramref name="from"/> = the launch's first one in the wave), levels 1 to 7: the longest match (length &lt;&lt; 16 | distance, 0 = none).
    /// Behind a match, libdeflate looks for a longer one at the next position with half as many steps: <paramref name="second"/>, with bit 24 set if no position before has
    /// the same hash of three bytes. Levels 1 to 4 do not do that.
    /// </summary>
    public static void SearchKernel(Index1D i, ArrayView<byte> data, ArrayView<int> links, ArrayView<int> matches, ArrayView<int> second, ArrayView<int> job, int first, int from)
    {
        int place = from + i.X, slot = place >> M.TileBits, p = place & (M.Tile - 1);
        int tile = first + slot, at = slot << M.TileBits;
        int n = M.TileLength(job, tile), start = tile << M.TileBits;
        int match = 0, other = 0;
        if (n - p >= 5)
        {
            int depth = job[M.Depth], rest = depth - (depth >> 1);
            int enough = IntrinsicMath.Min(job[M.Nice], n - p);
            int link = links[at + p];
            int before = link & 0xFFFF, c = link >>> 16;
            bool alone = before == p;
            int best = 2, distance = 0, half = 0;
            if (!alone)
            {
                if (M.Read24(data, start + before) == M.Read24(data, start + p))
                {
                    best = 3;
                    distance = p - before;
                }
            }
            int left = depth;
            bool going = c != p;
            while (going)
            {
                if (data[start + c + best] == data[start + p + best])
                {
                    int length = M.Common(data, start + c, start + p, 0, enough);
                    if (length >= 4 & length > best)
                    {
                        best = length;
                        distance = p - c;
                    }
                }
                left--;
                if (left >= rest & best >= 4) half = (best << 16) | distance;
                int q = links[at + c] >>> 16;
                going = best < enough & left > 0 & q != c;
                c = q;
            }
            // without a position in the table of three bytes libdeflate does not look at the one of four, but behind a match of four bytes and more it does
            if (!alone & best >= 3) match = (best << 16) | distance;
            other = half;
            if (alone) other |= 1 << 24;
        }
        matches[place] = match;
        if (job[M.Lazy] != 0) second[place] = other;
    }

    /// <summary>
    /// A thread for each hash (<paramref name="buckets"/> = the most of a tile) of each tile from the wave's <paramref name="from"/>th on, levels 8 to 12: enters its positions into its tree, and writes the
    /// matches found on the way into the tile's pool, longer ones behind shorter ones. <paramref name="slots"/> gets the first one's place &lt;&lt; 8 | their number.
    /// A child that a position does not have is the position itself. After about <paramref name="budget"/> steps the thread stops; the next launch goes on.
    /// </summary>
    public static void TreeKernel(Index1D i, ArrayView<byte> data, ArrayView<int> links, ArrayView<int> next, ArrayView<int> children, ArrayView<int> slots, ArrayView<int> pool,
        ArrayView<int> list, ArrayView<int> signals, ArrayView<int> job, int first, int from, int buckets, int round, int budget)
    {
        var found = LocalMemory.Allocate<int>(MaxMatches);
        int slot = i.X / buckets, bucket = i.X - slot * buckets;
        slot += from;
        int tile = first + slot, at = slot << M.TileBits;
        int todo = Through;
        if (bucket < list[at + M.Tile - 1]) todo = list[at + bucket];
        if (todo != Through)
        {
            int n = M.TileLength(job, tile), start = tile << M.TileBits;
            int nice = job[M.Nice], depth = job[M.Depth], room = job[M.Pool], poolAt = slot * room;
            int p = todo & 0xFFFF, root = todo >>> 16;
            int lastLength = 0, lastDistance = 0, steps = 0;
            bool more = true;
            while (more)
            {
                int enough = IntrinsicMath.Min(nice, n - p), count = 0;
                int here = start + p;
                // a match of three bytes: the last two positions with that hash
                int c = links[at + p];
                if (c != p)
                {
                    uint three = M.Read24(data, here);
                    if (M.Read24(data, start + c) == three)
                    {
                        found[0] = (3 << 16) | (p - c);
                        count = 1;
                    }
                    else
                    {
                        int c2 = links[at + c];
                        if (c2 != c)
                        {
                            if (M.Read24(data, start + c2) == three)
                            {
                                found[0] = (3 << 16) | (p - c2);
                                count = 1;
                            }
                        }
                    }
                }
                // the way down the tree. What follows is less than here in all of one half, more in all of the other; both get their next part below these places.
                int best = 3, distance = 0, node = root;
                int lessAt = p, lessSide = 0, moreAt = p, moreSide = 1;
                int lessLength = 0, moreLength = 0, length = 0, left = depth;
                children[at + p] = p | (p << 16);
                if (root != p)
                {
                    // In data that repeat, the last position's match goes on here one repeat later: so much is known to be the same.
                    int step = p - root;
                    if (step == lastDistance)
                    {
                        int known = IntrinsicMath.Min(lastLength - step, enough);
                        if (known > 0) length = known - 1;
                    }
                }
                bool going = node != p, joined = false;
                while (going)
                {
                    int there = start + node;
                    if (data[there + length] == data[here + length])
                    {
                        length = M.Common(data, there, here, length + 1, enough);
                        if (length > best)
                        {
                            best = length;
                            distance = p - node;
                            found[count] = (length << 16) | distance;
                            count++;
                        }
                    }
                    int both = children[at + node];
                    int less = both & 0xFFFF, greater = both >>> 16;
                    if (length >= enough)
                    {
                        // the new position takes the place of this one
                        SetChild(children, at, lessAt, lessSide, less == node ? lessAt : less);
                        SetChild(children, at, moreAt, moreSide, greater == node ? moreAt : greater);
                        going = false;
                        joined = true;
                    }
                    else
                    {
                        int q;
                        if (data[there + length] < data[here + length])
                        {
                            SetChild(children, at, lessAt, lessSide, node);
                            lessAt = node;
                            lessSide = 1;
                            q = greater;
                            lessLength = length;
                            if (moreLength < length) length = moreLength;
                        }
                        else
                        {
                            SetChild(children, at, moreAt, moreSide, node);
                            moreAt = node;
                            moreSide = 0;
                            q = less;
                            moreLength = length;
                            if (lessLength < length) length = lessLength;
                        }
                        left--;
                        going = q != node & left > 0;
                        node = q;
                    }
                    steps++;
                }
                if (!joined)
                {
                    SetChild(children, at, lessAt, lessSide, lessAt);
                    SetChild(children, at, moreAt, moreSide, moreAt);
                }

                int value = 0;
                if (count > 0)
                {
                    int to = Atomic.Add(ref signals[M.Used + slot], count);
                    if (to + count <= room)
                    {
                        for (int k = 0; k < count; k++) pool[poolAt + to + k] = found[k];
                    }
                    else Atomic.Max(ref signals[M.Needed], to + count);
                    value = (to << 8) | count;
                }
                slots[at + p] = value;
                lastLength = best;
                lastDistance = distance;
                steps++;

                int behind = next[at + p];
                if (behind == 0)
                {
                    todo = Through;
                    more = false;
                }
                else
                {
                    root = p;
                    p = behind;
                    todo = p | (root << 16);
                    more = steps < budget;
                }
            }
            list[at + bucket] = todo;
            if (todo != Through) Atomic.Max(ref signals[M.Unfinished], round);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SetChild(ArrayView<int> children, int at, int node, int side, int child)
    {
        int both = children[at + node];
        children[at + node] = side == 0 ? (both & unchecked((int)0xFFFF0000)) | child : (both & 0xFFFF) | (child << 16);
    }
}

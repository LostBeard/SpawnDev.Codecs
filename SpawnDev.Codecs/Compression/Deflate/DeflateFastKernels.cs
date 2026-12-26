// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// zlib's levels 1 to 3 by many threads. The behaviour follows deflate_fast of zlib 1.3.1 (Copyright (C) 1995-2024 Jean-loup Gailly and Mark Adler, zlib
// licence); the arrangement is this library's.
//
// These levels take every match as it is found and remember only some positions: those where a symbol starts, and the inside of short matches. So what is
// found somewhere depends on all choices before it, but not for long: when the loop begins somewhere with nothing remembered, nearly everything is as it
// has to be a few segments later. So each segment (32768 positions) has a thread that runs zlib's own loop, all of them side by side:
//   Enter   a thread for each segment: it (re)starts if it has to begin with something else than before.
//   Open    the hash table it begins with is copied to the one it works with.
//   Step    a thread for each segment, for a limited amount of work: zlib's loop.
//   Pass    what a finished segment leaves (its table, its chains, where its last symbol ends) goes to the next one, less what is out of reach there. If that
//           differs from what that one began with, it starts again.
// When no segment has anything to do, the first one was right from the start, the second one began with what the first has left, and so on: the symbols are
// zlib's. Text takes 10 to 20 runs of the last segment to get there, programs and pictures about 5.
//
//   heads    a table for each segment: the last position of each hash before it, -1 without. What the segment begins with
//   table    the one it works with, and leaves
//   prev     for each segment the positions of the one before it, with the position before each in its chain; so the wave's are one segment further on
//   matches  two ints for each position of the wave, the first one is the second pair: the match where a symbol starts; the position before in the chain, -1
//            without or if it is not remembered

using ILGPU;
using ILGPU.Runtime;
using K = SpawnDev.Codecs.Compression.DeflateMatchKernels;
using M = SpawnDev.Codecs.Compression.DeflateMeta;
using P = SpawnDev.Codecs.Compression.DeflateParseKernels;

namespace SpawnDev.Codecs.Compression;

internal static class DeflateFastKernels
{
    // A segment's state: whether it runs; the position; the symbols so far; the last chunk whose entry is known; what comes before Settled is part of the last match, and
    // is remembered if Inside is 1; what it has begun with; what it leaves, and how many symbols; it has just started; it has left something new; it must start.
    private const int Phase = 0, Position = 1, Count = 2, Seen = 3, Settled = 4, Inside = 5, EntryPosition = 6, EntryInside = 7, ExitPosition = 8, ExitInside = 9, ExitCount = 10,
        Fresh = 11, New = 12, Again = 13;
    public const int StateInts = 14;
    private const int Done = 0, Started = 1, Runs = 2;
    /// <summary>Ints of <c>differs</c> for a segment: it gets something else than before; it gets something.</summary>
    public const int DiffersInts = 2;
    /// <summary>Entries of the tables and chains that one thread copies or compares.</summary>
    public const int CopyChunk = 256;

    /// <summary>A thread for each segment: it begins as if a symbol ended before it, the first one with what the wave before has left.</summary>
    public static void InitKernel(Index1D i, ArrayView<int> state, ArrayView<int> differs, ArrayView<int> meta, int wave)
    {
        int at = i.X * StateInts;
        int start = wave + i.X * K.Segment;
        for (int k = 0; k < StateInts; k++) state[at + k] = 0;
        if (start < meta[M.Start]) start = meta[M.Start];
        int inside = 0;
        if (i.X == 0)
        {
            start = meta[M.Position];
            inside = meta[M.Kind];
        }
        state[at + EntryPosition] = start;
        state[at + EntryInside] = inside;
        state[at + Again] = 1;
        for (int k = 0; k < DiffersInts; k++) differs[i.X * DiffersInts + k] = 0;
    }

    private static int Reach(ArrayView<int> meta, int start) => start - (meta[M.WindowSize] - K.MinLookahead);

    /// <summary>
    /// A thread for <see cref="CopyChunk"/> entries of a table or a segment's chains, for each segment but the first: if the one before it has left something new and it is not running
    /// itself, that is what it begins with from now on.
    /// </summary>
    public static void PassKernel(Index1D i, ArrayView<int> heads, ArrayView<int> table, ArrayView<int> prev, ArrayView<int> matches, ArrayView<int> state, ArrayView<int> differs,
        ArrayView<int> meta, int wave)
    {
        int hashes = 1 << meta[M.HashBits];
        int each = (hashes + K.Segment) / CopyChunk;
        int s = i.X / each + 1;
        int k = (i.X - (s - 1) * each) * CopyChunk;
        int from = (s - 1) * StateInts;
        if ((state[from + Phase] != Done) | (state[from + New] == 0) | (state[s * StateInts + Phase] != Done)) return;
        if (k == 0) Atomic.Max(ref differs[s * DiffersInts + 1], 1);
        int reach = Reach(meta, wave + s * K.Segment);
        bool changed = false;
        if (k < hashes)
        {
            int at = s * hashes + k, before = at - hashes;
            for (int j = 0; j < CopyChunk; j++)
            {
                int v = table[before + j];
                if (v < reach) v = -1;
                if (heads[at + j] != v)
                {
                    heads[at + j] = v;
                    changed = true;
                }
            }
        }
        else
        {
            k -= hashes;
            int at = s * K.Segment + k, before = at - K.Segment;
            for (int j = 0; j < CopyChunk; j++)
            {
                int v = matches[2 * (before + j) + 3];
                if ((v < reach) | (wave + before + j < reach)) v = -1;
                if (prev[at + j] != v)
                {
                    prev[at + j] = v;
                    changed = true;
                }
            }
        }
        if (changed) Atomic.Max(ref differs[s * DiffersInts], 1);
    }

    /// <summary>A thread for each segment: does it start again? <paramref name="active"/> becomes this <paramref name="round"/> if any segment has something to do.</summary>
    public static void EnterKernel(Index1D i, ArrayView<int> state, ArrayView<int> differs, ArrayView<int> active, int round)
    {
        int at = i.X * StateInts, before = at - StateInts, given = i.X * DiffersInts;
        int fresh = 0;
        if (state[at + Phase] == Done)
        {
            bool again = (state[at + Again] != 0) | (differs[given] != 0);
            if (differs[given + 1] != 0)
            {
                // only this thread looks at and changes this one of the segment before
                state[before + New] = 0;
                int position = state[before + ExitPosition], inside = state[before + ExitInside];
                if ((position != state[at + EntryPosition]) | (inside != state[at + EntryInside]))
                {
                    state[at + EntryPosition] = position;
                    state[at + EntryInside] = inside;
                    again = true;
                }
            }
            if (again)
            {
                fresh = 1;
                state[at + Again] = 0;
                state[at + Phase] = Started;
            }
        }
        state[at + Fresh] = fresh;
        differs[given] = 0;
        differs[given + 1] = 0;
        if (state[at + Phase] != Done) Atomic.Max(ref active[0], round);
    }

    /// <summary>A thread for <see cref="CopyChunk"/> entries of a segment's table: if the segment has just started, it gets the one it begins with.</summary>
    public static void OpenKernel(Index1D i, ArrayView<int> heads, ArrayView<int> table, ArrayView<int> state, ArrayView<int> meta)
    {
        int each = (1 << meta[M.HashBits]) / CopyChunk;
        if (state[i.X / each * StateInts + Fresh] == 0) return;
        int at = i.X * CopyChunk;
        for (int k = 0; k < CopyChunk; k++) table[at + k] = heads[at + k];
    }

    /// <summary>
    /// A thread for each segment, for <paramref name="budget"/> positions and steps of its searches. <paramref name="entries"/>: where the parse of the positions <paramref name="from"/> to
    /// <paramref name="to"/> enters each chunk, and how many symbols of the segment come before.
    /// </summary>
    public static void StepKernel(Index1D i, ArrayView<byte> data, ArrayView<int> prev, ArrayView<int> matches, ArrayView<int> table, ArrayView<int> state, ArrayView<int> entries,
        ArrayView<int> meta, int wave, int from, int to, int budget)
    {
        int at = i.X * StateInts;
        int phase = state[at + Phase];
        if (phase == Done) return;
        int bits = meta[M.HashBits], window = meta[M.WindowSize], chain = meta[M.Chain], limit = meta[M.InsertLimit], first = meta[M.Start], stop = meta[M.End];
        int farthest = window - K.MinLookahead;
        int start = wave + i.X * K.Segment;
        int end = to - start < K.Segment ? to : start + K.Segment;
        int tableAt = i.X << bits;
        int p = state[at + Position], count = state[at + Count], seen = state[at + Seen], settled = state[at + Settled], inside = state[at + Inside];
        if (phase == Started)
        {
            p = start;
            count = 0;
            // the last chunk that begins before the segment
            seen = -1;
            if (start > from) seen = (start - 1 - from) / P.Chunk;
            settled = state[at + EntryPosition];
            inside = state[at + EntryInside];
        }
        int work = 0;
        while ((p < end) & (work < budget))
        {
            work++;
            int ahead = stop - p, slot = 2 * (p - wave) + 2;
            bool symbol = p >= settled;
            int before = -1;
            // the dictionary is remembered as a whole
            if ((ahead >= 3) & (symbol | (inside != 0) | (p < first)))
            {
                int h = tableAt + K.Hash(data, p, bits);
                before = table[h];
                table[h] = p;
            }
            matches[slot + 1] = before;
            if (symbol)
            {
                int chunk = (p - from) / P.Chunk;
                if (chunk > seen)
                {
                    seen = chunk;
                    Enter(entries, chunk, p, count);
                }
                int c = before, distance = p - c;
                int most = ahead < K.MaxMatch ? ahead : K.MaxMatch, nice = meta[M.Nice];
                if (nice > most) nice = most;
                int best = 2, bestAt = 0, taken = 0;
                bool going = (c > 0) & (distance <= farthest);
                // At the very end of the input zlib may just have moved its window; the window's first position is then not matched.
                if ((distance == farthest) & (ahead < K.MinLookahead))
                {
                    if (c % window == 0) going = false;
                }
                while (going)
                {
                    if (data[c + best] == data[p + best])
                    {
                        int n = 0, last = most;
                        while (n < last)
                        {
                            if (data[c + n] != data[p + n]) last = n;
                            else n++;
                        }
                        work += n >> 3;
                        if (n > best)
                        {
                            best = n;
                            bestAt = c;
                        }
                    }
                    taken++;
                    going = (best < nice) & (taken != chain);
                    if (going)
                    {
                        // the segment's own chains, or those of the one before it
                        if (c >= start) c = matches[2 * (c - wave) + 3];
                        else c = prev[K.Segment + c - wave];
                        going = (c > 0) & (p - c < farthest);
                    }
                }
                work += taken;
                int length = 1, match = 0;
                if (bestAt > 0)
                {
                    length = best;
                    match = (best << 16) | (p - bestAt);
                }
                matches[slot] = match;
                inside = (length <= limit) & (ahead - length >= 3) ? 1 : 0;
                settled = p + length;
                count++;
            }
            p++;
        }
        phase = Runs;
        if (p >= end)
        {
            // a chunk that begins in the segment may be entered behind it
            if (end > from)
            {
                int chunk = (end - 1 - from) / P.Chunk;
                if (chunk > seen) Enter(entries, chunk, settled, count);
            }
            state[at + ExitPosition] = settled;
            state[at + ExitInside] = settled > end ? inside : 0;
            state[at + ExitCount] = count;
            state[at + New] = 1;
            phase = Done;
        }
        state[at + Phase] = phase;
        state[at + Position] = p;
        state[at + Count] = count;
        state[at + Seen] = seen;
        state[at + Settled] = settled;
        state[at + Inside] = inside;
    }

    private static void Enter(ArrayView<int> entries, int chunk, int position, int count)
    {
        entries[chunk * P.EntryInts] = position;
        entries[chunk * P.EntryInts + 1] = 0;
        entries[chunk * P.EntryInts + 2] = count;
    }

    /// <summary>One thread, when the wave's segments are finished: the symbols before each chunk, and behind the last one where the next wave goes on.</summary>
    public static void SumKernel(Index1D _, ArrayView<int> state, ArrayView<int> entries, int wave, int from, int to, int segments)
    {
        int chunks = (to - from + P.Chunk - 1) / P.Chunk;
        int count = 0, segment = 0, at = 0;
        int end = wave + K.Segment;
        for (int c = 0; c < chunks; c++)
        {
            int start = from + c * P.Chunk;
            while (start >= end)
            {
                count += state[at + ExitCount];
                at += StateInts;
                segment++;
                end += K.Segment;
            }
            entries[c * P.EntryInts + 2] += count;
        }
        while (segment < segments)
        {
            count += state[at + ExitCount];
            at += StateInts;
            segment++;
        }
        entries[chunks * P.EntryInts] = state[at - StateInts + ExitPosition];
        entries[chunks * P.EntryInts + 1] = state[at - StateInts + ExitInside];
        entries[chunks * P.EntryInts + 2] = count;
    }

    /// <summary>A thread for each entry of a table or of a segment's chains: what the last one of the wave's <paramref name="segments"/> leaves is what the next wave begins with.</summary>
    public static void CarryKernel(Index1D i, ArrayView<int> heads, ArrayView<int> table, ArrayView<int> prev, ArrayView<int> matches, ArrayView<int> meta, int wave, int segments)
    {
        int k = i.X, hashes = 1 << meta[M.HashBits];
        int reach = Reach(meta, wave + segments * K.Segment);
        if (k < hashes)
        {
            int v = table[(segments - 1) * hashes + k];
            heads[k] = v < reach ? -1 : v;
        }
        if (k < K.Segment)
        {
            int p = (segments - 1) * K.Segment + k;
            int v = matches[2 * p + 3];
            prev[k] = (v < reach) | (wave + p < reach) ? -1 : v;
        }
    }
}

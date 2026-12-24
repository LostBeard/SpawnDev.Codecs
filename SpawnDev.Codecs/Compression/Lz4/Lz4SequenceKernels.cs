// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// From a wave's sequences to its blocks in the frame, for all levels of Lz4BlockEncoder. The block format and the rules for when a block does not shrink are
// those of LZ4 1.10.0 (Copyright (c) Yann Collet, BSD 2-Clause).
//
//   sequences   4 ints for each: start, length, offset, bytes that all sequences of the wave before it take; behind the last one the bytes of all
//   firsts      a segment's first sequence, and behind the last segment the number of sequences
//   stops       a block's first sequence at which LZ4 finds that the block does not shrink
//   blocks      4 ints for each: bytes of its data in the frame (0: it is stored as it is), its bytes before the last literals, where those begin in the input,
//               its place in the frame
// A block's sequences are never spread over blocks, so its first segment's first sequence is its own first one.
//
// A block without a frame has as many waves as it needs. All that a wave can write is what its sequences cover, from where the wave before has stopped: for these
// kernels (their "wave") the wave and the only block begin there. What comes behind the last sequence is up to the waves that follow.

using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Compression.Lz4.Lz4Meta;

namespace SpawnDev.Codecs.Compression.Lz4;

internal static class Lz4SequenceKernels
{
    public const int SequenceInts = 4, BlockInts = 4;
    private const int StartOf = 0, LengthOf = 1, OffsetOf = 2, BytesBefore = 3;
    private const int Coded = 0, LastToken = 1, LastAnchor = 2, Place = 3;
    /// <summary>Sequences, and bytes of literals, that one thread takes on.</summary>
    public const int Chunk = 256;
    /// <summary>16-byte stripes of a block's checksum in one launch.</summary>
    public const int ChecksumStripes = 65536;

    /// <summary>One thread: the segments' numbers of sequences become the first one of each; nothing is known about the blocks yet.</summary>
    public static void SumKernel(Index1D _, ArrayView<int> firsts, ArrayView<int> stops, ArrayView<int> signals, int segments, int blocks)
    {
        int sum = 0;
        for (int s = 0; s < segments; s++)
        {
            int n = firsts[s];
            firsts[s] = sum;
            sum += n;
        }
        firsts[segments] = sum;
        signals[M.Sequences] = sum;
        signals[M.FirstStored] = int.MaxValue;
        for (int b = 0; b < blocks; b++) stops[b] = int.MaxValue;
    }

    /// <summary>The bytes that follow a token for a number of which it holds up to 15.</summary>
    private static int MoreBytes(int n) => n >= 15 ? 1 + (n - 15) / 255 : 0;

    /// <summary>Where sequence <paramref name="k"/>'s literals begin: behind the sequence before it, or at the block's start.</summary>
    private static int AnchorOf(ArrayView<int> sequences, int k, int blockStart)
    {
        int anchor = blockStart;
        if (k > 0)
        {
            int before = sequences[(k - 1) * SequenceInts + StartOf];
            if (before >= blockStart) anchor = before + sequences[(k - 1) * SequenceInts + LengthOf];
        }
        return anchor;
    }

    private static int BytesOf(ArrayView<int> sequences, int k, int blockMask, int written)
    {
        int start = sequences[k * SequenceInts + StartOf];
        int literals = start - AnchorOf(sequences, k, Math.Max(start & blockMask, written));
        return 3 + literals + MoreBytes(literals) + MoreBytes(sequences[k * SequenceInts + LengthOf] - M.MinMatch);
    }

    /// <summary>A thread for so many sequences: their bytes.</summary>
    public static void SizesKernel(Index1D i, ArrayView<int> sequences, ArrayView<int> sums, ArrayView<int> meta, int count)
    {
        int mask = ~((1 << meta[M.BlockShift]) - 1), written = meta[M.Written];
        int k = i.X * Chunk;
        int to = count - k < Chunk ? count : k + Chunk;
        int sum = 0;
        while (k < to)
        {
            sum += BytesOf(sequences, k, mask, written);
            k++;
        }
        sums[i.X] = sum;
    }

    /// <summary>One thread: the bytes before each group of sequences, and those of all.</summary>
    public static void SumSizesKernel(Index1D _, ArrayView<int> sequences, ArrayView<int> sums, int chunks, int count)
    {
        int sum = 0;
        for (int c = 0; c < chunks; c++)
        {
            int n = sums[c];
            sums[c] = sum;
            sum += n;
        }
        sequences[count * SequenceInts + BytesBefore] = sum;
    }

    /// <summary>A thread for so many sequences: the bytes before each.</summary>
    public static void PlacesKernel(Index1D i, ArrayView<int> sequences, ArrayView<int> sums, ArrayView<int> meta, int count)
    {
        int mask = ~((1 << meta[M.BlockShift]) - 1), written = meta[M.Written];
        int k = i.X * Chunk;
        int to = count - k < Chunk ? count : k + Chunk;
        int sum = sums[i.X];
        while (k < to)
        {
            sequences[k * SequenceInts + BytesBefore] = sum;
            sum += BytesOf(sequences, k, mask, written);
            k++;
        }
    }

    /// <summary>A thread for each sequence: does LZ4 give the block up here, because it might not become smaller?</summary>
    public static void CheckKernel(Index1D i, ArrayView<int> sequences, ArrayView<int> firsts, ArrayView<int> stops, ArrayView<int> meta, int wave)
    {
        int at = i.X * SequenceInts;
        int start = sequences[at + StartOf];
        int shift = meta[M.BlockShift];
        int block = (start - wave) >> shift;
        int blockStart = wave + (block << shift);
        int size = meta[M.Length] - blockStart;
        if (size > 1 << shift) size = 1 << shift;
        int first = firsts[block << (shift - meta[M.SegmentShift])];
        int op = sequences[at + BytesBefore] - sequences[first * SequenceInts + BytesBefore];
        int literals = start - AnchorOf(sequences, i.X, blockStart);
        int code = sequences[at + LengthOf] - M.MinMatch;
        bool over = op + 1 + literals / 255 + literals + 8 > size - 1;
        op += 3 + literals + MoreBytes(literals);
        int more = meta[M.FastRule] != 0 ? (code + 240) / 255 : code / 255;
        if (over | (op + more + 6 > size - 1)) Atomic.Min(ref stops[block], i.X);
    }

    /// <summary>A thread for each block: its size, and whether it is stored as it is.</summary>
    public static void BlocksKernel(Index1D i, ArrayView<int> sequences, ArrayView<int> firsts, ArrayView<int> stops, ArrayView<int> blocks, ArrayView<int> signals, ArrayView<int> meta, int wave,
        int segments)
    {
        int shift = meta[M.BlockShift];
        int blockStart = wave + (i.X << shift);
        int size = meta[M.Length] - blockStart;
        if (size > 1 << shift) size = 1 << shift;
        int perBlock = shift - meta[M.SegmentShift];
        int behind = (i.X + 1) << perBlock;
        if (behind > segments) behind = segments;
        int first = firsts[i.X << perBlock], to = firsts[behind];
        int op = sequences[to * SequenceInts + BytesBefore] - sequences[first * SequenceInts + BytesBefore];
        int anchor = blockStart;
        if (to > first) anchor = sequences[(to - 1) * SequenceInts + StartOf] + sequences[(to - 1) * SequenceInts + LengthOf];
        int literals = blockStart + size - anchor;
        bool stored = (stops[i.X] != int.MaxValue) | (op + 1 + (literals + 240) / 255 + literals > size - 1);
        if (meta[M.Plain] != 0) stored = false;
        blocks[i.X * BlockInts + Coded] = stored ? 0 : op + 1 + MoreBytes(literals) + literals;
        blocks[i.X * BlockInts + LastToken] = op;
        blocks[i.X * BlockInts + LastAnchor] = anchor;
        if (stored) Atomic.Min(ref signals[M.FirstStored], i.X);
    }

    private static int SizeOf(ArrayView<int> meta, int wave, int block)
    {
        int size = meta[M.Length] - wave - (block << meta[M.BlockShift]);
        return size > 1 << meta[M.BlockShift] ? 1 << meta[M.BlockShift] : size;
    }

    /// <summary>One thread: where each block goes.</summary>
    public static void LayoutKernel(Index1D _, ArrayView<int> blocks, ArrayView<int> meta, int wave, int count)
    {
        int position = meta[M.Position];
        int around = (meta[M.Flags] & M.FlagBlockChecksum) != 0 ? 8 : 4;
        for (int b = 0; b < count; b++)
        {
            int bytes = blocks[b * BlockInts + Coded];
            if (bytes == 0) bytes = SizeOf(meta, wave, b);
            blocks[b * BlockInts + Place] = position;
            position += around + bytes;
        }
        meta[M.Position] = position;
    }

    /// <summary>One thread, for a block without a frame: where this wave's part of it goes, and how far it takes the input; all of it with the <paramref name="last"/> wave.</summary>
    public static void LayoutPlainKernel(Index1D _, ArrayView<int> blocks, ArrayView<int> meta, ArrayView<int> signals, int last)
    {
        int position = meta[M.Position], written = blocks[LastAnchor];
        // there is no size in front of it
        blocks[Place] = position - 4;
        meta[M.Position] = position + (last != 0 ? blocks[Coded] : blocks[LastToken]);
        meta[M.Written] = written;
        meta[M.Until] = last != 0 ? meta[M.Length] : written;
        signals[M.WrittenTo] = written;
    }

    /// <summary>A thread for each byte of the last token and the length behind it, for a block without a frame: so many <paramref name="literals"/> follow.</summary>
    public static void EndPlainKernel(Index1D i, ArrayView<int> blocks, ArrayView<byte> output, int literals)
    {
        int value = 255;
        if (i.X == 0) value = (literals < 15 ? literals : 15) << 4;
        else if (i.X == 1 + (literals - 15) / 255) value = (literals - 15) % 255;
        output[blocks[Place] + 4 + blocks[LastToken] + i.X] = (byte)value;
    }

    /// <summary>What a token does not hold of <paramref name="n"/>, from <paramref name="at"/> on.</summary>
    private static void WriteMore(ArrayView<byte> output, int at, int n)
    {
        n -= 15;
        while (n >= 255)
        {
            output[at] = 255;
            at++;
            n -= 255;
        }
        output[at] = (byte)n;
    }

    /// <summary>A thread for each sequence: its token, lengths and offset.</summary>
    public static void TokensKernel(Index1D i, ArrayView<int> sequences, ArrayView<int> firsts, ArrayView<int> blocks, ArrayView<byte> output, ArrayView<int> meta, int wave)
    {
        int at = i.X * SequenceInts;
        int start = sequences[at + StartOf];
        int shift = meta[M.BlockShift];
        int block = (start - wave) >> shift;
        if (blocks[block * BlockInts + Coded] == 0) return;
        int first = firsts[block << (shift - meta[M.SegmentShift])];
        int to = blocks[block * BlockInts + Place] + 4 + sequences[at + BytesBefore] - sequences[first * SequenceInts + BytesBefore];
        int literals = start - AnchorOf(sequences, i.X, wave + (block << shift));
        int code = sequences[at + LengthOf] - M.MinMatch, offset = sequences[at + OffsetOf];
        output[to] = (byte)(((literals < 15 ? literals : 15) << 4) | (code < 15 ? code : 15));
        if (literals >= 15) WriteMore(output, to + 1, literals);
        to += 1 + MoreBytes(literals) + literals;
        output[to] = (byte)offset;
        output[to + 1] = (byte)(offset >> 8);
        if (code >= 15) WriteMore(output, to + 2, code);
    }

    /// <summary>A thread for so many bytes of the wave: the literals among them, or all of them if their block is stored.</summary>
    public static void LiteralsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> sequences, ArrayView<int> firsts, ArrayView<int> blocks, ArrayView<byte> output, ArrayView<int> meta, int wave,
        int segments)
    {
        int p = wave + i.X * Chunk;
        int until = meta[M.Until];
        int to = until - p < Chunk ? until : p + Chunk;
        int shift = meta[M.BlockShift];
        int block = (p - wave) >> shift;
        int blockStart = wave + (block << shift);
        int place = blocks[block * BlockInts + Place] + 4;
        if (blocks[block * BlockInts + Coded] == 0)
        {
            while (p < to)
            {
                output[place + p - blockStart] = data[p];
                p++;
            }
            return;
        }
        int perBlock = shift - meta[M.SegmentShift];
        int behind = (block + 1) << perBlock;
        if (behind > segments) behind = segments;
        int first = firsts[block << perBlock], last = firsts[behind];
        int before = sequences[first * SequenceInts + BytesBefore];
        // the first sequence that ends behind p
        int k = first, high = last;
        while (k < high)
        {
            int middle = (k + high) >> 1;
            if (sequences[middle * SequenceInts + StartOf] + sequences[middle * SequenceInts + LengthOf] > p) high = middle;
            else k = middle + 1;
        }
        while (p < to)
        {
            // the literals up to the next match, or the block's last ones
            int from, stop, target;
            if (k < last)
            {
                from = AnchorOf(sequences, k, blockStart);
                stop = sequences[k * SequenceInts + StartOf];
                target = sequences[k * SequenceInts + BytesBefore] - before;
            }
            else
            {
                from = blocks[block * BlockInts + LastAnchor];
                stop = blockStart + SizeOf(meta, wave, block);
                target = blocks[block * BlockInts + LastToken];
            }
            target += place + 1 + MoreBytes(stop - from) - from;
            int end = stop < to ? stop : to;
            while (p < end)
            {
                output[target + p] = data[p];
                p++;
            }
            if (k < last)
            {
                int next = stop + sequences[k * SequenceInts + LengthOf];
                if (p >= stop) p = next;
                k++;
            }
        }
    }

    /// <summary>A thread for each block: its size in front, and the token of its last literals.</summary>
    public static void HeadersKernel(Index1D i, ArrayView<int> blocks, ArrayView<byte> output, ArrayView<int> meta, int wave)
    {
        int at = blocks[i.X * BlockInts + Place], bytes = blocks[i.X * BlockInts + Coded];
        int size = SizeOf(meta, wave, i.X);
        uint word = bytes == 0 ? (uint)size | 0x80000000u : (uint)bytes;
        output[at] = (byte)word;
        output[at + 1] = (byte)(word >> 8);
        output[at + 2] = (byte)(word >> 16);
        output[at + 3] = (byte)(word >> 24);
        if (bytes != 0)
        {
            int literals = wave + (i.X << meta[M.BlockShift]) + size - blocks[i.X * BlockInts + LastAnchor];
            int token = at + 4 + blocks[i.X * BlockInts + LastToken];
            output[token] = (byte)((literals < 15 ? literals : 15) << 4);
            if (literals >= 15) WriteMore(output, token + 1, literals);
        }
    }

    /// <summary>A thread for each block: the next part of its checksum; the last one writes it behind the block.</summary>
    public static void ChecksumKernel(Index1D i, ArrayView<int> blocks, ArrayView<int> checksums, ArrayView<byte> output, ArrayView<int> meta, int wave, int step)
    {
        int bytes = blocks[i.X * BlockInts + Coded];
        if (bytes == 0) bytes = SizeOf(meta, wave, i.X);
        int from = blocks[i.X * BlockInts + Place] + 4;
        int at = i.X * Xxh32Gpu.StateInts;
        int stripes = bytes / 16, done = step * ChecksumStripes;
        if ((done > 0) & (done >= stripes)) return;
        int n = stripes - done;
        if (n > ChecksumStripes) n = ChecksumStripes;
        if (step == 0) Xxh32Gpu.Begin(checksums, at, 0);
        if (n > 0) Xxh32Gpu.Stripes(checksums, at, output, from + done * 16, n);
        if (done + n == stripes)
        {
            uint c = Xxh32Gpu.Finish(checksums, at, output, from + stripes * 16, bytes - stripes * 16, 0);
            output[from + bytes] = (byte)c;
            output[from + bytes + 1] = (byte)(c >> 8);
            output[from + bytes + 2] = (byte)(c >> 16);
            output[from + bytes + 3] = (byte)(c >> 24);
        }
    }
}

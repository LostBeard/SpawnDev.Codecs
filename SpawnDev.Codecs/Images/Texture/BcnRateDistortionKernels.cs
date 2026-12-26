// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Finished BC1 to BC5 and BC7 blocks made smaller for the general compressor that comes after them (Deflate, LZ4, GDeflate, Zstandard): a block takes over bytes of the blocks
// before it where that costs little quality. This is the rate-distortion pass of bc7enc_rdo (ert.cpp and rdo_bc_encoder.cpp, Richard Geldreich, Jr., MIT or public domain; see
// NOTICE.md), with the same choices to the last bit.
//
// The blocks lie in parts that know nothing of each other; in a part each block needs the final bytes of those before it. All parts go forward together, a block a round:
//   Search   a thread for each part and each block it may look back to: the best run of bytes to take over from there
//   Choose   a thread a part: the best of those; the block is changed
//   Search and Choose once more for a second run beside the first
// The reference remembers the runs it has tried by a hash of 32 bits and passes over those it takes for repeated. A true repetition never wins, as it is further away; but the hash is
// weak, and now and then a new run passes for an old one. Choose looks whether that has happened to the winner. If so the part does the round again without it, so parts may need a few
// rounds more than they have blocks.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.Images.Texture;

internal static class BcnRateDistortionKernels
{
    // ---- settings ----
    internal const int SKind = 0, SBytes = 1, SStride = 2, SWord = 3, SPrevious = 4, SFlags = 5, SInterpolation = 6, SChannel = 7, SWeights = 8;
    /// <summary>Floats as their bits: lambda, what a sum of squares is multiplied by, the square of the greatest rise of a block's error, the scale of a smooth block, 1 less that scale, the deviation from which a block is not smooth, the scale of a block in a large flat area (0: such areas are not looked for).</summary>
    internal const int SLambda = 12, SErrorScale = 13, SMostRise = 14, SSmooth = 15, SFromSmooth = 16, SDeviation = 17, SFlat = 18;
    internal const int SettingInts = 19;

    /// <summary>What the bytes are: a BC7 block, two colours and 16 indices, a channel's two ends and 16 indices, or (BC2) 16 alphas of four bits.</summary>
    internal const int Bc7 = 0, Color = 1, Channel = 2, Alpha4 = 3;

    /// <summary>A second run; runs may move within the block; blocks without any error stay; BC1: blocks of three colours, those with transparent black, colours always four (BC2, BC3), alpha means something; BC4 and BC5: signed.</summary>
    internal const int Two = 1, Moved = 2, KeepExact = 4, ThreeColors = 8, Black = 16, FourColors = 32, HasAlpha = 64, Signed = 128;

    // ---- the table ----
    /// <summary>What each BC7 mode has (see <see cref="ModeWord"/>), its partitions of two (a bit a pixel, then the second part's anchor), of three (two bits a pixel) and the anchors of those.</summary>
    internal const int TModes = 0, TTwo = 8, TThree = TTwo + 64, TAnchors = TThree + 64, TableInts = TAnchors + 64;

    // ---- a part's state ----
    /// <summary>
    /// The block it is at; where a run would go on that the block before ended with; the last run found to pass for a repeated one: its cost and its place in the order; whether the
    /// second search is due, and for it the first run (its first byte | its length &lt;&lt; 8 | its bits &lt;&lt; 16), where it ends if it can go on, and the cost with it; the block as it was.
    /// </summary>
    internal const int PBlock = 0, PNext = 1, PPassedCost = 2, PPassed = 3, PSecond = 4, PFirst = 5, PFirstNext = 6, PCost = 7, POriginal = 8;
    internal const int PartInts = 12;

    /// <summary>What a search thread found: the cost, and the run as length | first byte there &lt;&lt; 8 | first byte here &lt;&lt; 16 (0: none).</summary>
    internal const int FoundInts = 2;
    /// <summary>In place of a run: the block has no error and stays.</summary>
    private const int Exact = -1;

    internal const int ShortestRun = 3, LiteralBits = 13, ContinueBits = 1;

    private static int ModeWord(int parts, int partition, int rotation, int selector, int color, int alpha, int pbits, int shared, int index, int index2)
        => parts | partition << 2 | rotation << 5 | selector << 7 | color << 8 | alpha << 11 | pbits << 15 | shared << 16 | index << 17 | index2 << 20;

    internal static int[] Table()
    {
        var t = new int[TableInts];
        t[0] = ModeWord(3, 4, 0, 0, 4, 0, 1, 0, 3, 0);
        t[1] = ModeWord(2, 6, 0, 0, 6, 0, 0, 1, 3, 0);
        t[2] = ModeWord(3, 6, 0, 0, 5, 0, 0, 0, 2, 0);
        t[3] = ModeWord(2, 6, 0, 0, 7, 0, 1, 0, 2, 0);
        t[4] = ModeWord(1, 0, 2, 1, 5, 6, 0, 0, 2, 3);
        t[5] = ModeWord(1, 0, 2, 0, 7, 8, 0, 0, 2, 2);
        t[6] = ModeWord(1, 0, 0, 0, 7, 7, 1, 0, 4, 0);
        t[7] = ModeWord(2, 6, 0, 0, 5, 5, 1, 0, 2, 0);
        for (int p = 0; p < 64; p++)
        {
            for (int i = 0; i < 16; i++)
            {
                t[TTwo + p] |= Bc7Tables.Partition2[p * 16 + i] << i;
                t[TThree + p] |= Bc7Tables.Partition3[p * 16 + i] << (2 * i);
            }
            t[TTwo + p] |= Bc7Tables.Anchor2[p] << 16;
            t[TAnchors + p] = Bc7Tables.Anchor3Second[p] | Bc7Tables.Anchor3Third[p] << 8;
        }
        return t;
    }

    // ------------------------------------------------------------------
    // Large flat areas
    // ------------------------------------------------------------------

    /// <summary>From here on (16 times the sum of squares less the square of the sum of a channel's 16 values) a block is no longer flat: its deviation is about 2.9.</summary>
    internal const int NotFlat = 2149;
    /// <summary>Sums of 16 luma values: darker (13) and brighter (222) blocks do not count as flat.</summary>
    private const int Dark = 13 * 16, Bright = 222 * 16;
    /// <summary>An area of fewer blocks does not count; so many steps from a block reach all of one.</summary>
    private const int FewBlocks = 64;
    internal const int LabelSteps = FewBlocks - 2;

    /// <summary>A block (one thread): 1 if it is not flat, or very dark or bright.</summary>
    internal static void FlatKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> busy, int width, int height)
    {
        int x0 = index % ((width + 3) >> 2) * 4, y0 = index / ((width + 3) >> 2) * 4, luma = 0, most = 0;
        int r = 0, g = 0, b = 0, rr = 0, gg = 0, bb = 0;
        for (int k = 0; k < 16; k++)
        {
            uint p = Pixel(rgba, x0 + (k & 3), y0 + (k >> 2), width, height);
            int pr = (int)(p & 255), pg = (int)(p >> 8 & 255), pb = (int)(p >> 16 & 255);
            r += pr;
            g += pg;
            b += pb;
            rr += pr * pr;
            gg += pg * pg;
            bb += pb * pb;
            luma += (13938 * pr + 46869 * pg + 4729 * pb + 32768) >> 16;
        }
        most = IntrinsicMath.Max(16 * rr - r * r, IntrinsicMath.Max(16 * gg - g * g, 16 * bb - b * b));
        busy[index] = (most >= NotFlat) | (luma < Dark) | (luma >= Bright) ? 1 : 0;
    }

    /// <summary>A block: with <paramref name="least"/> or more of the nine blocks around it (itself included) at 1 it becomes 1, too. (The edge's blocks count as their own neighbours outside.)</summary>
    internal static void SpreadKernel(Index1D index, ArrayView<int> busy, ArrayView<int> next, int across, int down, int least)
    {
        int x = index % across, y = index / across, count = 0;
        for (int k = 0; k < 9; k++)
        {
            int nx = IntrinsicMath.Clamp(x + k % 3 - 1, 0, across - 1), ny = IntrinsicMath.Clamp(y + k / 3 - 1, 0, down - 1);
            count += busy[ny * across + nx];
        }
        // the first pass (least 1) forgets what a block was, but it is among its own nine
        next[index] = (busy[index] != 0) | (count >= least) ? 1 : 0;
    }

    /// <summary>A block: its number in the first step (-1 if it is not flat), then the least of its own and its four neighbours'.</summary>
    internal static void LabelKernel(Index1D index, ArrayView<int> from, ArrayView<int> to, int across, int down, int first)
    {
        int label;
        if (first != 0) label = from[index] != 0 ? -1 : (int)index;
        else
        {
            int x = index % across, y = index / across;
            label = from[index];
            uint least = (uint)label;           // -1 is above all others
            if (x > 0) least = IntrinsicMath.Min(least, (uint)from[index - 1]);
            if (x < across - 1) least = IntrinsicMath.Min(least, (uint)from[index + 1]);
            if (y > 0) least = IntrinsicMath.Min(least, (uint)from[index - across]);
            if (y < down - 1) least = IntrinsicMath.Min(least, (uint)from[index + across]);
            label = label < 0 ? -1 : (int)least;
        }
        to[index] = label;
    }

    /// <summary>
    /// A block whose own number has stayed its label: whether its area is too small, 1 or 0. After the steps an area of fewer blocks has one label; a larger one may have several, which
    /// then touch. The blocks with this label lie below it or beside it, at most <see cref="LabelSteps"/> away, and there is no row without one before the last.
    /// </summary>
    internal static void SmallKernel(Index1D index, ArrayView<int> labels, ArrayView<int> small, int across, int down)
    {
        int own = index, x0 = own % across, y = own / across, count = 0, inRow = labels[own] == own ? 1 : 0;
        bool large = inRow == 0;
        int left = IntrinsicMath.Max(x0 - LabelSteps, 0), right = IntrinsicMath.Min(x0 + LabelSteps, across - 1);
        for (; (y < down) & !large & (inRow != 0); y++)
        {
            inRow = 0;
            for (int x = left; x <= right; x++)
            {
                int at = y * across + x;
                if (labels[at] == own)
                {
                    inRow++;
                    int a = x > 0 ? labels[at - 1] : -1, b = x < across - 1 ? labels[at + 1] : -1, c = y > 0 ? labels[at - across] : -1, d = y < down - 1 ? labels[at + across] : -1;
                    large |= ((a >= 0) & (a != own)) | ((b >= 0) & (b != own)) | ((c >= 0) & (c != own)) | ((d >= 0) & (d != own));
                }
            }
            count += inRow;
            large |= count >= FewBlocks;
        }
        small[index] = large ? 0 : 1;
    }

    /// <summary>A block: what its error is multiplied by, as a float's bits. Errors in smooth blocks are seen more easily, and most of all in large flat areas.</summary>
    internal static void ScaleKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> labels, ArrayView<int> small, ArrayView<int> scales, ArrayView<int> settings, int width, int height)
    {
        int x0 = index % ((width + 3) >> 2) * 4, y0 = index / ((width + 3) >> 2) * 4, kind = settings[SKind], channel = settings[SChannel];
        uint zero = (uint)(width >> 31);
        int most = 0;
        // BC7: four channels, colours: three, else its own
        int channels = kind == Bc7 ? 4 : (kind == Color ? 3 : 1);
        for (int c = 0; c < channels; c++)
        {
            int shift = (channels == 1 ? channel : c) * 8, sum = 0, squares = 0;
            for (int k = 0; k < 16; k++)
            {
                int v = One(Pixel(rgba, x0 + (k & 3), y0 + (k >> 2), width, height) >> shift, (settings[SFlags] & Signed) != 0);
                sum += v;
                squares += v * v;
            }
            most = IntrinsicMath.Max(most, 16 * squares - sum * sum);
        }
        float smooth = Interop.IntAsFloat((uint)settings[SSmooth]), scale = smooth;
        if (most > 0)
        {
            float part = ExactFloat.Div(ExactFloat.Sqrt(most) * 0.0625f, Interop.IntAsFloat((uint)settings[SDeviation]));
            part = part > 1f ? 1f : part;
            part = ExactFloat.Mul(part, part, zero);
            scale = ExactFloat.Add(smooth, ExactFloat.Mul(Interop.IntAsFloat((uint)settings[SFromSmooth]), part, zero), zero);
        }
        int flat = settings[SFlat];
        if (flat != 0)
        {
            int label = labels[index];
            if (label >= 0)
            {
                if (small[label] == 0) scale = Interop.IntAsFloat((uint)flat);
            }
        }
        scales[index] = (int)Interop.FloatAsInt(scale);
    }

    /// <summary>The lowest byte's value.</summary>
    private static int One(uint v, bool signed) => signed ? (int)(v << 24) >> 24 : (int)(v & 255);

    /// <summary>A pixel as R | G &lt;&lt; 8 | B &lt;&lt; 16 | A &lt;&lt; 24; beyond the right and the lower edge the edge's pixels go on.</summary>
    private static uint Pixel(ArrayView<byte> rgba, int x, int y, int width, int height)
    {
        int at = (IntrinsicMath.Min(y, height - 1) * width + IntrinsicMath.Min(x, width - 1)) * 4;
        return rgba[at] | (uint)rgba[at + 1] << 8 | (uint)rgba[at + 2] << 16 | (uint)rgba[at + 3] << 24;
    }

    // ------------------------------------------------------------------
    // The blocks as words
    // ------------------------------------------------------------------

    /// <summary>A word of the blocks from their bytes.</summary>
    internal static void LoadKernel(Index1D index, ArrayView<byte> blocks, ArrayView<int> words)
    {
        int at = index * 4;
        words[index] = (int)(blocks[at] | (uint)blocks[at + 1] << 8 | (uint)blocks[at + 2] << 16 | (uint)blocks[at + 3] << 24);
    }

    /// <summary>A word's bytes.</summary>
    internal static void StoreKernel(Index1D index, ArrayView<int> words, [ExclusiveWordWrites] ArrayView<byte> blocks)
    {
        int at = index * 4, word = words[index];
        blocks[at] = (byte)word;
        blocks[at + 1] = (byte)(word >> 8);
        blocks[at + 2] = (byte)(word >> 16);
        blocks[at + 3] = (byte)(word >> 24);
    }

    /// <summary>The parts before their first block.</summary>
    internal static void BeginKernel(Index1D index, ArrayView<int> parts) => parts[index] = (index % PartInts == PNext) | (index % PartInts == PPassed) ? -1 : 0;

    // ------------------------------------------------------------------
    // Runs of bytes
    // ------------------------------------------------------------------

    /// <summary>Four bytes of a block of 16 from byte <paramref name="at"/> on (-16 to 16); bytes outside it are 0.</summary>
    private static uint BytesAt(uint w0, uint w1, uint w2, uint w3, int at)
    {
        int word = at >> 2, shift = (at & 3) * 8;
        uint low = word == 0 ? w0 : (word == 1 ? w1 : (word == 2 ? w2 : (word == 3 ? w3 : 0u)));
        uint high = word == -1 ? w0 : (word == 0 ? w1 : (word == 1 ? w2 : (word == 2 ? w3 : 0u)));
        return shift == 0 ? low : low >> shift | high << (32 - shift);
    }

    /// <summary>All bits of the bytes whose bits are set in <paramref name="bytes"/> (4 bits).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Mask(uint bytes) => ((bytes & 15) * 0x00204081u & 0x01010101u) * 255u;

    /// <summary>What a run costs by the reference's estimate, in bits: its length, and its distance as Deflate and LZMA store it.</summary>
    private static int RunBits(int distance, int length)
    {
        int bits = length >= 12 ? 9 : (length >= 8 ? 8 : (length >= 6 ? 7 : 6)), extra = 0;
        for (int d = distance >> 2; d != 0; d >>= 1) extra++;
        return bits + 5 + extra;
    }

    /// <summary>The reference's hash of <paramref name="length"/> bytes from byte <paramref name="from"/> on, for a run to byte <paramref name="to"/>.</summary>
    private static uint Hash(uint w0, uint w1, uint w2, uint w3, int from, int to, int length)
    {
        uint h = (uint)(length + (to << 16));
        int whole = length >> 2, left = length & 3;
        for (int k = 0; k < whole; k++)
        {
            uint v = BytesAt(w0, w1, w2, w3, from + 4 * k);
            h += v & 0xFFFF;
            h = h << 16 ^ (v >> 16) << 11 ^ h;
            h += h >> 11;
        }
        if (left != 0)
        {
            uint v = BytesAt(w0, w1, w2, w3, from + 4 * whole);
            if (left == 1)
            {
                h += (uint)((int)(v << 24) >> 24);
                h ^= h << 10;
                h += h >> 1;
            }
            else if (left == 2)
            {
                h += v & 0xFFFF;
                h ^= h << 11;
                h += h >> 17;
            }
            else
            {
                h += v & 0xFFFF;
                h ^= h << 16;
                h ^= (uint)((int)(v << 8) >> 24) << 18;
                h += h >> 11;
            }
        }
        h ^= h << 3;
        h += h >> 5;
        h ^= h << 4;
        h += h >> 17;
        h ^= h << 25;
        h += h >> 6;
        return h;
    }

    // ------------------------------------------------------------------
    // What a block's error is
    // ------------------------------------------------------------------

    private static int Square(int v) => v * v;

    /// <summary>The weighted squares of two colours' differences in R, G and B.</summary>
    private static uint ColorError(uint a, uint b, int weightR, int weightG, int weightB)
        => (uint)(weightR * Square((int)(a & 255) - (int)(b & 255)) + weightG * Square((int)(a >> 8 & 255) - (int)(b >> 8 & 255)) + weightB * Square((int)(a >> 16 & 255) - (int)(b >> 16 & 255)));

    /// <summary><paramref name="count"/> (0 to 8) bits of a block from bit <paramref name="bit"/> on.</summary>
    private static int Bits(uint w0, uint w1, uint w2, uint w3, int bit, int count)
    {
        int word = bit >> 5, shift = bit & 31;
        uint low = word == 0 ? w0 : (word == 1 ? w1 : (word == 2 ? w2 : w3)), high = word == 0 ? w1 : (word == 1 ? w2 : (word == 2 ? w3 : 0u));
        uint v = low >> shift;
        if (shift + count > 32) v |= high << (32 - shift);
        return (int)(v & ((1u << count) - 1));
    }

    /// <summary>The weight of an index of 2, 3 or 4 bits: 64 i / (2^bits - 1) to the nearest.</summary>
    private static int Weight(int index, int bits) => (index * (bits == 2 ? 21845 : (bits == 3 ? 9362 : 4369)) + 512) >> 10;

    /// <summary>The error of a BC7 block, or any value above <paramref name="most"/> if it is greater than that. uint.MaxValue: no such mode.</summary>
    private static uint Bc7Error(uint w0, uint w1, uint w2, uint w3, ArrayView<uint> pixels, ArrayView<uint> ends, ArrayView<int> settings, ArrayView<int> table, uint most)
    {
        uint low = w0 & 255;
        int mode = 0;
        if ((low & 15) == 0) { mode = 4; low >>= 4; }
        if ((low & 3) == 0) { mode += 2; low >>= 2; }
        if ((low & 1) == 0) mode++;
        uint error = uint.MaxValue;
        if ((w0 & 255) != 0)
        {
            int has = table[TModes + mode], parts = has & 3, partBits = has >> 2 & 7, turnBits = has >> 5 & 3, selectorBits = has >> 7 & 1, color = has >> 8 & 7, alpha = has >> 11 & 15;
            int each = has >> 15 & 1, shared = has >> 16 & 1, indexBits = has >> 17 & 7, ownBits = has >> 20 & 3;
            int bit = mode + 1, partition = Bits(w0, w1, w2, w3, bit, partBits);
            bit += partBits;
            int turn = Bits(w0, w1, w2, w3, bit, turnBits);
            bit += turnBits;
            int selector = Bits(w0, w1, w2, w3, bit, selectorBits);
            bit += selectorBits;
            int count = 2 * parts, alphas = bit + 3 * count * color, lasts = alphas + count * alpha;
            for (int e = 0; e < count; e++)
            {
                int last = Bits(w0, w1, w2, w3, lasts + (each != 0 ? e : e >> 1), each | shared), more = each | shared;
                uint packed = 0;
                for (int c = 0; c < 4; c++)
                {
                    int bits = c == 3 ? alpha : color, v = Bits(w0, w1, w2, w3, c == 3 ? alphas + e * alpha : bit + (c * count + e) * color, bits);
                    if (bits == 0) v = 255;
                    else
                    {
                        // (the bits, the last one that ends share, and the first ones again up to 8)
                        bits += more;
                        v = more != 0 ? v << 1 | last : v;
                        v = v << (8 - bits);
                        v |= v >> bits;
                    }
                    packed |= (uint)v << (8 * c);
                }
                ends[e] = packed;
            }
            int at = lasts + (each != 0 ? count : (shared != 0 ? parts : 0)), own = at + 16 * indexBits - 1;
            uint two = (uint)table[TTwo + partition], three = (uint)table[TThree + partition];
            int anchors = table[TAnchors + partition];
            int anchor1 = parts == 2 ? (int)(two >> 16) : (parts == 3 ? anchors & 255 : 16), anchor2 = parts == 3 ? anchors >> 8 : 16;
            int weightR = settings[SWeights], weightG = settings[SWeights + 1], weightB = settings[SWeights + 2], weightA = settings[SWeights + 3];
            error = 0;
            for (int k = 0; (k < 16) & (error <= most); k++)
            {
                int part = parts == 1 ? 0 : (parts == 2 ? (int)(two >> k & 1) : (int)(three >> (2 * k) & 3));
                int bits = indexBits - ((k == 0) | (k == anchor1) | (k == anchor2) ? 1 : 0);
                int w = Weight(Bits(w0, w1, w2, w3, at, bits), indexBits), wa = w;
                at += bits;
                if (ownBits != 0)
                {
                    bits = ownBits - (k == 0 ? 1 : 0);
                    int second = Weight(Bits(w0, w1, w2, w3, own, bits), ownBits);
                    own += bits;
                    if (selector != 0) w = second;
                    else wa = second;
                }
                uint low4 = ends[2 * part], high4 = ends[2 * part + 1];
                uint rb = ((low4 & 0xFF00FF) * (uint)(64 - w) + (high4 & 0xFF00FF) * (uint)w + 0x200020) >> 6 & 0xFF00FF;
                int g = ((int)(low4 >> 8 & 255) * (64 - w) + (int)(high4 >> 8 & 255) * w + 32) >> 6, a = ((int)(low4 >> 24) * (64 - wa) + (int)(high4 >> 24) * wa + 32) >> 6;
                int r = (int)(rb & 255), b = (int)(rb >> 16), kept = a;
                if (turn == 1) { a = r; r = kept; }
                else if (turn == 2) { a = g; g = kept; }
                else if (turn == 3) { a = b; b = kept; }
                uint p = pixels[k];
                error += (uint)(weightR * Square((int)(p & 255) - r) + weightG * Square((int)(p >> 8 & 255) - g) + weightB * Square((int)(p >> 16 & 255) - b) + weightA * Square((int)(p >> 24) - a));
            }
        }
        return error;
    }

    /// <summary>A bit pair of each pixel (01) that is transparent in a BC1 block.</summary>
    private static uint Clear(uint colors, uint indices) => (colors & 0xFFFF) <= colors >> 16 ? indices & indices >> 1 & 0x55555555u : 0u;

    /// <summary>One channel of the colour a third of the way from <paramref name="a"/> to <paramref name="b"/>, or half way.</summary>
    private static int Between(int a, int b, int bits, bool half, int interpolation)
    {
        int shift = 8 - bits, back = 2 * bits - 8, a8 = a << shift | a >> back, b8 = b << shift | b >> back, value;
        if (interpolation == (int)BcnInterpolation.Nvidia)
        {
            int more = b8 - a8;
            if (bits == 5) value = half ? (a + b) * 33 / 8 : (2 * a + b) * 22 / 8;
            else value = (256 * a8 + more / 4 + 128 + more * (half ? 128 : 80)) / 256;
        }
        else if (interpolation == (int)BcnInterpolation.Amd) value = half ? (a8 + b8 + 1) >> 1 : (a8 * 43 + b8 * 21 + 32) >> 6;
        else value = half ? (a8 + b8) / 2 : (2 * a8 + b8 + (interpolation == (int)BcnInterpolation.Rounded ? 1 : 0)) / 3;
        return value;
    }

    private static uint BetweenColor(uint a, uint b, bool half, int interpolation)
        => (uint)Between((int)(a >> 11 & 31), (int)(b >> 11 & 31), 5, half, interpolation) | (uint)Between((int)(a >> 5 & 63), (int)(b >> 5 & 63), 6, half, interpolation) << 8
            | (uint)Between((int)(a & 31), (int)(b & 31), 5, half, interpolation) << 16;

    private static uint Expand(uint c) => (c >> 11 & 31) << 3 | c >> 13 & 7 | ((c >> 5 & 63) << 2 | c >> 9 & 3) << 8 | ((c & 31) << 3 | c >> 2 & 7) << 16;

    /// <summary>The error of eight bytes, or any value above <paramref name="most"/> if it is greater than that. uint.MaxValue: not allowed, unless they are the block's <paramref name="own"/>.</summary>
    private static uint HalfError(uint w0, uint w1, ArrayView<uint> pixels, ArrayView<int> settings, uint clear, bool own, uint most)
    {
        int kind = settings[SKind], flags = settings[SFlags], weightR = settings[SWeights], weightG = settings[SWeights + 1], weightB = settings[SWeights + 2], interpolation = settings[SInterpolation];
        uint a = w0 & 0xFFFF, b = w0 >> 16, c0 = 0, c1 = 0, c2 = 0, c3 = 0, holes = 0, error = 0;
        bool signed = (flags & Signed) != 0;
        int e0 = One(w0, signed), e1 = One(w0 >> 8, signed), parts = e0 > e1 ? 7 : 5, least = signed ? -127 : 0, half = signed ? parts >> 1 : 0;
        // -128 means -127; the ends are compared as they are stored
        e0 = IntrinsicMath.Max(e0, least);
        e1 = IntrinsicMath.Max(e1, least);
        if (kind == Color)
        {
            bool three = (a <= b) & ((flags & FourColors) == 0);
            holes = three ? w1 & w1 >> 1 & 0x55555555u : 0u;
            bool refused = ((a <= b) & ((flags & ThreeColors) == 0)) | ((holes != 0) & ((flags & Black) == 0)) | (((flags & HasAlpha) != 0) & (holes != clear));
            if (refused & !own) error = uint.MaxValue;
            c0 = Expand(a);
            c1 = Expand(b);
            c2 = BetweenColor(a, b, three, interpolation);
            if (!three) c3 = BetweenColor(b, a, false, interpolation);
        }
        for (int k = 0; (k < 16) & (error <= most) & (error != uint.MaxValue); k++)
        {
            uint p = pixels[k];
            if (kind == Color)
            {
                int i = (int)(w1 >> (2 * k) & 3);
                // where the alpha means something a transparent pixel has no colour
                if (((flags & HasAlpha) == 0) | ((holes >> (2 * k) & 1) == 0)) error += ColorError(p, i == 0 ? c0 : (i == 1 ? c1 : (i == 2 ? c2 : c3)), weightR, weightG, weightB);
            }
            else
            {
                int value;
                if (kind == Alpha4) value = (int)((k < 8 ? w0 : w1) >> (4 * (k & 7)) & 15) * 17;
                else
                {
                    int bit = 16 + 3 * k;
                    int i = (int)((bit >= 32 ? w1 >> (bit - 32) : (bit > 29 ? w0 >> bit | w1 << (32 - bit) : w0 >> bit)) & 7);
                    if (i == 0) value = e0;
                    else if (i == 1) value = e1;
                    else if ((parts == 5) & (i >= 6)) value = i == 6 ? least : least + (signed ? 254 : 255);
                    else
                    {
                        // (signed values go to the nearest, the others are cut)
                        int sum = (parts + 1 - i) * e0 + (i - 1) * e1;
                        value = (sum + (sum < 0 ? -half : half)) / parts;
                    }
                }
                error += (uint)(weightR * Square((int)p - value));
            }
        }
        return error;
    }

    /// <summary>A block's mean squared error from the sum of its weighted squares.</summary>
    private static float MeanOf(uint error, float scale, uint zero) => ExactFloat.Mul(error < 1 << 24 ? (float)error : ExactFloat.FromLong(error), scale, zero);

    // ------------------------------------------------------------------
    // The search
    // ------------------------------------------------------------------

    internal static void SearchBc7Kernel(Index1D index, ArrayView<int> words, ArrayView<byte> rgba, ArrayView<int> scales, ArrayView<int> parts, ArrayView<int> found, ArrayView<int> settings, ArrayView<int> table, int firstPart, int partBlocks, int second, int width, int height)
        => Search(index, words, rgba, scales, parts, found, settings, table, firstPart, partBlocks, second, width, height, true);

    internal static void SearchHalfKernel(Index1D index, ArrayView<int> words, ArrayView<byte> rgba, ArrayView<int> scales, ArrayView<int> parts, ArrayView<int> found, ArrayView<int> settings, ArrayView<int> table, int firstPart, int partBlocks, int second, int width, int height)
        => Search(index, words, rgba, scales, parts, found, settings, table, firstPart, partBlocks, second, width, height, false);

    /// <summary>A part and a block before the one it is at: the best run of bytes to take over from there, if one is better than none.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Search(int index, ArrayView<int> words, ArrayView<byte> rgba, ArrayView<int> scales, ArrayView<int> parts, ArrayView<int> found, ArrayView<int> settings, ArrayView<int> table, int firstPart, int partBlocks, int second, int width, int height, bool bc7)
    {
        var pixels = LocalMemory.Allocate<uint>(16);
        var ends = LocalMemory.Allocate<uint>(6);
        int previous = settings[SPrevious], back = index % previous + 1, part = firstPart + index / previous, state = part * PartInts, block = parts[state + PBlock];
        int across = (width + 3) >> 2, all = across * ((height + 3) >> 2), start = part * partBlocks, count = IntrinsicMath.Min(partBlocks, all - start);
        int size = settings[SBytes], stride = settings[SStride], flags = settings[SFlags];
        uint zero = (uint)(width >> 31);
        float best = 0;
        int run = 0;
        if ((block < count) & (back <= block) & ((second != 0) == (parts[state + PSecond] != 0)))
        {
            int here = start + block, x0 = here % across * 4, y0 = here / across * 4, shift = settings[SKind] >= Channel ? settings[SChannel] * 8 : 0;
            for (int k = 0; k < 16; k++)
            {
                uint p = Pixel(rgba, x0 + (k & 3), y0 + (k >> 2), width, height);
                pixels[k] = settings[SKind] >= Channel ? (uint)One(p >> shift, (flags & Signed) != 0) : p;
            }
            int at = here * (stride >> 2) + settings[SWord], there = at - back * (stride >> 2);
            uint w0 = (uint)words[at], w1 = (uint)words[at + 1], w2 = 0, w3 = 0, p0 = (uint)words[there], p1 = (uint)words[there + 1], p2 = 0, p3 = 0;
            uint o0 = (uint)parts[state + POriginal], o1 = (uint)parts[state + POriginal + 1], o2 = 0, o3 = 0;
            if (bc7)
            {
                w2 = (uint)words[at + 2];
                w3 = (uint)words[at + 3];
                p2 = (uint)words[there + 2];
                p3 = (uint)words[there + 3];
                o2 = (uint)parts[state + POriginal + 2];
                o3 = (uint)parts[state + POriginal + 3];
            }
            float scale = Interop.IntAsFloat((uint)scales[here]), lambda = Interop.IntAsFloat((uint)settings[SLambda]), errorScale = Interop.IntAsFloat((uint)settings[SErrorScale]);
            float passedCost = Interop.IntAsFloat((uint)parts[state + PPassedCost]), limit = 0;
            int passed = parts[state + PPassed], next = parts[state + PNext], first = parts[state + PFirst];
            int firstAt = first & 255, firstLength = first >> 8 & 255, firstBits = first >> 16;
            uint clear = (flags & HasAlpha) != 0 ? Clear(w0, w1) : 0u;
            // in the reference's order: the first search from the longest run to the shortest, the second one the other way; before them the block as it came
            bool own = true, going = true;
            int length = second != 0 ? ShortestRun : size, from = 0, to = 0, longest = second != 0 ? size - firstLength : size;
            while (going)
            {
                int distance = back * stride + to - from, bits;
                bool wanted = true;
                if (own) bits = size * LiteralBits;
                else if (second != 0)
                {
                    bits = (size - length - firstLength) * LiteralBits + RunBits(distance, length) + firstBits;
                    wanted = (to + length <= firstAt) | (to >= firstAt + firstLength);
                }
                else bits = (size - length) * LiteralBits + (((block - back) * stride + from == next) & (to == 0) ? ContinueBits : RunBits(distance, length));
                float cost = ExactFloat.Mul(bits, lambda, zero);
                uint most = uint.MaxValue - 1;
                if (!own)
                {
                    wanted &= cost < best;
                    // an error above this cannot win; it need not be exact, only not too small
                    float room = (best - cost) / (scale * errorScale + 1e-20f) * 1.001f + 1f, risen = limit / errorScale * 1.001f + 1f;
                    room = room < risen ? room : risen;
                    if (room < 4e9f) most = (uint)room;
                }
                if (wanted)
                {
                    uint t0 = w0, t1 = w1, t2 = w2, t3 = w3;
                    if (own & (second != 0))
                    {
                        t0 = o0;
                        t1 = o1;
                        t2 = o2;
                        t3 = o3;
                    }
                    if (!own)
                    {
                        uint bytes = ((1u << length) - 1) << to;
                        int move = from - to;
                        uint mask = Mask(bytes);
                        t0 = t0 & ~mask | BytesAt(p0, p1, p2, p3, move) & mask;
                        mask = Mask(bytes >> 4);
                        t1 = t1 & ~mask | BytesAt(p0, p1, p2, p3, 4 + move) & mask;
                        if (bc7)
                        {
                            mask = Mask(bytes >> 8);
                            t2 = t2 & ~mask | BytesAt(p0, p1, p2, p3, 8 + move) & mask;
                            mask = Mask(bytes >> 12);
                            t3 = t3 & ~mask | BytesAt(p0, p1, p2, p3, 12 + move) & mask;
                        }
                    }
                    uint error = bc7 ? Bc7Error(t0, t1, t2, t3, pixels, ends, settings, table, most) : HalfError(t0, t1, pixels, settings, clear, own, most);
                    if (error <= most)
                    {
                        float mean = MeanOf(error, errorScale, zero);
                        cost = ExactFloat.Add(ExactFloat.Mul(mean, scale, zero), cost, zero);
                        if (own)
                        {
                            limit = ExactFloat.Mul(Interop.IntAsFloat((uint)settings[SMostRise]), mean > 1f ? mean : 1f, zero);
                            best = second != 0 ? Interop.IntAsFloat((uint)parts[state + PCost]) : cost;
                            if (((flags & KeepExact) != 0) & (error == 0))
                            {
                                going = false;
                                run = Exact;
                            }
                        }
                        else if ((mean < limit) & (cost < best))
                        {
                            int place = back << 12 | (size - length) << 8 | from << 4 | to;
                            if ((passed < 0) | (cost > passedCost) | ((cost == passedCost) & (place > passed)) | (second != 0))
                            {
                                best = cost;
                                run = length | from << 8 | to << 16;
                            }
                        }
                    }
                }
                if (own)
                {
                    own = false;
                    going &= length <= longest;
                }
                else
                {
                    // the next run
                    to++;
                    if (((flags & Moved) == 0) | (second != 0) | (to > size - length))
                    {
                        from++;
                        to = ((flags & Moved) == 0) | (second != 0) ? from : 0;
                        if (from > size - length)
                        {
                            length += second != 0 ? 1 : -1;
                            from = 0;
                            to = 0;
                            going = (length >= ShortestRun) & (length <= longest);
                        }
                    }
                }
            }
        }
        found[index * FoundInts] = (int)Interop.FloatAsInt(best);
        found[index * FoundInts + 1] = run;
    }

    // ------------------------------------------------------------------
    // The choice
    // ------------------------------------------------------------------

    internal static void ChooseBc7Kernel(Index1D index, ArrayView<int> words, ArrayView<int> parts, ArrayView<int> found, ArrayView<int> settings, int firstPart, int partBlocks, int all, int second)
        => Choose(index, words, parts, found, settings, firstPart, partBlocks, all, second, true);

    internal static void ChooseHalfKernel(Index1D index, ArrayView<int> words, ArrayView<int> parts, ArrayView<int> found, ArrayView<int> settings, int firstPart, int partBlocks, int all, int second)
        => Choose(index, words, parts, found, settings, firstPart, partBlocks, all, second, false);

    /// <summary>A part: the best run of all blocks before the one it is at, taken over; then on to the next block, or first to the search for a second run.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Choose(int index, ArrayView<int> words, ArrayView<int> parts, ArrayView<int> found, ArrayView<int> settings, int firstPart, int partBlocks, int all, int second, bool bc7)
    {
        int part = firstPart + index, state = part * PartInts, block = parts[state + PBlock], start = part * partBlocks, count = IntrinsicMath.Min(partBlocks, all - start);
        if ((block < count) & ((second != 0) == (parts[state + PSecond] != 0)))
        {
            int previous = settings[SPrevious], size = settings[SBytes], stride = settings[SStride], flags = settings[SFlags];
            int blocks = IntrinsicMath.Min(previous, block), run = 0, back = 0;
            float best = 0;
            bool exact = false;
            for (int b = 0; b < blocks; b++)
            {
                int f = (index * previous + b) * FoundInts, r = found[f + 1];
                float cost = Interop.IntAsFloat((uint)found[f]);
                exact |= r == Exact;
                if (r > 0)
                {
                    if ((run == 0) | (cost < best))
                    {
                        best = cost;
                        run = r;
                        back = b + 1;
                    }
                }
            }
            int step = stride >> 2, at = (start + block) * step + settings[SWord], there = at - back * step;
            uint w0 = (uint)words[at], w1 = (uint)words[at + 1], w2 = 0, w3 = 0;
            if (bc7)
            {
                w2 = (uint)words[at + 2];
                w3 = (uint)words[at + 3];
            }
            int length = run & 255, from = run >> 8 & 255, to = run >> 16, next = parts[state + PNext];
            // where the run goes on, if it reaches the end of the block
            int source = (block - back) * stride + from, goesOn = to + length == stride ? source + length : -1;
            int runBits = RunBits(back * stride + to - from, length);
            bool passed = false, more = false;
            uint o0 = w0, o1 = w1, o2 = w2, o3 = w3;
            if (run != 0)
            {
                if (second == 0)
                {
                    if ((source == next) & (to == 0)) runBits = ContinueBits;
                    else passed = Repeated(words, at, step, block, back, length, from, to, size, (flags & Moved) != 0, bc7);
                }
                if (!passed)
                {
                    uint p0 = (uint)words[there], p1 = (uint)words[there + 1], p2 = 0, p3 = 0, bytes = ((1u << length) - 1) << to, mask = Mask(bytes);
                    if (bc7)
                    {
                        p2 = (uint)words[there + 2];
                        p3 = (uint)words[there + 3];
                    }
                    int move = from - to;
                    w0 = w0 & ~mask | BytesAt(p0, p1, p2, p3, move) & mask;
                    mask = Mask(bytes >> 4);
                    w1 = w1 & ~mask | BytesAt(p0, p1, p2, p3, 4 + move) & mask;
                    if (bc7)
                    {
                        mask = Mask(bytes >> 8);
                        w2 = w2 & ~mask | BytesAt(p0, p1, p2, p3, 8 + move) & mask;
                        mask = Mask(bytes >> 12);
                        w3 = w3 & ~mask | BytesAt(p0, p1, p2, p3, 12 + move) & mask;
                    }
                    more = (second == 0) & ((flags & Two) != 0) & (length <= size - ShortestRun);
                }
            }
            // after a second run the one that comes later in the block decides whether the next block can go on with it
            int first = parts[state + PFirst];
            if ((second != 0) & ((run == 0) | ((first & 255) > to))) goesOn = parts[state + PFirstNext];
            words[at] = (int)w0;
            words[at + 1] = (int)w1;
            if (bc7)
            {
                words[at + 2] = (int)w2;
                words[at + 3] = (int)w3;
            }
            bool done = !passed & !more;
            parts[state + PBlock] = done ? block + 1 : block;
            parts[state + PNext] = done & !exact ? ((run != 0) | (second != 0) ? goesOn : -1) : next;
            parts[state + PPassedCost] = passed ? (int)Interop.FloatAsInt(best) : 0;
            parts[state + PPassed] = passed ? back << 12 | (size - length) << 8 | from << 4 | to : -1;
            parts[state + PSecond] = more ? 1 : 0;
            parts[state + PFirst] = to | length << 8 | runBits << 16;
            parts[state + PFirstNext] = goesOn;
            parts[state + PCost] = (int)Interop.FloatAsInt(best);
            parts[state + POriginal] = (int)o0;
            parts[state + POriginal + 1] = (int)o1;
            parts[state + POriginal + 2] = (int)o2;
            parts[state + POriginal + 3] = (int)o3;
        }
    }

    /// <summary>
    /// Whether the reference takes a run for one that it has tried for this block already. It keeps the hashes in 8192 places by their low 13 bits, where a later run replaces an earlier
    /// one: what counts is the last run before this one that has its place there.
    /// </summary>
    private static bool Repeated(ArrayView<int> words, int at, int step, int block, int back, int length, int from, int to, int size, bool moved, bool bc7)
    {
        uint wanted = 0, last = 0;
        // (the places are cleared every 256 blocks, to what the first of them takes for a hash of its own)
        bool any = (block & 255) == 0;
        // the run itself first, for its hash; then all those before it
        for (int b = back, turn = 0; turn <= back; turn++, b = turn)
        {
            int there = at - b * step, n = turn == 0 ? length : size;
            uint p0 = (uint)words[there], p1 = (uint)words[there + 1], p2 = 0, p3 = 0;
            if (bc7)
            {
                p2 = (uint)words[there + 2];
                p3 = (uint)words[there + 3];
            }
            int f = turn == 0 ? from : 0, t = turn == 0 ? to : 0;
            bool going = true;
            while (going)
            {
                bool itself = (b == back) & (n == length) & (f == from) & (t == to);
                going = (turn == 0) | !itself;
                if (going)
                {
                    uint hash = Hash(p0, p1, p2, p3, f, t, n);
                    if (turn == 0)
                    {
                        wanted = hash;
                        going = false;
                    }
                    else if (((hash ^ wanted) & 8191) == 0)
                    {
                        last = hash;
                        any = true;
                    }
                }
                t++;
                if (!moved | (t > size - n))
                {
                    f++;
                    t = moved ? 0 : f;
                    if (f > size - n)
                    {
                        n--;
                        f = 0;
                        t = 0;
                        going &= n >= ShortestRun;
                    }
                }
            }
        }
        return any & (last >> 8 == wanted >> 8);
    }

    /// <summary>For the host: how many parts are not done (one thread).</summary>
    internal static void LeftKernel(Index1D index, ArrayView<int> parts, ArrayView<int> left, int count, int partBlocks, int all)
    {
        int open = 0;
        for (int part = 0; part < count; part++) open += parts[part * PartInts + PBlock] < IntrinsicMath.Min(partBlocks, all - part * partBlocks) ? 1 : 0;
        left[index] = open;
    }
}

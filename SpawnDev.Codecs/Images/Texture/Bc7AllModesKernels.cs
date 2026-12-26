// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels of BC7 with all eight modes: a port of bc7e (bc7e.ispc of bc7enc_rdo, Binomial LLC, Apache 2.0; see NOTICE.md). bc7e tries mode after mode and keeps the best block. Here
// each try is a launch of its own (Bc7AllModesEncoderGpu puts them in bc7e's order): one mode with one partition, or with one channel that has indices of its own. A thread codes one
// block, compares its error with the best so far and writes the new best; a last launch packs the bits. The arithmetic is bc7e's float arithmetic step by step, each step rounded as
// IEEE 754 says (ExactFloat), so the blocks are bc7e's on every backend.
//
// Errors are below 2^32, because Bc7AllModesEncodeOptions keeps the sum of the weights at 4096 or less; bc7e counts them in 64 bits.

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using static SpawnDev.Codecs.ExactFloat;
using static SpawnDev.Codecs.Images.Texture.Bc7CellKernels;

namespace SpawnDev.Codecs.Images.Texture;

internal static class Bc7AllModesKernels
{
    // ---- int tables ----
    private const int TP2 = 0;                          // partitions into 2 parts [64][16]
    private const int TP3 = TP2 + 1024;                 // partitions into 3 parts [64][16]
    private const int TA2 = TP3 + 1024;                 // the pixel of part 1 whose index is a bit shorter [64]
    private const int TA3 = TA2 + 64;                   // the same of parts 1 and 2 of three [2][64]
    private const int TW2 = TA3 + 128, TW3 = TW2 + 4, TW4 = TW3 + 8;
    // the best ends for one colour value with one certain index [256][last bits]: error | low << 16 | high << 24
    private const int TOne0 = TW4 + 16, TOne1 = TOne0 + 1024, TOne6 = TOne1 + 512, TOne7 = TOne6 + 1024, TOne43 = TOne7 + 1024, TOne42 = TOne43 + 256, TOne5 = TOne42 + 256;
    internal const int TableInts = TOne5 + 256;

    // ---- the settings ----
    internal const int SFlags = 0, SUber = 1, SPasses = 2, SVariations = 3, SWeights = 4, SAlphaFactors = 8, SettingInts = 12;
    internal const int Perceptual = 1, SearchLastBits = 2;

    // ---- what a launch does ----
    // bits 0 to 6: which entry of the block's list of partitions (or that partition itself: Listed not set), or for modes 4 and 5 the channel with indices of its own (0 alpha, 1 red,
    // 2 green, 3 blue) | 4 for mode 4's other share of index bits; Again: the partition of the best block so far, if it has this mode; Full: with least squares and variations; OfOpaque,
    // OfAlpha: the blocks it is for; from bit 16: ints of a list
    internal const int Listed = 1 << 7, Again = 1 << 8, Full = 1 << 9, OfOpaque = 1 << 10, OfAlpha = 1 << 11, ListShift = 16;

    // ---- a candidate (unpacked) ----
    private const int CEnds = 0, CPbits = 24, CSel = 30, CASel = 46, CandInts = 62;     // ends [part][low, high][r, g, b, a]; last bits [part][low, high]
    // ---- the block's best so far (packed) ----
    // 0: its error; 1: mode (8 = none yet) | partition << 4 | last bits << 10 | channel with indices of its own << 16 | mode 4's index selector << 18; 2 to 7: the ends (r | g << 8 |
    // b << 16 | a << 24); 8, 9: the indices, 10, 11: those of alpha, 4 bits each
    private const int BError = 0, BInfo = 1, BEnds = 2, BSel = 8, BASel = 10;
    internal const int BlockInts = 12;
    private const int NoMode = 8;

    // ------------------------------------------------------------------
    // Tables
    // ------------------------------------------------------------------

    internal static void BuildTables(int[] ti)
    {
        for (int i = 0; i < 1024; i++) ti[TP2 + i] = Bc7Tables.Partition2[i];
        for (int i = 0; i < 1024; i++) ti[TP3 + i] = Bc7Tables.Partition3[i];
        for (int i = 0; i < 64; i++) ti[TA2 + i] = Bc7Tables.Anchor2[i];
        for (int i = 0; i < 64; i++) ti[TA3 + i] = Bc7Tables.Anchor3Second[i];
        for (int i = 0; i < 64; i++) ti[TA3 + 64 + i] = Bc7Tables.Anchor3Third[i];
        int[] w2 = { 0, 21, 43, 64 }, w3 = { 0, 9, 18, 27, 37, 46, 55, 64 }, w4 = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };
        w2.CopyTo(ti, TW2);
        w3.CopyTo(ti, TW3);
        w4.CopyTo(ti, TW4);
        for (int p = 0; p < 4; p++)
        {
            OneValue(ti, TOne0 + p, 4, 4, p & 1, p >> 1, 18);
            OneValue(ti, TOne6 + p, 4, 7, p & 1, p >> 1, 21);
            OneValue(ti, TOne7 + p, 4, 5, p & 1, p >> 1, 21);
        }
        // (bc7e goes on from the best of the last bits before when it builds mode 7's table: ends that are no worse there stay, with these last bits)
        for (int c = 0; c < 256; c++)
            for (int p = 1; p < 4; p++)
                if ((ti[TOne7 + c * 4 + p - 1] & 0xFFFF) <= (ti[TOne7 + c * 4 + p] & 0xFFFF)) ti[TOne7 + c * 4 + p] = ti[TOne7 + c * 4 + p - 1];
        for (int p = 0; p < 2; p++) OneValue(ti, TOne1 + p, 2, 6, p, p, 18);
        OneValue(ti, TOne43, 1, 5, -1, -1, 18);
        OneValue(ti, TOne42, 1, 5, -1, -1, 21);
        OneValue(ti, TOne5, 1, 7, -1, -1, 21);
    }

    /// <summary>
    /// For each value from 0 to 255 the ends of <paramref name="bits"/> bits (and a last bit, unless that is -1) between which <paramref name="weight"/> comes nearest to it; of equally
    /// near ones those with the lowest low end, then the lowest high end.
    /// </summary>
    private static void OneValue(int[] ti, int at, int stride, int bits, int lowBit, int highBit, int weight)
    {
        var first = new int[256];                       // the first pair of ends that gives a value, + 1
        int count = 1 << bits, n = lowBit < 0 ? bits : bits + 1;
        for (int l = 0; l < count; l++)
            for (int h = 0; h < count; h++)
            {
                int low = Scale(lowBit < 0 ? l : (l << 1) | lowBit, n), high = Scale(highBit < 0 ? h : (h << 1) | highBit, n);
                int k = (low * (64 - weight) + high * weight + 32) >> 6;
                if (first[k] == 0) first[k] = l * count + h + 1;
            }
        for (int c = 0; c < 256; c++)
        {
            int pair = 0, distance = 0;
            for (; pair == 0; distance++)
            {
                int below = c - distance >= 0 ? first[c - distance] : 0, above = c + distance < 256 ? first[c + distance] : 0;
                pair = below == 0 || (above != 0 && above < below) ? above : below;
            }
            distance--;
            pair--;
            ti[at + c * stride] = distance * distance | (pair / count << 16) | (pair % count << 24);
        }
    }

    // ------------------------------------------------------------------
    // The modes
    // ------------------------------------------------------------------

    // Every kernel here has the mode as a constant, so the paths of the others fold away.
    private static bool Alone(int mode) => (mode == 4) | (mode == 5);       // a channel has indices of its own
    private static bool HasLastBits(int mode) => !((mode == 2) | Alone(mode));
    private static int Parts(int mode) => (mode == 0) | (mode == 2) ? 3 : ((mode == 1) | (mode == 3) | (mode == 7) ? 2 : 1);
    private static int ColourBits(int mode) => mode == 0 ? 4 : (mode == 1 ? 6 : ((mode == 2) | (mode == 4) | (mode == 7) ? 5 : 7));

    // ------------------------------------------------------------------
    // The first launch: blocks of one colour
    // ------------------------------------------------------------------

    /// <summary>Blocks of one colour are done (mode 5, error 0); the others have no best yet. <paramref name="lanes"/> as in <see cref="TryBody"/>.</summary>
    internal static void StartKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> next, ArrayView<int> ti, int first, int width, int height, int lanes)
    {
        int block = index / lanes, lane = index - block * lanes;
        var px = LocalMemory.Allocate<int>(64);
        LoadBlock(rgba, first + block, width, height, px);
        bool same = true;
        for (int i = 4; i < 64; i++) same &= px[i] == px[i & 3];
        int er = ti[TOne5 + px[0]], eg = ti[TOne5 + px[1]], eb = ti[TOne5 + px[2]];
        for (int j = 0; j < BlockInts; j++)
            if ((lanes == 1) | (j == lane))
            {
                int v = j == BError ? -1 : (j == BInfo ? NoMode : 0);
                if (same)
                {
                    v = 0;
                    if (j == BInfo) v = 5;
                    else if (j == BEnds) v = ((er >> 16) & 255) | (((eg >> 16) & 255) << 8) | (((eb >> 16) & 255) << 16) | (px[3] << 24);
                    else if (j == BEnds + 1) v = ((er >> 24) & 255) | (((eg >> 24) & 255) << 8) | (((eb >> 24) & 255) << 16) | (px[3] << 24);
                    else if ((j == BSel) | (j == BSel + 1)) v = 0x11111111;
                }
                next[block * BlockInts + j] = v;
            }
    }

    /// <summary>The block's pixels (edge pixels repeated) into <paramref name="px"/>, r, g, b, a each; true when an alpha is below 255.</summary>
    private static bool LoadBlock(ArrayView<byte> rgba, int block, int width, int height, ArrayView<int> px)
    {
        int bw = (width + 3) >> 2;
        int x0 = (block % bw) * 4, y0 = (block / bw) * 4;
        bool alpha = false;
        for (int p = 0; p < 16; p++)
        {
            int x = x0 + (p & 3), y = y0 + (p >> 2);
            if (x >= width) x = width - 1;
            if (y >= height) y = height - 1;
            int o = (y * width + x) * 4, at = p * 4;
            for (int c = 0; c < 4; c++) px[at + c] = rgba[o + c];
            alpha |= px[at + 3] < 255;
        }
        return alpha;
    }

    // ------------------------------------------------------------------
    // Partitions: estimate_partition, estimate_partition_list
    // ------------------------------------------------------------------

    internal static void List0Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti, int partitions, int tries, int first, int width,
        int height, int lanes) => ListBody(index, rgba, lists, settings, ti, 0, partitions, tries, first, width, height, lanes);

    internal static void List1Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti, int partitions, int tries, int first, int width,
        int height, int lanes) => ListBody(index, rgba, lists, settings, ti, 1, partitions, tries, first, width, height, lanes);

    internal static void List2Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti, int partitions, int tries, int first, int width,
        int height, int lanes) => ListBody(index, rgba, lists, settings, ti, 2, partitions, tries, first, width, height, lanes);

    internal static void List7Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti, int partitions, int tries, int first, int width,
        int height, int lanes) => ListBody(index, rgba, lists, settings, ti, 7, partitions, tries, first, width, height, lanes);

    /// <summary>
    /// The <paramref name="tries"/> likeliest of the first <paramref name="partitions"/> partitions of each block, the likeliest first, a byte each: each part's pixels against the
    /// diagonal of their bounding box. Mode 1's list also serves mode 3. With one lane a thread stores the block's whole list, else each lane one int of it.
    /// </summary>
    private static void ListBody(Index1D index, ArrayView<byte> rgba, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti, int mode, int partitions, int tries, int first,
        int width, int height, int lanes)
    {
        int block = index / lanes, lane = index - block * lanes, ints = (tries + 3) >> 2;
        var px = LocalMemory.Allocate<int>(64);
        var errors = LocalMemory.Allocate<int>(64);
        var box = LocalMemory.Allocate<int>(24);        // [part][least r, g, b, a, greatest r, g, b, a]
        var sums = LocalMemory.Allocate<float>(3);
        var scales = LocalMemory.Allocate<float>(3);
        uint z = (uint)(width >> 31);
        bool alpha = LoadBlock(rgba, first + block, width, height, px);
        bool withAlpha = mode == 7;
        int parts = Parts(mode), table = parts == 3 ? TP3 : TP2;
        float w0 = settings[SWeights], w1 = settings[SWeights + 1], w2 = settings[SWeights + 2], w3 = 0;
        if (withAlpha)
        {
            bool perceptual = (settings[SFlags] & Perceptual) != 0;
            w0 = perceptual ? 1 : settings[SAlphaFactors];
            w1 = perceptual ? 1 : settings[SAlphaFactors + 1];
            w2 = perceptual ? 1 : settings[SAlphaFactors + 2];
            w3 = perceptual ? 1 : settings[SAlphaFactors + 3];
        }
        float step = mode <= 1 ? 1.0f / 7.0f : 1.0f / 3.0f;     // between the colours of two indices
        int top = mode <= 1 ? 7 : 3;
        uint least = uint.MaxValue;
        int best = 0, end = alpha == withAlpha ? partitions : 0;
        for (int partition = 0; partition < end; partition++)
        {
            int at = table + partition * 16;
            for (int s = 0; s < parts; s++)
            {
                for (int c = 0; c < 4; c++)
                {
                    box[s * 8 + c] = 255;
                    box[s * 8 + 4 + c] = 0;
                }
                sums[s] = 0;
            }
            for (int i = 0; i < 16; i++)
            {
                int b = ti[at + i] * 8;
                for (int c = 0; c < 4; c++)
                {
                    int v = px[i * 4 + c];
                    if (v < box[b + c]) box[b + c] = v;
                    if (v > box[b + 4 + c]) box[b + 4 + c] = v;
                }
            }
            for (int s = 0; s < parts; s++)
            {
                int length = 0;
                for (int c = 0; c < (withAlpha ? 4 : 3); c++)
                {
                    int d = box[s * 8 + 4 + c] - box[s * 8 + c];
                    length += d * d;
                }
                scales[s] = length == 0 ? 0.0f : Div(top, length);
            }
            for (int i = 0; i < 16; i++)
            {
                int s = ti[at + i], b = s * 8, p = i * 4;
                int lr = box[b], lg = box[b + 1], lb = box[b + 2], la = box[b + 3], dr = box[b + 4] - lr, dg = box[b + 5] - lg, db = box[b + 6] - lb, da = withAlpha ? box[b + 7] - la : 0;
                int along = dr * (px[p] - lr) + dg * (px[p + 1] - lg) + db * (px[p + 2] - lb) + da * (px[p + 3] - la);
                float t = Mul((int)Add(Mul(along, scales[s], z), .5f, z), step, z);
                t = t > 1.0f ? 1.0f : t;
                float er = Sub(Add(lr, Mul(dr, t, z), z), px[p], z), eg = Sub(Add(lg, Mul(dg, t, z), z), px[p + 1], z), eb = Sub(Add(lb, Mul(db, t, z), z), px[p + 2], z);
                float e = Add(Add(Mul(Mul(w0, er, z), er, z), Mul(Mul(w1, eg, z), eg, z), z), Mul(Mul(w2, eb, z), eb, z), z);
                if (withAlpha)
                {
                    float ea = Sub(Add(la, Mul(da, t, z), z), px[p + 3], z);
                    e = Add(e, Mul(Mul(w3, ea, z), ea, z), z);
                }
                sums[s] = Add(sums[s], e, z);
            }
            uint error = 0;
            for (int s = 0; s < parts; s++) error += (uint)sums[s];
            errors[partition] = (int)error;
            if (error < least)
            {
                least = error;
                best = partition;
            }
            // one try of mode 1: the partitions behind the checkerboard are looked at only for blocks that it suits best
            if ((tries == 1) & (mode == 1) & (partition == 34) & (best != 34)) end = 0;
        }
        for (int j = 0; j < ints; j++)
        {
            int packed = 0;
            for (int k = 0; k < 4; k++)
                if (j * 4 + k < tries)
                {
                    // the errors that have been taken are the greatest there is; no partition has that much
                    if (j + k > 0)
                    {
                        least = uint.MaxValue;
                        best = 0;
                        for (int partition = 0; partition < end; partition++)
                            if ((uint)errors[partition] < least)
                            {
                                least = (uint)errors[partition];
                                best = partition;
                            }
                    }
                    errors[best] = -1;
                    packed |= best << (k * 8);
                }
            if ((lanes == 1) | (j == lane)) lists[block * ints + j] = packed;
        }
    }

    // ------------------------------------------------------------------
    // One try
    // ------------------------------------------------------------------

    internal static void Mode0Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 0, what, first, width, height, lanes);

    internal static void Mode1Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 1, what, first, width, height, lanes);

    internal static void Mode2Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 2, what, first, width, height, lanes);

    internal static void Mode3Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 3, what, first, width, height, lanes);

    internal static void Mode4Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 4, what, first, width, height, lanes);

    internal static void Mode5Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 5, what, first, width, height, lanes);

    internal static void Mode6Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 6, what, first, width, height, lanes);

    internal static void Mode7Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int what, int first, int width, int height, int lanes) => TryBody(index, rgba, prev, next, lists, settings, ti, tf, 7, what, first, width, height, lanes);

    /// <summary>
    /// One mode with the partition, or the channel with indices of its own, that <paramref name="what"/> names: the block's new best in <paramref name="next"/> is this one if its error
    /// is lower than that of the best in <paramref name="prev"/>. With one lane a thread stores the whole best, with BlockInts lanes thread j stores its int j (whose index is the
    /// thread's).
    /// </summary>
    private static void TryBody(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> lists, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int mode, int what, int first, int width, int height, int lanes)
    {
        int block = index / lanes, lane = index - block * lanes;
        var px = LocalMemory.Allocate<int>(64);
        var seen = LocalMemory.Allocate<float>(48);     // the pixels as errors are measured
        var idx = LocalMemory.Allocate<int>(16);
        var sel = LocalMemory.Allocate<int>(16);
        var selTemp = LocalMemory.Allocate<int>(16);
        var selBase = LocalMemory.Allocate<int>(16);
        var res = LocalMemory.Allocate<int>(40);        // a cell's best: low [4], high [4], last bits [2]; from 16 on the ends that are being tried [low, high][last bit][4]
        var colours = LocalMemory.Allocate<float>(64);  // the colours between two ends, as errors are measured
        var cand = LocalMemory.Allocate<int>(CandInts);
        for (int i = 0; i < CandInts; i++) cand[i] = 0;
        uint z = (uint)(width >> 31);                   // the zero that no compiler knows
        int b = block * BlockInts, info = prev[b + BInfo];
        uint best = (uint)prev[b + BError];
        bool alpha = LoadBlock(rgba, first + block, width, height, px);
        bool again = (what & Again) != 0;
        bool active = (best != 0) & ((what & (alpha ? OfAlpha : OfOpaque)) != 0) & (!again | ((info & 15) == mode));
        bool take = false;
        uint total = 0;
        int part = 0;
        if (active)
        {
            int flags = settings[SFlags], uber = settings[SUber];
            bool perceptual = (flags & Perceptual) != 0;
            bool cellAlpha = (mode == 7) | ((mode == 6) & alpha);
            int factors = cellAlpha ? SAlphaFactors : SWeights;
            int w0 = settings[factors], w1 = settings[factors + 1], w2 = settings[factors + 2], w3 = settings[factors + 3];
            int channel = what & 3;
            if (Alone(mode))
            {
                if (channel != 0)
                {
                    int w = w3;
                    w3 = channel == 1 ? w0 : (channel == 2 ? w1 : w2);
                    w0 = channel == 1 ? w : w0;
                    w1 = channel == 2 ? w : w1;
                    w2 = channel == 3 ? w : w2;
                    for (int i = 0; i < 64; i += 4)
                    {
                        int v = px[i + 3];
                        px[i + 3] = px[i + channel - 1];
                        px[i + channel - 1] = v;
                    }
                }
            }
            else if (Parts(mode) > 1)
            {
                int k = what & 127;
                part = k;
                if (again) part = (info >> 4) & 63;
                else if ((what & Listed) != 0) part = (lists[block * (what >> ListShift) + (k >> 2)] >> ((k & 3) * 8)) & 63;
            }
            // the weights of the two chromas for luma and chroma as BT.709 has them
            float f0 = w0, f1 = perceptual ? Mul(w1, .403226584f, z) : w1, f2 = perceptual ? Mul(w2, .290423185f, z) : w2, f3 = w3;
            for (int i = 0; i < 16; i++) PutColour(seen, i * 3, px[i * 4], px[i * 4 + 1], px[i * 4 + 2], perceptual, z);

            bool fine = (mode == 4) & ((what & 4) != 0);
            int levels = mode == 6 ? 16 : ((mode <= 1) | fine ? 8 : 4);
            int parts = Parts(mode), table = parts == 3 ? TP3 : TP2;
            for (int s = 0; s < parts; s++)
            {
                int n = 0;
                for (int i = 0; i < 16; i++)
                    if ((parts == 1) || (ti[table + part * 16 + i] == s))
                    {
                        idx[n] = i;
                        n++;
                    }
                total += Cell(mode, levels, n, cellAlpha, (what & Full) != 0, flags, uber, settings[SPasses], settings[SVariations], px, seen, idx, sel, selTemp, selBase, res, colours, ti, tf,
                    f0, f1, f2, f3, z);
                for (int c = 0; c < 8; c++) cand[CEnds + s * 8 + c] = res[c];
                cand[CPbits + s * 2] = res[8];
                cand[CPbits + s * 2 + 1] = res[9];
                for (int i = 0; i < n; i++) cand[CSel + idx[i]] = sel[i];
            }
            if (Alone(mode)) total += Channel(mode, fine ? 4 : (mode == 4 ? 8 : 4), cand, px, selTemp, ti, tf, w3, uber, z);
            take = total < best;
            info = mode | (part << 4) | (Alone(mode) ? channel << 16 : 0) | (fine ? 1 << 18 : 0);
            for (int i = 0; i < 6; i++) info |= cand[CPbits + i] << (10 + i);
        }
        for (int j = 0; j < BlockInts; j++)
            if ((lanes == 1) | (j == lane))
            {
                int v;
                if (take) v = BestInt(j, (int)total, info, cand);
                else v = prev[b + j];
                next[b + j] = v;
            }
    }

    /// <summary>Int j of the candidate packed as the block's best.</summary>
    private static int BestInt(int j, int error, int info, ArrayView<int> cand)
    {
        int v = 0;
        if (j == BError) v = error;
        else if (j == BInfo) v = info;
        else if (j < BSel)
        {
            int at = CEnds + (j - BEnds) * 4;
            v = cand[at] | (cand[at + 1] << 8) | (cand[at + 2] << 16) | (cand[at + 3] << 24);
        }
        else
        {
            int at = CSel + (j - BSel) * 8;             // (alpha's follow the others)
            for (int i = 0; i < 8; i++) v |= cand[at + i] << (i * 4);
        }
        return v;
    }

    /// <summary>A colour as errors are measured, without alpha: luma and what red and blue differ from it, or red, green and blue.</summary>
    private static void PutColour(ArrayView<float> to, int at, int r, int g, int b, bool perceptual, uint z)
    {
        float v0 = r, v1 = g, v2 = b;
        if (perceptual)
        {
            v0 = Add(Add(Mul(r, .2126f, z), Mul(g, .7152f, z), z), Mul(b, .0722f, z), z);
            v1 = Sub(r, v0, z);
            v2 = Sub(b, v0, z);
        }
        to[at] = v0;
        to[at + 1] = v1;
        to[at + 2] = v2;
    }

    // ------------------------------------------------------------------
    // color_cell_compression
    // ------------------------------------------------------------------

    /// <summary>
    /// The best ends and indices for the n pixels px[idx[0 .. n - 1]] with <paramref name="levels"/> colours: returns the error, the indices in sel[0 .. n - 1] and low / high / last bits
    /// in res[0 .. 9]. Not <paramref name="full"/>: only a first look.
    /// </summary>
    private static uint Cell(int mode, int levels, int n, bool hasAlpha, bool full, int flags, int uber, int passes, int variations, ArrayView<int> px, ArrayView<float> seen, ArrayView<int> idx,
        ArrayView<int> sel, ArrayView<int> selTemp, ArrayView<int> selBase, ArrayView<int> res, ArrayView<float> colours, ArrayView<int> ti, ArrayView<float> tf,
        float f0, float f1, float f2, float f3, uint z)
    {
        bool perceptual = (flags & Perceptual) != 0;
        uint best = uint.MaxValue;
        for (int i = 0; i < 10; i++) res[i] = 0;

        // most modes have a table for cells of one colour
        bool tabled = !((mode == 3) | (mode == 5)), same = tabled;
        int p0 = idx[0] * 4, m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (int i = 0; i < n; i++)
        {
            int p = idx[i] * 4;
            same &= (px[p] == px[p0]) & (px[p + 1] == px[p0 + 1]) & (px[p + 2] == px[p0 + 2]) & (px[p + 3] == px[p0 + 3]);
            m0 += px[p];
            m1 += px[p + 1];
            m2 += px[p + 2];
            m3 += px[p + 3];
        }
        float invN = tf[FInverse + n], invN255 = tf[FInverse255 + n];
        float mc0 = Saturate(Mul(m0, invN255, z)), mc1 = Saturate(Mul(m1, invN255, z)), mc2 = Saturate(Mul(m2, invN255, z)), mc3 = Saturate(Mul(m3, invN255, z));
        if (!same)
        {
            Ends(n, hasAlpha, perceptual, px, idx, tf, Mul(m0, invN, z), Mul(m1, invN, z), Mul(m2, invN, z), Mul(m3, invN, z), mc0, mc1, mc2, mc3, z,
                out float lo0, out float lo1, out float lo2, out float lo3, out float hi0, out float hi1, out float hi2, out float hi3);

            // Attempt 0: the axis' ends. Then least squares from the indices found, as often as asked for; then (uber levels) from varied indices, see Varied.
            int top = levels - 1, reach = uber >= 4 ? 2 : 1, least = 0, most = 0, varied = passes + 1;
            int end = !full ? 1 : (uber <= 0 ? varied : (uber == 1 ? varied + 3 : varied + 3 + (reach + 2) * (reach + 2)));
            for (int attempt = 0; attempt < end; attempt++)
            {
                bool go = true;
                if (attempt >= varied)
                {
                    int kind = attempt - varied + 2;
                    if (kind == 2)
                    {
                        least = 16;
                        most = 0;
                        for (int i = 0; i < n; i++)
                        {
                            int s = sel[i];
                            selBase[i] = s;
                            least = s < least ? s : least;
                            most = s > most ? s : most;
                        }
                    }
                    int ly = 0, span = 1;
                    if (kind >= 5)
                    {
                        int k = kind - 5, row = k / (reach + 2), hy = k - row * (reach + 2) + top - 1;
                        ly = row - reach;
                        span = hy - ly;
                        go = (ly != 0) | (hy != top);
                        if ((kind == 5) & (best <= (uint)((n * 56) >> 4)))
                        {
                            go = false;
                            end = 0;
                        }
                    }
                    else go = ((variations >> (kind - 2)) & 1) != 0;
                    for (int i = 0; i < n; i++) selTemp[i] = Varied(selBase[i], kind, least, most, top, ly, span);
                }
                else
                    for (int i = 0; i < n; i++) selTemp[i] = attempt == 0 ? 0 : sel[i];
                if (go)
                {
                    if (attempt > 0)
                    {
                        LeastSquares(levels == 16 ? FW4 : (levels == 8 ? FW3 : FW2), false, n, hasAlpha, px, idx, selTemp, tf, z, out lo0, out lo1, out lo2, out lo3, out hi0, out hi1, out hi2, out hi3);
                        lo0 = Mul(lo0, 1.0f / 255.0f, z); lo1 = Mul(lo1, 1.0f / 255.0f, z); lo2 = Mul(lo2, 1.0f / 255.0f, z); lo3 = Mul(lo3, 1.0f / 255.0f, z);
                        hi0 = Mul(hi0, 1.0f / 255.0f, z); hi1 = Mul(hi1, 1.0f / 255.0f, z); hi2 = Mul(hi2, 1.0f / 255.0f, z); hi3 = Mul(hi3, 1.0f / 255.0f, z);
                    }
                    best = FindOptimal(mode, levels, n, hasAlpha, flags, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3, px, seen, idx, sel, selTemp, res, colours, best, ti, tf, f0, f1, f2, f3, z);
                    if (best == 0) end = 0;
                }
            }
        }

        // the cell's colour, or its mean if that is better
        if (tabled & (same | (full & (best != 0))))
        {
            int r = (int)Add(.5f, Mul(mc0, 255.0f, z), z), g = (int)Add(.5f, Mul(mc1, 255.0f, z), z), b = (int)Add(.5f, Mul(mc2, 255.0f, z), z), a = (int)Add(.5f, Mul(mc3, 255.0f, z), z);
            if (same) { r = px[p0]; g = px[p0 + 1]; b = px[p0 + 2]; a = px[p0 + 3]; }
            uint e = OneColour(mode, levels, n, perceptual, px, seen, idx, colours, ti, r, g, b, a, f0, f1, f2, f3, res, z);
            if (same | (e < best))
            {
                best = e;
                for (int i = 0; i < 10; i++) res[i] = res[16 + i];
                for (int i = 0; i < n; i++) sel[i] = levels == 16 ? 5 : (levels == 8 ? 2 : 1);
            }
        }
        return best;
    }

    /// <summary>pack_mode0 / 1 / 24 / 6 / 7_to_one_color: the ends from the table for one colour into res[16 .. 25]; returns the error.</summary>
    private static uint OneColour(int mode, int levels, int n, bool perceptual, ArrayView<int> px, ArrayView<float> seen, ArrayView<int> idx, ArrayView<float> colours, ArrayView<int> ti,
        int r, int g, int b, int a, float f0, float f1, float f2, float f3, ArrayView<int> res, uint z)
    {
        bool hasAlpha = mode >= 6;
        int choices = mode == 1 ? 2 : ((mode == 2) | (mode == 4) ? 1 : 4);
        int table = mode == 0 ? TOne0 : (mode == 1 ? TOne1 : (mode == 6 ? TOne6 : (mode == 7 ? TOne7 : (levels == 8 ? TOne43 : TOne42))));
        int weight = levels == 8 ? 18 : 21, bits = ColourBits(mode) + (HasLastBits(mode) ? 1 : 0);
        int least = int.MaxValue, best = 0;
        for (int p = 0; p < choices; p++)
        {
            int e = (ti[table + r * choices + p] & 0xFFFF) + (ti[table + g * choices + p] & 0xFFFF) + (ti[table + b * choices + p] & 0xFFFF);
            if (hasAlpha) e += ti[table + a * choices + p] & 0xFFFF;
            if (e < least)
            {
                least = e;
                best = p;
            }
        }
        int low = best & 1, high = mode == 1 ? 0 : best >> 1;
        res[24] = low;
        res[25] = high;
        for (int c = 0; c < 4; c++)
        {
            int v = c == 0 ? r : (c == 1 ? g : (c == 2 ? b : a)), value = 255;
            res[16 + c] = 0;
            res[20 + c] = 0;
            if ((c < 3) | hasAlpha)
            {
                int entry = ti[table + v * choices + best], lo = (entry >> 16) & 255, hi = (entry >> 24) & 255;
                res[16 + c] = lo;
                res[20 + c] = hi;
                if (HasLastBits(mode))
                {
                    lo = (lo << 1) | low;
                    hi = (hi << 1) | (mode == 1 ? low : high);
                }
                // (bc7e forgets to scale mode 7's ends here, so that it seldom takes this block)
                if (mode != 7)
                {
                    lo = Scale(lo, bits);
                    hi = Scale(hi, bits);
                }
                value = (lo * (64 - weight) + hi * weight + 32) >> 6;
            }
            res[26 + c] = value;
        }
        PutColour(colours, 0, res[26], res[27], res[28], perceptual, z);
        uint total = 0;
        for (int i = 0; i < n; i++)
        {
            int at = idx[i] * 3;
            float d0 = Sub(colours[0], seen[at], z), d1 = Sub(colours[1], seen[at + 1], z), d2 = Sub(colours[2], seen[at + 2], z);
            float e = Add(Add(Mul(f0, Mul(d0, d0, z), z), Mul(f1, Mul(d1, d1, z), z), z), Mul(f2, Mul(d2, d2, z), z), z);
            if (hasAlpha)
            {
                int d3 = res[29] - px[idx[i] * 4 + 3];
                e = Add(e, Mul(f3, d3 * d3, z), z);
            }
            total += (uint)e;
        }
        return total;
    }

    /// <summary>
    /// find_optimal_solution: the ends rounded to the mode's bits, with the last bits that fit them best or with every choice of them, judged unless they are those of the best so far.
    /// Returns the best error.
    /// </summary>
    private static uint FindOptimal(int mode, int levels, int n, bool hasAlpha, int flags, float xl0, float xl1, float xl2, float xl3, float xh0, float xh1, float xh2, float xh3,
        ArrayView<int> px, ArrayView<float> seen, ArrayView<int> idx, ArrayView<int> sel, ArrayView<int> selTemp, ArrayView<int> res, ArrayView<float> colours, uint best,
        ArrayView<int> ti, ArrayView<float> tf, float f0, float f1, float f2, float f3, uint z)
    {
        int bits = ColourBits(mode), top = (1 << bits) - 1, full = 2 * top + 1;
        bool lastBits = HasLastBits(mode), shared = mode == 1, search = lastBits & ((flags & SearchLastBits) != 0);
        float least0 = 1e+9f, least1 = 1e+9f;
        int low = 0, high = 0;
        for (int p = 0; p < (lastBits ? 2 : 1); p++)
        {
            float err0 = 0, err1 = 0;
            for (int c = 0; c < 4; c++)
            {
                float xl = Saturate(c == 0 ? xl0 : (c == 1 ? xl1 : (c == 2 ? xl2 : xl3))), xh = Saturate(c == 0 ? xh0 : (c == 1 ? xh1 : (c == 2 ? xh2 : xh3)));
                int lo, hi;
                if (lastBits)
                {
                    lo = Clamp((int)Add(Mul(Sub(Mul(xl, full, z), p, z), .5f, z), .5f, z), 0, top);
                    hi = Clamp((int)Add(Mul(Sub(Mul(xh, full, z), p, z), .5f, z), .5f, z), 0, top);
                    if (!search & ((c < 3) | hasAlpha))
                    {
                        int l8 = Scale(lo * 2 + p, bits + 1), h8 = Scale(hi * 2 + p, bits + 1);
                        float el = shared ? Sub(tf[F255 + l8], xl, z) : Sub(l8, Mul(xl, 255.0f, z), z), eh = shared ? Sub(tf[F255 + h8], xh, z) : Sub(h8, Mul(xh, 255.0f, z), z);
                        el = Mul(el, el, z);
                        eh = Mul(eh, eh, z);
                        if (shared) err0 = Add(err0, Add(el, eh, z), z);
                        else
                        {
                            err0 = Add(err0, el, z);
                            err1 = Add(err1, eh, z);
                        }
                    }
                }
                else
                {
                    lo = (int)Add(Mul(xl, top, z), .5f, z);
                    hi = (int)Add(Mul(xh, top, z), .5f, z);
                }
                if (((mode == 1) | (mode == 4)) & (c < 3))
                {
                    if ((lo == hi) & (xl != xh))
                    {
                        if (lo > (top >> 1)) lo--;
                        else hi++;
                        if (mode == 4)
                        {
                            // once more, on the other side
                            if (lo > (top >> 1))
                            {
                                if (hi < top) hi++;
                                else lo--;
                            }
                            else if (lo > 0) lo--;
                            else hi++;
                        }
                    }
                }
                res[16 + p * 4 + c] = lo;
                res[24 + p * 4 + c] = hi;
            }
            if (err0 < least0)
            {
                least0 = err0;
                low = p;
            }
            if (err1 < least1)
            {
                least1 = err1;
                high = p;
            }
        }
        if (shared) high = low;
        int choices = !search ? 1 : (shared ? 2 : 4);
        for (int k = 0; k < choices; k++)
        {
            if (search)
            {
                low = shared ? k : k >> 1;
                high = k & 1;
            }
            bool other = best == uint.MaxValue;
            for (int c = 0; c < 4; c++) other |= (res[16 + low * 4 + c] != res[c]) | (res[24 + high * 4 + c] != res[4 + c]);
            other |= lastBits & ((low != res[8]) | (high != res[9]));
            if (other)
            {
                uint e = Evaluate(mode, levels, n, hasAlpha, (flags & Perceptual) != 0, 16 + low * 4, 24 + high * 4, low, high, px, seen, idx, selTemp, res, colours, ti, f0, f1, f2, f3, z);
                if (e < best)
                {
                    best = e;
                    for (int c = 0; c < 4; c++)
                    {
                        res[c] = res[16 + low * 4 + c];
                        res[4 + c] = res[24 + high * 4 + c];
                    }
                    res[8] = low;
                    res[9] = high;
                    for (int i = 0; i < n; i++) sel[i] = selTemp[i];
                }
            }
        }
        return best;
    }

    /// <summary>
    /// evaluate_solution: the colours between the ends at res[lowAt], res[highAt] and every pixel's nearest one: of all of them, or (red, green and blue with 16 colours) of the two that
    /// its place between the ends points at. The indices go into selTemp; returns the error.
    /// </summary>
    private static uint Evaluate(int mode, int levels, int n, bool hasAlpha, bool perceptual, int lowAt, int highAt, int low, int high, ArrayView<int> px, ArrayView<float> seen,
        ArrayView<int> idx, ArrayView<int> selTemp, ArrayView<int> res, ArrayView<float> colours, ArrayView<int> ti, float f0, float f1, float f2, float f3, uint z)
    {
        int bits = ColourBits(mode);
        int l0 = res[lowAt], l1 = res[lowAt + 1], l2 = res[lowAt + 2], l3 = res[lowAt + 3], h0 = res[highAt], h1 = res[highAt + 1], h2 = res[highAt + 2], h3 = res[highAt + 3];
        if (HasLastBits(mode))
        {
            l0 = l0 * 2 + low; l1 = l1 * 2 + low; l2 = l2 * 2 + low; l3 = l3 * 2 + low;
            h0 = h0 * 2 + high; h1 = h1 * 2 + high; h2 = h2 * 2 + high; h3 = h3 * 2 + high;
            bits++;
        }
        l0 = Scale(l0, bits); l1 = Scale(l1, bits); l2 = Scale(l2, bits); l3 = Scale(l3, bits);
        h0 = Scale(h0, bits); h1 = Scale(h1, bits); h2 = Scale(h2, bits); h3 = Scale(h3, bits);
        int weights = levels == 16 ? TW4 : (levels == 8 ? TW3 : TW2);
        for (int j = 0; j < levels; j++)
        {
            // (weights 0 and 64 give the ends themselves)
            int w = ti[weights + j], v = 64 - w;
            PutColour(colours, j * 4, (l0 * v + h0 * w + 32) >> 6, (l1 * v + h1 * w + 32) >> 6, (l2 * v + h2 * w + 32) >> 6, perceptual, z);
            colours[j * 4 + 3] = (l3 * v + h3 * w + 32) >> 6;
        }
        bool near = (levels == 16) & !perceptual;
        int d0 = h0 - l0, d1 = h1 - l1, d2 = h2 - l2, d3 = hasAlpha ? h3 - l3 : 0, length = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        float perStep = near & (length != 0) ? Div(16.0f, length) : 0.0f;
        // of colours that are equally near the first one, or with fewer than 16 of red, green and blue the last one
        bool later = !perceptual & !near;
        float total = 0;
        for (int i = 0; i < n; i++)
        {
            int p = idx[i] * 4, s = idx[i] * 3, from = 0, to = levels - 1;
            if (near)
            {
                int along = (px[p] - l0) * d0 + (px[p + 1] - l1) * d1 + (px[p + 2] - l2) * d2 + (px[p + 3] - l3) * d3;
                to = Clamp((int)Add(Mul(along, perStep, z), .5f, z), 1, 15);
                from = to - 1;
            }
            float r = seen[s], g = seen[s + 1], b = seen[s + 2], a = px[p + 3], least = 1e+10f;
            int nearest = 0;
            for (int j = from; j <= to; j++)
            {
                float e0 = Sub(r, colours[j * 4], z), e1 = Sub(g, colours[j * 4 + 1], z), e2 = Sub(b, colours[j * 4 + 2], z);
                float e = Add(Add(Mul(Mul(f0, e0, z), e0, z), Mul(Mul(f1, e1, z), e1, z), z), Mul(Mul(f2, e2, z), e2, z), z);
                if (hasAlpha)
                {
                    float e3 = Sub(a, colours[j * 4 + 3], z);
                    e = Add(e, Mul(Mul(f3, e3, z), e3, z), z);
                }
                if ((e < least) | (later & (e == least)))
                {
                    least = e;
                    nearest = j;
                }
            }
            total = Add(total, least, z);
            selTemp[i] = nearest;
        }
        return (uint)total;
    }

    // ------------------------------------------------------------------
    // The channel with indices of its own (handle_alpha_block_mode4 / 5)
    // ------------------------------------------------------------------

    /// <summary>The ends and indices of the fourth channel into the candidate; returns its error.</summary>
    private static uint Channel(int mode, int levels, ArrayView<int> cand, ArrayView<int> px, ArrayView<int> trial, ArrayView<int> ti, ArrayView<float> tf, int weight, int uber, uint z)
    {
        int least = 255, most = 0;
        for (int i = 3; i < 64; i += 4)
        {
            least = px[i] < least ? px[i] : least;
            most = px[i] > most ? px[i] : most;
        }
        int top = mode == 4 ? 63 : 255, low = least, high = most;
        // first the range of the values, then the ends that fit the indices found, then (uber levels) the ends around the best so far
        int reach = uber > 3 ? 3 : uber, side = 2 * reach + 1, tries = uber > 0 ? 2 + side * side : 2;
        if (mode == 4)
        {
            low = (least + 2) >> 2;
            high = (most + 2) >> 2;
            low = low > 63 ? 63 : low;
            high = high > 63 ? 63 : high;
            if ((low == high) & (least != most))
            {
                if (high != 63) high++;
                else low--;
            }
        }
        else if (least == most) tries = 1;
        uint best = uint.MaxValue;
        int bestLow = 0, bestHigh = 0, weights = levels == 8 ? TW3 : TW2;
        for (int t = 0; t < tries; t++)
        {
            if (t >= 2)
            {
                int row = (t - 2) / side;
                low = Clamp(bestLow + row - reach, 0, top);
                high = Clamp(bestHigh + (t - 2) - row * side - reach, 0, top);
            }
            int from = mode == 4 ? Scale(low, 6) : low, to = mode == 4 ? Scale(high, 6) : high;
            uint error = 0;
            for (int i = 0; i < 16; i++)
            {
                int a = px[i * 4 + 3], nearest = 0, distance = 256;
                for (int j = 0; j < levels; j++)
                {
                    int w = ti[weights + j], d = Abs(a - ((from * (64 - w) + to * w + 32) >> 6));
                    if (d < distance)
                    {
                        distance = d;
                        nearest = j;
                    }
                }
                error += (uint)(distance * distance) * (uint)weight;
                trial[i] = nearest;
            }
            if (error < best)
            {
                best = error;
                bestLow = low;
                bestHigh = high;
                for (int i = 0; i < 16; i++) cand[CASel + i] = trial[i];
            }
            if ((t == 0) & (tries > 1))
            {
                // compute_least_squares_endpoints_a
                float z00 = 0, z10 = 0, z11 = 0, q00 = 0;
                int sum = 0;
                for (int i = 0; i < 16; i++)
                {
                    int at = (levels == 8 ? FW3 : FW2) + trial[i] * 4, a = px[i * 4 + 3];
                    z00 = Add(z00, tf[at], z);
                    z10 = Add(z10, tf[at + 1], z);
                    z11 = Add(z11, tf[at + 2], z);
                    q00 = Add(q00, Mul(tf[at + 3], a, z), z);
                    sum += a;
                }
                float q10 = Sub(sum, q00, z), det = Sub(Mul(z00, z11, z), Mul(z10, z10, z), z);
                if (det != 0.0f) det = Div(1.0f, det);
                float iz00 = Mul(z11, det, z), iz01 = Mul(-z10, det, z), iz11 = Mul(z00, det, z);
                float xl = Add(Mul(iz00, q00, z), Mul(iz01, q10, z), z), xh = Add(Mul(iz01, q00, z), Mul(iz11, q10, z), z);
                if (mode == 4)
                {
                    xl = Mul(xl, 63.0f / 255.0f, z);
                    xh = Mul(xh, 63.0f / 255.0f, z);
                }
                low = Nearest(xl, top, z);
                high = Nearest(xh, top, z);
                if (low > high)
                {
                    int swap = low;
                    low = high;
                    high = swap;
                }
            }
        }
        cand[CEnds + 3] = bestLow;
        cand[CEnds + 7] = bestHigh;
        return best;
    }

    /// <summary>The nearest of 0 to <paramref name="top"/> (and 0 for what an int cannot hold, as on x86).</summary>
    private static int Nearest(float v, int top, uint z)
    {
        v = Add(v, .5f, z);
        int result = 0;
        if (!((v < 0.0f) | (v >= 2147483648.0f))) result = v >= (float)top ? top : (int)v;
        return result;
    }

    // ------------------------------------------------------------------
    // Packing
    // ------------------------------------------------------------------

    /// <summary>encode_bc7_block, one thread per output word: that 32-bit word of the block's best.</summary>
    internal static void PackKernel(Index1D index, ArrayView<int> scratch, [ExclusiveWordWrites] ArrayView<byte> blocks, ArrayView<int> ti, int firstBlock)
    {
        int b = (index >> 2) * BlockInts, word = index & 3, info = scratch[b + BInfo];
        int mode = info & 15, part = (info >> 4) & 63, selector = (info >> 18) & 1;
        bool alone = Alone(mode);
        int parts = Parts(mode), table = parts == 3 ? TP3 : TP2;
        int colourBits = mode == 6 ? 4 : (mode <= 1 ? 3 : 2) + selector, aloneBits = mode == 4 ? 3 - selector : 2;
        var sel = LocalMemory.Allocate<int>(32);        // the indices, and those of the channel that has its own
        var ends = LocalMemory.Allocate<int>(24);       // [part][low, high][4]
        var last = LocalMemory.Allocate<int>(6);        // [part][low, high]
        var anchors = LocalMemory.Allocate<int>(3);
        for (int i = 0; i < 32; i++) sel[i] = (scratch[b + BSel + (i >> 3)] >> ((i & 7) * 4)) & 15;
        for (int i = 0; i < 24; i++) ends[i] = (scratch[b + BEnds + (i >> 2)] >> ((i & 3) * 8)) & 255;
        for (int i = 0; i < 6; i++) last[i] = (info >> (10 + i)) & 1;
        anchors[0] = 0;
        anchors[1] = parts == 2 ? ti[TA2 + part] : (parts == 3 ? ti[TA3 + part] : 0);
        anchors[2] = parts == 3 ? ti[TA3 + 64 + part] : 0;

        // the first index of each part has a bit less: where it needs that bit, the part's ends change places
        for (int turn = 0; turn < 4; turn++)
        {
            bool own = turn == 3;                       // (the last turn is for the channel with its own indices)
            int s = own ? 0 : turn, bits = own ? aloneBits : colourBits, from = own ? 16 : 0;
            if ((own & alone) | (s < parts & !own))
                if ((sel[from + anchors[s]] & (1 << (bits - 1))) != 0)
                {
                    for (int i = 0; i < 16; i++)
                        if ((parts == 1) || (ti[table + part * 16 + i] == s)) sel[from + i] = (1 << bits) - 1 - sel[from + i];
                    for (int c = own ? 3 : 0; c < (alone & !own ? 3 : 4); c++)
                    {
                        int swap = ends[s * 8 + c];
                        ends[s * 8 + c] = ends[s * 8 + 4 + c];
                        ends[s * 8 + 4 + c] = swap;
                    }
                    if ((mode != 1) & !own)
                    {
                        int swap = last[s * 2];
                        last[s * 2] = last[s * 2 + 1];
                        last[s * 2 + 1] = swap;
                    }
                }
        }

        uint v = 0;
        int at = -32 * word;
        Put(ref v, ref at, 1 << mode, mode + 1);
        if (alone) Put(ref v, ref at, (info >> 16) & 3, 2);
        if (mode == 4) Put(ref v, ref at, selector, 1);
        if (parts > 1) Put(ref v, ref at, part, mode == 0 ? 4 : 6);
        int precision = ColourBits(mode), alphaPrecision = mode == 4 ? 6 : (mode == 5 ? 8 : precision);
        for (int c = 0; c < (mode >= 4 ? 4 : 3); c++)
            for (int k = 0; k < parts * 2; k++) Put(ref v, ref at, ends[k * 4 + c], c == 3 ? alphaPrecision : precision);
        if (HasLastBits(mode))
            for (int k = 0; k < parts * 2; k++) Put(ref v, ref at, last[k], (mode == 1) & ((k & 1) != 0) ? 0 : 1);
        // mode 4 writes the 2-bit indices first, whichever they are
        for (int i = 0; i < (alone ? 32 : 16); i++)
        {
            bool own = (i >= 16) != (selector != 0);
            int pixel = i & 15, bits = own ? aloneBits : colourBits;
            if ((pixel == 0) | (pixel == anchors[1]) | (pixel == anchors[2])) bits--;
            Put(ref v, ref at, sel[(own ? 16 : 0) + pixel], bits);
        }
        int o = (firstBlock * 4 + index) * 4;
        blocks[o] = (byte)v;
        blocks[o + 1] = (byte)(v >> 8);
        blocks[o + 2] = (byte)(v >> 16);
        blocks[o + 3] = (byte)(v >> 24);
    }

    /// <summary>The next <paramref name="bits"/> bits of the block, whose first one is bit <paramref name="at"/> of the word <paramref name="v"/>: what falls into the word.</summary>
    private static void Put(ref uint v, ref int at, int value, int bits)
    {
        uint x = (uint)value & ((1u << bits) - 1);
        if ((at >= 0) & (at < 32)) v |= x << at;
        else if ((at < 0) & (at + bits > 0)) v |= x >> -at;
        at += bits;
    }
}

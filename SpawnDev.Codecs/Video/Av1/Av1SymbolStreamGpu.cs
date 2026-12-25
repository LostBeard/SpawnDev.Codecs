// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 entropy coding in two steps: symbols first, the range coder after.
//
// With CDF updates disabled (the keyframe encoder writes disable_cdf_update = 1) a symbol's probabilities come
// from a fixed table and a context, and the context comes from coefficients, never from the range coder. So
// everything the entropy coder does except the range coder's own state (low, range, the bytes written so far) can
// be worked out for every block at once, in any order. This file is the hand-over between the two: one 32-bit
// entry per symbol, holding exactly what Av1RangeEncoderGpu needs to code it.
//
//   CDF symbol s of an N + 1 symbol alphabet with inverse CDF values fl (below s; 32768 for s = 0) and fh (at s):
//     bits  0 ..  9   fl >> 6   (0 .. 512; 512 = "s is the first symbol")
//     bits 10 .. 19   fh >> 6   (0 .. 511)
//     bits 20 .. 24   N - s     (0 .. 15: what EC_MIN_PROB is multiplied with)
//     bit  31         0
//   The range coder uses fl and fh only shifted right by EC_PROB_SHIFT (6), so nothing is lost.
//
//   A run of raw bits (sign bits, Golomb codes, the low bits of eob_extra), most significant first:
//     bits  0 .. 23   the bits
//     bits 24 .. 28   how many (1 .. 24)
//     bit  31         1
//   A raw bit is the two-symbol CDF { 16384, 0 }; the run only saves entries.
//
// A slot (one 16x16 position of a tile) holds its entry count in its first int, then the entries.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The symbol entries that carry AV1 entropy symbols from the pass that derives them to the range coder.</summary>
public static class Av1SymbolStreamGpu
{
    /// <summary>The most raw bits one run entry holds.</summary>
    public const int MaxRunBits = 24;

    /// <summary>
    /// Ints of a slot: its count, then the entries of one 16x16 position at the worst case. Per coefficient at most
    /// 8 entries (the base level, 4 range symbols, a sign, and a Golomb code as two runs); 384 coefficients; per
    /// transform block (3, or 12 for four 8x8 leaves) txb_skip, tx_type, eob_pt, eob_extra and its bits: 5; per
    /// leaf at most 32 mode, reference and motion vector symbols; 7 partition symbols; 3 loop restoration units of 7
    /// (Av1InterEncodeKernels.SymbolizeRestoration): 3072 + 60 + 128 + 7 + 21 = 3288. Palettes (Av1PaletteKernels): 320 pixels of colour maps, and for
    /// each of four leaves at most 30 entries of flags, sizes and colours: 440 more, 3728 (an inter leaf has no palette and at most 71 symbols of its references, mode, two vectors and filters). Sixteen 4x4 blocks (no palettes) take less: 24 transform blocks of 5,
    /// 5 mode symbols a block and 4 for the chroma of four, so 3072 + 120 + 96 + 7 + 21 = 3316.
    /// </summary>
    public const int SlotInts = 3776;

    /// <summary>
    /// <see cref="SlotInts"/> of a frame: with full chroma 384 coefficients more of 8 entries, 192 pixels more of colour maps, and room for the 48 transform blocks of
    /// 4x4 that four 8x8 blocks with palettes have in a lossless frame, each 4 entries besides its coefficients (24 with 4:2:0: 3072 + 96 + 440 + 128 + 28 = 3764); with 4:2:2
    /// a third of all that. Sixteen inter blocks of 4x4 have no palettes, but at most 42 symbols each before their coefficients (its flags 4, references 3, mode 3, a new vector 29, filters 2, transform
    /// size 1): 3072 + 120 + 672 + 39 = 3903.
    /// </summary>
    internal static int SlotIntsOf(Av1FrameSeqEncodeParams p) => SlotInts + p.Narrow * 192 + (p.HalfChroma + 3 * p.FullChroma) * (128 * 8 + 64 + 64);

    /// <summary>
    /// Append CDF symbol <paramref name="s"/> of the <paramref name="nsyms"/>-symbol inverse CDF at
    /// <paramref name="icdfBase"/> (what <see cref="Av1RangeEncoderGpu.EncodeCdfQ15"/> takes) to the slot at
    /// <paramref name="slotBase"/>, whose entry count so far is <paramref name="n"/>.
    /// </summary>
    public static void Cdf(
        ArrayView<int> sym, long slotBase, ref int n,
        int s, ArrayView<ushort> icdf, long icdfBase, int nsyms)
    {
        int fl = s > 0 ? icdf[icdfBase + (s - 1)] : Av1RangeEncoderGpu.CdfProbTop;
        int fh = icdf[icdfBase + s];
        n++;
        sym[slotBase + n] = (fl >> Av1RangeEncoderGpu.EcProbShift)
            | ((fh >> Av1RangeEncoderGpu.EcProbShift) << 10)
            | ((nsyms - 1 - s) << 20);
    }

    /// <summary>
    /// <see cref="Cdf(ArrayView{int}, long, ref int, int, ArrayView{ushort}, long, int)"/> with the inverse CDF in an int
    /// view: the decoder's context layout (Decoder.Av1ContextLayout, libaom's inverse CDFs as ints), so an encoder can
    /// code every syntax element the decoder reads, with the decoder's own default CDFs.
    /// </summary>
    public static void Cdf(
        ArrayView<int> sym, long slotBase, ref int n,
        int s, ArrayView<int> icdf, long icdfBase, int nsyms)
    {
        int fl = s > 0 ? icdf[icdfBase + (s - 1)] : Av1RangeEncoderGpu.CdfProbTop;
        int fh = icdf[icdfBase + s];
        n++;
        sym[slotBase + n] = (fl >> Av1RangeEncoderGpu.EcProbShift)
            | ((fh >> Av1RangeEncoderGpu.EcProbShift) << 10)
            | ((nsyms - 1 - s) << 20);
    }

    /// <summary>An entry that names its CDF: bit 30, then the CDF's offset (14 bits), the symbol (4), the CDF's symbols (5) and an <see cref="Edge"/> (2).</summary>
    private const int NamedFlag = 1 << 30;

    /// <summary>Which two-symbol CDF of a partition CDF an entry at the picture's edge is coded with (the decoder's partition_gather_*_alike).</summary>
    public enum Edge
    {
        /// <summary>The CDF itself.</summary>
        None = 0,
        /// <summary>The bottom edge: split or horizontal.</summary>
        SplitOrHorizontal = 1,
        /// <summary>The right edge: split or vertical.</summary>
        SplitOrVertical = 2,
    }

    /// <summary>
    /// Append symbol <paramref name="s"/> of the <paramref name="nsyms"/>-symbol CDF at <paramref name="cdf"/> of the decoder's context layout
    /// (Decoder.Av1ContextLayout), whose probabilities the range coder has and adapts. <paramref name="edge"/>: a split at the picture's edge.
    /// </summary>
    public static void Named(ArrayView<int> sym, long slotBase, ref int n, int s, int cdf, int nsyms, Edge edge = Edge.None)
    {
        n++;
        sym[slotBase + n] = NamedEntry(s, cdf, nsyms) | ((int)edge << 23);
    }

    /// <summary>The entry <see cref="Named"/> appends.</summary>
    public static int NamedEntry(int s, int cdf, int nsyms) => NamedFlag | cdf | (s << 14) | (nsyms << 18);

    /// <summary>The entry of one run of 1 to <see cref="MaxRunBits"/> raw bits.</summary>
    public static int BitsEntry(int bits, int count) => unchecked((int)0x80000000) | (count << 24) | bits;

    /// <summary>
    /// Append <paramref name="count"/> raw bits of <paramref name="value"/> (most significant first, what
    /// <see cref="Av1RangeEncoderGpu.EncodeBits"/> takes), in runs of at most <see cref="MaxRunBits"/>.
    /// </summary>
    public static void Bits(ArrayView<int> sym, long slotBase, ref int n, uint value, int count)
    {
        while (count > 0)
        {
            int take = count > MaxRunBits ? MaxRunBits : count;
            int shift = count - take;
            int bits = (int)((value >> shift) & ((1u << take) - 1u));
            n++;
            sym[slotBase + n] = BitsEntry(bits, take);
            count = shift;
        }
    }

    private static int Probability(ArrayView<int> ctx, int at, int s) => (s > 0 ? ctx[at + s - 1] : Av1RangeEncoderGpu.CdfProbTop) - ctx[at + s];

    /// <summary>
    /// Code one raw or <see cref="Named"/> entry with the CDFs at <paramref name="ctxAt"/> of <paramref name="ctx"/>; <paramref name="update"/> 1: the
    /// symbol's CDF then adapts as the decoder's does (Decoder.Av1SymbolGpu.ReadSymbol). One call of the coder for every kind of entry: shader compilers
    /// inline each.
    /// </summary>
    public static void Encode(ref Av1RangeEncoderGpuState re, ArrayView<byte> outBuf, int entry, ArrayView<int> ctx, int ctxAt, int update)
    {
        bool raw = entry < 0;
        int left = raw ? (entry >> 24) & 31 : 1;
        while (left > 0)
        {
            left--;
            int below, at, units;   // the inverse CDF below the symbol and at it, and the symbols after it
            if (raw)
            {
                // a bit of probability one half: symbol 0 or 1 of the CDF { 16384, 0 }
                int bit = (entry >> left) & 1;
                below = bit != 0 ? 16384 : Av1RangeEncoderGpu.CdfProbTop;
                at = bit != 0 ? 0 : 16384;
                units = 1 - bit;
            }
            else
            {
                int cdf = ctxAt + (entry & 0x3FFF), s = (entry >> 14) & 15, nsyms = (entry >> 18) & 31, edge = (entry >> 23) & 3;
                if (edge != 0)
                {
                    // the split's part of both choices: SPLIT 3, HORZ_A 4, VERT_A 6, and VERT 2, VERT_B 7, VERT_4 9 or HORZ 1, HORZ_B 5, HORZ_4 8
                    int own = edge == (int)Edge.SplitOrHorizontal ? 1 : 0;
                    below = Probability(ctx, cdf, 3) + Probability(ctx, cdf, 4) + Probability(ctx, cdf, 6)
                        + Probability(ctx, cdf, 1 + own) + Probability(ctx, cdf, 5 + own * 2) + Probability(ctx, cdf, 8 + own);
                    at = 0;
                    units = 0;
                }
                else
                {
                    below = s > 0 ? ctx[cdf + s - 1] : Av1RangeEncoderGpu.CdfProbTop;
                    at = ctx[cdf + s];
                    units = nsyms - 1 - s;
                    if (update != 0)
                    {
                        int count = ctx[cdf + nsyms], rate = 4 + (count >> 4) + (nsyms > 3 ? 1 : 0);
                        for (int i = 0; i < nsyms - 1; i++)
                        {
                            int p = ctx[cdf + i];
                            ctx[cdf + i] = i < s ? p + ((32768 - p) >> rate) : p - (p >> rate);
                        }
                        if (count < 32) ctx[cdf + nsyms] = count + 1;
                    }
                }
            }
            Av1RangeEncoderGpu.EncodeShifted(ref re, outBuf, (uint)(below >> Av1RangeEncoderGpu.EcProbShift), (uint)(at >> Av1RangeEncoderGpu.EcProbShift), (uint)units);
        }
    }

    /// <summary>Code one entry with the range coder.</summary>
    public static void Encode(ref Av1RangeEncoderGpuState re, ArrayView<byte> outBuf, int entry)
    {
        if (entry < 0)
        {
            int count = (entry >> 24) & 31;
            for (int i = count - 1; i >= 0; i--)
                Av1RangeEncoderGpu.EncodeBoolQ15(ref re, outBuf, (entry >> i) & 1, 16384u);
        }
        else
        {
            Av1RangeEncoderGpu.EncodeShifted(ref re, outBuf,
                (uint)(entry & 1023), (uint)((entry >> 10) & 1023), (uint)((entry >> 20) & 31));
        }
    }
}

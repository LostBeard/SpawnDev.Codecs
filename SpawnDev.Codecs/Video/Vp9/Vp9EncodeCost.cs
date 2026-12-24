// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// What a VP9 encoder's choices cost: prices in 1/512 bit from the frame's probabilities (tables: Vp9EncT), and the levels of a
// transform block by squared error + lambda * bits. The error is the coefficients', in the transforms' scale (64 times the pixels').

using ILGPU;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9EncodeCost
{
    /// <summary>The price of a bool with probability <paramref name="prob"/> for 0.</summary>
    public static int Bit(ArrayView<int> t, int bit, int prob) => t[Vp9EncT.BitCost + (bit != 0 ? 256 - prob : prob)];

    /// <summary>The price of an intra mode: its path in vp9_intra_mode_tree with the 9 probabilities at <paramref name="probs"/>, of the tables on key frames.</summary>
    public static int Mode(ArrayView<int> t, ArrayView<int> ctx, int probs, bool key, int mode)
    {
        int bits = t[Vp9EncT.ModeTok + mode * 2], price = 0, node = 0;
        for (int k = t[Vp9EncT.ModeTok + mode * 2 + 1] - 1; k >= 0; k--)
        {
            int bit = (bits >> k) & 1, at = probs + (node >> 1), p;
            if (key) p = t[at];
            else p = ctx[at];
            price += Bit(t, bit, p);
            node = t[Vp9T.IntraModeTree + node + bit];
        }
        return price;
    }

    /// <summary>The price of transform size <paramref name="tx"/> in a block whose largest is <paramref name="maxTx"/> (read_selected_tx_size), context <paramref name="c"/>.</summary>
    public static int TxSize(ArrayView<int> t, ArrayView<int> ctx, int maxTx, int c, int tx)
    {
        int probs = maxTx == 1 ? Vp9Ctx.Tx8 + c : maxTx == 2 ? Vp9Ctx.Tx16 + c * 2 : Vp9Ctx.Tx32 + c * 3, price = 0;
        for (int k = 0; k < maxTx; k++)
            if (tx >= k) price += Bit(t, tx > k ? 1 : 0, ctx[probs + k]);
        return price;
    }

    /// <summary>
    /// The price of the partitions a block of a 16x16 position opens, that position's node and its own. The context is made from the blocks above and left of it
    /// (<paramref name="above"/>, <paramref name="left"/>: their mode info records, -1: none).
    /// </summary>
    public static int Partitions(ArrayView<int> t, ArrayView<int> ctx, ArrayView<int> mi, bool key, int bsize, int above, int left, int miRow, int miCol, int miRows, int miCols)
    {
        int own = Vp9BlockSymbols.PartitionOf(t, bsize, out int level), price = 0;
        for (int node = 1; node >= level; node--)
            if (((miRow | miCol) & ((1 << node) - 1)) == 0) price += Partition(t, ctx, mi, key, node, node == level ? own : 3, above, left, miRow, miCol, miRows, miCols);
        return price;
    }

    /// <summary>The price of a <paramref name="partition"/> (NONE 0, HORZ 1, VERT 2, SPLIT 3) of the node of 8 &lt;&lt; <paramref name="node"/> pixels at the position.</summary>
    public static int Partition(ArrayView<int> t, ArrayView<int> ctx, ArrayView<int> mi, bool key, int node, int partition, int above, int left, int miRow, int miCol,
        int miRows, int miCols)
    {
        int aboveSize = 0, leftSize = 0, price = 0, half = (1 << node) >> 1;
        if (above >= 0) aboveSize = t[Vp9T.PartitionContextLookup + mi[above * Vp9Mi.Stride + Vp9Mi.SbType] * 2];
        if (left >= 0) leftSize = t[Vp9T.PartitionContextLookup + mi[left * Vp9Mi.Stride + Vp9Mi.SbType] * 2 + 1];
        for (int k = 0; k < 3; k++)
        {
            int at = (node * 4 + ((leftSize >> node) & 1) * 2 + ((aboveSize >> node) & 1)) * 3 + k, p;
            int bit = Vp9BlockSymbols.PartitionBit(partition, k, miRow + half < miRows, miCol + half < miCols);
            if (key) p = t[Vp9T.KfPartitionProbs + at];
            else p = ctx[Vp9Ctx.Partition + at];
            if (bit >= 0) price += Bit(t, bit, p);
        }
        return price;
    }

    /// <summary>
    /// How a block's references are coded: -1 in a frame where every block has one, 0: it has one where others may have two, 1 or 2: it has two, the one all such blocks
    /// have and the first or second of the others (<see cref="Vp9IArg.Compound"/>).
    /// </summary>
    public static int Pair(ArrayView<int> a, int reference, int second)
    {
        int always = a[Vp9IArg.Compound], pair = always != 0 ? 0 : -1;
        if (always != 0 & second > Vp9Mi.IntraFrame) pair = (reference == always ? second : reference) == a[Vp9IArg.CompoundOther + 1] ? 2 : 1;
        return pair;
    }

    /// <summary>
    /// The vectors a decoder is likely to predict one into <paramref name="reference"/> from: those of the blocks <paramref name="left"/> and <paramref name="above"/>
    /// (records, -1: none), of that reference first; 0 where there is none.
    /// </summary>
    private static void Around(ArrayView<int> mi, int reference, int above, int left, out int first, out int second)
    {
        int nearest = 0, near = 0;
        for (int k = 0; k < 4; k++)   // the blocks with another reference, then those with this one: the last vector is the first candidate
        {
            int block = (k & 1) == 0 ? left : above;
            if (block >= 0)
            {
                int b = block * Vp9Mi.Stride;
                bool other = mi[b + Vp9Mi.Ref1] == reference, same = other | mi[b + Vp9Mi.Ref0] == reference;
                if (mi[b + Vp9Mi.Ref0] > Vp9Mi.IntraFrame & same == k > 1)
                {
                    near = nearest;
                    nearest = mi[b + (other ? Vp9Mi.Mv1 : Vp9Mi.Mv0)];
                }
            }
        }
        first = nearest;
        second = near;
    }

    /// <summary>
    /// About what an inter block with the vector <paramref name="mv"/> into <paramref name="reference"/> costs besides partition, skip flag and coefficients: its reference,
    /// its mode, its <paramref name="filter"/> (-1: the frame has one filter; its context as if the blocks around had different ones), the vector. Which vectors
    /// a decoder predicts is only known once every block is chosen; here those of the blocks above and left of it (records, -1: none), of the same reference first.
    /// <paramref name="tried"/>: every block has this reference for now, to see where it is good; the price is that among blocks of LAST. <paramref name="pair"/>
    /// (<see cref="Pair"/>) above 0: the block has the reference <paramref name="reference1"/> too, with the vector <paramref name="mv1"/>. What says so is priced in the
    /// middle contexts. <paramref name="eighths"/>: the frame's vectors can have eighths of a pixel (allow_high_precision_mv). <paramref name="block"/>: of a block below 8x8 where its
    /// record starts in <paramref name="mi"/>: it has a mode, and maybe a vector, for each of its parts; -1: the block is larger.
    /// </summary>
    public static int InterMode(ArrayView<int> t, ArrayView<int> ctx, ArrayView<int> mi, int reference, int reference1, int pair, bool tried, int mv, int mv1, int filter,
        int above, int left, bool eighths, int block = -1)
    {
        int zeros = 0, inters = 0, lasts = 0, goldens = 0;
        for (int k = 0; k < 2; k++)
        {
            int beside = k == 0 ? left : above, other = Vp9Mi.IntraFrame;
            if (beside >= 0) other = mi[beside * Vp9Mi.Stride + Vp9Mi.Ref0];
            if (other > Vp9Mi.IntraFrame)
            {
                if (mi[beside * Vp9Mi.Stride + Vp9Mi.Mv0] == 0) zeros++;
                inters++;
                if (tried | other == Vp9Mi.LastFrame) lasts++;
                else if (other == Vp9Mi.GoldenFrame) goldens++;
            }
        }
        Around(mi, reference, above, left, out int first, out int second);
        int first1 = 0, second1 = 0;
        if (pair > 0) Around(mi, reference1, above, left, out first1, out second1);
        int around = (above >= 0 ? 1 : 0) + (left >= 0 ? 1 : 0), intras = around - inters, others = inters - lasts;
        // vp9_get_pred_context_single_ref_p1 and _p2, for blocks with one reference
        int c1 = inters == 0 ? 2 : (inters == 1 ? 4 : 2) * lasts;
        int c2 = others == 0 ? (around == 2 & inters > 0 ? 3 : 2) : (others == 1 ? 4 : 2) * goldens;
        // BOTH_ZERO 0, ZERO_PLUS_PREDICTED 1, BOTH_PREDICTED 2, INTRA_PLUS_NON_INTRA 5, BOTH_INTRA 6; the tree: ZERO 0, NEAREST 10, NEAR 110, NEW 111
        int p = Vp9Ctx.InterMode + (intras > 0 ? 4 + intras : 2 - zeros) * 3;
        int price = Bit(t, 1, ctx[Vp9Ctx.IntraInter]);
        if (pair >= 0) price += Bit(t, pair > 0 ? 1 : 0, ctx[Vp9Ctx.CompInter + 1]);
        if (pair > 0) price += Bit(t, pair - 1, ctx[Vp9Ctx.CompRef + 2]);
        else
        {
            price += Bit(t, reference != Vp9Mi.LastFrame ? 1 : 0, ctx[Vp9Ctx.SingleRef + c1 * 2]);   // LAST 0, GOLDEN 10, ALTREF 11
            if (reference != Vp9Mi.LastFrame) price += Bit(t, reference != Vp9Mi.GoldenFrame ? 1 : 0, ctx[Vp9Ctx.SingleRef + c2 * 2 + 1]);
        }
        for (int k = 0; k < 2; k++)   // EIGHTTAP 0, SMOOTH 10, SHARP 11
            if (filter >= k) price += Bit(t, filter > k ? 1 : 0, ctx[Vp9Ctx.SwitchableInterp + Vp9Mi.SwitchableFilters * 2 + k]);
        for (int j = 0; j < (block < 0 ? 1 : 4); j++)
        {
            int own = mv, nearest = first, near = second;
            bool starts = true;
            if (block >= 0)
            {
                starts = Vp9BlockSymbols.PartStarts(mi[block + Vp9Mi.SbType], j);
                own = mi[block + Vp9Mi.BmiMv0 + j];
                Vp9BlockSymbols.PartCandidates(mi, block + Vp9Mi.BmiMv0, j, first, second, out nearest, out near);
            }
            // both vectors are of the same mode; mv1 and its candidates are 0 for a block with one reference
            int depth = own == 0 & mv1 == 0 ? 0 : own == nearest & mv1 == first1 ? 1 : own == near & mv1 == second1 ? 2 : 3;
            for (int k = 0; k < (starts ? 3 : 0); k++)
                if (depth >= k) price += Bit(t, depth > k ? 1 : 0, ctx[p + k]);
            for (int r = 0; r < (!starts | depth < 3 ? 0 : pair > 0 ? 2 : 1); r++)
            {
                int to = r == 0 ? own : mv1, from = r == 0 ? first : first1;
                int dRow = Vp9ParseKernels.MvRow(to) - Vp9ParseKernels.MvRow(from), dCol = Vp9ParseKernels.MvCol(to) - Vp9ParseKernels.MvCol(from);
                int joint = (dRow != 0 ? 2 : 0) | (dCol != 0 ? 1 : 0);
                for (int k = 0; k < 3; k++)
                    if (joint >= k) price += Bit(t, joint > k ? 1 : 0, ctx[Vp9Ctx.MvJoints + k]);
                for (int k = 0; k < 2; k++)
                    if ((joint & (2 >> k)) != 0) price += VectorComponent(t, ctx, k, k == 0 ? dRow : dCol, eighths & Vp9ParseKernels.UseMvHp(from));
            }
        }
        return price;
    }

    /// <summary>What <see cref="Vp9BlockSymbols"/> writes for a component (0 row, 1 column) of a vector difference that is not 0, its last bit if it is <paramref name="fine"/>.</summary>
    private static int VectorComponent(ArrayView<int> t, ArrayView<int> ctx, int component, int v, bool fine)
    {
        int comp = Vp9Ctx.MvComp + component * Vp9Ctx.MvCompStride, z = (v < 0 ? -v : v) - 1, c = Vp9BlockSymbols.MvClass(z);
        int o = z - (c != 0 ? 2 << (c + 2) : 0), d = o >> 3, fraction = (o >> 1) & 3;
        int price = Bit(t, v < 0 ? 1 : 0, ctx[comp + Vp9Ctx.MvSign]);
        int bits = t[Vp9EncT.ClassTok + c * 2], node = 0;
        for (int i = t[Vp9EncT.ClassTok + c * 2 + 1] - 1; i >= 0; i--)
        {
            int bit = (bits >> i) & 1;
            price += Bit(t, bit, ctx[comp + Vp9Ctx.MvClasses + (node >> 1)]);
            node = t[Vp9T.MvClassTree + node + bit];
        }
        for (int i = 0; i < (c == 0 ? 1 : c); i++) price += Bit(t, (d >> i) & 1, ctx[comp + (c == 0 ? Vp9Ctx.MvClass0 : Vp9Ctx.MvBits + i)]);
        int fp = comp + (c == 0 ? Vp9Ctx.MvClass0Fp + d * 3 : Vp9Ctx.MvFp);
        for (int k = 0; k < 3; k++)
            if (fraction >= k) price += Bit(t, fraction > k ? 1 : 0, ctx[fp + k]);
        if (fine) price += Bit(t, o & 1, ctx[comp + (c == 0 ? Vp9Ctx.MvClass0Hp : Vp9Ctx.MvHp)]);
        return price;
    }

    /// <summary>What a lossless frame's block without its levels costs: more than any other choice, also as the sum of a 64x64 block's 384 transform blocks.</summary>
    private const long Never = 1L << 50;

    /// <summary>
    /// A transform block's residual (4 &lt;&lt; <paramref name="tx"/> pixels a side, raster) to coefficients at the start of <paramref name="coefs"/>, which has two work areas for
    /// blocks up to 16x16 after its first 256 ints. <paramref name="type"/>: the decoder's transform type (0 DCT_DCT .. 3 ADST_ADST). <paramref name="lossless"/>: the 4x4
    /// Walsh-Hadamard transform, which has only DCT_DCT's place: every coefficient is a whole level * the step 4 of quantizer 0, and those levels give the residual back exactly.
    /// </summary>
    public static void Forward(ArrayView<short> residual, ArrayView<int> coefs, int tx, int type, bool lossless)
    {
        if (lossless)
        {
            for (int i = 0; i < 16; i++) coefs[i] = residual[i];
            Vp9ForwardWht4x4Gpu.TransformInPlace(coefs, 0);
        }
        else Av1ForwardTypedGpu.Forward2d(residual, coefs, 0, 256, 512, 4 << tx, 4 << tx, (type & 1) != 0, type >= 2);
    }

    /// <summary>
    /// A transform block's coefficients (at the start of <paramref name="coefs"/>, raster order) to levels in place; returns what they cost. In scan order each level is
    /// the rounded one or the one below it, whichever costs less where it is (what it does to the contexts after it is not looked at), and the block ends where that costs
    /// least, also at the start: no levels. The coefficients are 8 times the orthonormal transform's at every size, also at 32x32, where VP9's are half of that and a level stands for
    /// half of level * step: the same level. <paramref name="model"/>: transform size * 4 + chroma * 2 + inter; <paramref name="start"/>: the first coefficient's context.
    /// </summary>
    /// <param name="depth">The samples' bits, 8, 10 or 12: how large a coefficient a decoder has to hold.</param>
    /// <param name="lossless">Every level stays as it is, and leaving them out is no choice for the caller either. The dead zone and the rounding must be 0.</param>
    /// <param name="eob">The tokens to code: up to the last nonzero level in scan order.</param>
    /// <param name="nothing">The squared error with every level 0; in a lossless frame, if there are any, <see cref="Never"/>.</param>
    public static long Levels(ArrayView<int> coefs, ArrayView<int> ctx, ArrayView<int> t, int tx, int scan, int model, int start, int dcQ, int acQ,
        int zbinQ7, int roundQ7, long lambda, int depth, bool lossless, out int eob, out long nothing)
    {
        // a decoder's coefficients have 8 bits more than the samples, with their sign; levels are kept in 16
        int count = 16 << (2 * tx), limit = ((tx == 3 ? 65536 : 32768) << (depth - 8)) - 1;
        int probs = Vp9Ctx.Coef + model * 108, last = 0;
        // The sum of squares of numbers below 2^20 (12 bits: 4095 * 32 * 8), in three parts that each fit 32 bits: with x = 1024 h + l, x^2 = 2^20 h^2 + 2^11 h l + l^2
        int high = 0, middle = 0, low = 0;
        for (int c = 0; c < count; c++)   // every scan starts with the DC
        {
            int q = c == 0 ? dcQ : acQ, v = coefs[t[scan + c] & 1023], magnitude = v < 0 ? -v : v, h = magnitude >> 10, l = magnitude & 1023;
            high += h * h;
            middle += h * l;
            low += l * l;
            if (magnitude * 128 >= zbinQ7 * q & magnitude + ((roundQ7 * q) >> 7) >= q) last = c + 1;   // LevelOf is not 0
        }
        long zero = ((long)high << 20) + ((long)middle << 11) + low;
        // the tokens' price and the error the levels take away, up to here; the cheapest end so far, its cost without `zero`
        long saved = 0, best = long.MaxValue;
        int price = 0, end = 0;
        bool check = true;   // a block can end here: the level before is not 0
        for (int c = 0; c <= last; c++)
        {
            int entry = 0, at = 0, more = 0, stop = 0;   // no end-of-block symbol where the block is full
            if (c < count)
            {
                entry = t[scan + c];
                int context = start;
                if (c > 0) context = (1 + Vp9BlockSymbols.Energy(coefs[(entry >> 10) & 1023]) + Vp9BlockSymbols.Energy(coefs[entry >> 20])) >> 1;
                at = probs + (Vp9ParseKernels.CoefBand(tx, c) * 6 + context) * 3;
                int p0 = ctx[at];
                stop = t[Vp9EncT.BitCost + p0];
                more = t[Vp9EncT.BitCost + 256 - p0];
            }
            if (check & (!lossless | c == last))
            {
                long ended = ((lambda * (price + stop)) >> 9) - saved;
                if (ended < best)
                {
                    best = ended;
                    end = c;
                }
            }
            if (c < last)
            {
                int j = entry & 1023, q = c == 0 ? dcQ : acQ, v = coefs[j], magnitude = v < 0 ? -v : v;
                int level = Vp9ForwardQuantizerGpu.LevelOf(magnitude, q, zbinQ7, roundQ7, limit);
                bool clamped = level > Vp9EncT.MaxMagnitude;   // 12 bits with the finest steps, and transforms of 32x32
                if (clamped) level = Vp9EncT.MaxMagnitude;
                int token = Token(ctx, t, at, level);
                if (level > 0)
                {
                    int off = magnitude - level * q;
                    if (!lossless & !clamped)
                    {
                        int below = Token(ctx, t, at, level - 1);
                        // (off + q)^2 - off^2: the error the lower level adds
                        if (((lambda * (token - below)) >> 9) > (long)q * (2 * off + q))
                        {
                            level--;
                            token = below;
                        }
                    }
                    int value = level * q;
                    saved += (long)value * (2 * magnitude - value);   // magnitude^2 - (magnitude - value)^2
                }
                price += token;
                if (check) price += more;
                check = level != 0;
                coefs[j] = v < 0 ? -level : level;
            }
        }
        for (int c = end; c < count; c++) coefs[t[scan + c] & 1023] = 0;
        eob = end;
        nothing = lossless & last > 0 ? Never : zero;
        return zero + best;
    }

    /// <summary>The price of the token <see cref="Vp9BlockSymbols"/> writes for a level of this <paramref name="magnitude"/>, with the three probabilities at <paramref name="at"/>, without the end-of-block check.</summary>
    private static int Token(ArrayView<int> ctx, ArrayView<int> t, int at, int magnitude)
    {
        int p1 = ctx[at + 1], pivot = ctx[at + 2], price = t[Vp9EncT.BitCost + (magnitude != 0 ? 256 - p1 : p1)];
        if (magnitude > 0) price += t[Vp9EncT.BitCost + (magnitude > 1 ? 256 - pivot : pivot)] + t[Vp9EncT.ValueCost + magnitude];
        if (magnitude > 1) price += t[Vp9EncT.TokenCost + pivot * 9 + Vp9BlockSymbols.TokenOf(magnitude) - 2];
        return price;
    }
}

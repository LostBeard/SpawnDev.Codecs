// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// What a VP9 encoder's choices cost: prices in 1/512 bit from the frame's probabilities (tables: Vp9EncT), and the levels of a
// transform block by squared error + lambda * bits. The error is the coefficients', in the transforms' scale (64 times the pixels').

using ILGPU;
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
    /// A transform block's coefficients (at the start of <paramref name="coefs"/>, raster order) to levels in place; returns what they cost. All of them become 0
    /// when that costs no more. <paramref name="model"/>: transform size * 4 + chroma * 2 + inter; <paramref name="start"/>: the first coefficient's context.
    /// </summary>
    /// <param name="eob">The tokens to code: up to the last nonzero level in scan order.</param>
    /// <param name="nothing">The squared error with every level 0.</param>
    public static long Levels(ArrayView<int> coefs, ArrayView<int> ctx, ArrayView<int> t, int tx, int scan, int model, int start, int dcQ, int acQ,
        int zbinQ7, int roundQ7, long lambda, out int eob, out long nothing)
    {
        int count = 16 << (2 * tx);
        long error = 0, zero = 0;
        for (int j = 0; j < count; j++)
        {
            int q = j == 0 ? dcQ : acQ, v = coefs[j], magnitude = v < 0 ? -v : v;
            int level = Vp9ForwardQuantizerGpu.LevelOf(magnitude, q, zbinQ7, roundQ7);
            int off = magnitude - level * q;   // at most 32768: the squares fit an int
            error += off * off;
            zero += magnitude * magnitude;
            coefs[j] = v < 0 ? -level : level;
        }
        int end = 0;
        for (int j = 0; j < count; j++)
            if (coefs[t[scan + j] & 1023] != 0) end = j + 1;
        long cost = error + ((lambda * Tokens(coefs, ctx, t, tx, scan, model, start, end)) >> 9);
        long none = zero + ((lambda * Bit(t, 0, ctx[Vp9Ctx.Coef + model * 108 + start * 3])) >> 9);   // the end-of-block symbol alone
        bool drop = end > 0 & none <= cost;
        if (drop)
        {
            for (int j = 0; j < count; j++) coefs[j] = 0;
            end = 0;
            cost = none;
        }
        eob = end;
        nothing = zero;
        return cost;
    }

    /// <summary>The price of the tokens <see cref="Vp9BlockSymbols"/> writes for a transform block, its levels at the start of <paramref name="levels"/>.</summary>
    private static int Tokens(ArrayView<int> levels, ArrayView<int> ctx, ArrayView<int> t, int tx, int scan, int model, int start, int eob)
    {
        int n = 16 << (2 * tx), probs = Vp9Ctx.Coef + model * 108, price = 0;
        int last = eob < n ? eob : n - 1;   // the end-of-block symbol, unless the block is full
        bool check = true;
        for (int c = 0; c <= last; c++)
        {
            int entry = t[scan + c], context = start;
            if (c > 0) context = (1 + Vp9BlockSymbols.Energy(levels[(entry >> 10) & 1023]) + Vp9BlockSymbols.Energy(levels[entry >> 20])) >> 1;
            int at = probs + (Vp9ParseKernels.CoefBand(tx, c) * 6 + context) * 3;
            bool more = c < eob;
            int m = 0, p0 = ctx[at], p1 = ctx[at + 1], pivot = ctx[at + 2];
            if (more) m = levels[entry & 1023];
            if (m < 0) m = -m;
            if (check) price += t[Vp9EncT.BitCost + (more ? 256 - p0 : p0)];
            if (more) price += t[Vp9EncT.BitCost + (m != 0 ? 256 - p1 : p1)];
            if (m > 0) price += t[Vp9EncT.BitCost + (m > 1 ? 256 - pivot : pivot)] + t[Vp9EncT.ValueCost + (m < Vp9EncT.MaxMagnitude ? m : Vp9EncT.MaxMagnitude)];
            if (m > 1) price += t[Vp9EncT.TokenCost + pivot * 9 + Vp9BlockSymbols.TokenOf(m) - 2];
            check = m != 0;
        }
        return price;
    }
}

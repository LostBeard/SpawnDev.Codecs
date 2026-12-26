// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The VP9 encoder's constant table: the decoder's parse tables (Vp9PScan.Tables: every tree, scan and default probability),
// then what an encoder needs besides them: the tokens of the intra mode tree and the prices of symbols, in 1/512 bit.

using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>Offsets in the VP9 encoder's constant table (<see cref="Tables"/>).</summary>
internal static class Vp9EncT
{
    /// <summary>vp9_intra_mode_tree tokens, per mode (10): the path's bits (first decision in the highest bit) and its length.</summary>
    public const int ModeTok = Vp9PScan.TotalInts;
    /// <summary>The price of a 0 coded with probability p, for p = 0 .. 256 (0 counts as 1); of a 1: the entry of 256 - p.</summary>
    public const int BitCost = ModeTok + 20;
    /// <summary>Per pivot probability (256) the price of each token under it, TWO .. CATEGORY6: its path in vp9_coef_con_tree.</summary>
    public const int TokenCost = BitCost + 257;
    /// <summary>Per magnitude (0 .. <see cref="MaxMagnitude"/>) the price of what follows its token: the extra bits and the sign.</summary>
    public const int ValueCost = TokenCost + 256 * 9;
    /// <summary>The largest level the encoder keeps (as a short). 8-bit samples have none above 16383, and their category 6 token holds 67 + 2^14 - 1.</summary>
    public const int MaxMagnitude = short.MaxValue;
    /// <summary>vp9_mv_class_tree tokens, per class (11), as <see cref="ModeTok"/>.</summary>
    public const int ClassTok = ValueCost + MaxMagnitude + 1;
    /// <summary>16384 cos(m pi / 64), m = 0 .. 127 (<see cref="Vp9LargeBlockKernels"/>).</summary>
    public const int Cosine = ClassTok + 22;
    /// <summary>libvpx inv_map_table: what the index of a probability's change stands for (<see cref="Vp9ProbabilityUpdate"/>).</summary>
    public const int InvMap = Cosine + 128;
    public const int TotalInts = InvMap + 254;

    /// <summary>The whole table (built once).</summary>
    public static readonly int[] Tables = Build();

    private static int[] Build()
    {
        var all = new int[TotalInts];
        Array.Copy(Vp9PScan.Tables, all, Vp9PScan.TotalInts);
        Vp9EArg.BuildTokens(all, Vp9T.IntraModeTree, ModeTok);
        Vp9EArg.BuildTokens(all, Vp9T.MvClassTree, ClassTok);
        for (int k = 0; k < 254; k++) all[InvMap + k] = Vp9DecoderTables.InvMapTable[k];
        for (int m = 0; m < 128; m++) all[Cosine + m] = (int)Math.Round(16384 * Math.Cos(m * Math.PI / 64));
        for (int p = 0; p <= 256; p++) all[BitCost + p] = (int)Math.Round(-512 * Math.Log2(Math.Max(1, p) / 256.0));
        int Bit(int bit, int prob) => all[BitCost + (bit != 0 ? 256 - prob : prob)];
        void Walk(int pivot, int node, int cost)
        {
            for (int bit = 0; bit < 2; bit++)
            {
                int next = all[Vp9PScan.CoefConTree + node + bit], c = cost + Bit(bit, all[Vp9T.Pareto8Full + (pivot - 1) * 8 + (node >> 1)]);
                if (next <= 0) all[TokenCost + pivot * 9 + -next - 2] = c;
                else Walk(pivot, next, c);
            }
        }
        for (int pivot = 1; pivot < 256; pivot++) Walk(pivot, 0, 0);
        for (int m = 1; m <= MaxMagnitude; m++)
        {
            int cost = 512;   // the sign, at 128
            if (m > 1)
            {
                int info = all[Vp9PScan.TokenInfo + Vp9BlockSymbols.TokenOf(m)], bits = (info >> 10) & 15, extra = m - ((info >> 3) & 127);
                for (int k = 0; k < bits; k++) cost += Bit((extra >> (bits - 1 - k)) & 1, all[(info >> 14) + k]);
                // Above 8 bits category 6 has 2 or 4 bits more in front, at probability 255: a set one costs 8 bits. Clear ones cost 1/85 bit each, which is left out here
                if (extra >> bits != 0) cost += Bit(1, 255);
            }
            all[ValueCost + m] = cost;
        }
        return all;
    }
}

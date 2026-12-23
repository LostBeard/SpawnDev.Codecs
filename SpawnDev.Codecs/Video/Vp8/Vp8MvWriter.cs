// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// The VP8 encoder's motion vector coding (RFC 6386 section 17, libvpx encodemv.c vp8_encode_motion_vector /
// encode_mvcomponent), GPU-callable: the exact inverse of the decoder's Vp8FullModeKernel.ReadMvComponent, on the same
// probability layout (Vp8FullContext.Mv: per component is_short, sign, 7 short-tree, 10 long-bit probabilities).

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Writes VP8 motion vectors as bool decisions (<see cref="Vp8DecisionList"/>; see the file header).</summary>
internal static class Vp8MvWriter
{
    /// <summary>
    /// A NEWMV vector (<see cref="Vp8MvRecord"/> packing, eighth pixels: even) relative to <paramref name="best"/> (libvpx
    /// best_mv): the row difference, then the column difference, each halved (quarter pixels), with the component
    /// probabilities in the adaptive slots <paramref name="slot"/> .. (row) and slot + <see cref="Vp8FullContext.MvComponent"/> .. (column).
    /// </summary>
    public static void WriteMv(ArrayView<short> list, ref long pos, int slot, int mv, int best)
    {
        WriteComponent(list, ref pos, slot, (Vp8MvRecord.Row(mv) - Vp8MvRecord.Row(best)) >> 1);
        WriteComponent(list, ref pos, slot + Vp8FullContext.MvComponent, (Vp8MvRecord.Col(mv) - Vp8MvRecord.Col(best)) >> 1);
    }

    /// <summary>
    /// One component <paramref name="v"/> (quarter pixels, |v| &lt; 1024) with its probabilities in the adaptive slots <paramref name="pb"/> .. (<see cref="Vp8DecisionList.PutAdaptive"/>): short
    /// (|v| &lt; 8) through vp8_small_mvtree, long as bits 0..2, 9..4, then bit 3 unless the others leave it implicit; the sign
    /// for a non-zero value.
    /// </summary>
    public static void WriteComponent(ArrayView<short> list, ref long pos, int pb, int v)
    {
        int x = v < 0 ? -v : v;
        if (x < 8)
        {
            Vp8DecisionList.PutAdaptive(list, ref pos, 0, pb + 0);
            // vp8_small_mvtree {2, 8, 4, 6, -0, -1, -2, -3, 10, 12, -4, -5, -6, -7} on the probabilities at pb + 2
            int p = pb + 2;
            int high = x >> 2, mid = (x >> 1) & 1, low = x & 1;
            Vp8DecisionList.PutAdaptive(list, ref pos, high, p + 0);
            Vp8DecisionList.PutAdaptive(list, ref pos, mid, p + (high == 0 ? 1 : 4));
            Vp8DecisionList.PutAdaptive(list, ref pos, low, p + (high == 0 ? (mid == 0 ? 2 : 3) : (mid == 0 ? 5 : 6)));
            if (x == 0) return;   // no sign bit
        }
        else
        {
            Vp8DecisionList.PutAdaptive(list, ref pos, 1, pb + 0);
            for (int i = 0; i < 3; i++) Vp8DecisionList.PutAdaptive(list, ref pos, (x >> i) & 1, pb + 9 + i);
            for (int i = 9; i > 3; i--) Vp8DecisionList.PutAdaptive(list, ref pos, (x >> i) & 1, pb + 9 + i);
            // bit 3 is implicit (1) when no bit above it is set
            if ((x & 0xFFF0) != 0) Vp8DecisionList.PutAdaptive(list, ref pos, (x >> 3) & 1, pb + 9 + 3);
        }
        Vp8DecisionList.PutAdaptive(list, ref pos, v < 0 ? 1 : 0, pb + 1);
    }

    /// <summary>What <see cref="WriteMv"/> costs in 1/256 bits (<paramref name="cost"/>: a bool's by its probability of a 0, vp8_prob_cost).</summary>
    public static int MvCost(ArrayView<int> cost, ArrayView<byte> ctx, int mvAt, int mv, int best)
        => ComponentCost(cost, ctx, mvAt, (Vp8MvRecord.Row(mv) - Vp8MvRecord.Row(best)) >> 1)
            + ComponentCost(cost, ctx, mvAt + Vp8FullContext.MvComponent, (Vp8MvRecord.Col(mv) - Vp8MvRecord.Col(best)) >> 1);

    /// <summary>What <see cref="WriteComponent"/> costs in 1/256 bits: its walk, priced.</summary>
    private static int ComponentCost(ArrayView<int> cost, ArrayView<byte> ctx, int pb, int v)
    {
        int x = v < 0 ? -v : v, c;
        if (x < 8)
        {
            int p = pb + 2;
            int high = x >> 2, mid = (x >> 1) & 1, low = x & 1;
            c = Bit(cost, ctx[pb + 0], 0) + Bit(cost, ctx[p + 0], high) + Bit(cost, ctx[p + (high == 0 ? 1 : 4)], mid)
                + Bit(cost, ctx[p + (high == 0 ? (mid == 0 ? 2 : 3) : (mid == 0 ? 5 : 6))], low);
        }
        else
        {
            c = Bit(cost, ctx[pb + 0], 1);
            for (int i = 0; i < 10; i++)
                if ((i != 3) | ((x & 0xFFF0) != 0)) c += Bit(cost, ctx[pb + 9 + i], (x >> i) & 1);
        }
        return x == 0 ? c : c + Bit(cost, ctx[pb + 1], v < 0 ? 1 : 0);
    }

    private static int Bit(ArrayView<int> cost, int p, int bit) => cost[bit != 0 ? 256 - p : p];
}

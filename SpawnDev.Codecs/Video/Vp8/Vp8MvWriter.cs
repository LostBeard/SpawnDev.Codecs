// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// The VP8 encoder's motion vector coding (RFC 6386 section 17, libvpx encodemv.c vp8_encode_motion_vector /
// encode_mvcomponent), GPU-callable: the exact inverse of the decoder's Vp8FullModeKernel.ReadMvComponent, on the same
// probability layout (Vp8FullContext.Mv: per component is_short, sign, 7 short-tree, 10 long-bit probabilities).

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Writes VP8 motion vectors with the boolean encoder (see the file header).</summary>
internal static class Vp8MvWriter
{
    /// <summary>
    /// A NEWMV vector (<see cref="Vp8MvRecord"/> packing, eighth pixels: even) relative to <paramref name="best"/> (libvpx
    /// best_mv): the row difference, then the column difference, each halved (quarter pixels), with the component
    /// probabilities at <paramref name="ctx"/>[<paramref name="mvAt"/> ..] (row) and [mvAt + <see cref="Vp8FullContext.MvComponent"/> ..] (column).
    /// </summary>
    public static void WriteMv(ref Vp8BoolEncoderGpuState bw, ArrayView<byte> output, ArrayView<byte> ctx, int mvAt, int mv, int best)
    {
        WriteComponent(ref bw, output, ctx, mvAt, (Vp8MvRecord.Row(mv) - Vp8MvRecord.Row(best)) >> 1);
        WriteComponent(ref bw, output, ctx, mvAt + Vp8FullContext.MvComponent, (Vp8MvRecord.Col(mv) - Vp8MvRecord.Col(best)) >> 1);
    }

    /// <summary>
    /// One component <paramref name="v"/> (quarter pixels, |v| &lt; 1024) with its probabilities at <paramref name="pb"/>: short
    /// (|v| &lt; 8) through vp8_small_mvtree, long as bits 0..2, 9..4, then bit 3 unless the others leave it implicit; the sign
    /// for a non-zero value.
    /// </summary>
    public static void WriteComponent(ref Vp8BoolEncoderGpuState bw, ArrayView<byte> output, ArrayView<byte> ctx, int pb, int v)
    {
        int x = v < 0 ? -v : v;
        if (x < 8)
        {
            Vp8BoolEncoderGpu.EncodeBool(ref bw, output, 0, ctx[pb + 0]);
            // vp8_small_mvtree {2, 8, 4, 6, -0, -1, -2, -3, 10, 12, -4, -5, -6, -7} on the probabilities at pb + 2
            int p = pb + 2;
            int high = x >> 2, mid = (x >> 1) & 1, low = x & 1;
            Vp8BoolEncoderGpu.EncodeBool(ref bw, output, high, ctx[p + 0]);
            Vp8BoolEncoderGpu.EncodeBool(ref bw, output, mid, ctx[p + (high == 0 ? 1 : 4)]);
            Vp8BoolEncoderGpu.EncodeBool(ref bw, output, low, ctx[p + (high == 0 ? (mid == 0 ? 2 : 3) : (mid == 0 ? 5 : 6))]);
            if (x == 0) return;   // no sign bit
        }
        else
        {
            Vp8BoolEncoderGpu.EncodeBool(ref bw, output, 1, ctx[pb + 0]);
            for (int i = 0; i < 3; i++) Vp8BoolEncoderGpu.EncodeBool(ref bw, output, (x >> i) & 1, ctx[pb + 9 + i]);
            for (int i = 9; i > 3; i--) Vp8BoolEncoderGpu.EncodeBool(ref bw, output, (x >> i) & 1, ctx[pb + 9 + i]);
            // bit 3 is implicit (1) when no bit above it is set
            if ((x & 0xFFF0) != 0) Vp8BoolEncoderGpu.EncodeBool(ref bw, output, (x >> 3) & 1, ctx[pb + 9 + 3]);
        }
        Vp8BoolEncoderGpu.EncodeBool(ref bw, output, v < 0 ? 1 : 0, ctx[pb + 1]);
    }
}

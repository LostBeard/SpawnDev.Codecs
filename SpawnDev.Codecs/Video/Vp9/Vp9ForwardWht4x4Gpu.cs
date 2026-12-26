// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP9 4x4 forward Walsh-Hadamard transform, GPU-callable form for
// in-kernel reuse. Bit-exact mirror of Vp9ForwardWht4x4.Transform
// (libvpx vpx_fwht4x4_c port).
//
// The WHT is VP9's lossless-mode transform, used instead of the DCT
// when frame_header.lossless == 1. Two-pass: pass 1 row WHT then pass
// 2 column WHT with UNIT_QUANT_FACTOR (= 4) multiplier so the lossless
// inverse can recover via simple right shifts.
//
// Single-thread per block.

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>
/// GPU-callable VP9 4x4 forward Walsh-Hadamard helper. Bit-exact mirror of
/// <see cref="Vp9ForwardWht4x4"/> for in-kernel use.
/// </summary>
public static class Vp9ForwardWht4x4Gpu
{
    /// <summary>libvpx UNIT_QUANT_FACTOR = 4.</summary>
    public const int UnitQuantFactor = 4;

    /// <summary>
    /// Forward 4x4 Walsh-Hadamard. Reads <paramref name="input"/> at the
    /// given row stride from <paramref name="inBase"/>; writes 16 output
    /// coefficients (raster 4x4) to <paramref name="output"/> at
    /// <paramref name="outBase"/>.
    /// </summary>
    public static void Transform(
        ArrayView<short> input, long inBase, int rowStrideShorts,
        ArrayView<int> output, long outBase)
    {
        for (int i = 0; i < 16; i++) output[outBase + i] = input[inBase + (i >> 2) * rowStrideShorts + (i & 3)];
        TransformInPlace(output.SubView(outBase, 16), 0);
    }

    /// <summary>The same for the 16 values at <paramref name="at"/> (raster 4x4, at most 16 bits each): their coefficients take their place.</summary>
    internal static void TransformInPlace(ArrayView<int> block, int at)
    {
        for (int pass = 0; pass < 2; pass++)   // the columns, then the rows
            for (int i = 0; i < 4; i++)
            {
                int p = at + (pass == 0 ? i : i * 4), step = pass == 0 ? 4 : 1, scale = pass == 0 ? 1 : UnitQuantFactor;
                int a1 = block[p], b1 = block[p + step], c1 = block[p + 2 * step], d1 = block[p + 3 * step];
                a1 += b1;
                d1 -= c1;
                int e1 = (a1 - d1) >> 1;
                b1 = e1 - b1;
                c1 = e1 - c1;
                a1 -= c1;
                d1 += b1;
                block[p] = a1 * scale;
                block[p + step] = c1 * scale;
                block[p + 2 * step] = d1 * scale;
                block[p + 3 * step] = b1 * scale;
            }
    }
}

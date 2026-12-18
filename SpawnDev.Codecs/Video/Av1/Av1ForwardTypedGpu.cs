// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 2D forward transform of a square block of any DCT / ADST pair, GPU-callable: libaom av1_fwd_txfm2d (fwd_txfm2d_c) for
// TX_4X4, TX_8X8 and TX_16X16 with the 1-D transforms of the Av1Forward{Dct,Adst}{4,8,16}Gpu classes, the shifts and cosine
// precisions of Av1Forward2dTransformGpu (4x4: 2 / 0 / 0, 13 / 13; 8x8: 2 / -1 / 0, 13 / 13; 16x16: 2 / -2 / 0, 13 / 12). The
// column pass runs the vertical transform, the row pass the horizontal one (ADST_DCT: vertical ADST). Output layout as
// Av1Forward2dTransformGpu's (the DCT_DCT result equals it), so the quantizer, the scans and the decoder's inverse take it as
// they take that one. The two passes share one loop: every 1-D transform has one call site (WebGPU inlines every call).

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The forward 2D transform of a square block for any DCT / ADST pair (see the file header).</summary>
internal static class Av1ForwardTypedGpu
{
    /// <summary>
    /// The residual (<paramref name="input"/>, <paramref name="size"/> x <paramref name="size"/>, row-major) to coefficients at
    /// <paramref name="io"/>[<paramref name="outAt"/> ..] (size * size), through <paramref name="io"/>[<paramref name="bufAt"/> ..]
    /// (size * size) and [<paramref name="tmpAt"/> ..] (32). <paramref name="vAdst"/> / <paramref name="hAdst"/>: the vertical /
    /// horizontal transform is the ADST (else the DCT).
    /// </summary>
    public static void Forward2d(ArrayView<short> input, ArrayView<int> io, int outAt, int bufAt, int tmpAt, int size, bool vAdst, bool hAdst)
    {
        int shift1 = size == 4 ? 0 : size == 8 ? 1 : 2;   // the between-pass right shift
        int cosRow = size == 16 ? 12 : 13;
        // pass 0: columns (load pre-scaled by 4, transform, round-shift, to buf column c); pass 1: rows of buf to the output
        for (int pass = 0; pass < 2; pass++)
            for (int k = 0; k < size; k++)
            {
                int tin = tmpAt, tout = tmpAt + 16;
                for (int j = 0; j < size; j++) io[tin + j] = pass == 0 ? input[j * size + k] << 2 : io[bufAt + k * size + j];
                Forward1d(io, tin, tout, size, pass == 0 ? vAdst : hAdst, pass == 0 ? 13 : cosRow);
                for (int j = 0; j < size; j++)
                {
                    int v = io[tout + j];
                    if (pass == 0) io[bufAt + j * size + k] = shift1 == 0 ? v : (v + (1 << (shift1 - 1))) >> shift1;
                    else io[outAt + k * size + j] = v;
                }
            }
    }

    /// <summary>One 1-D forward transform of <paramref name="size"/> samples, <paramref name="io"/>[inAt ..] to [outAt ..].</summary>
    private static void Forward1d(ArrayView<int> io, int inAt, int outAt, int size, bool adst, int cosBit)
    {
        if (size == 4)
        {
            if (adst) Av1ForwardAdst4Gpu.Forward4(io, inAt, io, outAt, cosBit);
            else Av1ForwardDct4Gpu.Forward4(io, inAt, io, outAt, cosBit);
        }
        else if (size == 8)
        {
            if (adst) Av1ForwardAdst8Gpu.Forward8(io, inAt, io, outAt, cosBit);
            else Av1ForwardDct8Gpu.Forward8(io, inAt, io, outAt, cosBit);
        }
        else
        {
            if (adst) Av1ForwardAdst16Gpu.Forward16(io, inAt, io, outAt, cosBit);
            else Av1ForwardDct16Gpu.Forward16(io, inAt, io, outAt, cosBit);
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 2D forward transform of a block of any type (DCT, ADST, flipped ADST or none each way), GPU-callable: libaom av1_fwd_txfm2d (fwd_txfm2d_c) for
// TX_4X4, TX_8X8 and TX_16X16 with the 1-D transforms of the Av1Forward{Dct,Adst}{4,8,16}Gpu classes, the shifts and cosine
// precisions of Av1Forward2dTransformGpu (4x4: 2 / 0 / 0, 13 / 13; 8x8: 2 / -1 / 0, 13 / 13; 16x16: 2 / -2 / 0, 13 / 12). The
// column pass runs the vertical transform, the row pass the horizontal one (ADST_DCT: vertical ADST). Output layout as
// Av1Forward2dTransformGpu's (the DCT_DCT result equals it), so the quantizer, the scans and the decoder's inverse take it as
// they take that one. A flipped ADST is the ADST of the samples in reverse; without a transform (IDTX, V_DCT and so on) a line is multiplied by what the others gain,
// the root of half its length (av1_fidentity4_c to 16_c). The two passes share one loop: every 1-D transform has one call site (WebGPU inlines every call).
// Blocks twice as high as wide, or as wide as high (4x8 to 16x16): between the passes the larger square's shift, and the result times sqrt(2) (NewSqrt2,
// 5793 / 4096), so that the coefficients of all sizes have one scale, 8x orthonormal, as the inverse transforms take them (their 1 / sqrt(2)).
// Four times as high as wide, or as wide as high (4x16, 16x4): the shift of 8x8, which has as many samples, and no factor.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The forward 2D transform of a block for any transform type (see the file header).</summary>
internal static class Av1ForwardTypedGpu
{
    /// <summary>
    /// The residual (<paramref name="input"/>, <paramref name="w"/> x <paramref name="h"/>, 4 to 16 each and equal or one two or four times the other, row-major) to coefficients at
    /// <paramref name="io"/>[<paramref name="outAt"/> ..] (w * h, row-major), through <paramref name="io"/>[<paramref name="bufAt"/> ..]
    /// (w * h) and [<paramref name="tmpAt"/> ..] (32). <paramref name="vertical"/>, <paramref name="horizontal"/>: 0 DCT, 1 ADST,
    /// 2 flipped ADST, 3 identity (the decoder's Av1Tables.VtxTab and HtxTab of the transform type).
    /// </summary>
    public static void Forward2d(ArrayView<short> input, ArrayView<int> io, int outAt, int bufAt, int tmpAt, int w, int h, int vertical, int horizontal)
    {
        int larger = w > h ? w : h, shift1 = larger == 4 ? 0 : larger == 8 | w * h == 64 ? 1 : 2;   // the between-pass right shift
        bool plain = w == h | w * h == 64;
        int cosRow = w * h == 256 ? 12 : 13;
        // pass 0: columns (load pre-scaled by 4, transform, round-shift, to buf column c); pass 1: rows of buf to the output
        for (int pass = 0; pass < 2; pass++)
        {
            int lines = pass == 0 ? w : h, points = pass == 0 ? h : w, kind = pass == 0 ? vertical : horizontal;
            for (int k = 0; k < lines; k++)
            {
                int tin = tmpAt, tout = tmpAt + 16;
                for (int j = 0; j < points; j++)
                {
                    int from = kind == 2 ? points - 1 - j : j;
                    io[tin + j] = pass == 0 ? input[from * w + k] << 2 : io[bufAt + k * w + from];
                }
                if (kind == 3)
                {
                    // (of 12-bit samples at most 2^16.5 here: the products are within 2^30)
                    for (int j = 0; j < points; j++) io[tout + j] = points == 8 ? io[tin + j] * 2 : (io[tin + j] * (points == 4 ? 5793 : 11586) + 2048) >> 12;
                }
                else Forward1d(io, tin, tout, points, kind != 0, pass == 0 ? 13 : cosRow);
                for (int j = 0; j < points; j++)
                {
                    int v = io[tout + j];
                    if (pass == 0) io[bufAt + j * w + k] = shift1 == 0 ? v : (v + (1 << (shift1 - 1))) >> shift1;
                    else io[outAt + k * w + j] = plain ? v : (v * 5793 + 2048) >> 12;   // (of 12-bit samples at most 2^18: the residual's 2^12, 8 times the root of 128)
                }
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

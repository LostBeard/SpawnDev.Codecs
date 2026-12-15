// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 inverse transforms + reconstruction add above 8 bits (profiles 2 and 3): libvpx v1.17.0 (BSD-3-Clause)
// vp9/common/vp9_idct.c's high-bit-depth dispatch (vp9_highbd_iht*_add, vp9_highbd_idct*_add, vp9_highbd_iwht4x4_add)
// over vpx_dsp/inv_txfm.c's vpx_highbd_* functions. The 1-D transforms are generated (Vp9ItxHbd1d.g.cs); the 2-D
// wrappers are here:
// - the eob variants that transform only the first rows (vpx_highbd_idct8x8_12, idct16x16_10 / _38, idct32x32_34 /
//   _135) and idct32x32_1024's zero-row skip equal the full transform: the rows they leave out are all zero, and a zero
//   row transforms to a zero row (it passes detect_invalid_highbd_input), so every row is transformed here;
// - the DC-only variants (vpx_highbd_idct*_1_add: eob 1, eob 0 or 1 at 4x4) do NOT check the input range: their own path;
// - samples are 16-bit in the byte pool (Vp9Px, shift 1), highbd_clip_pixel_add clamps to [0, (1 << bd) - 1].

using System.Runtime.CompilerServices;
using ILGPU;

namespace SpawnDev.Codecs.Video.Vp9.Decoder;

/// <summary>VP9 inverse transform + add of one transform block above 8 bits (libvpx vp9_highbd_*_add).</summary>
internal static class Vp9ItxHbd
{
    private const long Cospi1664 = 11585;
    private const int UnitQuantShift = 2;

    private static long Rs(long x) => (x + (1L << 13)) >> 14;

    private static void AddPx(ArrayView<byte> pool, int at, int v, int bd)
    {
        int max = (1 << bd) - 1;
        int p = Vp9Px.Get(pool, at, 1) + v;   // highbd_clip_pixel_add: clip_pixel_highbd(dest + trans, bd)
        Vp9Px.Set(pool, at, 1, p < 0 ? 0 : p > max ? max : p);
    }

    /// <summary>
    /// The residual of one transform block added to the 16-bit plane in <paramref name="pool"/> (sample offsets): the
    /// arguments of <see cref="Vp9Itx.InverseTransformAdd"/> plus the bit depth. Scratch: <see cref="Vp9Itx.ScratchInts"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void InverseTransformAdd(ArrayView<int> coef, int coefAt, int txSize, int txType, bool lossless, int eob,
        ArrayView<byte> pool, int dstAt, int stride, ArrayView<int> s, int sAt, int bd)
    {
        int n = 4 << txSize;
        int shift = txSize == 0 ? 4 : txSize == 1 ? 5 : 6;
        bool dct = (txSize == 3) | (txType == Vp9Itx.DctDct);
        bool dcOnly = !lossless & dct & (txSize == 0 ? eob <= 1 : eob == 1);
        if (lossless)
        {
            if (eob > 1) Iwht16Add(coef, coefAt, pool, dstAt, stride, s, sAt, bd);
            else Iwht1Add(coef, coefAt, pool, dstAt, stride, bd);
        }
        else if (dcOnly)
        {
            // vpx_highbd_idct{4x4,8x8,16x16,32x32}_1_add
            int o = (int)Rs(coef[coefAt] * Cospi1664);
            o = (int)Rs(o * Cospi1664);
            int a1 = (o + (1 << (shift - 1))) >> shift;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < n; i++) AddPx(pool, dstAt + j * stride + i, a1, bd);
        }
        else
        {
            // vp9_highbd_iht*_add / vpx_highbd_idct*_add: rows into the scratch (in place), then each column; the IHT
            // tables are { cols, rows }: rows ADST for DCT_ADST / ADST_ADST, columns ADST for ADST_DCT / ADST_ADST
            bool rowAdst = !dct & ((txType == Vp9Itx.DctAdst) | (txType == Vp9Itx.AdstAdst));
            bool colAdst = !dct & ((txType == Vp9Itx.AdstDct) | (txType == Vp9Itx.AdstAdst));
            for (int r = 0; r < n; r++)
            {
                int row = sAt + r * n;
                for (int j = 0; j < n; j++) s[row + j] = coef[coefAt + r * n + j];
                Transform1D(n, rowAdst, s, row);
            }
            int col = sAt + n * n;
            int half = 1 << (shift - 1);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++) s[col + j] = s[sAt + j * n + i];
                Transform1D(n, colAdst, s, col);
                for (int j = 0; j < n; j++) AddPx(pool, dstAt + j * stride + i, (s[col + j] + half) >> shift, bd);
            }
        }
    }

    /// <summary>One 1-D transform in place at s[at ..] (idct8's nested idct4 reuses that region: its inputs are read first).</summary>
    private static void Transform1D(int n, bool adst, ArrayView<int> s, int at)
    {
        if (n == 4)
        {
            if (adst) Vp9ItxHbd1d.Iadst4(s, at, at, at);
            else Vp9ItxHbd1d.Idct4(s, at, at, at);
        }
        else if (n == 8)
        {
            if (adst) Vp9ItxHbd1d.Iadst8(s, at, at, at);
            else Vp9ItxHbd1d.Idct8(s, at, at, at);
        }
        else if (n == 16)
        {
            if (adst) Vp9ItxHbd1d.Iadst16(s, at, at, at);
            else Vp9ItxHbd1d.Idct16(s, at, at, at);
        }
        else Vp9ItxHbd1d.Idct32(s, at, at, at);
    }

    /// <summary>vpx_highbd_iwht4x4_16_add_c.</summary>
    private static void Iwht16Add(ArrayView<int> coef, int coefAt, ArrayView<byte> pool, int dstAt, int stride,
        ArrayView<int> s, int sAt, int bd)
    {
        for (int i = 0; i < 4; i++)
        {
            int ip = coefAt + i * 4;
            long a1 = coef[ip] >> UnitQuantShift, c1 = coef[ip + 1] >> UnitQuantShift;
            long d1 = coef[ip + 2] >> UnitQuantShift, b1 = coef[ip + 3] >> UnitQuantShift;
            a1 += c1;
            d1 -= b1;
            long e1 = (a1 - d1) >> 1;
            b1 = e1 - b1;
            c1 = e1 - c1;
            a1 -= b1;
            d1 += c1;
            int op = sAt + i * 4;
            s[op] = (int)a1; s[op + 1] = (int)b1; s[op + 2] = (int)c1; s[op + 3] = (int)d1;
        }
        for (int i = 0; i < 4; i++)
        {
            long a1 = s[sAt + i], c1 = s[sAt + 4 + i], d1 = s[sAt + 8 + i], b1 = s[sAt + 12 + i];
            a1 += c1;
            d1 -= b1;
            long e1 = (a1 - d1) >> 1;
            b1 = e1 - b1;
            c1 = e1 - c1;
            a1 -= b1;
            d1 += c1;
            AddPx(pool, dstAt + i, (int)a1, bd);
            AddPx(pool, dstAt + stride + i, (int)b1, bd);
            AddPx(pool, dstAt + 2 * stride + i, (int)c1, bd);
            AddPx(pool, dstAt + 3 * stride + i, (int)d1, bd);
        }
    }

    /// <summary>vpx_highbd_iwht4x4_1_add_c.</summary>
    private static void Iwht1Add(ArrayView<int> coef, int coefAt, ArrayView<byte> pool, int dstAt, int stride, int bd)
    {
        long a1 = coef[coefAt] >> UnitQuantShift;
        long e1 = a1 >> 1;
        a1 -= e1;
        int t0 = (int)a1, t1 = (int)e1;   // tmp[] = { a1, e1, e1, e1 }
        for (int i = 0; i < 4; i++)
        {
            int ip = i == 0 ? t0 : t1;
            int e = ip >> 1, a = ip - e;
            AddPx(pool, dstAt + i, a, bd);
            AddPx(pool, dstAt + stride + i, e, bd);
            AddPx(pool, dstAt + 2 * stride + i, e, bd);
            AddPx(pool, dstAt + 3 * stride + i, e, bd);
        }
    }
}

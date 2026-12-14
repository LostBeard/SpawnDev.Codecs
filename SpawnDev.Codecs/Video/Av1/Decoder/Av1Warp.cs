// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 warped motion models on the accelerator (libaom warped_motion.c + mvref_common.c av1_selectSamples): a block's local
// warp model from its neighbours' samples (least squares, find_affine_int) and the shear parameters of a model
// (av1_get_shear_params). libaom's 64-bit products are kept as long (WebGPU emulates it as vec2<u32>).
//
// A model in a buffer: WarpInts ints = wmmat[0..5], alpha, beta, gamma, delta, valid.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1Warp
{
    public const int WarpInts = 11;
    public const int Mat = 0, Alpha = 6, Beta = 7, Gamma = 8, Delta = 9, Valid = 10;

    private const int PrecBits = 16;                        // WARPEDMODEL_PREC_BITS
    private const int NondiagClamp = 1 << (PrecBits - 3);   // WARPEDMODEL_NONDIAGAFFINE_CLAMP
    private const int TransClamp = 128 << PrecBits;          // WARPEDMODEL_TRANS_CLAMP
    private const int ReduceBits = 6;                       // WARP_PARAM_REDUCE_BITS
    private const int DivLutBits = 8, DivLutPrecBits = 14;
    private const int LsMvMax = 256, LsStep = 8;

    private static int Msb64(long d)
    {
        int n = 0;
        while ((d >> (n + 1)) != 0) n++;
        return n;
    }

    private static long Round64(long v, int n) => (v + ((1L << n) >> 1)) >> n;
    private static long RoundSigned64(long v, int n) => v < 0 ? -Round64(-v, n) : Round64(v, n);
    private static int RoundSigned(int v, int n) => v < 0 ? -((-v + ((1 << n) >> 1)) >> n) : (v + ((1 << n) >> 1)) >> n;
    private static int Clamp(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);
    private static long Clamp64(long v, long lo, long hi) => v < lo ? lo : (v > hi ? hi : v);
    private static int Abs(int v) => v < 0 ? -v : v;

    /// <summary>resolve_divisor_64 / resolve_divisor_32: 1 / d = y / 2^shift (y from div_lut).</summary>
    private static int ResolveDivisor(ArrayView<int> tab, long d, out int shift)
    {
        shift = Msb64(d);
        long e = d - (1L << shift);
        long f = shift > DivLutBits ? Round64(e, shift - DivLutBits) : e << (DivLutBits - shift);
        shift += DivLutPrecBits;
        return tab[Av1Tables.DivLut + (int)f];
    }

    /// <summary>av1_get_shear_params of the model at w[at]: alpha .. delta written; false = invalid.</summary>
    public static bool ShearParams(ArrayView<int> tab, ArrayView<int> w, int at)
    {
        int m2 = w[at + 2], m3 = w[at + 3], m4 = w[at + 4], m5 = w[at + 5];
        if (m2 <= 0) return false;   // is_affine_valid
        int alpha = Clamp(m2 - (1 << PrecBits), -32768, 32767);
        int beta = Clamp(m3, -32768, 32767);
        int y = (short)ResolveDivisor(tab, m2, out int shift);   // int16 multiplier, m2 > 0
        long v = ((long)m4 * (1 << PrecBits)) * y;
        int gamma = Clamp((int)RoundSigned64(v, shift), -32768, 32767);
        v = ((long)m3 * m4) * y;
        int delta = Clamp(m5 - (int)RoundSigned64(v, shift) - (1 << PrecBits), -32768, 32767);
        // the int16 fields keep the rounded values (libaom stores them as int16_t)
        alpha = (short)(RoundSigned(alpha, ReduceBits) * (1 << ReduceBits));
        beta = (short)(RoundSigned(beta, ReduceBits) * (1 << ReduceBits));
        gamma = (short)(RoundSigned(gamma, ReduceBits) * (1 << ReduceBits));
        delta = (short)(RoundSigned(delta, ReduceBits) * (1 << ReduceBits));
        w[at + Alpha] = alpha; w[at + Beta] = beta; w[at + Gamma] = gamma; w[at + Delta] = delta;
        // is_affine_shear_allowed
        if (4 * Abs(alpha) + 7 * Abs(beta) >= (1 << PrecBits)) return false;
        if (4 * Abs(gamma) + 4 * Abs(delta) >= (1 << PrecBits)) return false;
        return true;
    }

    /// <summary>av1_selectSamples: the samples whose motion differs from the block's by at most the threshold (at least 1).</summary>
    public static int SelectSamples(ArrayView<int> loc, int pts, int inref, int len, int mvRow, int mvCol, int bw, int bh)
    {
        int thresh = Clamp(bw > bh ? bw : bh, 16, 112);
        int ret = 0;
        for (int i = 0; i < len; ++i)
        {
            int diff = Abs(loc[inref + 2 * i] - loc[pts + 2 * i] - mvCol) + Abs(loc[inref + 2 * i + 1] - loc[pts + 2 * i + 1] - mvRow);
            if (diff > thresh) continue;
            if (ret != i)
            {
                loc[pts + 2 * ret] = loc[pts + 2 * i]; loc[pts + 2 * ret + 1] = loc[pts + 2 * i + 1];
                loc[inref + 2 * ret] = loc[inref + 2 * i]; loc[inref + 2 * ret + 1] = loc[inref + 2 * i + 1];
            }
            ++ret;
        }
        return ret > 1 ? ret : 1;
    }

    private static int LsSquare(int a) => (a * a * 4 + a * 4 * LsStep + LsStep * LsStep * 2) >> 4;
    private static int LsProduct1(int a, int b) => (a * b * 4 + (a + b) * 2 * LsStep + LsStep * LsStep) >> 4;
    private static int LsProduct2(int a, int b) => (a * b * 4 + (a + b) * 2 * LsStep + LsStep * LsStep * 2) >> 4;

    private static int MultShift(long px, int iDet, int shift, bool diag)
    {
        long v = px * iDet;
        long r = RoundSigned64(v, shift);
        return diag
            ? (int)Clamp64(r, (1 << PrecBits) - NondiagClamp + 1, (1 << PrecBits) + NondiagClamp - 1)
            : (int)Clamp64(r, -NondiagClamp + 1, NondiagClamp - 1);
    }

    /// <summary>
    /// av1_find_projection (find_affine_int + av1_get_shear_params): the block's local warp model at w[at] from np samples
    /// (pts / pts_inref in loc, 1/8 pel); w[at + Valid] = 0 when no model.
    /// </summary>
    public static void FindProjection(ArrayView<int> tab, ArrayView<int> loc, int pts, int inref, int np, int bw, int bh,
        int mvRow, int mvCol, int miRow, int miCol, ArrayView<int> w, int at)
    {
        w[at + Valid] = 0;
        int a00 = 0, a01 = 0, a11 = 0, bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
        int rsuy = bh / 2 - 1, rsux = bw / 2 - 1;
        int suy = rsuy * 8, sux = rsux * 8;
        int duy = suy + mvRow, dux = sux + mvCol;
        for (int i = 0; i < np; i++)
        {
            int dx = loc[inref + i * 2] - dux, dy = loc[inref + i * 2 + 1] - duy;
            int sx = loc[pts + i * 2] - sux, sy = loc[pts + i * 2 + 1] - suy;
            if (Abs(sx - dx) < LsMvMax && Abs(sy - dy) < LsMvMax)
            {
                a00 += LsSquare(sx);
                a01 += LsProduct1(sx, sy);
                a11 += LsSquare(sy);
                bx0 += LsProduct2(sx, dx);
                bx1 += LsProduct1(sy, dx);
                by0 += LsProduct1(sx, dy);
                by1 += LsProduct2(sy, dy);
            }
        }
        long det = (long)a00 * a11 - (long)a01 * a01;
        if (det == 0) return;
        int iDet = ResolveDivisor(tab, det < 0 ? -det : det, out int shift);
        iDet = (short)iDet * (det < 0 ? -1 : 1);
        shift -= PrecBits;
        if (shift < 0)
        {
            iDet = (short)(iDet << (-shift));   // int16_t iDet <<= -shift
            shift = 0;
        }
        long px0 = (long)a11 * bx0 - (long)a01 * bx1;
        long px1 = -(long)a01 * bx0 + (long)a00 * bx1;
        long py0 = (long)a11 * by0 - (long)a01 * by1;
        long py1 = -(long)a01 * by0 + (long)a00 * by1;
        int m2 = MultShift(px0, iDet, shift, true);
        int m3 = MultShift(px1, iDet, shift, false);
        int m4 = MultShift(py0, iDet, shift, false);
        int m5 = MultShift(py1, iDet, shift, true);
        int isuy = miRow * 4 + rsuy, isux = miCol * 4 + rsux;
        int vx = mvCol * (1 << (PrecBits - 3)) - (isux * (m2 - (1 << PrecBits)) + isuy * m3);
        int vy = mvRow * (1 << (PrecBits - 3)) - (isux * m4 + isuy * (m5 - (1 << PrecBits)));
        w[at + 0] = Clamp(vx, -TransClamp, TransClamp - 1);
        w[at + 1] = Clamp(vy, -TransClamp, TransClamp - 1);
        w[at + 2] = m2; w[at + 3] = m3; w[at + 4] = m4; w[at + 5] = m5;
        w[at + Valid] = ShearParams(tab, w, at) ? 1 : 0;
    }
}

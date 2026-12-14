// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 parse kernel, loop restoration coefficients: port of libaom v3.15.3 decodeframe.c loop_restoration_read_sb_coeffs,
// read_wiener_filter, read_sgrproj_filter, restoration.c av1_loop_restoration_corners_in_sb, and
// aom_dsp/binary_codes_reader.c aom_read_primitive_refsubexpfin (+ recenter.h inv_recenter_finite_nonneg). Each coded unit's
// parameters go to the state buffer (Av1LrUnit records); the tile's reference filters (the "previous unit" the deltas are
// coded against) live in the tile state and are reset to libaom's defaults at each tile start (av1_reset_loop_restoration).

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>One restoration unit's parameters (int record in the state buffer).</summary>
internal static class Av1LrUnit
{
    public const int Stride = 8;
    public const int Type = 0;               // 0 NONE, 1 WIENER, 2 SGRPROJ
    public const int V0 = 1;                 // Wiener vertical taps 0..2 (tap 3 = -2 * sum, the rest mirrored)
    public const int H0 = 4;                 // Wiener horizontal taps 0..2
    public const int Ep = 1;                 // SGRPROJ: the parameter set
    public const int Xqd0 = 2, Xqd1 = 3;     // SGRPROJ: the projection weights
}

internal static partial class Av1ParseKernels
{
    // Av1Tables.LrConsts layout: tap0 MINV MAXV K MIDV, tap1 ..., tap2 ..., PRJ MIN0 MAX0 MIN1 MAX1 K, PARAMS_BITS
    private const int LcTap = 0, LcPrj = 12;

    private static int ReadQuniform(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, int n)
    {
        if (n <= 1) return 0;
        int l = 0;
        for (int x = n; x != 0; x >>= 1) l++;   // get_msb(n) + 1
        int m = (1 << l) - n;
        int v = Av1SymbolGpu.ReadLiteral(ref r, d, l - 1);
        return v < m ? v : (v << 1) - m + Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u);
    }

    private static int ReadSubexpfin(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, int n, int k)
    {
        int i = 0, mk = 0;
        while (true)
        {
            int b = i != 0 ? k + i - 1 : k;
            int a = 1 << b;
            if (n <= mk + 3 * a) return ReadQuniform(ref r, d, n - mk) + mk;
            if (Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u) == 0) return Av1SymbolGpu.ReadLiteral(ref r, d, b) + mk;
            i++;
            mk += a;
        }
    }

    private static int InvRecenterNonneg(int rr, int v)
    {
        if (v > (rr << 1)) return v;
        if ((v & 1) == 0) return (v >> 1) + rr;
        return rr - ((v + 1) >> 1);
    }

    /// <summary>aom_read_primitive_refsubexpfin.</summary>
    private static int ReadRefSubexpfin(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, int n, int k, int refv)
    {
        int v = ReadSubexpfin(ref r, d, n, k);
        if ((refv << 1) <= n) return InvRecenterNonneg(refv, v);
        return n - 1 - InvRecenterNonneg(n - 1 - refv, v);
    }

    private static int ReadWienerTap(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> tab, int tap, int refv)
    {
        int c = Av1Tables.LrConsts + LcTap + tap * 4;
        int minv = tab[c], maxv = tab[c + 1], k = tab[c + 2];
        return ReadRefSubexpfin(ref r, d, maxv - minv + 1, k, refv - minv) + minv;
    }

    /// <summary>The tile-start reference filters (set_default_wiener / set_default_sgrproj) of every plane.</summary>
    public static void ResetLrRefs(ArrayView<int> st, int refAt, ArrayView<int> tab)
    {
        for (int p = 0; p < 3; p++)
        {
            int at = refAt + p * 8;
            for (int t = 0; t < 3; t++)
            {
                int mid = tab[Av1Tables.LrConsts + LcTap + t * 4 + 3];
                st[at + t] = mid;          // vertical tap t
                st[at + 3 + t] = mid;      // horizontal tap t
            }
            int c = Av1Tables.LrConsts + LcPrj;
            st[at + 6] = (tab[c] + tab[c + 1]) / 2;       // xqd0
            st[at + 7] = (tab[c + 2] + tab[c + 3]) / 2;   // xqd1
        }
    }

    /// <summary>loop_restoration_read_sb_coeffs for one unit (frameType = the plane's FrameRestorationType).</summary>
    public static void ReadLrUnit(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int unitAt, int refAt, int plane, int frameType)
    {
        int type;
        if (frameType == 3)
        {
            // RESTORE_SWITCHABLE: symbol 0 NONE, 1 WIENER, 2 SGRPROJ
            type = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + Av1ContextLayout.SwitchableRestoreCdf, 3, upd);
        }
        else if (frameType == 1)
        {
            type = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.WienerRestoreCdf, upd) != 0 ? 1 : 0;
        }
        else
        {
            type = Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + Av1ContextLayout.SgrprojRestoreCdf, upd) != 0 ? 2 : 0;
        }
        st[unitAt + Av1LrUnit.Type] = type;
        int pr = refAt + plane * 8;
        if (type == 1)
        {
            // read_wiener_filter: chroma uses the 5-tap window (tap 0 = 0)
            bool full = plane == 0;
            int v0 = full ? ReadWienerTap(ref r, d, tab, 0, st[pr + 0]) : 0;
            int v1 = ReadWienerTap(ref r, d, tab, 1, st[pr + 1]);
            int v2 = ReadWienerTap(ref r, d, tab, 2, st[pr + 2]);
            int h0 = full ? ReadWienerTap(ref r, d, tab, 0, st[pr + 3]) : 0;
            int h1 = ReadWienerTap(ref r, d, tab, 1, st[pr + 4]);
            int h2 = ReadWienerTap(ref r, d, tab, 2, st[pr + 5]);
            st[unitAt + Av1LrUnit.V0] = v0; st[unitAt + Av1LrUnit.V0 + 1] = v1; st[unitAt + Av1LrUnit.V0 + 2] = v2;
            st[unitAt + Av1LrUnit.H0] = h0; st[unitAt + Av1LrUnit.H0 + 1] = h1; st[unitAt + Av1LrUnit.H0 + 2] = h2;
            st[pr + 0] = v0; st[pr + 1] = v1; st[pr + 2] = v2;
            st[pr + 3] = h0; st[pr + 4] = h1; st[pr + 5] = h2;
        }
        else if (type == 2)
        {
            int c = Av1Tables.LrConsts + LcPrj;
            int min0 = tab[c], max0 = tab[c + 1], min1 = tab[c + 2], max1 = tab[c + 3], k = tab[c + 4], bits = tab[c + 5];
            int ep = Av1SymbolGpu.ReadLiteral(ref r, d, bits);
            int r0 = tab[Av1Tables.SgrParams + ep * 4 + 0];
            int r1 = tab[Av1Tables.SgrParams + ep * 4 + 2];
            int x0, x1;
            if (r0 == 0)
            {
                x0 = 0;
                x1 = ReadRefSubexpfin(ref r, d, max1 - min1 + 1, k, st[pr + 7] - min1) + min1;
            }
            else if (r1 == 0)
            {
                x0 = ReadRefSubexpfin(ref r, d, max0 - min0 + 1, k, st[pr + 6] - min0) + min0;
                x1 = (1 << 7) - x0;   // (1 << SGRPROJ_PRJ_BITS) - xqd0, clamped
                x1 = x1 < min1 ? min1 : (x1 > max1 ? max1 : x1);
            }
            else
            {
                x0 = ReadRefSubexpfin(ref r, d, max0 - min0 + 1, k, st[pr + 6] - min0) + min0;
                x1 = ReadRefSubexpfin(ref r, d, max1 - min1 + 1, k, st[pr + 7] - min1) + min1;
            }
            st[unitAt + Av1LrUnit.Ep] = ep; st[unitAt + Av1LrUnit.Xqd0] = x0; st[unitAt + Av1LrUnit.Xqd1] = x1;
            st[pr + 6] = x0; st[pr + 7] = x1;
        }
    }
}

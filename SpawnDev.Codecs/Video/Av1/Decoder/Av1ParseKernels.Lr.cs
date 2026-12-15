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

    // no early 'return' / 'break' in these helpers: the WGSL structurizer duplicates the code after each early exit, and
    // shader compilers inline every call
    private static int ReadQuniform(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, int n)
    {
        int result = 0;
        if (n > 1)
        {
            int l = 0;
            for (int x = n; x != 0; x >>= 1) l++;   // get_msb(n) + 1
            int m = (1 << l) - n;
            int v = Av1SymbolGpu.ReadLiteral(ref r, d, l - 1);
            result = v < m ? v : (v << 1) - m + Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u);
        }
        return result;
    }

    private static int ReadSubexpfin(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, int n, int k)
    {
        int i = 0, mk = 0, result = 0;
        bool done = false;
        while (!done)
        {
            int b = i != 0 ? k + i - 1 : k;
            int a = 1 << b;
            if (n <= mk + 3 * a)
            {
                result = ReadQuniform(ref r, d, n - mk) + mk;
                done = true;
            }
            else if (Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u) == 0)
            {
                result = Av1SymbolGpu.ReadLiteral(ref r, d, b) + mk;
                done = true;
            }
            else
            {
                i++;
                mk += a;
            }
        }
        return result;
    }

    private static int InvRecenterNonneg(int rr, int v)
        => v > (rr << 1) ? v : ((v & 1) == 0 ? (v >> 1) + rr : rr - ((v + 1) >> 1));

    /// <summary>aom_read_primitive_refsubexpfin.</summary>
    private static int ReadRefSubexpfin(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, int n, int k, int refv)
    {
        int v = ReadSubexpfin(ref r, d, n, k);
        bool low = (refv << 1) <= n;
        int rc = InvRecenterNonneg(low ? refv : n - 1 - refv, v);
        return low ? rc : n - 1 - rc;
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
        // the restoration type through one read site: RESTORE_SWITCHABLE symbol 0 NONE, 1 WIENER, 2 SGRPROJ; otherwise a
        // use_wiener / use_sgrproj flag
        int typeCdf = frameType == 3 ? Av1ContextLayout.SwitchableRestoreCdf
            : (frameType == 1 ? Av1ContextLayout.WienerRestoreCdf : Av1ContextLayout.SgrprojRestoreCdf);
        int sym = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + typeCdf, frameType == 3 ? 3 : 2, upd);
        int type = frameType == 3 ? sym : (sym != 0 ? (frameType == 1 ? 1 : 2) : 0);
        st[unitAt + Av1LrUnit.Type] = type;
        int pr = refAt + plane * 8;

        // SGRPROJ: the parameter set first; r0 == 0 codes only xqd1, r1 == 0 only xqd0 (xqd1 derived)
        int pc = Av1Tables.LrConsts + LcPrj;
        int ep = 0, r0 = 1, r1 = 1;
        if (type == 2)
        {
            ep = Av1SymbolGpu.ReadLiteral(ref r, d, tab[pc + 5]);
            r0 = tab[Av1Tables.SgrParams + ep * 4 + 0];
            r1 = tab[Av1Tables.SgrParams + ep * 4 + 2];
        }

        // the coded values through ONE aom_read_primitive_refsubexpfin site: WIENER v0 v1 v2 h0 h1 h2 (chroma uses the
        // 5-tap window: tap 0 = 0, not coded), SGRPROJ xqd0 xqd1; each is coded against the tile's previous unit (pr)
        int count = type == 1 ? 6 : (type == 2 ? 2 : 0);
        for (int i = 0; i < count; i++)
        {
            int minv, maxv, k;
            bool coded;
            if (type == 1)
            {
                int tap = i < 3 ? i : i - 3;
                int c = Av1Tables.LrConsts + LcTap + tap * 4;
                minv = tab[c]; maxv = tab[c + 1]; k = tab[c + 2];
                coded = tap != 0 || plane == 0;
            }
            else
            {
                minv = tab[pc + i * 2]; maxv = tab[pc + i * 2 + 1]; k = tab[pc + 4];
                coded = i == 0 ? r0 != 0 : (r0 == 0 || r1 != 0);
            }
            int v = 0;
            if (coded) v = ReadRefSubexpfin(ref r, d, maxv - minv + 1, k, st[pr + (type == 1 ? i : 6 + i)] - minv) + minv;
            if (type == 2 && i == 1 && r0 != 0 && r1 == 0)
            {
                v = (1 << 7) - st[unitAt + Av1LrUnit.Xqd0];   // (1 << SGRPROJ_PRJ_BITS) - xqd0, clamped
                v = v < minv ? minv : (v > maxv ? maxv : v);
            }
            st[unitAt + (type == 1 ? Av1LrUnit.V0 + i : Av1LrUnit.Xqd0 + i)] = v;
        }
        if (type == 1)
            for (int i = 0; i < 6; i++) st[pr + i] = st[unitAt + Av1LrUnit.V0 + i];
        else if (type == 2)
        {
            st[unitAt + Av1LrUnit.Ep] = ep;
            st[pr + 6] = st[unitAt + Av1LrUnit.Xqd0];
            st[pr + 7] = st[unitAt + Av1LrUnit.Xqd1];
        }
    }
}

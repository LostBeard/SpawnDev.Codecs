// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 loop restoration: port of libaom v3.15.3 av1/common/restoration.c (the restoration units and their processing
// stripes, the stripe boundaries: deblocked lines saved above / below each stripe, the frame extended by replication at its
// edges; av1_highbd_wiener_convolve_add_src_c of convolve.c; the self-guided filter: calculate_intermediate_result,
// selfguided_restoration_fast_internal / _internal, av1_decode_xq, av1_apply_selfguided_restoration_c). libaom filters
// unit by unit from the unrestored frame into a second buffer; every output sample depends only on the input around it
// and on its stripe (its boundary lines, and for the fast pass the row parity from the stripe top), so each sample is one
// GPU thread reading the unrestored frame (`src`) and the deblocked frame (`deb`, the boundary lines).

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1LoopRestoration
{
    private const int SgrprojRstBits = 4, SgrprojPrjBits = 7, SgrprojSgrBits = 8, SgrprojMtableBits = 20, SgrprojRecipBits = 12;

    /// <summary>
    /// The restored sample of plane <paramref name="plane"/> at thread index (x + y * width); units of type NONE and
    /// planes without restoration are left as they are.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void LrKernel(Index1D index, ArrayView<int> fb, ArrayView<int> src, ArrayView<int> deb, ArrayView<int> st,
        ArrayView<int> tab, int plane)
    {
        int ssx = plane > 0 ? st[Av1FrameMeta.SsX] : 0, ssy = plane > 0 ? st[Av1FrameMeta.SsY] : 0;
        int w = (st[Av1FrameMeta.UpscaledWidth] + ssx) >> ssx, h = (st[Av1FrameMeta.FrameHeight] + ssy) >> ssy;
        if (index >= w * h) return;
        int y = index / w, x = index - y * w;
        int size = st[Av1FrameMeta.LrUnitSize + plane];
        int hu = st[Av1FrameMeta.LrUnitCols + plane], vu = st[Av1FrameMeta.LrUnitRows + plane];
        int off = 8 >> ssy;   // RESTORATION_UNIT_OFFSET
        int uc = x / size, ur = (y + off) / size;
        uc = uc < hu - 1 ? uc : hu - 1;
        ur = ur < vu - 1 ? ur : vu - 1;
        int unit = st[Av1FrameMeta.LrUnitsAt + plane] + (ur * hu + uc) * Av1LrUnit.Stride;
        int type = st[unit + Av1LrUnit.Type];
        if (type == 0) return;
        // the processing stripe (RESTORATION_PROC_UNIT_SIZE 64 >> ss_y, the first one shorter by the offset)
        int fsh = 64 >> ssy;
        int stripe = (y + off) / fsh;
        int top = stripe * fsh - off;
        top = top < 0 ? 0 : top;
        int bottom = (stripe + 1) * fsh - off;
        bottom = bottom < h ? bottom : h;
        int stride = st[Av1FrameMeta.PlaneStride + plane];
        int at = st[Av1FrameMeta.PlaneAt + plane];
        int bd = st[Av1FrameMeta.BitDepth];
        int outV;
        if (type == 1) outV = Wiener(src, deb, at, stride, w, h, top, bottom, x, y, st, unit, bd);
        else outV = Sgr(src, deb, at, stride, w, h, top, bottom, x, y, st, tab, unit, bd);
        fb[at + y * stride + x] = outV;
    }

    /// <summary>A sample as the stripe filter sees it (stripe boundary lines from the deblocked frame, the frame's edges replicated).</summary>
    internal static int S(ArrayView<int> src, ArrayView<int> deb, int at, int stride, int w, int h, int top, int bottom, int x, int y)
    {
        x = x < 0 ? 0 : (x > w - 1 ? w - 1 : x);
        if (y < top)
        {
            if (top == 0) return src[at + x];
            int r = y == top - 1 ? top - 1 : top - 2;   // boundary rows: [-3] = [-2] = deblocked top - 2, [-1] = top - 1
            return deb[at + r * stride + x];
        }
        if (y >= bottom)
        {
            if (bottom >= h) return src[at + (h - 1) * stride + x];
            int r = y == bottom ? bottom : bottom + 1;   // [0] = deblocked bottom, [1] = [2] = bottom + 1 (one line: repeated)
            if (r >= h) r = h - 1;
            return deb[at + r * stride + x];
        }
        return src[at + y * stride + x];
    }

    private static int Wiener(ArrayView<int> src, ArrayView<int> deb, int at, int stride, int w, int h, int top, int bottom,
        int x, int y, ArrayView<int> st, int unit, int bd)
    {
        // get_conv_params_wiener
        int r0 = 3, r1 = 11;
        int inter = bd + 7 - r0 + 2;
        if (inter > 16) { r0 += inter - 16; r1 -= inter - 16; }
        int clampLimit = 1 << (bd + 1 + 7 - r0);   // WIENER_CLAMP_LIMIT
        int h0 = st[unit + Av1LrUnit.H0], h1 = st[unit + Av1LrUnit.H0 + 1], h2 = st[unit + Av1LrUnit.H0 + 2];
        int v0 = st[unit + Av1LrUnit.V0], v1 = st[unit + Av1LrUnit.V0 + 1], v2 = st[unit + Av1LrUnit.V0 + 2];
        int h3 = -2 * (h0 + h1 + h2), v3 = -2 * (v0 + v1 + v2);
        int vsum = 0;
        for (int k = 0; k < 7; k++)
        {
            int yy = y - 3 + k;
            // highbd_convolve_add_src_horiz_hip at row yy
            int c = S(src, deb, at, stride, w, h, top, bottom, x, yy);
            int sum = h0 * (S(src, deb, at, stride, w, h, top, bottom, x - 3, yy) + S(src, deb, at, stride, w, h, top, bottom, x + 3, yy))
                    + h1 * (S(src, deb, at, stride, w, h, top, bottom, x - 2, yy) + S(src, deb, at, stride, w, h, top, bottom, x + 2, yy))
                    + h2 * (S(src, deb, at, stride, w, h, top, bottom, x - 1, yy) + S(src, deb, at, stride, w, h, top, bottom, x + 1, yy))
                    + h3 * c + (c << 7) + (1 << (bd + 6));
            int t = (sum + (1 << (r0 - 1))) >> r0;
            t = t < 0 ? 0 : (t > clampLimit - 1 ? clampLimit - 1 : t);
            int vk = k == 0 || k == 6 ? v0 : (k == 1 || k == 5 ? v1 : (k == 2 || k == 4 ? v2 : v3));
            vsum += vk * t;
            if (k == 3) vsum += t << 7;
        }
        vsum -= 1 << (bd + r1 - 1);
        int v = (vsum + (1 << (r1 - 1))) >> r1;
        int max = (1 << bd) - 1;
        return v < 0 ? 0 : (v > max ? max : v);
    }

    /// <summary>calculate_intermediate_result at (x, y): A (in [1, 256]) and B of the box of radius r (n = (2r+1)^2).</summary>
    private static void AB(ArrayView<int> src, ArrayView<int> deb, int at, int stride, int w, int h, int top, int bottom,
        int x, int y, int r, int s, int bd, ArrayView<int> tab, out int a, out int b)
    {
        int sum = 0, sq = 0;
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++)
            {
                int v = S(src, deb, at, stride, w, h, top, bottom, x + dx, y + dy);
                sum += v;
                sq += v * v;
            }
        int n = (2 * r + 1) * (2 * r + 1);
        uint aa = (uint)((sq + ((1 << (2 * (bd - 8))) >> 1)) >> (2 * (bd - 8)));
        uint bb = (uint)((sum + ((1 << (bd - 8)) >> 1)) >> (bd - 8));
        uint p = aa * (uint)n < bb * bb ? 0u : aa * (uint)n - bb * bb;
        uint z = (p * (uint)s + (1u << (SgrprojMtableBits - 1))) >> SgrprojMtableBits;
        a = tab[Av1Tables.XByXplus1 + (z < 255u ? (int)z : 255)];
        b = (int)(((uint)(256 - a) * (uint)sum * (uint)tab[Av1Tables.OneByX + n - 1] + (1u << (SgrprojRecipBits - 1))) >> SgrprojRecipBits);
    }

    /// <summary>
    /// The sample at (x, y) with 4 more bits (SGRPROJ_RST_BITS), and what the two filters of parameter set <paramref name="ep"/> change it by
    /// (0: the set has no such filter): <paramref name="f0"/> of selfguided_restoration_fast_internal (radius 2; A and B of the stripe's odd rows
    /// only: i = -1, 1, 3, ...), <paramref name="f1"/> of selfguided_restoration_internal (radius 1; the 3x3 cross weighs 4, its corners 3). The
    /// box sums have one call site: shader compilers inline every call.
    /// </summary>
    internal static int SgrFilters(ArrayView<int> src, ArrayView<int> deb, int at, int stride, int w, int h, int top, int bottom,
        int x, int y, ArrayView<int> tab, int ep, int bd, out int f0, out int f1)
    {
        int dgd = S(src, deb, at, stride, w, h, top, bottom, x, y);
        int u = dgd << SgrprojRstBits, odd = (y - top) & 1;
        int d0 = 0, d1 = 0;
        for (int pass = 0; pass < 2; pass++)
        {
            int r = tab[Av1Tables.SgrParams + ep * 4 + pass * 2], s = tab[Av1Tables.SgrParams + ep * 4 + pass * 2 + 1];
            if (r > 0)
            {
                int a = 0, b = 0;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        int weight = pass == 0 ? (((odd + dy) & 1) == 0 ? 0 : dx == 0 ? 6 : 5) : (dx == 0 || dy == 0 ? 4 : 3);
                        if (weight > 0)
                        {
                            AB(src, deb, at, stride, w, h, top, bottom, x + dx, y + dy, r, s, bd, tab, out int aa, out int bb);
                            a += aa * weight;
                            b += bb * weight;
                        }
                    }
                int shift = SgrprojSgrBits + (pass == 0 && odd == 1 ? 4 : 5) - SgrprojRstBits;
                int d = ((a * dgd + b + (1 << (shift - 1))) >> shift) - u;
                if (pass == 0) d0 = d;
                else d1 = d;
            }
        }
        f0 = d0;
        f1 = d1;
        return u;
    }

    private static int Sgr(ArrayView<int> src, ArrayView<int> deb, int at, int stride, int w, int h, int top, int bottom,
        int x, int y, ArrayView<int> st, ArrayView<int> tab, int unit, int bd)
    {
        int ep = st[unit + Av1LrUnit.Ep];
        int r0 = tab[Av1Tables.SgrParams + ep * 4], r1 = tab[Av1Tables.SgrParams + ep * 4 + 2];
        int xqd0 = st[unit + Av1LrUnit.Xqd0], xqd1 = st[unit + Av1LrUnit.Xqd1];
        // av1_decode_xq
        int xq0, xq1;
        if (r0 == 0) { xq0 = 0; xq1 = (1 << SgrprojPrjBits) - xqd1; }
        else if (r1 == 0) { xq0 = xqd0; xq1 = 0; }
        else { xq0 = xqd0; xq1 = (1 << SgrprojPrjBits) - xq0 - xqd1; }
        int u = SgrFilters(src, deb, at, stride, w, h, top, bottom, x, y, tab, ep, bd, out int f0, out int f1);
        int v = (u << SgrprojPrjBits) + xq0 * f0 + xq1 * f1;
        int rs = SgrprojPrjBits + SgrprojRstBits;
        int wv = (short)((v + (1 << (rs - 1))) >> rs);
        int max = (1 << bd) - 1;
        return wv < 0 ? 0 : (wv > max ? max : wv);
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 superres: port of libaom v3.15.3 av1/common/resize.c (av1_upscale_normative_rows over the tile columns,
// highbd_upscale_normative_rect's padding at the frame's outer edges only, av1_get_upscale_convolve_step,
// get_upscale_convolve_x0) and convolve.c av1_highbd_convolve_horiz_rs_c (8 taps of av1_resize_filter_normative).
// One GPU thread per upscaled sample; `src` holds the downscaled planes at the same layout as `dst`.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1Superres
{
    private const int RsScaleSubpelBits = 14, RsScaleSubpelMask = (1 << 14) - 1, RsScaleExtraBits = 8, RsScaleExtraOff = 1 << 7;

    /// <summary>The upscaled sample of plane <paramref name="plane"/> at index (x + y * upscaled width).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void UpscaleKernel(Index1D index, ArrayView<int> dst, ArrayView<int> src, ArrayView<int> st, ArrayView<int> tab, int plane)
    {
        int ssx = plane > 0 ? st[Av1FrameMeta.SsX] : 0, ssy = plane > 0 ? st[Av1FrameMeta.SsY] : 0;
        int w2 = (st[Av1FrameMeta.UpscaledWidth] + ssx) >> ssx;
        int h = (st[Av1FrameMeta.FrameHeight] + ssy) >> ssy;      // the plane's crop height
        if (index >= w2 * h) return;
        int y = index / w2, x = index - y * w2, row = st[Av1FrameMeta.PlaneAt + plane] + y * st[Av1FrameMeta.PlaneStride + plane];
        dst[row + x] = Sample(src, row, st, tab, plane, x);
    }

    /// <summary>The upscaled sample <paramref name="x"/> of a row of plane <paramref name="plane"/> whose downscaled samples begin at <paramref name="row"/>.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    public static int Sample(ArrayView<int> src, int row, ArrayView<int> st, ArrayView<int> tab, int plane, int x)
    {
        int ssx = plane > 0 ? st[Av1FrameMeta.SsX] : 0;
        int w1 = (st[Av1FrameMeta.FrameWidth] + ssx) >> ssx;      // ROUND_POWER_OF_TWO(cm->width, ss_x)
        int w2 = (st[Av1FrameMeta.UpscaledWidth] + ssx) >> ssx;
        int step = ((w1 << RsScaleSubpelBits) + w2 / 2) / w2;
        // get_upscale_convolve_x0
        int err = w2 * step - (w1 << RsScaleSubpelBits);
        int x0 = (-((w2 - w1) << (RsScaleSubpelBits - 1)) + w2 / 2) / w2 + RsScaleExtraOff - err / 2;
        int x0qn = (int)((uint)x0 & RsScaleSubpelMask);
        int denom = st[Av1FrameMeta.SuperresDenom];
        int tileCols = st[Av1FrameMeta.TileCols];
        // the tile column of x (av1_upscale_normative_rows walks them, carrying x0_qn)
        int dx0 = 0, dx1 = 0, ux0 = 0, j = 0;
        for (; j < tileCols; j++)
        {
            dx0 = st[Av1FrameMeta.MiColStarts + j] << (2 - ssx);
            dx1 = st[Av1FrameMeta.MiColStarts + j + 1] << (2 - ssx);
            ux0 = dx0 * denom / 8;
            int ux1 = j == tileCols - 1 ? w2 : dx1 * denom / 8;
            if (x < ux1) break;
            x0qn += (ux1 - ux0) * step - ((dx1 - dx0) << RsScaleSubpelBits);
        }
        bool padLeft = j == 0, padRight = j == tileCols - 1;
        int xqn = x0qn + (x - ux0) * step;
        int bse = dx0 - 1 - 3 + (xqn >> RsScaleSubpelBits);   // input - 1, then src -= UPSCALE_NORMATIVE_TAPS / 2 - 1
        int filter = Av1Tables.ResizeFilterNormative + ((xqn & RsScaleSubpelMask) >> RsScaleExtraBits) * 8;
        int sum = 0;
        for (int k = 0; k < 8; k++)
        {
            int p = bse + k;
            if (padLeft && p < dx0) p = dx0;            // left frame edge: input[0] replicated
            if (padRight && p > dx1 - 1) p = dx1 - 1;   // right edge: the last tile's last sample replicated
            sum += src[row + p] * tab[filter + k];
        }
        int v = (sum + 64) >> 7;
        int max = (1 << st[Av1FrameMeta.BitDepth]) - 1;
        return v < 0 ? 0 : (v > max ? max : v);
    }
}

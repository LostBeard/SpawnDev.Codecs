// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp's `autofilter` (filter_enc.c VP8StoreFilterStats, VP8AdjustFilterStrength): every macroblock is filtered with the
// strengths around its segment's (inner edges only), each result is compared with the source by SSIM, and each segment takes the
// strength with the largest sum.
//
//   StoreKernel   after a macroblock's last stage in the coding pass: its reconstruction, 384 bytes, into `recon`
//   TryKernel     a thread per macroblock and strength: the filter on a copy, the SSIM of the macroblock
//   SumKernel     a thread per segment and strength: the sums, in raster order (a sum of doubles depends on the order)
//   ChooseKernel  one thread: the best strength of each segment
//
// The SSIMs are doubles in libwebp and the choice compares their sums: the kernels are loaded with exact doubles.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using M = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncMeta;

namespace SpawnDev.Codecs.Images.WebP.Lossy;

internal static class WebPLossyFilterSearchKernels
{
    /// <summary>Bytes of a macroblock: 16x16 luma, then rows of 8 U and 8 V samples.</summary>
    public const int MbBytes = 384;

    /// <summary>Strengths a macroblock tries: 0 and at most 16 others (1..63 in steps of 4).</summary>
    public const int Tries = 17;

    /// <summary>Macroblocks per launch of <see cref="TryKernel"/> and <see cref="SumKernel"/>.</summary>
    public const int MbsPerLaunch = 1024;

    private const int Levels = 64;

    /// <summary>Doubles of the sums: a row of strengths per segment.</summary>
    public const int Sums = 4 * Levels;

    /// <summary>Thread g of a diagonal's launch: macroblock (x - 2g, row + g), whose yuv_out is in the row's scratch.</summary>
    public static void StoreKernel(Index1D g, ArrayView<byte> work, ArrayView<int> state, ArrayView<int> meta,
        [ExclusiveWordWrites] ArrayView<byte> recon, int row, int x)
    {
        if (meta[M.Error] != 0) return;
        int y = row + g, mx = x - 2 * g;
        int from = meta[M.WorkScratchOff] + y * WebPLossyEncodeRowKernel.ByteScratchSize
            + state[meta[M.StScratchOff] + y * WebPLossyEncodeRowKernel.IntScratchSize + WebPLossyEncodeRowKernel.IRowOut];
        int to = (y * meta[M.MbW] + mx) * MbBytes;
        for (int j = 0; j < 16; ++j)
            for (int i = 0; i < 16; ++i) recon[to + j * 16 + i] = work[from + j * WebPLossyEncodeRowKernel.BPS + i];
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 16; ++i) recon[to + 256 + j * 16 + i] = work[from + j * WebPLossyEncodeRowKernel.BPS + 16 + i];
    }

    /// <summary>The <paramref name="k"/>-th strength (0: none) a macroblock with this start strength and quantizer tries, -1 when there is none.</summary>
    private static int LevelOf(int k, int level0, int quant)
    {
        if (k == 0) return 0;
        int step = 2 * quant >= 4 ? 4 : 1;
        int first = level0 - quant;
        if (first < 1) first += (1 - first + step - 1) / step * step;   // the first one above 0
        int level = first + (k - 1) * step;
        return (level <= level0 + quant) & (level < Levels) ? level : -1;
    }

    /// <summary>Thread i: macroblock first + i / Tries, strength i % Tries: scores[i] = GetMBSSIM.</summary>
    public static void TryKernel(Index1D i, ArrayView<byte> yuv, ArrayView<int> mbRecs, ArrayView<int> meta, ArrayView<byte> recon, ArrayView<double> scores, int first)
    {
        int mbW = meta[M.MbW], total = mbW * meta[M.MbH];
        int mb = first + i / Tries, k = i % Tries;
        if ((meta[M.Error] != 0) | (mb >= total)) return;
        int r = mb * M.MbStride;
        if ((mbRecs[r + M.MbType] == 1) & (mbRecs[r + M.MbSkip] != 0)) return;
        int s = M.Seg + mbRecs[r + M.MbSegment] * M.SegStride;
        int level = LevelOf(k, meta[s + M.SFStrength], meta[s + M.SQuant]);
        if (level < 0) return;

        var a = LocalMemory.Allocate<int>(MbBytes);   // the source (VP8IteratorImport: the last column and row repeat)
        var b = LocalMemory.Allocate<int>(MbBytes);   // the filtered reconstruction
        int width = meta[M.Width], height = meta[M.Height], cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        int mx = mb % mbW, my = mb / mbW;
        for (int j = 0; j < MbBytes; ++j)
        {
            b[j] = recon[mb * MbBytes + j];
            int px = j & 15, py = j >> 4;
            if (j < 256) a[j] = yuv[Min(my * 16 + py, height - 1) * width + Min(mx * 16 + px, width - 1)];
            else
            {
                int plane = px < 8 ? meta[M.YuvUOff] : meta[M.YuvVOff];
                a[j] = yuv[plane + Min(my * 8 + py - 16, ch - 1) * cw + Min(mx * 8 + (px & 7), cw - 1)];
            }
        }
        if (level > 0) Filter(b, level, meta[M.FilterSharpnessCfg], meta[M.FilterType] == 0);

        // GetMBSSIM: 10 x 10 windows of luma, row by row, then 6 x 6 of U and V in turn, column by column
        double sum = 0;
        for (int n = 0; n < 100 + 72; ++n)
        {
            bool luma = n < 100;
            int c = n - 100;
            int x = luma ? 3 + n % 10 : 1 + c / 12, y = luma ? 3 + n / 10 : 1 + (c >> 1) % 6;
            sum += Ssim(a, b, luma ? 0 : 256 + 8 * (c & 1), x, y, luma ? 16 : 8);
        }
        scores[i] = sum;
    }

    /// <summary>VP8SSIMGetClipped around (xo, yo) of a size x size plane (rows of 16) at <paramref name="o"/>.</summary>
    private static double Ssim(ArrayView<int> a, ArrayView<int> b, int o, int xo, int yo, int size)
    {
        int y0 = Max(yo - 3, 0), y1 = Min(yo + 3, size - 1), x0 = Max(xo - 3, 0), x1 = Min(xo + 3, size - 1);
        uint n = 0, xm = 0, ym = 0, xxm = 0, xym = 0, yym = 0;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
            {
                uint w = (uint)((4 - Abs(x - xo)) * (4 - Abs(y - yo)));
                uint s1 = (uint)a[o + y * 16 + x], s2 = (uint)b[o + y * 16 + x];
                n += w;
                xm += w * s1;
                ym += w * s2;
                xxm += w * s1 * s1;
                xym += w * s1 * s2;
                yym += w * s2 * s2;
            }
        // SSIMCalculation
        uint w2 = n * n;
        uint c1 = 20 * w2, c2 = 60 * w2, c3 = 64 * w2;
        ulong xmxm = (ulong)xm * xm, ymym = (ulong)ym * ym;
        double result = 1.0;   // too dark to count
        if (xmxm + ymym >= c3)
        {
            long xmym = (long)xm * ym;
            long sxy = (long)xym * n - xmym;
            ulong sxx = (ulong)xxm * n - xmxm, syy = (ulong)yym * n - ymym;
            ulong num = (2 * (ulong)(sxy < 0 ? 0 : sxy) + c2) >> 8;
            ulong den = (sxx + syy + c2) >> 8;
            ulong fnum = (2 * (ulong)xmym + c1) * num;
            ulong fden = (xmxm + ymym + c1) * den;
            result = (double)fnum / (double)fden;
        }
        return result;
    }

    /// <summary>DoFilter: the inner edges of the macroblock, columns first.</summary>
    private static void Filter(ArrayView<int> p, int level, int sharpness, bool simple)
    {
        // GetILevel
        int inner = level;
        if (sharpness > 0)
        {
            inner = sharpness > 4 ? inner >> 2 : inner >> 1;
            if (inner > 9 - sharpness) inner = 9 - sharpness;
        }
        if (inner < 1) inner = 1;
        int limit = 2 * (2 * level + inner) + 1;
        int hev = level >= 40 ? 2 : level >= 15 ? 1 : 0;
        for (int e = 0; e < 2; ++e)   // columns, then rows; in each the luma, then the chroma
        {
            int across = e == 0 ? 1 : 16, along = e == 0 ? 16 : 1;
            int count = simple ? 48 : 64;   // three luma edges, one of each chroma plane
            for (int n = 0; n < count; ++n)
            {
                int c = n - 48;
                int o = n < 48 ? 4 * (n / 16 + 1) * across + n % 16 * along : 256 + 8 * (c & 1) + 4 * across + (c >> 1) * along;
                FilterEdge(p, o, across, limit, inner, hev, simple);
            }
        }
    }

    /// <summary>One position of an edge: NeedsFilter / NeedsFilter2, Hev, DoFilter2 / DoFilter4.</summary>
    private static void FilterEdge(ArrayView<int> p, int o, int step, int limit, int inner, int hev, bool simple)
    {
        int p1 = p[o - 2 * step], p0 = p[o - step], q0 = p[o], q1 = p[o + step];
        bool filter = 4 * Abs(p0 - q0) + Abs(p1 - q1) <= limit;
        bool two = simple;
        if (filter & !simple)
        {
            int p3 = p[o - 4 * step], p2 = p[o - 3 * step], q2 = p[o + 2 * step], q3 = p[o + 3 * step];
            filter = (Abs(p3 - p2) <= inner) & (Abs(p2 - p1) <= inner) & (Abs(p1 - p0) <= inner)
                & (Abs(q3 - q2) <= inner) & (Abs(q2 - q1) <= inner) & (Abs(q1 - q0) <= inner);
            two = (Abs(p1 - p0) > hev) | (Abs(q1 - q0) > hev);
        }
        if (filter)
        {
            int a = 3 * (q0 - p0) + (two ? Clamp(p1 - q1, -128, 127) : 0);
            int a1 = Clamp((a + 4) >> 3, -16, 15), a2 = Clamp((a + 3) >> 3, -16, 15);
            int a3 = two ? 0 : (a1 + 1) >> 1;
            p[o - 2 * step] = Clamp(p1 + a3, 0, 255);
            p[o - step] = Clamp(p0 + a2, 0, 255);
            p[o] = Clamp(q0 - a1, 0, 255);
            p[o + step] = Clamp(q1 - a3, 0, 255);
        }
    }

    /// <summary>Thread i: segment i / 64, strength i % 64; the macroblocks from <paramref name="first"/> of one <see cref="TryKernel"/> launch.</summary>
    public static void SumKernel(Index1D i, ArrayView<int> mbRecs, ArrayView<int> meta, ArrayView<double> scores, ArrayView<double> sums, int first)
    {
        int segment = i / Levels, level = i % Levels;
        int s = M.Seg + segment * M.SegStride;
        int level0 = meta[s + M.SFStrength], quant = meta[s + M.SQuant];
        // the try that has this strength
        int k = -1;
        for (int j = 0; j < Tries; ++j) if (LevelOf(j, level0, quant) == level) k = j;
        if ((meta[M.Error] != 0) | (k < 0)) return;
        int end = Min(first + MbsPerLaunch, meta[M.MbW] * meta[M.MbH]);
        double sum = sums[i];
        for (int mb = first; mb < end; ++mb)
        {
            int r = mb * M.MbStride;
            bool skipped = (mbRecs[r + M.MbType] == 1) & (mbRecs[r + M.MbSkip] != 0);
            if ((mbRecs[r + M.MbSegment] == segment) & !skipped) sum += scores[(mb - first) * Tries + k];
        }
        sums[i] = sum;
    }

    /// <summary>VP8AdjustFilterStrength with statistics: the header's level stays what it was.</summary>
    public static void ChooseKernel(Index1D _, ArrayView<int> meta, ArrayView<double> sums)
    {
        if (meta[M.Error] != 0) return;
        for (int segment = 0; segment < 4; ++segment)
        {
            int bestLevel = 0;
            double best = 1.00001 * sums[segment * Levels];
            for (int level = 1; level < Levels; ++level)
            {
                double v = sums[segment * Levels + level];
                if (v > best) { best = v; bestLevel = level; }
            }
            meta[M.Seg + segment * M.SegStride + M.SFStrength] = bestLevel;
        }
    }

    private static int Min(int a, int b) => a < b ? a : b;
    private static int Max(int a, int b) => a > b ? a : b;
    private static int Abs(int v) => v < 0 ? -v : v;
    private static int Clamp(int v, int lo, int hi) => v < lo ? lo : v > hi ? hi : v;
}

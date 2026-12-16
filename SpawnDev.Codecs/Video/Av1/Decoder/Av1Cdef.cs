// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 CDEF: port of libaom v3.15.3 av1/common/cdef.c (cdef_fb_col: the 64x64 unit's strength, is_8x8_block_skip,
// cdef_prepare_fb's borders) and cdef_block.c (cdef_find_dir_c, adjust_strength, the 4:2:2 / 4:4:0 direction maps,
// cdef_filter_block_internal, constrain). libaom filters from a copy of the deblocked frame (its line / column buffers keep
// every neighbour unfiltered), with CDEF_VERY_LARGE for samples outside the mode-info area of the frame; here that copy is
// `src` and every 8x8 block of the frame is one GPU thread (all planes of the block: chroma uses the luma direction).

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1Cdef
{
    private const int VeryLarge = 0x4000;   // CDEF_VERY_LARGE

    private static int MiAt(ArrayView<int> st, int miRow, int miCol) => (miRow * st[Av1FrameMeta.MiStride] + miCol) * Av1Mi.Stride;

    private static int Msb(int v)
    {
        int n = -1;
        while (v != 0) { v >>= 1; n++; }
        return n;
    }

    private static int Constrain(int diff, int threshold, int damping)
    {
        if (threshold == 0) return 0;
        int shift = damping - Msb(threshold);
        shift = shift < 0 ? 0 : shift;
        int a = diff < 0 ? -diff : diff;
        int v = threshold - (a >> shift);
        v = v < 0 ? 0 : (v > a ? a : v);
        return diff < 0 ? -v : (diff > 0 ? v : 0);
    }

    private static int Src(ArrayView<int> src, int at, int stride, int w, int h, int x, int y)
        => (x < 0 || y < 0 || x >= w || y >= h) ? VeryLarge : src[at + y * stride + x];

    // cdef_directions (section 7.15.3) as (dy, dx) pairs: [dir][k] = offsets k = 0 (1 step), 1 (2 steps)
    private static void Dir(int d, int k, out int dy, out int dx)
    {
        d &= 7;
        // { -1,1 / -2,2 }, { 0,1 / -1,2 }, { 0,1 / 0,2 }, { 0,1 / 1,2 }, { 1,1 / 2,2 }, { 1,0 / 2,1 }, { 1,0 / 2,0 }, { 1,0 / 2,-1 }
        if (d == 0) { dy = k == 0 ? -1 : -2; dx = k == 0 ? 1 : 2; }
        else if (d == 1) { dy = k == 0 ? 0 : -1; dx = k == 0 ? 1 : 2; }
        else if (d == 2) { dy = 0; dx = k == 0 ? 1 : 2; }
        else if (d == 3) { dy = k == 0 ? 0 : 1; dx = k == 0 ? 1 : 2; }
        else if (d == 4) { dy = k == 0 ? 1 : 2; dx = k == 0 ? 1 : 2; }
        else if (d == 5) { dy = k == 0 ? 1 : 2; dx = k == 0 ? 0 : 1; }
        else if (d == 6) { dy = k == 0 ? 1 : 2; dx = 0; }
        else { dy = k == 0 ? 1 : 2; dx = k == 0 ? 0 : -1; }
    }

    /// <summary>
    /// CDEF of one 8x8 block (thread over the frame's 8x8 blocks, MiCols / 2 x MiRows / 2): skipped when its 64x64 unit has
    /// no strength (-1, every block skipped) or all of its 4x4s are skip_txfm.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CdefKernel(Index1D index, ArrayView<int> fb, ArrayView<int> src, ArrayView<int> st, ArrayView<int> mi, ArrayView<int> scratch)
    {
        int miRows = st[Av1FrameMeta.MiRows], miCols = st[Av1FrameMeta.MiCols];
        int bcols = (miCols + 1) >> 1, brows = (miRows + 1) >> 1;
        if (index >= bcols * brows) return;
        int by = index / bcols, bx = index - by * bcols;
        int miRow = by * 2, miCol = bx * 2;
        // libaom keeps cdef_strength in the block's (shared) mode info: the unit's strength is that of the block covering its
        // top-left 4x4, stored where that block starts (a 128-wide / -tall block covers several 64x64 units)
        int origin = mi[MiAt(st, miRow & ~15, miCol & ~15) + Av1Mi.Origin];
        int strengthIdx = mi[MiAt(st, (origin >> 16) & ~15, (origin & 0xFFFF) & ~15) + Av1Mi.CdefStrength];
        if (strengthIdx < 0) return;   // never coded: every block of the unit is skipped (libaom: cdef_count 0)
        // is_8x8_block_skip
        bool skip = true;
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 2; c++)
                if (miRow + r < miRows && miCol + c < miCols && mi[MiAt(st, miRow + r, miCol + c) + Av1Mi.Skip] == 0) skip = false;
        if (skip) return;
        int yPri = st[Av1FrameMeta.CdefYPri + strengthIdx], ySec = st[Av1FrameMeta.CdefYSec + strengthIdx];
        int uvPri = st[Av1FrameMeta.CdefUvPri + strengthIdx], uvSec = st[Av1FrameMeta.CdefUvSec + strengthIdx];
        int numPlanes = st[Av1FrameMeta.NumPlanes];
        bool yZero = yPri == 0 && ySec == 0, uvZero = numPlanes == 1 || (uvPri == 0 && uvSec == 0);
        if (yZero && uvZero) return;
        int bd = st[Av1FrameMeta.BitDepth];
        int coeffShift = bd - 8;
        int damping0 = st[Av1FrameMeta.CdefDamping];
        // cdef_find_dir_c over the luma 8x8 (inside the frame's mode-info area)
        int lStride = st[Av1FrameMeta.PlaneStride];
        int lAt = st[Av1FrameMeta.PlaneAt] + (by * 8) * lStride + bx * 8;
        int sAt = index * 128;   // partial[8][15] + cost[8]
        for (int i = 0; i < 120; i++) scratch[sAt + i] = 0;
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
            {
                int x = (src[lAt + i * lStride + j] >> coeffShift) - 128;
                scratch[sAt + 0 * 15 + i + j] += x;
                scratch[sAt + 1 * 15 + i + j / 2] += x;
                scratch[sAt + 2 * 15 + i] += x;
                scratch[sAt + 3 * 15 + 3 + i - j / 2] += x;
                scratch[sAt + 4 * 15 + 7 + i - j] += x;
                scratch[sAt + 5 * 15 + 3 - i / 2 + j] += x;
                scratch[sAt + 6 * 15 + j] += x;
                scratch[sAt + 7 * 15 + i / 2 + j] += x;
            }
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
        for (int i = 0; i < 8; i++)
        {
            int a = scratch[sAt + 2 * 15 + i], b = scratch[sAt + 6 * 15 + i];
            c2 += a * a;
            c6 += b * b;
        }
        c2 *= 105;   // div_table[8]
        c6 *= 105;
        for (int i = 0; i < 7; i++)
        {
            int dt = Div(i + 1);
            int a0 = scratch[sAt + i], a1 = scratch[sAt + 14 - i];
            int b0 = scratch[sAt + 4 * 15 + i], b1 = scratch[sAt + 4 * 15 + 14 - i];
            c0 += (a0 * a0 + a1 * a1) * dt;
            c4 += (b0 * b0 + b1 * b1) * dt;
        }
        c0 += scratch[sAt + 7] * scratch[sAt + 7] * 105;
        c4 += scratch[sAt + 4 * 15 + 7] * scratch[sAt + 4 * 15 + 7] * 105;
        c1 = OddCost(scratch, sAt + 1 * 15);
        c3 = OddCost(scratch, sAt + 3 * 15);
        c5 = OddCost(scratch, sAt + 5 * 15);
        c7 = OddCost(scratch, sAt + 7 * 15);
        int bestCost = 0, bestDir = 0;
        for (int i = 0; i < 8; i++)
        {
            int c = i == 0 ? c0 : i == 1 ? c1 : i == 2 ? c2 : i == 3 ? c3 : i == 4 ? c4 : i == 5 ? c5 : i == 6 ? c6 : c7;
            if (c > bestCost) { bestCost = c; bestDir = i; }
        }
        int o = (bestDir + 4) & 7;
        int oc = o == 0 ? c0 : o == 1 ? c1 : o == 2 ? c2 : o == 3 ? c3 : o == 4 ? c4 : o == 5 ? c5 : o == 6 ? c6 : c7;
        int var = (bestCost - oc) >> 10;

        int ssxC = st[Av1FrameMeta.SsX], ssyC = st[Av1FrameMeta.SsY];
        for (int p = 0; p < numPlanes; p++)
        {
            if (p > 0 && uvZero) break;
            int ssx = p > 0 ? ssxC : 0, ssy = p > 0 ? ssyC : 0;
            int pri = (p == 0 ? yPri : uvPri) << coeffShift;
            int sec = (p == 0 ? ySec : uvSec) << coeffShift;
            int damping = damping0 + coeffShift - (p != 0 ? 1 : 0);
            int dir = bestDir;
            if (p > 0 && ssx != ssy)
            {
                // conv422 { 7, 0, 2, 4, 5, 6, 6, 6 }, conv440 { 1, 2, 2, 2, 3, 4, 6, 0 }
                dir = ssx != 0
                    ? (dir == 0 ? 7 : dir == 1 ? 0 : dir == 2 ? 2 : dir == 3 ? 4 : dir == 4 ? 5 : 6)
                    : (dir == 0 ? 1 : dir <= 3 ? 2 : dir == 4 ? 3 : dir == 5 ? 4 : dir == 6 ? 6 : 0);
            }
            int t = p > 0 ? pri : AdjustStrength(pri, var);
            bool enPri = t != 0, enSec = sec != 0;
            if (!enPri && !enSec) continue;
            int fdir = pri != 0 ? dir : 0;
            bool clip = enPri && enSec;
            int priTap0 = ((t >> coeffShift) & 1) != 0 ? 3 : 4, priTap1 = ((t >> coeffShift) & 1) != 0 ? 3 : 2;
            int stride = st[Av1FrameMeta.PlaneStride + p];
            int at = st[Av1FrameMeta.PlaneAt + p];
            int w = (miCols * 4) >> ssx, h = (miRows * 4) >> ssy;
            int x0 = (bx * 8) >> ssx, y0 = (by * 8) >> ssy;
            int bw = 8 >> ssx, bh = 8 >> ssy;
            for (int i = 0; i < bh; i++)
                for (int j = 0; j < bw; j++)
                {
                    int yy = y0 + i, xx = x0 + j;
                    int x = src[at + yy * stride + xx];
                    int sum = 0, max = x, min = x;
                    for (int k = 0; k < 2; k++)
                    {
                        if (enPri)
                        {
                            Dir(fdir, k, out int dy, out int dx);
                            int p0 = Src(src, at, stride, w, h, xx + dx, yy + dy);
                            int p1 = Src(src, at, stride, w, h, xx - dx, yy - dy);
                            int tap = k == 0 ? priTap0 : priTap1;
                            sum += tap * Constrain(p0 - x, t, damping);
                            sum += tap * Constrain(p1 - x, t, damping);
                            if (clip)
                            {
                                if (p0 != VeryLarge && p0 > max) max = p0;
                                if (p1 != VeryLarge && p1 > max) max = p1;
                                if (p0 < min) min = p0;
                                if (p1 < min) min = p1;
                            }
                        }
                        if (enSec)
                        {
                            Dir(fdir + 2, k, out int dya, out int dxa);
                            Dir(fdir + 6, k, out int dyb, out int dxb);   // dir - 2 (mod 8)
                            int s0 = Src(src, at, stride, w, h, xx + dxa, yy + dya);
                            int s1 = Src(src, at, stride, w, h, xx - dxa, yy - dya);
                            int s2 = Src(src, at, stride, w, h, xx + dxb, yy + dyb);
                            int s3 = Src(src, at, stride, w, h, xx - dxb, yy - dyb);
                            if (clip)
                            {
                                if (s0 != VeryLarge && s0 > max) max = s0;
                                if (s1 != VeryLarge && s1 > max) max = s1;
                                if (s2 != VeryLarge && s2 > max) max = s2;
                                if (s3 != VeryLarge && s3 > max) max = s3;
                                if (s0 < min) min = s0;
                                if (s1 < min) min = s1;
                                if (s2 < min) min = s2;
                                if (s3 < min) min = s3;
                            }
                            int tap = k == 0 ? 2 : 1;   // cdef_sec_taps
                            sum += tap * Constrain(s0 - x, sec, damping);
                            sum += tap * Constrain(s1 - x, sec, damping);
                            sum += tap * Constrain(s2 - x, sec, damping);
                            sum += tap * Constrain(s3 - x, sec, damping);
                        }
                    }
                    int y = x + ((8 + sum - (sum < 0 ? 1 : 0)) >> 4);
                    if (clip) y = y < min ? min : (y > max ? max : y);
                    fb[at + yy * stride + xx] = y;
                }
        }
    }

    private static int Div(int n) => n == 1 ? 840 : n == 2 ? 420 : n == 3 ? 280 : n == 4 ? 210 : n == 5 ? 168 : n == 6 ? 140 : n == 7 ? 120 : 105;

    private static int OddCost(ArrayView<int> s, int p)
    {
        int c = 0;
        for (int j = 0; j < 5; j++) c += s[p + 3 + j] * s[p + 3 + j];
        c *= 105;
        for (int j = 0; j < 3; j++) c += (s[p + j] * s[p + j] + s[p + 10 - j] * s[p + 10 - j]) * Div(2 * j + 2);
        return c;
    }

    /// <summary>adjust_strength.</summary>
    private static int AdjustStrength(int strength, int var)
    {
        int i = (var >> 6) != 0 ? Msb(var >> 6) : 0;
        i = i > 12 ? 12 : i;
        return var != 0 ? (strength * (4 + i) + 8) >> 4 : 0;
    }
}

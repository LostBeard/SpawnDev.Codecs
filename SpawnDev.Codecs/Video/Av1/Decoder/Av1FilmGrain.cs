// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 film grain synthesis (applied to the output picture only; the reference frame stays clean): port of libaom v3.15.3
// av1/decoder/grain_synthesis.c (get_random_number, init_random_generator, generate_luma_grain_block,
// generate_chroma_grain_blocks with init_arrays' AR positions, init_scaling_function, scale_LUT, add_noise_to_block[_hbd],
// the 32x32 block offsets and boundary overlaps), in the per-sample form of the AV1 spec's noise stripes (7.18.3.5), which
// libaom's line / column buffers compute. The grain templates, scaling tables and block offsets are one setup thread; every
// output sample is then one thread.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>The film grain parameter block (host-filled from the frame header) and the setup's regions after it.</summary>
internal static class Av1Grain
{
    public const int Seed = 0, NumY = 1, PointYValue = 2, PointYScaling = 16, Csfl = 30, NumCb = 31, PointCbValue = 32,
        PointCbScaling = 42, NumCr = 52, PointCrValue = 53, PointCrScaling = 63, ScalingShift = 73, ArLag = 74,
        ArY = 75 /* 24, +128 */, ArCb = 99 /* 25 */, ArCr = 124 /* 25 */, ArShift = 149, GrainScaleShift = 150,
        CbMult = 151, CbLumaMult = 152, CbOffset = 153, CrMult = 154, CrLumaMult = 155, CrOffset = 156, Overlap = 157,
        ClipRestricted = 158, McIdentity = 159, BitDepth = 160, SsX = 161, SsY = 162, Width = 163, Height = 164,
        NumPlanes = 165, Params = 168;
    public const int LumaGrain = 168;                       // 73 x 82
    public const int CbGrain = LumaGrain + 73 * 82;         // chroma: up to 73 x 82
    public const int CrGrain = CbGrain + 73 * 82;
    public const int ScaleY = CrGrain + 73 * 82;            // 256 each
    public const int ScaleCb = ScaleY + 256, ScaleCr = ScaleCb + 256;
    public const int Offsets = ScaleCr + 256;               // per stripe x block: the 8-bit random offset
    public static int Size(int width, int height) => Offsets + Stripes(height) * Blocks(width);
    public static int Stripes(int height) => ((height + 1) / 2 + 15) / 16;
    public static int Blocks(int width) => ((width + 1) / 2 + 15) / 16;
}

internal static class Av1FilmGrain
{
    private static int Random(ref int reg, int bits)
    {
        int bit = ((reg >> 0) ^ (reg >> 1) ^ (reg >> 3) ^ (reg >> 12)) & 1;
        reg = (reg >> 1) | (bit << 15);
        return (reg >> (16 - bits)) & ((1 << bits) - 1);
    }

    private static int InitRandom(int lumaLine, int seed)
    {
        int reg = seed & 0xFFFF;
        int lumaNum = lumaLine >> 5;
        reg ^= ((lumaNum * 37 + 178) & 255) << 8;
        reg ^= (lumaNum * 173 + 105) & 255;
        return reg;
    }

    private static int Clamp(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);

    /// <summary>The grain templates, scaling tables and block offsets (one thread).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SetupKernel(Index1D index, ArrayView<int> g, ArrayView<int> tab)
    {
        if (index != 0) return;
        int bd = g[Av1Grain.BitDepth], ssx = g[Av1Grain.SsX], ssy = g[Av1Grain.SsY];
        int gaussShift = 12 - bd + g[Av1Grain.GrainScaleShift];
        int lag = g[Av1Grain.ArLag];
        int numPos = 2 * lag * (lag + 1);
        int arShift = g[Av1Grain.ArShift];
        int round = 1 << (arShift - 1);
        int gmin = -(1 << (bd - 1)), gmax = (1 << (bd - 1)) - 1;
        int numY = g[Av1Grain.NumY];
        bool csfl = g[Av1Grain.Csfl] != 0;
        // luma template 73 x 82 (the generator starts from the seed itself)
        int reg = g[Av1Grain.Seed] & 0xFFFF;
        for (int i = 0; i < 73; i++)
            for (int j = 0; j < 82; j++)
                g[Av1Grain.LumaGrain + i * 82 + j] = numY == 0 ? 0
                    : (tab[Av1Tables.GaussianSequence + Random(ref reg, 11)] + ((1 << gaussShift) >> 1)) >> gaussShift;
        if (numY != 0)
            for (int i = 3; i < 73; i++)
                for (int j = 3; j < 82 - 3; j++)
                {
                    int wsum = 0, pos = 0;
                    for (int r = -lag; r <= 0; r++)
                        for (int c = -lag; c <= lag; c++)
                        {
                            if (r == 0 && c == 0) break;
                            wsum += (g[Av1Grain.ArY + pos] - 128) * g[Av1Grain.LumaGrain + (i + r) * 82 + j + c];
                            pos++;
                        }
                    int at = Av1Grain.LumaGrain + i * 82 + j;
                    g[at] = Clamp(g[at] + ((wsum + round) >> arShift), gmin, gmax);
                }
        // chroma templates
        int ch = 3 + (2 >> ssy) * 3 + (32 >> ssy) * 2, cw = 3 + (2 >> ssx) * 3 + (32 >> ssx) * 2 + (2 >> ssx) * 3 + 3;
        bool applyCb = g[Av1Grain.NumCb] != 0 || csfl, applyCr = g[Av1Grain.NumCr] != 0 || csfl;
        reg = InitRandom(7 << 5, g[Av1Grain.Seed]);
        for (int i = 0; i < ch; i++)
            for (int j = 0; j < cw; j++)
                g[Av1Grain.CbGrain + i * cw + j] = !applyCb ? 0
                    : (tab[Av1Tables.GaussianSequence + Random(ref reg, 11)] + ((1 << gaussShift) >> 1)) >> gaussShift;
        reg = InitRandom(11 << 5, g[Av1Grain.Seed]);
        for (int i = 0; i < ch; i++)
            for (int j = 0; j < cw; j++)
                g[Av1Grain.CrGrain + i * cw + j] = !applyCr ? 0
                    : (tab[Av1Tables.GaussianSequence + Random(ref reg, 11)] + ((1 << gaussShift) >> 1)) >> gaussShift;
        for (int i = 3; i < ch; i++)
            for (int j = 3; j < cw - 3; j++)
            {
                int wcb = 0, wcr = 0, pos = 0;
                for (int r = -lag; r <= 0; r++)
                    for (int c = -lag; c <= lag; c++)
                    {
                        if (r == 0 && c == 0) break;
                        wcb += (g[Av1Grain.ArCb + pos] - 128) * g[Av1Grain.CbGrain + (i + r) * cw + j + c];
                        wcr += (g[Av1Grain.ArCr + pos] - 128) * g[Av1Grain.CrGrain + (i + r) * cw + j + c];
                        pos++;
                    }
                if (numY != 0)
                {
                    // the luma term: the average of the co-located luma grain
                    int ly = ((i - 3) << ssy) + 3, lx = ((j - 3) << ssx) + 3;
                    int av = 0;
                    for (int k = ly; k < ly + ssy + 1; k++)
                        for (int l = lx; l < lx + ssx + 1; l++) av += g[Av1Grain.LumaGrain + k * 82 + l];
                    av = (av + ((1 << (ssy + ssx)) >> 1)) >> (ssy + ssx);
                    wcb += (g[Av1Grain.ArCb + pos] - 128) * av;
                    wcr += (g[Av1Grain.ArCr + pos] - 128) * av;
                }
                if (applyCb) { int at = Av1Grain.CbGrain + i * cw + j; g[at] = Clamp(g[at] + ((wcb + round) >> arShift), gmin, gmax); }
                if (applyCr) { int at = Av1Grain.CrGrain + i * cw + j; g[at] = Clamp(g[at] + ((wcr + round) >> arShift), gmin, gmax); }
            }
        // scaling functions (chroma_scaling_from_luma: the luma one for both)
        ScalingFunction(g, Av1Grain.PointYValue, Av1Grain.PointYScaling, numY, Av1Grain.ScaleY);
        if (csfl)
        {
            for (int i = 0; i < 256; i++) { g[Av1Grain.ScaleCb + i] = g[Av1Grain.ScaleY + i]; g[Av1Grain.ScaleCr + i] = g[Av1Grain.ScaleY + i]; }
        }
        else
        {
            ScalingFunction(g, Av1Grain.PointCbValue, Av1Grain.PointCbScaling, g[Av1Grain.NumCb], Av1Grain.ScaleCb);
            ScalingFunction(g, Av1Grain.PointCrValue, Av1Grain.PointCrScaling, g[Av1Grain.NumCr], Av1Grain.ScaleCr);
        }
        // the 32x32 block offsets: one generator per 32-row stripe, one 8-bit number per block
        int w = g[Av1Grain.Width], h = g[Av1Grain.Height];
        int stripes = Av1Grain.Stripes(h), blocks = Av1Grain.Blocks(w);
        for (int s = 0; s < stripes; s++)
        {
            reg = InitRandom(s * 32, g[Av1Grain.Seed]);
            for (int b = 0; b < blocks; b++) g[Av1Grain.Offsets + s * blocks + b] = Random(ref reg, 8);
        }
    }

    /// <summary>init_scaling_function; libaom's int64 x * delta computed exactly in 32 bits.</summary>
    private static void ScalingFunction(ArrayView<int> g, int valueAt, int scalingAt, int n, int lut)
    {
        if (n == 0) { for (int i = 0; i < 256; i++) g[lut + i] = 0; return; }
        for (int i = 0; i < g[valueAt]; i++) g[lut + i] = g[scalingAt];
        for (int p = 0; p < n - 1; p++)
        {
            int dy = g[scalingAt + p + 1] - g[scalingAt + p];
            int dx = g[valueAt + p + 1] - g[valueAt + p];
            int q = (65536 + (dx >> 1)) / dx;   // delta = dy * q
            int qh = q >> 8, ql = q & 255;
            for (int x = 0; x < dx; x++)
            {
                int t = x * dy;
                // (t * q + 32768) >> 16 with t * q = (t * qh) * 256 + t * ql
                int a = t * qh, b2 = t * ql + 32768;
                g[lut + g[valueAt + p] + x] = g[scalingAt + p] + ((a + (b2 >> 8)) >> 8);
            }
        }
        for (int i = g[valueAt + n - 1]; i < 256; i++) g[lut + i] = g[scalingAt + n - 1];
    }

    private static int ScaleLut(ArrayView<int> g, int lut, int index, int bd)
    {
        int x = index >> (bd - 8);
        if (bd == 8 || x == 255) return g[lut + x];
        return g[lut + x] + (((g[lut + x + 1] - g[lut + x]) * (index & ((1 << (bd - 8)) - 1)) + (1 << (bd - 9))) >> (bd - 8));
    }

    /// <summary>The grain of block <paramref name="b"/> of stripe <paramref name="s"/> at (ii, jj) of the plane's template.</summary>
    private static int G(ArrayView<int> g, int plane, int psx, int psy, int s, int b, int ii, int jj)
    {
        int rnd = g[Av1Grain.Offsets + s * Av1Grain.Blocks(g[Av1Grain.Width]) + b];
        int offX = rnd >> 4, offY = rnd & 15;
        int px = psx != 0 ? 6 + offX : 9 + offX * 2, py = psy != 0 ? 6 + offY : 9 + offY * 2;
        if (plane == 0) return g[Av1Grain.LumaGrain + (py + ii) * 82 + px + jj];
        int cw = 3 + (2 >> psx) * 3 + (32 >> psx) * 2 + (2 >> psx) * 3 + 3;
        return g[(plane == 1 ? Av1Grain.CbGrain : Av1Grain.CrGrain) + (py + ii) * cw + px + jj];
    }

    /// <summary>NoiseStripe[s][plane][ii][x]: the block's grain with the horizontal overlap of the previous block.</summary>
    private static int Stripe(ArrayView<int> g, int plane, int psx, int psy, int s, int ii, int x, bool overlap, int gmin, int gmax)
    {
        int bw = 32 >> psx;
        int b = x / bw, j = x - b * bw;
        int v = G(g, plane, psx, psy, s, b, ii, j);
        if (overlap && b > 0)
        {
            if (psx == 0 && j < 2)
            {
                int old = G(g, plane, psx, psy, s, b - 1, ii, j + 32);
                v = j == 0 ? old * 27 + v * 17 : old * 17 + v * 27;
                v = Clamp((v + 16) >> 5, gmin, gmax);
            }
            else if (psx != 0 && j == 0)
            {
                int old = G(g, plane, psx, psy, s, b - 1, ii, 16);
                v = Clamp((old * 23 + v * 22 + 16) >> 5, gmin, gmax);
            }
        }
        return v;
    }

    /// <summary>The output sample of plane <paramref name="plane"/> at index (x + y * plane width): grain added (or copied).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ApplyKernel(Index1D index, ArrayView<int> outFb, ArrayView<int> fb, ArrayView<int> g, ArrayView<int> st, int plane)
    {
        int ssx = plane > 0 ? g[Av1Grain.SsX] : 0, ssy = plane > 0 ? g[Av1Grain.SsY] : 0;
        int w = g[Av1Grain.Width], h = g[Av1Grain.Height];
        int pw = (w + ssx) >> ssx, ph = (h + ssy) >> ssy;
        if (index >= pw * ph) return;
        int y = index / pw, x = index - y * pw;
        int stride = st[Av1FrameMeta.PlaneStride + plane], at = st[Av1FrameMeta.PlaneAt + plane];
        int orig = fb[at + y * stride + x];
        int bd = g[Av1Grain.BitDepth];
        bool apply = plane == 0 ? g[Av1Grain.NumY] != 0
            : (plane == 1 ? g[Av1Grain.NumCb] : g[Av1Grain.NumCr]) != 0 || g[Av1Grain.Csfl] != 0;
        if (!apply) { outFb[at + y * stride + x] = orig; return; }
        int gmin = -(1 << (bd - 1)), gmax = (1 << (bd - 1)) - 1;
        bool overlap = g[Av1Grain.Overlap] != 0;
        // NoiseImage: the stripe of the row, with the vertical overlap of the stripe above
        int rowsLog2 = 5 - ssy;
        int s = y >> rowsLog2, i = y - (s << rowsLog2);
        int noise = Stripe(g, plane, ssx, ssy, s, i, x, overlap, gmin, gmax);
        if (overlap && s > 0)
        {
            if (ssy == 0 && i < 2)
            {
                int old = Stripe(g, plane, ssx, ssy, s - 1, i + 32, x, overlap, gmin, gmax);
                noise = i == 0 ? old * 27 + noise * 17 : old * 17 + noise * 27;
                noise = Clamp((noise + 16) >> 5, gmin, gmax);
            }
            else if (ssy != 0 && i == 0)
            {
                int old = Stripe(g, plane, ssx, ssy, s - 1, 16, x, overlap, gmin, gmax);
                noise = Clamp((old * 23 + noise * 22 + 16) >> 5, gmin, gmax);
            }
        }
        int shift = g[Av1Grain.ScalingShift];
        int rnd = 1 << (shift - 1);
        int minL, maxL, minC, maxC;
        if (g[Av1Grain.ClipRestricted] != 0)
        {
            minL = 16 << (bd - 8); maxL = 235 << (bd - 8);
            minC = minL; maxC = g[Av1Grain.McIdentity] != 0 ? maxL : 240 << (bd - 8);
        }
        else { minL = 0; minC = 0; maxL = (256 << (bd - 8)) - 1; maxC = maxL; }
        int v;
        if (plane == 0)
            v = Clamp(orig + ((ScaleLut(g, Av1Grain.ScaleY, orig, bd) * noise + rnd) >> shift), minL, maxL);
        else
        {
            int lStride = st[Av1FrameMeta.PlaneStride], lAt = st[Av1FrameMeta.PlaneAt];
            int ly = y << ssy, lx = x << ssx;
            int lx1 = lx + 1 < w ? lx + 1 : w - 1;   // the even-extended luma (extend_even)
            int avgLuma = ssx != 0 ? (fb[lAt + ly * lStride + lx] + fb[lAt + ly * lStride + lx1] + 1) >> 1 : fb[lAt + ly * lStride + lx];
            int mult, lumaMult, offset;
            if (g[Av1Grain.Csfl] != 0) { mult = 0; lumaMult = 64; offset = 0; }
            else if (plane == 1) { mult = g[Av1Grain.CbMult] - 128; lumaMult = g[Av1Grain.CbLumaMult] - 128; offset = (g[Av1Grain.CbOffset] << (bd - 8)) - (1 << bd); }
            else { mult = g[Av1Grain.CrMult] - 128; lumaMult = g[Av1Grain.CrLumaMult] - 128; offset = (g[Av1Grain.CrOffset] << (bd - 8)) - (1 << bd); }
            int merged = Clamp(((avgLuma * lumaMult + mult * orig) >> 6) + offset, 0, (256 << (bd - 8)) - 1);
            v = Clamp(orig + ((ScaleLut(g, plane == 1 ? Av1Grain.ScaleCb : Av1Grain.ScaleCr, merged, bd) * noise + rnd) >> shift), minC, maxC);
        }
        outFb[at + y * stride + x] = v;
    }
}

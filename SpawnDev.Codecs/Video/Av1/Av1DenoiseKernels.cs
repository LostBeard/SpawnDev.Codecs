// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// A film's noise taken out and measured, for film grain that puts it back (Av1NoiseModel, Av1GrainEstimatorGpu).
//
// The denoiser is libaom's (aom_wiener_denoise_2d, aom_dsp/noise_model.c): blocks of 32x32 luma samples in four layers, each half a block beside the others, without the plane that goes best
// through them, under a window whose squares add up to 1 over the four; of each frequency the share stays that is more than the noise has (Wiener's filter). Two blocks go through one Fourier
// transform, one as its real part and one as its imaginary part. What libaom does and this does not: dither the result, which has to go sample after sample and costs bits; the grain that players
// add hides the steps.
//
// Every float is rounded once (ExactFloat), so that all backends make the same file. The sums for the model are integers: 32 bits of a product, kept as the sum of the lower 16 bits and that of
// the upper ones.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using static SpawnDev.Codecs.ExactFloat;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>What a launch of the denoiser works on: rows of blocks of one plane in two of the four layers. (Public because kernel parameters must be.)</summary>
public struct Av1DenoiseParams
{
    /// <summary>The plane's samples across and down.</summary>
    public int Width, Height;
    /// <summary>Where it begins in the buffers of all planes.</summary>
    public int Offset;
    /// <summary>A block's width and height as powers of 2.</summary>
    public int LogW, LogH;
    /// <summary>Pairs of blocks across: one that begins at a multiple of the block's width, and the one half a block before it.</summary>
    public int Pairs;
    /// <summary>The first row of blocks, and how far above their places they lie (0, or half a block).</summary>
    public int FirstRow, Shift;
    /// <summary>The samples' largest value.</summary>
    public int Most;
    /// <summary>What a frequency's energy is from noise alone.</summary>
    public float Noise;
    /// <summary>1 / (samples of a block); and what makes a slope of the sum of samples times distances, without its lower <see cref="Drop"/> bits.</summary>
    public float Share, SlopeX, SlopeY;
    /// <summary>Bits of those sums that a float has no room for.</summary>
    public int Drop;
    /// <summary>1: the first two layers, which begin the sums.</summary>
    public int First;
}

/// <summary>The planes that a picture's noise is measured in. (Public because kernel parameters must be.)</summary>
public struct Av1NoiseParams
{
    /// <summary>The picture's size, and that of its chroma planes as far as luma goes with them.</summary>
    public int Width, Height, ChromaWidth, ChromaHeight;
    /// <summary>Where chroma has half as many samples: 1.</summary>
    public int SsX, SsY;
    /// <summary>From a chroma row to the next, and where the two planes begin.</summary>
    public int ChromaStride, CbAt, CrAt;
    /// <summary>Blocks across, and in all.</summary>
    public int BlocksX, Blocks;
    /// <summary>The plane of a launch over one.</summary>
    public int Plane;
}

/// <summary>Kernels that take noise out of pictures and measure it (see the file header).</summary>
internal static class Av1DenoiseKernels
{
    /// <summary>The tables: a window of 32 samples, one of 16 behind it, cosines and sines of 32nds of a turn.</summary>
    public const int Window32At = 0, Window16At = 32, CosAt = 48, SinAt = 64, TableFloats = 80;

    /// <summary>What <see cref="FitKernel"/> writes for a block.</summary>
    public const int FitInts = 3;

    /// <summary>What <see cref="MeasureKernel"/> writes for a block in a plane.</summary>
    public const int MeasureInts = 4;

    /// <summary>In the list of blocks for <see cref="ObserveKernel"/>: the neighbour to the left, to the right, above is flat too.</summary>
    public const int LeftToo = 1 << 28, RightToo = 1 << 29, AboveToo = 1 << 30;

    public static float[] Tables()
    {
        var tables = new float[TableFloats];
        for (int k = 0; k < 32; k++) tables[Window32At + k] = (float)Math.Sin((k + 0.5) * Math.PI / 32);
        for (int k = 0; k < 16; k++)
        {
            tables[Window16At + k] = (float)Math.Sin((k + 0.5) * Math.PI / 16);
            tables[CosAt + k] = (float)Math.Cos(k * Math.PI / 16);
            tables[SinAt + k] = (float)Math.Sin(k * Math.PI / 16);
        }
        return tables;
    }

    // ------------------------------------------------------------------
    // Samples
    // ------------------------------------------------------------------

    /// <summary>A plane's samples as ints: bytes, or (<paramref name="wide"/> = 1) two bytes each, the lower one first.</summary>
    public static void TakeKernel(Index1D index, ArrayView<byte> plane, ArrayView<int> samples, int offset, int wide)
    {
        int i = index;
        int value = wide == 0 ? plane[i] : plane[2 * i] | (plane[2 * i + 1] << 8);
        samples[offset + i] = value;
    }

    /// <summary>The samples less what <see cref="FinishKernel"/> found to be noise, as the plane's bytes (a thread each).</summary>
    public static void PutKernel(Index1D index, ArrayView<int> samples, ArrayView<int> noise, ArrayView<byte> plane, int offset, int wide)
    {
        int i = index;
        int at = offset + (i >> wide), value = samples[at] - noise[at];
        plane[i] = (byte)(value >> (8 * (i & wide)));
    }

    /// <summary>What is noise when another denoiser's picture is given.</summary>
    public static void CompareKernel(Index1D index, ArrayView<byte> plane, ArrayView<int> samples, ArrayView<int> noise, int offset, int wide)
    {
        int i = index;
        int value = wide == 0 ? plane[i] : plane[2 * i] | (plane[2 * i + 1] << 8);
        noise[offset + i] = samples[offset + i] - value;
    }

    // ------------------------------------------------------------------
    // Without the noise
    // ------------------------------------------------------------------

    /// <summary>A sample; outside the picture that at its edge.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Sample(ArrayView<int> samples, Av1DenoiseParams p, int x, int y)
        => samples[p.Offset + IntrinsicMath.Clamp(y, 0, p.Height - 1) * p.Width + IntrinsicMath.Clamp(x, 0, p.Width - 1)];

    /// <summary>The samples of a block summed up, and times their distances from its middle in half samples: thread 2n for the pair's first block, 2n + 1 for the one half a block before it.</summary>
    public static void FitKernel(Index1D index, ArrayView<int> samples, ArrayView<int> fits, Av1DenoiseParams p)
    {
        int i = index;
        int pair = i >> 1, width = 1 << p.LogW, height = 1 << p.LogH;
        int x0 = ((pair % p.Pairs) << p.LogW) - (i & 1) * (width >> 1), y0 = ((p.FirstRow + pair / p.Pairs) << p.LogH) - p.Shift;
        int sum = 0, acrossX = 0, acrossY = 0;
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int v = Sample(samples, p, x0 + x, y0 + y);
                sum += v;
                acrossX += v * (2 * x + 1 - width);
                acrossY += v * (2 * y + 1 - height);
            }
        int half = (1 << p.Drop) >> 1;
        fits[FitInts * i] = sum;
        fits[FitInts * i + 1] = (acrossX + half) >> p.Drop;
        fits[FitInts * i + 2] = (acrossY + half) >> p.Drop;
    }

    /// <summary>
    /// Fourier transforms of 2^<paramref name="log"/> samples, one behind the other until there are <paramref name="total"/>: the input's places have their bits in reverse order, the output's not.
    /// <paramref name="sign"/>: -1 forward, 1 back (not divided by the number of samples).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transform(ArrayView<float> re, ArrayView<float> im, ArrayView<float> tables, int log, int total, float sign, uint zero)
    {
        int half = total >> 1;
        for (int stage = 0; stage < log; stage++)
        {
            int span = 1 << stage;
            for (int k = 0; k < half; k++)
            {
                int j = k & (span - 1), a = ((k - j) << 1) + j, b = a + span, turn = j << (4 - stage);
                float c = tables[CosAt + turn], s = sign * tables[SinAt + turn], xr = re[b], xi = im[b], ur = re[a], ui = im[a];
                float tr = Sub(Mul(xr, c, zero), Mul(xi, s, zero), zero), ti = Add(Mul(xr, s, zero), Mul(xi, c, zero), zero);
                re[a] = Add(ur, tr, zero);
                im[a] = Add(ui, ti, zero);
                re[b] = Sub(ur, tr, zero);
                im[b] = Sub(ui, ti, zero);
            }
        }
    }

    /// <summary>The lower <paramref name="log"/> (at most 5) bits in reverse order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Reverse(int i, int log) => (((i & 1) << 4) | ((i & 2) << 2) | (i & 4) | ((i & 8) >> 2) | ((i & 16) >> 4)) >> (5 - log);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int WindowAt(int log) => log == 5 ? Window32At : Window16At;

    /// <summary>A block's plane at the row's middle.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float PlaneRow(ArrayView<int> fits, int block, int distance, Av1DenoiseParams p, uint zero)
        => Add(Mul(fits[FitInts * block], p.Share, zero), Mul(Mul(fits[FitInts * block + 2], p.SlopeY, zero), distance, zero), zero);

    /// <summary>A row of a pair of blocks, less their planes and under the window, transformed across.</summary>
    public static void AcrossKernel(Index1D index, ArrayView<int> samples, ArrayView<int> fits, ArrayView<float> tables, ArrayView<float> work, Av1DenoiseParams p)
    {
        int i = index;
        uint zero = (uint)(p.Width >> 31);
        int width = 1 << p.LogW, height = 1 << p.LogH, pair = i >> p.LogH, y = i & (height - 1);
        int x0 = (pair % p.Pairs) << p.LogW, y0 = ((p.FirstRow + pair / p.Pairs) << p.LogH) - p.Shift + y, before = width >> 1;
        var re = LocalMemory.Allocate<float>(32);
        var im = LocalMemory.Allocate<float>(32);
        int down = 2 * y + 1 - height;
        float middleA = PlaneRow(fits, 2 * pair, down, p, zero), middleB = PlaneRow(fits, 2 * pair + 1, down, p, zero);
        float slopeA = Mul(fits[FitInts * (2 * pair) + 1], p.SlopeX, zero), slopeB = Mul(fits[FitInts * (2 * pair + 1) + 1], p.SlopeX, zero);
        float windowY = tables[WindowAt(p.LogH) + y];
        for (int x = 0; x < width; x++)
        {
            float across = 2 * x + 1 - width, window = Mul(tables[WindowAt(p.LogW) + x], windowY, zero);
            float a = Sub(Sample(samples, p, x0 + x, y0), Add(middleA, Mul(slopeA, across, zero), zero), zero);
            float b = Sub(Sample(samples, p, x0 + x - before, y0), Add(middleB, Mul(slopeB, across, zero), zero), zero);
            int at = Reverse(x, p.LogW);
            re[at] = Mul(a, window, zero);
            im[at] = Mul(b, window, zero);
        }
        Transform(re, im, tables, p.LogW, width, -1f, zero);
        int to = 2 * (((pair << p.LogH) + y) << p.LogW);
        for (int x = 0; x < width; x++)
        {
            work[to + 2 * x] = re[x];
            work[to + 2 * x + 1] = im[x];
        }
    }

    /// <summary>What of a frequency with the energy <paramref name="energy"/> stays.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Gain(float energy, float noise, uint zero)
    {
        // (energy and noise are both far from the smallest numbers where the quotient is taken; a gain of 1 / 11 where there is no more than noise)
        bool more = energy > Mul(1.1f, noise, zero);
        float gain = Div(more ? Sub(energy, noise, zero) : 1f, more ? energy : 11f);
        return gain;
    }

    /// <summary>
    /// A column of a pair of blocks and the one with the opposite frequency: transformed down, each block's frequencies weakened by what of them is noise, and transformed back. What belongs to
    /// the first block and what to the second is told by both columns together. A thread for each of the frequencies 0 to width / 2.
    /// </summary>
    public static void DownKernel(Index1D index, ArrayView<float> tables, ArrayView<float> work, Av1DenoiseParams p)
    {
        int i = index;
        uint zero = (uint)(p.Width >> 31);
        int width = 1 << p.LogW, height = 1 << p.LogH, columns = (width >> 1) + 1, pair = i / columns, x = i % columns, opposite = (width - x) & (width - 1);
        int from = (pair << p.LogH) << p.LogW;
        var re = LocalMemory.Allocate<float>(64);
        var im = LocalMemory.Allocate<float>(64);
        var backRe = LocalMemory.Allocate<float>(64);
        var backIm = LocalMemory.Allocate<float>(64);
        for (int y = 0; y < height; y++)
        {
            int at = Reverse(y, p.LogH), one = 2 * (from + (y << p.LogW) + x), other = 2 * (from + (y << p.LogW) + opposite);
            re[at] = work[one];
            im[at] = work[one + 1];
            re[height + at] = work[other];
            im[height + at] = work[other + 1];
        }
        Transform(re, im, tables, p.LogH, 2 * height, -1f, zero);
        for (int y = 0; y < height; y++)
        {
            int down = (height - y) & (height - 1);
            float zr = re[y], zi = im[y], nr = re[height + down], ni = im[height + down];
            // Z = A + iB, and at the opposite frequency conj(A) + i conj(B)
            float ar = Mul(0.5f, Add(zr, nr, zero), zero), ai = Mul(0.5f, Sub(zi, ni, zero), zero);
            float br = Mul(0.5f, Add(zi, ni, zero), zero), bi = Mul(0.5f, Sub(nr, zr, zero), zero);
            float gainA = Gain(Add(Mul(ar, ar, zero), Mul(ai, ai, zero), zero), p.Noise, zero), gainB = Gain(Add(Mul(br, br, zero), Mul(bi, bi, zero), zero), p.Noise, zero);
            ar = Mul(ar, gainA, zero);
            ai = Mul(ai, gainA, zero);
            br = Mul(br, gainB, zero);
            bi = Mul(bi, gainB, zero);
            int to = Reverse(y, p.LogH), toOther = height + Reverse(down, p.LogH);
            backRe[to] = Sub(ar, bi, zero);
            backIm[to] = Add(ai, br, zero);
            backRe[toOther] = Add(ar, bi, zero);
            backIm[toOther] = Sub(br, ai, zero);
        }
        Transform(backRe, backIm, tables, p.LogH, 2 * height, 1f, zero);
        for (int y = 0; y < height; y++)
        {
            int one = 2 * (from + (y << p.LogW) + x);
            work[one] = backRe[y];
            work[one + 1] = backIm[y];
        }
        if (opposite != x)
            for (int y = 0; y < height; y++)
            {
                int other = 2 * (from + (y << p.LogW) + opposite);
                work[other] = backRe[height + y];
                work[other + 1] = backIm[height + y];
            }
    }

    /// <summary>A row transformed back across: the blocks' samples again, with their planes, under the window once more.</summary>
    public static void BackKernel(Index1D index, ArrayView<int> fits, ArrayView<float> tables, ArrayView<float> work, Av1DenoiseParams p)
    {
        int i = index;
        uint zero = (uint)(p.Width >> 31);
        int width = 1 << p.LogW, height = 1 << p.LogH, pair = i >> p.LogH, y = i & (height - 1), at = 2 * (((pair << p.LogH) + y) << p.LogW);
        var re = LocalMemory.Allocate<float>(32);
        var im = LocalMemory.Allocate<float>(32);
        for (int x = 0; x < width; x++)
        {
            int to = Reverse(x, p.LogW);
            re[to] = work[at + 2 * x];
            im[to] = work[at + 2 * x + 1];
        }
        Transform(re, im, tables, p.LogW, width, 1f, zero);
        int down = 2 * y + 1 - height;
        float middleA = PlaneRow(fits, 2 * pair, down, p, zero), middleB = PlaneRow(fits, 2 * pair + 1, down, p, zero);
        float slopeA = Mul(fits[FitInts * (2 * pair) + 1], p.SlopeX, zero), slopeB = Mul(fits[FitInts * (2 * pair + 1) + 1], p.SlopeX, zero);
        float windowY = tables[WindowAt(p.LogH) + y];
        for (int x = 0; x < width; x++)
        {
            float across = 2 * x + 1 - width, window = Mul(tables[WindowAt(p.LogW) + x], windowY, zero);
            float planeA = Mul(Add(middleA, Mul(slopeA, across, zero), zero), window, zero), planeB = Mul(Add(middleB, Mul(slopeB, across, zero), zero), window, zero);
            work[at + 2 * x] = Mul(Add(Mul(re[x], p.Share, zero), planeA, zero), window, zero);
            work[at + 2 * x + 1] = Mul(Add(Mul(im[x], p.Share, zero), planeB, zero), window, zero);
        }
    }

    /// <summary>A sample's share from the two blocks over it in the launch's layers. Thread 0 is the plane's row <paramref name="firstY"/>.</summary>
    public static void GatherKernel(Index1D index, ArrayView<float> work, ArrayView<float> sums, Av1DenoiseParams p, int firstY)
    {
        int i = index;
        uint zero = (uint)(p.Width >> 31);
        int x = i % p.Width, y = firstY + i / p.Width, down = y + p.Shift - (p.FirstRow << p.LogH), later = x + ((1 << p.LogW) >> 1), mask = (1 << p.LogW) - 1;
        int row = (down >> p.LogH) * p.Pairs, line = down & ((1 << p.LogH) - 1);
        float a = work[2 * (((((row + (x >> p.LogW)) << p.LogH) + line) << p.LogW) + (x & mask))];
        float b = work[2 * (((((row + (later >> p.LogW)) << p.LogH) + line) << p.LogW) + (later & mask)) + 1];
        float sum = Add(a, b, zero);
        int at = p.Offset + y * p.Width + x;
        sums[at] = p.First != 0 ? sum : Add(sums[at], sum, zero);
    }

    /// <summary>The noise of a plane's samples: what the denoised picture has not, once it is rounded.</summary>
    public static void FinishKernel(Index1D index, ArrayView<int> samples, ArrayView<float> sums, ArrayView<int> noise, Av1DenoiseParams p)
    {
        int i = index;
        uint zero = (uint)(p.Width >> 31);
        int at = p.Offset + i;
        float value = Add(sums[at], 0.5f, zero);
        int rounded = value <= 0f ? 0 : value >= p.Most ? p.Most : (int)value;
        noise[at] = samples[at] - rounded;
    }

    // ------------------------------------------------------------------
    // The noise measured
    // ------------------------------------------------------------------

    /// <summary>
    /// The sums that <see cref="Av1NoiseModel.FlatBlocks"/> tells flat luma blocks by: over the block, samples and samples times distances from its middle; over the block without its border the
    /// same, the squares, and the differences to both sides, their squares and their product.
    /// </summary>
    public static void FlatKernel(Index1D index, ArrayView<int> samples, ArrayView<int> features, Av1NoiseParams p)
    {
        int i = index;
        const int size = Av1NoiseModel.BlockSize;
        int x0 = i % p.BlocksX * size, y0 = i / p.BlocksX * size;
        int sum = 0, acrossX = 0, acrossY = 0, inner = 0, innerX = 0, innerY = 0, squareLow = 0, squareHigh = 0, sumX = 0, sumY = 0, xLow = 0, xHigh = 0, yLow = 0, yHigh = 0, xyLow = 0, xyHigh = 0;
        for (int y = 0; y < size; y++)
        {
            int row = IntrinsicMath.Min(y0 + y, p.Height - 1) * p.Width, above = IntrinsicMath.Clamp(y0 + y - 1, 0, p.Height - 1) * p.Width, below = IntrinsicMath.Min(y0 + y + 1, p.Height - 1) * p.Width;
            for (int x = 0; x < size; x++)
            {
                int at = IntrinsicMath.Min(x0 + x, p.Width - 1), v = samples[row + at], dx = 2 * x + 1 - size, dy = 2 * y + 1 - size;
                sum += v;
                acrossX += v * dx;
                acrossY += v * dy;
                if ((x > 0) & (x < size - 1) & (y > 0) & (y < size - 1))
                {
                    int gx = samples[row + IntrinsicMath.Min(x0 + x + 1, p.Width - 1)] - samples[row + IntrinsicMath.Min(x0 + x - 1, p.Width - 1)], gy = samples[below + at] - samples[above + at];
                    inner += v;
                    innerX += v * dx;
                    innerY += v * dy;
                    sumX += gx;
                    sumY += gy;
                    int vv = v * v, xx = gx * gx, yy = gy * gy, xy = gx * gy;
                    squareLow += vv & 0xFFFF;
                    squareHigh += vv >> 16;
                    xLow += xx & 0xFFFF;
                    xHigh += xx >> 16;
                    yLow += yy & 0xFFFF;
                    yHigh += yy >> 16;
                    xyLow += xy & 0xFFFF;
                    xyHigh += xy >> 16;
                }
            }
        }
        int to = i * Av1NoiseModel.Features;
        features[to] = sum;
        features[to + 1] = acrossX;
        features[to + 2] = acrossY;
        features[to + 3] = inner;
        features[to + 4] = innerX;
        features[to + 5] = innerY;
        features[to + 6] = squareLow;
        features[to + 7] = squareHigh;
        features[to + 8] = sumX;
        features[to + 9] = sumY;
        features[to + 10] = xLow;
        features[to + 11] = xHigh;
        features[to + 12] = yLow;
        features[to + 13] = yHigh;
        features[to + 14] = xyLow;
        features[to + 15] = xyHigh;
    }

    /// <summary>A block in a plane (all luma blocks first, then Cb's, Cr's): the sum of its luma samples (only with luma), of its noise and of that squared.</summary>
    public static void MeasureKernel(Index1D index, ArrayView<int> samples, ArrayView<int> noise, ArrayView<int> measures, Av1NoiseParams p)
    {
        int i = index;
        const int size = Av1NoiseModel.BlockSize;
        int plane = i / p.Blocks, block = i % p.Blocks, chroma = plane > 0 ? 1 : 0;
        int width = size >> (chroma * p.SsX), height = size >> (chroma * p.SsY), x0 = block % p.BlocksX * width, y0 = block / p.BlocksX * height;
        int stride = chroma == 0 ? p.Width : p.ChromaStride, from = (plane == 0 ? 0 : plane == 1 ? p.CbAt : p.CrAt) + y0 * stride + x0;
        int across = IntrinsicMath.Min(width, (chroma == 0 ? p.Width : p.ChromaWidth) - x0), down = IntrinsicMath.Min(height, (chroma == 0 ? p.Height : p.ChromaHeight) - y0);
        int light = 0, sum = 0, low = 0, high = 0;
        for (int y = 0; y < down; y++)
            for (int x = 0; x < across; x++)
            {
                int d = noise[from + y * stride + x], square = d * d;
                sum += d;
                low += square & 0xFFFF;
                high += square >> 16;
                if (chroma == 0) light += samples[from + y * stride + x];
            }
        int to = i * MeasureInts;
        measures[to] = light;
        measures[to + 1] = sum;
        measures[to + 2] = low;
        measures[to + 3] = high;
    }

    /// <summary>
    /// For a flat block (<c>i / Entries</c> in <paramref name="list"/>: its number, and which of its neighbours are flat too) and an entry (<c>i % Entries</c>): the products of the entry and those
    /// before it, summed up over the samples whose neighbours lie in flat blocks. Entry k below 24 is the neighbour in reading order, 24 the sample itself, 25 the sum of the luma samples at its
    /// place.
    /// </summary>
    public static void ObserveKernel(Index1D index, ArrayView<int> noise, ArrayView<int> list, ArrayView<int> products, Av1NoiseParams p)
    {
        int i = index;
        const int size = Av1NoiseModel.BlockSize, lag = Av1NoiseModel.Lag, entries = Av1NoiseModel.Entries, luma = entries - 1;
        int f = i / entries, entry = i % entries, item = list[f], block = item & (LeftToo - 1), chroma = p.Plane > 0 ? 1 : 0;
        int width = size >> (chroma * p.SsX), height = size >> (chroma * p.SsY), blockX = block % p.BlocksX, blockY = block / p.BlocksX, x0 = blockX * width, y0 = blockY * height;
        int stride = chroma == 0 ? p.Width : p.ChromaStride, from = p.Plane == 0 ? 0 : p.Plane == 1 ? p.CbAt : p.CrAt;
        int left = x0 + ((item & LeftToo) != 0 ? 0 : lag), top = y0 + ((item & AboveToo) != 0 ? 0 : lag);
        int right = IntrinsicMath.Min((chroma == 0 ? p.Width : p.ChromaWidth) - lag, x0 + width - ((item & RightToo) != 0 ? 0 : lag));
        int bottom = IntrinsicMath.Min(chroma == 0 ? p.Height : p.ChromaHeight, y0 + height);
        var low = LocalMemory.Allocate<int>(entries);
        var high = LocalMemory.Allocate<int>(entries);
        for (int j = 0; j < entries; j++)
        {
            low[j] = 0;
            high[j] = 0;
        }
        bool there = (entry < luma) | (chroma != 0);
        int up = 1 << p.SsY, over = 1 << p.SsX, own = from + (entry / 7 - lag) * stride + entry % 7 - lag;
        for (int y = there ? top : bottom; y < bottom; y++)
            for (int x = left; x < right; x++)
            {
                int value = 0;
                if (entry < luma) value = noise[own + y * stride + x];
                else
                    for (int k = 0; k < up * over; k++) value += noise[((y << p.SsY) + (k >> p.SsX)) * p.Width + (x << p.SsX) + (k & (over - 1))];
                for (int j = 0; j <= entry; j++)
                {
                    int other = j == entry ? value : noise[from + (y + j / 7 - lag) * stride + x + j % 7 - lag], product = value * other;
                    low[j] += product & 0xFFFF;
                    high[j] += product >> 16;
                }
            }
        int to = 2 * (f * Av1NoiseModel.Products + entry * (entry + 1) / 2);
        for (int j = 0; j <= entry; j++)
        {
            products[to + 2 * j] = low[j] & 0xFFFF;
            products[to + 2 * j + 1] = high[j] + (low[j] >> 16);
        }
    }

    /// <summary>A product of the launch's plane summed up over <paramref name="count"/> blocks.</summary>
    public static void SumKernel(Index1D index, ArrayView<int> products, ArrayView<int> sums, int plane, int count)
    {
        int i = index;
        int low = 0, high = 0;
        for (int f = 0; f < count; f++)
        {
            int at = 2 * (f * Av1NoiseModel.Products + i);
            low += products[at];
            high += products[at + 1];
        }
        int to = 2 * (plane * Av1NoiseModel.Products + i);
        sums[to] = low & 0xFFFF;
        sums[to + 1] = high + (low >> 16);
    }
}

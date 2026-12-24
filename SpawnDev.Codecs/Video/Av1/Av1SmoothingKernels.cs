// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// A picture averaged with those around it in time (Av1InterFrameEncoderGpu.SmoothAsync), for the hidden frames that many others are predicted from: noise, which is another in every
// picture, costs bits in the hidden frame and is in every prediction from it. How much of a neighbour's sample, moved by the block's vector, counts depends on how much the two pictures differ
// around it: as much as their noise does, or the quantizer hides, and it counts; more, and it does not (Tukey's biweight function).
// The noise is estimated from the picture alone, as in J. Immerkaer, "Fast Noise Variance Estimation" (1996), without the edges.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Kernels of the filter (see the file header). Samples of the source's layout (Y, U, V, tightly packed), predictions in the reconstruction's.</summary>
internal static class Av1SmoothingKernels
{
    /// <summary>The weight of the picture's own samples, and the most another one's can have.</summary>
    public const int FullWeight = 64;
    /// <summary>The most <c>limit</c> of <see cref="AddKernel"/> can be.</summary>
    public const int MostLimit = 1 << 22;

    /// <summary>
    /// One thread per luma row: to <paramref name="rows"/> the sum of what the noise mask (1 -2 1, -2 4 -2, 1 -2 1) gives away from edges, and a picture's height further on how many samples that are.
    /// </summary>
    public static void NoiseKernel(Index1D i, ArrayView<int> src, ArrayView<int> rows, Av1FrameSeqEncodeParams p)
    {
        int y = i, w = p.Width, shift = p.BitDepth - 8, sum = 0, count = 0;
        if (y > 0 & y < p.Height - 1)
        {
            int at = p.YPlaneOff + y * w;
            for (int x = 1; x < w - 1; x++)
            {
                int a = src[at - w + x - 1], b = src[at - w + x], c = src[at - w + x + 1], d = src[at + x - 1], e = src[at + x], f = src[at + x + 1];
                int g = src[at + w + x - 1], h = src[at + w + x], k = src[at + w + x + 1];
                int across = c + 2 * f + k - a - 2 * d - g, down = g + 2 * h + k - a - 2 * b - c;
                if ((IntrinsicMath.Abs(across) + IntrinsicMath.Abs(down)) >> shift < EdgeAt)
                {
                    sum += IntrinsicMath.Abs(a + c + g + k - 2 * (b + d + f + h) + 4 * e);
                    count++;
                }
            }
        }
        rows[y] = sum;
        rows[p.Height + y] = count;
    }

    /// <summary>The Sobel gradient, both ways together, from which a sample is one of an edge, in 8-bit samples.</summary>
    private const int EdgeAt = 50;

    /// <summary>One thread per sample of a plane of the reconstruction's layout: a neighbour's sample, its last column and row repeated to the right and below.</summary>
    public static void NeighbourKernel(Index1D i, ArrayView<byte> samples, ArrayView<int> frame, Av1FrameSeqEncodeParams p, int plane)
    {
        int stride = p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane), y = i / stride, x = i - y * stride;
        int w = plane == 0 ? p.Width : p.ChromaWidth, h = plane == 0 ? p.Height : p.ChromaHeight, most = (1 << p.BitDepth) - 1;
        int at = (y < h ? y : h - 1) * w + (x < w ? x : w - 1);
        int value = p.BitDepth > 8 ? samples[2 * at] | samples[2 * at + 1] << 8 : samples[at];
        frame[(plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff) + i] = value < most ? value : most;
    }

    /// <summary>One thread per sample: the picture itself, to <paramref name="sums"/> (weighted sum and weight).</summary>
    public static void StartKernel(Index1D i, ArrayView<int> src, ArrayView<int> sums)
    {
        sums[2 * i] = src[i] * FullWeight;
        sums[2 * i + 1] = FullWeight;
    }

    /// <summary>
    /// One thread per sample: the neighbour's in <paramref name="frame"/>, where it was predicted. Its weight falls from <see cref="FullWeight"/> to 0 as the mean squared difference of the 5x5
    /// samples around, of chroma that of the luma there if it is more, rises to <paramref name="limit"/> (both in quarters).
    /// </summary>
    public static void AddKernel(Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> sums, Av1FrameSeqEncodeParams p, int limit)
    {
        int plane = i < p.UPlaneOff ? 0 : i < p.VPlaneOff ? 1 : 2, w = plane == 0 ? p.Width : p.ChromaWidth;
        int k = i - (plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff), y = k / w, x = k - y * w;
        int error = 0;
        for (int of = 0; of < (plane == 0 ? 1 : 2); of++)   // one call site
        {
            int cx = of == 0 ? x : x << Av1InterEncodeKernels.SsX(p, plane), cy = of == 0 ? y : y << Av1InterEncodeKernels.SsY(p, plane);
            int e = Difference(src, frame, p, of == 0 ? plane : 0, cx, cy);
            error = e > error ? e : error;
        }
        if (error < limit)
        {
            int near = ((limit - error) << 8) / limit, weight = (near * near * FullWeight) >> 16;
            int stride = p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane);
            sums[2 * i] += weight * frame[(plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff) + y * stride + x];
            sums[2 * i + 1] += weight;
        }
    }

    /// <summary>The mean squared difference of the samples at most two away, in quarters.</summary>
    private static int Difference(ArrayView<int> src, ArrayView<int> frame, Av1FrameSeqEncodeParams p, int plane, int x, int y)
    {
        int w = plane == 0 ? p.Width : p.ChromaWidth, h = plane == 0 ? p.Height : p.ChromaHeight, stride = p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane);
        int at = plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff, srcAt = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
        int sum = 0, count = 0;
        for (int r = y - 2; r <= y + 2; r++)
            for (int c = x - 2; c <= x + 2; c++)
                if (r >= 0 & c >= 0 & r < h & c < w)
                {
                    int d = src[srcAt + r * w + c] - frame[at + r * stride + c];
                    sum += d * d;
                    count++;
                }
        return sum * 4 / count;
    }

    /// <summary>One thread per sample of a plane: the weighted mean, as the encoder takes planes. <paramref name="from"/>: where the plane begins in the source.</summary>
    public static void EndKernel(Index1D i, ArrayView<int> sums, ArrayView<byte> samples, int from, int bitDepth)
    {
        int at = 2 * (from + i), weight = sums[at + 1], value = (sums[at] + (weight >> 1)) / weight;
        if (bitDepth > 8)
        {
            samples[2 * i] = (byte)(value & 255);
            samples[2 * i + 1] = (byte)(value >> 8);
        }
        else samples[i] = (byte)value;
    }
}

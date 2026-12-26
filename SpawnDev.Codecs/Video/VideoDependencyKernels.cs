// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// How much the pictures to come depend on each part of one (VideoDependencyGpu), for encoders that see them ahead of time. Nothing here is a codec's own: source pictures go in, a weight for
// every block of 16x16 comes out, and from it a quantizer.
//
// What a block's error D is worth to a later block that is predicted from it (independent coefficients, each coded as cheaply as its quantizer allows): a coefficient of the prediction's own
// error whose energy s is below what the quantizer leaves (T) is not coded, and all of D stays in the picture; one above is, and D only costs bits, D / s of that. So the share of D that
// counts again is T / max(T, s), the mean over the coefficients that the block has at all. With W = 1 + the sum over the blocks predicted from it of (share x their W), the best D is
// the one of a block that nothing depends on divided by W: the quantizer's step falls with the square root.
//
// All of it at half the size, blocks of 8x8 there: what is above the half size's frequencies is seldom coded. Integers only, so every backend finds the same.

using ILGPU;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video;

/// <summary>Sizes and places for the kernels of <see cref="VideoDependencyKernels"/>.</summary>
public struct VideoDependencyArgs
{
    /// <summary>The picture's size, that at half of it and at a quarter.</summary>
    public int Width, Height, HalfW, HalfH, QuarterW, QuarterH;
    /// <summary>Bytes a sample; by how much the sum of four is shifted to have 10 bits.</summary>
    public int Bytes, Shift;
    /// <summary>Blocks of 16x16 in a row and in a column.</summary>
    public int Cols, Rows;
    /// <summary>The energy of a coefficient that the quantizer leaves, in the units of <see cref="VideoDependencyKernels.Energy"/>.</summary>
    public int Threshold;
    /// <summary>What a step of a vector away from zero costs, in the units of the search's sums.</summary>
    public int LengthCost;
}

/// <summary>Where one picture's block information and that of its references are, for <see cref="VideoDependencyKernels.SpreadKernel"/>; <c>First</c> or <c>Second</c> &lt; 0: no such reference.</summary>
public struct VideoDependencyLinks
{
    /// <summary>The picture's weights, and those of its references.</summary>
    public int Weights, First, Second;
    /// <summary>The vectors and shares into the first reference and into the second.</summary>
    public int FirstPair, SecondPair;
}

/// <summary>Kernels (see the file header).</summary>
internal static class VideoDependencyKernels
{
    /// <summary>One, for shares and weights.</summary>
    public const int One = 256;
    /// <summary>The most a weight can grow to beyond its own <see cref="One"/>.</summary>
    public const int MostWeight = 1 << 20;
    /// <summary>For each block and pair of pictures: the vector (x in the upper half, in quarters of a sample at half size), the share, how many coefficients of the error are coded.</summary>
    public const int PairInts = 3;
    /// <summary>For each block of a picture: which of its own coefficients the quantizer leaves something of (two words of bits).</summary>
    public const int OwnInts = 2;
    /// <summary>Samples of working memory for each block.</summary>
    public const int WorkInts = 64;
    /// <summary>How far the search goes at a quarter of the size, and around that at half of it.</summary>
    public const int CoarseRange = 8, FineRange = 2;
    /// <summary>Coefficients that a superblock's weight is drawn towards 1 with, so that a few do not decide it.</summary>
    private const int Few = 8;

    /// <summary>One thread per sample of the half-size plane: the sum of four samples, with 10 bits.</summary>
    public static void HalfKernel(Index1D i, ArrayView<byte> luma, ArrayView<int> planes, VideoDependencyArgs a, int at)
    {
        int y = i / a.HalfW, x = i - y * a.HalfW, sum = 0;
        for (int k = 0; k < 4; k++)
        {
            int px = 2 * x + (k & 1), py = 2 * y + (k >> 1);
            if (px > a.Width - 1) px = a.Width - 1;
            if (py > a.Height - 1) py = a.Height - 1;
            int s = (py * a.Width + px) * a.Bytes;
            int value = luma[s];
            if (a.Bytes == 2) value |= luma[s + 1] << 8;
            sum += value;
        }
        planes[at + i] = (sum + ((1 << a.Shift) >> 1)) >> a.Shift;
    }

    /// <summary>One thread per sample of the quarter-size plane, which is behind the half-size one.</summary>
    public static void QuarterKernel(Index1D i, ArrayView<int> planes, VideoDependencyArgs a, int at)
    {
        int y = i / a.QuarterW, x = i - y * a.QuarterW, sum = 2;
        for (int k = 0; k < 4; k++) sum += Sample(planes, at, a.HalfW, a.HalfH, 2 * x + (k & 1), 2 * y + (k >> 1));
        planes[at + a.HalfW * a.HalfH + i] = sum >> 2;
    }

    /// <summary>A plane's sample; its edges go on outside.</summary>
    private static int Sample(ArrayView<int> planes, int at, int w, int h, int x, int y)
    {
        x = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
        y = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
        return planes[at + y * w + x];
    }

    /// <summary>The four taps of a position <paramref name="quarters"/> behind a sample, one a byte, each 4 too high; they sum to 64.</summary>
    private static int Taps(int quarters) =>
        quarters == 0 ? 4 | 68 << 8 | 4 << 16 | 4 << 24 : quarters == 1 ? 0 | 58 << 8 | 20 << 16 | 2 << 24 : quarters == 2 ? 0 | 40 << 8 | 40 << 16 | 0 << 24 : 2 | 20 << 8 | 58 << 16 | 0 << 24;

    /// <summary>A half-size plane's value at a position in quarters of a sample.</summary>
    private static int Between(ArrayView<int> planes, int at, int w, int h, int x4, int y4)
    {
        int x = x4 >> 2, y = y4 >> 2, across = Taps(x4 & 3), down = Taps(y4 & 3), sum = 0;
        for (int k = 0; k < 16; k++)
        {
            int c = k & 3, r = k >> 2;
            int weight = (((across >> (c << 3)) & 255) - 4) * (((down >> (r << 3)) & 255) - 4);
            sum += weight * Sample(planes, at, w, h, x + c - 1, y + r - 1);
        }
        return (sum + 2048) >> 12;
    }

    private static int Away(int x, int y) => IntrinsicMath.Abs(x) + IntrinsicMath.Abs(y);

    /// <summary>One thread per block: where it is in the reference, by sums of differences: every offset at a quarter of the size, those around the best at half of it, zero, and quarters of a sample there.</summary>
    public static void SearchKernel(Index1D i, ArrayView<int> planes, ArrayView<int> pairs, VideoDependencyArgs a, int from, int reference, int pair)
    {
        int row = i / a.Cols, col = i - row * a.Cols, area = a.HalfW * a.HalfH;
        int bestX = 0, bestY = 0, best = int.MaxValue;
        const int side = 2 * CoarseRange + 1;
        for (int k = 0; k < side * side; k++)
        {
            int dy = k / side, dx = k - dy * side - CoarseRange, sum = 0;
            dy -= CoarseRange;
            for (int s = 0; s < 64; s++)   // the block's 4x4 samples and two more on each side
            {
                int x = col * 4 - 2 + (s & 7), y = row * 4 - 2 + (s >> 3);
                sum += IntrinsicMath.Abs(Sample(planes, from + area, a.QuarterW, a.QuarterH, x, y) - Sample(planes, reference + area, a.QuarterW, a.QuarterH, x + dx, y + dy));
            }
            sum += Away(dx, dy) * a.LengthCost * 2;
            if (sum < best)
            {
                best = sum;
                bestX = dx;
                bestY = dy;
            }
        }
        // positions in quarters of a half-size sample from here on; the last of the first round is zero
        int centerX = bestX * 8, centerY = bestY * 8;
        best = int.MaxValue;
        const int fine = 2 * FineRange + 1, first = fine * fine + 1, all = first + 16;
        for (int k = 0; k < all; k++)
        {
            int dx, dy;
            if (k < first)
            {
                dy = k / fine;
                dx = (k - dy * fine - FineRange) * 4 + centerX;
                dy = (dy - FineRange) * 4 + centerY;
                if (k == first - 1) dx = dy = 0;
            }
            else
            {
                // eight neighbours at half a sample, then eight at a quarter
                int round = (k - first) >> 3, n = (k - first) & 7, step = 2 - round;
                if (n == 0)
                {
                    centerX = bestX;
                    centerY = bestY;
                }
                int place = n < 4 ? n : n + 1;
                dy = place / 3;
                dx = centerX + (place - dy * 3 - 1) * step;
                dy = centerY + (dy - 1) * step;
            }
            int sum = 0;
            for (int s = 0; s < 64; s++)
            {
                int x = col * 8 + (s & 7), y = row * 8 + (s >> 3);
                sum += IntrinsicMath.Abs(Sample(planes, from, a.HalfW, a.HalfH, x, y) - Between(planes, reference, a.HalfW, a.HalfH, x * 4 + dx, y * 4 + dy));
            }
            sum += (Away(dx, dy) * a.LengthCost + 2) >> 2;
            if (sum < best)
            {
                best = sum;
                bestX = dx;
                bestY = dy;
            }
        }
        pairs[pair + i * PairInts] = bestX << 16 | (bestY & 0xFFFF);
    }

    /// <summary>The Hadamard transform of the 64 values at <paramref name="at"/>, rows and columns.</summary>
    private static void Transform(ArrayView<int> work, int at)
    {
        for (int stage = 0; stage < 6; stage++)
            for (int k = 0; k < 32; k++)
            {
                int low = k & ((1 << stage) - 1), x = at + ((k - low) << 1 | low), y = x + (1 << stage);
                int p = work[x], q = work[y];
                work[x] = p + q;
                work[y] = p - q;
            }
    }

    /// <summary>A transformed value's energy: 64 times that of a coefficient with 8 bits at half size.</summary>
    private static int Energy(int value)
    {
        value >>= 2;
        return value * value;
    }

    /// <summary>One thread per block: which of the picture's own coefficients are more than the quantizer leaves.</summary>
    public static void OwnKernel(Index1D i, ArrayView<int> planes, ArrayView<int> own, ArrayView<int> work, VideoDependencyArgs a, int from, int to)
    {
        int row = i / a.Cols, col = i - row * a.Cols, at = i * WorkInts;
        for (int s = 0; s < 64; s++) work[at + s] = Sample(planes, from, a.HalfW, a.HalfH, col * 8 + (s & 7), row * 8 + (s >> 3));
        Transform(work, at);
        for (int half = 0; half < 2; half++)
        {
            int bits = 0;
            for (int s = 0; s < 32; s++)
                if (Energy(work[at + half * 32 + s]) > a.Threshold) bits |= 1 << s;
            own[to + i * OwnInts + half] = bits;
        }
    }

    /// <summary>One thread per block, after <see cref="SearchKernel"/> and <see cref="OwnKernel"/>: the share of the reference's error that counts again in it, and how many coefficients its error has.</summary>
    public static void ShareKernel(Index1D i, ArrayView<int> planes, ArrayView<int> own, ArrayView<int> pairs, ArrayView<int> work, VideoDependencyArgs a, int from, int reference, int ownAt, int pair)
    {
        int row = i / a.Cols, col = i - row * a.Cols, at = i * WorkInts, record = pair + i * PairInts;
        int vector = pairs[record], dx = vector >> 16, dy = (vector << 16) >> 16;
        for (int s = 0; s < 64; s++)
        {
            int x = col * 8 + (s & 7), y = row * 8 + (s >> 3);
            work[at + s] = Sample(planes, from, a.HalfW, a.HalfH, x, y) - Between(planes, reference, a.HalfW, a.HalfH, x * 4 + dx, y * 4 + dy);
        }
        Transform(work, at);
        int sum = 0, weights = 0, coded = 0;
        for (int half = 0; half < 2; half++)
        {
            int bits = own[ownAt + i * OwnInts + half];
            for (int s = 0; s < 32; s++)
            {
                int energy = Energy(work[at + half * 32 + s]), weight = ((bits >> s) & 1) != 0 ? 16 : 1;
                bool more = energy > a.Threshold;
                int share = One;
                if (more)
                {
                    share = a.Threshold * One / energy;
                    coded++;
                }
                sum += weight * share;
                weights += weight;
            }
        }
        pairs[record + 1] = sum / weights;
        pairs[record + 2] = coded;
    }

    /// <summary>
    /// One thread for all blocks of a picture, whose weights are complete: what each gives the blocks it is predicted from. Of two references of about the same worth both, each with a quarter
    /// of its error (half of it is in their mean), else the better one.
    /// </summary>
    public static void SpreadKernel(Index1D one, ArrayView<int> pairs, ArrayView<int> weights, VideoDependencyArgs a, VideoDependencyLinks links)
    {
        int blocks = a.Cols * a.Rows;
        for (int b = 0; b < blocks; b++)
        {
            int total = One + weights[links.Weights + b];
            int first = links.First < 0 ? 0 : pairs[links.FirstPair + b * PairInts + 1], second = links.Second < 0 ? 0 : pairs[links.SecondPair + b * PairInts + 1];
            bool both = first * 4 >= second * 3 & second * 4 >= first * 3 & links.First >= 0 & links.Second >= 0;
            for (int k = 0; k < 2; k++)
            {
                int share = k == 0 ? first : second, other = k == 0 ? second : first;
                if (both) share = (share + 2) >> 2;
                else if (share < other) share = 0;
                int amount = total * share / One;
                if (amount > 0)
                {
                    int to = k == 0 ? links.First : links.Second;
                    int vector = pairs[(k == 0 ? links.FirstPair : links.SecondPair) + b * PairInts];
                    int row = b / a.Cols, x = (b - row * a.Cols) * 32 + (vector >> 16), y = row * 32 + ((vector << 16) >> 16);
                    int mostX = (a.Cols - 1) * 32, mostY = (a.Rows - 1) * 32;
                    x = x < 0 ? 0 : x > mostX ? mostX : x;
                    y = y < 0 ? 0 : y > mostY ? mostY : y;
                    int partX = x & 31, partY = y & 31, corner = to + (y >> 5) * a.Cols + (x >> 5);
                    for (int c = 0; c < 4; c++)
                    {
                        int share4 = ((c & 1) != 0 ? partX : 32 - partX) * ((c & 2) != 0 ? partY : 32 - partY);
                        if (share4 > 0)
                        {
                            int place = corner + (c & 1) + (c >> 1) * a.Cols;
                            int sum = weights[place] + (amount * share4 >> 10);
                            weights[place] = sum > MostWeight ? MostWeight : sum;
                        }
                    }
                }
            }
        }
    }

    private static int PopCount(uint v)
    {
        v -= (v >> 1) & 0x55555555u;
        v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
        return (int)((((v + (v >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
    }

    /// <summary>
    /// One thread for a picture: what is added to its quantizer index in each superblock of 64x64 to have <paramref name="steps"/>'s for the weight, and behind them the frame's own index, for the
    /// mean of all; the superblocks' are relative to that. A block counts by its coefficients: its own in a frame without references (<paramref name="pair"/> &lt; 0), else those of its error, for
    /// what is not coded has no quantizer. <paramref name="steps"/>: from which weight on the index is one lower, two, and so on.
    /// </summary>
    public static void QuantizerKernel(Index1D one, ArrayView<int> own, ArrayView<int> pairs, ArrayView<int> weights, ArrayView<int> steps, ArrayView<int> quantizers, VideoDependencyArgs a,
        int ownAt, int pair, int weightsAt, int index)
    {
        int across = (a.Width + 63) >> 6, down = (a.Height + 63) >> 6, count = across * down;
        long frame = 0, parts = 0;
        for (int s = 0; s <= count; s++)
        {
            int weight = One;
            if (s < count)
            {
                int row = s / across, col = s - row * across, sum = Few * One, n = Few;
                for (int k = 0; k < 16; k++)
                {
                    int c = col * 4 + (k & 3), r = row * 4 + (k >> 2);
                    if (c < a.Cols & r < a.Rows)
                    {
                        int b = r * a.Cols + c;
                        int coded = pair < 0 ? PopCount((uint)own[ownAt + b * OwnInts]) + PopCount((uint)own[ownAt + b * OwnInts + 1]) : pairs[pair + b * PairInts + 2];
                        sum += coded * (One + weights[weightsAt + b]);
                        n += coded;
                    }
                }
                weight = sum / n;
                frame += sum;
                parts += n;
            }
            else weight = (int)(frame / parts);
            int lower = 0;
            for (int k = 0; k < index - 1; k++)
                if (steps[k] <= weight) lower++;
            quantizers[s] = index - lower;
        }
        int whole = quantizers[count];
        for (int s = 0; s < count; s++) quantizers[s] -= whole;
    }
}

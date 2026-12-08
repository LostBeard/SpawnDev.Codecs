// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's BackwardReferencesLz77Box on the accelerator (BSD, see NOTICE.md: src/enc/backward_references_enc.c),
// statement for statement as the CPU reference has it: the run counts (counts_ini, from the end), the window offsets (the
// plane codes up to 6 rows / columns away), the box search per position (serial: each position starts from the previous
// one's best), then BackwardReferencesLz77 over the box hash chain (Vp8lBackwardRefsGpu.Lz77Kernel). Bounded steps per
// launch, the walks' state on the device.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's box LZ77 as accelerator kernels.</summary>
internal static class Vp8lBoxGpu
{
    private const int MaxLength = Vp8lBackwardRefsGpu.MaxLength;
    private const int MinLength = Vp8lBackwardRefsGpu.MinLength;
    public const int WindowOffsetsSizeMax = 32;

    /// <summary>The window buffer: size, new size, then window_offsets[32], window_offsets_new[32].</summary>
    public const int WindowInts = 2 + 2 * WindowOffsetsSizeMax;
    private const int WSize = 0, WNewSize = 1, WOff = 2, WNew = 2 + WindowOffsetsSizeMax;

    /// <summary>The walks' state: next position, best offset / length of the previous position.</summary>
    public const int StateInts = 3, SI = 0, SBestOffsetPrev = 1, SBestLengthPrev = 2;

    /// <summary>
    /// counts_ini from the end, positions [state[SI], down) at most maxSteps per launch (one thread): counts[pixCount - 1] =
    /// 1, then counts[i] = counts[i + 1] + 1 (capped at MAX_LENGTH) while argb[i] == argb[i + 1], else 1. state[SI] =
    /// int.MaxValue (start at pixCount - 1) before the first launch; done when it is below 0.
    /// </summary>
    public static void CountsKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> counts, ArrayView<int> state, int maxSteps)
    {
        int pixCount = job[Vp8lJob.W] * job[Vp8lJob.H];
        if (pixCount <= 0) return;
        int i = state[SI];
        if (i == int.MaxValue) i = pixCount - 1;   // the first launch
        if (i == pixCount - 1)
        {
            counts[pixCount - 1] = 1;
            i = pixCount - 2;
        }
        for (int s = 0; i >= 0 && s < maxSteps; s++, --i)
        {
            if (argb[i] == argb[i + 1])
            {
                // max out the counts to MAX_LENGTH
                counts[i] = counts[i + 1] + (counts[i + 1] != MaxLength ? 1 : 0);
            }
            else
            {
                counts[i] = 1;
            }
        }
        state[SI] = i;
    }

    /// <summary>The window offsets (one thread): the offsets whose plane codes are below 32, then those not reachable as another plus 1.</summary>
    public static void WindowKernel(Index1D _, ArrayView<int> job, ArrayView<int> win)
    {
        int xsize = job[Vp8lJob.W];
        if (xsize == 0)
        {
            // a 0-sized job (the box sub-config is off): no window (the plane codes divide by the width)
            win[WSize] = 0;
            win[WNewSize] = 0;
            return;
        }
        for (int k = 0; k < WindowOffsetsSizeMax; k++) win[WOff + k] = 0;
        // the closest neighbours (plane codes 1..32 are offsets up to 6 rows / columns away)
        for (int y = 0; y <= 6; ++y)
        {
            for (int x = -6; x <= 6; ++x)
            {
                int offset = y * xsize + x;
                if (offset <= 0) continue;
                int planeCode = Vp8lBackwardRefsGpu.DistanceToPlaneCode(xsize, offset) - 1;
                if (planeCode >= WindowOffsetsSizeMax) continue;
                win[WOff + planeCode] = offset;
            }
        }
        // for narrow images, not all plane codes are reached: remove those
        int size = 0;
        for (int i = 0; i < WindowOffsetsSizeMax; ++i)
        {
            if (win[WOff + i] == 0) continue;
            win[WOff + size++] = win[WOff + i];
        }
        // given a pixel P, find the offsets that reach pixels unreachable from P-1 with any of the offsets
        int newSize = 0;
        for (int i = 0; i < size; ++i)
        {
            bool isReachable = false;
            for (int j = 0; j < size && !isReachable; ++j) isReachable |= win[WOff + i] == win[WOff + j] + 1;
            if (!isReachable) win[WNew + newSize++] = win[WOff + i];
        }
        win[WSize] = size;
        win[WNewSize] = newSize;
    }

    /// <summary>
    /// The box search over positions [state[SI], + maxSteps) (one thread), into the box chain boxOl. state = (1, -1, -1)
    /// before the first launch; done when state[SI] reaches pixCount (then boxOl[0] = 0).
    /// </summary>
    public static void BoxKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> bestOl, ArrayView<int> counts,
        ArrayView<int> win, ArrayView<int> boxOl, ArrayView<int> state, int maxSteps)
    {
        int pixCount = job[Vp8lJob.W] * job[Vp8lJob.H];
        if (pixCount <= 0) return;
        int i = state[SI];
        int bestOffsetPrev = state[SBestOffsetPrev], bestLengthPrev = state[SBestLengthPrev];
        int windowOffsetsSize = win[WSize], windowOffsetsNewSize = win[WNewSize];
        if (i == 1) boxOl[0] = 0;
        int stop = i + maxSteps;
        for (; i < pixCount && i < stop; ++i)
        {
            int ind;
            int bestLength = bestOl[i] & MaxLength;
            int bestOffset = 0;
            bool doCompute = true;
            if (bestLength >= MaxLength)
            {
                // do not recompute the best match if we already have a maximal one in the window
                bestOffset = (int)((uint)bestOl[i] >> Vp8lBackwardRefsGpu.MaxLengthBits);
                for (ind = 0; ind < windowOffsetsSize; ++ind)
                {
                    if (bestOffset == win[WOff + ind])
                    {
                        doCompute = false;
                        break;
                    }
                }
            }
            if (doCompute)
            {
                // figure out if we should use the offset/length from the previous pixel as an initial guess and therefore
                // only inspect the offsets in window_offsets_new[]
                bool usePrev = (bestLengthPrev > 1) && (bestLengthPrev < MaxLength);
                int numInd = usePrev ? windowOffsetsNewSize : windowOffsetsSize;
                bestLength = usePrev ? bestLengthPrev - 1 : 0;
                bestOffset = usePrev ? bestOffsetPrev : 0;
                // find the longest match in a window around the pixel
                for (ind = 0; ind < numInd; ++ind)
                {
                    int currLength = 0;
                    int j = i;
                    int wo = usePrev ? win[WNew + ind] : win[WOff + ind];
                    int jOffset = i - wo;
                    if (jOffset < 0 || argb[jOffset] != argb[i]) continue;
                    // the longest match is the sum of how many times each pixel is repeated
                    do
                    {
                        int countsJOffset = counts[jOffset];
                        int countsJ = counts[j];
                        if (countsJOffset != countsJ)
                        {
                            currLength += (countsJOffset < countsJ) ? countsJOffset : countsJ;
                            break;
                        }
                        // the same color is repeated counts_pos times at j_offset and j
                        currLength += countsJOffset;
                        jOffset += countsJOffset;
                        j += countsJOffset;
                    } while (currLength <= MaxLength && j < pixCount && argb[jOffset] == argb[j]);
                    if (bestLength < currLength)
                    {
                        bestOffset = wo;
                        if (currLength >= MaxLength)
                        {
                            bestLength = MaxLength;
                            break;
                        }
                        else
                        {
                            bestLength = currLength;
                        }
                    }
                }
            }
            if (bestLength <= MinLength)
            {
                boxOl[i] = 0;
                bestOffsetPrev = 0;
                bestLengthPrev = 0;
            }
            else
            {
                boxOl[i] = (bestOffset << Vp8lBackwardRefsGpu.MaxLengthBits) | bestLength;
                bestOffsetPrev = bestOffset;
                bestLengthPrev = bestLength;
            }
        }
        state[SI] = i;
        state[SBestOffsetPrev] = bestOffsetPrev;
        state[SBestLengthPrev] = bestLengthPrev;
        if (i >= pixCount) boxOl[0] = 0;
    }
}

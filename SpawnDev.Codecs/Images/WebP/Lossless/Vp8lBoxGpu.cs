// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's BackwardReferencesLz77Box on the accelerator (BSD, see NOTICE.md: src/enc/backward_references_enc.c),
// statement for statement as the CPU reference has it: the run counts (counts_ini, from the end), the window offsets (the
// plane codes up to 6 rows / columns away), the box search per position (in parallel, then libwebp's serial choice from
// the previous position's best: BoxSearchKernel / BoxPickKernel), then BackwardReferencesLz77 over the box hash chain
// (Vp8lBackwardRefsGpu.Lz77Kernel). Bounded steps per launch for the serial walks, their state on the device.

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

    // The box search in two kernels. libwebp's loop is serial only through the previous position's best: when its length is
    // in (1, MAX_LENGTH), the search starts from (that offset, length - 1) and inspects window_offsets_new only, updating on a
    // strictly longer match. Scanning those offsets from (0, 0) instead gives their first longest match M at offset o, and the
    // serial result is (o, M) when M > length - 1, else (the previous offset, length - 1): the same values. So
    // BoxSearchKernel (one thread per position) finds both scans' results, independent of the previous position, and
    // BoxPickKernel (one thread, O(1) a position) applies libwebp's order.

    /// <summary>Per-position candidates: 2 ints a position.</summary>
    public static int CandInts(int pix) => 2 * pix;

    /// <summary>
    /// Position i (1 .. pixCount - 1): cand[2i] = the scan of window_offsets from (0, 0), cand[2i + 1] = the scan of
    /// window_offsets_new from (0, 0), each (offset &lt;&lt; MAX_LENGTH_BITS) | length (0 when no match). When bestOl already
    /// holds a maximal match at a window offset (libwebp's "do not recompute"), cand[2i] = that match and cand[2i + 1] = -1.
    /// A launch does the positions from <paramref name="first"/> on.
    /// </summary>
    public static void BoxSearchKernel(Index1D i0, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> bestOl, ArrayView<int> counts,
        ArrayView<int> win, ArrayView<int> cand, int first)
    {
        int i = first + i0;
        int pixCount = job[Vp8lJob.W] * job[Vp8lJob.H];
        if (i < 1 || i >= pixCount) return;
        int windowOffsetsSize = win[WSize], windowOffsetsNewSize = win[WNewSize];
        int bestLength = bestOl[i] & MaxLength;
        if (bestLength >= MaxLength)
        {
            // do not recompute the best match if we already have a maximal one in the window
            int bestOffset = (int)((uint)bestOl[i] >> Vp8lBackwardRefsGpu.MaxLengthBits);
            for (int ind = 0; ind < windowOffsetsSize; ++ind)
            {
                if (bestOffset == win[WOff + ind])
                {
                    cand[2 * i] = (bestOffset << Vp8lBackwardRefsGpu.MaxLengthBits) | MaxLength;
                    cand[2 * i + 1] = -1;
                    return;
                }
            }
        }
        // the two scans (one loop: the new offsets after the full window's)
        int fullOffset = 0, fullLength = 0, newOffset = 0, newLength = 0;
        for (int pass = 0; pass < 2; pass++)
        {
            int numInd = pass == 0 ? windowOffsetsSize : windowOffsetsNewSize;
            int bo = 0, bl = 0;
            for (int ind = 0; ind < numInd; ++ind)
            {
                int wo = pass == 0 ? win[WOff + ind] : win[WNew + ind];
                int currLength = MatchLength(argb, counts, i, wo, pixCount);
                if (bl < currLength)
                {
                    bo = wo;
                    if (currLength >= MaxLength)
                    {
                        bl = MaxLength;
                        break;
                    }
                    bl = currLength;
                }
            }
            if (pass == 0) { fullOffset = bo; fullLength = bl; }
            else { newOffset = bo; newLength = bl; }
        }
        cand[2 * i] = (fullOffset << Vp8lBackwardRefsGpu.MaxLengthBits) | fullLength;
        cand[2 * i + 1] = (newOffset << Vp8lBackwardRefsGpu.MaxLengthBits) | newLength;
    }

    /// <summary>The length of the match at position i with offset wo: the sum of how many times each pixel is repeated.</summary>
    private static int MatchLength(ArrayView<int> argb, ArrayView<int> counts, int i, int wo, int pixCount)
    {
        int currLength = 0;
        int j = i;
        int jOffset = i - wo;
        if (jOffset < 0 || argb[jOffset] != argb[i]) return 0;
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
        return currLength;
    }

    /// <summary>
    /// libwebp's serial choice over positions [state[SI], + maxSteps) (one thread) from BoxSearchKernel's candidates, into the
    /// box chain boxOl. state = (1, -1, -1) before the first launch; done when state[SI] reaches pixCount (then boxOl[0] = 0).
    /// </summary>
    public static void BoxPickKernel(Index1D _, ArrayView<int> job, ArrayView<int> cand, ArrayView<int> boxOl, ArrayView<int> state, int maxSteps)
    {
        int pixCount = job[Vp8lJob.W] * job[Vp8lJob.H];
        if (pixCount <= 0) return;
        int i = state[SI];
        int bestOffsetPrev = state[SBestOffsetPrev], bestLengthPrev = state[SBestLengthPrev];
        if (i == 1) boxOl[0] = 0;
        int stop = i + maxSteps;
        for (; i < pixCount && i < stop; ++i)
        {
            int full = cand[2 * i], fresh = cand[2 * i + 1];
            int bestLength, bestOffset;
            if (fresh < 0)
            {
                bestLength = MaxLength;
                bestOffset = (int)((uint)full >> Vp8lBackwardRefsGpu.MaxLengthBits);
            }
            else if ((bestLengthPrev > 1) && (bestLengthPrev < MaxLength))
            {
                // libwebp starts from the previous position's guess and inspects window_offsets_new only
                int m = fresh & MaxLength;
                if (m > bestLengthPrev - 1)
                {
                    bestLength = m;
                    bestOffset = (int)((uint)fresh >> Vp8lBackwardRefsGpu.MaxLengthBits);
                }
                else
                {
                    bestLength = bestLengthPrev - 1;
                    bestOffset = bestOffsetPrev;
                }
            }
            else
            {
                bestLength = full & MaxLength;
                bestOffset = (int)((uint)full >> Vp8lBackwardRefsGpu.MaxLengthBits);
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

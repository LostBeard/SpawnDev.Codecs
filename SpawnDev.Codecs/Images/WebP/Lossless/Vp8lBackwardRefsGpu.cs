// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L backward references on the accelerator (BSD, see NOTICE.md: src/enc/backward_references_enc.c
// VP8LHashChainFill, BackwardReferencesLz77, BackwardReferencesRle, BackwardReferences2DLocality, VP8LDistanceToPlaneCode,
// FindMatchLength, GetPixPairHash64), statement for statement as the CPU reference has them; byte-identical results.
//
// VP8LHashChainFill in three kernels:
//   ChainKernel        pass 1 as libwebp writes it (serial: hash_to_first_index carries every earlier position), a bounded
//                      number of positions per launch, the walk's state on the device.
//   SearchKernel       pass 2's search, for EVERY position at once: libwebp searches a position from the chain, the pixels,
//                      the window and the iteration budget only, never from another position's result, so each position's
//                      search is independent (libwebp skips the search where its extension loop can derive the result).
//   ExtendKernel       pass 2's walk from the end as libwebp does it (serial): where it searches, the searched result; where
//                      its extension loop derives one, the same derivation. The same offset_length, byte for byte.
// The references are 3 ints each: mode (0 literal, 1 cache index, 2 copy), length, argb / distance / cache index.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's VP8L backward references as accelerator kernels.</summary>
internal static class Vp8lBackwardRefsGpu
{
    public const int HashBits = 18, HashSize = 1 << HashBits;
    public const int MaxLengthBits = 12, MaxLength = (1 << MaxLengthBits) - 1;
    public const int WindowSize = (1 << 20) - 120;
    public const int MinLength = 4;
    public const int RefInts = 3, RMode = 0, RLen = 1, RValue = 2;

    /// <summary>A reference list: its count at refs[0], the references from refs[RefsHeader] (3 ints each).</summary>
    public const int RefsHeader = 3;

    /// <summary>The ints a reference list of at most maxRefs references needs.</summary>
    public static int RefsInts(int maxRefs) => RefsHeader + RefInts * maxRefs;
    public const int ModeLiteral = 0, ModeCacheIdx = 1, ModeCopy = 2;

    /// <summary>The walks' state (ints): position, flag, reference count.</summary>
    public const int StateInts = 4, SPos = 0, SFlag = 1, SCount = 2, SLastCheck = 3;

    private const uint kHashMultiplierHi = 0xc6a4a793u, kHashMultiplierLo = 0x5bd1e996u;

    /// <summary>GetPixPairHash64.</summary>
    private static int PixPairHash(uint argb0, uint argb1)
    {
        uint key = argb1 * kHashMultiplierHi;
        key += argb0 * kHashMultiplierLo;
        return (int)(key >> (32 - HashBits));
    }

    /// <summary>GetMaxItersForQuality.</summary>
    public static int MaxItersForQuality(int quality) => 8 + (quality * quality) / 128;

    /// <summary>GetWindowSizeForHashChain.</summary>
    public static int WindowSizeForHashChain(int quality, int xsize)
    {
        int maxWindowSize = (quality > 75) ? WindowSize
                          : (quality > 50) ? (xsize << 8)
                          : (quality > 25) ? (xsize << 6)
                          : (xsize << 4);
        return (maxWindowSize > WindowSize) ? WindowSize : maxWindowSize;
    }

    private static int MaxFindCopyLength(int len) => (len < MaxLength) ? len : MaxLength;

    /// <summary>hash_to_first_index = -1 (one thread an entry).</summary>
    public static void HashInitKernel(Index1D i, ArrayView<int> hashToFirst) => hashToFirst[i] = -1;

    /// <summary>
    /// VP8LHashChainFill pass 1: chain[pos] = the previous position with the same pair hash (a run of equal pixels hashes
    /// (pixel, remaining run length) instead), over positions [state[SPos], up to maxPositions more) per launch (one thread).
    /// state[SPos] = 0 and state[SFlag] = (argb[0] == argb[1]) before the first launch; done when state[SPos] reaches size - 2,
    /// then the last entry is written. size &gt; 2 (libwebp's size &lt;= 2 case writes no chain).
    /// </summary>
    public static void ChainKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> chain, ArrayView<int> hashToFirst,
        ArrayView<int> state, int maxPositions)
    {
        int size = job[Vp8lJob.W] * job[Vp8lJob.H];
        if (size <= 2) return;
        int pos = state[SPos];
        bool argbComp = state[SFlag] != 0;
        int stop = pos + maxPositions;
        while (pos < size - 2 && pos < stop)
        {
            int hashCode;
            bool argbCompNext = argb[pos + 1] == argb[pos + 2];
            if (argbComp && argbCompNext)
            {
                // consecutive pixels with the same color: share the same hash, using (pixel, run length)
                uint tmp0 = (uint)argb[pos];
                int len = 1;
                while (pos + len + 2 < size && argb[pos + len + 2] == argb[pos]) ++len;
                if (len > MaxLength)
                {
                    // skip the pixels that match for distance=1 and length>MAX_LENGTH: their best offset is 1
                    for (int k = 0; k < len - MaxLength; ++k) chain[pos + k] = -1;
                    pos += len - MaxLength;
                    len = MaxLength;
                }
                while (len != 0)
                {
                    uint tmp1 = (uint)len--;
                    hashCode = PixPairHash(tmp0, tmp1);
                    chain[pos] = hashToFirst[hashCode];
                    hashToFirst[hashCode] = pos++;
                }
                argbComp = false;
            }
            else
            {
                hashCode = PixPairHash((uint)argb[pos], (uint)argb[pos + 1]);
                chain[pos] = hashToFirst[hashCode];
                hashToFirst[hashCode] = pos++;
                argbComp = argbCompNext;
            }
        }
        if (pos >= size - 2)
        {
            // process the penultimate pixel
            chain[pos] = hashToFirst[PixPairHash((uint)argb[pos], (uint)argb[pos + 1])];
        }
        state[SPos] = pos;
        state[SFlag] = argbComp ? 1 : 0;
    }

    /// <summary>FindMatchLength(array1, array2, best_len_match, max_limit) on one buffer.</summary>
    private static int FindMatchLength(ArrayView<int> argb, int a1, int a2, int bestLenMatch, int maxLimit)
    {
        if (argb[a1 + bestLenMatch] != argb[a2 + bestLenMatch]) return 0;
        int m = 0;
        while (m < maxLimit && argb[a1 + m] == argb[a2 + m]) ++m;
        return m;
    }

    /// <summary>
    /// VP8LHashChainFill pass 2's search at base_position = 1 + index (index &lt; size - 2): (distance &lt;&lt; 12) | length into
    /// found[base_position]. One thread a position, from index = <paramref name="first"/> on.
    /// </summary>
    public static void SearchKernel(Index1D i, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> chain,
        ArrayView<int> found, int quality, int lowEffort, int first)
    {
        int index = first + i;
        int xsize = job[Vp8lJob.W], size = xsize * job[Vp8lJob.H];
        if (index >= size - 2) return;
        int iterMax = MaxItersForQuality(quality);
        int windowSize = WindowSizeForHashChain(quality, xsize);
        int basePosition = 1 + index;
        int maxLen = MaxFindCopyLength(size - 1 - basePosition);
        int argbStart = basePosition;
        int iter = iterMax;
        int bestLength = 0;
        int bestDistance = 0;
        int minPos = (basePosition > windowSize) ? basePosition - windowSize : 0;
        int lengthMax = (maxLen < 256) ? maxLen : 256;
        int pos = chain[basePosition];
        if (lowEffort == 0)
        {
            int currLength;
            // heuristic: use the comparison with the above line as an initialization
            if (basePosition >= xsize)
            {
                currLength = FindMatchLength(argb, argbStart - xsize, argbStart, bestLength, maxLen);
                if (currLength > bestLength)
                {
                    bestLength = currLength;
                    bestDistance = xsize;
                }
                --iter;
            }
            // heuristic: compare to the previous pixel
            currLength = FindMatchLength(argb, argbStart - 1, argbStart, bestLength, maxLen);
            if (currLength > bestLength)
            {
                bestLength = currLength;
                bestDistance = 1;
            }
            --iter;
            // skip the for loop if we already have the maximum
            if (bestLength == MaxLength) pos = minPos - 1;
        }
        int bestArgb = argb[argbStart + bestLength];
        for (; pos >= minPos && --iter != 0; pos = chain[pos])
        {
            if (argb[pos + bestLength] != bestArgb) continue;
            int currLength = 0;
            while (currLength < maxLen && argb[pos + currLength] == argb[argbStart + currLength]) ++currLength;
            if (bestLength < currLength)
            {
                bestLength = currLength;
                bestDistance = basePosition - pos;
                bestArgb = argb[argbStart + bestLength];
                // stop if we have reached a good enough length
                if (bestLength >= lengthMax) break;
            }
        }
        found[basePosition] = (bestDistance << MaxLengthBits) | bestLength;
    }

    /// <summary>
    /// VP8LHashChainFill pass 2's walk from base_position = size - 2 down (one thread), at most maxSteps entries per launch:
    /// a searched result where libwebp searches, the extension loop's derivation where it derives. state[SPos] = -1 (start at
    /// size - 2) before the first launch (offset_length[0] and [size - 1] are 0); done when state[SPos] reaches 0.
    /// </summary>
    public static void ExtendKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> found,
        ArrayView<int> offsetLength, ArrayView<int> state, int maxSteps)
    {
        int size = job[Vp8lJob.W] * job[Vp8lJob.H];
        if (size <= 2) return;
        int basePosition = state[SPos];
        if (basePosition < 0)
        {
            // the first launch (state[SPos] = -1): start at size - 2
            basePosition = size - 2;
            offsetLength[0] = 0;
            offsetLength[size - 1] = 0;
        }
        int steps = 0;
        while (basePosition > 0 && steps < maxSteps)
        {
            int f = found[basePosition];
            int bestLength = f & MaxLength;
            int bestDistance = (int)((uint)f >> MaxLengthBits);
            int maxBasePosition = basePosition;
            while (true)
            {
                offsetLength[basePosition] = (bestDistance << MaxLengthBits) | bestLength;
                --basePosition;
                steps++;
                // stop if we don't have a match or if we are out of bounds
                if (bestDistance == 0 || basePosition == 0) break;
                // stop if we cannot extend the matching intervals to the left
                if (basePosition < bestDistance || argb[basePosition - bestDistance] != argb[basePosition]) break;
                // stop if we are matching at its limit because there could be a closer matching interval with the same
                // maximum length; then again, if the matching interval is as close as possible (best_distance == 1), we
                // will never find anything better so let's continue
                if (bestLength == MaxLength && bestDistance != 1 && basePosition + MaxLength < maxBasePosition) break;
                if (bestLength < MaxLength)
                {
                    ++bestLength;
                    maxBasePosition = basePosition;
                }
            }
        }
        state[SPos] = basePosition;
    }

    private static int AddRef(ArrayView<int> refs, int count, int mode, int len, int value)
    {
        refs[RefsHeader + RefInts * count + RMode] = mode;
        refs[RefsHeader + RefInts * count + RLen] = len;
        refs[RefsHeader + RefInts * count + RValue] = value;
        return count + 1;
    }

    /// <summary>
    /// BackwardReferencesLz77 without a color cache (libwebp's callers pass cache_bits 0 here) over positions from
    /// state[SPos], at most maxPositions per launch (one thread). state = (0, -, 0, -1) before the first launch (SPos,
    /// SFlag, SCount, SLastCheck = i_last_check); done when state[SPos] reaches size.
    /// </summary>
    public static void Lz77Kernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> offsetLength,
        ArrayView<int> refs, ArrayView<int> state, int maxPositions)
    {
        int pixCount = job[Vp8lJob.W] * job[Vp8lJob.H];
        int i = state[SPos];
        int count = state[SCount];
        int iLastCheck = state[SLastCheck];
        int stop = i + maxPositions;
        while (i < pixCount && i < stop)
        {
            int ol = offsetLength[i];
            int offset = (int)((uint)ol >> MaxLengthBits);
            int len = ol & MaxLength;
            if (len >= MinLength)
            {
                int lenIni = len;
                int maxReach = 0;
                int jMax = (i + lenIni >= pixCount) ? pixCount - 1 : i + lenIni;
                // check that we cannot reach further with another match of the next positions
                iLastCheck = (i > iLastCheck) ? i : iLastCheck;
                for (int j = iLastCheck + 1; j <= jMax; ++j)
                {
                    int lenJ = offsetLength[j] & MaxLength;
                    int reach = j + (lenJ >= MinLength ? lenJ : 1);
                    if (reach > maxReach)
                    {
                        len = j - i;
                        maxReach = reach;
                        if (maxReach >= pixCount) break;
                    }
                }
            }
            else
            {
                len = 1;
            }
            // go with literal or backward reference
            if (len == 1) count = AddRef(refs, count, ModeLiteral, 1, argb[i]);
            else count = AddRef(refs, count, ModeCopy, len, offset);
            i += len;
        }
        state[SPos] = i;
        state[SCount] = count;
        state[SLastCheck] = iLastCheck;
        refs[0] = count;
    }

    /// <summary>
    /// BackwardReferencesRle without a color cache (libwebp's callers pass cache_bits 0 here) over positions from
    /// state[SPos], at most maxPositions per launch (one thread). state[SPos] = 0, state[SCount] = 0 before the first launch;
    /// done when state[SPos] reaches pixCount.
    /// </summary>
    public static void RleKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> refs,
        ArrayView<int> state, int maxPositions)
    {
        int xsize = job[Vp8lJob.W], pixCount = xsize * job[Vp8lJob.H];
        if (pixCount == 0) return;
        int i = state[SPos];
        int count = state[SCount];
        if (i == 0)
        {
            count = AddRef(refs, 0, ModeLiteral, 1, argb[0]);
            i = 1;
        }
        int stop = i + maxPositions;
        while (i < pixCount && i < stop)
        {
            int maxLen = MaxFindCopyLength(pixCount - i);
            int rleLen = FindMatchLength(argb, i, i - 1, 0, maxLen);
            int prevRowLen = (i < xsize) ? 0 : FindMatchLength(argb, i, i - xsize, 0, maxLen);
            if (rleLen >= prevRowLen && rleLen >= MinLength)
            {
                count = AddRef(refs, count, ModeCopy, rleLen, 1);
                // we don't need to update the color cache here since it is always the same pixel being copied, and that
                // does not change the color cache state
                i += rleLen;
            }
            else if (prevRowLen >= MinLength)
            {
                count = AddRef(refs, count, ModeCopy, prevRowLen, xsize);
                i += prevRowLen;
            }
            else
            {
                count = AddRef(refs, count, ModeLiteral, 1, argb[i]);
                i++;
            }
        }
        state[SPos] = i;
        state[SCount] = count;
        refs[0] = count;
    }

    /// <summary>BackwardReferences2DLocality: every copy's distance to its plane code (one thread a reference).</summary>
    public static void Locality2DKernel(Index1D r, ArrayView<int> refs, ArrayView<int> job)
    {
        int xsize = job[Vp8lJob.W];
        if ((r >= refs[0]) | (xsize == 0)) return;   // a 0-sized job: skipped (libwebp's break)
        if (refs[RefsHeader + RefInts * r + RMode] == ModeCopy)
        {
            int dist = refs[RefsHeader + RefInts * r + RValue];
            refs[RefsHeader + RefInts * r + RValue] = DistanceToPlaneCode(xsize, dist);
        }
    }

    /// <summary>VP8LDistanceToPlaneCode.</summary>
    public static int DistanceToPlaneCode(int xsize, int dist)
    {
        int yoffset = dist / xsize;
        int xoffset = dist - yoffset * xsize;
        if (xoffset <= 8 && yoffset < 8)
        {
            return PlaneToCode(yoffset * 16 + 8 - xoffset) + 1;
        }
        else if (xoffset > xsize - 8 && yoffset < 7)
        {
            return PlaneToCode((yoffset + 1) * 16 + 8 + (xsize - xoffset)) + 1;
        }
        return dist + 120;
    }

    /// <summary>plane_to_code_lut[i] (128 entries) as packed constants: no table buffer.</summary>
    private static int PlaneToCode(int i)
    {
        // 8 rows of 16; each row packed as 16 bytes in four uints
        uint w = WordOf(i >> 2);
        return (int)((w >> (8 * (i & 3))) & 0xff);
    }

    private static uint WordOf(int k)
    {
        // plane_to_code_lut as little-endian uint32 words (4 bytes each), 32 words
        switch (k)
        {
            case 0: return 0x27374960u; case 1: return 0x01050D17u; case 2: return 0xFFFFFFFFu; case 3: return 0xFFFFFFFFu;
            case 4: return 0x2A3A4E65u; case 5: return 0x0208101Au; case 6: return 0x11090300u; case 7: return 0x4F3B2B1Bu;
            case 8: return 0x2E3E5666u; case 9: return 0x060A1420u; case 10: return 0x150B0704u; case 11: return 0x573F2F21u;
            case 12: return 0x34465A69u; case 13: return 0x0E121C25u; case 14: return 0x1D130F0Cu; case 15: return 0x5B473526u;
            case 16: return 0x4252636Eu; case 17: return 0x181E2330u; case 18: return 0x241F1916u; case 19: return 0x64534331u;
            case 20: return 0x4C5E6C73u; case 21: return 0x282C3240u; case 22: return 0x332D2922u; case 23: return 0x6D5F4D41u;
            case 24: return 0x5C677176u; case 25: return 0x383C4450u; case 26: return 0x453D3936u; case 27: return 0x72685D51u;
            case 28: return 0x6A6F7477u; case 29: return 0x4A545861u; case 30: return 0x59554B48u; case 31: return 0x75706B62u;
            default: return 0;
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0, BSD licence, see NOTICE.md:
// src/enc/backward_references_enc.c (VP8LDistanceToPlaneCode, FindMatchLength, VP8LHashChainFill, BackwardReferencesRle,
// BackwardReferencesLz77, BackwardReferencesLz77Box, BackwardReferences2DLocality, CalculateBestCacheSize,
// BackwardRefsWithLocalCache, GetBackwardReferencesLowEffort, GetBackwardReferences, VP8LGetBackwardReferences) and
// src/enc/backward_references_cost_enc.c (the CostModel, the CostManager interval list, PushInterval,
// BackwardReferencesHashChainDistanceOnly, TraceBackwards, BackwardReferencesHashChainFollowChosenPath,
// VP8LBackwardReferencesTraceBackwards). The block lists of VP8LBackwardRefs are a flat array here (block boundaries never
// change the order of the references); the CostManager's free lists are plain objects (only 'count' is observable).

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

/// <summary>libwebp PixOrCopy.</summary>
internal struct PixOrCopy
{
    public const byte kLiteral = 0, kCacheIdx = 1, kCopy = 2;
    public byte Mode;
    public ushort Len;
    public uint ArgbOrDistance;

    public static PixOrCopy CreateCopy(uint distance, ushort len) => new() { Mode = kCopy, ArgbOrDistance = distance, Len = len };
    public static PixOrCopy CreateCacheIdx(int idx) => new() { Mode = kCacheIdx, ArgbOrDistance = (uint)idx, Len = 1 };
    public static PixOrCopy CreateLiteral(uint argb) => new() { Mode = kLiteral, ArgbOrDistance = argb, Len = 1 };
}

/// <summary>libwebp VP8LBackwardRefs (flattened).</summary>
internal sealed class Vp8lBackwardRefs
{
    public PixOrCopy[] Data = new PixOrCopy[256];
    public int Count;

    /// <summary>VP8LClearBackwardRefs / VP8LBackwardRefsClear.</summary>
    public void Clear() => Count = 0;

    /// <summary>VP8LBackwardRefsCursorAdd.</summary>
    public void Add(PixOrCopy v)
    {
        if (Count == Data.Length) Array.Resize(ref Data, Data.Length * 2);
        Data[Count++] = v;
    }

    /// <summary>BackwardRefsSwap.</summary>
    public static void Swap(Vp8lBackwardRefs a, Vp8lBackwardRefs b)
    {
        (a.Data, b.Data) = (b.Data, a.Data);
        (a.Count, b.Count) = (b.Count, a.Count);
    }

    /// <summary>BackwardRefsClone(from, this).</summary>
    public void CloneFrom(Vp8lBackwardRefs from)
    {
        if (Data.Length < from.Count) Data = new PixOrCopy[from.Count];
        Array.Copy(from.Data, Data, from.Count);
        Count = from.Count;
    }
}

/// <summary>libwebp VP8LHashChain.</summary>
internal sealed class Vp8lHashChain
{
    public uint[] OffsetLength;
    public int Size;

    /// <summary>VP8LHashChainInit.</summary>
    public Vp8lHashChain(int size)
    {
        OffsetLength = new uint[size];
        Size = size;
    }

    /// <summary>VP8LHashChainFindOffset.</summary>
    public int FindOffset(int basePosition) => (int)(OffsetLength[basePosition] >> Vp8lDsp.MAX_LENGTH_BITS);

    /// <summary>VP8LHashChainFindLength.</summary>
    public int FindLength(int basePosition) => (int)(OffsetLength[basePosition] & ((1u << Vp8lDsp.MAX_LENGTH_BITS) - 1));
}

/// <summary>libwebp VP8LColorCache.</summary>
internal sealed class Vp8lColorCache
{
    public readonly uint[] Colors;
    public readonly int HashShift;
    public readonly int HashBits;

    /// <summary>VP8LColorCacheInit (colors zeroed).</summary>
    public Vp8lColorCache(int hashBits)
    {
        Colors = new uint[1 << hashBits];
        HashShift = 32 - hashBits;
        HashBits = hashBits;
    }

    public uint Lookup(uint key) => Colors[key];
    public void Set(uint key, uint argb) => Colors[key] = argb;
    public void Insert(uint argb) => Colors[Vp8lDsp.HashPix(argb, HashShift)] = argb;
    public int GetIndex(uint argb) => Vp8lDsp.HashPix(argb, HashShift);
    public int Contains(uint argb)
    {
        int key = Vp8lDsp.HashPix(argb, HashShift);
        return (Colors[key] == argb) ? key : -1;
    }
}

internal static class Vp8lBackwardRefsEnc
{
    public const int kLZ77Standard = 1, kLZ77RLE = 2, kLZ77Box = 4;
    private const int WINDOW_SIZE = (1 << Vp8lDsp.WINDOW_SIZE_BITS) - 120;
    private const int MIN_LENGTH = 4;
    private const int MAX_LENGTH = Vp8lDsp.MAX_LENGTH;

    private static readonly byte[] plane_to_code_lut =
    {
        96, 73, 55, 39, 23, 13, 5, 1, 255, 255, 255, 255, 255, 255, 255, 255,
        101, 78, 58, 42, 26, 16, 8, 2, 0, 3, 9, 17, 27, 43, 59, 79,
        102, 86, 62, 46, 32, 20, 10, 6, 4, 7, 11, 21, 33, 47, 63, 87,
        105, 90, 70, 52, 37, 28, 18, 14, 12, 15, 19, 29, 38, 53, 71, 91,
        110, 99, 82, 66, 48, 35, 30, 24, 22, 25, 31, 36, 49, 67, 83, 100,
        115, 108, 94, 76, 64, 50, 44, 40, 34, 41, 45, 51, 65, 77, 95, 109,
        118, 113, 103, 92, 80, 68, 60, 56, 54, 57, 61, 69, 81, 93, 104, 114,
        119, 116, 111, 106, 97, 88, 84, 74, 72, 75, 85, 89, 98, 107, 112, 117,
    };

    /// <summary>VP8LDistanceToPlaneCode.</summary>
    public static int DistanceToPlaneCode(int xsize, int dist)
    {
        int yoffset = dist / xsize;
        int xoffset = dist - yoffset * xsize;
        if (xoffset <= 8 && yoffset < 8)
        {
            return plane_to_code_lut[yoffset * 16 + 8 - xoffset] + 1;
        }
        else if (xoffset > xsize - 8 && yoffset < 7)
        {
            return plane_to_code_lut[(yoffset + 1) * 16 + 8 + (xsize - xoffset)] + 1;
        }
        return dist + 120;
    }

    /// <summary>FindMatchLength.</summary>
    private static int FindMatchLength(uint[] argb, int a1, int a2, int bestLenMatch, int maxLimit)
    {
        if (argb[a1 + bestLenMatch] != argb[a2 + bestLenMatch]) return 0;
        return Vp8lDsp.VectorMismatch(argb, a1, argb, a2, maxLimit);
    }

    // ------------------------------------------------------------------ hash chain

    private const uint kHashMultiplierHi = 0xc6a4a793u;
    private const uint kHashMultiplierLo = 0x5bd1e996u;

    /// <summary>GetPixPairHash64.</summary>
    private static uint GetPixPairHash64(uint argb0, uint argb1)
    {
        uint key = argb1 * kHashMultiplierHi;
        key += argb0 * kHashMultiplierLo;
        key = key >> (32 - Vp8lDsp.HASH_BITS);
        return key;
    }

    private static int GetMaxItersForQuality(int quality) => 8 + (quality * quality) / 128;

    private static int GetWindowSizeForHashChain(int quality, int xsize)
    {
        int maxWindowSize = (quality > 75) ? WINDOW_SIZE
                          : (quality > 50) ? (xsize << 8)
                          : (quality > 25) ? (xsize << 6)
                          : (xsize << 4);
        return (maxWindowSize > WINDOW_SIZE) ? WINDOW_SIZE : maxWindowSize;
    }

    private static int MaxFindCopyLength(int len) => (len < MAX_LENGTH) ? len : MAX_LENGTH;

    /// <summary>VP8LHashChainFill. As in C, the chain is built in p->offset_length itself (as int32).</summary>
    public static void HashChainFill(Vp8lHashChain p, int quality, uint[] argb, int xsize, int ysize, bool lowEffort)
    {
        int size = xsize * ysize;
        int iterMax = GetMaxItersForQuality(quality);
        uint windowSize = (uint)GetWindowSizeForHashChain(quality, xsize);
        int pos;
        uint[] chain = p.OffsetLength; // int32_t* chain = (int32_t*)p->offset_length

        if (size <= 2)
        {
            p.OffsetLength[0] = p.OffsetLength[size - 1] = 0;
            return;
        }

        int[] hashToFirstIndex = new int[Vp8lDsp.HASH_SIZE];
        Array.Fill(hashToFirstIndex, -1);
        bool argbComp = argb[0] == argb[1];
        for (pos = 0; pos < size - 2;)
        {
            uint hashCode;
            bool argbCompNext = argb[pos + 1] == argb[pos + 2];
            if (argbComp && argbCompNext)
            {
                uint tmp0 = argb[pos];
                uint len = 1;
                while (pos + (int)len + 2 < size && argb[pos + len + 2] == argb[pos]) ++len;
                if (len > MAX_LENGTH)
                {
                    for (int k = 0; k < (int)(len - MAX_LENGTH); ++k) chain[pos + k] = 0xffffffffu;
                    pos += (int)(len - MAX_LENGTH);
                    len = MAX_LENGTH;
                }
                while (len != 0)
                {
                    uint tmp1 = len--;
                    hashCode = GetPixPairHash64(tmp0, tmp1);
                    chain[pos] = (uint)hashToFirstIndex[hashCode];
                    hashToFirstIndex[hashCode] = pos++;
                }
                argbComp = false;
            }
            else
            {
                hashCode = GetPixPairHash64(argb[pos], argb[pos + 1]);
                chain[pos] = (uint)hashToFirstIndex[hashCode];
                hashToFirstIndex[hashCode] = pos++;
                argbComp = argbCompNext;
            }
        }
        chain[pos] = (uint)hashToFirstIndex[GetPixPairHash64(argb[pos], argb[pos + 1])];

        p.OffsetLength[0] = p.OffsetLength[size - 1] = 0;
        for (uint basePosition = (uint)(size - 2); basePosition > 0;)
        {
            int maxLen = MaxFindCopyLength(size - 1 - (int)basePosition);
            int argbStart = (int)basePosition;
            int iter = iterMax;
            int bestLength = 0;
            uint bestDistance = 0;
            uint bestArgb;
            int minPos = (basePosition > windowSize) ? (int)(basePosition - windowSize) : 0;
            int lengthMax = (maxLen < 256) ? maxLen : 256;
            uint maxBasePosition;

            pos = (int)chain[basePosition];
            if (!lowEffort)
            {
                int currLength;
                if (basePosition >= (uint)xsize)
                {
                    currLength = FindMatchLength(argb, argbStart - xsize, argbStart, bestLength, maxLen);
                    if (currLength > bestLength)
                    {
                        bestLength = currLength;
                        bestDistance = (uint)xsize;
                    }
                    --iter;
                }
                currLength = FindMatchLength(argb, argbStart - 1, argbStart, bestLength, maxLen);
                if (currLength > bestLength)
                {
                    bestLength = currLength;
                    bestDistance = 1;
                }
                --iter;
                if (bestLength == MAX_LENGTH) pos = minPos - 1;
            }
            bestArgb = argb[argbStart + bestLength];

            for (; pos >= minPos && --iter != 0; pos = (int)chain[pos])
            {
                if (argb[pos + bestLength] != bestArgb) continue;
                int currLength = Vp8lDsp.VectorMismatch(argb, pos, argb, argbStart, maxLen);
                if (bestLength < currLength)
                {
                    bestLength = currLength;
                    bestDistance = basePosition - (uint)pos;
                    bestArgb = argb[argbStart + bestLength];
                    if (bestLength >= lengthMax) break;
                }
            }
            maxBasePosition = basePosition;
            while (true)
            {
                p.OffsetLength[basePosition] = (bestDistance << Vp8lDsp.MAX_LENGTH_BITS) | (uint)bestLength;
                --basePosition;
                if (bestDistance == 0 || basePosition == 0) break;
                if (basePosition < bestDistance || argb[basePosition - bestDistance] != argb[basePosition]) break;
                if (bestLength == MAX_LENGTH && bestDistance != 1 && basePosition + MAX_LENGTH < maxBasePosition) break;
                if (bestLength < MAX_LENGTH)
                {
                    ++bestLength;
                    maxBasePosition = basePosition;
                }
            }
        }
    }

    // ------------------------------------------------------------------ LZ77 variants

    /// <summary>AddSingleLiteral.</summary>
    private static void AddSingleLiteral(uint pixel, bool useColorCache, Vp8lColorCache? hashers, Vp8lBackwardRefs refs)
    {
        PixOrCopy v;
        if (useColorCache)
        {
            uint key = (uint)hashers!.GetIndex(pixel);
            if (hashers.Lookup(key) == pixel)
            {
                v = PixOrCopy.CreateCacheIdx((int)key);
            }
            else
            {
                v = PixOrCopy.CreateLiteral(pixel);
                hashers.Set(key, pixel);
            }
        }
        else
        {
            v = PixOrCopy.CreateLiteral(pixel);
        }
        refs.Add(v);
    }

    /// <summary>BackwardReferencesRle.</summary>
    private static void BackwardReferencesRle(int xsize, int ysize, uint[] argb, int cacheBits, Vp8lBackwardRefs refs)
    {
        int pixCount = xsize * ysize;
        bool useColorCache = cacheBits > 0;
        Vp8lColorCache? hashers = useColorCache ? new Vp8lColorCache(cacheBits) : null;
        refs.Clear();
        AddSingleLiteral(argb[0], useColorCache, hashers, refs);
        int i = 1;
        while (i < pixCount)
        {
            int maxLen = MaxFindCopyLength(pixCount - i);
            int rleLen = FindMatchLength(argb, i, i - 1, 0, maxLen);
            int prevRowLen = (i < xsize) ? 0 : FindMatchLength(argb, i, i - xsize, 0, maxLen);
            if (rleLen >= prevRowLen && rleLen >= MIN_LENGTH)
            {
                refs.Add(PixOrCopy.CreateCopy(1, (ushort)rleLen));
                i += rleLen;
            }
            else if (prevRowLen >= MIN_LENGTH)
            {
                refs.Add(PixOrCopy.CreateCopy((uint)xsize, (ushort)prevRowLen));
                if (useColorCache)
                {
                    for (int k = 0; k < prevRowLen; ++k) hashers!.Insert(argb[i + k]);
                }
                i += prevRowLen;
            }
            else
            {
                AddSingleLiteral(argb[i], useColorCache, hashers, refs);
                i++;
            }
        }
    }

    /// <summary>BackwardReferencesLz77.</summary>
    private static void BackwardReferencesLz77(int xsize, int ysize, uint[] argb, int cacheBits, Vp8lHashChain hashChain,
                                               Vp8lBackwardRefs refs)
    {
        int iLastCheck = -1;
        bool useColorCache = cacheBits > 0;
        int pixCount = xsize * ysize;
        Vp8lColorCache? hashers = useColorCache ? new Vp8lColorCache(cacheBits) : null;
        refs.Clear();
        for (int i = 0; i < pixCount;)
        {
            int offset = hashChain.FindOffset(i);
            int len = hashChain.FindLength(i);
            if (len >= MIN_LENGTH)
            {
                int lenIni = len;
                int maxReach = 0;
                int jMax = (i + lenIni >= pixCount) ? pixCount - 1 : i + lenIni;
                iLastCheck = (i > iLastCheck) ? i : iLastCheck;
                for (int j = iLastCheck + 1; j <= jMax; ++j)
                {
                    int lenJ = hashChain.FindLength(j);
                    int reach = j + (lenJ >= MIN_LENGTH ? lenJ : 1);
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
            if (len == 1)
            {
                AddSingleLiteral(argb[i], useColorCache, hashers, refs);
            }
            else
            {
                refs.Add(PixOrCopy.CreateCopy((uint)offset, (ushort)len));
                if (useColorCache)
                {
                    for (int j = i; j < i + len; ++j) hashers!.Insert(argb[j]);
                }
            }
            i += len;
        }
    }

    private const int WINDOW_OFFSETS_SIZE_MAX = 32;

    /// <summary>BackwardReferencesLz77Box.</summary>
    private static void BackwardReferencesLz77Box(int xsize, int ysize, uint[] argb, int cacheBits,
                                                  Vp8lHashChain hashChainBest, Vp8lHashChain hashChain, Vp8lBackwardRefs refs)
    {
        int i;
        int pixCount = xsize * ysize;
        int[] windowOffsets = new int[WINDOW_OFFSETS_SIZE_MAX];
        int[] windowOffsetsNew = new int[WINDOW_OFFSETS_SIZE_MAX];
        int windowOffsetsSize = 0;
        int windowOffsetsNewSize = 0;
        ushort[] countsIni = new ushort[xsize * ysize];
        int bestOffsetPrev = -1, bestLengthPrev = -1;

        i = pixCount - 2;
        int c = i; // counts = counts_ini + i
        countsIni[c + 1] = 1;
        for (; i >= 0; --i, --c)
        {
            if (argb[i] == argb[i + 1])
            {
                countsIni[c] = (ushort)(countsIni[c + 1] + (countsIni[c + 1] != MAX_LENGTH ? 1 : 0));
            }
            else
            {
                countsIni[c] = 1;
            }
        }

        {
            for (int y = 0; y <= 6; ++y)
            {
                for (int x = -6; x <= 6; ++x)
                {
                    int offset = y * xsize + x;
                    if (offset <= 0) continue;
                    int planeCode = DistanceToPlaneCode(xsize, offset) - 1;
                    if (planeCode >= WINDOW_OFFSETS_SIZE_MAX) continue;
                    windowOffsets[planeCode] = offset;
                }
            }
            for (i = 0; i < WINDOW_OFFSETS_SIZE_MAX; ++i)
            {
                if (windowOffsets[i] == 0) continue;
                windowOffsets[windowOffsetsSize++] = windowOffsets[i];
            }
            for (i = 0; i < windowOffsetsSize; ++i)
            {
                bool isReachable = false;
                for (int j = 0; j < windowOffsetsSize && !isReachable; ++j)
                {
                    isReachable |= windowOffsets[i] == windowOffsets[j] + 1;
                }
                if (!isReachable)
                {
                    windowOffsetsNew[windowOffsetsNewSize] = windowOffsets[i];
                    ++windowOffsetsNewSize;
                }
            }
        }

        hashChain.OffsetLength[0] = 0;
        for (i = 1; i < pixCount; ++i)
        {
            int ind;
            int bestLength = hashChainBest.FindLength(i);
            int bestOffset = 0;
            bool doCompute = true;

            if (bestLength >= MAX_LENGTH)
            {
                bestOffset = hashChainBest.FindOffset(i);
                for (ind = 0; ind < windowOffsetsSize; ++ind)
                {
                    if (bestOffset == windowOffsets[ind])
                    {
                        doCompute = false;
                        break;
                    }
                }
            }
            if (doCompute)
            {
                bool usePrev = (bestLengthPrev > 1) && (bestLengthPrev < MAX_LENGTH);
                int numInd = usePrev ? windowOffsetsNewSize : windowOffsetsSize;
                bestLength = usePrev ? bestLengthPrev - 1 : 0;
                bestOffset = usePrev ? bestOffsetPrev : 0;
                for (ind = 0; ind < numInd; ++ind)
                {
                    int currLength = 0;
                    int j = i;
                    int jOffset = usePrev ? i - windowOffsetsNew[ind] : i - windowOffsets[ind];
                    if (jOffset < 0 || argb[jOffset] != argb[i]) continue;
                    do
                    {
                        int countsJOffset = countsIni[jOffset];
                        int countsJ = countsIni[j];
                        if (countsJOffset != countsJ)
                        {
                            currLength += (countsJOffset < countsJ) ? countsJOffset : countsJ;
                            break;
                        }
                        currLength += countsJOffset;
                        jOffset += countsJOffset;
                        j += countsJOffset;
                    } while (currLength <= MAX_LENGTH && j < pixCount && argb[jOffset] == argb[j]);
                    if (bestLength < currLength)
                    {
                        bestOffset = usePrev ? windowOffsetsNew[ind] : windowOffsets[ind];
                        if (currLength >= MAX_LENGTH)
                        {
                            bestLength = MAX_LENGTH;
                            break;
                        }
                        else
                        {
                            bestLength = currLength;
                        }
                    }
                }
            }

            if (bestLength <= MIN_LENGTH)
            {
                hashChain.OffsetLength[i] = 0;
                bestOffsetPrev = 0;
                bestLengthPrev = 0;
            }
            else
            {
                hashChain.OffsetLength[i] = ((uint)bestOffset << Vp8lDsp.MAX_LENGTH_BITS) | (uint)bestLength;
                bestOffsetPrev = bestOffset;
                bestLengthPrev = bestLength;
            }
        }
        hashChain.OffsetLength[0] = 0;

        BackwardReferencesLz77(xsize, ysize, argb, cacheBits, hashChain, refs);
    }

    /// <summary>BackwardReferences2DLocality.</summary>
    private static void BackwardReferences2DLocality(int xsize, Vp8lBackwardRefs refs)
    {
        for (int i = 0; i < refs.Count; ++i)
        {
            if (refs.Data[i].Mode == PixOrCopy.kCopy)
            {
                int dist = (int)refs.Data[i].ArgbOrDistance;
                refs.Data[i].ArgbOrDistance = (uint)DistanceToPlaneCode(xsize, dist);
            }
        }
    }

    /// <summary>CalculateBestCacheSize.</summary>
    private static void CalculateBestCacheSize(uint[] argb, int quality, Vp8lBackwardRefs refs, ref int bestCacheBits)
    {
        int cacheBitsMax = (quality <= 25) ? 0 : bestCacheBits;
        ulong entropyMin = Vp8lDsp.WEBP_UINT64_MAX;
        var hashers = new Vp8lColorCache?[Vp8lDsp.MAX_COLOR_CACHE_BITS + 1];
        var histos = new Vp8lHistogram[Vp8lDsp.MAX_COLOR_CACHE_BITS + 1];

        if (cacheBitsMax == 0)
        {
            bestCacheBits = 0;
            return;
        }
        for (int i = 0; i <= cacheBitsMax; ++i)
        {
            histos[i] = Vp8lHistogramEnc.AllocateHistogram(i);
            Vp8lHistogramEnc.HistogramInit(histos[i], i, true);
            if (i == 0) continue;
            hashers[i] = new Vp8lColorCache(i);
        }

        int a = 0; // argb cursor
        for (int r = 0; r < refs.Count; ++r)
        {
            ref PixOrCopy v = ref refs.Data[r];
            if (v.Mode == PixOrCopy.kLiteral)
            {
                uint pix = argb[a++];
                uint aa = (pix >> 24) & 0xff;
                uint rr = (pix >> 16) & 0xff;
                uint gg = (pix >> 8) & 0xff;
                uint bb = (pix >> 0) & 0xff;
                int key = Vp8lDsp.HashPix(pix, 32 - cacheBitsMax);
                ++histos[0].Blue[bb];
                ++histos[0].Literal[gg];
                ++histos[0].Red[rr];
                ++histos[0].Alpha[aa];
                for (int i = cacheBitsMax; i >= 1; --i, key >>= 1)
                {
                    if (hashers[i]!.Lookup((uint)key) == pix)
                    {
                        ++histos[i].Literal[Vp8lDsp.NUM_LITERAL_CODES + Vp8lDsp.NUM_LENGTH_CODES + key];
                    }
                    else
                    {
                        hashers[i]!.Set((uint)key, pix);
                        ++histos[i].Blue[bb];
                        ++histos[i].Literal[gg];
                        ++histos[i].Red[rr];
                        ++histos[i].Alpha[aa];
                    }
                }
            }
            else
            {
                int len = v.Len;
                uint argbPrev = argb[a] ^ 0xffffffffu;
                Vp8lDsp.PrefixEncode(len, out int code, out _, out _);
                for (int i = 0; i <= cacheBitsMax; ++i) ++histos[i].Literal[Vp8lDsp.NUM_LITERAL_CODES + code];
                do
                {
                    if (argb[a] != argbPrev)
                    {
                        int key = Vp8lDsp.HashPix(argb[a], 32 - cacheBitsMax);
                        for (int i = cacheBitsMax; i >= 1; --i, key >>= 1) hashers[i]!.Colors[key] = argb[a];
                        argbPrev = argb[a];
                    }
                    a++;
                } while (--len != 0);
            }
        }

        for (int i = 0; i <= cacheBitsMax; ++i)
        {
            ulong entropy = Vp8lHistogramEnc.HistogramEstimateBits(histos[i]);
            if (i == 0 || entropy < entropyMin)
            {
                entropyMin = entropy;
                bestCacheBits = i;
            }
        }
    }

    /// <summary>BackwardRefsWithLocalCache.</summary>
    private static void BackwardRefsWithLocalCache(uint[] argb, int cacheBits, Vp8lBackwardRefs refs)
    {
        int pixelIndex = 0;
        var hashers = new Vp8lColorCache(cacheBits);
        for (int r = 0; r < refs.Count; ++r)
        {
            ref PixOrCopy v = ref refs.Data[r];
            if (v.Mode == PixOrCopy.kLiteral)
            {
                uint argbLiteral = v.ArgbOrDistance;
                int ix = hashers.Contains(argbLiteral);
                if (ix >= 0) v = PixOrCopy.CreateCacheIdx(ix);
                else hashers.Insert(argbLiteral);
                ++pixelIndex;
            }
            else
            {
                for (int k = 0; k < v.Len; ++k) hashers.Insert(argb[pixelIndex++]);
            }
        }
    }

    /// <summary>GetBackwardReferencesLowEffort.</summary>
    private static Vp8lBackwardRefs GetBackwardReferencesLowEffort(int width, int height, uint[] argb, ref int cacheBits,
                                                                   Vp8lHashChain hashChain, Vp8lBackwardRefs refsLz77)
    {
        cacheBits = 0;
        BackwardReferencesLz77(width, height, argb, 0, hashChain, refsLz77);
        BackwardReferences2DLocality(width, refsLz77);
        return refsLz77;
    }

    /// <summary>GetBackwardReferences.</summary>
    private static void GetBackwardReferences(int width, int height, uint[] argb, int quality, int lz77TypesToTry,
                                              int cacheBitsMax, bool doNoCache, Vp8lHashChain hashChain,
                                              Vp8lBackwardRefs[] refs, int refsOff, ref int cacheBitsBest)
    {
        int[] lz77TypesBest = { 0, 0 };
        ulong[] bitCostsBest = { Vp8lDsp.WEBP_UINT64_MAX, Vp8lDsp.WEBP_UINT64_MAX };
        Vp8lHashChain? hashChainBox = null;
        Vp8lBackwardRefs refsTmp = refs[refsOff + (doNoCache ? 2 : 1)];
        Vp8lHistogram histo = Vp8lHistogramEnc.AllocateHistogram(Vp8lDsp.MAX_COLOR_CACHE_BITS);

        for (int lz77Type = 1; lz77TypesToTry != 0; lz77TypesToTry &= ~lz77Type, lz77Type <<= 1)
        {
            ulong bitCost = 0;
            if ((lz77TypesToTry & lz77Type) == 0) continue;
            switch (lz77Type)
            {
                case kLZ77RLE:
                    BackwardReferencesRle(width, height, argb, 0, refsTmp);
                    break;
                case kLZ77Standard:
                    BackwardReferencesLz77(width, height, argb, 0, hashChain, refsTmp);
                    break;
                case kLZ77Box:
                    hashChainBox = new Vp8lHashChain(width * height);
                    BackwardReferencesLz77Box(width, height, argb, 0, hashChain, hashChainBox, refsTmp);
                    break;
            }

            for (int i = 1; i >= 0; --i)
            {
                int cacheBits = (i == 1) ? 0 : cacheBitsMax;
                if (i == 1 && !doNoCache) continue;
                if (i == 0)
                {
                    CalculateBestCacheSize(argb, quality, refsTmp, ref cacheBits);
                    if (cacheBits > 0) BackwardRefsWithLocalCache(argb, cacheBits, refsTmp);
                }
                if (i == 0 && doNoCache && cacheBits == 0)
                {
                    // No need to re-compute bit_cost as it was computed at i == 1.
                }
                else
                {
                    Vp8lHistogramEnc.HistogramCreate(histo, refsTmp, cacheBits);
                    bitCost = Vp8lHistogramEnc.HistogramEstimateBits(histo);
                }
                if (bitCost < bitCostsBest[i])
                {
                    if (i == 1)
                    {
                        refs[refsOff + 1].CloneFrom(refsTmp);
                    }
                    else
                    {
                        Vp8lBackwardRefs.Swap(refsTmp, refs[refsOff + 0]);
                    }
                    bitCostsBest[i] = bitCost;
                    lz77TypesBest[i] = lz77Type;
                    if (i == 0) cacheBitsBest = cacheBits;
                }
            }
        }

        for (int i = 1; i >= 0; --i)
        {
            if (i == 1 && !doNoCache) continue;
            if ((lz77TypesBest[i] == kLZ77Standard || lz77TypesBest[i] == kLZ77Box) && quality >= 25)
            {
                Vp8lHashChain hashChainTmp = (lz77TypesBest[i] == kLZ77Standard) ? hashChain : hashChainBox!;
                int cacheBits = (i == 1) ? 0 : cacheBitsBest;
                Vp8lBackwardRefsCost.TraceBackwards(width, height, argb, cacheBits, hashChainTmp, refs[refsOff + i], refsTmp);
                Vp8lHistogramEnc.HistogramCreate(histo, refsTmp, cacheBits);
                ulong bitCostTrace = Vp8lHistogramEnc.HistogramEstimateBits(histo);
                if (bitCostTrace < bitCostsBest[i]) Vp8lBackwardRefs.Swap(refsTmp, refs[refsOff + i]);
            }

            BackwardReferences2DLocality(width, refs[refsOff + i]);

            if (i == 1 && lz77TypesBest[0] == lz77TypesBest[1] && cacheBitsBest == 0)
            {
                refs[refsOff + 0].CloneFrom(refs[refsOff + 1]);
                break;
            }
        }
    }

    /// <summary>VP8LGetBackwardReferences. refs[refsOff .. refsOff + 2] are the refs_array entries.</summary>
    public static void GetBackwardReferences(int width, int height, uint[] argb, int quality, bool lowEffort,
                                             int lz77TypesToTry, int cacheBitsMax, bool doNoCache, Vp8lHashChain hashChain,
                                             Vp8lBackwardRefs[] refs, int refsOff, out int cacheBitsBest)
    {
        cacheBitsBest = 0;
        if (lowEffort)
        {
            cacheBitsBest = cacheBitsMax;
            Vp8lBackwardRefs refsBest = GetBackwardReferencesLowEffort(width, height, argb, ref cacheBitsBest, hashChain,
                                                                       refs[refsOff]);
            Vp8lBackwardRefs.Swap(refsBest, refs[refsOff]);
        }
        else
        {
            GetBackwardReferences(width, height, argb, quality, lz77TypesToTry, cacheBitsMax, doNoCache, hashChain, refs,
                                  refsOff, ref cacheBitsBest);
        }
    }
}

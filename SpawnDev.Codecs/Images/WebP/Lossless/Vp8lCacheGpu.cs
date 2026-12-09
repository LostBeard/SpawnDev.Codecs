// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L color cache passes on the accelerator (BSD, see NOTICE.md: src/enc/backward_references_enc.c
// CalculateBestCacheSize, BackwardRefsWithLocalCache; src/utils/color_cache_utils.h VP8LColorCache), statement for
// statement as the CPU reference has them.
//
// CalculateBestCacheSize builds one histogram per cache size 0..cache_bits_max over the references; libwebp walks the
// references once and updates every size inside, but each size's histogram and color cache depend only on the references
// and the pixels, never on another size's state, so here thread i walks the references for size i alone (the same counts),
// a bounded number of references per launch. The sizes' estimates (Vp8lEntropyGpu.EstimateBitsKernel) and libwebp's
// first-minimum pick follow (PickKernel). Color caches start zeroed, as libwebp's (the pixel 0x00000000 hits at once).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's VP8L color cache passes as accelerator kernels.</summary>
internal static class Vp8lCacheGpu
{
    public const int MaxColorCacheBits = 10;

    /// <summary>Per-size walk state ints: next reference, pixel cursor.</summary>
    public const int WalkInts = 2;

    /// <summary>VP8LHashPix.</summary>
    public static int HashPix(uint argb, int shift) => (int)((argb * 0x1e35a7bdu) >> shift);

    /// <summary>
    /// CalculateBestCacheSize's walk for cache size i = thread (0..cacheBitsMax) from reference walk[i].r until maxPixels
    /// pixels are consumed (whole references: a launch until the walk ends covers at least maxPixels, so pixels / maxPixels
    /// + 2 launches finish it however few references there are):
    /// histogram i at histos + i * HistoInts (cleared, palette code bits i, before the first launch), color cache i at
    /// caches + (1 &lt;&lt; i) (zeroed before the first launch; caches holds 2 &lt;&lt; cacheBitsMax ints). Refs: 3 ints each.
    /// </summary>
    public static void CacheWalkKernel(Index1D i, ArrayView<int> argb, ArrayView<int> refs, ArrayView<int> job,
        ArrayView<int> histos, ArrayView<int> caches, ArrayView<int> walk, int maxPixels)
    {
        // the largest cache bits from the job record (launch MaxColorCacheBits + 1 threads)
        int cacheBitsMax = job[Vp8lJob.CacheBits];
        if (i > cacheBitsMax) return;
        int h = i * Vp8lEntropyGpu.HistoInts;
        int c = 1 << i;   // cache i's slots: [2^i, 2^(i+1))
        int r = walk[WalkInts * i], a = walk[WalkInts * i + 1];
        int refCount = refs[0];
        int stopAt = a + maxPixels;
        for (; (r < refCount) & (a < stopAt); ++r)
        {
            int mode = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r];
            if (mode == Vp8lBackwardRefsGpu.ModeLiteral)
            {
                uint pix = (uint)argb[a++];
                int aa = (int)((pix >> 24) & 0xff), rr = (int)((pix >> 16) & 0xff), gg = (int)((pix >> 8) & 0xff), bb = (int)(pix & 0xff);
                if (i == 0)
                {
                    histos[h + Vp8lEntropyGpu.HBlue + bb]++;
                    histos[h + Vp8lEntropyGpu.HLiteral + gg]++;
                    histos[h + Vp8lEntropyGpu.HRed + rr]++;
                    histos[h + Vp8lEntropyGpu.HAlpha + aa]++;
                }
                else
                {
                    // key for size i: HashPix(pix, 32 - cacheBitsMax) >> (cacheBitsMax - i)
                    int key = HashPix(pix, 32 - cacheBitsMax) >> (cacheBitsMax - i);
                    if ((uint)caches[c + key] == pix)
                    {
                        histos[h + Vp8lEntropyGpu.HLiteral + Vp8lEntropyGpu.NumLiteralCodes + Vp8lEntropyGpu.NumLengthCodes + key]++;
                    }
                    else
                    {
                        caches[c + key] = (int)pix;
                        histos[h + Vp8lEntropyGpu.HBlue + bb]++;
                        histos[h + Vp8lEntropyGpu.HLiteral + gg]++;
                        histos[h + Vp8lEntropyGpu.HRed + rr]++;
                        histos[h + Vp8lEntropyGpu.HAlpha + aa]++;
                    }
                }
            }
            else
            {
                // a copy (libwebp's refs here hold no cache indices: they come from LZ77 / RLE / box without a cache)
                int len = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1];
                uint argbPrev = (uint)argb[a] ^ 0xffffffffu;
                Vp8lStoreGpu.PrefixEncode(len, out int code, out _, out _);
                histos[h + Vp8lEntropyGpu.HLiteral + Vp8lEntropyGpu.NumLiteralCodes + code]++;
                do
                {
                    if ((uint)argb[a] != argbPrev)
                    {
                        if (i > 0) caches[c + (HashPix((uint)argb[a], 32 - cacheBitsMax) >> (cacheBitsMax - i))] = argb[a];
                        argbPrev = (uint)argb[a];
                    }
                    a++;
                } while (--len != 0);
            }
        }
        walk[WalkInts * i] = r;
        walk[WalkInts * i + 1] = a;
    }

    /// <summary>CalculateBestCacheSize's pick: the first size with the lowest estimate (one thread) into out[0].</summary>
    public static void PickKernel(Index1D _, ArrayView<long> estimates, ArrayView<int> job, ArrayView<int> outBits)
    {
        int cacheBitsMax = job[Vp8lJob.CacheBits];
        ulong entropyMin = ulong.MaxValue;
        int best = 0;
        for (int i = 0; i <= cacheBitsMax; ++i)
        {
            ulong entropy = (ulong)estimates[i];
            if (i == 0 || entropy < entropyMin)
            {
                entropyMin = entropy;
                best = i;
            }
        }
        outBits[0] = best;
    }

    /// <summary>
    /// BackwardRefsWithLocalCache from reference state[0] until maxPixels pixels are consumed (whole references; see
    /// CacheWalkKernel) (one thread): literals found in the cache become
    /// cache indices, the rest go into it; copies insert every pixel. state = (next ref, pixel cursor); the cache (1 &lt;&lt;
    /// cacheBits ints) zeroed before the first launch.
    /// </summary>
    public static void LocalCacheKernel(Index1D _, ArrayView<int> argb, ArrayView<int> refs, ArrayView<int> bits,
        ArrayView<int> cache, ArrayView<int> state, int maxPixels)
    {
        // the cache bits CalculateBestCacheSize chose (bits[0]); none: the refs stay as they are
        int cacheBits = bits[0];
        if (cacheBits == 0) return;
        int shift = 32 - cacheBits;
        int r = state[0], pixelIndex = state[1];
        int refCount = refs[0];
        int stopAt = pixelIndex + maxPixels;
        for (; (r < refCount) & (pixelIndex < stopAt); ++r)
        {
            if (refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r] == Vp8lBackwardRefsGpu.ModeLiteral)
            {
                uint argbLiteral = (uint)refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 2];
                int key = HashPix(argbLiteral, shift);
                if ((uint)cache[key] == argbLiteral)
                {
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r] = Vp8lBackwardRefsGpu.ModeCacheIdx;
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1] = 1;
                    refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 2] = key;
                }
                else
                {
                    cache[key] = (int)argbLiteral;
                }
                ++pixelIndex;
            }
            else
            {
                // refs was created without local cache, so it can not have cache indexes
                int len = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1];
                for (int k = 0; k < len; ++k)
                {
                    uint p = (uint)argb[pixelIndex++];
                    cache[HashPix(p, shift)] = (int)p;
                }
            }
        }
        state[0] = r;
        state[1] = pixelIndex;
    }
}

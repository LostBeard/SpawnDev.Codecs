// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L color-indexing pieces on the accelerator (BSD, see NOTICE.md: src/utils/palette.c GetColorPalette,
// PaletteSort (kSortedDefault, kMinimizeDelta: PaletteSortMinimizeDeltas / PaletteHasNonMonotonousDeltas /
// PaletteColorDistance, kModifiedZeng: CoOccurrenceBuild / CoOccurrenceFindMax / PaletteSortModifiedZeng),
// PrepareMapToPalette / SearchColorNoIdx; src/enc/vp8l_enc.c ApplyPalette / MapImageFromPalette, EncodePalette's deltas;
// src/dsp/lossless_enc.c VP8LBundleColorMap), statement for statement as the CPU reference has them.
//
// The palette buffer `pal` (ints): [0] the color count (MAX_PALETTE_SIZE + 1 = more colors than a palette holds),
// [1, 257) the colors sorted ascending (palette_sorted), [257, 513) the palette in the chosen order, [513, 769) the index
// map (position in palette_sorted -> position in palette).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's VP8L palette as accelerator kernels.</summary>
internal static class Vp8lPaletteGpu
{
    public const int MaxPaletteSize = 256;
    public const int PCount = 0, PSorted = 1, PPalette = 1 + MaxPaletteSize, PIdxMap = 1 + 2 * MaxPaletteSize;
    public const int PalInts = 1 + 3 * MaxPaletteSize;
    public const int SortedDefault = 0, MinimizeDelta = 1, ModifiedZeng = 2;
    private const int ColorHashSize = MaxPaletteSize * 4, ColorHashRightShift = 22;

    // GetColorPalette in parallel: ColorPaletteInsertKernel (many threads) then ColorPaletteFinishKernel (one). The result is
    // a set (the distinct colors, sorted ascending), so the order the threads find them in does not matter. scratch:
    // [0, 1024) the hash slots (a color, 0 = empty), [SCount] the distinct colors found, [SZero] 1 once color 0 was seen
    // (0 marks an empty slot, so color 0 is counted by its own flag); zeroed before.
    public const int PalThreads = 4096, SCount = ColorHashSize, SZero = ColorHashSize + 1;

    /// <summary>
    /// Thread t inserts the colors of its chunk of the picture (pixels [t * chunk, (t + 1) * chunk) in raster order) into the
    /// shared hash: a plain read first (a color already there costs no atomic), compare-exchange to claim an empty slot,
    /// linear probing as libwebp. Every thread stops once more than MAX_PALETTE_SIZE colors are counted (the exact count is
    /// no longer needed; it also bounds the table's fill).
    /// </summary>
    public static void ColorPaletteInsertKernel(Index1D t, ArrayView<int> argb, int width, int height, int stride, ArrayView<int> scratch)
    {
        long pix = (long)width * height;
        long chunk = (pix + PalThreads - 1) / PalThreads;
        long start = t * chunk;
        long end = start + chunk < pix ? start + chunk : pix;
        bool havePrev = false;
        uint prev = 0;
        for (long i = start; i < end; i++)
        {
            int y = (int)(i / width), x = (int)(i - (long)y * width);
            uint c = (uint)argb[y * stride + x];
            if (havePrev && c == prev) continue;
            havePrev = true;
            prev = c;
            if (scratch[SCount] > MaxPaletteSize) return;
            if (c == 0)
            {
                if (scratch[SZero] == 0 && Atomic.CompareExchange(ref scratch[SZero], 0, 1) == 0) Atomic.Add(ref scratch[SCount], 1);
                continue;
            }
            int key = Vp8lCacheGpu.HashPix(c, ColorHashRightShift);
            bool done = false;
            while (!done)
            {
                int seen = scratch[key];
                if ((uint)seen == c) done = true;
                else if (seen == 0)
                {
                    int old = Atomic.CompareExchange(ref scratch[key], 0, (int)c);
                    if (old == 0) { Atomic.Add(ref scratch[SCount], 1); done = true; }
                    else if ((uint)old == c) done = true;
                    else key = (key + 1) & (ColorHashSize - 1);
                }
                else key = (key + 1) & (ColorHashSize - 1);
                if (!done && scratch[SCount] > MaxPaletteSize) return;
            }
        }
    }

    /// <summary>GetColorPalette's result from ColorPaletteInsertKernel's hash (one thread): the colors sorted ascending, or the
    /// count MAX_PALETTE_SIZE + 1 when there are more.</summary>
    public static void ColorPaletteFinishKernel(Index1D _, ArrayView<int> scratch, ArrayView<int> pal)
    {
        if (scratch[SCount] > MaxPaletteSize)
        {
            pal[PCount] = MaxPaletteSize + 1;
            return;
        }
        int numColors = 0;
        if (scratch[SZero] != 0) pal[PSorted + numColors++] = 0;
        for (int i = 0; i < ColorHashSize; ++i)
        {
            if (scratch[i] != 0) pal[PSorted + numColors++] = scratch[i];
        }
        // sorted ascending (qsort with PaletteCompareColorsForQsort)
        for (int i = 1; i < numColors; i++)
        {
            uint v = (uint)pal[PSorted + i];
            int j = i - 1;
            while (j >= 0 && (uint)pal[PSorted + j] > v)
            {
                pal[PSorted + j + 1] = pal[PSorted + j];
                j--;
            }
            pal[PSorted + j + 1] = (int)v;
        }
        pal[PCount] = numColors;
    }

    /// <summary>
    /// GetColorPalette (one thread): the colors in a 1024-slot open-addressing hash (libwebp's), then sorted ascending; the
    /// count MAX_PALETTE_SIZE + 1 when there are more. scratch: 2 x 1024 ints (in use, colors), zeroed before.
    /// </summary>
    public static void ColorPaletteKernel(Index1D _, ArrayView<int> argb, int width, int height, int stride,
        ArrayView<int> scratch, ArrayView<int> pal)
    {
        int inUse = 0, colors = ColorHashSize;
        int numColors = 0;
        uint lastPix = ~(uint)argb[0];
        int row = 0;
        bool tooMany = false;
        for (int y = 0; y < height && !tooMany; ++y)
        {
            for (int x = 0; x < width && !tooMany; ++x)
            {
                if ((uint)argb[row + x] == lastPix) continue;
                lastPix = (uint)argb[row + x];
                int key = Vp8lCacheGpu.HashPix(lastPix, ColorHashRightShift);
                while (true)
                {
                    if (scratch[inUse + key] == 0)
                    {
                        scratch[colors + key] = (int)lastPix;
                        scratch[inUse + key] = 1;
                        ++numColors;
                        if (numColors > MaxPaletteSize) tooMany = true;   // exact count no longer needed
                        break;
                    }
                    else if ((uint)scratch[colors + key] == lastPix)
                    {
                        break;   // the color is already there
                    }
                    else
                    {
                        // some other color sits here, so do linear conflict resolution
                        ++key;
                        key &= ColorHashSize - 1;
                    }
                }
            }
            row += stride;
        }
        if (tooMany)
        {
            pal[PCount] = MaxPaletteSize + 1;
            return;
        }
        // collect the colors from the hash, then sort them ascending (qsort with PaletteCompareColorsForQsort)
        numColors = 0;
        for (int i = 0; i < ColorHashSize; ++i)
        {
            if (scratch[inUse + i] != 0) pal[PSorted + numColors++] = scratch[colors + i];
        }
        for (int i = 1; i < numColors; i++)
        {
            uint v = (uint)pal[PSorted + i];
            int j = i - 1;
            while (j >= 0 && (uint)pal[PSorted + j] > v)
            {
                pal[PSorted + j + 1] = pal[PSorted + j];
                j--;
            }
            pal[PSorted + j + 1] = (int)v;
        }
        pal[PCount] = numColors;
    }

    // ------------------------------------------------------------------ sorting

    private static uint SubPixels(uint a, uint b)
    {
        uint alphaAndGreen = 0x00ff00ffu + (a & 0xff00ff00u) - (b & 0xff00ff00u);
        uint redAndBlue = 0xff00ff00u + (a & 0x00ff00ffu) - (b & 0x00ff00ffu);
        return (alphaAndGreen & 0xff00ff00u) | (redAndBlue & 0x00ff00ffu);
    }

    private static uint PaletteComponentDistance(uint v) => (v <= 128) ? v : (256 - v);

    /// <summary>PaletteColorDistance.</summary>
    private static uint PaletteColorDistance(uint col1, uint col2)
    {
        uint diff = SubPixels(col1, col2);
        const uint kMoreWeightForRGBThanForAlpha = 9;
        uint score = PaletteComponentDistance((diff >> 0) & 0xff);
        score += PaletteComponentDistance((diff >> 8) & 0xff);
        score += PaletteComponentDistance((diff >> 16) & 0xff);
        score *= kMoreWeightForRGBThanForAlpha;
        score += PaletteComponentDistance((diff >> 24) & 0xff);
        return score;
    }

    /// <summary>PaletteHasNonMonotonousDeltas (over pal[PSorted]).</summary>
    private static bool PaletteHasNonMonotonousDeltas(ArrayView<int> pal, int numColors)
    {
        uint predict = 0x000000;
        int signFound = 0x00;
        for (int i = 0; i < numColors; ++i)
        {
            uint diff = SubPixels((uint)pal[PSorted + i], predict);
            uint rd = (diff >> 16) & 0xff, gd = (diff >> 8) & 0xff, bd = (diff >> 0) & 0xff;
            if (rd != 0x00) signFound |= (rd < 0x80) ? 1 : 2;
            if (gd != 0x00) signFound |= (gd < 0x80) ? 8 : 16;
            if (bd != 0x00) signFound |= (bd < 0x80) ? 64 : 128;
            predict = (uint)pal[PSorted + i];
        }
        return ((signFound & (signFound << 1)) & 0xff) != 0;
    }

    private static void SwapPal(ArrayView<int> pal, int a, int b)
    {
        int t = pal[PPalette + a];
        pal[PPalette + a] = pal[PPalette + b];
        pal[PPalette + b] = t;
    }

    /// <summary>
    /// PaletteSort for the sorting method (one thread). ModifiedZeng needs the co-occurrence matrix (CoOccurrenceKernel, after
    /// IdxMapFromSortedKernel) in cooc and 3 x 256 ints of scratch.
    /// </summary>
    public static void PaletteSortKernel(Index1D _, int method, ArrayView<int> pal, ArrayView<int> cooc, ArrayView<int> scratch,
        ArrayView<int> gate, int gateAt)
    {
        if (gate[gateAt] == 0) return;   // the crunch config does not use this step
        int numColors = pal[PCount];
        if (method == SortedDefault)
        {
            if (pal[PSorted] == 0 && numColors > 17)
            {
                for (int i = 0; i < numColors - 1; i++) pal[PPalette + i] = pal[PSorted + 1 + i];
                pal[PPalette + numColors - 1] = 0;
            }
            else
            {
                for (int i = 0; i < numColors; i++) pal[PPalette + i] = pal[PSorted + i];
            }
            return;
        }
        if (method == MinimizeDelta)
        {
            // PaletteSortMinimizeDeltas
            uint predict = 0x00000000;
            for (int i = 0; i < numColors; i++) pal[PPalette + i] = pal[PSorted + i];
            if (!PaletteHasNonMonotonousDeltas(pal, numColors)) return;
            // find the best permutation: put the 0 last if there is one and the palette is big (as the default sort does)
            if (numColors > 17)
            {
                if (pal[PPalette] == 0)
                {
                    --numColors;
                    SwapPal(pal, numColors, 0);
                }
            }
            // greedy nearest-delta search
            for (int i = 0; i < numColors; ++i)
            {
                int bestIx = i;
                uint bestScore = ~0u;
                for (int k = i; k < numColors; ++k)
                {
                    uint curScore = PaletteColorDistance((uint)pal[PPalette + k], predict);
                    if (bestScore > curScore)
                    {
                        bestScore = curScore;
                        bestIx = k;
                    }
                }
                SwapPal(pal, bestIx, i);
                predict = (uint)pal[PPalette + i];
            }
            return;
        }
        // kModifiedZeng
        SortModifiedZeng(pal, numColors, cooc, scratch);
    }

    /// <summary>PaletteSortModifiedZeng (the co-occurrence matrix is built by CoOccurrenceKernel).</summary>
    private static void SortModifiedZeng(ArrayView<int> pal, int numColorsIn, ArrayView<int> cooc, ArrayView<int> sc)
    {
        uint numColors = (uint)numColorsIn;
        int remapping = 0, sumIndex = 256, sumSum = 512;
        if (numColors <= 1)
        {
            // libwebp returns without writing the palette: it keeps what the previous sort wrote (pal is reused)
            return;
        }
        for (int k = 0; k < 768; k++) sc[k] = 0;
        // CoOccurrenceFindMax
        uint bestSum = 0u;
        int c1 = 0;
        for (uint i = 0; i < numColors; ++i)
        {
            uint sum = 0;
            for (uint j = 0; j < numColors; ++j) sum += (uint)cooc[(int)(i * numColors + j)];
            if (sum > bestSum)
            {
                bestSum = sum;
                c1 = (int)i;
            }
        }
        int c2 = 0;
        uint bestCooccurrence = 0u;
        for (uint i = 0; i < numColors; ++i)
        {
            uint v = (uint)cooc[(int)((uint)c1 * numColors + i)];
            if (v > bestCooccurrence)
            {
                bestCooccurrence = v;
                c2 = (int)i;
            }
        }
        sc[remapping + 0] = c1;
        sc[remapping + 1] = c2;

        uint first = 0, last = 1;
        uint numSums = numColors - 2;
        if (numSums > 0)
        {
            int best = 0;
            sc[sumIndex + 0] = 0;
            sc[sumSum + 0] = 0;
            uint j = 0;
            for (uint i = 0; i < numColors; ++i)
            {
                if (i == (uint)sc[remapping + 0] || i == (uint)sc[remapping + 1]) continue;
                sc[sumIndex + (int)j] = (int)i;
                sc[sumSum + (int)j] = (int)((uint)cooc[(int)(i * numColors + (uint)sc[remapping + 0])] +
                                            (uint)cooc[(int)(i * numColors + (uint)sc[remapping + 1])]);
                if ((uint)sc[sumSum + (int)j] > (uint)sc[sumSum + best]) best = (int)j;
                ++j;
            }
            while (numSums > 0)
            {
                int bestIndex = sc[sumIndex + best];
                // compute delta to know if we need to prepend or append the best index
                int delta = 0;
                int n = (int)(numColors - numSums);
                uint ind;
                for (ind = first, j = 0; (ind + j) % numColors != last + 1; ++j)
                {
                    int lJ = sc[remapping + (int)((ind + j) % numColors)];
                    delta += (n - 1 - 2 * (int)j) * cooc[(int)((uint)bestIndex * numColors + (uint)lJ)];
                }
                if (delta > 0)
                {
                    first = (first == 0) ? numColors - 1 : first - 1;
                    sc[remapping + (int)first] = bestIndex;
                }
                else
                {
                    ++last;
                    sc[remapping + (int)last] = bestIndex;
                }
                // remove best_sum from sums
                sc[sumIndex + best] = sc[sumIndex + (int)numSums - 1];
                sc[sumSum + best] = sc[sumSum + (int)numSums - 1];
                --numSums;
                // update all the sums and find the best one
                best = 0;
                for (uint i = 0; i < numSums; ++i)
                {
                    sc[sumSum + (int)i] = (int)((uint)sc[sumSum + (int)i] + (uint)cooc[(int)((uint)bestIndex * numColors + (uint)sc[sumIndex + (int)i])]);
                    if ((uint)sc[sumSum + (int)i] > (uint)sc[sumSum + best]) best = (int)i;
                }
            }
        }
        for (uint i = 0; i < numColors; ++i) pal[PPalette + (int)i] = pal[PSorted + sc[remapping + (int)((first + i) % numColors)]];
    }

    // ------------------------------------------------------------------ mapping

    /// <summary>SearchColorNoIdx over pal[PSorted] (the color is in it).</summary>
    private static int SearchColor(ArrayView<int> pal, uint color, int numColors)
    {
        int low = 0, hi = numColors;
        if ((uint)pal[PSorted + low] == color) return low;
        while (true)
        {
            int mid = (low + hi) >> 1;
            uint m = (uint)pal[PSorted + mid];
            if (m == color) return mid;
            else if (m < color) low = mid;
            else hi = mid;
        }
    }

    /// <summary>The index map (PrepareMapToPalette): pal[PIdxMap + position in palette_sorted] = position in palette (one thread an entry).</summary>
    public static void IdxMapKernel(Index1D i, ArrayView<int> pal, ArrayView<int> gate, int gateAt)
    {
        if (gate[gateAt] == 0) return;   // the crunch config does not use this step
        int numColors = pal[PCount];
        if (i >= numColors) return;
        pal[PIdxMap + SearchColor(pal, (uint)pal[PPalette + i], numColors)] = i;
    }

    /// <summary>
    /// The identity index map over palette_sorted (CoOccurrenceBuild runs on palette_in = palette_sorted: its
    /// PrepareMapToPalette maps sorted onto itself). One thread an entry.
    /// </summary>
    public static void IdxMapSortedKernel(Index1D i, ArrayView<int> pal, ArrayView<int> gate, int gateAt)
    {
        if (gate[gateAt] == 0) return;   // the crunch config does not use this step
        if (i < pal[PCount]) pal[PIdxMap + i] = i;
    }

    /// <summary>
    /// CoOccurrenceBuild's counts, one thread a pixel (counting is order-free: atomics): the pixel's index against its left
    /// and top neighbours' (the index map must be IdxMapSortedKernel's). cooc: num_colors^2 ints, zeroed before.
    /// </summary>
    public static void CoOccurrenceKernel(Index1D p, ArrayView<int> argb, int width, int height, ArrayView<int> pal, ArrayView<int> cooc,
        ArrayView<int> gate, int gateAt)
    {
        if (gate[gateAt] == 0) return;   // the crunch config does not use this step
        int numColors = pal[PCount];
        int y = p / width, x = p - y * width;
        int idx = pal[PIdxMap + SearchColor(pal, (uint)argb[p], numColors)];
        if (x > 0)
        {
            int leftIdx = pal[PIdxMap + SearchColor(pal, (uint)argb[p - 1], numColors)];
            if (idx != leftIdx)
            {
                Atomic.Add(ref cooc[idx * numColors + leftIdx], 1);
                Atomic.Add(ref cooc[leftIdx * numColors + idx], 1);
            }
        }
        if (y > 0)
        {
            int topIdx = pal[PIdxMap + SearchColor(pal, (uint)argb[p - width], numColors)];
            if (idx != topIdx)
            {
                Atomic.Add(ref cooc[idx * numColors + topIdx], 1);
                Atomic.Add(ref cooc[topIdx * numColors + idx], 1);
            }
        }
    }

    /// <summary>MapImageFromPalette's bits per index: 3 (2 colors), 2 (4), 1 (16), else 0.</summary>
    public static int XBits(int paletteSize) =>
        paletteSize <= 4 ? (paletteSize <= 2 ? 3 : 2) : (paletteSize <= 16 ? 1 : 0);

    /// <summary>
    /// ApplyPalette + VP8LBundleColorMap: output pixel o (of width SubSampleSize(width, xbits) per row) bundles 1 &lt;&lt; xbits
    /// palette indices (one thread an output pixel; the index map must be IdxMapKernel's).
    /// </summary>
    public static void ApplyPaletteKernel(Index1D o, ArrayView<int> argb, int width, int height, ArrayView<int> pal, ArrayView<int> dst,
        ArrayView<int> gate, int gateAt)
    {
        if (gate[gateAt] == 0) return;   // the crunch config does not use this step
        // the bundling bits from the palette size (launch width x height threads: the packed image is at most that)
        int numColors = pal[PCount];
        int xbits = XBits(numColors);
        int dstWidth = Vp8lStoreGpu.SubSampleSize(width, xbits);
        if (o >= dstWidth * height) return;
        int y = o / dstWidth, xo = o - y * dstWidth;
        if (xbits > 0)
        {
            int bitDepth = 1 << (3 - xbits);
            uint code = 0xff000000u;
            for (int s = 0; s < (1 << xbits); s++)
            {
                int x = (xo << xbits) + s;
                if (x >= width) break;
                uint idx = (uint)pal[PIdxMap + SearchColor(pal, (uint)argb[y * width + x], numColors)];
                code |= idx << (8 + bitDepth * s);
            }
            dst[o] = (int)code;
        }
        else
        {
            uint idx = (uint)pal[PIdxMap + SearchColor(pal, (uint)argb[y * width + xo], numColors)];
            dst[o] = (int)(0xff000000u | (idx << 8));
        }
    }

    /// <summary>
    /// EncodePalette's image (one thread): the palette as deltas (tmp_palette[i] = palette[i] - palette[i - 1]) without a
    /// trailing 0 above 17 colors; the encoded length into outLen[0]. dst: the 1-row image.
    /// </summary>
    public static void PaletteDeltasKernel(Index1D _, ArrayView<int> pal, ArrayView<int> dst, ArrayView<int> outLen, ArrayView<int> gate,
        int gateAt)
    {
        if (gate[gateAt] == 0)
        {
            outLen[0] = 0;   // no palette in this crunch config: its sub-image is empty
            return;
        }
        int paletteSize = pal[PCount];
        int encoded = (pal[PPalette + paletteSize - 1] == 0 && paletteSize > 17) ? paletteSize - 1 : paletteSize;
        for (int i = encoded - 1; i >= 1; --i) dst[i] = (int)SubPixels((uint)pal[PPalette + i], (uint)pal[PPalette + i - 1]);
        dst[0] = pal[PPalette];
        outLen[0] = encoded;
    }
}

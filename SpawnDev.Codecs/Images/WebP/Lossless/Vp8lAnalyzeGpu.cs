// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L analysis and small transforms on the accelerator (BSD, see NOTICE.md: src/enc/vp8l_enc.c
// AnalyzeEntropy (AddSingle, AddSingleSubGreen, HashPix), ClampBits / GetHistoBits / GetTransformBits;
// src/enc/predictor_enc.c VP8LOptimizeSampling; src/dsp/lossless_enc.c VP8LSubtractGreenFromBlueAndRed_C), statement for
// statement as the CPU reference has them.
//
// AnalyzeEntropy's histograms: libwebp walks the pixels in raster order, but a pixel's contribution depends only on itself,
// the pixel before it in raster order and the one above, and counts commute: one thread a pixel, atomics. The entropies
// and the choice follow in one thread.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's VP8L analysis as accelerator kernels.</summary>
internal static class Vp8lAnalyzeGpu
{
    public const int Direct = 0, Spatial = 1, SubGreen = 2, SpatialSubGreen = 3, Palette = 4, PaletteAndSpatial = 5;
    private const int HAlpha = 0, HAlphaPred = 1, HGreen = 2, HGreenPred = 3, HRed = 4, HRedPred = 5, HBlue = 6, HBluePred = 7,
        HRedSubGreen = 8, HRedPredSubGreen = 9, HBlueSubGreen = 10, HBluePredSubGreen = 11, HPalette = 12, HTotal = 13;
    public const int NumBuckets = 256;

    /// <summary>The histogram buffer's size (13 x 256 ints).</summary>
    public const int HistoInts = HTotal * NumBuckets;

    /// <summary>The result buffer: min_entropy_ix, red_and_blue_always_zero.</summary>
    public const int ResultInts = 2;

    /// <summary>HashPix (vp8l_enc.c).</summary>
    private static int HashPix(uint pix) => (int)((((ulong)pix + (pix >> 19)) * 0x39c5fba7UL & 0xffffffffUL) >> 24);

    private static uint SubPixels(uint a, uint b)
    {
        uint alphaAndGreen = 0x00ff00ffu + (a & 0xff00ff00u) - (b & 0xff00ff00u);
        uint redAndBlue = 0xff00ff00u + (a & 0x00ff00ffu) - (b & 0x00ff00ffu);
        return (alphaAndGreen & 0xff00ff00u) | (redAndBlue & 0x00ff00ffu);
    }

    private static void AddSingle(ArrayView<int> h, uint p, int a, int r, int g, int b)
    {
        Atomic.Add(ref h[a * NumBuckets + (int)((p >> 24) & 0xff)], 1);
        Atomic.Add(ref h[r * NumBuckets + (int)((p >> 16) & 0xff)], 1);
        Atomic.Add(ref h[g * NumBuckets + (int)((p >> 8) & 0xff)], 1);
        Atomic.Add(ref h[b * NumBuckets + (int)((p >> 0) & 0xff)], 1);
    }

    private static void AddSingleSubGreen(ArrayView<int> h, uint p, int r, int b)
    {
        int green = (int)p >> 8;   // the upper bits are masked away later
        Atomic.Add(ref h[r * NumBuckets + ((((int)p >> 16) - green) & 0xff)], 1);
        Atomic.Add(ref h[b * NumBuckets + ((((int)p >> 0) - green) & 0xff)], 1);
    }

    /// <summary>AnalyzeEntropy's histograms, one thread a pixel (histo: HistoInts ints, zeroed before).</summary>
    public static void HistoKernel(Index1D p, ArrayView<int> argb, int width, int height, int stride, ArrayView<int> histo)
    {
        int y = p / width, x = p - y * width;
        int at = y * stride + x;
        uint pix = (uint)argb[at];
        // pix_prev: the pixel before in raster order (argb[0] for the first)
        uint pixPrev = p == 0 ? (uint)argb[0] : (x == 0 ? (uint)argb[(y - 1) * stride + width - 1] : (uint)argb[at - 1]);
        uint pixDiff = SubPixels(pix, pixPrev);
        if ((pixDiff == 0) || (y > 0 && pix == (uint)argb[at - stride])) return;
        AddSingle(histo, pix, HAlpha, HRed, HGreen, HBlue);
        AddSingle(histo, pixDiff, HAlphaPred, HRedPred, HGreenPred, HBluePred);
        AddSingleSubGreen(histo, pix, HRedSubGreen, HBlueSubGreen);
        AddSingleSubGreen(histo, pixDiff, HRedPredSubGreen, HBluePredSubGreen);
        Atomic.Add(ref histo[HPalette * NumBuckets + HashPix(pix)], 1);
    }

    /// <summary>
    /// AnalyzeEntropy's choice (one thread): min_entropy_ix and red_and_blue_always_zero into result. A palette of at most 16
    /// colors is chosen outright (usePalette and paletteSize from the caller).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D _, ArrayView<long> tables, ArrayView<int> histo, ArrayView<int> pal, ArrayView<int> job,
        ArrayView<int> result)
    {
        // the palette's use and size from GetColorPalette's count; the transform bits from the job record
        int width = job[Vp8lJob.W], height = job[Vp8lJob.H], transformBits = job[Vp8lJob.Bits];
        int count = pal[Vp8lPaletteGpu.PCount];
        int usePalette = count <= Vp8lPaletteGpu.MaxPaletteSize ? 1 : 0;
        int paletteSize = usePalette != 0 ? count : 0;
        if (usePalette != 0 && paletteSize <= 16)
        {
            // in the case of small palettes, we pick it all the time when it is in the set of possible modes
            result[0] = Palette;
            result[1] = 1;
            return;
        }
        int lastModeToAnalyze = usePalette != 0 ? Palette : SpatialSubGreen;
        // the pixels counted once more in each spatial histogram's zero bucket
        histo[HRedPredSubGreen * NumBuckets]++;
        histo[HBluePredSubGreen * NumBuckets]++;
        histo[HRedPred * NumBuckets]++;
        histo[HGreenPred * NumBuckets]++;
        histo[HBluePred * NumBuckets]++;
        histo[HAlphaPred * NumBuckets]++;
        // the 13 entropies in one loop (one BitsEntropy call site), each added to the modes that use it
        ulong direct = 0, spatial = 0, subGreen = 0, spatialSubGreen = 0, palette = 0;
        for (int k = 0; k < HTotal; k++)
        {
            ulong e = E(tables, histo, k);
            bool inDirect = (k == HAlpha) | (k == HRed) | (k == HGreen) | (k == HBlue);
            bool inSpatial = (k == HAlphaPred) | (k == HRedPred) | (k == HGreenPred) | (k == HBluePred);
            bool inSubGreen = (k == HAlpha) | (k == HRedSubGreen) | (k == HGreen) | (k == HBlueSubGreen);
            bool inSpatialSubGreen = (k == HAlphaPred) | (k == HRedPredSubGreen) | (k == HGreenPred) | (k == HBluePredSubGreen);
            if (inDirect) direct += e;
            if (inSpatial) spatial += e;
            if (inSubGreen) subGreen += e;
            if (inSpatialSubGreen) spatialSubGreen += e;
            if (k == HPalette) palette += e;
        }
        ulong tiles = (ulong)Vp8lStoreGpu.SubSampleSize(width, transformBits) * (ulong)Vp8lStoreGpu.SubSampleSize(height, transformBits);
        spatial += tiles * Vp8lEntropyGpu.FastLog2Small(tables, 14);
        spatialSubGreen += tiles * Vp8lEntropyGpu.FastLog2Small(tables, 24);
        palette += ((ulong)paletteSize * 8UL) << Vp8lEntropyGpu.Log2PrecisionBits;
        // find the minimum entropy (the first minimum)
        int minIx = Direct;
        ulong minE = direct;
        for (int k = Direct + 1; k <= lastModeToAnalyze; ++k)
        {
            ulong ek = k == Spatial ? spatial : k == SubGreen ? subGreen : k == SpatialSubGreen ? spatialSubGreen : palette;
            if (minE > ek)
            {
                minE = ek;
                minIx = k;
            }
        }
        // red_and_blue_always_zero over the chosen mode's red / blue histograms (kHistoPairs)
        int redH = minIx == Spatial ? HRedPred : minIx == SubGreen ? HRedSubGreen : minIx == SpatialSubGreen ? HRedPredSubGreen : HRed;
        int blueH = minIx == Spatial ? HBluePred : minIx == SubGreen ? HBlueSubGreen : minIx == SpatialSubGreen ? HBluePredSubGreen : HBlue;
        int zero = 1;
        for (int i = 1; i < NumBuckets; ++i)
        {
            if ((histo[redH * NumBuckets + i] | histo[blueH * NumBuckets + i]) != 0)
            {
                zero = 0;
                break;
            }
        }
        result[0] = minIx;
        result[1] = zero;
    }

    private static ulong E(ArrayView<long> tables, ArrayView<int> histo, int k) =>
        Vp8lEntropyGpu.BitsEntropy(tables, histo, k * NumBuckets, NumBuckets);

    /// <summary>VP8LSubtractGreenFromBlueAndRed_C, one thread a pixel.</summary>
    public static void SubtractGreenKernel(Index1D i, ArrayView<int> argb, ArrayView<int> gate, int gateAt)
    {
        if (gate[gateAt] == 0) return;   // the crunch config does not use this step
        uint argbV = (uint)argb[i];
        uint green = (argbV >> 8) & 0xff;
        uint r = ((argbV >> 16) - green) & 0xff, b = (argbV - green) & 0xff;
        argb[i] = (int)((argbV & 0xff00ff00u) | (r << 16) | b);
    }

    /// <summary>
    /// VP8LOptimizeSampling (one thread): the coarsest bits (up to maxBits) at which the image at bits is uniform in blocks,
    /// the image compacted in place to it; the chosen bits into outBits[0].
    /// </summary>
    public static void OptimizeSamplingKernel(Index1D _, ArrayView<int> image, ArrayView<int> job, int maxBits, ArrayView<int> outBits) =>
        outBits[0] = OptimizeSampling(image, job[Vp8lJob.W], job[Vp8lJob.H], job[Vp8lJob.Bits], maxBits);

    /// <summary>VP8LOptimizeSampling as a device function: returns the chosen bits.</summary>
    public static int OptimizeSampling(ArrayView<int> image, int fullWidth, int fullHeight, int bits, int maxBits)
    {
        int width = Vp8lStoreGpu.SubSampleSize(fullWidth, bits);
        int height = Vp8lStoreGpu.SubSampleSize(fullHeight, bits);
        int bestBits = bits;
        // check rows first: whether a row is a copy of the one above at the coarser sampling
        while (bestBits < maxBits)
        {
            int newSquareSize = 1 << (bestBits + 1 - bits);
            bool isGood = true;
            int squareSize = 1 << (bestBits - bits);
            for (int y = 0; y + squareSize < height && isGood; y += newSquareSize)
            {
                for (int x = 0; x < width; x++)
                {
                    if (image[y * width + x] != image[(y + squareSize) * width + x])
                    {
                        isGood = false;
                        break;
                    }
                }
            }
            if (isGood) ++bestBits;
            else break;
        }
        if (bestBits == bits) return bits;
        // then the columns, from the coarsest down
        while (bestBits > bits)
        {
            bool isGood = true;
            int squareSize = 1 << (bestBits - bits);
            for (int y = 0; isGood && y < height; ++y)
            {
                for (int x = 0; isGood && x < width; x += squareSize)
                {
                    int lim = x + squareSize < width ? x + squareSize : width;
                    for (int i = x + 1; i < lim; ++i)
                    {
                        if (image[y * width + i] != image[y * width + x])
                        {
                            isGood = false;
                            break;
                        }
                    }
                }
            }
            if (isGood) break;
            --bestBits;
        }
        if (bestBits == bits) return bits;
        // subsample the image in place
        int oldWidth = width;
        int sq = 1 << (bestBits - bits);
        width = Vp8lStoreGpu.SubSampleSize(fullWidth, bestBits);
        height = Vp8lStoreGpu.SubSampleSize(fullHeight, bestBits);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) image[y * width + x] = image[sq * (y * oldWidth + x)];
        return bestBits;
    }

    // ------------------------------------------------------------------ bit sizes (host and device)

    /// <summary>ClampBits.</summary>
    public static int ClampBits(int width, int height, int bits, int minBits, int maxBits, int imageSizeMax)
    {
        bits = (bits < minBits) ? minBits : (bits > maxBits) ? maxBits : bits;
        int imageSize = Vp8lStoreGpu.SubSampleSize(width, bits) * Vp8lStoreGpu.SubSampleSize(height, bits);
        while (bits < maxBits && imageSize > imageSizeMax)
        {
            ++bits;
            imageSize = Vp8lStoreGpu.SubSampleSize(width, bits) * Vp8lStoreGpu.SubSampleSize(height, bits);
        }
        // in case the bits reduce the image too much, choose the smallest value setting the histogram image size to 1
        while (bits > minBits && imageSize == 1)
        {
            imageSize = Vp8lStoreGpu.SubSampleSize(width, bits - 1) * Vp8lStoreGpu.SubSampleSize(height, bits - 1);
            if (imageSize != 1) break;
            --bits;
        }
        return bits;
    }

    /// <summary>GetHistoBits.</summary>
    public static int HistoBits(int method, bool usePalette, int width, int height) =>
        ClampBits(width, height, (usePalette ? 9 : 7) - method, 2, 9, 2600);

    /// <summary>GetTransformBits.</summary>
    public static int TransformBits(int method, int histoBits)
    {
        int maxTransformBits = (method < 4) ? 6 : (method > 4) ? 4 : 5;
        return (histoBits > maxTransformBits) ? maxTransformBits : histoBits;
    }
}

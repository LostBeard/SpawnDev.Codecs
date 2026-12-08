// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L cross-color transform on the accelerator (BSD, see NOTICE.md: src/enc/predictor_enc.c
// VP8LColorSpaceTransform, GetBestColorTransformForTile, GetBestGreenToRed, GetBestGreenRedToBlue,
// GetPredictionCostCrossColorRed / Blue, PredictionCostCrossColor, PredictionCostBias; src/dsp/lossless_enc.c
// VP8LTransformColor_C, VP8LCollectColorRedTransforms_C, VP8LCollectColorBlueTransforms_C), statement for statement as the
// CPU reference has it.
//
// Serial over tiles in raster order (a tile's costs read the red / blue histograms accumulated over the tiles before it,
// and prev_x carries over from tile to tile, rows included): one thread, a bounded number of tiles per launch, the state
// on the device. The modes image is VP8LOptimizeSampling'd after (Vp8lAnalyzeGpu.OptimizeSamplingKernel).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's cross-color transform as accelerator kernels.</summary>
public static class Vp8lCrossColorGpu
{
    /// <summary>The state buffer (ints, zeroed before the first launch): next tile, prev_x, the red / blue accumulated histograms, a tile histogram.</summary>
    public const int StateInts = 8 + 3 * 256;
    private const int STile = 0, SPrevX = 1, SRed = 8, SBlue = 8 + 256, SHisto = 8 + 512;

    private static int S8(int v) => ((v & 0xff) ^ 0x80) - 0x80;
    private static int ColorTransformDelta(int colorPred, int color) => (S8(colorPred) * S8(color)) >> 5;

    private static int TransformColorRed(int greenToRed, uint argb)
    {
        int green = (int)(argb >> 8);
        int newRed = (int)(argb >> 16);
        newRed -= ColorTransformDelta(greenToRed, green);
        return newRed & 0xff;
    }

    private static int TransformColorBlue(int greenToBlue, int redToBlue, uint argb)
    {
        int green = (int)(argb >> 8);
        int red = (int)(argb >> 16);
        int newBlue = (int)(argb & 0xff);
        newBlue -= ColorTransformDelta(greenToBlue, green);
        newBlue -= ColorTransformDelta(redToBlue, red);
        return newBlue & 0xff;
    }

    private static long PredictionCostBias(ArrayView<int> st, int counts, ulong weight0, ulong expVal)
    {
        const int significantSymbols = 256 >> 4;
        const ulong expDecayFactor = 6;
        ulong bits = (weight0 * (uint)st[counts]) << Vp8lEntropyGpu.Log2PrecisionBits;
        expVal <<= Vp8lEntropyGpu.Log2PrecisionBits;
        for (int i = 1; i < significantSymbols; ++i)
        {
            bits += (ulong)Vp8lEntropyGpu.DivRound((long)(expVal * ((uint)st[counts + i] + (uint)st[counts + 256 - i])), 100);
            expVal = (ulong)Vp8lEntropyGpu.DivRound((long)(expDecayFactor * expVal), 10);
        }
        return -Vp8lEntropyGpu.DivRound((long)bits, 10);
    }

    /// <summary>CombinedShannonEntropy_C (X = the tile histogram, Y = the accumulated one).</summary>
    private static ulong CombinedShannonEntropy(ArrayView<long> tables, ArrayView<int> st, int xa, int ya)
    {
        ulong retval = 0;
        uint sumX = 0, sumXY = 0;
        for (int i = 0; i < 256; ++i)
        {
            uint x = (uint)st[xa + i];
            if (x != 0)
            {
                uint xy = x + (uint)st[ya + i];
                sumX += x;
                retval += Vp8lEntropyGpu.FastSLog2(tables, x);
                sumXY += xy;
                retval += Vp8lEntropyGpu.FastSLog2(tables, xy);
            }
            else if (st[ya + i] != 0)
            {
                sumXY += (uint)st[ya + i];
                retval += Vp8lEntropyGpu.FastSLog2(tables, (uint)st[ya + i]);
            }
        }
        return Vp8lEntropyGpu.FastSLog2(tables, sumX) + Vp8lEntropyGpu.FastSLog2(tables, sumXY) - retval;
    }

    /// <summary>
    /// GetPredictionCostCrossColorRed (blue = false: greenToX = green_to_red) / Blue: the tile's transformed histogram, its
    /// PredictionCostCrossColor against the accumulated histogram and the prev_x / prev_y / zero bonuses.
    /// </summary>
    private static long CrossColorCost(ArrayView<long> tables, ArrayView<int> argb, ArrayView<int> st, int off, int stride,
        int tileWidth, int tileHeight, uint prevX, uint prevY, bool blue, int greenToX, int redToBlue)
    {
        for (int i = 0; i < 256; i++) st[SHisto + i] = 0;
        for (int y = 0; y < tileHeight; y++)
            for (int x = 0; x < tileWidth; ++x)
            {
                uint p = (uint)argb[off + y * stride + x];
                ++st[SHisto + (blue ? TransformColorBlue(greenToX, redToBlue, p) : TransformColorRed(greenToX, p))];
            }
        // PredictionCostCrossColor
        const ulong kExpValue = 240;
        long curDiff = (long)CombinedShannonEntropy(tables, st, SHisto, blue ? SBlue : SRed) + PredictionCostBias(st, SHisto, 3, kExpValue);
        const long bonus = 3L << Vp8lEntropyGpu.Log2PrecisionBits;
        if (!blue)
        {
            if ((greenToX & 0xff) == (int)(prevX & 0xff)) curDiff -= bonus;
            if ((greenToX & 0xff) == (int)(prevY & 0xff)) curDiff -= bonus;
            if (greenToX == 0) curDiff -= bonus;
            return curDiff;
        }
        if ((greenToX & 0xff) == (int)((prevX >> 8) & 0xff)) curDiff -= bonus;
        if ((greenToX & 0xff) == (int)((prevY >> 8) & 0xff)) curDiff -= bonus;
        if ((redToBlue & 0xff) == (int)((prevX >> 16) & 0xff)) curDiff -= bonus;
        if ((redToBlue & 0xff) == (int)((prevY >> 16) & 0xff)) curDiff -= bonus;
        if (greenToX == 0) curDiff -= bonus;
        if (redToBlue == 0) curDiff -= bonus;
        return curDiff;
    }

    // kOffset (green, red) per axis and kDeltaLut
    private static int OffsetG(int axis) => axis < 2 ? 0 : (axis == 2 || axis == 4 || axis == 5) ? -1 : 1;
    private static int OffsetR(int axis) => (axis == 0 || axis == 2 || axis == 4 || axis == 6) ? (axis == 2 ? 0 : -1) : (axis == 3 ? 0 : 1);
    private static int DeltaLut(int iter) => iter < 2 ? 16 : iter == 2 ? 8 : iter == 3 ? 4 : 2;

    /// <summary>
    /// VP8LColorSpaceTransform over tiles [st[STile], + maxTiles) in raster order (one thread): each tile's multipliers into
    /// image, the tile transformed in place in argb, its pixels added to the accumulated histograms.
    /// </summary>
    public static void TransformKernel(Index1D _, ArrayView<long> tables, ArrayView<int> argb, ArrayView<int> image, ArrayView<int> st,
        int width, int height, int bits, int quality, int maxTiles)
    {
        int maxTileSize = 1 << bits;
        int tileXsize = Vp8lStoreGpu.SubSampleSize(width, bits);
        int tileYsize = Vp8lStoreGpu.SubSampleSize(height, bits);
        int tile = st[STile];
        uint prevX = (uint)st[SPrevX];
        int stop = tile + maxTiles;
        for (; tile < tileXsize * tileYsize && tile < stop; tile++)
        {
            int tileY = tile / tileXsize, tileX = tile - tileY * tileXsize;
            int tileXOffset = tileX * maxTileSize;
            int tileYOffset = tileY * maxTileSize;
            int allXMax = tileXOffset + maxTileSize < width ? tileXOffset + maxTileSize : width;
            int allYMax = tileYOffset + maxTileSize < height ? tileYOffset + maxTileSize : height;
            int offset = tileY * tileXsize + tileX;
            // prev_y: the tile above's multipliers (kept from the previous row's tile otherwise, i.e. zero on row 0)
            uint prevY = tileY != 0 ? (uint)image[offset - tileXsize] & 0xffffffu : 0u;
            int tileWidth = allXMax - tileXOffset, tileHeight = allYMax - tileYOffset;
            int tileArgb = tileYOffset * width + tileXOffset;

            // GetBestGreenToRed then GetBestGreenRedToBlue as one walk over the candidates in libwebp's order (one cost
            // call site: a shader inlines every call): c = -1 is a phase's (0, 0) start, whose cost is the first best
            int kMaxIters = 4 + ((7 * quality) >> 8);
            int iters = (quality < 25) ? 1 : (quality > 50) ? 7 : 4;
            int greenToRedBest = 0, greenToBlueBest = 0, redToBlueBest = 0;
            long bestDiff = 0;
            bool blue = false;
            int c = -1, iter = 0, axis = 0;
            while (true)
            {
                int gx = 0, rb = 0;
                if (!blue)
                {
                    if (c >= 0)
                    {
                        int delta = 32 >> (c >> 1);
                        gx = ((c & 1) == 0 ? -delta : delta) + greenToRedBest;
                    }
                }
                else if (c >= 0)
                {
                    int delta = DeltaLut(iter);
                    gx = OffsetG(axis) * delta + greenToBlueBest;
                    rb = OffsetR(axis) * delta + redToBlueBest;
                }
                long curDiff = CrossColorCost(tables, argb, st, tileArgb, width, tileWidth, tileHeight, prevX, prevY, blue, gx, rb);
                if (c < 0 || curDiff < bestDiff)
                {
                    bestDiff = curDiff;
                    if (!blue) greenToRedBest = gx;
                    else
                    {
                        greenToBlueBest = gx;
                        redToBlueBest = rb;
                    }
                }
                if (!blue)
                {
                    if (++c >= 2 * kMaxIters)
                    {
                        blue = true;
                        c = -1;
                    }
                    continue;
                }
                if (c < 0)
                {
                    c = 0;
                    continue;
                }
                bool axisBreak = quality < 25 && iter == 4;
                if (axisBreak || ++axis == 8)
                {
                    if (DeltaLut(iter) == 2 && greenToBlueBest == 0 && redToBlueBest == 0) break;
                    axis = 0;
                    if (++iter >= iters) break;
                }
            }
            int g2r = greenToRedBest & 0xff, g2b = greenToBlueBest & 0xff, r2b = redToBlueBest & 0xff;
            prevX = (uint)(g2r | (g2b << 8) | (r2b << 16));
            image[offset] = unchecked((int)(0xff000000u | prevX));

            // CopyTileWithColorTransform (VP8LTransformColor_C)
            for (int y = 0; y < tileHeight; y++)
                for (int x = 0; x < tileWidth; x++)
                {
                    int at = tileArgb + y * width + x;
                    uint p = (uint)argb[at];
                    int green = (int)(p >> 8), red = (int)(p >> 16);
                    int newRed = red & 0xff;
                    int newBlue = (int)(p & 0xff);
                    newRed -= ColorTransformDelta(g2r, green);
                    newRed &= 0xff;
                    newBlue -= ColorTransformDelta(g2b, green);
                    newBlue -= ColorTransformDelta(r2b, red);
                    newBlue &= 0xff;
                    argb[at] = (int)((p & 0xff00ff00u) | ((uint)newRed << 16) | (uint)newBlue);
                }

            // the accumulated histograms, skipping pixels repeated from the left or from the row above
            for (int y = tileYOffset; y < allYMax; ++y)
            {
                int ix = y * width + tileXOffset;
                int ixEnd = ix + allXMax - tileXOffset;
                for (; ix < ixEnd; ++ix)
                {
                    int pix = argb[ix];
                    if (ix >= 2 && pix == argb[ix - 2] && pix == argb[ix - 1]) continue;
                    if (ix >= width + 2 && argb[ix - 2] == argb[ix - width - 2] && argb[ix - 1] == argb[ix - width - 1] &&
                        pix == argb[ix - width])
                    {
                        continue;
                    }
                    ++st[SRed + (int)(((uint)pix >> 16) & 0xff)];
                    ++st[SBlue + (int)((uint)pix & 0xff)];
                }
            }
        }
        st[STile] = tile;
        st[SPrevX] = (int)prevX;
    }
}

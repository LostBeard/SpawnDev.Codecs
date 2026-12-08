// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0, BSD licence, see NOTICE.md:
// src/enc/predictor_enc.c: PredictionCostBias, PredictionCostSpatialHistogram, PredictBatch, the near-lossless helpers
// (MaxDiffBetweenPixels, MaxDiffAroundPixel, AddGreenToBlueAndRed, MaxDiffsForRow, NearLosslessComponent,
// NearLosslessDiff, NearLossless), GetResidual (exact and non-exact paths: the non-exact one predicts pixel by pixel,
// quantizes residuals when max_quantization > 1 and clears the RGB of transparent pixels, updating the source rows),
// GetBestPredictorForTile, ComputeResidualsForTile, CopyImageWithPrediction, VP8LOptimizeSampling,
// GetBestPredictorsAndSubSampling (zigzag super-tile traversal), VP8LResidualImage, and the cross-color transform
// (GetBestGreenToRed, GetBestGreenRedToBlue, VP8LColorSpaceTransform). WEBP_NEAR_LOSSLESS == 1 (libwebp's default).

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

internal static class Vp8lPredictor
{
    private const int HISTO_SIZE = 4 * 256;
    private const long kSpatialPredictorBias = 15L << Vp8lDsp.LOG_2_PRECISION_BITS;
    private const int kPredLowEffort = 11;
    private const uint kMaskAlpha = 0xff000000u;
    private const int kNumPredModes = 14;

    private static int GetMin(int a, int b) => (a > b) ? b : a;
    private static int GetMax(int a, int b) => (a < b) ? b : a;

    /// <summary>PredictionCostBias.</summary>
    private static long PredictionCostBias(uint[] counts, int off, ulong weight0, ulong expVal)
    {
        const int significantSymbols = 256 >> 4;
        const ulong expDecayFactor = 6;
        ulong bits = (weight0 * counts[off]) << Vp8lDsp.LOG_2_PRECISION_BITS;
        expVal <<= Vp8lDsp.LOG_2_PRECISION_BITS;
        for (int i = 1; i < significantSymbols; ++i)
        {
            bits += (ulong)Vp8lDsp.DivRound((long)(expVal * (counts[off + i] + counts[off + 256 - i])), 100);
            expVal = (ulong)Vp8lDsp.DivRound((long)(expDecayFactor * expVal), 10);
        }
        return -Vp8lDsp.DivRound((long)bits, 10);
    }

    /// <summary>PredictionCostSpatialHistogram.</summary>
    private static long PredictionCostSpatialHistogram(uint[] accumulated, int accOff, uint[] tile, int tileOff, int mode,
                                                       int leftMode, int aboveMode)
    {
        long retval = 0;
        for (int i = 0; i < 4; ++i)
        {
            const ulong kExpValue = 94;
            retval += PredictionCostBias(tile, tileOff + i * 256, 1, kExpValue);
            retval += (long)Vp8lDsp.CombinedShannonEntropy(tile, tileOff + i * 256, accumulated, accOff + i * 256);
        }
        if (mode == leftMode) retval -= kSpatialPredictorBias;
        if (mode == aboveMode) retval -= kSpatialPredictorBias;
        return retval;
    }

    /// <summary>UpdateHisto.</summary>
    private static void UpdateHisto(uint[] histoArgb, int off, uint argb)
    {
        ++histoArgb[off + 0 * 256 + (int)(argb >> 24)];
        ++histoArgb[off + 1 * 256 + (int)((argb >> 16) & 0xff)];
        ++histoArgb[off + 2 * 256 + (int)((argb >> 8) & 0xff)];
        ++histoArgb[off + 3 * 256 + (int)(argb & 0xff)];
    }

    /// <summary>PredictBatch. current = buf[cur..], upper = buf[up..], out = outArr[outOff..].</summary>
    private static void PredictBatch(int mode, int xStart, int y, int numPixels, uint[] buf, int cur, int up,
                                     uint[] outArr, int outOff)
    {
        if (xStart == 0)
        {
            if (y == 0) Vp8lDsp.PredictorSub(0, buf, cur, null, 0, 1, outArr, outOff);
            else Vp8lDsp.PredictorSub(2, buf, cur, buf, up, 1, outArr, outOff);
            ++xStart;
            ++outOff;
            --numPixels;
        }
        if (y == 0) Vp8lDsp.PredictorSub(1, buf, cur + xStart, null, 0, numPixels, outArr, outOff);
        else Vp8lDsp.PredictorSub(mode, buf, cur + xStart, buf, up + xStart, numPixels, outArr, outOff);
    }

    // ------------------------------------------------------------------ near-lossless (WEBP_NEAR_LOSSLESS == 1)

    /// <summary>MaxDiffBetweenPixels.</summary>
    private static int MaxDiffBetweenPixels(uint p1, uint p2)
    {
        int diffA = Math.Abs((int)(p1 >> 24) - (int)(p2 >> 24));
        int diffR = Math.Abs((int)((p1 >> 16) & 0xff) - (int)((p2 >> 16) & 0xff));
        int diffG = Math.Abs((int)((p1 >> 8) & 0xff) - (int)((p2 >> 8) & 0xff));
        int diffB = Math.Abs((int)(p1 & 0xff) - (int)(p2 & 0xff));
        return GetMax(GetMax(diffA, diffR), GetMax(diffG, diffB));
    }

    /// <summary>MaxDiffAroundPixel.</summary>
    private static int MaxDiffAroundPixel(uint current, uint up, uint down, uint left, uint right)
    {
        int diffUp = MaxDiffBetweenPixels(current, up);
        int diffDown = MaxDiffBetweenPixels(current, down);
        int diffLeft = MaxDiffBetweenPixels(current, left);
        int diffRight = MaxDiffBetweenPixels(current, right);
        return GetMax(GetMax(diffUp, diffDown), GetMax(diffLeft, diffRight));
    }

    /// <summary>AddGreenToBlueAndRed.</summary>
    private static uint AddGreenToBlueAndRed(uint argb)
    {
        uint green = (argb >> 8) & 0xff;
        uint redBlue = argb & 0x00ff00ffu;
        redBlue += (green << 16) | green;
        redBlue &= 0x00ff00ffu;
        return (argb & 0xff00ff00u) | redBlue;
    }

    /// <summary>MaxDiffsForRow: argb = argbArr[a..] (rows above / below at -stride / +stride), max_diffs = maxDiffs[m..].</summary>
    private static void MaxDiffsForRow(int width, int stride, uint[] argbArr, int a, byte[] maxDiffs, int m,
                                       bool usedSubtractGreen)
    {
        uint current, up, down, left, right;
        if (width <= 2) return;
        current = argbArr[a + 0];
        right = argbArr[a + 1];
        if (usedSubtractGreen)
        {
            current = AddGreenToBlueAndRed(current);
            right = AddGreenToBlueAndRed(right);
        }
        for (int x = 1; x < width - 1; ++x)
        {
            up = argbArr[a - stride + x];
            down = argbArr[a + stride + x];
            left = current;
            current = right;
            right = argbArr[a + x + 1];
            if (usedSubtractGreen)
            {
                up = AddGreenToBlueAndRed(up);
                down = AddGreenToBlueAndRed(down);
                right = AddGreenToBlueAndRed(right);
            }
            maxDiffs[m + x] = (byte)MaxDiffAroundPixel(current, up, down, left, right);
        }
    }

    /// <summary>NearLosslessComponent.</summary>
    private static byte NearLosslessComponent(byte value, byte predict, byte boundary, int quantization)
    {
        int residual = (value - predict) & 0xff;
        int boundaryResidual = (boundary - predict) & 0xff;
        int lower = residual & ~(quantization - 1);
        int upper = lower + quantization;
        int bias = (((boundary - value) & 0xff) < boundaryResidual) ? 1 : 0;
        if (residual - lower < upper - residual + bias)
        {
            if (residual > boundaryResidual && lower <= boundaryResidual) return (byte)(lower + (quantization >> 1));
            return (byte)lower;
        }
        else
        {
            if (residual <= boundaryResidual && upper > boundaryResidual) return (byte)(lower + (quantization >> 1));
            return (byte)(upper & 0xff);
        }
    }

    /// <summary>NearLosslessDiff.</summary>
    private static byte NearLosslessDiff(byte a, byte b) => (byte)((a - b) & 0xff);

    /// <summary>NearLossless (predictor_enc.c).</summary>
    private static uint NearLossless(uint value, uint predict, int maxQuantization, int maxDiff, bool usedSubtractGreen)
    {
        int quantization;
        byte newGreen = 0;
        byte greenDiff = 0;
        byte a, r, g, b;
        if (maxDiff <= 2) return Vp8lDsp.SubPixels(value, predict);
        quantization = maxQuantization;
        while (quantization >= maxDiff) quantization >>= 1;
        if ((value >> 24) == 0 || (value >> 24) == 0xff)
        {
            a = NearLosslessDiff((byte)((value >> 24) & 0xff), (byte)((predict >> 24) & 0xff));
        }
        else
        {
            a = NearLosslessComponent((byte)(value >> 24), (byte)(predict >> 24), 0xff, quantization);
        }
        g = NearLosslessComponent((byte)((value >> 8) & 0xff), (byte)((predict >> 8) & 0xff), 0xff, quantization);
        if (usedSubtractGreen)
        {
            newGreen = (byte)(((predict >> 8) + g) & 0xff);
            greenDiff = NearLosslessDiff(newGreen, (byte)((value >> 8) & 0xff));
        }
        r = NearLosslessComponent(NearLosslessDiff((byte)((value >> 16) & 0xff), greenDiff), (byte)((predict >> 16) & 0xff),
                                  (byte)(0xff - newGreen), quantization);
        b = NearLosslessComponent(NearLosslessDiff((byte)(value & 0xff), greenDiff), (byte)(predict & 0xff),
                                  (byte)(0xff - newGreen), quantization);
        return ((uint)a << 24) | ((uint)r << 16) | ((uint)g << 8) | b;
    }

    /// <summary>GetResidual. upper_row = buf[upperRow..], current_row = buf[currentRow..], max_diffs = maxDiffs[md..],
    /// out = outArr[outOff..]. Non-exact: updates current_row (and upper_row[width]) like the C.</summary>
    private static void GetResidual(int width, int height, uint[] buf, int upperRow, int currentRow, byte[] maxDiffs, int md,
                                    int mode, int xStart, int xEnd, int y, int maxQuantization, bool exact,
                                    bool usedSubtractGreen, uint[] outArr, int outOff)
    {
        if (exact)
        {
            PredictBatch(mode, xStart, y, xEnd - xStart, buf, currentRow, upperRow, outArr, outOff);
            return;
        }
        for (int x = xStart; x < xEnd; ++x)
        {
            uint predict;
            uint residual;
            if (y == 0)
            {
                predict = (x == 0) ? Vp8lDsp.ARGB_BLACK : buf[currentRow + x - 1]; // Left.
            }
            else if (x == 0)
            {
                predict = buf[upperRow + x]; // Top.
            }
            else
            {
                predict = Vp8lDsp.Predictor(mode, buf, currentRow + x - 1, buf, upperRow + x); // VP8LPredictors[mode]
            }
            if (maxQuantization == 1 || mode == 0 || y == 0 || y == height - 1 || x == 0 || x == width - 1)
            {
                residual = Vp8lDsp.SubPixels(buf[currentRow + x], predict);
            }
            else
            {
                residual = NearLossless(buf[currentRow + x], predict, maxQuantization, maxDiffs[md + x], usedSubtractGreen);
                // Update the source image.
                buf[currentRow + x] = Vp8lDsp.AddPixels(predict, residual);
            }
            if ((buf[currentRow + x] & kMaskAlpha) == 0)
            {
                // If alpha is 0, cleanup RGB: the residual's RGB is 0 and the source pixel becomes the prediction's RGB.
                residual &= kMaskAlpha;
                buf[currentRow + x] = predict & ~kMaskAlpha;
                if (x == 0 && y != 0) buf[upperRow + width] = buf[currentRow + 0];
            }
            outArr[outOff + x - xStart] = residual;
        }
    }

    /// <summary>GetBestPredictorForTile.</summary>
    private static void GetBestPredictorForTile(uint[] allArgb, int subsamplingIndex, int tileX, int tileY, int tilesPerRow,
                                                uint[] allAccumulatedArgb, uint[][] allModes, uint[] allPredHistos)
    {
        int accOff = subsamplingIndex * HISTO_SIZE;
        uint[] modes = allModes[subsamplingIndex];
        int predOff = subsamplingIndex * kNumPredModes;
        int leftMode = (tileX > 0) ? (int)((modes[tileY * tilesPerRow + tileX - 1] >> 8) & 0xff) : 0xff;
        int aboveMode = (tileY > 0) ? (int)((modes[(tileY - 1) * tilesPerRow + tileX] >> 8) & 0xff) : 0xff;
        long bestDiff = Vp8lDsp.WEBP_INT64_MAX;
        uint bestMode = 0;
        int bestHisto = 0; // GetHistoArgbConst(all_argb, 0, best_mode)
        for (int mode = 0; mode < kNumPredModes; ++mode)
        {
            int histoArgb = subsamplingIndex * kNumPredModes * HISTO_SIZE + mode * HISTO_SIZE;
            long curDiff = PredictionCostSpatialHistogram(allAccumulatedArgb, accOff, allArgb, histoArgb, mode, leftMode,
                                                          aboveMode);
            if (curDiff < bestDiff)
            {
                bestHisto = histoArgb;
                bestDiff = curDiff;
                bestMode = (uint)mode;
            }
        }
        for (int i = 0; i < HISTO_SIZE; ++i) allAccumulatedArgb[accOff + i] += allArgb[bestHisto + i];
        modes[tileY * tilesPerRow + tileX] = Vp8lDsp.ARGB_BLACK | (bestMode << 8);
        ++allPredHistos[predOff + (int)bestMode];
    }

    /// <summary>ComputeResidualsForTile. scratch = argb_scratch's two rows (width + 1 each), maxDiffs = its byte area.</summary>
    private static void ComputeResidualsForTile(int width, int height, int tileX, int tileY, int minBits, uint updateUpToIndex,
                                                uint[] allArgb, uint[] scratch, byte[] maxDiffs, uint[] argb,
                                                int maxQuantization, bool exact, bool usedSubtractGreen)
    {
        int startX = tileX << minBits;
        int startY = tileY << minBits;
        int tileSize = 1 << minBits;
        int maxY = GetMin(tileSize, height - startY);
        int maxX = GetMin(tileSize, width - startX);
        int haveLeft = (startX > 0) ? 1 : 0;
        int contextStartX = startX - haveLeft;
        int contextWidth = maxX + haveLeft + ((maxX < width - startX) ? 1 : 0);
        int upperRow = 0;
        int currentRow = width + 1;
        uint[] residuals = new uint[1 << Vp8lDsp.MAX_TRANSFORM_BITS];
        for (int mode = 0; mode < kNumPredModes; ++mode)
        {
            int histoArgb = mode * HISTO_SIZE; // GetHistoArgb(all_argb, 0, mode)
            if (startY > 0)
            {
                Array.Copy(argb, (startY - 1) * width + contextStartX, scratch, currentRow + contextStartX, maxX + haveLeft + 1);
            }
            for (int relativeY = 0; relativeY < maxY; ++relativeY)
            {
                int y = startY + relativeY;
                int tmp = upperRow;
                upperRow = currentRow;
                currentRow = tmp;
                Array.Copy(argb, y * width + contextStartX, scratch, currentRow + contextStartX,
                           maxX + haveLeft + ((y + 1 < height) ? 1 : 0));
                if (maxQuantization > 1 && y >= 1 && y + 1 < height)
                {
                    MaxDiffsForRow(contextWidth, width, argb, y * width + contextStartX, maxDiffs, contextStartX,
                                   usedSubtractGreen);
                }
                GetResidual(width, height, scratch, upperRow, currentRow, maxDiffs, 0, mode, startX, startX + maxX, y,
                            maxQuantization, exact, usedSubtractGreen, residuals, 0);
                for (int relativeX = 0; relativeX < maxX; ++relativeX) UpdateHisto(allArgb, histoArgb, residuals[relativeX]);
                if (updateUpToIndex > 0)
                {
                    for (uint subsamplingIndex = 1; subsamplingIndex <= updateUpToIndex; ++subsamplingIndex)
                    {
                        int superHisto = (int)((subsamplingIndex * kNumPredModes + mode) * HISTO_SIZE);
                        for (int relativeX = 0; relativeX < maxX; ++relativeX)
                        {
                            UpdateHisto(allArgb, superHisto, residuals[relativeX]);
                        }
                    }
                }
            }
        }
    }

    /// <summary>CopyImageWithPrediction. maxDiffs holds current_max_diffs (offset 0) and lower_max_diffs (offset width).</summary>
    private static void CopyImageWithPrediction(int width, int height, int bits, uint[] modes, uint[] scratch, byte[] maxDiffs,
                                                uint[] argb, bool lowEffort, int maxQuantization, bool exact,
                                                bool usedSubtractGreen)
    {
        int tilesPerRow = Vp8lDsp.SubSampleSize(width, bits);
        int upperRow = 0;
        int currentRow = width + 1;
        int currentMaxDiffs = 0;
        int lowerMaxDiffs = width;
        for (int y = 0; y < height; ++y)
        {
            int tmp32 = upperRow;
            upperRow = currentRow;
            currentRow = tmp32;
            Array.Copy(argb, y * width, scratch, currentRow, width + ((y + 1 < height) ? 1 : 0));
            if (lowEffort)
            {
                PredictBatch(kPredLowEffort, 0, y, width, scratch, currentRow, upperRow, argb, y * width);
            }
            else
            {
                if (maxQuantization > 1)
                {
                    // max_diffs of the lower row now: it needs argb's current row before it becomes residuals.
                    int tmp8 = currentMaxDiffs;
                    currentMaxDiffs = lowerMaxDiffs;
                    lowerMaxDiffs = tmp8;
                    if (y + 2 < height)
                    {
                        MaxDiffsForRow(width, width, argb, (y + 1) * width, maxDiffs, lowerMaxDiffs, usedSubtractGreen);
                    }
                }
                for (int x = 0; x < width;)
                {
                    int mode = (int)((modes[(y >> bits) * tilesPerRow + (x >> bits)] >> 8) & 0xff);
                    int xEnd = x + (1 << bits);
                    if (xEnd > width) xEnd = width;
                    GetResidual(width, height, scratch, upperRow, currentRow, maxDiffs, currentMaxDiffs, mode, x, xEnd, y,
                                maxQuantization, exact, usedSubtractGreen, argb, y * width + x);
                    x = xEnd;
                }
            }
        }
    }

    /// <summary>VP8LOptimizeSampling.</summary>
    public static void OptimizeSampling(uint[] image, int fullWidth, int fullHeight, int bits, int maxBits, out int bestBitsOut)
    {
        int width = Vp8lDsp.SubSampleSize(fullWidth, bits);
        int height = Vp8lDsp.SubSampleSize(fullHeight, bits);
        int oldWidth, x, y, squareSize;
        int bestBits = bits;
        bestBitsOut = bits;
        while (bestBits < maxBits)
        {
            int newSquareSize = 1 << (bestBits + 1 - bits);
            bool isGood = true;
            squareSize = 1 << (bestBits - bits);
            for (y = 0; y + squareSize < height; y += newSquareSize)
            {
                if (!image.AsSpan(y * width, width).SequenceEqual(image.AsSpan((y + squareSize) * width, width)))
                {
                    isGood = false;
                    break;
                }
            }
            if (isGood) ++bestBits;
            else break;
        }
        if (bestBits == bits) return;

        while (bestBits > bits)
        {
            bool isGood = true;
            squareSize = 1 << (bestBits - bits);
            for (y = 0; isGood && y < height; ++y)
            {
                for (x = 0; isGood && x < width; x += squareSize)
                {
                    for (int i = x + 1; i < GetMin(x + squareSize, width); ++i)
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
        if (bestBits == bits) return;

        oldWidth = width;
        squareSize = 1 << (bestBits - bits);
        width = Vp8lDsp.SubSampleSize(fullWidth, bestBits);
        height = Vp8lDsp.SubSampleSize(fullHeight, bestBits);
        for (y = 0; y < height; ++y)
        {
            for (x = 0; x < width; ++x) image[y * width + x] = image[squareSize * (y * oldWidth + x)];
        }
        bestBitsOut = bestBits;
    }

    /// <summary>GetBestPredictorsAndSubSampling.</summary>
    private static void GetBestPredictorsAndSubSampling(int width, int height, int minBits, int maxBits, uint[] scratch,
                                                        byte[] maxDiffs, uint[] argb, int maxQuantization, bool exact,
                                                        bool usedSubtractGreen, uint[][] allModes, out int bestBits,
                                                        out uint[] bestMode)
    {
        uint tilesPerRow = (uint)Vp8lDsp.SubSampleSize(width, minBits);
        uint tilesPerCol = (uint)Vp8lDsp.SubSampleSize(height, minBits);
        long bestCost;
        uint subsamplingIndex;
        uint maxSubsamplingIndex = (uint)(maxBits - minBits);
        int numArgb = (int)(maxSubsamplingIndex + 1) * kNumPredModes * HISTO_SIZE;
        int numAccumulatedRgb = (int)(maxSubsamplingIndex + 1) * HISTO_SIZE;
        int numPredictors = (int)(maxSubsamplingIndex + 1) * kNumPredModes;
        uint[] allArgb = new uint[numArgb];
        uint[] allAccumulatedArgb = new uint[numAccumulatedRgb];
        uint[] allPredHistos = new uint[numPredictors];
        int maxTileSize = 1 << (int)maxSubsamplingIndex;
        uint updateUpToIndex = (uint)(GetMax(GetMin(4, maxBits), minBits) - minBits);
        uint localTileX = 0, localTileY = 0;
        uint maxTileX = 0, maxTileY = 0;
        uint tileX = 0, tileY = 0;

        while (tileY < tilesPerCol)
        {
            ComputeResidualsForTile(width, height, (int)tileX, (int)tileY, minBits, updateUpToIndex, allArgb, scratch, maxDiffs,
                                    argb, maxQuantization, exact, usedSubtractGreen);

            subsamplingIndex = 0;
            while (true)
            {
                uint superTileX = tileX >> (int)subsamplingIndex;
                uint superTileY = tileY >> (int)subsamplingIndex;
                uint superTilesPerRow = (uint)Vp8lDsp.SubSampleSize(width, minBits + (int)subsamplingIndex);
                GetBestPredictorForTile(allArgb, (int)subsamplingIndex, (int)superTileX, (int)superTileY, (int)superTilesPerRow,
                                        allAccumulatedArgb, allModes, allPredHistos);
                if (subsamplingIndex == maxSubsamplingIndex) break;

                ++subsamplingIndex;
                if (subsamplingIndex > updateUpToIndex && subsamplingIndex <= maxSubsamplingIndex)
                {
                    int src = (int)(subsamplingIndex - 1) * kNumPredModes * HISTO_SIZE;
                    int dst = (int)subsamplingIndex * kNumPredModes * HISTO_SIZE;
                    for (int i = 0; i < HISTO_SIZE * kNumPredModes; ++i) allArgb[dst + i] += allArgb[src + i];
                }
                if (!((tileX == (tilesPerRow - 1) || (localTileX + 1) % (1u << (int)subsamplingIndex) == 0) &&
                      (tileY == (tilesPerCol - 1) || (localTileY + 1) % (1u << (int)subsamplingIndex) == 0)))
                {
                    --subsamplingIndex;
                    break;
                }
            }
            Array.Clear(allArgb, 0, HISTO_SIZE * kNumPredModes * (int)(subsamplingIndex + 1));

            if (subsamplingIndex == maxSubsamplingIndex)
            {
                if (tileX == (tilesPerRow - 1))
                {
                    maxTileX = 0;
                    ++maxTileY;
                }
                else
                {
                    ++maxTileX;
                }
                localTileX = 0;
                localTileY = 0;
            }
            else
            {
                uint coordX = localTileX >> (int)subsamplingIndex;
                uint coordY = localTileY >> (int)subsamplingIndex;
                if (tileX == (tilesPerRow - 1) && coordX % 2 == 0)
                {
                    ++coordY;
                }
                else
                {
                    if (coordX % 2 == 0)
                    {
                        ++coordX;
                    }
                    else
                    {
                        ++coordY;
                        --coordX;
                    }
                }
                localTileX = coordX << (int)subsamplingIndex;
                localTileY = coordY << (int)subsamplingIndex;
            }
            tileX = maxTileX * (uint)maxTileSize + localTileX;
            tileY = maxTileY * (uint)maxTileSize + localTileY;
        }

        bestCost = Vp8lDsp.WEBP_INT64_MAX;
        bestBits = 0;
        bestMode = allModes[0];
        for (subsamplingIndex = 0; subsamplingIndex <= maxSubsamplingIndex; ++subsamplingIndex)
        {
            int accumulated = (int)subsamplingIndex * HISTO_SIZE;
            long cost = (long)Vp8lDsp.ShannonEntropy(allPredHistos, (int)subsamplingIndex * kNumPredModes, kNumPredModes);
            for (int plane = 0; plane < 4; ++plane)
            {
                cost += (long)Vp8lDsp.ShannonEntropy(allAccumulatedArgb, accumulated + plane * 256, 256);
            }
            if (cost < bestCost)
            {
                bestCost = cost;
                bestBits = minBits + (int)subsamplingIndex;
                bestMode = allModes[subsamplingIndex];
            }
        }
        OptimizeSampling(bestMode, width, height, bestBits, Vp8lDsp.MAX_TRANSFORM_BITS, out bestBits);
    }

    /// <summary>VP8LResidualImage. 'image' receives the predictor modes; argb becomes the residuals. near_lossless_quality
    /// 100 (max_quantization 1) and exact = true are the lossless-exact path (the ALPH encoder's).</summary>
    public static void ResidualImage(int width, int height, int minBits, int maxBits, bool lowEffort, uint[] argb,
                                     uint[] image, int nearLosslessQuality, bool exact, bool usedSubtractGreen,
                                     out int bestBits)
    {
        int maxQuantization = 1 << Vp8lDsp.NearLosslessBits(nearLosslessQuality);
        // argb_scratch: two rows of width + 1 pixels, then 2 * width bytes of max_diffs.
        uint[] scratch = new uint[(width + 1) * 2];
        byte[] maxDiffs = new byte[width * 2];
        if (lowEffort)
        {
            int tilesPerRow = Vp8lDsp.SubSampleSize(width, maxBits);
            int tilesPerCol = Vp8lDsp.SubSampleSize(height, maxBits);
            for (int i = 0; i < tilesPerRow * tilesPerCol; ++i) image[i] = Vp8lDsp.ARGB_BLACK | (kPredLowEffort << 8);
            bestBits = maxBits;
        }
        else
        {
            var modes = new uint[Vp8lDsp.MAX_TRANSFORM_BITS + 1][];
            for (int bits = minBits; bits <= maxBits; ++bits)
            {
                modes[bits] = new uint[Vp8lDsp.SubSampleSize(width, bits) * Vp8lDsp.SubSampleSize(height, bits)];
            }
            var allModes = new uint[maxBits - minBits + 1][];
            for (int bits = minBits; bits <= maxBits; ++bits) allModes[bits - minBits] = modes[bits];
            GetBestPredictorsAndSubSampling(width, height, minBits, maxBits, scratch, maxDiffs, argb, maxQuantization, exact,
                                            usedSubtractGreen, allModes, out bestBits, out uint[] bestMode);
            Array.Copy(bestMode, image, Vp8lDsp.SubSampleSize(width, bestBits) * Vp8lDsp.SubSampleSize(height, bestBits));
        }
        CopyImageWithPrediction(width, height, bestBits, image, scratch, maxDiffs, argb, lowEffort, maxQuantization, exact,
                                usedSubtractGreen);
    }

    // ------------------------------------------------------------------ color transform

    private struct Multipliers
    {
        public byte GreenToRed;
        public byte GreenToBlue;
        public byte RedToBlue;
    }

    private static Multipliers ColorCodeToMultipliers(uint colorCode) => new()
    {
        GreenToRed = (byte)((colorCode >> 0) & 0xff),
        GreenToBlue = (byte)((colorCode >> 8) & 0xff),
        RedToBlue = (byte)((colorCode >> 16) & 0xff),
    };

    private static uint MultipliersToColorCode(in Multipliers m) =>
        0xff000000u | ((uint)m.RedToBlue << 16) | ((uint)m.GreenToBlue << 8) | m.GreenToRed;

    /// <summary>PredictionCostCrossColor.</summary>
    private static long PredictionCostCrossColor(uint[] accumulated, uint[] counts)
    {
        const ulong kExpValue = 240;
        return (long)Vp8lDsp.CombinedShannonEntropy(counts, 0, accumulated, 0) + PredictionCostBias(counts, 0, 3, kExpValue);
    }

    /// <summary>GetPredictionCostCrossColorRed.</summary>
    private static long GetPredictionCostCrossColorRed(uint[] argb, int off, int stride, int tileWidth, int tileHeight,
                                                       Multipliers prevX, Multipliers prevY, int greenToRed,
                                                       uint[] accumulatedRedHisto)
    {
        uint[] histo = new uint[256];
        Vp8lDsp.CollectColorRedTransforms(argb, off, stride, tileWidth, tileHeight, greenToRed, histo);
        long curDiff = PredictionCostCrossColor(accumulatedRedHisto, histo);
        if ((byte)greenToRed == prevX.GreenToRed) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        if ((byte)greenToRed == prevY.GreenToRed) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        if (greenToRed == 0) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        return curDiff;
    }

    /// <summary>GetBestGreenToRed.</summary>
    private static void GetBestGreenToRed(uint[] argb, int off, int stride, int tileWidth, int tileHeight, Multipliers prevX,
                                          Multipliers prevY, int quality, uint[] accumulatedRedHisto, ref Multipliers bestTx)
    {
        int kMaxIters = 4 + ((7 * quality) >> 8);
        int greenToRedBest = 0;
        long bestDiff = GetPredictionCostCrossColorRed(argb, off, stride, tileWidth, tileHeight, prevX, prevY, greenToRedBest,
                                                       accumulatedRedHisto);
        for (int iter = 0; iter < kMaxIters; ++iter)
        {
            int delta = 32 >> iter;
            for (int offset = -delta; offset <= delta; offset += 2 * delta)
            {
                int greenToRedCur = offset + greenToRedBest;
                long curDiff = GetPredictionCostCrossColorRed(argb, off, stride, tileWidth, tileHeight, prevX, prevY,
                                                              greenToRedCur, accumulatedRedHisto);
                if (curDiff < bestDiff)
                {
                    bestDiff = curDiff;
                    greenToRedBest = greenToRedCur;
                }
            }
        }
        bestTx.GreenToRed = (byte)(greenToRedBest & 0xff);
    }

    /// <summary>GetPredictionCostCrossColorBlue.</summary>
    private static long GetPredictionCostCrossColorBlue(uint[] argb, int off, int stride, int tileWidth, int tileHeight,
                                                        Multipliers prevX, Multipliers prevY, int greenToBlue, int redToBlue,
                                                        uint[] accumulatedBlueHisto)
    {
        uint[] histo = new uint[256];
        Vp8lDsp.CollectColorBlueTransforms(argb, off, stride, tileWidth, tileHeight, greenToBlue, redToBlue, histo);
        long curDiff = PredictionCostCrossColor(accumulatedBlueHisto, histo);
        if ((byte)greenToBlue == prevX.GreenToBlue) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        if ((byte)greenToBlue == prevY.GreenToBlue) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        if ((byte)redToBlue == prevX.RedToBlue) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        if ((byte)redToBlue == prevY.RedToBlue) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        if (greenToBlue == 0) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        if (redToBlue == 0) curDiff -= 3L << Vp8lDsp.LOG_2_PRECISION_BITS;
        return curDiff;
    }

    private static readonly sbyte[,] kOffset = { { 0, -1 }, { 0, 1 }, { -1, 0 }, { 1, 0 }, { -1, -1 }, { -1, 1 }, { 1, -1 }, { 1, 1 } };
    private static readonly sbyte[] kDeltaLut = { 16, 16, 8, 4, 2, 2, 2 };

    /// <summary>GetBestGreenRedToBlue.</summary>
    private static void GetBestGreenRedToBlue(uint[] argb, int off, int stride, int tileWidth, int tileHeight,
                                              Multipliers prevX, Multipliers prevY, int quality, uint[] accumulatedBlueHisto,
                                              ref Multipliers bestTx)
    {
        const int kGreenRedToBlueNumAxis = 8;
        const int kGreenRedToBlueMaxIters = 7;
        int iters = (quality < 25) ? 1 : (quality > 50) ? kGreenRedToBlueMaxIters : 4;
        int greenToBlueBest = 0;
        int redToBlueBest = 0;
        long bestDiff = GetPredictionCostCrossColorBlue(argb, off, stride, tileWidth, tileHeight, prevX, prevY, greenToBlueBest,
                                                        redToBlueBest, accumulatedBlueHisto);
        for (int iter = 0; iter < iters; ++iter)
        {
            int delta = kDeltaLut[iter];
            for (int axis = 0; axis < kGreenRedToBlueNumAxis; ++axis)
            {
                int greenToBlueCur = kOffset[axis, 0] * delta + greenToBlueBest;
                int redToBlueCur = kOffset[axis, 1] * delta + redToBlueBest;
                long curDiff = GetPredictionCostCrossColorBlue(argb, off, stride, tileWidth, tileHeight, prevX, prevY,
                                                               greenToBlueCur, redToBlueCur, accumulatedBlueHisto);
                if (curDiff < bestDiff)
                {
                    bestDiff = curDiff;
                    greenToBlueBest = greenToBlueCur;
                    redToBlueBest = redToBlueCur;
                }
                if (quality < 25 && iter == 4) break;
            }
            if (delta == 2 && greenToBlueBest == 0 && redToBlueBest == 0) break;
        }
        bestTx.GreenToBlue = (byte)(greenToBlueBest & 0xff);
        bestTx.RedToBlue = (byte)(redToBlueBest & 0xff);
    }

    /// <summary>GetBestColorTransformForTile.</summary>
    private static Multipliers GetBestColorTransformForTile(int tileX, int tileY, int bits, Multipliers prevX, Multipliers prevY,
                                                            int quality, int xsize, int ysize, uint[] accumulatedRedHisto,
                                                            uint[] accumulatedBlueHisto, uint[] argb)
    {
        int maxTileSize = 1 << bits;
        int tileYOffset = tileY * maxTileSize;
        int tileXOffset = tileX * maxTileSize;
        int allXMax = GetMin(tileXOffset + maxTileSize, xsize);
        int allYMax = GetMin(tileYOffset + maxTileSize, ysize);
        int tileWidth = allXMax - tileXOffset;
        int tileHeight = allYMax - tileYOffset;
        int tileArgb = tileYOffset * xsize + tileXOffset;
        var bestTx = new Multipliers();
        GetBestGreenToRed(argb, tileArgb, xsize, tileWidth, tileHeight, prevX, prevY, quality, accumulatedRedHisto, ref bestTx);
        GetBestGreenRedToBlue(argb, tileArgb, xsize, tileWidth, tileHeight, prevX, prevY, quality, accumulatedBlueHisto,
                              ref bestTx);
        return bestTx;
    }

    /// <summary>VP8LColorSpaceTransform.</summary>
    public static void ColorSpaceTransform(int width, int height, int bits, int quality, uint[] argb, uint[] image,
                                           out int bestBits)
    {
        int maxTileSize = 1 << bits;
        int tileXsize = Vp8lDsp.SubSampleSize(width, bits);
        int tileYsize = Vp8lDsp.SubSampleSize(height, bits);
        uint[] accumulatedRedHisto = new uint[256];
        uint[] accumulatedBlueHisto = new uint[256];
        var prevX = new Multipliers();
        var prevY = new Multipliers();
        for (int tileY = 0; tileY < tileYsize; ++tileY)
        {
            for (int tileX = 0; tileX < tileXsize; ++tileX)
            {
                int tileXOffset = tileX * maxTileSize;
                int tileYOffset = tileY * maxTileSize;
                int allXMax = GetMin(tileXOffset + maxTileSize, width);
                int allYMax = GetMin(tileYOffset + maxTileSize, height);
                int offset = tileY * tileXsize + tileX;
                if (tileY != 0) prevY = ColorCodeToMultipliers(image[offset - tileXsize]);
                prevX = GetBestColorTransformForTile(tileX, tileY, bits, prevX, prevY, quality, width, height,
                                                     accumulatedRedHisto, accumulatedBlueHisto, argb);
                image[offset] = MultipliersToColorCode(prevX);
                // CopyTileWithColorTransform
                {
                    int xscan = GetMin(maxTileSize, width - tileXOffset);
                    int yscan = GetMin(maxTileSize, height - tileYOffset);
                    int p = tileYOffset * width + tileXOffset;
                    while (yscan-- > 0)
                    {
                        Vp8lDsp.TransformColor(prevX.GreenToRed, prevX.GreenToBlue, prevX.RedToBlue, argb, p, xscan);
                        p += width;
                    }
                }
                for (int y = tileYOffset; y < allYMax; ++y)
                {
                    int ix = y * width + tileXOffset;
                    int ixEnd = ix + allXMax - tileXOffset;
                    for (; ix < ixEnd; ++ix)
                    {
                        uint pix = argb[ix];
                        if (ix >= 2 && pix == argb[ix - 2] && pix == argb[ix - 1]) continue;
                        if (ix >= width + 2 && argb[ix - 2] == argb[ix - width - 2] && argb[ix - 1] == argb[ix - width - 1] &&
                            pix == argb[ix - width])
                        {
                            continue;
                        }
                        ++accumulatedRedHisto[(pix >> 16) & 0xff];
                        ++accumulatedBlueHisto[(pix >> 0) & 0xff];
                    }
                }
            }
        }
        OptimizeSampling(image, width, height, bits, Vp8lDsp.MAX_TRANSFORM_BITS, out bestBits);
    }
}

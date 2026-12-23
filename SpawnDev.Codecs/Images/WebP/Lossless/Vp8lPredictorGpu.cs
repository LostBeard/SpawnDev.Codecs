// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L predictor transform on the accelerator (BSD, see NOTICE.md: src/enc/predictor_enc.c
// VP8LResidualImage, GetBestPredictorsAndSubSampling (the zigzag super-tile walk), ComputeResidualsForTile,
// GetBestPredictorForTile, PredictionCostSpatialHistogram, PredictionCostBias, GetResidual, NearLossless,
// NearLosslessComponent, MaxDiffsForRow, MaxDiffAroundPixel, CopyImageWithPrediction, PredictBatch; src/dsp/lossless.c
// VP8LPredictor0..13_C), statement for statement as the CPU reference has them, near-lossless (WEBP_NEAR_LOSSLESS 1) and
// the non-exact alpha-0 cleanup included.
//
// The mode search is serial over tiles (each tile's cost uses the histograms accumulated over the tiles before it, in
// libwebp's zigzag order) and, without `exact` or with near-lossless, serial inside a tile's rows (the cleanup and the
// quantization rewrite the pixels later predictions read): one thread, a bounded number of tiles per launch, all state on
// the device. CopyImageWithPrediction is serial over rows for the same reason (bounded rows per launch).
//
// The work buffer `pw` (ints, Layout): scalars, then all_argb ((max_subsampling + 1) x 14 x 1024), the accumulated
// histograms, the predictor histograms, the modes image of every subsampling, the two scratch rows (width + 1 each), the
// max_diffs rows (2 x width) and a residual row.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's predictor transform as accelerator kernels.</summary>
internal static class Vp8lPredictorGpu
{
    private const int HistoSize = 4 * 256;
    private const long kSpatialPredictorBias = 15L << Vp8lEntropyGpu.Log2PrecisionBits;
    public const int PredLowEffort = 11;
    private const uint kMaskAlpha = 0xff000000u;
    private const int kNumPredModes = 14;

    /// <summary>
    /// The search's costs buffer: [0, 56) the (mode, plane) costs, [56] the best mode, then from SearchPartAt three longs
    /// (retval, sum_x, sum_xy) per thread of the split entropies (at most Vp8lCrossColorGpu.MaxGroup threads).
    /// </summary>
    public const int SearchPartAt = 64, SearchCostsLongs = SearchPartAt + 3 * Vp8lCrossColorGpu.MaxGroup;
    public const int MaxTransformBits = 9;
    private const uint ArgbBlack = 0xff000000u;

    // scalars
    private const int STileX = 0, STileY = 1, SLocalX = 2, SLocalY = 3, SMaxTileX = 4, SMaxTileY = 5, SSearchDone = 6,
        SBestBits = 7, SCopyY = 8, SUpper = 9, SCurrent = 10, SCurMd = 11, SLowMd = 12;
    private const int SModesAt = 16;   // 8 ints: the modes image offset of each subsampling index
    private const int Scalars = 32;

    /// <summary>The work buffer's regions for a picture and its bits range.</summary>
    public readonly struct Layout
    {
        public readonly int Width, Height, MinBits, MaxBits, MaxSub, AllArgb, Acc, PredHistos, Modes, Scratch, MaxDiffs, Residuals,
            MScratch, MStride, Ints;
        public Layout(int width, int height, int minBits, int maxBits)
        {
            Width = width; Height = height; MinBits = minBits; MaxBits = maxBits;
            MaxSub = maxBits - minBits;
            AllArgb = Scalars;
            Acc = AllArgb + (MaxSub + 1) * kNumPredModes * HistoSize;
            PredHistos = Acc + (MaxSub + 1) * HistoSize;
            Modes = PredHistos + (MaxSub + 1) * kNumPredModes;
            int modes = 0;
            for (int s = 0; s <= MaxSub; s++)
                modes += Vp8lStoreGpu.SubSampleSize(width, minBits + s) * Vp8lStoreGpu.SubSampleSize(height, minBits + s);
            Scratch = Modes + modes;
            MaxDiffs = Scratch + 2 * (width + 1);
            Residuals = MaxDiffs + 2 * width;
            // the group search's per-mode scratch (two rows, max_diffs rows, a residual row each)
            MScratch = Residuals + (1 << MaxTransformBits);
            MStride = 2 * (width + 1) + 2 * width + (1 << MaxTransformBits);
            Ints = MScratch + kNumPredModes * MStride;
        }
        public int ModesOf(int sub)
        {
            int at = Modes;
            for (int s = 0; s < sub; s++)
                at += Vp8lStoreGpu.SubSampleSize(Width, MinBits + s) * Vp8lStoreGpu.SubSampleSize(Height, MinBits + s);
            return at;
        }
    }

    // ------------------------------------------------------------------ pixel arithmetic and predictors

    private static uint AddPixels(uint a, uint b)
    {
        uint alphaAndGreen = (a & 0xff00ff00u) + (b & 0xff00ff00u);
        uint redAndBlue = (a & 0x00ff00ffu) + (b & 0x00ff00ffu);
        return (alphaAndGreen & 0xff00ff00u) | (redAndBlue & 0x00ff00ffu);
    }

    private static uint SubPixels(uint a, uint b)
    {
        uint alphaAndGreen = 0x00ff00ffu + (a & 0xff00ff00u) - (b & 0xff00ff00u);
        uint redAndBlue = 0xff00ff00u + (a & 0x00ff00ffu) - (b & 0x00ff00ffu);
        return (alphaAndGreen & 0xff00ff00u) | (redAndBlue & 0x00ff00ffu);
    }

    private static uint Average2(uint a0, uint a1) => (((a0 ^ a1) & 0xfefefefeu) >> 1) + (a0 & a1);
    private static uint Average3(uint a0, uint a1, uint a2) => Average2(Average2(a0, a2), a1);
    private static uint Average4(uint a0, uint a1, uint a2, uint a3) => Average2(Average2(a0, a1), Average2(a2, a3));
    private static uint Clip255(uint a) => (a < 256) ? a : (~a >> 24);
    private static int AddSubFull(int a, int b, int c) => (int)Clip255((uint)(a + b - c));
    private static int AddSubHalf(int a, int b) => (int)Clip255((uint)(a + (a - b) / 2));

    private static uint ClampedAddSubtractFull(uint c0, uint c1, uint c2)
    {
        int a = AddSubFull((int)(c0 >> 24), (int)(c1 >> 24), (int)(c2 >> 24));
        int r = AddSubFull((int)((c0 >> 16) & 0xff), (int)((c1 >> 16) & 0xff), (int)((c2 >> 16) & 0xff));
        int g = AddSubFull((int)((c0 >> 8) & 0xff), (int)((c1 >> 8) & 0xff), (int)((c2 >> 8) & 0xff));
        int b = AddSubFull((int)(c0 & 0xff), (int)(c1 & 0xff), (int)(c2 & 0xff));
        return ((uint)a << 24) | ((uint)r << 16) | ((uint)g << 8) | (uint)b;
    }

    private static uint ClampedAddSubtractHalf(uint c0, uint c1, uint c2)
    {
        uint ave = Average2(c0, c1);
        int a = AddSubHalf((int)(ave >> 24), (int)(c2 >> 24));
        int r = AddSubHalf((int)((ave >> 16) & 0xff), (int)((c2 >> 16) & 0xff));
        int g = AddSubHalf((int)((ave >> 8) & 0xff), (int)((c2 >> 8) & 0xff));
        int b = AddSubHalf((int)(ave & 0xff), (int)(c2 & 0xff));
        return ((uint)a << 24) | ((uint)r << 16) | ((uint)g << 8) | (uint)b;
    }

    private static int Sub3(int a, int b, int c)
    {
        int pb = b - c, pa = a - c;
        int apb = pb < 0 ? -pb : pb, apa = pa < 0 ? -pa : pa;
        return apb - apa;
    }

    private static uint Select(uint a, uint b, uint c)
    {
        int paMinusPb = Sub3((int)(a >> 24), (int)(b >> 24), (int)(c >> 24)) +
                        Sub3((int)((a >> 16) & 0xff), (int)((b >> 16) & 0xff), (int)((c >> 16) & 0xff)) +
                        Sub3((int)((a >> 8) & 0xff), (int)((b >> 8) & 0xff), (int)((c >> 8) & 0xff)) +
                        Sub3((int)(a & 0xff), (int)(b & 0xff), (int)(c & 0xff));
        return (paMinusPb <= 0) ? a : b;
    }

    /// <summary>VP8LPredictor{mode}_C with left L, top T, top-left TL, top-right TR.</summary>
    private static uint Predict(int mode, uint L, uint TL, uint T, uint TR)
    {
        switch (mode)
        {
            case 1: return L;
            case 2: return T;
            case 3: return TR;
            case 4: return TL;
            case 5: return Average3(L, T, TR);
            case 6: return Average2(L, TL);
            case 7: return Average2(L, T);
            case 8: return Average2(TL, T);
            case 9: return Average2(T, TR);
            case 10: return Average4(L, TL, T, TR);
            case 11: return Select(T, L, TL);
            case 12: return ClampedAddSubtractFull(L, T, TL);
            case 13: return ClampedAddSubtractHalf(L, T, TL);
            default: return ArgbBlack;   // 0 (and the 14 / 15 padding)
        }
    }

    /// <summary>The prediction of buf[cur + x] for mode (left buf[cur + x - 1], the row above at buf[up + x - 1 .. x + 1]).</summary>
    private static uint PredictAt(int mode, ArrayView<int> buf, int cur, int up, int x)
    {
        // x >= 1 and the rows hold width + 1 pixels: every neighbour is in range (a mode reads only its own)
        return Predict(mode, (uint)buf[cur + x - 1], (uint)buf[up + x - 1], (uint)buf[up + x], (uint)buf[up + x + 1]);
    }

    /// <summary>PredictBatch: the residuals of pixels [xStart, xStart + n) of row y into out[outAt ..].</summary>
    private static void PredictBatch(int mode, int xStart, int y, int numPixels, ArrayView<int> buf, int cur, int up,
        ArrayView<int> outv, int outAt)
    {
        if (xStart == 0)
        {
            uint p0 = (uint)buf[cur];
            outv[outAt] = (int)SubPixels(p0, y == 0 ? ArgbBlack : (uint)buf[up]);   // PredictorSub0 / PredictorSub2
            ++xStart;
            ++outAt;
            --numPixels;
        }
        for (int i = 0; i < numPixels; i++)
        {
            int x = xStart + i;
            uint pred = y == 0 ? (uint)buf[cur + x - 1] : PredictAt(mode, buf, cur, up, x);   // PredictorSub1 on row 0
            outv[outAt + i] = (int)SubPixels((uint)buf[cur + x], pred);
        }
    }

    // ------------------------------------------------------------------ near-lossless

    private static int MaxDiffBetweenPixels(uint p1, uint p2)
    {
        int dA = (int)(p1 >> 24) - (int)(p2 >> 24);
        int dR = (int)((p1 >> 16) & 0xff) - (int)((p2 >> 16) & 0xff);
        int dG = (int)((p1 >> 8) & 0xff) - (int)((p2 >> 8) & 0xff);
        int dB = (int)(p1 & 0xff) - (int)(p2 & 0xff);
        dA = dA < 0 ? -dA : dA; dR = dR < 0 ? -dR : dR; dG = dG < 0 ? -dG : dG; dB = dB < 0 ? -dB : dB;
        int m1 = dA > dR ? dA : dR, m2 = dG > dB ? dG : dB;
        return m1 > m2 ? m1 : m2;
    }

    private static int MaxDiffAroundPixel(uint current, uint up, uint down, uint left, uint right)
    {
        int a = MaxDiffBetweenPixels(current, up), b = MaxDiffBetweenPixels(current, down);
        int c = MaxDiffBetweenPixels(current, left), d = MaxDiffBetweenPixels(current, right);
        int m1 = a > b ? a : b, m2 = c > d ? c : d;
        return m1 > m2 ? m1 : m2;
    }

    private static uint AddGreenToBlueAndRed(uint argb)
    {
        uint green = (argb >> 8) & 0xff;
        uint redBlue = argb & 0x00ff00ffu;
        redBlue += (green << 16) | green;
        redBlue &= 0x00ff00ffu;
        return (argb & 0xff00ff00u) | redBlue;
    }

    /// <summary>MaxDiffsForRow: row at argb[a] (rows above / below at -stride / +stride) into pw[m + x].</summary>
    private static void MaxDiffsForRow(int width, int stride, ArrayView<int> argb, int a, ArrayView<int> pw, int m, bool usedSubtractGreen)
    {
        if (width <= 2) return;
        uint current = (uint)argb[a + 0];
        uint right = (uint)argb[a + 1];
        if (usedSubtractGreen)
        {
            current = AddGreenToBlueAndRed(current);
            right = AddGreenToBlueAndRed(right);
        }
        for (int x = 1; x < width - 1; ++x)
        {
            uint up = (uint)argb[a - stride + x];
            uint down = (uint)argb[a + stride + x];
            uint left = current;
            current = right;
            right = (uint)argb[a + x + 1];
            if (usedSubtractGreen)
            {
                up = AddGreenToBlueAndRed(up);
                down = AddGreenToBlueAndRed(down);
                right = AddGreenToBlueAndRed(right);
            }
            pw[m + x] = MaxDiffAroundPixel(current, up, down, left, right);
        }
    }

    private static int NearLosslessComponent(int value, int predict, int boundary, int quantization)
    {
        int residual = (value - predict) & 0xff;
        int boundaryResidual = (boundary - predict) & 0xff;
        int lower = residual & ~(quantization - 1);
        int upper = lower + quantization;
        // resolve ties towards a value closer to the prediction (i.e. towards lower if value comes after prediction and
        // towards upper otherwise)
        int bias = (((boundary - value) & 0xff) < boundaryResidual) ? 1 : 0;
        if (residual - lower < upper - residual + bias)
        {
            // lower is closer to residual than upper
            if (residual > boundaryResidual && lower <= boundaryResidual) return (lower + (quantization >> 1)) & 0xff;
            return lower & 0xff;
        }
        // upper is closer to residual than lower
        if (residual <= boundaryResidual && upper > boundaryResidual) return (lower + (quantization >> 1)) & 0xff;
        return upper & 0xff;
    }

    private static int NearLosslessDiff(int a, int b) => (a - b) & 0xff;

    /// <summary>NearLossless (predictor_enc.c).</summary>
    private static uint NearLossless(uint value, uint predict, int maxQuantization, int maxDiff, bool usedSubtractGreen)
    {
        int newGreen = 0, greenDiff = 0;
        if (maxDiff <= 2) return SubPixels(value, predict);
        int quantization = maxQuantization;
        while (quantization >= maxDiff) quantization >>= 1;
        int a;
        if ((value >> 24) == 0 || (value >> 24) == 0xff)
        {
            // preserve transparency of fully transparent or fully opaque pixels
            a = NearLosslessDiff((int)((value >> 24) & 0xff), (int)((predict >> 24) & 0xff));
        }
        else
        {
            a = NearLosslessComponent((int)(value >> 24), (int)(predict >> 24), 0xff, quantization);
        }
        int g = NearLosslessComponent((int)((value >> 8) & 0xff), (int)((predict >> 8) & 0xff), 0xff, quantization);
        if (usedSubtractGreen)
        {
            // the green offset will be added to red and blue components during decoding to obtain the actual red and
            // blue values
            newGreen = (int)(((predict >> 8) + (uint)g) & 0xff);
            // the amount by which green has been adjusted during quantization; it is subtracted from red and blue for
            // compensation, to avoid accumulating two quantization errors in them
            greenDiff = NearLosslessDiff(newGreen, (int)((value >> 8) & 0xff));
        }
        int r = NearLosslessComponent(NearLosslessDiff((int)((value >> 16) & 0xff), greenDiff), (int)((predict >> 16) & 0xff),
                                      0xff - newGreen, quantization);
        int b = NearLosslessComponent(NearLosslessDiff((int)(value & 0xff), greenDiff), (int)(predict & 0xff),
                                      0xff - newGreen, quantization);
        return ((uint)a << 24) | ((uint)r << 16) | ((uint)g << 8) | (uint)b;
    }

    /// <summary>
    /// GetResidual: the residuals of pixels [xStart, xEnd) of row y (rows at pw[up], pw[cur]; max_diffs at pw[md]) into
    /// outv[outAt ..]; without `exact` (or with near-lossless) the row's pixels are rewritten as libwebp does.
    /// </summary>
    private static void GetResidual(int width, int height, ArrayView<int> pw, int up, int cur, int md, int mode, int xStart,
        int xEnd, int y, int maxQuantization, bool exact, bool usedSubtractGreen, ArrayView<int> outv, int outAt)
    {
        if (exact)
        {
            PredictBatch(mode, xStart, y, xEnd - xStart, pw, cur, up, outv, outAt);
            return;
        }
        for (int x = xStart; x < xEnd; ++x)
        {
            uint predict;
            uint residual;
            if (y == 0)
            {
                predict = (x == 0) ? ArgbBlack : (uint)pw[cur + x - 1];   // left
            }
            else if (x == 0)
            {
                predict = (uint)pw[up + x];   // top
            }
            else
            {
                predict = PredictAt(mode, pw, cur, up, x);
            }
            if (maxQuantization == 1 || mode == 0 || y == 0 || y == height - 1 || x == 0 || x == width - 1)
            {
                residual = SubPixels((uint)pw[cur + x], predict);
            }
            else
            {
                residual = NearLossless((uint)pw[cur + x], predict, maxQuantization, pw[md + x], usedSubtractGreen);
                // update the source image
                pw[cur + x] = (int)AddPixels(predict, residual);
                // x is never 0 here so we do not need to update upper_row like below
            }
            if (((uint)pw[cur + x] & kMaskAlpha) == 0)
            {
                // if alpha is 0, cleanup RGB: we can do this as we are not saving the RGB value in this case
                residual &= kMaskAlpha;
                // update the source image
                pw[cur + x] = (int)((uint)predict & ~kMaskAlpha);
                // the prediction for the rightmost pixel in a row uses the leftmost pixel in that row as its top-right
                // context pixel; hence if we change the leftmost pixel of current_row, the corresponding change must be
                // applied to upper_row as well where top-right context is being read from
                if (x == 0 && y != 0) pw[up + width] = pw[cur + 0];
            }
            outv[outAt + x - xStart] = (int)residual;
        }
    }

    // ------------------------------------------------------------------ the mode search

    /// <summary>PredictionCostBias.</summary>
    private static long PredictionCostBias(ArrayView<int> pw, int counts, ulong weight0, ulong expVal)
    {
        const int significantSymbols = 256 >> 4;
        const ulong expDecayFactor = 6;
        ulong bits = (weight0 * (uint)pw[counts]) << Vp8lEntropyGpu.Log2PrecisionBits;
        expVal <<= Vp8lEntropyGpu.Log2PrecisionBits;
        for (int i = 1; i < significantSymbols; ++i)
        {
            bits += (ulong)Vp8lEntropyGpu.DivRound((long)(expVal * ((uint)pw[counts + i] + (uint)pw[counts + 256 - i])), 100);
            expVal = (ulong)Vp8lEntropyGpu.DivRound((long)(expDecayFactor * expVal), 10);
        }
        return -Vp8lEntropyGpu.DivRound((long)bits, 10);
    }

    /// <summary>GetBestPredictorForTile at subsampling index s.</summary>
    private static void GetBestPredictorForTile(ArrayView<long> tables, ArrayView<int> pw, Layout l, int s, int tileX, int tileY,
        int tilesPerRow)
    {
        int acc = l.Acc + s * HistoSize;
        int modes = pw[SModesAt + s];
        int predOff = l.PredHistos + s * kNumPredModes;
        int leftMode = (tileX > 0) ? (int)(((uint)pw[modes + tileY * tilesPerRow + tileX - 1] >> 8) & 0xff) : 0xff;
        int aboveMode = (tileY > 0) ? (int)(((uint)pw[modes + (tileY - 1) * tilesPerRow + tileX] >> 8) & 0xff) : 0xff;
        long bestDiff = long.MaxValue;
        int bestMode = 0;
        int bestHisto = l.AllArgb + s * kNumPredModes * HistoSize;
        for (int mode = 0; mode < kNumPredModes; ++mode)
        {
            int histo = l.AllArgb + s * kNumPredModes * HistoSize + mode * HistoSize;
            // PredictionCostSpatialHistogram
            long curDiff = 0;
            for (int i = 0; i < 4; ++i)
            {
                const ulong kExpValue = 94;
                curDiff += PredictionCostBias(pw, histo + i * 256, 1, kExpValue);
                curDiff += (long)Vp8lEntropyGpu.CombinedShannonEntropy(tables, pw, histo + i * 256, acc + i * 256);
            }
            if (mode == leftMode) curDiff -= kSpatialPredictorBias;
            if (mode == aboveMode) curDiff -= kSpatialPredictorBias;
            if (curDiff < bestDiff)
            {
                bestHisto = histo;
                bestDiff = curDiff;
                bestMode = mode;
            }
        }
        for (int i = 0; i < HistoSize; ++i) pw[acc + i] += pw[bestHisto + i];
        pw[modes + tileY * tilesPerRow + tileX] = (int)(ArgbBlack | ((uint)bestMode << 8));
        ++pw[predOff + bestMode];
    }

    private static void UpdateHisto(ArrayView<int> pw, int at, uint argb)
    {
        ++pw[at + 0 * 256 + (int)(argb >> 24)];
        ++pw[at + 1 * 256 + (int)((argb >> 16) & 0xff)];
        ++pw[at + 2 * 256 + (int)((argb >> 8) & 0xff)];
        ++pw[at + 3 * 256 + (int)(argb & 0xff)];
    }

    /// <summary>ComputeResidualsForTile (the 14 modes' residual histograms of the tile, and the super-tiles' up to updateUpTo).</summary>
    private static void ComputeResidualsForTile(ArrayView<int> argb, ArrayView<int> pw, Layout l, int tileX, int tileY,
        int updateUpToIndex, int maxQuantization, bool exact, bool usedSubtractGreen)
    {
        int width = l.Width, height = l.Height, minBits = l.MinBits;
        int startX = tileX << minBits, startY = tileY << minBits;
        int tileSize = 1 << minBits;
        int maxY = tileSize < height - startY ? tileSize : height - startY;
        int maxX = tileSize < width - startX ? tileSize : width - startX;
        int haveLeft = (startX > 0) ? 1 : 0;
        int contextStartX = startX - haveLeft;
        int contextWidth = maxX + haveLeft + ((maxX < width - startX) ? 1 : 0);
        // the two scratch rows (upper / current swap); max_diffs at l.MaxDiffs
        // the swap of the two rows carries on from mode to mode, as libwebp's upper_row / current_row do
        int upperRow = l.Scratch, currentRow = l.Scratch + width + 1;
        for (int mode = 0; mode < kNumPredModes; ++mode)
        {
            int histoArgb = l.AllArgb + mode * HistoSize;
            if (startY > 0)
            {
                for (int k = 0; k < maxX + haveLeft + 1; k++) pw[currentRow + contextStartX + k] = argb[(startY - 1) * width + contextStartX + k];
            }
            for (int relativeY = 0; relativeY < maxY; ++relativeY)
            {
                int y = startY + relativeY;
                int tmp = upperRow;
                upperRow = currentRow;
                currentRow = tmp;
                int copy = maxX + haveLeft + ((y + 1 < height) ? 1 : 0);
                for (int k = 0; k < copy; k++) pw[currentRow + contextStartX + k] = argb[y * width + contextStartX + k];
                if (maxQuantization > 1 && y >= 1 && y + 1 < height)
                {
                    MaxDiffsForRow(contextWidth, width, argb, y * width + contextStartX, pw, l.MaxDiffs + contextStartX, usedSubtractGreen);
                }
                GetResidual(width, height, pw, upperRow, currentRow, l.MaxDiffs, mode, startX, startX + maxX, y, maxQuantization,
                            exact, usedSubtractGreen, pw, l.Residuals);
                for (int relativeX = 0; relativeX < maxX; ++relativeX) UpdateHisto(pw, histoArgb, (uint)pw[l.Residuals + relativeX]);
                for (int s = 1; s <= updateUpToIndex; ++s)
                {
                    int superHisto = l.AllArgb + (s * kNumPredModes + mode) * HistoSize;
                    for (int relativeX = 0; relativeX < maxX; ++relativeX) UpdateHisto(pw, superHisto, (uint)pw[l.Residuals + relativeX]);
                }
            }
        }
    }

    /// <summary>
    /// ComputeResidualsForTile for one mode with its own scratch (rows at sc, max_diffs at sc + 2 (width + 1), residuals
    /// after): a mode's histograms depend on the source and the mode alone (each mode re-copies its context rows), so the
    /// 14 modes can run side by side.
    /// </summary>
    private static void ComputeResidualsForTileMode(ArrayView<int> argb, ArrayView<int> pw, Layout l, int tileX, int tileY,
        int updateUpToIndex, int maxQuantization, bool exact, bool usedSubtractGreen, int mode, int sc)
    {
        int width = l.Width, height = l.Height, minBits = l.MinBits;
        int startX = tileX << minBits, startY = tileY << minBits;
        int tileSize = 1 << minBits;
        int maxY = tileSize < height - startY ? tileSize : height - startY;
        int maxX = tileSize < width - startX ? tileSize : width - startX;
        int haveLeft = (startX > 0) ? 1 : 0;
        int contextStartX = startX - haveLeft;
        int contextWidth = maxX + haveLeft + ((maxX < width - startX) ? 1 : 0);
        int maxDiffs = sc + 2 * (width + 1), residuals = maxDiffs + 2 * width;
        int upperRow = sc, currentRow = sc + width + 1;
        int histoArgb = l.AllArgb + mode * HistoSize;
        if (startY > 0)
        {
            for (int k = 0; k < maxX + haveLeft + 1; k++) pw[currentRow + contextStartX + k] = argb[(startY - 1) * width + contextStartX + k];
        }
        for (int relativeY = 0; relativeY < maxY; ++relativeY)
        {
            int y = startY + relativeY;
            int tmp = upperRow;
            upperRow = currentRow;
            currentRow = tmp;
            int copy = maxX + haveLeft + ((y + 1 < height) ? 1 : 0);
            for (int k = 0; k < copy; k++) pw[currentRow + contextStartX + k] = argb[y * width + contextStartX + k];
            bool nl = (maxQuantization > 1) & (y >= 1) & (y + 1 < height);
            if (nl) MaxDiffsForRow(contextWidth, width, argb, y * width + contextStartX, pw, maxDiffs + contextStartX, usedSubtractGreen);
            GetResidual(width, height, pw, upperRow, currentRow, maxDiffs, mode, startX, startX + maxX, y, maxQuantization,
                        exact, usedSubtractGreen, pw, residuals);
            // the tile's histogram, then the super-tiles' up to update_up_to_index (one UpdateHisto call site)
            for (int s = 0; s <= updateUpToIndex; ++s)
            {
                int h = s == 0 ? histoArgb : l.AllArgb + (s * kNumPredModes + mode) * HistoSize;
                for (int relativeX = 0; relativeX < maxX; ++relativeX) UpdateHisto(pw, h, (uint)pw[residuals + relativeX]);
            }
        }
    }

    /// <summary>
    /// GetBestPredictorsAndSubSampling's zigzag walk on ONE WORKGROUP (the walk serial, the work inside a tile parallel),
    /// at most maxWork of tiles (SearchTileWork and its pixels each, 4x4 to 64x64; at least one tile) per launch, SearchLaunches launches in all;
    /// pw[SSearchDone] = 1 once every tile is done. Same results as SearchKernel:
    /// threads 0..13 each build one mode's residual histograms (its own scratch); the 14 x 4 (mode, plane) costs
    /// (PredictionCostBias + CombinedShannonEntropy) one a thread into costs[]; thread 0 takes libwebp's first minimum;
    /// the accumulation, the next level's sums and the clears spread over the group. costs: 56 longs + 1.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16", GroupSize = 256)]
    public static void SearchGroupKernel(ArrayView<long> tables, ArrayView<int> argb, ArrayView<int> pw, ArrayView<long> costs,
        ArrayView<int> job, int exact, int maxWork)
    {
        int width = job[Vp8lJob.W], height = job[Vp8lJob.H], minBits = job[Vp8lJob.MinBits], maxBits = job[Vp8lJob.Bits];
        int maxQuantization = job[Vp8lJob.MaxQuant], usedSubtractGreen = job[Vp8lJob.Flags] & Vp8lJob.FlagSubGreen;
        int t = Group.IdxX, g = Group.DimX;
        if (pw[SSearchDone] != 0) return;   // uniform: every thread reads the same value
        var l = new Layout(width, height, minBits, maxBits);
        uint tilesPerRow = (uint)Vp8lStoreGpu.SubSampleSize(width, minBits);
        uint tilesPerCol = (uint)Vp8lStoreGpu.SubSampleSize(height, minBits);
        uint maxSubsamplingIndex = (uint)l.MaxSub;
        int maxTileSize = 1 << (int)maxSubsamplingIndex;
        int lo = maxBits < 4 ? maxBits : 4;
        uint updateUpToIndex = (uint)((lo > minBits ? lo : minBits) - minBits);
        uint tileX = (uint)pw[STileX], tileY = (uint)pw[STileY];
        uint localTileX = (uint)pw[SLocalX], localTileY = (uint)pw[SLocalY];
        uint maxTileX = (uint)pw[SMaxTileX], maxTileY = (uint)pw[SMaxTileY];
        int maxTiles = SearchTiles(maxWork, minBits);
        for (int tt = 0; tt < maxTiles; tt++)
        {
            bool more = tileY < tilesPerCol;
            if (!more) break;
            // ComputeResidualsForTile. Without near-lossless, and exact or no fully transparent pixel in the tile (the
            // non-exact clean-up rewrites only those), every residual depends on the source alone: the 14 modes x 4 planes
            // run as 56 tasks, each counting its plane's histograms (no atomics: a task owns them). Every thread scans the
            // tile itself, so the choice is the same on every thread without a barrier. Otherwise a thread a mode, in order.
            int tStartX = (int)tileX << minBits, tStartY = (int)tileY << minBits;
            int tSize = 1 << minBits;
            int tMaxX = tSize < width - tStartX ? tSize : width - tStartX;
            int tMaxY = tSize < height - tStartY ? tSize : height - tStartY;
            bool sourceOnly = maxQuantization == 1;
            if (sourceOnly & (exact == 0))
            {
                for (int ty = 0; ty < tMaxY; ty++)
                    for (int tx = 0; tx < tMaxX; tx++)
                        if (((uint)argb[(tStartY + ty) * width + tStartX + tx] & kMaskAlpha) == 0) sourceOnly = false;
            }
            if (sourceOnly)
            {
                for (int task = t; task < kNumPredModes * 4; task += g)
                {
                    int mode = task >> 2, plane = task & 3;
                    int shift = 24 - 8 * plane;
                    for (int ty = 0; ty < tMaxY; ty++)
                    {
                        int y = tStartY + ty;
                        for (int tx = 0; tx < tMaxX; tx++)
                        {
                            int x = tStartX + tx;
                            int i = y * width + x;
                            uint pred;
                            if (y == 0) pred = x == 0 ? ArgbBlack : (uint)argb[i - 1];
                            else if (x == 0) pred = (uint)argb[i - width];
                            else pred = Predict(mode, (uint)argb[i - 1], (uint)argb[i - width - 1], (uint)argb[i - width], (uint)argb[i - width + 1]);
                            int bin = (int)((SubPixels((uint)argb[i], pred) >> shift) & 0xff);
                            for (int sl = 0; sl <= (int)updateUpToIndex; ++sl)
                            {
                                int h = l.AllArgb + (sl * kNumPredModes + mode) * HistoSize;
                                ++pw[h + plane * 256 + bin];
                            }
                        }
                    }
                }
            }
            else if (t < kNumPredModes)
                ComputeResidualsForTileMode(argb, pw, l, (int)tileX, (int)tileY, (int)updateUpToIndex, maxQuantization, exact != 0,
                    usedSubtractGreen != 0, t, l.MScratch + t * l.MStride);
            Group.Barrier();
            uint s = 0;
            while (true)
            {
                uint superTileX = tileX >> (int)s;
                uint superTileY = tileY >> (int)s;
                int superTilesPerRow = Vp8lStoreGpu.SubSampleSize(width, minBits + (int)s);
                // GetBestPredictorForTile(s): the (mode, plane) costs. Each task's CombinedShannonEntropy over 256 bins is
                // split over `parts` threads (integer partial sums: the same result in any order), then summed
                int acc = l.Acc + (int)s * HistoSize;
                int parts = g / (kNumPredModes * 4);
                if (parts < 1) parts = 1;
                for (int u = t; u < kNumPredModes * 4 * parts; u += g)
                {
                    int task = u / parts, part = u - task * parts;
                    int mode = task >> 2, plane = task & 3;
                    int histo = l.AllArgb + ((int)s * kNumPredModes + mode) * HistoSize + plane * 256;
                    int binLo = part * 256 / parts, binHi = (part + 1) * 256 / parts;
                    Vp8lEntropyGpu.CombinedShannonEntropyPart(tables, pw, histo, acc + plane * 256, binLo, binHi,
                        out ulong retval, out uint sumX, out uint sumXY);
                    costs[SearchPartAt + 3 * u] = (long)retval;
                    costs[SearchPartAt + 3 * u + 1] = sumX;
                    costs[SearchPartAt + 3 * u + 2] = sumXY;
                }
                Group.Barrier();
                for (int task = t; task < kNumPredModes * 4; task += g)
                {
                    int mode = task >> 2, plane = task & 3;
                    int histo = l.AllArgb + ((int)s * kNumPredModes + mode) * HistoSize + plane * 256;
                    ulong retval = 0;
                    uint sumX = 0, sumXY = 0;
                    for (int part = 0; part < parts; part++)
                    {
                        int u = task * parts + part;
                        retval += (ulong)costs[SearchPartAt + 3 * u];
                        sumX += (uint)costs[SearchPartAt + 3 * u + 1];
                        sumXY += (uint)costs[SearchPartAt + 3 * u + 2];
                    }
                    const ulong kExpValue = 94;
                    costs[task] = PredictionCostBias(pw, histo, 1, kExpValue) +
                                  (long)(Vp8lEntropyGpu.SumsSLog2(tables, sumX, sumXY) - retval);
                }
                Group.Barrier();
                if (t == 0)
                {
                    int modes = pw[SModesAt + (int)s];
                    int ix = (int)superTileY * superTilesPerRow + (int)superTileX;
                    int leftMode = (superTileX > 0) ? (int)(((uint)pw[modes + ix - 1] >> 8) & 0xff) : 0xff;
                    int aboveMode = (superTileY > 0) ? (int)(((uint)pw[modes + ix - superTilesPerRow] >> 8) & 0xff) : 0xff;
                    long bestDiff = long.MaxValue;
                    int bestMode = 0;
                    for (int mode = 0; mode < kNumPredModes; ++mode)
                    {
                        long curDiff = costs[4 * mode] + costs[4 * mode + 1] + costs[4 * mode + 2] + costs[4 * mode + 3];
                        if (mode == leftMode) curDiff -= kSpatialPredictorBias;
                        if (mode == aboveMode) curDiff -= kSpatialPredictorBias;
                        if (curDiff < bestDiff)
                        {
                            bestDiff = curDiff;
                            bestMode = mode;
                        }
                    }
                    pw[modes + ix] = (int)(ArgbBlack | ((uint)bestMode << 8));
                    ++pw[l.PredHistos + (int)s * kNumPredModes + bestMode];
                    costs[kNumPredModes * 4] = bestMode;
                }
                Group.Barrier();
                int best = (int)costs[kNumPredModes * 4];
                int bestHisto = l.AllArgb + ((int)s * kNumPredModes + best) * HistoSize;
                for (int i = t; i < HistoSize; i += g) pw[acc + i] += pw[bestHisto + i];
                if (s == maxSubsamplingIndex) break;
                // update the histograms of the next level if they were not done by ComputeResidualsForTile
                ++s;
                if (s > updateUpToIndex && s <= maxSubsamplingIndex)
                {
                    int src = l.AllArgb + (int)(s - 1) * kNumPredModes * HistoSize;
                    int dst = l.AllArgb + (int)s * kNumPredModes * HistoSize;
                    for (int i = t; i < HistoSize * kNumPredModes; i += g) pw[dst + i] += pw[src + i];
                }
                Group.Barrier();
                // check whether the super-tile is complete
                bool doneX = (tileX == (tilesPerRow - 1)) | ((localTileX + 1) % (1u << (int)s) == 0);
                bool doneY = (tileY == (tilesPerCol - 1)) | ((localTileY + 1) % (1u << (int)s) == 0);
                if (!(doneX & doneY))
                {
                    --s;
                    break;
                }
            }
            Group.Barrier();
            // reset all the histograms used by this tile and the ones that are complete
            int clear = HistoSize * kNumPredModes * (int)(s + 1);
            for (int i = t; i < clear; i += g) pw[l.AllArgb + i] = 0;
            Group.Barrier();
            // go to the next tile: the zigzag (the same on every thread)
            if (s == maxSubsamplingIndex)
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
                uint coordX = localTileX >> (int)s;
                uint coordY = localTileY >> (int)s;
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
                localTileX = coordX << (int)s;
                localTileY = coordY << (int)s;
            }
            tileX = maxTileX * (uint)maxTileSize + localTileX;
            tileY = maxTileY * (uint)maxTileSize + localTileY;
        }
        if (t == 0)
        {
            pw[STileX] = (int)tileX; pw[STileY] = (int)tileY;
            pw[SLocalX] = (int)localTileX; pw[SLocalY] = (int)localTileY;
            pw[SMaxTileX] = (int)maxTileX; pw[SMaxTileY] = (int)maxTileY;
            if (tileY >= tilesPerCol) pw[SSearchDone] = 1;
        }
    }

    /// <summary>
    /// What a tile of <see cref="SearchGroupKernel"/> costs besides its pixels, in pixels: the entropies of its modes' histograms, whatever its size. A rough
    /// figure, for launches of about the same time at every size: on an RX 590 one of 416 tiles took up to 135 ms with small tiles and 295 with large ones.
    /// </summary>
    public const int SearchTileWork = 160;

    /// <summary>Tiles of 1 &lt;&lt; <paramref name="minBits"/> pixels a side that a launch of <see cref="SearchGroupKernel"/> does.</summary>
    private static int SearchTiles(int maxWork, int minBits)
    {
        int tiles = maxWork / (SearchTileWork + (1 << (2 * minBits)));
        return tiles > 1 ? tiles : 1;
    }

    /// <summary>Launches of <see cref="SearchGroupKernel"/> that finish a picture of up to this size, whichever tile size its job has (<paramref name="maxBits"/>: the largest).</summary>
    public static int SearchLaunches(int width, int height, int maxWork, int maxBits)
    {
        int most = 1;
        for (int bits = 2; bits <= maxBits; bits++)
        {
            int tiles = Vp8lStoreGpu.SubSampleSize(width, bits) * Vp8lStoreGpu.SubSampleSize(height, bits), each = SearchTiles(maxWork, bits);
            most = Math.Max(most, (tiles + each - 1) / each);
        }
        return most;
    }

    /// <summary>The search's start (one thread): the modes offsets, the zigzag walk at tile (0, 0); the histograms zeroed before.</summary>
    public static void SearchStartKernel(Index1D _, ArrayView<int> pw, ArrayView<int> job)
    {
        int width = job[Vp8lJob.W], height = job[Vp8lJob.H], minBits = job[Vp8lJob.MinBits], maxBits = job[Vp8lJob.Bits];
        var l = new Layout(width, height, minBits, maxBits);
        for (int s = 0; s <= l.MaxSub; s++) pw[SModesAt + s] = l.ModesOf(s);
        pw[STileX] = 0; pw[STileY] = 0; pw[SLocalX] = 0; pw[SLocalY] = 0; pw[SMaxTileX] = 0; pw[SMaxTileY] = 0;
        pw[SSearchDone] = 0;
    }

    /// <summary>
    /// GetBestPredictorsAndSubSampling's zigzag walk over at most maxTiles tiles per launch (one thread); pw[SSearchDone] = 1
    /// once every tile is done.
    /// </summary>
    public static void SearchKernel(Index1D _, ArrayView<long> tables, ArrayView<int> argb, ArrayView<int> pw, ArrayView<int> job,
        int exact, int maxTiles)
    {
        int width = job[Vp8lJob.W], height = job[Vp8lJob.H], minBits = job[Vp8lJob.MinBits], maxBits = job[Vp8lJob.Bits];
        int maxQuantization = job[Vp8lJob.MaxQuant], usedSubtractGreen = job[Vp8lJob.Flags] & Vp8lJob.FlagSubGreen;
        if (pw[SSearchDone] != 0) return;
        var l = new Layout(width, height, minBits, maxBits);
        uint tilesPerRow = (uint)Vp8lStoreGpu.SubSampleSize(width, minBits);
        uint tilesPerCol = (uint)Vp8lStoreGpu.SubSampleSize(height, minBits);
        uint maxSubsamplingIndex = (uint)l.MaxSub;
        int maxTileSize = 1 << (int)maxSubsamplingIndex;
        int lo = maxBits < 4 ? maxBits : 4;
        uint updateUpToIndex = (uint)((lo > minBits ? lo : minBits) - minBits);
        uint tileX = (uint)pw[STileX], tileY = (uint)pw[STileY];
        uint localTileX = (uint)pw[SLocalX], localTileY = (uint)pw[SLocalY];
        uint maxTileX = (uint)pw[SMaxTileX], maxTileY = (uint)pw[SMaxTileY];
        for (int t = 0; t < maxTiles && tileY < tilesPerCol; t++)
        {
            ComputeResidualsForTile(argb, pw, l, (int)tileX, (int)tileY, (int)updateUpToIndex, maxQuantization, exact != 0,
                                    usedSubtractGreen != 0);
            uint s = 0;
            while (true)
            {
                uint superTileX = tileX >> (int)s;
                uint superTileY = tileY >> (int)s;
                int superTilesPerRow = Vp8lStoreGpu.SubSampleSize(width, minBits + (int)s);
                GetBestPredictorForTile(tables, pw, l, (int)s, (int)superTileX, (int)superTileY, superTilesPerRow);
                if (s == maxSubsamplingIndex) break;
                // update the histograms of the next level if they were not done by ComputeResidualsForTile
                ++s;
                if (s > updateUpToIndex && s <= maxSubsamplingIndex)
                {
                    int src = l.AllArgb + (int)(s - 1) * kNumPredModes * HistoSize;
                    int dst = l.AllArgb + (int)s * kNumPredModes * HistoSize;
                    for (int i = 0; i < HistoSize * kNumPredModes; ++i) pw[dst + i] += pw[src + i];
                }
                // check whether the super-tile is complete
                if (!((tileX == (tilesPerRow - 1) || (localTileX + 1) % (1u << (int)s) == 0) &&
                      (tileY == (tilesPerCol - 1) || (localTileY + 1) % (1u << (int)s) == 0)))
                {
                    --s;
                    break;
                }
            }
            // reset all the histograms used by this tile and the ones that are complete
            int clear = HistoSize * kNumPredModes * (int)(s + 1);
            for (int i = 0; i < clear; i++) pw[l.AllArgb + i] = 0;
            // go to the next tile: the zigzag
            if (s == maxSubsamplingIndex)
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
                uint coordX = localTileX >> (int)s;
                uint coordY = localTileY >> (int)s;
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
                        // z traversal
                        ++coordY;
                        --coordX;
                    }
                }
                localTileX = coordX << (int)s;
                localTileY = coordY << (int)s;
            }
            tileX = maxTileX * (uint)maxTileSize + localTileX;
            tileY = maxTileY * (uint)maxTileSize + localTileY;
        }
        pw[STileX] = (int)tileX; pw[STileY] = (int)tileY;
        pw[SLocalX] = (int)localTileX; pw[SLocalY] = (int)localTileY;
        pw[SMaxTileX] = (int)maxTileX; pw[SMaxTileY] = (int)maxTileY;
        if (tileY >= tilesPerCol) pw[SSearchDone] = 1;
    }

    /// <summary>
    /// The search's end (one thread): the subsampling with the lowest cost (the predictor and accumulated entropies), its
    /// modes image copied into image and VP8LOptimizeSampling'd; the chosen bits into pw[SBestBits].
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D _, ArrayView<long> tables, ArrayView<int> pw, ArrayView<int> job, ArrayView<int> image)
    {
        int width = job[Vp8lJob.W], height = job[Vp8lJob.H], minBits = job[Vp8lJob.MinBits], maxBits = job[Vp8lJob.Bits];
        var l = new Layout(width, height, minBits, maxBits);
        long bestCost = long.MaxValue;
        int bestBits = 0, bestSub = 0;
        for (int s = 0; s <= l.MaxSub; ++s)
        {
            int accumulated = l.Acc + s * HistoSize;
            // the predictor histogram's entropy, then the 4 planes' (one ShannonEntropy call site)
            long cost = 0;
            for (int part = 0; part < 5; ++part)
            {
                bool pred = part == 0;
                cost += (long)Vp8lEntropyGpu.ShannonEntropy(tables, pw, pred ? l.PredHistos + s * kNumPredModes : accumulated + (part - 1) * 256,
                    pred ? kNumPredModes : 256);
            }
            if (cost < bestCost)
            {
                bestCost = cost;
                bestBits = minBits + s;
                bestSub = s;
            }
        }
        int n = Vp8lStoreGpu.SubSampleSize(width, bestBits) * Vp8lStoreGpu.SubSampleSize(height, bestBits);
        int src = pw[SModesAt + bestSub];
        for (int i = 0; i < n; i++) image[i] = pw[src + i];
        pw[SBestBits] = Vp8lAnalyzeGpu.OptimizeSampling(image, width, height, bestBits, MaxTransformBits);
    }

    /// <summary>VP8LResidualImage's low-effort modes (one thread an entry): every tile predicts with mode 11 at maxBits.</summary>
    public static void LowEffortModesKernel(Index1D i, ArrayView<int> image, ArrayView<int> pw, ArrayView<int> job)
    {
        int maxBits = job[Vp8lJob.Bits];
        if (i >= Vp8lStoreGpu.SubSampleSize(job[Vp8lJob.W], maxBits) * Vp8lStoreGpu.SubSampleSize(job[Vp8lJob.H], maxBits)) return;
        image[i] = unchecked((int)(ArgbBlack | ((uint)PredLowEffort << 8)));
        if (i == 0) pw[SBestBits] = maxBits;
    }

    /// <summary>The chosen predictor bits (pw[SBestBits]) into out[0] (one thread).</summary>
    public static void BestBitsKernel(Index1D _, ArrayView<int> pw, ArrayView<int> outv) => outv[0] = pw[SBestBits];

    // ------------------------------------------------------------------ CopyImageWithPrediction

    /// <summary>
    /// CopyImageWithPrediction where libwebp never rewrites a source pixel (low effort, or exact without near-lossless):
    /// every residual depends on the original picture alone, so one thread a pixel, src to dst. libwebp's row copies hold
    /// width + 1 pixels, so the top-right of a row's last pixel is the next row's first: plain linear indexing. The chosen
    /// bits are pw[SBestBits] (mode 11 everywhere at low effort).
    /// </summary>
    public static void ResidualsParallelKernel(Index1D i, ArrayView<int> src, ArrayView<int> dst, ArrayView<int> image,
        ArrayView<int> pw, ArrayView<int> job, int lowEffort)
    {
        int width = job[Vp8lJob.W];
        if (i >= width * job[Vp8lJob.H]) return;
        int y = i / width, x = i - y * width;
        uint pred;
        if (y == 0) pred = x == 0 ? ArgbBlack : (uint)src[i - 1];   // PredictorSub0, then PredictorSub1 along row 0
        else if (x == 0) pred = (uint)src[i - width];                 // PredictorSub2
        else
        {
            int mode = PredLowEffort;
            if (lowEffort == 0)
            {
                int bits = pw[SBestBits];
                int tilesPerRow = Vp8lStoreGpu.SubSampleSize(width, bits);
                mode = (int)(((uint)image[(y >> bits) * tilesPerRow + (x >> bits)] >> 8) & 0xff);
            }
            pred = Predict(mode, (uint)src[i - 1], (uint)src[i - width - 1], (uint)src[i - width], (uint)src[i - width + 1]);
        }
        dst[i] = (int)SubPixels((uint)src[i], pred);
    }

    /// <summary>CopyImageWithPrediction's start (one thread).</summary>
    public static void CopyStartKernel(Index1D _, ArrayView<int> pw, ArrayView<int> job)
    {
        int width = job[Vp8lJob.W], height = job[Vp8lJob.H], minBits = job[Vp8lJob.MinBits], maxBits = job[Vp8lJob.Bits];
        var l = new Layout(width, height, minBits, maxBits);
        pw[SCopyY] = 0;
        pw[SUpper] = l.Scratch;
        pw[SCurrent] = l.Scratch + width + 1;
        pw[SCurMd] = l.MaxDiffs;
        pw[SLowMd] = l.MaxDiffs + width;
    }

    /// <summary>
    /// CopyImageWithPrediction over rows [pw[SCopyY], + maxRows) (one thread): argb's rows become their residuals with the
    /// chosen modes (image at bits = pw[SBestBits]). Not for low effort: its residuals never rewrite a source pixel, so
    /// ResidualsParallelKernel computes them.
    /// </summary>
    public static void CopyKernel(Index1D _, ArrayView<int> argb, ArrayView<int> pw, ArrayView<int> image, ArrayView<int> job,
        int exact, int maxRows)
    {
        int width = job[Vp8lJob.W], height = job[Vp8lJob.H];
        int maxQuantization = job[Vp8lJob.MaxQuant], usedSubtractGreen = job[Vp8lJob.Flags] & Vp8lJob.FlagSubGreen;
        int bits = pw[SBestBits];
        int tilesPerRow = Vp8lStoreGpu.SubSampleSize(width, bits);
        int y = pw[SCopyY];
        int upperRow = pw[SUpper], currentRow = pw[SCurrent];
        int currentMaxDiffs = pw[SCurMd], lowerMaxDiffs = pw[SLowMd];
        int stop = y + maxRows;
        for (; y < height && y < stop; ++y)
        {
            int tmp32 = upperRow;
            upperRow = currentRow;
            currentRow = tmp32;
            int copy = width + ((y + 1 < height) ? 1 : 0);
            for (int k = 0; k < copy; k++) pw[currentRow + k] = argb[y * width + k];
            if (maxQuantization > 1)
            {
                // compute max_diffs for the lower row now, because that needs the contents of argb for the current
                // row, which we will overwrite with residuals before proceeding with the next row
                int tmp8 = currentMaxDiffs;
                currentMaxDiffs = lowerMaxDiffs;
                lowerMaxDiffs = tmp8;
                if (y + 2 < height) MaxDiffsForRow(width, width, argb, (y + 1) * width, pw, lowerMaxDiffs, usedSubtractGreen != 0);
            }
            for (int x = 0; x < width;)
            {
                int mode = (int)(((uint)image[(y >> bits) * tilesPerRow + (x >> bits)] >> 8) & 0xff);
                int xEnd = x + (1 << bits);
                if (xEnd > width) xEnd = width;
                GetResidual(width, height, pw, upperRow, currentRow, currentMaxDiffs, mode, x, xEnd, y, maxQuantization,
                            exact != 0, usedSubtractGreen != 0, argb, y * width + x);
                x = xEnd;
            }
        }
        pw[SCopyY] = y;
        pw[SUpper] = upperRow;
        pw[SCurrent] = currentRow;
        pw[SCurMd] = currentMaxDiffs;
        pw[SLowMd] = lowerMaxDiffs;
    }
}

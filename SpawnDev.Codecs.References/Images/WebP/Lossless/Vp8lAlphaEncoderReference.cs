// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0's alpha-plane (ALPH chunk)
// encoder, BSD licence, see NOTICE.md: src/enc/alpha_enc.c (CompressAlphaJob's option mapping, EncodeAlpha,
// ApplyFiltersAndEncode, GetFilterMap, GetNumColors, EncodeAlphaInternal, EncodeLossless), src/utils/quant_levels_utils.c
// (QuantizeLevels, the alpha_quality < 100 level reduction), src/utils/filters_utils.c (WebPEstimateBestFilter) and the C
// filters of src/dsp/filters.c (HorizontalFilter_C, VerticalFilter_C, GradientFilter_C), WebPDispatchAlphaToGreen_C, on
// top of the VP8L encoder port in this folder. Every WebPConfig alpha option: alpha_quality 0..100, alpha_filtering 0
// (none) / 1 (fast) / 2 (best), alpha_compression 0 (raw) / 1 (lossless), effort level = config->method. The goal is the
// BYTE-IDENTICAL ALPH payload libwebp writes (header byte + headerless VP8L stream, or the raw plane when compression does
// not win or is off).

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

/// <summary>CPU reference of libwebp's ALPH payload encoder (bit-exact port).</summary>
public static class Vp8lAlphaEncoderReference
{
    private const int WEBP_FILTER_NONE = 0, WEBP_FILTER_HORIZONTAL = 1, WEBP_FILTER_VERTICAL = 2, WEBP_FILTER_GRADIENT = 3,
                      WEBP_FILTER_LAST = 4, WEBP_FILTER_BEST = 5, WEBP_FILTER_FAST = 6;
    private const int ALPHA_NO_COMPRESSION = 0, ALPHA_LOSSLESS_COMPRESSION = 1;
    private const uint FILTER_TRY_NONE = 1u << WEBP_FILTER_NONE;
    private const uint FILTER_TRY_ALL = (1u << WEBP_FILTER_LAST) - 1;

    /// <summary>
    /// The ALPH chunk payload libwebp 1.6.0 writes for an alpha plane with alpha_quality 100, alpha_filtering 1 (fast) and
    /// alpha_compression 1, at effort level 'method' (0..6).
    /// </summary>
    /// <param name="plane">width * height alpha bytes, row-major.</param>
    /// <param name="width">Plane width.</param>
    /// <param name="height">Plane height.</param>
    /// <param name="method">libwebp config->method (0..6).</param>
    /// <returns>Header byte followed by the compressed (or raw) data.</returns>
    public static byte[] EncodeAlph(byte[] plane, int width, int height, int method) =>
        EncodeAlph(plane, width, height, method, 100, 1, 1);

    /// <summary>
    /// The ALPH chunk payload libwebp 1.6.0 writes for an alpha plane with the given WebPConfig alpha options
    /// (CompressAlphaJob), at effort level 'method' (config->method, 0..6).
    /// </summary>
    /// <param name="plane">width * height alpha bytes, row-major.</param>
    /// <param name="width">Plane width.</param>
    /// <param name="height">Plane height.</param>
    /// <param name="method">libwebp config->method (0..6).</param>
    /// <param name="alphaQuality">config->alpha_quality (0..100; below 100 the levels are reduced by QuantizeLevels).</param>
    /// <param name="alphaFiltering">config->alpha_filtering: 0 none, 1 fast, 2 (or more) best.</param>
    /// <param name="alphaCompression">config->alpha_compression: 0 raw, 1 lossless.</param>
    /// <returns>Header byte followed by the compressed (or raw) data.</returns>
    public static byte[] EncodeAlph(byte[] plane, int width, int height, int method, int alphaQuality, int alphaFiltering,
                                    int alphaCompression)
    {
        if (width <= 0 || height <= 0 || plane.Length < width * height) throw new ArgumentException("bad plane size");
        if (method < 0 || method > 6) throw new ArgumentOutOfRangeException(nameof(method));
        if (alphaFiltering < 0) throw new ArgumentOutOfRangeException(nameof(alphaFiltering));
        // CompressAlphaJob.
        int filter = (alphaFiltering == 0) ? WEBP_FILTER_NONE : (alphaFiltering == 1) ? WEBP_FILTER_FAST : WEBP_FILTER_BEST;
        return EncodeAlpha(plane, width, height, alphaQuality, alphaCompression, filter, method);
    }

    /// <summary>EncodeAlpha.</summary>
    private static byte[] EncodeAlpha(byte[] alpha, int width, int height, int quality, int method, int filter, int effortLevel)
    {
        int dataSize = width * height;
        bool reduceLevels = quality < 100;
        if (quality < 0 || quality > 100) throw new ArgumentOutOfRangeException(nameof(quality));
        if (method < ALPHA_NO_COMPRESSION || method > ALPHA_LOSSLESS_COMPRESSION) throw new ArgumentOutOfRangeException(nameof(method));
        if (method == ALPHA_NO_COMPRESSION) filter = WEBP_FILTER_NONE; // filtering makes no impact on the raw size
        byte[] quantAlpha = new byte[dataSize];
        Array.Copy(alpha, quantAlpha, dataSize); // WebPCopyPlane
        if (reduceLevels)
        {
            // Quality [0, 70] -> levels [2, 16], ]70, 100] -> ]16, 256].
            int alphaLevels = (quality <= 70) ? (2 + quality / 5) : (16 + (quality - 70) * 8);
            QuantizeLevels(quantAlpha, width, height, alphaLevels, out _);
        }
        return ApplyFiltersAndEncode(quantAlpha, width, height, dataSize, method, filter, reduceLevels, effortLevel);
    }

    // ------------------------------------------------------------------ quant_levels_utils.c

    /// <summary>QuantizeLevels: k-means (at most 6 iterations, doubles) of the plane's values into num_levels levels, the
    /// minimum and maximum kept; the plane is remapped in place.</summary>
    private static void QuantizeLevels(byte[] data, int width, int height, int numLevels, out ulong sse)
    {
        const int NUM_SYMBOLS = 256;
        const int MAX_ITER = 6;
        const double ERROR_THRESHOLD = 1e-4;
        int[] freq = new int[NUM_SYMBOLS];
        int[] qLevel = new int[NUM_SYMBOLS];
        double[] invQLevel = new double[NUM_SYMBOLS];
        int minS = 255, maxS = 0;
        int dataSize = height * width;
        int numLevelsIn;
        double lastErr = 1.0e38, err = 0.0;
        double errThreshold = ERROR_THRESHOLD * dataSize;
        if (numLevels < 2 || numLevels > 256) throw new ArgumentOutOfRangeException(nameof(numLevels));

        numLevelsIn = 0;
        for (int n = 0; n < dataSize; ++n)
        {
            numLevelsIn += (freq[data[n]] == 0) ? 1 : 0;
            if (minS > data[n]) minS = data[n];
            if (maxS < data[n]) maxS = data[n];
            ++freq[data[n]];
        }

        if (numLevelsIn > numLevels)
        {
            // Start with uniformly spread centroids.
            for (int i = 0; i < numLevels; ++i) invQLevel[i] = minS + (double)(maxS - minS) * i / (numLevels - 1);

            // Fixed values. Won't be changed.
            qLevel[minS] = 0;
            qLevel[maxS] = numLevels - 1;

            // k-Means iterations.
            for (int iter = 0; iter < MAX_ITER; ++iter)
            {
                double[] qSum = new double[NUM_SYMBOLS];
                double[] qCount = new double[NUM_SYMBOLS];
                int slot = 0;
                // Assign classes to representatives.
                for (int s = minS; s <= maxS; ++s)
                {
                    while (slot < numLevels - 1 && 2 * s > invQLevel[slot] + invQLevel[slot + 1]) ++slot;
                    if (freq[s] > 0)
                    {
                        qSum[slot] += s * freq[s];
                        qCount[slot] += freq[s];
                    }
                    qLevel[s] = slot;
                }
                // Assign new representatives to classes.
                if (numLevels > 2)
                {
                    for (slot = 1; slot < numLevels - 1; ++slot)
                    {
                        double count = qCount[slot];
                        if (count > 0.0) invQLevel[slot] = qSum[slot] / count;
                    }
                }
                // Compute convergence error.
                err = 0.0;
                for (int s = minS; s <= maxS; ++s)
                {
                    double error = s - invQLevel[qLevel[s]];
                    err += freq[s] * error * error;
                }
                // Stop as soon as the error is no longer improving.
                if (lastErr - err < errThreshold) break;
                lastErr = err;
            }

            // Remap the alpha plane to quantized values.
            byte[] map = new byte[NUM_SYMBOLS];
            for (int s = minS; s <= maxS; ++s)
            {
                int slot = qLevel[s];
                map[s] = (byte)(invQLevel[slot] + .5);
            }
            for (int n = 0; n < dataSize; ++n) data[n] = map[data[n]];
        }
        sse = (ulong)err;
    }

    /// <summary>GetNumColors.</summary>
    private static int GetNumColors(byte[] data, int width, int height, int stride)
    {
        int colors = 0;
        byte[] color = new byte[256];
        for (int j = 0; j < height; ++j)
        {
            int p = j * stride;
            for (int i = 0; i < width; ++i) color[data[p + i]] = 1;
        }
        for (int j = 0; j < 256; ++j)
        {
            if (color[j] > 0) ++colors;
        }
        return colors;
    }

    /// <summary>GetFilterMap.</summary>
    private static uint GetFilterMap(byte[] alpha, int width, int height, int filter, int effortLevel)
    {
        uint bitMap = 0u;
        if (filter == WEBP_FILTER_FAST)
        {
            bool tryFilterNone = effortLevel > 3;
            const int kMinColorsForFilterNone = 16;
            const int kMaxColorsForFilterNone = 192;
            int numColors = GetNumColors(alpha, width, height, width);
            filter = (numColors <= kMinColorsForFilterNone) ? WEBP_FILTER_NONE : EstimateBestFilter(alpha, width, height, width);
            bitMap |= 1u << filter;
            if (tryFilterNone || numColors > kMaxColorsForFilterNone) bitMap |= FILTER_TRY_NONE;
        }
        else if (filter == WEBP_FILTER_NONE)
        {
            bitMap = FILTER_TRY_NONE;
        }
        else
        {
            bitMap = FILTER_TRY_ALL;
        }
        return bitMap;
    }

    /// <summary>ApplyFiltersAndEncode: keeps the strictly smaller trial.</summary>
    private static byte[] ApplyFiltersAndEncode(byte[] alpha, int width, int height, int dataSize, int method, int filter,
                                                bool reduceLevels, int effortLevel)
    {
        uint tryMap = GetFilterMap(alpha, width, height, filter, effortLevel);
        byte[]? best = null;
        ulong bestScore = uint.MaxValue; // (size_t)~0U
        if (tryMap != FILTER_TRY_NONE)
        {
            byte[] filteredAlpha = new byte[dataSize];
            for (filter = WEBP_FILTER_NONE; tryMap != 0; ++filter, tryMap >>= 1)
            {
                if ((tryMap & 1) != 0)
                {
                    byte[] trial = EncodeAlphaInternal(alpha, width, height, method, filter, reduceLevels, effortLevel,
                                                       filteredAlpha);
                    if ((ulong)trial.Length < bestScore)
                    {
                        best = trial;
                        bestScore = (ulong)trial.Length;
                    }
                }
            }
        }
        else
        {
            best = EncodeAlphaInternal(alpha, width, height, method, WEBP_FILTER_NONE, reduceLevels, effortLevel, null);
        }
        return best!;
    }

    /// <summary>EncodeAlphaInternal: returns the trial's bytes (header + data); its length is the trial score.</summary>
    private static byte[] EncodeAlphaInternal(byte[] data, int width, int height, int method, int filter, bool reduceLevels,
                                              int effortLevel, byte[]? tmpAlpha)
    {
        byte[] alphaSrc;
        int dataSize = width * height;
        byte[]? output = null;
        int outputSize = 0;

        if (filter != WEBP_FILTER_NONE)
        {
            ApplyFilter(filter, data, width, height, width, tmpAlpha!);
            alphaSrc = tmpAlpha!;
        }
        else
        {
            alphaSrc = data;
        }

        if (method != ALPHA_NO_COMPRESSION)
        {
            var tmpBw = new Vp8lBitWriter();
            EncodeLossless(alphaSrc, width, height, effortLevel, !reduceLevels, tmpBw);
            output = tmpBw.Finish();
            outputSize = output.Length;
            if (outputSize > dataSize) method = ALPHA_NO_COMPRESSION;
        }

        if (method == ALPHA_NO_COMPRESSION)
        {
            output = alphaSrc;
            outputSize = dataSize;
        }

        byte header = (byte)(method | (filter << 2));
        if (reduceLevels) header |= 1 << 4; // ALPHA_PREPROCESSED_LEVELS

        byte[] result = new byte[1 + outputSize];
        result[0] = header;
        Array.Copy(output!, 0, result, 1, outputSize);
        return result;
    }

    /// <summary>EncodeLossless: green-only ARGB picture through VP8LEncodeStream (lossless, exact, method = effort,
    /// quality = (use_quality_100 &amp;&amp; effort == 6) ? 100 : 8 * effort), no VP8L header.</summary>
    private static void EncodeLossless(byte[] data, int width, int height, int effortLevel, bool useQuality100, Vp8lBitWriter bw)
    {
        uint[] argb = new uint[width * height];
        // WebPDispatchAlphaToGreen_C: A/R/B channels zero'd.
        for (int j = 0; j < height; ++j)
        {
            for (int i = 0; i < width; ++i) argb[j * width + i] = (uint)data[j * width + i] << 8;
        }
        float quality = (useQuality100 && effortLevel == 6) ? 100f : 8f * effortLevel;
        Vp8lEncoderReference.EncodeStream(quality, effortLevel, width, height, argb, bw);
    }

    // ------------------------------------------------------------------ filters_utils.c / dsp/filters.c

    private static int GradientPredictor(byte a, byte b, byte c)
    {
        int g = a + b - c;
        return ((g & ~0xff) == 0) ? g : (g < 0) ? 0 : 255;
    }

    /// <summary>WebPEstimateBestFilter.</summary>
    private static int EstimateBestFilter(byte[] data, int width, int height, int stride)
    {
        const int SMAX = 16;
        int[,] bins = new int[WEBP_FILTER_LAST, SMAX];
        for (int j = 2; j < height - 1; j += 2)
        {
            int p = j * stride;
            int mean = data[p];
            for (int i = 2; i < width - 1; i += 2)
            {
                int diff0 = Math.Abs(data[p + i] - mean) >> 4;
                int diff1 = Math.Abs(data[p + i] - data[p + i - 1]) >> 4;
                int diff2 = Math.Abs(data[p + i] - data[p + i - width]) >> 4;
                int gradPred = GradientPredictor(data[p + i - 1], data[p + i - width], data[p + i - width - 1]);
                int diff3 = Math.Abs(data[p + i] - gradPred) >> 4;
                bins[WEBP_FILTER_NONE, diff0] = 1;
                bins[WEBP_FILTER_HORIZONTAL, diff1] = 1;
                bins[WEBP_FILTER_VERTICAL, diff2] = 1;
                bins[WEBP_FILTER_GRADIENT, diff3] = 1;
                mean = (3 * mean + data[p + i] + 2) >> 2;
            }
        }
        int bestFilter = WEBP_FILTER_NONE;
        int bestScore = 0x7fffffff;
        for (int filter = WEBP_FILTER_NONE; filter < WEBP_FILTER_LAST; ++filter)
        {
            int score = 0;
            for (int i = 0; i < SMAX; ++i)
            {
                if (bins[filter, i] > 0) score += i;
            }
            if (score < bestScore)
            {
                bestScore = score;
                bestFilter = filter;
            }
        }
        return bestFilter;
    }

    /// <summary>PredictLine_C.</summary>
    private static void PredictLine(byte[] src, int s, byte[] pred, int p, byte[] dst, int d, int length)
    {
        for (int i = 0; i < length; ++i) dst[d + i] = (byte)(src[s + i] - pred[p + i]);
    }

    /// <summary>WebPFilters[filter] (HorizontalFilter_C, VerticalFilter_C, GradientFilter_C).</summary>
    private static void ApplyFilter(int filter, byte[] input, int width, int height, int stride, byte[] output)
    {
        int preds = 0, inp = 0, outp = 0;
        switch (filter)
        {
            case WEBP_FILTER_HORIZONTAL:
                output[0] = input[0];
                PredictLine(input, inp + 1, input, preds, output, outp + 1, width - 1);
                preds += stride; inp += stride; outp += stride;
                for (int row = 1; row < height; ++row)
                {
                    PredictLine(input, inp, input, preds - stride, output, outp, 1);
                    PredictLine(input, inp + 1, input, preds, output, outp + 1, width - 1);
                    preds += stride; inp += stride; outp += stride;
                }
                break;
            case WEBP_FILTER_VERTICAL:
                output[0] = input[0];
                PredictLine(input, inp + 1, input, preds, output, outp + 1, width - 1);
                inp += stride; outp += stride;
                for (int row = 1; row < height; ++row)
                {
                    PredictLine(input, inp, input, preds, output, outp, width);
                    preds += stride; inp += stride; outp += stride;
                }
                break;
            case WEBP_FILTER_GRADIENT:
                output[0] = input[0];
                PredictLine(input, inp + 1, input, preds, output, outp + 1, width - 1);
                preds += stride; inp += stride; outp += stride;
                for (int row = 1; row < height; ++row)
                {
                    PredictLine(input, inp, input, preds - stride, output, outp, 1);
                    for (int w = 1; w < width; ++w)
                    {
                        int pred = GradientPredictor(input[preds + w - 1], input[preds + w - stride], input[preds + w - stride - 1]);
                        output[outp + w] = (byte)(input[inp + w] - pred);
                    }
                    preds += stride; inp += stride; outp += stride;
                }
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(filter));
        }
    }
}

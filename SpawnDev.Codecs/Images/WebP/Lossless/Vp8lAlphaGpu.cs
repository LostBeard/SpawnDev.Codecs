// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's ALPH preprocessing on the accelerator (BSD, see NOTICE.md: src/utils/quant_levels_utils.c QuantizeLevels,
// the alpha_quality < 100 level reduction; src/dsp/filters.c HorizontalFilter_C / VerticalFilter_C / GradientFilter_C;
// WebPDispatchAlphaToGreen_C), as the CPU reference (Vp8lAlphaEncoderReference) has it.
//
// The plane is widened to ints first (one thread a sample: a byte write would share its word with three other threads).
// QuantizeLevels: the value counts (atomics, they commute), the k-means in doubles on one thread exactly as the C orders its
// arithmetic (CUDA doubles are IEEE; WebGPU / WebGL need F64EmulationMode.Ieee), the remap one thread a sample. The filter
// and the green dispatch are one thread a sample.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's ALPH level reduction, filters and green dispatch as accelerator kernels.</summary>
internal static class Vp8lAlphaGpu
{
    /// <summary>The quantization buffer (ints, zeroed before the counts): freq[256], q_level / map[256], then the flag and the levels.</summary>
    public const int QuantInts = 512 + 2;
    private const int QFreq = 0, QMap = 256, QRemap = 512;

    /// <summary>The doubles QuantizeLevels needs: inv_q_level[256], q_sum[256], q_count[256].</summary>
    public const int QuantDoubles = 3 * 256;
    private const int DInv = 0, DSum = 256, DCount = 512;

    /// <summary>The plane widened to ints (one thread a sample).</summary>
    public static void WidenKernel(Index1D i, ArrayView<byte> plane, ArrayView<int> outv) => outv[i] = plane[i];

    /// <summary>QuantizeLevels' value counts (one thread a sample).</summary>
    public static void QuantCountKernel(Index1D i, ArrayView<int> plane, ArrayView<int> q) => Atomic.Add(ref q[QFreq + plane[i]], 1);

    /// <summary>
    /// QuantizeLevels' k-means (one thread): at most 6 iterations from uniformly spread centroids, the minimum and maximum
    /// fixed, stopping once the error stops improving by 1e-4 a sample; the value map into q[256..512) and q[512] = 1 when
    /// the plane has more values than numLevels (else it is left alone).
    /// </summary>
    public static void QuantizeKernel(Index1D _, ArrayView<int> q, ArrayView<double> d, int dataSize, int numLevels)
    {
        const int MaxIter = 6;
        const double ErrorThreshold = 1e-4;
        int minS = 255, maxS = 0, numLevelsIn = 0;
        for (int s = 0; s < 256; s++)
        {
            if (q[QFreq + s] == 0) continue;
            numLevelsIn++;
            if (minS > s) minS = s;
            if (maxS < s) maxS = s;
        }
        q[QRemap] = 0;
        if (numLevelsIn <= numLevels) return;
        double lastErr = 1.0e38, err;
        double errThreshold = ErrorThreshold * dataSize;
        // start with uniformly spread centroids
        for (int i = 0; i < numLevels; ++i) d[DInv + i] = minS + (double)(maxS - minS) * i / (numLevels - 1);
        for (int s = 0; s < 256; s++) q[QMap + s] = 0;
        // fixed values, won't be changed
        q[QMap + minS] = 0;
        q[QMap + maxS] = numLevels - 1;
        // k-Means iterations
        for (int iter = 0; iter < MaxIter; ++iter)
        {
            for (int i = 0; i < 256; i++)
            {
                d[DSum + i] = 0.0;
                d[DCount + i] = 0.0;
            }
            int slot = 0;
            // assign classes to representatives
            for (int s = minS; s <= maxS; ++s)
            {
                while (slot < numLevels - 1 && 2 * s > d[DInv + slot] + d[DInv + slot + 1]) ++slot;
                int f = q[QFreq + s];
                if (f > 0)
                {
                    d[DSum + slot] += s * f;
                    d[DCount + slot] += f;
                }
                q[QMap + s] = slot;
            }
            // assign new representatives to classes
            if (numLevels > 2)
            {
                for (slot = 1; slot < numLevels - 1; ++slot)
                {
                    double count = d[DCount + slot];
                    if (count > 0.0) d[DInv + slot] = d[DSum + slot] / count;
                }
            }
            // compute convergence error
            err = 0.0;
            for (int s = minS; s <= maxS; ++s)
            {
                double error = s - d[DInv + q[QMap + s]];
                err += q[QFreq + s] * error * error;
            }
            // stop as soon as the error is no longer improving
            if (lastErr - err < errThreshold) break;
            lastErr = err;
        }
        // the value map: each value to its class's representative
        for (int s = minS; s <= maxS; ++s) q[QMap + s] = (int)(d[DInv + q[QMap + s]] + .5);
        q[QRemap] = 1;
    }

    /// <summary>QuantizeLevels' remap (one thread a sample), when the k-means ran.</summary>
    public static void QuantRemapKernel(Index1D i, ArrayView<int> plane, ArrayView<int> q)
    {
        if (q[QRemap] != 0) plane[i] = q[QMap + plane[i]];
    }

    private static int GradientPredictor(int a, int b, int c)
    {
        int g = a + b - c;
        return ((g & ~0xff) == 0) ? g : (g < 0) ? 0 : 255;
    }

    /// <summary>The prediction libwebp's filter (0 none, 1 horizontal, 2 vertical, 3 gradient) makes for sample (x, y).</summary>
    public static int Prediction(ArrayView<int> p, int x, int y, int w, int filter)
    {
        int i = y * w + x;
        if (filter == 0 || (x == 0 && y == 0)) return 0;
        if (y == 0) return p[i - 1];   // the first row predicts from the left in every filter
        if (x == 0) return p[i - w];   // the first column from above
        if (filter == 1) return p[i - 1];
        if (filter == 2) return p[i - w];
        return GradientPredictor(p[i - 1], p[i - w], p[i - w - 1]);
    }

    /// <summary>
    /// The filtered plane dispatched to green (WebPDispatchAlphaToGreen_C: alpha, red and blue 0), one thread a sample; the
    /// filtered samples also into filtered (the raw ALPH payload when compression does not pay).
    /// </summary>
    public static void FilterToGreenKernel(Index1D i, ArrayView<int> plane, ArrayView<int> argb, ArrayView<int> filtered, int w, int filter)
    {
        int y = i / w, x = i - y * w;
        int r = (plane[i] - Prediction(plane, x, y, w, filter)) & 0xff;
        argb[i] = r << 8;
        filtered[i] = r;
    }

    // ------------------------------------------------------------------ GetFilterMap (alpha_filtering fast)

    /// <summary>The filter-choice buffer: presence flags of the scaled differences per filter (4 x 16), of the values (256).</summary>
    public const int FilterBinsInts = 4 * 16 + 256;
    private const int BColors = 4 * 16;

    /// <summary>The rows WebPEstimateBestFilter samples: j = 2, 4, ... while j &lt; height - 1.</summary>
    public static int FilterSampleRows(int height) => height > 2 ? (height - 2) / 2 : 0;

    /// <summary>
    /// WebPEstimateBestFilter's flags (one thread a sampled row: every other pixel, the row's running mean) then GetNumColors'
    /// presence flags (one thread a row): FilterSampleRows(height) + height threads; the buffer zeroed before. Every store
    /// writes 1, so threads that meet on a flag agree.
    /// </summary>
    public static void FilterBinsKernel(Index1D index, ArrayView<int> plane, ArrayView<int> bins, int w, int h)
    {
        int sampleRows = FilterSampleRows(h);
        if (index < sampleRows)
        {
            int p = (2 + 2 * index) * w;
            int mean = plane[p];
            for (int i = 2; i < w - 1; i += 2)
            {
                int v = plane[p + i];
                int left = plane[p + i - 1], up = plane[p + i - w];
                int grad = GradientPredictor(left, up, plane[p + i - w - 1]);
                int d0 = v - mean, d1 = v - left, d2 = v - up, d3 = v - grad;
                bins[0 * 16 + ((d0 < 0 ? -d0 : d0) >> 4)] = 1;
                bins[1 * 16 + ((d1 < 0 ? -d1 : d1) >> 4)] = 1;
                bins[2 * 16 + ((d2 < 0 ? -d2 : d2) >> 4)] = 1;
                bins[3 * 16 + ((d3 < 0 ? -d3 : d3) >> 4)] = 1;
                mean = (3 * mean + v + 2) >> 2;
            }
        }
        else
        {
            int y = index - sampleRows;
            for (int x = 0; x < w; x++) bins[BColors + plane[y * w + x]] = 1;
        }
    }

    /// <summary>
    /// GetFilterMap for alpha_filtering fast (one thread): at most 16 values -> none, else WebPEstimateBestFilter's lowest
    /// score; filter none is tried too at effort &gt; 3 or above 192 values. out[0] = the filter map (bit f: try filter f).
    /// </summary>
    public static void FilterPickKernel(Index1D _, ArrayView<int> bins, int effortLevel, ArrayView<int> outv)
    {
        int colors = 0;
        for (int c = 0; c < 256; c++) colors += bins[BColors + c];
        int filter = 0;
        if (colors > 16)
        {
            int bestScore = 0x7fffffff;
            for (int f = 0; f < 4; f++)
            {
                int score = 0;
                for (int i = 0; i < 16; i++)
                    if (bins[f * 16 + i] > 0) score += i;
                if (score < bestScore)
                {
                    bestScore = score;
                    filter = f;
                }
            }
        }
        int map = 1 << filter;
        if (effortLevel > 3 || colors > 192) map |= 1;
        outv[0] = map;
    }

    // ------------------------------------------------------------------ ALPH payloads on the device (ApplyFiltersAndEncode)

    /// <summary>A trial's filter: fixedFilter, or (fixedFilter &lt; 0) the filter map's highest bit (GetFilterMap's choice).</summary>
    private static int TrialFilter(ArrayView<int> map, int fixedFilter)
    {
        if (fixedFilter >= 0) return fixedFilter;
        int m = map[0], f = 0;
        for (int k = 1; k < 4; k++) if ((m >> k) != 0) f = k;
        return f;
    }

    /// <summary>FilterToGreenKernel with the trial's filter (fixed, or from the device's filter map).</summary>
    public static void FilterToGreenFromKernel(Index1D i, ArrayView<int> plane, ArrayView<int> argb, ArrayView<int> filtered, int w,
        ArrayView<int> map, int fixedFilter)
    {
        int filter = TrialFilter(map, fixedFilter);
        int y = i / w, x = i - y * w;
        int r = (plane[i] - Prediction(plane, x, y, w, filter)) & 0xff;
        argb[i] = r << 8;
        filtered[i] = r;
    }

    /// <summary>The ALPH header byte (one thread): method | filter &lt;&lt; 2 | pre-processing &lt;&lt; 4, 8 bits.</summary>
    public static void HeaderKernel(Index1D _, ArrayView<int> words, ArrayView<int> state, int method, ArrayView<int> map, int fixedFilter,
        int reduceLevels)
    {
        int header = method | (TrialFilter(map, fixedFilter) << 2) | (reduceLevels << 4);
        int pos = state[Vp8lStoreGpu.SBitPos];
        Vp8lStoreGpu.PutBits(words, ref pos, (uint)header, 8);
        state[Vp8lStoreGpu.SBitPos] = pos;
    }

    /// <summary>
    /// EncodeAlphaInternal's fallback decision (one thread): raw when compression is off (force) or the VP8L stream after
    /// the header byte is longer than the plane.
    /// </summary>
    public static void RawDecideKernel(Index1D _, ArrayView<int> state, int n, int force, ArrayView<int> flag)
    {
        int streamBytes = (state[Vp8lStoreGpu.SBitPos] - 8 + 7) >> 3;
        flag[0] = ((force != 0) | (streamBytes > n)) ? 1 : 0;
    }

    /// <summary>
    /// The raw payload (one thread a word, launched over the most words): the header byte with method 0, then the n
    /// filtered samples; zeroes after it up to the writer's old length.
    /// </summary>
    public static void RawWordsKernel(Index1D i, ArrayView<int> filtered, ArrayView<int> words, ArrayView<int> state, int n, ArrayView<int> flag)
    {
        if (flag[0] == 0) return;
        int oldWords = (state[Vp8lStoreGpu.SBitPos] + 31) >> 5;
        int newBytes = 1 + n;
        int newWords = (newBytes + 3) >> 2;
        int limit = oldWords > newWords ? oldWords : newWords;
        if (i >= limit) return;
        uint word = 0;
        for (int k = 0; k < 4; k++)
        {
            int b = 4 * i + k;
            uint v = 0;
            if (b == 0) v = (uint)words[0] & 0xfcu;   // the header byte, method 0
            else if (b < newBytes) v = (uint)filtered[b - 1] & 0xff;
            word |= v << (8 * k);
        }
        words[i] = (int)word;
    }

    /// <summary>The raw payload's length (one thread, after RawWordsKernel): 8 + 8 n bits.</summary>
    public static void RawStateKernel(Index1D _, ArrayView<int> state, int n, ArrayView<int> flag)
    {
        if (flag[0] != 0) state[Vp8lStoreGpu.SBitPos] = 8 + 8 * n;
    }
}

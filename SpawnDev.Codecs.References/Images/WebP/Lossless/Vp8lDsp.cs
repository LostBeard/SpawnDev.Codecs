// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0's lossless encoder DSP, BSD
// licence, see NOTICE.md: src/dsp/lossless_common.h (VP8LSubSampleSize, VP8LFastLog2 / VP8LFastSLog2, DivRound,
// VP8LPrefixEncode*, VP8LAddPixels / VP8LSubPixels), the C reference functions of src/dsp/lossless_enc.c (FastSLog2Slow_C,
// FastLog2Slow_C, CombinedShannonEntropy_C, ShannonEntropy_C, VP8LBitsEntropyUnrefined, GetEntropyUnrefined_C,
// GetCombinedEntropyUnrefined_C, VP8LSubtractGreenFromBlueAndRed_C, VP8LTransformColor_C, VP8LCollectColor*Transforms_C,
// VectorMismatch_C, VP8LBundleColorMap_C, ExtraCost_C, PredictorSub*_C), the predictors of src/dsp/lossless.c and
// src/utils/color_cache_utils.h / utils.h helpers. Entropy is the 1.6.0 integer fixed-point form (LOG_2_PRECISION_BITS = 23).

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

/// <summary>libwebp VP8LBitEntropy.</summary>
internal struct Vp8lBitEntropy
{
    public ulong Entropy;
    public uint Sum;
    public int Nonzeros;
    public uint MaxVal;
    public uint NonzeroCode;
}

/// <summary>libwebp VP8LStreaks: counts[2], streaks[2][2].</summary>
internal struct Vp8lStreaks
{
    public int Counts0, Counts1;
    public int Streaks00, Streaks01, Streaks10, Streaks11;
}

internal static partial class Vp8lDsp
{
    // format_constants.h / vp8li_enc.h / histogram_enc.h / backward_references_enc.h
    public const int NUM_LITERAL_CODES = 256;
    public const int NUM_LENGTH_CODES = 24;
    public const int NUM_DISTANCE_CODES = 40;
    public const int CODE_LENGTH_CODES = 19;
    public const int MAX_PALETTE_SIZE = 256;
    public const uint ARGB_BLACK = 0xff000000u;
    public const int MIN_HUFFMAN_BITS = 2;
    public const int NUM_HUFFMAN_BITS = 3;
    public const int MAX_HUFFMAN_BITS = MIN_HUFFMAN_BITS + (1 << NUM_HUFFMAN_BITS) - 1;
    public const int MIN_TRANSFORM_BITS = 2;
    public const int NUM_TRANSFORM_BITS = 3;
    public const int MAX_TRANSFORM_BITS = MIN_TRANSFORM_BITS + (1 << NUM_TRANSFORM_BITS) - 1;
    public const int MAX_COLOR_CACHE_BITS = 10;
    public const int HASH_BITS = 18;
    public const int HASH_SIZE = 1 << HASH_BITS;
    public const int MAX_LENGTH_BITS = 12;
    public const int WINDOW_SIZE_BITS = 20;
    public const int MAX_LENGTH = (1 << MAX_LENGTH_BITS) - 1;
    public const ushort VP8L_NON_TRIVIAL_SYM = 0xffff;
    public const int LOG_2_PRECISION_BITS = 23;
    public const ulong LOG_2_RECIPROCAL_FIXED = 12102203UL;
    public const double LOG_2_RECIPROCAL_FIXED_DOUBLE = 12102203.161561485379934310913085937500;
    public const int LOG_LOOKUP_IDX_MAX = 256;
    public const int APPROX_LOG_WITH_CORRECTION_MAX = 65536;
    public const int APPROX_LOG_MAX = 4096;
    public const long WEBP_INT64_MAX = long.MaxValue;
    public const ulong WEBP_UINT64_MAX = ulong.MaxValue;

    // ------------------------------------------------------------------ utils.h / lossless_common.h

    /// <summary>BitsLog2Floor (n &gt; 0).</summary>
    public static int BitsLog2Floor(uint n) => 31 - System.Numerics.BitOperations.LeadingZeroCount(n);

    /// <summary>VP8LSubSampleSize.</summary>
    public static int SubSampleSize(int size, int samplingBits) => (int)(((uint)size + (1u << samplingBits) - 1) >> samplingBits);

    /// <summary>VP8LNearLosslessBits (lossless_common.h): 100 -> 0, 80..99 -> 1, 60..79 -> 2, 40..59 -> 3, 20..39 -> 4,
    /// 0..19 -> 5.</summary>
    public static int NearLosslessBits(int nearLosslessQuality) => 5 - nearLosslessQuality / 20;

    /// <summary>DivRound (lossless_common.h).</summary>
    public static long DivRound(long a, long b) => ((a < 0) == (b < 0)) ? ((a + b / 2) / b) : ((a - b / 2) / b);

    /// <summary>VP8LAddPixels.</summary>
    public static uint AddPixels(uint a, uint b)
    {
        uint alphaAndGreen = (a & 0xff00ff00u) + (b & 0xff00ff00u);
        uint redAndBlue = (a & 0x00ff00ffu) + (b & 0x00ff00ffu);
        return (alphaAndGreen & 0xff00ff00u) | (redAndBlue & 0x00ff00ffu);
    }

    /// <summary>VP8LSubPixels.</summary>
    public static uint SubPixels(uint a, uint b)
    {
        uint alphaAndGreen = 0x00ff00ffu + (a & 0xff00ff00u) - (b & 0xff00ff00u);
        uint redAndBlue = 0xff00ff00u + (a & 0x00ff00ffu) - (b & 0x00ff00ffu);
        return (alphaAndGreen & 0xff00ff00u) | (redAndBlue & 0x00ff00ffu);
    }

    /// <summary>VP8LHashPix (color_cache_utils.h).</summary>
    public static int HashPix(uint argb, int shift) => (int)((argb * 0x1e35a7bdu) >> shift);

    /// <summary>VP8LHistogramNumCodes.</summary>
    public static int HistogramNumCodes(int paletteCodeBits) =>
        NUM_LITERAL_CODES + NUM_LENGTH_CODES + ((paletteCodeBits > 0) ? (1 << paletteCodeBits) : 0);

    // ------------------------------------------------------------------ prefix codes

    private static readonly sbyte[] kPrefixCode = new sbyte[512];
    private static readonly sbyte[] kPrefixExtraBits = new sbyte[512];
    private static readonly byte[] kPrefixExtraBitsValue = new byte[512];

    static Vp8lDsp()
    {
        // kPrefixEncodeCode / kPrefixEncodeExtraBitsValue are "derived using VP8LPrefixEncodeNoLUT" (lossless_enc.c); the
        // entries 0..2 are the table's literal values ({0,0},{0,0},{1,0}).
        kPrefixCode[0] = 0; kPrefixCode[1] = 0; kPrefixCode[2] = 1;
        for (int d = 3; d < 512; ++d)
        {
            PrefixEncodeNoLUT(d, out int code, out int eb, out int ebv);
            kPrefixCode[d] = (sbyte)code;
            kPrefixExtraBits[d] = (sbyte)eb;
            kPrefixExtraBitsValue[d] = (byte)ebv;
        }
    }

    /// <summary>VP8LPrefixEncodeNoLUT.</summary>
    private static void PrefixEncodeNoLUT(int distance, out int code, out int extraBits, out int extraBitsValue)
    {
        --distance;
        int highestBit = BitsLog2Floor((uint)distance);
        int secondHighestBit = (distance >> (highestBit - 1)) & 1;
        extraBits = highestBit - 1;
        extraBitsValue = distance & ((1 << extraBits) - 1);
        code = 2 * highestBit + secondHighestBit;
    }

    /// <summary>VP8LPrefixEncodeBits.</summary>
    public static void PrefixEncodeBits(int distance, out int code, out int extraBits)
    {
        if (distance < 512)
        {
            code = kPrefixCode[distance];
            extraBits = kPrefixExtraBits[distance];
        }
        else
        {
            PrefixEncodeNoLUT(distance, out code, out extraBits, out _);
        }
    }

    /// <summary>VP8LPrefixEncode.</summary>
    public static void PrefixEncode(int distance, out int code, out int extraBits, out int extraBitsValue)
    {
        if (distance < 512)
        {
            code = kPrefixCode[distance];
            extraBits = kPrefixExtraBits[distance];
            extraBitsValue = kPrefixExtraBitsValue[distance];
        }
        else
        {
            PrefixEncodeNoLUT(distance, out code, out extraBits, out extraBitsValue);
        }
    }

    // ------------------------------------------------------------------ logs

    /// <summary>VP8LFastLog2.</summary>
    public static uint FastLog2(uint v) => (v < LOG_LOOKUP_IDX_MAX) ? kLog2Table[v] : FastLog2Slow(v);

    /// <summary>VP8LFastSLog2.</summary>
    public static ulong FastSLog2(uint v) => (v < LOG_LOOKUP_IDX_MAX) ? kSLog2Table[v] : FastSLog2Slow(v);

    /// <summary>FastSLog2Slow_C.</summary>
    private static ulong FastSLog2Slow(uint v)
    {
        if (v < APPROX_LOG_WITH_CORRECTION_MAX)
        {
            ulong origV = v;
            ulong logCnt = (ulong)(BitsLog2Floor(v) - 7);
            uint y = 1u << (int)logCnt;
            v >>= (int)logCnt;
            ulong correction = LOG_2_RECIPROCAL_FIXED * (origV & (y - 1));
            return origV * (kLog2Table[v] + (logCnt << LOG_2_PRECISION_BITS)) + correction;
        }
        return (ulong)(LOG_2_RECIPROCAL_FIXED_DOUBLE * v * Math.Log((double)v) + .5);
    }

    /// <summary>FastLog2Slow_C.</summary>
    private static uint FastLog2Slow(uint v)
    {
        if (v < APPROX_LOG_WITH_CORRECTION_MAX)
        {
            uint origV = v;
            uint logCnt = (uint)(BitsLog2Floor(v) - 7);
            uint y = 1u << (int)logCnt;
            v >>= (int)logCnt;
            uint log2 = kLog2Table[v] + (logCnt << LOG_2_PRECISION_BITS);
            if (origV >= APPROX_LOG_MAX)
            {
                ulong correction = LOG_2_RECIPROCAL_FIXED * (origV & (y - 1));
                log2 += (uint)DivRound((long)correction, origV);
            }
            return log2;
        }
        return (uint)(LOG_2_RECIPROCAL_FIXED_DOUBLE * Math.Log((double)v) + .5);
    }

    // ------------------------------------------------------------------ entropy

    /// <summary>CombinedShannonEntropy_C (X[256], Y[256]).</summary>
    public static ulong CombinedShannonEntropy(uint[] X, int xOff, uint[] Y, int yOff)
    {
        ulong retval = 0;
        uint sumX = 0, sumXY = 0;
        for (int i = 0; i < 256; ++i)
        {
            uint x = X[xOff + i];
            if (x != 0)
            {
                uint xy = x + Y[yOff + i];
                sumX += x;
                retval += FastSLog2(x);
                sumXY += xy;
                retval += FastSLog2(xy);
            }
            else if (Y[yOff + i] != 0)
            {
                sumXY += Y[yOff + i];
                retval += FastSLog2(Y[yOff + i]);
            }
        }
        retval = FastSLog2(sumX) + FastSLog2(sumXY) - retval;
        return retval;
    }

    /// <summary>ShannonEntropy_C.</summary>
    public static ulong ShannonEntropy(uint[] X, int off, int n)
    {
        ulong retval = 0;
        uint sumX = 0;
        for (int i = 0; i < n; ++i)
        {
            int x = (int)X[off + i];
            if (x != 0)
            {
                sumX += (uint)x;
                retval += FastSLog2((uint)x);
            }
        }
        retval = FastSLog2(sumX) - retval;
        return retval;
    }

    /// <summary>VP8LBitEntropyInit.</summary>
    public static void BitEntropyInit(ref Vp8lBitEntropy e)
    {
        e.Entropy = 0;
        e.Sum = 0;
        e.Nonzeros = 0;
        e.MaxVal = 0;
        e.NonzeroCode = VP8L_NON_TRIVIAL_SYM;
    }

    /// <summary>VP8LBitsEntropyUnrefined.</summary>
    public static void BitsEntropyUnrefined(uint[] array, int off, int n, ref Vp8lBitEntropy entropy)
    {
        BitEntropyInit(ref entropy);
        for (int i = 0; i < n; ++i)
        {
            uint a = array[off + i];
            if (a != 0)
            {
                entropy.Sum += a;
                entropy.NonzeroCode = (uint)i;
                ++entropy.Nonzeros;
                entropy.Entropy += FastSLog2(a);
                if (entropy.MaxVal < a) entropy.MaxVal = a;
            }
        }
        entropy.Entropy = FastSLog2(entropy.Sum) - entropy.Entropy;
    }

    /// <summary>GetEntropyUnrefinedHelper.</summary>
    private static void GetEntropyUnrefinedHelper(uint val, int i, ref uint valPrev, ref int iPrev,
                                                  ref Vp8lBitEntropy bitEntropy, ref Vp8lStreaks stats)
    {
        int streak = i - iPrev;
        if (valPrev != 0)
        {
            bitEntropy.Sum += valPrev * (uint)streak;
            bitEntropy.Nonzeros += streak;
            bitEntropy.NonzeroCode = (uint)iPrev;
            bitEntropy.Entropy += FastSLog2(valPrev) * (ulong)(long)streak;
            if (bitEntropy.MaxVal < valPrev) bitEntropy.MaxVal = valPrev;
        }
        int big = (streak > 3) ? 1 : 0;
        if (valPrev != 0)
        {
            stats.Counts1 += big;
            if (big != 0) stats.Streaks11 += streak; else stats.Streaks10 += streak;
        }
        else
        {
            stats.Counts0 += big;
            if (big != 0) stats.Streaks01 += streak; else stats.Streaks00 += streak;
        }
        valPrev = val;
        iPrev = i;
    }

    /// <summary>GetEntropyUnrefined_C.</summary>
    public static void GetEntropyUnrefined(uint[] X, int off, int length, ref Vp8lBitEntropy bitEntropy, ref Vp8lStreaks stats)
    {
        int i;
        int iPrev = 0;
        uint xPrev = X[off];
        stats = default;
        BitEntropyInit(ref bitEntropy);
        for (i = 1; i < length; ++i)
        {
            uint x = X[off + i];
            if (x != xPrev) GetEntropyUnrefinedHelper(x, i, ref xPrev, ref iPrev, ref bitEntropy, ref stats);
        }
        GetEntropyUnrefinedHelper(0, i, ref xPrev, ref iPrev, ref bitEntropy, ref stats);
        bitEntropy.Entropy = FastSLog2(bitEntropy.Sum) - bitEntropy.Entropy;
    }

    /// <summary>GetCombinedEntropyUnrefined_C.</summary>
    public static void GetCombinedEntropyUnrefined(uint[] X, int xOff, uint[] Y, int yOff, int length,
                                                   ref Vp8lBitEntropy bitEntropy, ref Vp8lStreaks stats)
    {
        int i;
        int iPrev = 0;
        uint xyPrev = X[xOff] + Y[yOff];
        stats = default;
        BitEntropyInit(ref bitEntropy);
        for (i = 1; i < length; ++i)
        {
            uint xy = X[xOff + i] + Y[yOff + i];
            if (xy != xyPrev) GetEntropyUnrefinedHelper(xy, i, ref xyPrev, ref iPrev, ref bitEntropy, ref stats);
        }
        GetEntropyUnrefinedHelper(0, i, ref xyPrev, ref iPrev, ref bitEntropy, ref stats);
        bitEntropy.Entropy = FastSLog2(bitEntropy.Sum) - bitEntropy.Entropy;
    }

    /// <summary>ExtraCost_C.</summary>
    public static uint ExtraCost(uint[] population, int off, int length)
    {
        uint cost = population[off + 4] + population[off + 5];
        for (int i = 2; i < length / 2 - 1; ++i)
        {
            cost += (uint)i * (population[off + 2 * i + 2] + population[off + 2 * i + 3]);
        }
        return cost;
    }

    // ------------------------------------------------------------------ transforms

    /// <summary>VP8LSubtractGreenFromBlueAndRed_C.</summary>
    public static void SubtractGreenFromBlueAndRed(uint[] argbData, int numPixels)
    {
        for (int i = 0; i < numPixels; ++i)
        {
            int argb = (int)argbData[i];
            int green = (argb >> 8) & 0xff;
            uint newR = (uint)((((argb >> 16) & 0xff) - green) & 0xff);
            uint newB = (uint)((((argb >> 0) & 0xff) - green) & 0xff);
            argbData[i] = ((uint)argb & 0xff00ff00u) | (newR << 16) | newB;
        }
    }

    /// <summary>ColorTransformDelta.</summary>
    private static int ColorTransformDelta(sbyte colorPred, sbyte color) => ((int)colorPred * color) >> 5;

    /// <summary>VP8LTransformColor_C.</summary>
    public static void TransformColor(byte greenToRed, byte greenToBlue, byte redToBlue, uint[] data, int off, int numPixels)
    {
        for (int i = 0; i < numPixels; ++i)
        {
            uint argb = data[off + i];
            sbyte green = (sbyte)(argb >> 8);
            sbyte red = (sbyte)(argb >> 16);
            int newRed = red & 0xff;
            int newBlue = (int)(argb & 0xff);
            newRed -= ColorTransformDelta((sbyte)greenToRed, green);
            newRed &= 0xff;
            newBlue -= ColorTransformDelta((sbyte)greenToBlue, green);
            newBlue -= ColorTransformDelta((sbyte)redToBlue, red);
            newBlue &= 0xff;
            data[off + i] = (argb & 0xff00ff00u) | ((uint)newRed << 16) | (uint)newBlue;
        }
    }

    /// <summary>TransformColorRed.</summary>
    private static byte TransformColorRed(byte greenToRed, uint argb)
    {
        sbyte green = (sbyte)(argb >> 8);
        int newRed = (int)(argb >> 16);
        newRed -= ColorTransformDelta((sbyte)greenToRed, green);
        return (byte)(newRed & 0xff);
    }

    /// <summary>TransformColorBlue.</summary>
    private static byte TransformColorBlue(byte greenToBlue, byte redToBlue, uint argb)
    {
        sbyte green = (sbyte)(argb >> 8);
        sbyte red = (sbyte)(argb >> 16);
        int newBlue = (int)(argb & 0xff);
        newBlue -= ColorTransformDelta((sbyte)greenToBlue, green);
        newBlue -= ColorTransformDelta((sbyte)redToBlue, red);
        return (byte)(newBlue & 0xff);
    }

    /// <summary>VP8LCollectColorRedTransforms_C.</summary>
    public static void CollectColorRedTransforms(uint[] argb, int off, int stride, int tileWidth, int tileHeight,
                                                 int greenToRed, uint[] histo)
    {
        while (tileHeight-- > 0)
        {
            for (int x = 0; x < tileWidth; ++x) ++histo[TransformColorRed((byte)greenToRed, argb[off + x])];
            off += stride;
        }
    }

    /// <summary>VP8LCollectColorBlueTransforms_C.</summary>
    public static void CollectColorBlueTransforms(uint[] argb, int off, int stride, int tileWidth, int tileHeight,
                                                  int greenToBlue, int redToBlue, uint[] histo)
    {
        while (tileHeight-- > 0)
        {
            for (int x = 0; x < tileWidth; ++x) ++histo[TransformColorBlue((byte)greenToBlue, (byte)redToBlue, argb[off + x])];
            off += stride;
        }
    }

    /// <summary>VectorMismatch_C.</summary>
    public static int VectorMismatch(uint[] a, int aOff, uint[] b, int bOff, int length)
    {
        int matchLen = 0;
        while (matchLen < length && a[aOff + matchLen] == b[bOff + matchLen]) ++matchLen;
        return matchLen;
    }

    /// <summary>VP8LBundleColorMap_C.</summary>
    public static void BundleColorMap(byte[] row, int width, int xbits, uint[] dst, int dstOff)
    {
        if (xbits > 0)
        {
            int bitDepth = 1 << (3 - xbits);
            int mask = (1 << xbits) - 1;
            uint code = 0xff000000u;
            for (int x = 0; x < width; ++x)
            {
                int xsub = x & mask;
                if (xsub == 0) code = 0xff000000u;
                code |= (uint)row[x] << (8 + bitDepth * xsub);
                dst[dstOff + (x >> xbits)] = code;
            }
        }
        else
        {
            for (int x = 0; x < width; ++x) dst[dstOff + x] = 0xff000000u | ((uint)row[x] << 8);
        }
    }

    // ------------------------------------------------------------------ predictors (lossless.c)

    private static uint Average2(uint a0, uint a1) => (((a0 ^ a1) & 0xfefefefeu) >> 1) + (a0 & a1);
    private static uint Average3(uint a0, uint a1, uint a2) => Average2(Average2(a0, a2), a1);
    private static uint Average4(uint a0, uint a1, uint a2, uint a3) => Average2(Average2(a0, a1), Average2(a2, a3));

    private static uint Clip255(uint a) => (a < 256) ? a : (~a >> 24);

    private static int AddSubtractComponentFull(int a, int b, int c) => (int)Clip255((uint)(a + b - c));

    private static uint ClampedAddSubtractFull(uint c0, uint c1, uint c2)
    {
        int a = AddSubtractComponentFull((int)(c0 >> 24), (int)(c1 >> 24), (int)(c2 >> 24));
        int r = AddSubtractComponentFull((int)((c0 >> 16) & 0xff), (int)((c1 >> 16) & 0xff), (int)((c2 >> 16) & 0xff));
        int g = AddSubtractComponentFull((int)((c0 >> 8) & 0xff), (int)((c1 >> 8) & 0xff), (int)((c2 >> 8) & 0xff));
        int b = AddSubtractComponentFull((int)(c0 & 0xff), (int)(c1 & 0xff), (int)(c2 & 0xff));
        return ((uint)a << 24) | ((uint)r << 16) | ((uint)g << 8) | (uint)b;
    }

    private static int AddSubtractComponentHalf(int a, int b) => (int)Clip255((uint)(a + (a - b) / 2));

    private static uint ClampedAddSubtractHalf(uint c0, uint c1, uint c2)
    {
        uint ave = Average2(c0, c1);
        int a = AddSubtractComponentHalf((int)(ave >> 24), (int)(c2 >> 24));
        int r = AddSubtractComponentHalf((int)((ave >> 16) & 0xff), (int)((c2 >> 16) & 0xff));
        int g = AddSubtractComponentHalf((int)((ave >> 8) & 0xff), (int)((c2 >> 8) & 0xff));
        int b = AddSubtractComponentHalf((int)(ave & 0xff), (int)(c2 & 0xff));
        return ((uint)a << 24) | ((uint)r << 16) | ((uint)g << 8) | (uint)b;
    }

    private static int Sub3(int a, int b, int c)
    {
        int pb = b - c;
        int pa = a - c;
        return Math.Abs(pb) - Math.Abs(pa);
    }

    private static uint Select(uint a, uint b, uint c)
    {
        int paMinusPb =
            Sub3((int)(a >> 24), (int)(b >> 24), (int)(c >> 24)) +
            Sub3((int)((a >> 16) & 0xff), (int)((b >> 16) & 0xff), (int)((c >> 16) & 0xff)) +
            Sub3((int)((a >> 8) & 0xff), (int)((b >> 8) & 0xff), (int)((c >> 8) & 0xff)) +
            Sub3((int)(a & 0xff), (int)(b & 0xff), (int)(c & 0xff));
        return (paMinusPb <= 0) ? a : b;
    }

    /// <summary>VP8LPredictor{mode}_C: left = buf[leftIdx], top row = buf[topIdx - 1 .. topIdx + 1].</summary>
    private static uint Predict(int mode, uint[] cur, int l, uint[] top, int t)
    {
        // C passes &in[x - 1]; it is only dereferenced by the predictors that use the left pixel.
        switch (mode)
        {
            case 0: return ARGB_BLACK;
            case 1: return cur[l];
            case 2: return top[t];
            case 3: return top[t + 1];
            case 4: return top[t - 1];
            case 5: return Average3(cur[l], top[t], top[t + 1]);
            case 6: return Average2(cur[l], top[t - 1]);
            case 7: return Average2(cur[l], top[t]);
            case 8: return Average2(top[t - 1], top[t]);
            case 9: return Average2(top[t], top[t + 1]);
            case 10: return Average4(cur[l], top[t - 1], top[t], top[t + 1]);
            case 11: return Select(top[t], cur[l], top[t - 1]);
            case 12: return ClampedAddSubtractFull(cur[l], top[t], top[t - 1]);
            case 13: return ClampedAddSubtractHalf(cur[l], top[t], top[t - 1]);
            default: return ARGB_BLACK; // 14, 15: PredictorSub0_C padding sentinels.
        }
    }

    /// <summary>VP8LPredictors[mode] (VP8LPredictor0_C .. VP8LPredictor13_C): left = cur[l], top = top[t] (t - 1 / t + 1
    /// are top-left / top-right).</summary>
    public static uint Predictor(int mode, uint[] cur, int l, uint[] top, int t) => Predict(mode, cur, l, top, t);

    /// <summary>VP8LPredictorsSub[mode] (PredictorSub0_C .. PredictorSub13_C): out[i] = in[i] - pred, in = inArr[inOff..],
    /// upper = upArr[upOff..] (may be null for modes 0 and 1).</summary>
    public static void PredictorSub(int mode, uint[] inArr, int inOff, uint[]? upArr, int upOff, int numPixels,
                                    uint[] outArr, int outOff)
    {
        if (mode == 0 || mode >= 14)
        {
            for (int i = 0; i < numPixels; ++i) outArr[outOff + i] = SubPixels(inArr[inOff + i], ARGB_BLACK);
            return;
        }
        if (mode == 1)
        {
            for (int i = 0; i < numPixels; ++i) outArr[outOff + i] = SubPixels(inArr[inOff + i], inArr[inOff + i - 1]);
            return;
        }
        for (int x = 0; x < numPixels; ++x)
        {
            uint pred = Predict(mode, inArr, inOff + x - 1, upArr!, upOff + x);
            outArr[outOff + x] = SubPixels(inArr[inOff + x], pred);
        }
    }
}

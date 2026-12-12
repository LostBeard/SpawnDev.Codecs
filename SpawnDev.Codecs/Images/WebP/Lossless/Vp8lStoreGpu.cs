// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L code writers on the accelerator (BSD, see NOTICE.md: src/enc/vp8l_enc.c StoreHuffmanCode,
// StoreFullHuffmanCode, StoreHuffmanTreeOfHuffmanTreeToBitMask, StoreHuffmanTreeToBitMask, ClearHuffmanTreeIfOnlyOneSymbol,
// StoreImageToBitMask, WriteHuffmanCode(WithExtraBits); src/utils/huffman_encode_utils.c VP8LCreateCompressedHuffmanTree;
// src/dsp/lossless_enc.c VP8LPrefixEncode), statement for statement as the CPU reference has them.
//
// The bit writer: libwebp's VP8LBitWriter accumulates in 64 bits and flushes 32 at a time, but its bytes are just the
// written bits in order, least significant first. Here a bit cursor ORs each value into zeroed little-endian words
// (words[pos >> 5]), so the bytes are the same; a writer reset (VP8LBitWriterReset) must clear the words past the cursor.
// Both kernels are serial (each value's position depends on every value before it) and keep their state on the device:
// StoreImageToBitMaskKernel walks the references covering a bounded number of pixels per launch.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's VP8L code writers as accelerator kernels.</summary>
internal static class Vp8lStoreGpu
{
    public const int NumLiteralCodes = 256, NumLengthCodes = 24, NumDistanceCodes = 40, CodeLengthCodes = 19;

    /// <summary>Per Huffman code: symbol count, offset of its lengths / codes.</summary>
    public const int CodeDescInts = 2, CNum = 0, COff = 1;

    /// <summary>Scratch ints StoreHuffmanCodesKernel needs for codes of at most <paramref name="maxSymbols"/>.</summary>
    public static int StoreScratchInts(int maxSymbols) =>
        2 * maxSymbols + 3 * CodeLengthCodes + Vp8lHuffmanGpu.ScratchInts(CodeLengthCodes);

    /// <summary>Writer state ints: the bit cursor, then StoreImageToBitMask's walk (next ref, x, y, tile x, tile y, codes).</summary>
    public const int StateInts = 8, SBitPos = 0, SRef = 1, SX = 2, SY = 3, STileX = 4, STileY = 5, SCodes = 6;

    // ------------------------------------------------------------------ bit writer

    /// <summary>VP8LPutBits: n_bits (0..32) bits of value (already below 2^n_bits) at the cursor.</summary>
    public static void PutBits(ArrayView<int> words, ref int pos, uint bits, int nBits)
    {
        if (nBits <= 0) return;
        int w = pos >> 5, sh = pos & 31;
        words[w] |= (int)(bits << sh);
        if (sh + nBits > 32) words[w + 1] |= (int)(bits >> (32 - sh));
        pos += nBits;
    }

    // ------------------------------------------------------------------ Huffman code headers

    /// <summary>
    /// StoreHuffmanCode then ClearHuffmanTreeIfOnlyOneSymbol for each of numCodes codes, in order (one thread). The cursor is
    /// state[SBitPos]; the codes' lengths / codes are changed in place by the clear, as libwebp does.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void StoreHuffmanCodesKernel(Index1D _, ArrayView<int> codeDesc, ArrayView<int> numHistograms,
        ArrayView<int> lengths, ArrayView<int> codes, ArrayView<int> words, ArrayView<int> state, ArrayView<int> scratch)
    {
        // the histogram set's size from the device (5 codes a histogram)
        int firstCode = 0, numCodes = 5 * numHistograms[0];
        int pos = state[SBitPos];
        for (int c = firstCode; c < firstCode + numCodes; c++)
        {
            int n = codeDesc[c * CodeDescInts + CNum], o = codeDesc[c * CodeDescInts + COff];
            StoreHuffmanCode(words, ref pos, n, o, lengths, codes, scratch);
            ClearHuffmanTreeIfOnlyOneSymbol(n, o, o, lengths, codes);
        }
        state[SBitPos] = pos;
    }

    /// <summary>StoreHuffmanCode.</summary>
    private static void StoreHuffmanCode(ArrayView<int> words, ref int pos, int n, int o, ArrayView<int> lengths,
        ArrayView<int> codes, ArrayView<int> scratch)
    {
        int count = 0;
        int symbol0 = 0, symbol1 = 0;
        const int kMaxSymbol = 1 << 8;
        for (int i = 0; i < n && count < 3; ++i)
        {
            if (lengths[o + i] != 0)
            {
                if (count == 0) symbol0 = i;
                else if (count == 1) symbol1 = i;
                ++count;
            }
        }
        if (count == 0)
        {
            // emit minimal tree for empty cases
            // bits: small tree marker: 1, count-1: 0, large 8-bit code: 0, code: 0
            PutBits(words, ref pos, 0x01, 4);
        }
        else if (count <= 2 && symbol0 < kMaxSymbol && symbol1 < kMaxSymbol)
        {
            PutBits(words, ref pos, 1, 1);   // small tree marker to encode 1 or 2 symbols
            PutBits(words, ref pos, (uint)(count - 1), 1);
            if (symbol0 <= 1)
            {
                PutBits(words, ref pos, 0, 1);   // code bit for small (1 bit) symbol value
                PutBits(words, ref pos, (uint)symbol0, 1);
            }
            else
            {
                PutBits(words, ref pos, 1, 1);
                PutBits(words, ref pos, (uint)symbol0, 8);
            }
            if (count == 2) PutBits(words, ref pos, (uint)symbol1, 8);
        }
        else
        {
            StoreFullHuffmanCode(words, ref pos, n, o, lengths, codes, scratch);
        }
    }

    /// <summary>
    /// StoreFullHuffmanCode. Scratch: tokens (code, extra bits) at 0, then the code-length histogram, its lengths and codes
    /// (19 each), then the Huffman scratch of the 19-symbol tree.
    /// </summary>
    private static void StoreFullHuffmanCode(ArrayView<int> words, ref int pos, int n, int o, ArrayView<int> lengths,
        ArrayView<int> codes, ArrayView<int> sc)
    {
        int tokens = 0, hist = 2 * n, clLen = hist + CodeLengthCodes, clCode = clLen + CodeLengthCodes;
        int huffScratch = clCode + CodeLengthCodes;
        PutBits(words, ref pos, 0, 1);
        int numTokens = CreateCompressedHuffmanTree(n, o, lengths, sc, tokens);
        for (int i = 0; i < CodeLengthCodes; i++) sc[hist + i] = 0;
        for (int i = 0; i < numTokens; ++i) sc[hist + sc[tokens + 2 * i]]++;
        Vp8lHuffmanGpu.CreateHuffmanTree(hist, CodeLengthCodes, clLen, clCode, huffScratch, 7, sc, sc, sc, sc);
        StoreHuffmanTreeOfHuffmanTreeToBitMask(words, ref pos, sc, clLen);
        ClearHuffmanTreeIfOnlyOneSymbol(CodeLengthCodes, clLen, clCode, sc, sc);
        {
            int trailingZeroBits = 0;
            int trimmedLength = numTokens;
            int i = numTokens;
            while (i-- > 0)
            {
                int ix = sc[tokens + 2 * i];
                if (ix == 0 || ix == 17 || ix == 18)
                {
                    --trimmedLength;   // discount trailing zeros
                    trailingZeroBits += sc[clLen + ix];
                    if (ix == 17) trailingZeroBits += 3;
                    else if (ix == 18) trailingZeroBits += 7;
                }
                else
                {
                    break;
                }
            }
            bool writeTrimmedLength = trimmedLength > 1 && trailingZeroBits > 12;
            int length = writeTrimmedLength ? trimmedLength : numTokens;
            PutBits(words, ref pos, writeTrimmedLength ? 1u : 0u, 1);
            if (writeTrimmedLength)
            {
                if (trimmedLength == 2)
                {
                    PutBits(words, ref pos, 0, 3 + 2);   // nbitpairs=1, trimmed_length=2
                }
                else
                {
                    int nbits = BitsLog2Floor((uint)(trimmedLength - 2));
                    int nbitpairs = nbits / 2 + 1;
                    PutBits(words, ref pos, (uint)(nbitpairs - 1), 3);
                    PutBits(words, ref pos, (uint)(trimmedLength - 2), nbitpairs * 2);
                }
            }
            // StoreHuffmanTreeToBitMask
            for (int t = 0; t < length; ++t)
            {
                int ix = sc[tokens + 2 * t];
                int extraBits = sc[tokens + 2 * t + 1];
                PutBits(words, ref pos, (uint)sc[clCode + ix], sc[clLen + ix]);
                if (ix == 16) PutBits(words, ref pos, (uint)extraBits, 2);
                else if (ix == 17) PutBits(words, ref pos, (uint)extraBits, 3);
                else if (ix == 18) PutBits(words, ref pos, (uint)extraBits, 7);
            }
        }
    }

    /// <summary>kStorageOrder[i].</summary>
    private static int StorageOrder(int i) =>
        i == 0 ? 17 : i == 1 ? 18 : i <= 7 ? i - 2 : i == 8 ? 16 : i - 3;

    /// <summary>StoreHuffmanTreeOfHuffmanTreeToBitMask (the 19 code-length depths at sc[clLen]).</summary>
    private static void StoreHuffmanTreeOfHuffmanTreeToBitMask(ArrayView<int> words, ref int pos, ArrayView<int> sc, int clLen)
    {
        int codesToStore = CodeLengthCodes;
        for (; codesToStore > 4; --codesToStore)
        {
            if (sc[clLen + StorageOrder(codesToStore - 1)] != 0) break;
        }
        PutBits(words, ref pos, (uint)(codesToStore - 4), 4);
        for (int i = 0; i < codesToStore; ++i) PutBits(words, ref pos, (uint)sc[clLen + StorageOrder(i)], 3);
    }

    /// <summary>ClearHuffmanTreeIfOnlyOneSymbol (lengths at lengths[o], codes at codes[oc]).</summary>
    private static void ClearHuffmanTreeIfOnlyOneSymbol(int n, int o, int oc, ArrayView<int> lengths, ArrayView<int> codes)
    {
        int count = 0;
        for (int k = 0; k < n; ++k)
        {
            if (lengths[o + k] != 0)
            {
                ++count;
                if (count > 1) return;
            }
        }
        for (int k = 0; k < n; ++k)
        {
            lengths[o + k] = 0;
            codes[oc + k] = 0;
        }
    }

    /// <summary>VP8LCreateCompressedHuffmanTree: the tokens (code, extra bits) of the code lengths at lengths[o].</summary>
    private static int CreateCompressedHuffmanTree(int depthSize, int o, ArrayView<int> lengths, ArrayView<int> sc, int tokens)
    {
        int t = 0;
        int prevValue = 8;   // 8 is the initial value for rle
        int i = 0;
        while (i < depthSize)
        {
            int value = lengths[o + i];
            int k = i + 1;
            while (k < depthSize && lengths[o + k] == value) ++k;
            int runs = k - i;
            if (value == 0)
            {
                t = CodeRepeatedZeros(runs, sc, tokens, t);
            }
            else
            {
                t = CodeRepeatedValues(runs, sc, tokens, t, value, prevValue);
                prevValue = value;
            }
            i += runs;
        }
        return t;
    }

    private static int Token(ArrayView<int> sc, int tokens, int t, int code, int extra)
    {
        sc[tokens + 2 * t] = code;
        sc[tokens + 2 * t + 1] = extra;
        return t + 1;
    }

    /// <summary>CodeRepeatedValues.</summary>
    private static int CodeRepeatedValues(int repetitions, ArrayView<int> sc, int tokens, int t, int value, int prevValue)
    {
        if (value != prevValue)
        {
            t = Token(sc, tokens, t, value, 0);
            --repetitions;
        }
        while (repetitions >= 1)
        {
            if (repetitions < 3)
            {
                for (int i = 0; i < repetitions; ++i) t = Token(sc, tokens, t, value, 0);
                break;
            }
            else if (repetitions < 7)
            {
                t = Token(sc, tokens, t, 16, repetitions - 3);
                break;
            }
            else
            {
                t = Token(sc, tokens, t, 16, 3);
                repetitions -= 6;
            }
        }
        return t;
    }

    /// <summary>CodeRepeatedZeros.</summary>
    private static int CodeRepeatedZeros(int repetitions, ArrayView<int> sc, int tokens, int t)
    {
        while (repetitions >= 1)
        {
            if (repetitions < 3)
            {
                for (int i = 0; i < repetitions; ++i) t = Token(sc, tokens, t, 0, 0);
                break;
            }
            else if (repetitions < 11)
            {
                t = Token(sc, tokens, t, 17, repetitions - 3);
                break;
            }
            else if (repetitions < 139)
            {
                t = Token(sc, tokens, t, 18, repetitions - 11);
                break;
            }
            else
            {
                t = Token(sc, tokens, t, 18, 0x7f);   // 138 repeated 0s
                repetitions -= 138;
            }
        }
        return t;
    }

    // ------------------------------------------------------------------ the image

    /// <summary>
    /// StoreImageToBitMask from reference state[SRef] on, whole references until they cover maxPixels pixels (one thread; call
    /// until state[SRef] reaches refCount: at most pixels / maxPixels + 1 launches; state[SRef] = 0 and state[SCodes] = -1
    /// before the first launch). By pixels, not references: an image of few long references needs few launches. Refs: 3 ints each (mode, len, argb or
    /// distance / cache index). histogramSymbols: the histogram image (the index in bits 8..23, as libwebp stores it).
    /// Codes: 5 per histogram, codeDesc indexed from 0.
    /// </summary>
    public static void StoreImageToBitMaskKernel(Index1D _, ArrayView<int> refs, ArrayView<int> job,
        ArrayView<int> histogramSymbols, ArrayView<int> codeDesc, ArrayView<int> lengths, ArrayView<int> codes,
        ArrayView<int> words, ArrayView<int> state, int maxPixels)
    {
        int width = job[Vp8lJob.W], histoBits = job[Vp8lJob.HistoBits];
        int histoXsize = histoBits != 0 ? SubSampleSize(width, histoBits) : 1;
        int tileMask = histoBits == 0 ? 0 : -(1 << histoBits);
        int pos = state[SBitPos];
        int r = state[SRef];
        int x = state[SX], y = state[SY];
        int tileX = state[STileX], tileY = state[STileY];
        int cd = state[SCodes];
        if (cd < 0)
        {
            // the walk's start: x = y = 0, the first tile's codes
            x = 0; y = 0;
            tileX = x & tileMask;
            tileY = y & tileMask;
            cd = 5 * ((histogramSymbols[0] >> 8) & 0xffff);
        }
        int refCount = refs[0];
        int covered = 0;
        for (; r < refCount && covered < maxPixels; ++r)
        {
            int mode = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r], len = refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 1];
            uint v = (uint)refs[Vp8lBackwardRefsGpu.RefsHeader + 3 * r + 2];
            if ((tileX != (x & tileMask)) || (tileY != (y & tileMask)))
            {
                tileX = x & tileMask;
                tileY = y & tileMask;
                cd = 5 * ((histogramSymbols[(y >> histoBits) * histoXsize + (x >> histoBits)] >> 8) & 0xffff);
            }
            if (mode == 0)
            {
                // kLiteralOrder = { 1, 2, 0, 3 }: green, red, blue, alpha
                WriteHuffmanCode(words, ref pos, codeDesc, cd + 0, lengths, codes, (int)((v >> 8) & 0xff));
                WriteHuffmanCode(words, ref pos, codeDesc, cd + 1, lengths, codes, (int)((v >> 16) & 0xff));
                WriteHuffmanCode(words, ref pos, codeDesc, cd + 2, lengths, codes, (int)(v & 0xff));
                WriteHuffmanCode(words, ref pos, codeDesc, cd + 3, lengths, codes, (int)((v >> 24) & 0xff));
            }
            else if (mode == 1)
            {
                int literalIx = 256 + NumLengthCodes + (int)v;
                WriteHuffmanCode(words, ref pos, codeDesc, cd, lengths, codes, literalIx);
            }
            else
            {
                int distance = (int)v;
                PrefixEncode(len, out int code, out int nBits, out int bits);
                WriteHuffmanCodeWithExtraBits(words, ref pos, codeDesc, cd, lengths, codes, 256 + code, bits, nBits);
                PrefixEncode(distance, out code, out nBits, out bits);
                WriteHuffmanCode(words, ref pos, codeDesc, cd + 4, lengths, codes, code);
                PutBits(words, ref pos, (uint)bits, nBits);
            }
            x += len;
            covered += len;
            while (x >= width)
            {
                x -= width;
                ++y;
            }
        }
        state[SBitPos] = pos;
        state[SRef] = r;
        state[SX] = x; state[SY] = y;
        state[STileX] = tileX; state[STileY] = tileY;
        state[SCodes] = cd;
    }

    /// <summary>WriteHuffmanCode.</summary>
    private static void WriteHuffmanCode(ArrayView<int> words, ref int pos, ArrayView<int> codeDesc, int c,
        ArrayView<int> lengths, ArrayView<int> codes, int codeIndex)
    {
        int o = codeDesc[c * CodeDescInts + COff];
        PutBits(words, ref pos, (uint)codes[o + codeIndex], lengths[o + codeIndex]);
    }

    /// <summary>WriteHuffmanCodeWithExtraBits.</summary>
    private static void WriteHuffmanCodeWithExtraBits(ArrayView<int> words, ref int pos, ArrayView<int> codeDesc, int c,
        ArrayView<int> lengths, ArrayView<int> codes, int codeIndex, int bits, int nBits)
    {
        int o = codeDesc[c * CodeDescInts + COff];
        int depth = lengths[o + codeIndex];
        int symbol = codes[o + codeIndex];
        PutBits(words, ref pos, (uint)((bits << depth) | symbol), depth + nBits);
    }

    // ------------------------------------------------------------------ dsp

    /// <summary>VP8LSubSampleSize.</summary>
    public static int SubSampleSize(int size, int samplingBits) => (size + (1 << samplingBits) - 1) >> samplingBits;

    /// <summary>BitsLog2Floor (n &gt; 0).</summary>
    public static int BitsLog2Floor(uint n) => 31 - System.Numerics.BitOperations.LeadingZeroCount(n);

    /// <summary>VP8LPrefixEncode (the table's entries 0..2, the formula above: what the table holds).</summary>
    public static void PrefixEncode(int distance, out int code, out int extraBits, out int extraBitsValue)
    {
        if (distance < 3)
        {
            code = distance == 2 ? 1 : 0;
            extraBits = 0;
            extraBitsValue = 0;
            return;
        }
        --distance;
        int highestBit = BitsLog2Floor((uint)distance);
        int secondHighestBit = (distance >> (highestBit - 1)) & 1;
        extraBits = highestBit - 1;
        extraBitsValue = distance & ((1 << extraBits) - 1);
        code = 2 * highestBit + secondHighestBit;
    }
}

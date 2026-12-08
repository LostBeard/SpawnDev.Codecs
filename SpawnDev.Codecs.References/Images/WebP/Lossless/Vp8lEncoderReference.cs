// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0's lossless (VP8L) encoder, BSD
// licence, see NOTICE.md: src/enc/vp8l_enc.c (AnalyzeEntropy, ClampBits, GetHistoBits, GetTransformBits, EncoderAnalyze and
// the crunch configs, EncoderInit, GetHuffBitLengthsAndCodes, StoreHuffmanTreeOfHuffmanTreeToBitMask,
// ClearHuffmanTreeIfOnlyOneSymbol, StoreHuffmanTreeToBitMask, StoreFullHuffmanCode, StoreHuffmanCode, StoreImageToBitMask,
// EncodeImageNoHuffman, EncodeImageInternal, ApplySubtractGreen, ApplyPredictFilter, ApplyCrossColorFilter, ApplyPalette /
// MapImageFromPalette with pixel bundling, EncodePalette, EncodeStreamHook, VP8LEncodeStream with thread_level 0) and
// src/utils/palette.c (GetColorPalette, PaletteSortMinimizeDeltas, PaletteSortModifiedZeng, PaletteSort). The goal is a
// BYTE-IDENTICAL VP8L stream for the same ARGB picture and config, so every loop order, tie-break and integer quirk follows
// the C source (comments name the C function). Near-lossless (VP8ApplyNearLossless for the direct / subtract-green
// configurations, the predictor's residual quantization otherwise) and config->exact follow EncodeStreamHook; the stats /
// progress hooks are not ported.

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

/// <summary>CPU reference of libwebp's VP8LEncodeStream (bit-exact port) for an ARGB picture.</summary>
internal sealed class Vp8lEncoderReference
{
    // EntropyIx
    private const int kDirect = 0, kSpatial = 1, kSubGreen = 2, kSpatialSubGreen = 3, kPalette = 4, kPaletteAndSpatial = 5,
                      kNumEntropyIx = 6;
    // HistoIx
    private const int kHistoAlpha = 0, kHistoAlphaPred = 1, kHistoGreen = 2, kHistoGreenPred = 3, kHistoRed = 4,
                      kHistoRedPred = 5, kHistoBlue = 6, kHistoBluePred = 7, kHistoRedSubGreen = 8,
                      kHistoRedPredSubGreen = 9, kHistoBlueSubGreen = 10, kHistoBluePredSubGreen = 11, kHistoPalette = 12,
                      kHistoTotal = 13;
    // PaletteSorting
    private const int kSortedDefault = 0, kMinimizeDelta = 1, kModifiedZeng = 2, kUnusedPalette = 3, kPaletteSortingNum = 4;
    // ArgbContent
    private const int kEncoderNone = 0, kEncoderARGB = 1, kEncoderNearLossless = 2, kEncoderPalette = 3;

    private const int NUM_BUCKETS = 256;
    private const int MAX_HUFF_IMAGE_SIZE = 2600;
    private const int MAX_PREDICTOR_IMAGE_SIZE = 1 << 14;
    private const int MAX_REFS_BLOCK_PER_IMAGE = 16;
    private const int CRUNCH_SUBCONFIGS_MAX = 2;
    private const int CRUNCH_CONFIGS_MAX = kNumEntropyIx + 2 * kPaletteSortingNum;
    private const int TRANSFORM_PRESENT = 1;
    private const int PREDICTOR_TRANSFORM = 0, CROSS_COLOR_TRANSFORM = 1, SUBTRACT_GREEN_TRANSFORM = 2,
                      COLOR_INDEXING_TRANSFORM = 3;
    private const int LOG_2_PRECISION_BITS = Vp8lDsp.LOG_2_PRECISION_BITS;

    private struct CrunchSubConfig
    {
        public int Lz77;
        public bool DoNoCache;
    }

    private sealed class CrunchConfig
    {
        public int EntropyIdx;
        public int PaletteSortingType;
        public readonly CrunchSubConfig[] SubConfigs = new CrunchSubConfig[CRUNCH_SUBCONFIGS_MAX];
        public int SubConfigsSize;
    }

    // WebPConfig fields used.
    private readonly float _quality;
    private readonly int _method;
    private readonly int _nearLossless;
    private readonly bool _exact;
    // WebPPicture.
    private readonly int _width, _height;
    private readonly uint[] _picArgb;

    // VP8LEncoder.
    private int _histoBits, _predictorTransformBits, _crossColorTransformBits;
    private bool _usePredict, _useCrossColor, _useSubtractGreen, _usePalette;
    private int _paletteSize;
    private readonly uint[] _palette = new uint[Vp8lDsp.MAX_PALETTE_SIZE];
    private readonly uint[] _paletteSorted = new uint[Vp8lDsp.MAX_PALETTE_SIZE];
    private int _cacheBits;
    private uint[] _argb = Array.Empty<uint>();
    private uint[] _transformData = Array.Empty<uint>();
    private int _currentWidth;
    private long _transformMemSize;
    private int _argbContent = kEncoderNone;
    private Vp8lHashChain _hashChain = null!;
    private readonly Vp8lBackwardRefs[] _refs = { new(), new(), new(), new() };

    private Vp8lEncoderReference(float quality, int method, int nearLossless, bool exact, int width, int height, uint[] argb)
    {
        _quality = quality;
        _method = method;
        _nearLossless = nearLossless;
        _exact = exact;
        _width = width;
        _height = height;
        _picArgb = argb;
    }

    /// <summary>VP8LEncodeStream(config, picture, bw) with config->thread_level == 0 (WebPConfigInit) and
    /// config->near_lossless == 100, config->exact = 1 (the ALPH encoder's lossless config). 'argb' is the picture
    /// (stride = width).</summary>
    public static void EncodeStream(float quality, int method, int width, int height, uint[] argb, Vp8lBitWriter bw) =>
        EncodeStream(quality, method, 100, true, width, height, argb, bw);

    /// <summary>VP8LEncodeStream(config, picture, bw) with config->thread_level == 0: quality, method, near_lossless
    /// (0..100, 100 = off) and exact from the config. 'argb' is the picture (stride = width); it is not modified.</summary>
    public static void EncodeStream(float quality, int method, int nearLossless, bool exact, int width, int height, uint[] argb,
                                    Vp8lBitWriter bw)
    {
        var enc = new Vp8lEncoderReference(quality, method, nearLossless, exact, width, height, argb);
        var crunchConfigs = new CrunchConfig[CRUNCH_CONFIGS_MAX];
        for (int i = 0; i < CRUNCH_CONFIGS_MAX; ++i) crunchConfigs[i] = new CrunchConfig();
        bool redAndBlueAlwaysZero = false;
        enc.EncoderAnalyze(crunchConfigs, out int numCrunchConfigs, ref redAndBlueAlwaysZero);
        enc.EncoderInit();
        enc.EncodeStreamHook(crunchConfigs, numCrunchConfigs, redAndBlueAlwaysZero, bw);
    }

    // ------------------------------------------------------------------ analysis

    private static void AddSingleSubGreen(uint p, uint[] r, uint[] b)
    {
        int green = (int)p >> 8;
        ++r[(((int)p >> 16) - green) & 0xff];
        ++b[(((int)p >> 0) - green) & 0xff];
    }

    private static void AddSingle(uint p, uint[] a, uint[] r, uint[] g, uint[] b)
    {
        ++a[(p >> 24) & 0xff];
        ++r[(p >> 16) & 0xff];
        ++g[(p >> 8) & 0xff];
        ++b[(p >> 0) & 0xff];
    }

    /// <summary>HashPix (vp8l_enc.c).</summary>
    private static byte HashPix(uint pix) => (byte)(((((ulong)pix + (pix >> 19)) * 0x39c5fba7UL) & 0xffffffffUL) >> 24);

    /// <summary>AnalyzeEntropy.</summary>
    private static void AnalyzeEntropy(uint[] argb, int width, int height, int argbStride, bool usePalette, int paletteSize,
                                       int transformBits, out int minEntropyIx, out bool redAndBlueAlwaysZero)
    {
        if (usePalette && paletteSize <= 16)
        {
            minEntropyIx = kPalette;
            redAndBlueAlwaysZero = true;
            return;
        }
        var histo = new uint[kHistoTotal][];
        for (int j = 0; j < kHistoTotal; ++j) histo[j] = new uint[NUM_BUCKETS];
        {
            int prevRow = -1;
            int currRow = 0;
            uint pixPrev = argb[0];
            for (int y = 0; y < height; ++y)
            {
                for (int x = 0; x < width; ++x)
                {
                    uint pix = argb[currRow + x];
                    uint pixDiff = Vp8lDsp.SubPixels(pix, pixPrev);
                    pixPrev = pix;
                    if ((pixDiff == 0) || (prevRow >= 0 && pix == argb[prevRow + x])) continue;
                    AddSingle(pix, histo[kHistoAlpha], histo[kHistoRed], histo[kHistoGreen], histo[kHistoBlue]);
                    AddSingle(pixDiff, histo[kHistoAlphaPred], histo[kHistoRedPred], histo[kHistoGreenPred],
                              histo[kHistoBluePred]);
                    AddSingleSubGreen(pix, histo[kHistoRedSubGreen], histo[kHistoBlueSubGreen]);
                    AddSingleSubGreen(pixDiff, histo[kHistoRedPredSubGreen], histo[kHistoBluePredSubGreen]);
                    {
                        byte hash = HashPix(pix);
                        ++histo[kHistoPalette][hash];
                    }
                }
                prevRow = currRow;
                currRow += argbStride;
            }
        }
        {
            ulong[] entropyComp = new ulong[kHistoTotal];
            ulong[] entropy = new ulong[kNumEntropyIx];
            int lastModeToAnalyze = usePalette ? kPalette : kSpatialSubGreen;
            ++histo[kHistoRedPredSubGreen][0];
            ++histo[kHistoBluePredSubGreen][0];
            ++histo[kHistoRedPred][0];
            ++histo[kHistoGreenPred][0];
            ++histo[kHistoBluePred][0];
            ++histo[kHistoAlphaPred][0];

            for (int j = 0; j < kHistoTotal; ++j) entropyComp[j] = Vp8lHistogramEnc.BitsEntropy(histo[j], 0, NUM_BUCKETS);
            entropy[kDirect] = entropyComp[kHistoAlpha] + entropyComp[kHistoRed] + entropyComp[kHistoGreen] +
                               entropyComp[kHistoBlue];
            entropy[kSpatial] = entropyComp[kHistoAlphaPred] + entropyComp[kHistoRedPred] + entropyComp[kHistoGreenPred] +
                                entropyComp[kHistoBluePred];
            entropy[kSubGreen] = entropyComp[kHistoAlpha] + entropyComp[kHistoRedSubGreen] + entropyComp[kHistoGreen] +
                                 entropyComp[kHistoBlueSubGreen];
            entropy[kSpatialSubGreen] = entropyComp[kHistoAlphaPred] + entropyComp[kHistoRedPredSubGreen] +
                                        entropyComp[kHistoGreenPred] + entropyComp[kHistoBluePredSubGreen];
            entropy[kPalette] = entropyComp[kHistoPalette];

            entropy[kSpatial] += (ulong)Vp8lDsp.SubSampleSize(width, transformBits) *
                                 (ulong)Vp8lDsp.SubSampleSize(height, transformBits) * Vp8lDsp.FastLog2(14);
            entropy[kSpatialSubGreen] += (ulong)Vp8lDsp.SubSampleSize(width, transformBits) *
                                         (ulong)Vp8lDsp.SubSampleSize(height, transformBits) * Vp8lDsp.FastLog2(24);
            entropy[kPalette] += ((ulong)paletteSize * 8UL) << LOG_2_PRECISION_BITS;

            minEntropyIx = kDirect;
            for (int k = kDirect + 1; k <= lastModeToAnalyze; ++k)
            {
                if (entropy[minEntropyIx] > entropy[k]) minEntropyIx = k;
            }
            redAndBlueAlwaysZero = true;
            {
                int[,] kHistoPairs =
                {
                    { kHistoRed, kHistoBlue },
                    { kHistoRedPred, kHistoBluePred },
                    { kHistoRedSubGreen, kHistoBlueSubGreen },
                    { kHistoRedPredSubGreen, kHistoBluePredSubGreen },
                    { kHistoRed, kHistoBlue },
                };
                uint[] redHisto = histo[kHistoPairs[minEntropyIx, 0]];
                uint[] blueHisto = histo[kHistoPairs[minEntropyIx, 1]];
                for (int i = 1; i < NUM_BUCKETS; ++i)
                {
                    if ((redHisto[i] | blueHisto[i]) != 0)
                    {
                        redAndBlueAlwaysZero = false;
                        break;
                    }
                }
            }
        }
    }

    /// <summary>ClampBits.</summary>
    private static int ClampBits(int width, int height, int bits, int minBits, int maxBits, int imageSizeMax)
    {
        int imageSize;
        bits = (bits < minBits) ? minBits : (bits > maxBits) ? maxBits : bits;
        imageSize = Vp8lDsp.SubSampleSize(width, bits) * Vp8lDsp.SubSampleSize(height, bits);
        while (bits < maxBits && imageSize > imageSizeMax)
        {
            ++bits;
            imageSize = Vp8lDsp.SubSampleSize(width, bits) * Vp8lDsp.SubSampleSize(height, bits);
        }
        while (bits > minBits && imageSize == 1)
        {
            imageSize = Vp8lDsp.SubSampleSize(width, bits - 1) * Vp8lDsp.SubSampleSize(height, bits - 1);
            if (imageSize != 1) break;
            --bits;
        }
        return bits;
    }

    /// <summary>GetHistoBits.</summary>
    private static int GetHistoBits(int method, bool usePalette, int width, int height)
    {
        int histoBits = (usePalette ? 9 : 7) - method;
        return ClampBits(width, height, histoBits, Vp8lDsp.MIN_HUFFMAN_BITS, Vp8lDsp.MAX_HUFFMAN_BITS, MAX_HUFF_IMAGE_SIZE);
    }

    /// <summary>GetTransformBits.</summary>
    private static int GetTransformBits(int method, int histoBits)
    {
        int maxTransformBits = (method < 4) ? 6 : (method > 4) ? 4 : 5;
        return (histoBits > maxTransformBits) ? maxTransformBits : histoBits;
    }

    /// <summary>EncoderAnalyze.</summary>
    private void EncoderAnalyze(CrunchConfig[] crunchConfigs, out int crunchConfigsSize, ref bool redAndBlueAlwaysZero)
    {
        int width = _width;
        int height = _height;
        int method = _method;
        bool lowEffort = _method == 0;
        bool usePalette;
        int transformBits;
        int nLz77s;
        bool doNoCache = false;

        _paletteSize = Palette.GetColorPalette(_picArgb, _width, _height, _width, _paletteSorted);
        usePalette = _paletteSize <= Vp8lDsp.MAX_PALETTE_SIZE;
        if (!usePalette) _paletteSize = 0;

        _histoBits = GetHistoBits(method, usePalette, width, height);
        transformBits = GetTransformBits(method, _histoBits);
        _predictorTransformBits = transformBits;
        _crossColorTransformBits = transformBits;

        if (lowEffort)
        {
            crunchConfigs[0].EntropyIdx = usePalette ? kPalette : kSpatialSubGreen;
            crunchConfigs[0].PaletteSortingType = usePalette ? kSortedDefault : kUnusedPalette;
            nLz77s = 1;
            crunchConfigsSize = 1;
        }
        else
        {
            nLz77s = (_paletteSize > 0 && _paletteSize <= 16) ? 2 : 1;
            AnalyzeEntropy(_picArgb, width, height, _width, usePalette, _paletteSize, transformBits, out int minEntropyIx,
                           out redAndBlueAlwaysZero);
            if (method == 6 && _quality == 100)
            {
                doNoCache = true;
                crunchConfigsSize = 0;
                for (int i = 0; i < kNumEntropyIx; ++i)
                {
                    if ((i != kPalette && i != kPaletteAndSpatial) || usePalette)
                    {
                        if (usePalette && (i == kPalette || i == kPaletteAndSpatial))
                        {
                            for (int sortingMethod = 0; sortingMethod < kPaletteSortingNum; ++sortingMethod)
                            {
                                if (sortingMethod == kUnusedPalette || sortingMethod == kSortedDefault) continue;
                                crunchConfigs[crunchConfigsSize].EntropyIdx = i;
                                crunchConfigs[crunchConfigsSize].PaletteSortingType = sortingMethod;
                                ++crunchConfigsSize;
                            }
                        }
                        else
                        {
                            crunchConfigs[crunchConfigsSize].EntropyIdx = i;
                            crunchConfigs[crunchConfigsSize].PaletteSortingType = kUnusedPalette;
                            ++crunchConfigsSize;
                        }
                    }
                }
            }
            else
            {
                crunchConfigsSize = 1;
                crunchConfigs[0].EntropyIdx = minEntropyIx;
                crunchConfigs[0].PaletteSortingType = usePalette ? kMinimizeDelta : kUnusedPalette;
                if (_quality >= 75 && method == 5)
                {
                    doNoCache = true;
                    if (minEntropyIx == kPalette)
                    {
                        crunchConfigsSize = 2;
                        crunchConfigs[1].EntropyIdx = kPaletteAndSpatial;
                        crunchConfigs[1].PaletteSortingType = kMinimizeDelta;
                    }
                }
            }
        }
        for (int i = 0; i < crunchConfigsSize; ++i)
        {
            for (int j = 0; j < nLz77s; ++j)
            {
                crunchConfigs[i].SubConfigs[j].Lz77 = (j == 0)
                    ? Vp8lBackwardRefsEnc.kLZ77Standard | Vp8lBackwardRefsEnc.kLZ77RLE
                    : Vp8lBackwardRefsEnc.kLZ77Box;
                crunchConfigs[i].SubConfigs[j].DoNoCache = doNoCache;
            }
            crunchConfigs[i].SubConfigsSize = nLz77s;
        }
    }

    /// <summary>EncoderInit.</summary>
    private void EncoderInit()
    {
        int pixCnt = _width * _height;
        _hashChain = new Vp8lHashChain(pixCnt);
        for (int i = 0; i < 4; ++i) _refs[i].Clear();
    }

    // ------------------------------------------------------------------ Huffman storage

    /// <summary>GetHuffBitLengthsAndCodes.</summary>
    private static HuffmanTreeCode[] GetHuffBitLengthsAndCodes(Vp8lHistogramSet histogramImage)
    {
        int histogramImageSize = histogramImage.Size;
        var huffmanCodes = new HuffmanTreeCode[5 * histogramImageSize];
        for (int i = 0; i < histogramImageSize; ++i)
        {
            Vp8lHistogram histo = histogramImage.Histograms[i];
            for (int k = 0; k < 5; ++k)
            {
                int numSymbols = (k == 0) ? Vp8lDsp.HistogramNumCodes(histo.PaletteCodeBits)
                               : (k == 4) ? Vp8lDsp.NUM_DISTANCE_CODES : 256;
                huffmanCodes[5 * i + k] = new HuffmanTreeCode(numSymbols);
            }
        }
        for (int i = 0; i < histogramImageSize; ++i)
        {
            Vp8lHistogram histo = histogramImage.Histograms[i];
            Vp8lHuffman.CreateHuffmanTree(histo.Literal, 15, huffmanCodes[5 * i + 0]);
            Vp8lHuffman.CreateHuffmanTree(histo.Red, 15, huffmanCodes[5 * i + 1]);
            Vp8lHuffman.CreateHuffmanTree(histo.Blue, 15, huffmanCodes[5 * i + 2]);
            Vp8lHuffman.CreateHuffmanTree(histo.Alpha, 15, huffmanCodes[5 * i + 3]);
            Vp8lHuffman.CreateHuffmanTree(histo.Distance, 15, huffmanCodes[5 * i + 4]);
        }
        return huffmanCodes;
    }

    private static readonly byte[] kStorageOrder = { 17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };

    /// <summary>StoreHuffmanTreeOfHuffmanTreeToBitMask.</summary>
    private static void StoreHuffmanTreeOfHuffmanTreeToBitMask(Vp8lBitWriter bw, byte[] codeLengthBitdepth)
    {
        int codesToStore = Vp8lDsp.CODE_LENGTH_CODES;
        for (; codesToStore > 4; --codesToStore)
        {
            if (codeLengthBitdepth[kStorageOrder[codesToStore - 1]] != 0) break;
        }
        bw.PutBits((uint)(codesToStore - 4), 4);
        for (int i = 0; i < codesToStore; ++i) bw.PutBits(codeLengthBitdepth[kStorageOrder[i]], 3);
    }

    /// <summary>ClearHuffmanTreeIfOnlyOneSymbol.</summary>
    private static void ClearHuffmanTreeIfOnlyOneSymbol(HuffmanTreeCode huffmanCode)
    {
        int count = 0;
        for (int k = 0; k < huffmanCode.NumSymbols; ++k)
        {
            if (huffmanCode.CodeLengths[k] != 0)
            {
                ++count;
                if (count > 1) return;
            }
        }
        for (int k = 0; k < huffmanCode.NumSymbols; ++k)
        {
            huffmanCode.CodeLengths[k] = 0;
            huffmanCode.Codes[k] = 0;
        }
    }

    /// <summary>StoreHuffmanTreeToBitMask.</summary>
    private static void StoreHuffmanTreeToBitMask(Vp8lBitWriter bw, HuffmanTreeToken[] tokens, int numTokens,
                                                  HuffmanTreeCode huffmanCode)
    {
        for (int i = 0; i < numTokens; ++i)
        {
            int ix = tokens[i].Code;
            int extraBits = tokens[i].ExtraBits;
            bw.PutBits(huffmanCode.Codes[ix], huffmanCode.CodeLengths[ix]);
            switch (ix)
            {
                case 16: bw.PutBits((uint)extraBits, 2); break;
                case 17: bw.PutBits((uint)extraBits, 3); break;
                case 18: bw.PutBits((uint)extraBits, 7); break;
            }
        }
    }

    /// <summary>StoreFullHuffmanCode.</summary>
    private static void StoreFullHuffmanCode(Vp8lBitWriter bw, HuffmanTreeToken[] tokens, HuffmanTreeCode tree)
    {
        var huffmanCode = new HuffmanTreeCode(Vp8lDsp.CODE_LENGTH_CODES);
        byte[] codeLengthBitdepth = huffmanCode.CodeLengths;
        bw.PutBits(0, 1);
        int numTokens = Vp8lHuffman.CreateCompressedHuffmanTree(tree, tokens);
        {
            uint[] histogram = new uint[Vp8lDsp.CODE_LENGTH_CODES];
            for (int i = 0; i < numTokens; ++i) ++histogram[tokens[i].Code];
            Vp8lHuffman.CreateHuffmanTree(histogram, 7, huffmanCode);
        }
        StoreHuffmanTreeOfHuffmanTreeToBitMask(bw, codeLengthBitdepth);
        ClearHuffmanTreeIfOnlyOneSymbol(huffmanCode);
        {
            int trailingZeroBits = 0;
            int trimmedLength = numTokens;
            int i = numTokens;
            while (i-- > 0)
            {
                int ix = tokens[i].Code;
                if (ix == 0 || ix == 17 || ix == 18)
                {
                    --trimmedLength;
                    trailingZeroBits += codeLengthBitdepth[ix];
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
            bw.PutBits(writeTrimmedLength ? 1u : 0u, 1);
            if (writeTrimmedLength)
            {
                if (trimmedLength == 2)
                {
                    bw.PutBits(0, 3 + 2);
                }
                else
                {
                    int nbits = Vp8lDsp.BitsLog2Floor((uint)(trimmedLength - 2));
                    int nbitpairs = nbits / 2 + 1;
                    bw.PutBits((uint)(nbitpairs - 1), 3);
                    bw.PutBits((uint)(trimmedLength - 2), nbitpairs * 2);
                }
            }
            StoreHuffmanTreeToBitMask(bw, tokens, length, huffmanCode);
        }
    }

    /// <summary>StoreHuffmanCode.</summary>
    private static void StoreHuffmanCode(Vp8lBitWriter bw, HuffmanTreeToken[] tokens, HuffmanTreeCode huffmanCode)
    {
        int count = 0;
        int[] symbols = { 0, 0 };
        const int kMaxBits = 8;
        const int kMaxSymbol = 1 << kMaxBits;
        for (int i = 0; i < huffmanCode.NumSymbols && count < 3; ++i)
        {
            if (huffmanCode.CodeLengths[i] != 0)
            {
                if (count < 2) symbols[count] = i;
                ++count;
            }
        }
        if (count == 0)
        {
            bw.PutBits(0x01, 4);
        }
        else if (count <= 2 && symbols[0] < kMaxSymbol && symbols[1] < kMaxSymbol)
        {
            bw.PutBits(1, 1);
            bw.PutBits((uint)(count - 1), 1);
            if (symbols[0] <= 1)
            {
                bw.PutBits(0, 1);
                bw.PutBits((uint)symbols[0], 1);
            }
            else
            {
                bw.PutBits(1, 1);
                bw.PutBits((uint)symbols[0], 8);
            }
            if (count == 2) bw.PutBits((uint)symbols[1], 8);
        }
        else
        {
            StoreFullHuffmanCode(bw, tokens, huffmanCode);
        }
    }

    /// <summary>WriteHuffmanCode.</summary>
    private static void WriteHuffmanCode(Vp8lBitWriter bw, HuffmanTreeCode code, int codeIndex)
    {
        int depth = code.CodeLengths[codeIndex];
        int symbol = code.Codes[codeIndex];
        bw.PutBits((uint)symbol, depth);
    }

    /// <summary>WriteHuffmanCodeWithExtraBits.</summary>
    private static void WriteHuffmanCodeWithExtraBits(Vp8lBitWriter bw, HuffmanTreeCode code, int codeIndex, int bits, int nBits)
    {
        int depth = code.CodeLengths[codeIndex];
        int symbol = code.Codes[codeIndex];
        bw.PutBits((uint)((bits << depth) | symbol), depth + nBits);
    }

    private static readonly int[] kLiteralOrder = { 1, 2, 0, 3 };

    /// <summary>StoreImageToBitMask.</summary>
    private static void StoreImageToBitMask(Vp8lBitWriter bw, int width, int histoBits, Vp8lBackwardRefs refs,
                                            uint[] histogramSymbols, HuffmanTreeCode[] huffmanCodes)
    {
        int histoXsize = histoBits != 0 ? Vp8lDsp.SubSampleSize(width, histoBits) : 1;
        int tileMask = (histoBits == 0) ? 0 : -(1 << histoBits);
        int x = 0;
        int y = 0;
        int tileX = x & tileMask;
        int tileY = y & tileMask;
        int histogramIx = (int)((histogramSymbols[0] >> 8) & 0xffff);
        int codes = 5 * histogramIx;
        for (int r = 0; r < refs.Count; ++r)
        {
            ref PixOrCopy v = ref refs.Data[r];
            if ((tileX != (x & tileMask)) || (tileY != (y & tileMask)))
            {
                tileX = x & tileMask;
                tileY = y & tileMask;
                histogramIx = (int)((histogramSymbols[(y >> histoBits) * histoXsize + (x >> histoBits)] >> 8) & 0xffff);
                codes = 5 * histogramIx;
            }
            if (v.Mode == PixOrCopy.kLiteral)
            {
                for (int k = 0; k < 4; ++k)
                {
                    int code = (int)((v.ArgbOrDistance >> (kLiteralOrder[k] * 8)) & 0xff);
                    WriteHuffmanCode(bw, huffmanCodes[codes + k], code);
                }
            }
            else if (v.Mode == PixOrCopy.kCacheIdx)
            {
                int code = (int)v.ArgbOrDistance;
                int literalIx = 256 + Vp8lDsp.NUM_LENGTH_CODES + code;
                WriteHuffmanCode(bw, huffmanCodes[codes], literalIx);
            }
            else
            {
                int distance = (int)v.ArgbOrDistance;
                Vp8lDsp.PrefixEncode(v.Len, out int code, out int nBits, out int bits);
                WriteHuffmanCodeWithExtraBits(bw, huffmanCodes[codes], 256 + code, bits, nBits);
                Vp8lDsp.PrefixEncode(distance, out code, out nBits, out bits);
                WriteHuffmanCode(bw, huffmanCodes[codes + 4], code);
                bw.PutBits((uint)bits, nBits);
            }
            x += v.Len;
            while (x >= width)
            {
                x -= width;
                ++y;
            }
        }
    }

    /// <summary>EncodeImageNoHuffman. refs = refsArray[refsOff ..].</summary>
    private static void EncodeImageNoHuffman(Vp8lBitWriter bw, uint[] argb, Vp8lHashChain hashChain, Vp8lBackwardRefs[] refsArray,
                                             int refsOff, int width, int height, int quality, bool lowEffort)
    {
        uint[] histogramSymbols = { 0 };

        Vp8lBackwardRefsEnc.HashChainFill(hashChain, quality, argb, width, height, lowEffort);
        Vp8lBackwardRefsEnc.GetBackwardReferences(width, height, argb, quality, false,
                                                  Vp8lBackwardRefsEnc.kLZ77Standard | Vp8lBackwardRefsEnc.kLZ77RLE, 0, false,
                                                  hashChain, refsArray, refsOff, out int cacheBits);
        Vp8lBackwardRefs refs = refsArray[refsOff];
        Vp8lHistogramSet histogramImage = Vp8lHistogramEnc.AllocateHistogramSet(1, cacheBits);
        Vp8lHistogramEnc.HistogramSetClear(histogramImage);
        Vp8lHistogramEnc.HistogramStoreRefs(refs, false, 0, histogramImage.Histograms[0]);

        HuffmanTreeCode[] huffmanCodes = GetHuffBitLengthsAndCodes(histogramImage);

        bw.PutBits(0, 1);

        int maxTokens = 0;
        for (int i = 0; i < 5; ++i)
        {
            if (maxTokens < huffmanCodes[i].NumSymbols) maxTokens = huffmanCodes[i].NumSymbols;
        }
        var tokens = new HuffmanTreeToken[maxTokens];
        for (int i = 0; i < 5; ++i)
        {
            StoreHuffmanCode(bw, tokens, huffmanCodes[i]);
            ClearHuffmanTreeIfOnlyOneSymbol(huffmanCodes[i]);
        }
        StoreImageToBitMask(bw, width, 0, refs, histogramSymbols, huffmanCodes);
    }

    /// <summary>EncodeImageInternal.</summary>
    private static void EncodeImageInternal(Vp8lBitWriter bw, uint[] argb, Vp8lHashChain hashChain, Vp8lBackwardRefs[] refsArray,
                                            int width, int height, int quality, bool lowEffort, CrunchConfig config,
                                            ref int cacheBits, int histogramBitsIn)
    {
        int histogramImageXysize = Vp8lDsp.SubSampleSize(width, histogramBitsIn) * Vp8lDsp.SubSampleSize(height, histogramBitsIn);
        uint[] histogramArgb = new uint[histogramImageXysize];
        Vp8lBitWriter.State bwInit = bw.Snapshot();
        var bwBest = new Vp8lBitWriter();
        var hashChainHistogram = new Vp8lHashChain(histogramImageXysize);
        ulong bwSizeBest = ulong.MaxValue;

        Vp8lBackwardRefsEnc.HashChainFill(hashChain, quality, argb, width, height, lowEffort);

        int cacheBitsInit = (cacheBits == 0) ? Vp8lDsp.MAX_COLOR_CACHE_BITS : cacheBits;
        if (config.SubConfigsSize > 1 || config.SubConfigs[0].DoNoCache) bwBest.CloneFrom(bw);

        for (int subConfigsIdx = 0; subConfigsIdx < config.SubConfigsSize; ++subConfigsIdx)
        {
            CrunchSubConfig subConfig = config.SubConfigs[subConfigsIdx];
            Vp8lBackwardRefsEnc.GetBackwardReferences(width, height, argb, quality, lowEffort, subConfig.Lz77, cacheBitsInit,
                                                      subConfig.DoNoCache, hashChain, refsArray, 0, out int cacheBitsBest);

            for (int iCache = 0; iCache < (subConfig.DoNoCache ? 2 : 1); ++iCache)
            {
                int cacheBitsTmp = (iCache == 0) ? cacheBitsBest : 0;
                int histogramBits = histogramBitsIn;
                if (iCache == 1 && cacheBitsBest == 0) break;

                bw.Reset(bwInit);

                Vp8lHistogramSet histogramImage = Vp8lHistogramEnc.AllocateHistogramSet(histogramImageXysize, cacheBitsTmp);
                Vp8lHistogram tmpHisto = Vp8lHistogramEnc.AllocateHistogram(cacheBitsTmp);

                Vp8lHistogramEnc.GetHistoImageSymbols(width, height, refsArray[iCache], quality, lowEffort, histogramBits,
                                                      cacheBitsTmp, histogramImage, tmpHisto, histogramArgb);
                HuffmanTreeCode[] huffmanCodes = GetHuffBitLengthsAndCodes(histogramImage);

                if (cacheBitsTmp > 0)
                {
                    bw.PutBits(1, 1);
                    bw.PutBits((uint)cacheBitsTmp, 4);
                }
                else
                {
                    bw.PutBits(0, 1);
                }

                uint histogramImageSize = 0;
                for (int i = 0; i < histogramImageXysize; ++i)
                {
                    if (histogramArgb[i] >= histogramImageSize) histogramImageSize = histogramArgb[i] + 1;
                    histogramArgb[i] <<= 8;
                }

                bool writeHistogramImage = histogramImageSize > 1;
                bw.PutBits(writeHistogramImage ? 1u : 0u, 1);
                if (writeHistogramImage)
                {
                    Vp8lPredictor.OptimizeSampling(histogramArgb, width, height, histogramBitsIn, Vp8lDsp.MAX_HUFFMAN_BITS,
                                                   out histogramBits);
                    bw.PutBits((uint)(histogramBits - 2), 3);
                    EncodeImageNoHuffman(bw, histogramArgb, hashChainHistogram, refsArray, 2,
                                         Vp8lDsp.SubSampleSize(width, histogramBits), Vp8lDsp.SubSampleSize(height, histogramBits),
                                         quality, lowEffort);
                }

                {
                    int maxTokens = 0;
                    for (int i = 0; i < 5 * histogramImageSize; ++i)
                    {
                        if (maxTokens < huffmanCodes[i].NumSymbols) maxTokens = huffmanCodes[i].NumSymbols;
                    }
                    var tokens = new HuffmanTreeToken[maxTokens];
                    for (int i = 0; i < 5 * histogramImageSize; ++i)
                    {
                        StoreHuffmanCode(bw, tokens, huffmanCodes[i]);
                        ClearHuffmanTreeIfOnlyOneSymbol(huffmanCodes[i]);
                    }
                }
                StoreImageToBitMask(bw, width, histogramBits, refsArray[iCache], histogramArgb, huffmanCodes);
                if ((ulong)bw.NumBytes < bwSizeBest)
                {
                    bwSizeBest = (ulong)bw.NumBytes;
                    cacheBits = cacheBitsTmp;
                    Vp8lBitWriter.Swap(bw, bwBest);
                }
            }
        }
        Vp8lBitWriter.Swap(bw, bwBest);
    }

    // ------------------------------------------------------------------ transforms

    /// <summary>ApplySubtractGreen.</summary>
    private void ApplySubtractGreen(int width, int height, Vp8lBitWriter bw)
    {
        bw.PutBits(TRANSFORM_PRESENT, 1);
        bw.PutBits(SUBTRACT_GREEN_TRANSFORM, 2);
        Vp8lDsp.SubtractGreenFromBlueAndRed(_argb, width * height);
    }

    /// <summary>ApplyPredictFilter.</summary>
    private void ApplyPredictFilter(int width, int height, int quality, bool lowEffort, bool usedSubtractGreen, Vp8lBitWriter bw,
                                    out int bestBits)
    {
        int nearLosslessStrength = _usePalette ? 100 : _nearLossless;
        int maxBits = ClampBits(width, height, _predictorTransformBits, Vp8lDsp.MIN_TRANSFORM_BITS, Vp8lDsp.MAX_TRANSFORM_BITS,
                                MAX_PREDICTOR_IMAGE_SIZE);
        int minBits = ClampBits(width, height, maxBits - 2 * (_method > 4 ? _method - 4 : 0), Vp8lDsp.MIN_TRANSFORM_BITS,
                                Vp8lDsp.MAX_TRANSFORM_BITS, MAX_PREDICTOR_IMAGE_SIZE);
        Vp8lPredictor.ResidualImage(width, height, minBits, maxBits, lowEffort, _argb, _transformData, nearLosslessStrength,
                                    _exact, usedSubtractGreen, out bestBits);
        bw.PutBits(TRANSFORM_PRESENT, 1);
        bw.PutBits(PREDICTOR_TRANSFORM, 2);
        bw.PutBits((uint)(bestBits - Vp8lDsp.MIN_TRANSFORM_BITS), Vp8lDsp.NUM_TRANSFORM_BITS);
        EncodeImageNoHuffman(bw, _transformData, _hashChain, _refs, 0, Vp8lDsp.SubSampleSize(width, bestBits),
                             Vp8lDsp.SubSampleSize(height, bestBits), quality, lowEffort);
    }

    /// <summary>ApplyCrossColorFilter.</summary>
    private void ApplyCrossColorFilter(int width, int height, int quality, bool lowEffort, Vp8lBitWriter bw, out int bestBits)
    {
        int minBits = _crossColorTransformBits;
        Vp8lPredictor.ColorSpaceTransform(width, height, minBits, quality, _argb, _transformData, out bestBits);
        bw.PutBits(TRANSFORM_PRESENT, 1);
        bw.PutBits(CROSS_COLOR_TRANSFORM, 2);
        bw.PutBits((uint)(bestBits - Vp8lDsp.MIN_TRANSFORM_BITS), Vp8lDsp.NUM_TRANSFORM_BITS);
        EncodeImageNoHuffman(bw, _transformData, _hashChain, _refs, 0, Vp8lDsp.SubSampleSize(width, bestBits),
                             Vp8lDsp.SubSampleSize(height, bestBits), quality, lowEffort);
    }

    /// <summary>AllocateTransformBuffer: the C carves argb, argb_scratch and transform_data out of one allocation and
    /// resets argb_content when that allocation grows; the size bookkeeping is kept so argb_content follows the C (the
    /// scratch rows are allocated by Vp8lPredictor.ResidualImage).</summary>
    private void AllocateTransformBuffer(int width, int height)
    {
        long imageSize = (long)width * height;
        long argbScratchSize = _usePredict ? (width + 1) * 2 + (width * 2 + sizeof(uint) - 1) / sizeof(uint) : 0;
        long transformDataSize = (_usePredict || _useCrossColor)
            ? (long)Vp8lDsp.SubSampleSize(width, Vp8lDsp.MIN_TRANSFORM_BITS) *
              Vp8lDsp.SubSampleSize(height, Vp8lDsp.MIN_TRANSFORM_BITS)
            : 0;
        const long maxAlignmentInWords = (31 + sizeof(uint) - 1) / sizeof(uint); // WEBP_ALIGN_CST = 31
        long memSize = imageSize + maxAlignmentInWords + argbScratchSize + maxAlignmentInWords + transformDataSize;
        if (_transformMemSize == 0 || memSize > _transformMemSize)
        {
            // The argb and transform_data views of the C buffer are each at most mem_size words.
            _argb = new uint[memSize];
            _transformData = new uint[memSize];
            _transformMemSize = memSize;
            _argbContent = kEncoderNone;
        }
        _currentWidth = width;
    }

    /// <summary>MakeInputImageCopy.</summary>
    private void MakeInputImageCopy()
    {
        AllocateTransformBuffer(_width, _height);
        if (_argbContent == kEncoderARGB) return;
        Array.Copy(_picArgb, _argb, _width * _height);
        _argbContent = kEncoderARGB;
    }

    /// <summary>ApplyPalette: every pixel is replaced by its palette index (all pixels are in the palette, so the hash /
    /// binary-search variants of libwebp all give this mapping), rows bundled by VP8LBundleColorMap.</summary>
    private static void ApplyPalette(uint[] src, int srcStride, uint[] dst, int dstStride, uint[] palette, int paletteSize,
                                     int width, int height, int xbits)
    {
        byte[] tmpRow = new byte[width];
        var index = new Dictionary<uint, int>(paletteSize);
        for (int i = 0; i < paletteSize; ++i) index.TryAdd(palette[i], i);
        uint prevPix = palette[0];
        uint prevIdx = 0;
        int s = 0, d = 0;
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                uint pix = src[s + x];
                if (pix != prevPix)
                {
                    prevIdx = (uint)index[pix];
                    prevPix = pix;
                }
                tmpRow[x] = (byte)prevIdx;
            }
            Vp8lDsp.BundleColorMap(tmpRow, width, xbits, dst, d);
            s += srcStride;
            d += dstStride;
        }
    }

    /// <summary>MapImageFromPalette.</summary>
    private void MapImageFromPalette()
    {
        int width = _width;
        int height = _height;
        int paletteSize = _paletteSize;
        int xbits;
        if (paletteSize <= 4) xbits = (paletteSize <= 2) ? 3 : 2;
        else xbits = (paletteSize <= 16) ? 1 : 0;
        AllocateTransformBuffer(Vp8lDsp.SubSampleSize(width, xbits), height);
        ApplyPalette(_picArgb, _width, _argb, _currentWidth, _palette, paletteSize, width, height, xbits);
        _argbContent = kEncoderPalette;
    }

    /// <summary>EncodePalette.</summary>
    private void EncodePalette(Vp8lBitWriter bw, bool lowEffort)
    {
        uint[] tmpPalette = new uint[Vp8lDsp.MAX_PALETTE_SIZE];
        int paletteSize = _paletteSize;
        uint[] palette = _palette;
        int encodedPaletteSize = (_palette[paletteSize - 1] == 0 && paletteSize > 17) ? paletteSize - 1 : paletteSize;
        bw.PutBits(TRANSFORM_PRESENT, 1);
        bw.PutBits(COLOR_INDEXING_TRANSFORM, 2);
        bw.PutBits((uint)(encodedPaletteSize - 1), 8);
        for (int i = encodedPaletteSize - 1; i >= 1; --i) tmpPalette[i] = Vp8lDsp.SubPixels(palette[i], palette[i - 1]);
        tmpPalette[0] = palette[0];
        EncodeImageNoHuffman(bw, tmpPalette, _hashChain, _refs, 0, encodedPaletteSize, 1, 20, lowEffort);
    }

    /// <summary>EncodeStreamHook.</summary>
    private void EncodeStreamHook(CrunchConfig[] crunchConfigs, int numCrunchConfigs, bool redAndBlueAlwaysZero, Vp8lBitWriter bw)
    {
        int quality = (int)_quality;
        bool lowEffort = _method == 0;
        int height = _height;
        ulong bestSize = ulong.MaxValue;
        Vp8lBitWriter.State bwInit = bw.Snapshot();
        var bwBest = new Vp8lBitWriter();
        if (numCrunchConfigs > 1) bwBest.CloneFrom(bw);

        for (int idx = 0; idx < numCrunchConfigs; ++idx)
        {
            int entropyIdx = crunchConfigs[idx].EntropyIdx;
            _usePalette = entropyIdx == kPalette || entropyIdx == kPaletteAndSpatial;
            _useSubtractGreen = entropyIdx == kSubGreen || entropyIdx == kSpatialSubGreen;
            _usePredict = entropyIdx == kSpatial || entropyIdx == kSpatialSubGreen || entropyIdx == kPaletteAndSpatial;
            if (lowEffort || _usePalette) _useCrossColor = false;
            else _useCrossColor = redAndBlueAlwaysZero ? false : _usePredict;
            _cacheBits = 0;
            _refs[0].Clear();
            _refs[1].Clear();

            // Apply near-lossless preprocessing.
            bool useNearLossless = (_nearLossless < 100) && !_usePalette && !_usePredict;
            if (useNearLossless)
            {
                AllocateTransformBuffer(_width, _height);
                if (_argbContent != kEncoderNearLossless)
                {
                    Vp8lNearLossless.ApplyNearLossless(_picArgb, _width, _height, _nearLossless, _argb);
                }
                _argbContent = kEncoderNearLossless;
            }
            else
            {
                _argbContent = kEncoderNone;
            }

            if (_usePalette)
            {
                Palette.PaletteSort(crunchConfigs[idx].PaletteSortingType, _picArgb, _width, _height, _paletteSorted,
                                    _paletteSize, _palette);
                EncodePalette(bw, lowEffort);
                MapImageFromPalette();
                if (_paletteSize < (1 << Vp8lDsp.MAX_COLOR_CACHE_BITS))
                {
                    _cacheBits = Vp8lDsp.BitsLog2Floor((uint)_paletteSize) + 1;
                }
            }
            if (_argbContent != kEncoderNearLossless && _argbContent != kEncoderPalette) MakeInputImageCopy();

            if (_useSubtractGreen) ApplySubtractGreen(_currentWidth, height, bw);
            if (_usePredict) ApplyPredictFilter(_currentWidth, height, quality, lowEffort, _useSubtractGreen, bw, out _);
            if (_useCrossColor) ApplyCrossColorFilter(_currentWidth, height, quality, lowEffort, bw, out _);

            bw.PutBits(0, 1); // No more transforms.

            EncodeImageInternal(bw, _argb, _hashChain, _refs, _currentWidth, height, quality, lowEffort, crunchConfigs[idx],
                                ref _cacheBits, _histoBits);

            if ((ulong)bw.NumBytes < bestSize)
            {
                bestSize = (ulong)bw.NumBytes;
                Vp8lBitWriter.Swap(bw, bwBest);
            }
            if (numCrunchConfigs > 1) bw.Reset(bwInit);
        }
        Vp8lBitWriter.Swap(bwBest, bw);
    }

    // ------------------------------------------------------------------ palette.c

    private static class Palette
    {
        private const int COLOR_HASH_SIZE = Vp8lDsp.MAX_PALETTE_SIZE * 4;
        private const int COLOR_HASH_RIGHT_SHIFT = 22;

        /// <summary>GetColorPalette: the sorted palette, or MAX_PALETTE_SIZE + 1 when there are more colours.</summary>
        public static int GetColorPalette(uint[] argb, int width, int height, int stride, uint[] palette)
        {
            int numColors = 0;
            byte[] inUse = new byte[COLOR_HASH_SIZE];
            uint[] colors = new uint[COLOR_HASH_SIZE];
            uint lastPix = ~argb[0];
            int row = 0;
            for (int y = 0; y < height; ++y)
            {
                for (int x = 0; x < width; ++x)
                {
                    if (argb[row + x] == lastPix) continue;
                    lastPix = argb[row + x];
                    int key = Vp8lDsp.HashPix(lastPix, COLOR_HASH_RIGHT_SHIFT);
                    while (true)
                    {
                        if (inUse[key] == 0)
                        {
                            colors[key] = lastPix;
                            inUse[key] = 1;
                            ++numColors;
                            if (numColors > Vp8lDsp.MAX_PALETTE_SIZE) return Vp8lDsp.MAX_PALETTE_SIZE + 1;
                            break;
                        }
                        else if (colors[key] == lastPix)
                        {
                            break;
                        }
                        else
                        {
                            ++key;
                            key &= COLOR_HASH_SIZE - 1;
                        }
                    }
                }
                row += stride;
            }
            numColors = 0;
            for (int i = 0; i < COLOR_HASH_SIZE; ++i)
            {
                if (inUse[i] != 0)
                {
                    palette[numColors] = colors[i];
                    ++numColors;
                }
            }
            Array.Sort(palette, 0, numColors);
            return numColors;
        }

        private static uint PaletteComponentDistance(uint v) => (v <= 128) ? v : (256 - v);

        /// <summary>PaletteColorDistance.</summary>
        private static uint PaletteColorDistance(uint col1, uint col2)
        {
            uint diff = Vp8lDsp.SubPixels(col1, col2);
            const int kMoreWeightForRGBThanForAlpha = 9;
            uint score;
            score = PaletteComponentDistance((diff >> 0) & 0xff);
            score += PaletteComponentDistance((diff >> 8) & 0xff);
            score += PaletteComponentDistance((diff >> 16) & 0xff);
            score *= kMoreWeightForRGBThanForAlpha;
            score += PaletteComponentDistance((diff >> 24) & 0xff);
            return score;
        }

        /// <summary>PaletteHasNonMonotonousDeltas.</summary>
        private static bool PaletteHasNonMonotonousDeltas(uint[] palette, int numColors)
        {
            uint predict = 0x000000;
            byte signFound = 0x00;
            for (int i = 0; i < numColors; ++i)
            {
                uint diff = Vp8lDsp.SubPixels(palette[i], predict);
                byte rd = (byte)((diff >> 16) & 0xff);
                byte gd = (byte)((diff >> 8) & 0xff);
                byte bd = (byte)((diff >> 0) & 0xff);
                if (rd != 0x00) signFound |= (byte)((rd < 0x80) ? 1 : 2);
                if (gd != 0x00) signFound |= (byte)((gd < 0x80) ? 8 : 16);
                if (bd != 0x00) signFound |= (byte)((bd < 0x80) ? 64 : 128);
                predict = palette[i];
            }
            return (signFound & (signFound << 1)) != 0;
        }

        /// <summary>PaletteSortMinimizeDeltas.</summary>
        private static void PaletteSortMinimizeDeltas(uint[] paletteSorted, int numColors, uint[] palette)
        {
            uint predict = 0x00000000;
            Array.Copy(paletteSorted, palette, numColors);
            if (!PaletteHasNonMonotonousDeltas(paletteSorted, numColors)) return;
            if (numColors > 17)
            {
                if (palette[0] == 0)
                {
                    --numColors;
                    (palette[numColors], palette[0]) = (palette[0], palette[numColors]);
                }
            }
            for (int i = 0; i < numColors; ++i)
            {
                int bestIx = i;
                uint bestScore = ~0u;
                for (int k = i; k < numColors; ++k)
                {
                    uint curScore = PaletteColorDistance(palette[k], predict);
                    if (bestScore > curScore)
                    {
                        bestScore = curScore;
                        bestIx = k;
                    }
                }
                (palette[bestIx], palette[i]) = (palette[i], palette[bestIx]);
                predict = palette[i];
            }
        }

        /// <summary>SearchColorNoIdx.</summary>
        private static int SearchColorNoIdx(uint[] sorted, uint color, int numColors)
        {
            int low = 0, hi = numColors;
            if (sorted[low] == color) return low;
            while (true)
            {
                int mid = (low + hi) >> 1;
                if (sorted[mid] == color) return mid;
                else if (sorted[mid] < color) low = mid;
                else hi = mid;
            }
        }

        /// <summary>PrepareMapToPalette.</summary>
        private static void PrepareMapToPalette(uint[] palette, int numColors, uint[] sorted, uint[] idxMap)
        {
            Array.Copy(palette, sorted, numColors);
            Array.Sort(sorted, 0, numColors);
            for (int i = 0; i < numColors; ++i) idxMap[SearchColorNoIdx(sorted, palette[i], numColors)] = (uint)i;
        }

        /// <summary>CoOccurrenceFindMax.</summary>
        private static void CoOccurrenceFindMax(uint[] cooccurrence, uint numColors, out byte c1, out byte c2)
        {
            uint bestSum = 0u;
            uint bestCooccurrence;
            c1 = 0;
            for (uint i = 0; i < numColors; ++i)
            {
                uint sum = 0;
                for (uint j = 0; j < numColors; ++j) sum += cooccurrence[i * numColors + j];
                if (sum > bestSum)
                {
                    bestSum = sum;
                    c1 = (byte)i;
                }
            }
            c2 = 0;
            bestCooccurrence = 0u;
            for (uint i = 0; i < numColors; ++i)
            {
                if (cooccurrence[c1 * numColors + i] > bestCooccurrence)
                {
                    bestCooccurrence = cooccurrence[c1 * numColors + i];
                    c2 = (byte)i;
                }
            }
        }

        /// <summary>CoOccurrenceBuild.</summary>
        private static void CoOccurrenceBuild(uint[] argb, int width, int height, uint[] palette, uint numColors,
                                              uint[] cooccurrence)
        {
            uint[] lines = new uint[2 * width];
            int lineTop = 0;
            int lineCurrent = width;
            int src = 0;
            uint prevPix = ~argb[0];
            uint prevIdx = 0u;
            uint[] idxMap = new uint[Vp8lDsp.MAX_PALETTE_SIZE];
            uint[] paletteSorted = new uint[Vp8lDsp.MAX_PALETTE_SIZE];
            PrepareMapToPalette(palette, (int)numColors, paletteSorted, idxMap);
            for (int y = 0; y < height; ++y)
            {
                for (int x = 0; x < width; ++x)
                {
                    uint pix = argb[src + x];
                    if (pix != prevPix)
                    {
                        prevIdx = idxMap[SearchColorNoIdx(paletteSorted, pix, (int)numColors)];
                        prevPix = pix;
                    }
                    lines[lineCurrent + x] = prevIdx;
                    if (x > 0 && prevIdx != lines[lineCurrent + x - 1])
                    {
                        uint leftIdx = lines[lineCurrent + x - 1];
                        ++cooccurrence[prevIdx * numColors + leftIdx];
                        ++cooccurrence[leftIdx * numColors + prevIdx];
                    }
                    if (y > 0 && prevIdx != lines[lineTop + x])
                    {
                        uint topIdx = lines[lineTop + x];
                        ++cooccurrence[prevIdx * numColors + topIdx];
                        ++cooccurrence[topIdx * numColors + prevIdx];
                    }
                }
                (lineTop, lineCurrent) = (lineCurrent, lineTop);
                src += width;
            }
        }

        /// <summary>PaletteSortModifiedZeng.</summary>
        private static void PaletteSortModifiedZeng(uint[] argb, int width, int height, uint[] paletteIn, uint numColors,
                                                    uint[] palette)
        {
            byte[] remapping = new byte[Vp8lDsp.MAX_PALETTE_SIZE];
            byte[] sumIndex = new byte[Vp8lDsp.MAX_PALETTE_SIZE];
            uint[] sumSum = new uint[Vp8lDsp.MAX_PALETTE_SIZE];
            uint first, last;
            uint numSums;
            if (numColors <= 1) return;
            uint[] cooccurrence = new uint[numColors * numColors];
            CoOccurrenceBuild(argb, width, height, paletteIn, numColors, cooccurrence);

            CoOccurrenceFindMax(cooccurrence, numColors, out remapping[0], out remapping[1]);

            first = 0;
            last = 1;
            numSums = numColors - 2;
            if (numSums > 0)
            {
                int bestSum = 0; // &sums[0]
                sumIndex[0] = 0;
                sumSum[0] = 0;
                uint j = 0;
                for (uint i = 0; i < numColors; ++i)
                {
                    if (i == remapping[0] || i == remapping[1]) continue;
                    sumIndex[j] = (byte)i;
                    sumSum[j] = cooccurrence[i * numColors + remapping[0]] + cooccurrence[i * numColors + remapping[1]];
                    if (sumSum[j] > sumSum[bestSum]) bestSum = (int)j;
                    ++j;
                }

                while (numSums > 0)
                {
                    byte bestIndex = sumIndex[bestSum];
                    int delta = 0;
                    int n = (int)(numColors - numSums);
                    uint ind;
                    for (ind = first, j = 0; (ind + j) % numColors != last + 1; ++j)
                    {
                        ushort lJ = remapping[(ind + j) % numColors];
                        delta += (n - 1 - 2 * (int)j) * (int)cooccurrence[bestIndex * numColors + lJ];
                    }
                    if (delta > 0)
                    {
                        first = (first == 0) ? numColors - 1 : first - 1;
                        remapping[first] = bestIndex;
                    }
                    else
                    {
                        ++last;
                        remapping[last] = bestIndex;
                    }
                    sumIndex[bestSum] = sumIndex[numSums - 1];
                    sumSum[bestSum] = sumSum[numSums - 1];
                    --numSums;
                    bestSum = 0;
                    for (uint i = 0; i < numSums; ++i)
                    {
                        sumSum[i] += cooccurrence[bestIndex * numColors + sumIndex[i]];
                        if (sumSum[i] > sumSum[bestSum]) bestSum = (int)i;
                    }
                }
            }
            for (uint i = 0; i < numColors; ++i) palette[i] = paletteIn[remapping[(first + i) % numColors]];
        }

        /// <summary>PaletteSort.</summary>
        public static void PaletteSort(int method, uint[] argb, int width, int height, uint[] paletteSorted, int numColors,
                                       uint[] palette)
        {
            switch (method)
            {
                case kSortedDefault:
                    if (paletteSorted[0] == 0 && numColors > 17)
                    {
                        Array.Copy(paletteSorted, 1, palette, 0, numColors - 1);
                        palette[numColors - 1] = 0;
                    }
                    else
                    {
                        Array.Copy(paletteSorted, palette, numColors);
                    }
                    return;
                case kMinimizeDelta:
                    PaletteSortMinimizeDeltas(paletteSorted, numColors, palette);
                    return;
                case kModifiedZeng:
                    PaletteSortModifiedZeng(argb, width, height, paletteSorted, (uint)numColors, palette);
                    return;
            }
            throw new InvalidOperationException("PaletteSort: unused sorting method");
        }
    }
}

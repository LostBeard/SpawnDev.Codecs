// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The small steps between libwebp 1.6.0's VP8L encoder stages on the accelerator (BSD, see NOTICE.md:
// src/enc/vp8l_enc.c EncodeImageInternal / EncodeImageNoHuffman / GetHuffBitLengthsAndCodes, src/utils/bit_writer_utils.c
// VP8LPutBits, src/enc/backward_references_enc.c VP8LHashChainFill's start): the header bits (from the host's config or
// from a value a stage left on the device), the StoreImageToBitMask walk's start, the histogram image (symbols << 8 and
// its size) and the Huffman / store descriptors of a set of histograms. Each is one thread (or one a histogram).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>
/// An image encode's job record (ints on the device): the sizes and bits the stage kernels read instead of host values, so
/// a planner kernel can size (or switch off, with a zero size) a stage without a readback.
/// </summary>
public static class Vp8lJob
{
    public const int W = 0, H = 1, CacheBits = 2, HistoBits = 3, Bits = 4, MinBits = 5, MaxQuant = 6, Flags = 7, Ints = 8;

    /// <summary>Flags bit: the subtract-green transform ran before this one (the predictor's near-lossless needs it).</summary>
    public const int FlagSubGreen = 1;
}

/// <summary>Glue kernels between the VP8L encoder stages.</summary>
public static class Vp8lGlueGpu
{
    /// <summary>The code lengths / codes of one histogram's 5 codes: literal (up to 280 + 1024), red, blue, alpha, distance.</summary>
    public const int CodesPerHistogram = 5, CodeInts = Vp8lEntropyGpu.MaxLiteral + 3 * 256 + Vp8lEntropyGpu.NumDistanceCodes;

    /// <summary>The Huffman scratch one histogram's 5 trees need.</summary>
    public const int ScratchPerHistogram = 15 * CodeInts;

    /// <summary>A histogram set's info record: where its pointer list starts, how many histograms, how many trees.</summary>
    public const int InfoInts = 4, InfoPtrAt = 0, InfoCount = 1, InfoTrees = 2;

    /// <summary>The clustered histograms' info record (one thread): the image pointers (the job's layout) and the cluster count.</summary>
    public static void ClusterInfoKernel(Index1D _, ArrayView<int> job, ArrayView<int> w, ArrayView<int> info)
    {
        info[InfoPtrAt] = Vp8lClusterGpu.Layout.FromJob(job).ImagePtr;
        info[InfoCount] = w[Vp8lClusterGpu.ImageSizeIndex];
    }

    private static int CodeOffset(int k) => k == 0 ? 0 : Vp8lEntropyGpu.MaxLiteral + (k - 1) * 256;

    /// <summary>VP8LPutBits of a host value (one thread).</summary>
    public static void PutBitsKernel(Index1D _, ArrayView<int> words, ArrayView<int> state, int value, int nBits)
    {
        int pos = state[Vp8lStoreGpu.SBitPos];
        Vp8lStoreGpu.PutBits(words, ref pos, (uint)value, nBits);
        state[Vp8lStoreGpu.SBitPos] = pos;
    }

    /// <summary>VP8LPutBits of src[at] + add (a value a stage left on the device), one thread.</summary>
    public static void PutBitsFromKernel(Index1D _, ArrayView<int> words, ArrayView<int> state, ArrayView<int> src, int at, int add,
        int nBits)
    {
        int pos = state[Vp8lStoreGpu.SBitPos];
        Vp8lStoreGpu.PutBits(words, ref pos, (uint)(src[at] + add), nBits);
        state[Vp8lStoreGpu.SBitPos] = pos;
    }

    // ------------------------------------------------------------------ device-side bit writers (VP8LBitWriter copies)

    /// <summary>Words a writer's bits occupy.</summary>
    private static int UsedWords(ArrayView<int> state) => (state[Vp8lStoreGpu.SBitPos] + 31) >> 5;

    /// <summary>
    /// A writer copy, the words (one thread a word, launched over the most a writer holds): dst = src up to src's length,
    /// zeroes beyond it up to dst's old length (a writer ORs into zeroed words). Only when flag[at] is set (an always-on
    /// view for a plain copy). The states follow with BwCopyStateKernel (this kernel reads both).
    /// </summary>
    public static void BwCopyWordsKernel(Index1D i, ArrayView<int> srcWords, ArrayView<int> srcState, ArrayView<int> dstWords,
        ArrayView<int> dstState, ArrayView<int> flag, int at)
    {
        if (flag[at] == 0) return;
        int ns = UsedWords(srcState), nd = UsedWords(dstState);
        int n = ns > nd ? ns : nd;
        if (i >= n) return;
        dstWords[i] = i < ns ? srcWords[i] : 0;
    }

    /// <summary>A writer copy, the state (one thread), after BwCopyWordsKernel; only when flag[at] is set.</summary>
    public static void BwCopyStateKernel(Index1D i, ArrayView<int> srcState, ArrayView<int> dstState, ArrayView<int> flag, int at)
    {
        if (flag[at] == 0) return;
        if (i < Vp8lStoreGpu.StateInts) dstState[i] = srcState[i];
    }

    /// <summary>The best-of decision state: the best byte count so far (int.MaxValue = none), the latest decision.</summary>
    public const int BestInts = 4, BestSize = 0, BestFlag = 1, BestOn = 2;

    /// <summary>The best-of start (one thread): no best yet; BestOn = 1 (an always-on flag for plain copies).</summary>
    public static void BestStartKernel(Index1D _, ArrayView<int> best)
    {
        best[BestSize] = int.MaxValue;
        best[BestFlag] = 0;
        best[BestOn] = 1;
    }

    /// <summary>
    /// libwebp's "if (VP8LBitWriterNumBytes(bw) &lt; best) keep it" (one thread): the trial's byte count against the best
    /// so far, strict &lt;; BestFlag says whether the trial becomes the best (the copy kernels read it).
    /// </summary>
    public static void BestDecideKernel(Index1D _, ArrayView<int> trialState, ArrayView<int> best)
    {
        int n = (trialState[Vp8lStoreGpu.SBitPos] + 7) >> 3;
        bool better = n < best[BestSize];
        best[BestFlag] = better ? 1 : 0;
        if (better) best[BestSize] = n;
    }

    /// <summary>StoreImageToBitMask's walk from the start (the bit cursor kept), one thread.</summary>
    public static void StoreImageStartKernel(Index1D _, ArrayView<int> state)
    {
        state[Vp8lStoreGpu.SRef] = 0;
        state[Vp8lStoreGpu.SX] = 0;
        state[Vp8lStoreGpu.SY] = 0;
        state[Vp8lStoreGpu.STileX] = 0;
        state[Vp8lStoreGpu.STileY] = 0;
        state[Vp8lStoreGpu.SCodes] = -1;
    }

    /// <summary>VP8LHashChainFill's start (one thread): position 0 and argb[0] == argb[1] (nothing below 3 pixels).</summary>
    public static void ChainStartKernel(Index1D _, ArrayView<int> argb, ArrayView<int> job, ArrayView<int> state)
    {
        if (job[Vp8lJob.W] * job[Vp8lJob.H] <= 2) return;
        state[Vp8lBackwardRefsGpu.SPos] = 0;
        state[Vp8lBackwardRefsGpu.SFlag] = argb[0] == argb[1] ? 1 : 0;
        state[Vp8lBackwardRefsGpu.SCount] = 0;
        state[Vp8lBackwardRefsGpu.SLastCheck] = 0;
    }

    /// <summary>
    /// EncodeImageInternal's histogram image (one thread): histogram_argb[i] = symbol &lt;&lt; 8 for the n symbols at
    /// symbols[at], and its size (the largest symbol + 1) into outSize[0].
    /// </summary>
    public static void HistoImageKernel(Index1D _, ArrayView<int> job, ArrayView<int> symbols, ArrayView<int> histogramArgb,
        ArrayView<int> outSize)
    {
        // the clustering's symbols (its layout from the job record)
        var L = Vp8lClusterGpu.Layout.FromJob(job);
        int at = L.Symbols, n = L.Raw;
        int size = 0;
        for (int i = 0; i < n; i++)
        {
            int s = symbols[at + i];
            if (s >= size) size = s + 1;
            histogramArgb[i] = s << 8;
        }
        outSize[0] = size;
    }

    /// <summary>
    /// GetHuffBitLengthsAndCodes' layout for histogram c (one thread a histogram): its histogram at hist[ptrs[ptrAt + c]],
    /// the Huffman descriptors of its 5 trees (literal with HistogramNumCodes(palette code bits) symbols, red, blue, alpha:
    /// 256, distance: 40) with outputs at c * CodeInts and scratch at (c % scratchSlots) * ScratchPerHistogram, and the store
    /// descriptors of its 5 codes.
    /// </summary>
    public static void CodeDescKernel(Index1D c, ArrayView<int> ptrs, ArrayView<int> info, ArrayView<int> hist, ArrayView<int> hdesc,
        ArrayView<int> cdesc, int scratchSlots)
    {
        // info: the pointer list's offset in ptrs, the histogram count, then (written here) the tree count
        int ptrAt = info[InfoPtrAt], count = info[InfoCount];
        if (c == 0) info[InfoTrees] = CodesPerHistogram * count;
        if (c >= count) return;
        int hAt = ptrs[ptrAt + c];
        for (int k = 0; k < CodesPerHistogram; k++)
        {
            int n = k == 0 ? Vp8lEntropyGpu.HistogramNumCodes(hist[hAt + Vp8lEntropyGpu.HPaletteCodeBits])
                  : k == 4 ? Vp8lEntropyGpu.NumDistanceCodes : 256;
            int src = k == 0 ? Vp8lEntropyGpu.HLiteral : k == 1 ? Vp8lEntropyGpu.HRed : k == 2 ? Vp8lEntropyGpu.HBlue
                    : k == 3 ? Vp8lEntropyGpu.HAlpha : Vp8lEntropyGpu.HDistance;
            int t = c * CodesPerHistogram + k;
            int outAt = c * CodeInts + CodeOffset(k);
            hdesc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DHist] = hAt + src;
            hdesc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DNum] = n;
            hdesc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DOut] = outAt;
            hdesc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DScratch] = (c % scratchSlots) * ScratchPerHistogram + 15 * CodeOffset(k);
            cdesc[t * Vp8lStoreGpu.CodeDescInts + Vp8lStoreGpu.CNum] = n;
            cdesc[t * Vp8lStoreGpu.CodeDescInts + Vp8lStoreGpu.COff] = outAt;
        }
    }
}

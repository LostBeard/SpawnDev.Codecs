// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8LCreateHuffmanTree on the accelerator (BSD, see NOTICE.md: src/utils/huffman_encode_utils.c:
// OptimizeHuffmanForRle, GenerateOptimalTree, SetBitDepths, ConvertBitDepthsToSymbols), statement for statement as the
// CPU reference (SpawnDev.Codecs.References/Images/WebP/Lossless/Vp8lHuffman.cs) has them, so the code lengths and codes
// are byte-identical with libwebp's. Part of the libwebp-faithful VP8L encoder (Plans/PLAN-Image-Codecs.md, "ALPH byte
// parity with libwebp").
//
// One thread per tree; trees are independent. Everything is ints (counts are libwebp's uint32_t, compared unsigned):
//   desc[t * DescInts + ...]   the tree's histogram offset, symbol count, output offset, scratch offset
//   hist                       the histograms (changed in place by OptimizeHuffmanForRle, as libwebp does)
//   lengths / codes            the code length and the (bit-reversed) code of each symbol
//   scratch                    per tree: ScratchInts(numSymbols) ints (the node array + pool, the RLE flags)
// Two departures in FORM, not in result: qsort becomes a heap sort (CompareHuffmanTrees is a total order: counts, then
// the unique symbol values, so every correct sort gives the same order), and the recursive SetBitDepths becomes a walk
// down the pool (a merged node is copied into the pool after its two children, so a parent's pool index is always above
// its children's).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's Huffman code construction (VP8LCreateHuffmanTree) as an accelerator kernel.</summary>
internal static class Vp8lHuffmanGpu
{
    /// <summary>MAX_ALLOWED_CODE_LENGTH.</summary>
    public const int MaxAllowedCodeLength = 15;

    /// <summary>Ints per tree in the descriptor: histogram offset, symbol count, output offset, scratch offset.</summary>
    public const int DescInts = 4;
    public const int DHist = 0, DNum = 1, DOut = 2, DScratch = 3;

    /// <summary>Scratch ints a tree of <paramref name="numSymbols"/> needs: 3 x n nodes of 4 ints (the tree and its pool),
    /// 2 x n pool depths, n RLE flags.</summary>
    public static int ScratchInts(int numSymbols) => 15 * numSymbols;

    private const int NCount = 0, NValue = 1, NLeft = 2, NRight = 3, NodeInts = 4;

    /// <summary>VP8LCreateHuffmanTree for tree <paramref name="t"/> (one thread a tree).</summary>
    public static void CreateHuffmanTreeKernel(Index1D t, ArrayView<int> desc, ArrayView<int> hist, ArrayView<int> lengths,
        ArrayView<int> codes, ArrayView<int> scratch, ArrayView<int> treeCount, int first, int treeDepthLimit)
    {
        // a batch launched past the live trees does nothing (a stale descriptor would rewrite a live histogram in place)
        if (first + t >= treeCount[0]) return;
        int o = desc[t * DescInts + DOut];
        CreateHuffmanTree(desc[t * DescInts + DHist], desc[t * DescInts + DNum], o, o, desc[t * DescInts + DScratch],
            treeDepthLimit, hist, lengths, codes, scratch);
    }

    /// <summary>
    /// VP8LCreateHuffmanTree as a device function: the n counts at hist[h] (changed in place), the lengths out at
    /// lengths[oLen], the codes at codes[oCode], <see cref="ScratchInts"/>(n) ints of scratch at scratch[s]. The views may be
    /// one buffer (the regions must not overlap).
    /// </summary>
    public static void CreateHuffmanTree(int h, int n, int oLen, int oCode, int s, int treeDepthLimit, ArrayView<int> hist,
        ArrayView<int> lengths, ArrayView<int> codes, ArrayView<int> scratch)
    {
        int nodes = s, depths = s + 12 * n, rle = s + 14 * n;
        for (int i = 0; i < n; i++) { lengths[oLen + i] = 0; scratch[rle + i] = 0; }
        OptimizeHuffmanForRle(n, rle, h, hist, scratch);
        GenerateOptimalTree(h, n, nodes, depths, treeDepthLimit, oLen, hist, scratch, lengths);
        ConvertBitDepthsToSymbols(n, oLen, oCode, lengths, codes);
    }

    private static bool CollapseToStrideAverage(uint a, uint b) => (int)a - (int)b < 4 && (int)b - (int)a < 4;

    /// <summary>OptimizeHuffmanForRle (changes the counts in place).</summary>
    private static void OptimizeHuffmanForRle(int length, int good, int h, ArrayView<int> hist, ArrayView<int> sc)
    {
        for (; length >= 0; --length)
        {
            if (length == 0) return;   // all zeros
            if (hist[h + length - 1] != 0) break;
        }
        {
            uint symbol = (uint)hist[h];
            int stride = 0;
            for (int i = 0; i < length + 1; ++i)
            {
                if (i == length || (uint)hist[h + i] != symbol)
                {
                    if ((symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7))
                    {
                        for (int k = 0; k < stride; ++k) sc[good + i - k - 1] = 1;
                    }
                    stride = 1;
                    if (i != length) symbol = (uint)hist[h + i];
                }
                else
                {
                    ++stride;
                }
            }
        }
        {
            uint stride = 0;
            uint limit = (uint)hist[h];
            uint sum = 0;
            for (int i = 0; i < length + 1; ++i)
            {
                if (i == length || sc[good + i] != 0 || (i != 0 && sc[good + i - 1] != 0) ||
                    !CollapseToStrideAverage((uint)hist[h + i], limit))
                {
                    if (stride >= 4 || (stride >= 3 && sum == 0))
                    {
                        uint count = (sum + stride / 2) / stride;
                        if (count < 1) count = 1;
                        if (sum == 0) count = 0;
                        for (uint k = 0; k < stride; ++k) hist[h + i - (int)k - 1] = (int)count;
                    }
                    stride = 0;
                    sum = 0;
                    if (i < length - 3)
                    {
                        limit = ((uint)hist[h + i] + (uint)hist[h + i + 1] + (uint)hist[h + i + 2] + (uint)hist[h + i + 3] + 2) / 4;
                    }
                    else if (i < length)
                    {
                        limit = (uint)hist[h + i];
                    }
                    else
                    {
                        limit = 0;
                    }
                }
                ++stride;
                if (i != length)
                {
                    sum += (uint)hist[h + i];
                    if (stride >= 4) limit = (sum + stride / 2) / stride;
                }
            }
        }
    }

    /// <summary>CompareHuffmanTrees(a, b) &lt; 0: a higher count first, then the lower value.</summary>
    private static bool Before(ArrayView<int> sc, int a, int b)
    {
        uint ca = (uint)sc[a + NCount], cb = (uint)sc[b + NCount];
        if (ca != cb) return ca > cb;
        return sc[a + NValue] < sc[b + NValue];
    }

    private static void SwapNodes(ArrayView<int> sc, int a, int b)
    {
        for (int f = 0; f < NodeInts; f++)
        {
            int v = sc[a + f];
            sc[a + f] = sc[b + f];
            sc[b + f] = v;
        }
    }

    /// <summary>Sorts nodes [0, count) of the array at <paramref name="baseIdx"/> into CompareHuffmanTrees order (heap sort).</summary>
    private static void SortNodes(ArrayView<int> sc, int baseIdx, int count)
    {
        // max-heap on "after" (the last element in the final order at the root), then repeatedly move the root to the end
        for (int start = count / 2 - 1; start >= 0; start--) SiftDown(sc, baseIdx, start, count);
        for (int end = count - 1; end > 0; end--)
        {
            SwapNodes(sc, baseIdx, baseIdx + end * NodeInts);
            SiftDown(sc, baseIdx, 0, end);
        }
    }

    private static void SiftDown(ArrayView<int> sc, int baseIdx, int root, int count)
    {
        while (true)
        {
            int child = 2 * root + 1;
            if (child >= count) return;
            int c = baseIdx + child * NodeInts;
            // the child that comes LATER in the order
            if (child + 1 < count && Before(sc, c, c + NodeInts)) { child++; c += NodeInts; }
            int r = baseIdx + root * NodeInts;
            if (!Before(sc, r, c)) return;
            SwapNodes(sc, r, c);
            root = child;
        }
    }

    /// <summary>GenerateOptimalTree: the bit depths of the symbols with a nonzero count, at most treeDepthLimit.</summary>
    private static void GenerateOptimalTree(int h, int histogramSize, int nodes, int depths, int treeDepthLimit, int o,
        ArrayView<int> hist, ArrayView<int> sc, ArrayView<int> bitDepths)
    {
        int treeSizeOrig = 0;
        for (int i = 0; i < histogramSize; ++i)
            if (hist[h + i] != 0) ++treeSizeOrig;
        if (treeSizeOrig == 0) return;

        int pool = nodes + treeSizeOrig * NodeInts;   // the pool follows the tree
        for (uint countMin = 1; ; countMin *= 2)
        {
            int treeSize = treeSizeOrig;
            int idx = 0;
            for (int j = 0; j < histogramSize; ++j)
            {
                if (hist[h + j] != 0)
                {
                    uint hc = (uint)hist[h + j];
                    uint count = hc < countMin ? countMin : hc;
                    int nd = nodes + idx * NodeInts;
                    sc[nd + NCount] = (int)count;
                    sc[nd + NValue] = j;
                    sc[nd + NLeft] = -1;
                    sc[nd + NRight] = -1;
                    ++idx;
                }
            }
            SortNodes(sc, nodes, treeSize);

            if (treeSize > 1)
            {
                int treePoolSize = 0;
                while (treeSize > 1)
                {
                    CopyNode(sc, nodes + (treeSize - 1) * NodeInts, pool + treePoolSize++ * NodeInts);
                    CopyNode(sc, nodes + (treeSize - 2) * NodeInts, pool + treePoolSize++ * NodeInts);
                    uint count = (uint)sc[pool + (treePoolSize - 1) * NodeInts + NCount] + (uint)sc[pool + (treePoolSize - 2) * NodeInts + NCount];
                    treeSize -= 2;
                    int k;
                    for (k = 0; k < treeSize; ++k)
                    {
                        if ((uint)sc[nodes + k * NodeInts + NCount] <= count) break;
                    }
                    // memmove(tree + (k + 1), tree + k, (tree_size - k) * sizeof(*tree))
                    for (int m = treeSize - 1; m >= k; m--) CopyNode(sc, nodes + m * NodeInts, nodes + (m + 1) * NodeInts);
                    int nk = nodes + k * NodeInts;
                    sc[nk + NCount] = (int)count;
                    sc[nk + NValue] = -1;
                    sc[nk + NLeft] = treePoolSize - 1;
                    sc[nk + NRight] = treePoolSize - 2;
                    treeSize = treeSize + 1;
                }
                SetBitDepths(sc, nodes, pool, treePoolSize, depths, o, bitDepths);
            }
            else if (treeSize == 1)
            {
                bitDepths[o + sc[nodes + NValue]] = 1;
            }

            int maxDepth = bitDepths[o];
            for (int j = 1; j < histogramSize; ++j)
                if (maxDepth < bitDepths[o + j]) maxDepth = bitDepths[o + j];
            if (maxDepth <= treeDepthLimit) break;
        }
    }

    private static void CopyNode(ArrayView<int> sc, int from, int to)
    {
        for (int f = 0; f < NodeInts; f++) sc[to + f] = sc[from + f];
    }

    /// <summary>
    /// SetBitDepths(&amp;tree[0], pool, bit_depths, 0), without recursion: the root's depth is 0; each pool entry is the child
    /// of a node at a higher pool index (or of the root), so a walk from the top of the pool down meets every parent before
    /// its children (the depths in their own array).
    /// </summary>
    private static void SetBitDepths(ArrayView<int> sc, int nodes, int pool, int poolSize, int depth, int o, ArrayView<int> bitDepths)
    {
        // the depth of each pool entry (at most 2 (n - 1) of them) in its own array
        for (int p = 0; p < poolSize; p++) sc[depth + p] = 0;
        int rootLeft = sc[nodes + NLeft];
        if (rootLeft < 0)
        {
            bitDepths[o + sc[nodes + NValue]] = 0;
            return;
        }
        sc[depth + rootLeft] = 1;
        sc[depth + sc[nodes + NRight]] = 1;
        for (int p = poolSize - 1; p >= 0; p--)
        {
            int nd = pool + p * NodeInts;
            int d = sc[depth + p];
            int left = sc[nd + NLeft];
            if (left >= 0)
            {
                sc[depth + left] = d + 1;
                sc[depth + sc[nd + NRight]] = d + 1;
            }
            else
            {
                bitDepths[o + sc[nd + NValue]] = d;
            }
        }
    }

    /// <summary>ReverseBits(num_bits, bits).</summary>
    private static int ReverseBits(int numBits, uint bits)
    {
        uint retval = 0;
        int i = 0;
        while (i < numBits)
        {
            i += 4;
            retval |= Reverse4(bits & 0xf) << (MaxAllowedCodeLength + 1 - i);
            bits >>= 4;
        }
        retval >>= (MaxAllowedCodeLength + 1 - numBits);
        return (int)retval;
    }

    /// <summary>kReversedBits[v]: the 4 bits of v reversed.</summary>
    private static uint Reverse4(uint v) => ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);

    /// <summary>ConvertBitDepthsToSymbols.</summary>
    private static void ConvertBitDepthsToSymbols(int len, int o, int oc, ArrayView<int> lengths, ArrayView<int> codes)
    {
        // depth_count[0..15] and next_code[0..15] in registers would need arrays: walk the lengths per depth instead
        // (next_code[d] = the code of the first symbol of depth d; symbols of one depth take consecutive codes in order)
        uint code = 0;
        uint prevCount = 0;
        for (int d = 1; d <= MaxAllowedCodeLength; d++)
        {
            // depth_count[0] = 0, so next_code[1] = 0 << 1; next_code[d] = (next_code[d - 1] + depth_count[d - 1]) << 1
            code = (code + prevCount) << 1;
            uint next = code;
            uint count = 0;
            for (int i = 0; i < len; i++)
            {
                if (lengths[o + i] == d)
                {
                    codes[oc + i] = ReverseBits(d, next++);
                    count++;
                }
            }
            prevCount = count;
        }
        for (int i = 0; i < len; i++)
            if (lengths[o + i] == 0) codes[oc + i] = ReverseBits(0, 0);
    }
}

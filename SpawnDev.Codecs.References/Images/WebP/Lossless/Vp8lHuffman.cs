// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0, BSD licence, see NOTICE.md:
// src/utils/huffman_encode_utils.c (OptimizeHuffmanForRle, GenerateOptimalTree, VP8LCreateCompressedHuffmanTree,
// ConvertBitDepthsToSymbols, VP8LCreateHuffmanTree) and the VP8LBitWriter of src/utils/bit_writer_utils.c (64-bit
// accumulator, 32-bit flushes). Statement-for-statement so the code lengths and the written bits are byte-identical.

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

/// <summary>libwebp HuffmanTreeCode.</summary>
internal sealed class HuffmanTreeCode
{
    public int NumSymbols;
    public byte[] CodeLengths;
    public ushort[] Codes;

    public HuffmanTreeCode(int numSymbols)
    {
        NumSymbols = numSymbols;
        CodeLengths = new byte[numSymbols];
        Codes = new ushort[numSymbols];
    }
}

/// <summary>libwebp HuffmanTreeToken.</summary>
internal struct HuffmanTreeToken
{
    public byte Code;
    public byte ExtraBits;
}

/// <summary>libwebp HuffmanTree (a node of the tree / pool).</summary>
internal struct HuffmanTree
{
    public uint TotalCount;
    public int Value;
    public int PoolIndexLeft;
    public int PoolIndexRight;
}

internal static class Vp8lHuffman
{
    private const int MAX_ALLOWED_CODE_LENGTH = 15;

    /// <summary>ValuesShouldBeCollapsedToStrideAverage.</summary>
    private static bool ValuesShouldBeCollapsedToStrideAverage(int a, int b) => Math.Abs(a - b) < 4;

    /// <summary>OptimizeHuffmanForRle: changes 'counts' in place (as libwebp does).</summary>
    private static void OptimizeHuffmanForRle(int length, byte[] goodForRle, uint[] counts)
    {
        int i;
        for (; length >= 0; --length)
        {
            if (length == 0) return; // All zeros.
            if (counts[length - 1] != 0) break;
        }
        {
            uint symbol = counts[0];
            int stride = 0;
            for (i = 0; i < length + 1; ++i)
            {
                if (i == length || counts[i] != symbol)
                {
                    if ((symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7))
                    {
                        for (int k = 0; k < stride; ++k) goodForRle[i - k - 1] = 1;
                    }
                    stride = 1;
                    if (i != length) symbol = counts[i];
                }
                else
                {
                    ++stride;
                }
            }
        }
        {
            uint stride = 0;
            uint limit = counts[0];
            uint sum = 0;
            for (i = 0; i < length + 1; ++i)
            {
                if (i == length || goodForRle[i] != 0 || (i != 0 && goodForRle[i - 1] != 0) ||
                    !ValuesShouldBeCollapsedToStrideAverage((int)counts[i], (int)limit))
                {
                    if (stride >= 4 || (stride >= 3 && sum == 0))
                    {
                        uint count = (sum + stride / 2) / stride;
                        if (count < 1) count = 1;
                        if (sum == 0) count = 0;
                        for (uint k = 0; k < stride; ++k) counts[i - (int)k - 1] = count;
                    }
                    stride = 0;
                    sum = 0;
                    if (i < length - 3)
                    {
                        limit = (counts[i] + counts[i + 1] + counts[i + 2] + counts[i + 3] + 2) / 4;
                    }
                    else if (i < length)
                    {
                        limit = counts[i];
                    }
                    else
                    {
                        limit = 0;
                    }
                }
                ++stride;
                if (i != length)
                {
                    sum += counts[i];
                    if (stride >= 4) limit = (sum + stride / 2) / stride;
                }
            }
        }
    }

    /// <summary>CompareHuffmanTrees: by total_count descending, then value ascending.</summary>
    private sealed class TreeComparer : IComparer<HuffmanTree>
    {
        public static readonly TreeComparer Instance = new();
        public int Compare(HuffmanTree t1, HuffmanTree t2)
        {
            if (t1.TotalCount > t2.TotalCount) return -1;
            if (t1.TotalCount < t2.TotalCount) return 1;
            if (t1.Value == t2.Value) return 0;
            return (t1.Value < t2.Value) ? -1 : 1;
        }
    }

    /// <summary>SetBitDepths.</summary>
    private static void SetBitDepths(HuffmanTree[] buf, int treeIdx, int poolBase, byte[] bitDepths, int level)
    {
        HuffmanTree tree = buf[treeIdx];
        if (tree.PoolIndexLeft >= 0)
        {
            SetBitDepths(buf, poolBase + tree.PoolIndexLeft, poolBase, bitDepths, level + 1);
            SetBitDepths(buf, poolBase + tree.PoolIndexRight, poolBase, bitDepths, level + 1);
        }
        else
        {
            bitDepths[tree.Value] = (byte)level;
        }
    }

    /// <summary>GenerateOptimalTree. 'tree' holds 3 * histogramSize nodes (tree followed by its pool).</summary>
    private static void GenerateOptimalTree(uint[] histogram, int histogramSize, HuffmanTree[] tree, int treeDepthLimit,
                                            byte[] bitDepths)
    {
        int treeSizeOrig = 0;
        for (int i = 0; i < histogramSize; ++i)
        {
            if (histogram[i] != 0) ++treeSizeOrig;
        }
        if (treeSizeOrig == 0) return;

        int poolBase = treeSizeOrig;
        for (uint countMin = 1; ; countMin *= 2)
        {
            int treeSize = treeSizeOrig;
            int idx = 0;
            for (int j = 0; j < histogramSize; ++j)
            {
                if (histogram[j] != 0)
                {
                    uint count = (histogram[j] < countMin) ? countMin : histogram[j];
                    tree[idx].TotalCount = count;
                    tree[idx].Value = j;
                    tree[idx].PoolIndexLeft = -1;
                    tree[idx].PoolIndexRight = -1;
                    ++idx;
                }
            }

            Array.Sort(tree, 0, treeSize, TreeComparer.Instance);

            if (treeSize > 1)
            {
                int treePoolSize = 0;
                while (treeSize > 1)
                {
                    tree[poolBase + treePoolSize++] = tree[treeSize - 1];
                    tree[poolBase + treePoolSize++] = tree[treeSize - 2];
                    uint count = tree[poolBase + treePoolSize - 1].TotalCount + tree[poolBase + treePoolSize - 2].TotalCount;
                    treeSize -= 2;
                    {
                        int k;
                        for (k = 0; k < treeSize; ++k)
                        {
                            if (tree[k].TotalCount <= count) break;
                        }
                        Array.Copy(tree, k, tree, k + 1, treeSize - k);
                        tree[k].TotalCount = count;
                        tree[k].Value = -1;
                        tree[k].PoolIndexLeft = treePoolSize - 1;
                        tree[k].PoolIndexRight = treePoolSize - 2;
                        treeSize = treeSize + 1;
                    }
                }
                SetBitDepths(tree, 0, poolBase, bitDepths, 0);
            }
            else if (treeSize == 1)
            {
                bitDepths[tree[0].Value] = 1;
            }

            {
                int maxDepth = bitDepths[0];
                for (int j = 1; j < histogramSize; ++j)
                {
                    if (maxDepth < bitDepths[j]) maxDepth = bitDepths[j];
                }
                if (maxDepth <= treeDepthLimit) break;
            }
        }
    }

    /// <summary>CodeRepeatedValues.</summary>
    private static int CodeRepeatedValues(int repetitions, HuffmanTreeToken[] tokens, int t, int value, int prevValue)
    {
        if (value != prevValue)
        {
            tokens[t].Code = (byte)value;
            tokens[t].ExtraBits = 0;
            ++t;
            --repetitions;
        }
        while (repetitions >= 1)
        {
            if (repetitions < 3)
            {
                for (int i = 0; i < repetitions; ++i)
                {
                    tokens[t].Code = (byte)value;
                    tokens[t].ExtraBits = 0;
                    ++t;
                }
                break;
            }
            else if (repetitions < 7)
            {
                tokens[t].Code = 16;
                tokens[t].ExtraBits = (byte)(repetitions - 3);
                ++t;
                break;
            }
            else
            {
                tokens[t].Code = 16;
                tokens[t].ExtraBits = 3;
                ++t;
                repetitions -= 6;
            }
        }
        return t;
    }

    /// <summary>CodeRepeatedZeros.</summary>
    private static int CodeRepeatedZeros(int repetitions, HuffmanTreeToken[] tokens, int t)
    {
        while (repetitions >= 1)
        {
            if (repetitions < 3)
            {
                for (int i = 0; i < repetitions; ++i)
                {
                    tokens[t].Code = 0;
                    tokens[t].ExtraBits = 0;
                    ++t;
                }
                break;
            }
            else if (repetitions < 11)
            {
                tokens[t].Code = 17;
                tokens[t].ExtraBits = (byte)(repetitions - 3);
                ++t;
                break;
            }
            else if (repetitions < 139)
            {
                tokens[t].Code = 18;
                tokens[t].ExtraBits = (byte)(repetitions - 11);
                ++t;
                break;
            }
            else
            {
                tokens[t].Code = 18;
                tokens[t].ExtraBits = 0x7f;
                ++t;
                repetitions -= 138;
            }
        }
        return t;
    }

    /// <summary>VP8LCreateCompressedHuffmanTree.</summary>
    public static int CreateCompressedHuffmanTree(HuffmanTreeCode tree, HuffmanTreeToken[] tokens)
    {
        int t = 0;
        int depthSize = tree.NumSymbols;
        int prevValue = 8;
        int i = 0;
        while (i < depthSize)
        {
            int value = tree.CodeLengths[i];
            int k = i + 1;
            while (k < depthSize && tree.CodeLengths[k] == value) ++k;
            int runs = k - i;
            if (value == 0)
            {
                t = CodeRepeatedZeros(runs, tokens, t);
            }
            else
            {
                t = CodeRepeatedValues(runs, tokens, t, value, prevValue);
                prevValue = value;
            }
            i += runs;
        }
        return t;
    }

    private static readonly byte[] kReversedBits = { 0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf };

    /// <summary>ReverseBits.</summary>
    private static uint ReverseBits(int numBits, uint bits)
    {
        uint retval = 0;
        int i = 0;
        while (i < numBits)
        {
            i += 4;
            retval |= (uint)kReversedBits[bits & 0xf] << (MAX_ALLOWED_CODE_LENGTH + 1 - i);
            bits >>= 4;
        }
        retval >>= (MAX_ALLOWED_CODE_LENGTH + 1 - numBits);
        return retval;
    }

    /// <summary>ConvertBitDepthsToSymbols.</summary>
    private static void ConvertBitDepthsToSymbols(HuffmanTreeCode tree)
    {
        uint[] nextCode = new uint[MAX_ALLOWED_CODE_LENGTH + 1];
        int[] depthCount = new int[MAX_ALLOWED_CODE_LENGTH + 1];
        int len = tree.NumSymbols;
        for (int i = 0; i < len; ++i) ++depthCount[tree.CodeLengths[i]];
        depthCount[0] = 0;
        nextCode[0] = 0;
        {
            uint code = 0;
            for (int i = 1; i <= MAX_ALLOWED_CODE_LENGTH; ++i)
            {
                code = (code + (uint)depthCount[i - 1]) << 1;
                nextCode[i] = code;
            }
        }
        for (int i = 0; i < len; ++i)
        {
            int codeLength = tree.CodeLengths[i];
            tree.Codes[i] = (ushort)ReverseBits(codeLength, nextCode[codeLength]++);
        }
    }

    /// <summary>VP8LCreateHuffmanTree. 'histogram' is modified in place (OptimizeHuffmanForRle), as in libwebp.</summary>
    public static void CreateHuffmanTree(uint[] histogram, int treeDepthLimit, HuffmanTreeCode huffCode)
    {
        int numSymbols = huffCode.NumSymbols;
        byte[] bufRle = new byte[numSymbols];
        HuffmanTree[] huffTree = new HuffmanTree[3 * numSymbols];
        OptimizeHuffmanForRle(numSymbols, bufRle, histogram);
        GenerateOptimalTree(histogram, numSymbols, huffTree, treeDepthLimit, huffCode.CodeLengths);
        ConvertBitDepthsToSymbols(huffCode);
    }
}

/// <summary>libwebp VP8LBitWriter (64-bit accumulator, flushes 32 bits at a time, little endian).</summary>
internal sealed class Vp8lBitWriter
{
    public byte[] Buf = new byte[1024];
    public int Cur;
    public ulong Bits;
    public int Used;

    /// <summary>The fields 'bw_init = *bw' captures (Bits, Used, the cursor offset).</summary>
    public readonly struct State
    {
        public readonly ulong Bits;
        public readonly int Used;
        public readonly int Cur;
        public State(ulong bits, int used, int cur) { Bits = bits; Used = used; Cur = cur; }
    }

    public State Snapshot() => new(Bits, Used, Cur);

    private void EnsureCapacity(int size)
    {
        if (size <= Buf.Length) return;
        int n = Buf.Length;
        while (n < size) n *= 2;
        Array.Resize(ref Buf, n);
    }

    /// <summary>VP8LPutBits (sizeof(vp8l_wtype_t) == 4 path).</summary>
    public void PutBits(uint bits, int nBits)
    {
        if (nBits > 0)
        {
            if (Used >= 32) FlushBits();
            Bits |= (ulong)bits << Used;
            Used += nBits;
        }
    }

    /// <summary>VP8LPutBitsFlushBits.</summary>
    private void FlushBits()
    {
        EnsureCapacity(Cur + 4);
        uint w = (uint)Bits;
        Buf[Cur] = (byte)w;
        Buf[Cur + 1] = (byte)(w >> 8);
        Buf[Cur + 2] = (byte)(w >> 16);
        Buf[Cur + 3] = (byte)(w >> 24);
        Cur += 4;
        Bits >>= 32;
        Used -= 32;
    }

    /// <summary>VP8LBitWriterNumBytes.</summary>
    public int NumBytes => Cur + ((Used + 7) >> 3);

    /// <summary>VP8LBitWriterClone(src, this).</summary>
    public void CloneFrom(Vp8lBitWriter src)
    {
        EnsureCapacity(src.Cur);
        Array.Copy(src.Buf, Buf, src.Cur);
        Bits = src.Bits;
        Used = src.Used;
        Cur = src.Cur;
    }

    /// <summary>VP8LBitWriterReset(bw_init, this).</summary>
    public void Reset(State init)
    {
        Bits = init.Bits;
        Used = init.Used;
        Cur = init.Cur;
    }

    /// <summary>VP8LBitWriterSwap.</summary>
    public static void Swap(Vp8lBitWriter a, Vp8lBitWriter b)
    {
        (a.Buf, b.Buf) = (b.Buf, a.Buf);
        (a.Cur, b.Cur) = (b.Cur, a.Cur);
        (a.Bits, b.Bits) = (b.Bits, a.Bits);
        (a.Used, b.Used) = (b.Used, a.Used);
    }

    /// <summary>VP8LBitWriterFinish: flushes the leftover bits and returns the written bytes.</summary>
    public byte[] Finish()
    {
        EnsureCapacity(Cur + ((Used + 7) >> 3));
        while (Used > 0)
        {
            Buf[Cur++] = (byte)Bits;
            Bits >>= 8;
            Used -= 8;
        }
        Used = 0;
        return Buf.AsSpan(0, Cur).ToArray();
    }
}

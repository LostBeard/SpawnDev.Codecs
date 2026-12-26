// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, the compressed header of every frame: which of the frame's probabilities it changes, and to what (Plans/PLAN-VP9-Encoder-Inter-Frames.md, S5).
// The symbol pass has counted the frame's symbols (Vp9BlockSymbols, the decoder's FRAME_COUNTS), which do not depend on the probabilities. For every
// probability one thread tries all the values the header can change it to and takes the one that saves the most bits, the bits of the change included; one
// thread then writes the header from the decoder's own segment table (Vp9CompressedHeaderKernels.BuildSegments, libvpx read_compressed_header). The encoder
// loads the new probabilities by reading that header back with the decoder's reader.

using ILGPU;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9ProbabilityUpdate
{
    /// <summary>Ints per probability in <see cref="Nodes"/>: where its counts start, where those of its 1 start, where they end, whether it is one of the vectors'.</summary>
    private const int NodeStride = 4;

    /// <summary>
    /// For every probability of a frame context (<see cref="Vp9Ctx"/>) the counts (<see cref="Vp9Cnt"/>) of the symbols coded with a 0 of it, then of those with a 1:
    /// count index + 1, negative where it is subtracted. The same pairs as the backward adaptation's (<see cref="Vp9AdaptKernels.AdaptKernel"/>).
    /// </summary>
    internal static int[] BuildNodes()
    {
        var zeros = new int[Vp9Ctx.Bytes][];
        var ones = new int[Vp9Ctx.Bytes][];
        void Pair(int prob, int count)
        {
            zeros[prob] = new[] { count + 1 };
            ones[prob] = new[] { count + 2 };
        }
        void Tree(int tree, int size, int probs, int count)
        {
            // an entry: the next node, or minus a symbol
            IEnumerable<int> Symbols(int entry) => entry <= 0 ? new[] { count - entry + 1 } : Symbols(Vp9T.Packed[tree + entry]).Concat(Symbols(Vp9T.Packed[tree + entry + 1]));
            for (int node = 0; node < size; node += 2)
            {
                zeros[probs + node / 2] = Symbols(Vp9T.Packed[tree + node]).ToArray();
                ones[probs + node / 2] = Symbols(Vp9T.Packed[tree + node + 1]).ToArray();
            }
        }
        for (int k = 0; k < 4 * 2 * 2 * 6 * 6; k++)
        {
            // counted: ZERO, ONE, TWO and up, end of block; and how often the end was asked for
            int p = Vp9Ctx.Coef + k * 3, c = Vp9Cnt.Coef + k * 4 + 1;
            zeros[p] = new[] { c + 3 };
            ones[p] = new[] { Vp9Cnt.EobBranch + k + 1, -(c + 3) };
            zeros[p + 1] = new[] { c };
            ones[p + 1] = new[] { c + 1, c + 2 };
            zeros[p + 2] = new[] { c + 1 };
            ones[p + 2] = new[] { c + 2 };
        }
        for (int k = 0; k < 4; k++) Pair(Vp9Ctx.IntraInter + k, Vp9Cnt.IntraInter + k * 2);
        for (int k = 0; k < 5; k++) Pair(Vp9Ctx.CompInter + k, Vp9Cnt.CompInter + k * 2);
        for (int k = 0; k < 5; k++) Pair(Vp9Ctx.CompRef + k, Vp9Cnt.CompRef + k * 2);
        for (int k = 0; k < 10; k++) Pair(Vp9Ctx.SingleRef + k, Vp9Cnt.SingleRef + k * 2);
        for (int k = 0; k < 3; k++) Pair(Vp9Ctx.Skip + k, Vp9Cnt.Skip + k * 2);
        for (int k = 0; k < 7; k++) Tree(Vp9T.InterModeTree, 6, Vp9Ctx.InterMode + k * 3, Vp9Cnt.InterMode + k * 4);
        for (int k = 0; k < 4; k++) Tree(Vp9T.IntraModeTree, 18, Vp9Ctx.YMode + k * 9, Vp9Cnt.YMode + k * 10);
        for (int k = 0; k < 10; k++) Tree(Vp9T.IntraModeTree, 18, Vp9Ctx.UvMode + k * 9, Vp9Cnt.UvMode + k * 10);
        for (int k = 0; k < 16; k++) Tree(Vp9T.PartitionTree, 6, Vp9Ctx.Partition + k * 3, Vp9Cnt.Partition + k * 4);
        for (int k = 0; k < 4; k++) Tree(Vp9T.SwitchableInterpTree, 4, Vp9Ctx.SwitchableInterp + k * 2, Vp9Cnt.SwitchableInterp + k * 3);
        for (int k = 0; k < 2; k++)
            for (int size = 1; size <= 3; size++)
            {
                // unary: the size is this one, or a larger one
                int p = size == 1 ? Vp9Ctx.Tx8 + k : size == 2 ? Vp9Ctx.Tx16 + k * 2 : Vp9Ctx.Tx32 + k * 3;
                int c = size == 1 ? Vp9Cnt.Tx8 + k * 2 : size == 2 ? Vp9Cnt.Tx16 + k * 3 : Vp9Cnt.Tx32 + k * 4;
                for (int s = 0; s < size; s++)
                {
                    zeros[p + s] = new[] { c + s + 1 };
                    ones[p + s] = Enumerable.Range(c + s + 2, size - s).ToArray();
                }
            }
        Tree(Vp9T.MvJointTree, 6, Vp9Ctx.MvJoints, Vp9Cnt.MvJoints);
        for (int k = 0; k < 2; k++)
        {
            int p = Vp9Ctx.MvComp + k * Vp9Ctx.MvCompStride, c = Vp9Cnt.MvComp + k * Vp9Cnt.MvCompStride;
            Pair(p + Vp9Ctx.MvSign, c + Vp9Cnt.MvSign);
            Tree(Vp9T.MvClassTree, 20, p + Vp9Ctx.MvClasses, c + Vp9Cnt.MvClasses);
            Pair(p + Vp9Ctx.MvClass0, c + Vp9Cnt.MvClass0);
            for (int j = 0; j < 10; j++) Pair(p + Vp9Ctx.MvBits + j, c + Vp9Cnt.MvBits + j * 2);
            for (int j = 0; j < 2; j++) Tree(Vp9T.MvFpTree, 6, p + Vp9Ctx.MvClass0Fp + j * 3, c + Vp9Cnt.MvClass0Fp + j * 4);
            Tree(Vp9T.MvFpTree, 6, p + Vp9Ctx.MvFp, c + Vp9Cnt.MvFp);
            for (int j = 0; j < 2; j++)
            {
                // decoders count a bit that is not coded as a 1: those cost nothing
                int prob = p + (j == 0 ? Vp9Ctx.MvClass0Hp : Vp9Ctx.MvHp), count = c + (j == 0 ? Vp9Cnt.MvClass0Hp : Vp9Cnt.MvHp);
                zeros[prob] = new[] { count + 1 };
                ones[prob] = new[] { count + 2, -(Vp9InterEntropy.ImpliedCounts - Vp9InterEntropy.Counts + k * 2 + j + 1) };
            }
        }
        var nodes = new List<int>(new int[Vp9Ctx.Bytes * NodeStride]);
        for (int p = 0; p < Vp9Ctx.Bytes; p++)
        {
            nodes[p * NodeStride] = nodes.Count;
            nodes.AddRange(zeros[p]);
            nodes[p * NodeStride + 1] = nodes.Count;
            nodes.AddRange(ones[p]);
            nodes[p * NodeStride + 2] = nodes.Count;
            nodes[p * NodeStride + 3] = p >= Vp9Ctx.MvJoints ? 1 : 0;
        }
        return nodes.ToArray();
    }

    /// <summary>
    /// Thread = a probability of the current context: the change to it that saves the most, to <paramref name="choices"/>[2 * i] (0: none, else the code the header has for it
    /// + 1) and what it saves, in 1/512 bit, to [2 * i + 1]. <paramref name="state"/>: the frame's counts at <see cref="Vp9InterEntropy.Counts"/>, those of the tokens
    /// from TWO on at <see cref="Vp9InterEntropy.TokenCounts"/>.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D i, ArrayView<int> state, ArrayView<int> contexts, ArrayView<int> t, ArrayView<int> nodes, ArrayView<int> choices)
    {
        int old = contexts[Vp9Ctx.Current * Vp9Ctx.Bytes + i], node = i * NodeStride;
        long zeros = 0, ones = 0;
        int from = nodes[node], middle = nodes[node + 1], end = nodes[node + 2];
        for (int k = from; k < end; k++)
        {
            int entry = nodes[k], count = state[Vp9InterEntropy.Counts + (entry < 0 ? -entry : entry) - 1];
            if (entry < 0) count = -count;
            if (k < middle) zeros += count;
            else ones += count;
        }
        // a coefficient's third probability is also the pivot of the larger tokens' (vp9_pareto8_full)
        int coef = i - Vp9Ctx.Coef;
        bool pivot = coef >= 0 & coef < Vp9InterEntropy.TokenCells * 3 & coef % 3 == 2;
        int tokens = Vp9InterEntropy.TokenCounts + coef / 3 * 9;
        bool vector = nodes[node + 3] != 0;
        int change = Vp9EncodeCost.Bit(t, 1, UpdateProb) - Vp9EncodeCost.Bit(t, 0, UpdateProb);

        long before = 0, best = 0;
        int code = 0;
        int tries = zeros + ones == 0 ? 0 : vector ? 128 : 254;
        for (int k = -1; k < tries; k++)   // first what it costs unchanged
        {
            int p = old, bits = 0;
            if (k >= 0)
            {
                bits = 7;
                if (!vector) Code(k, out bits);
                p = vector ? (k << 1) | 1 : Vp9CompressedHeaderKernels.InvRemapProb(t[Vp9EncT.InvMap + k], old);
            }
            long cost = zeros * t[Vp9EncT.BitCost + p] + ones * t[Vp9EncT.BitCost + 256 - p];
            if (pivot)
                for (int token = 0; token < 9; token++) cost += (long)state[tokens + token] * t[Vp9EncT.TokenCost + p * 9 + token];
            long saves = before - cost - change - bits * 512;
            if (k < 0) before = cost;
            else if (saves > best)
            {
                best = saves;
                code = k + 1;
            }
        }
        choices[2 * i] = code;
        choices[2 * i + 1] = best < 1 << 20 ? (int)best : 1 << 20;   // hundreds of them are summed; that much is worth any flag
    }

    /// <summary>
    /// One thread: the compressed header with the changes in <paramref name="choices"/>; its length to <paramref name="outLen"/>[0]. <paramref name="key"/> 1: a key frame (nothing
    /// after the skip probabilities); <paramref name="txMode"/>: 4 TX_MODE_SELECT, 3 ALLOW_32X32, 0 ONLY_4X4 (a lossless frame: decoders know, nothing is coded); <paramref name="switches"/> 1: blocks have filters of
    /// their own; 2: a reference has a sign bias, so blocks could have two references, and the header says whether they may; 4: they may (REFERENCE_MODE_SELECT); 8: vectors can
    /// have eighths of a pixel.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CompressedHeaderKernel(Index1D index, ArrayView<byte> outBuf, ArrayView<long> outLen, ArrayView<int> segments, ArrayView<int> choices,
        ArrayView<int> t, int key, int txMode, int switches)
    {
        var state = Vp8BoolEncoderGpu.Init();
        Vp8BoolEncoderGpu.EncodeBool(ref state, outBuf, 0, 128);   // marker bit
        bool coefs = false;
        int count = (int)(segments.Length / 4);
        for (int s = 0; s < count; s++)
        {
            int kind = segments[s * 4], condition = segments[s * 4 + 1], at = segments[s * 4 + 2], items = segments[s * 4 + 3];
            bool on = condition == Vp9CompressedHeaderKernels.CondAlways
                | (condition == Vp9CompressedHeaderKernels.CondTxSelect & txMode == 4)
                | (condition == Vp9CompressedHeaderKernels.CondCoefUpdate & coefs)
                | (condition == Vp9CompressedHeaderKernels.CondSwitchable & (switches & 1) != 0)
                | (condition == Vp9CompressedHeaderKernels.CondAllowHp & (switches & 8) != 0)
                | ((condition == Vp9CompressedHeaderKernels.CondRefSelect | condition == Vp9CompressedHeaderKernels.CondNotSingle) & (switches & 4) != 0)
                | ((condition == Vp9CompressedHeaderKernels.CondInter | condition == Vp9CompressedHeaderKernels.CondNotCompoundOnly) & key == 0);
            bool changes = kind == Vp9CompressedHeaderKernels.SegDiff | kind == Vp9CompressedHeaderKernels.SegMv;
            if (!changes) items = kind == Vp9CompressedHeaderKernels.SegRefMode ? (switches >> 1) & 1 : 1;   // without a sign bias compound prediction is not allowed: no reference mode bit
            if (txMode == 0)
            {
                if (kind == Vp9CompressedHeaderKernels.SegTxMode) on = false;
                if (kind == Vp9CompressedHeaderKernels.SegCoefBit & at > 0)   // read_coef_probs: only the sizes the frame can have
                {
                    on = false;
                    coefs = false;
                }
            }
            if (!on) items = 0;
            for (int k = 0; k < items; k++)
            {
                // a flag of one or more bits, then a code at probability 128
                int flag, flagBits = 1, flagProb = 128, code = 0, codeBits = 0;
                if (changes)
                {
                    int choice = choices[2 * (at + k)];
                    flag = choice > 0 ? 1 : 0;
                    flagProb = UpdateProb;
                    if (choice > 0)
                    {
                        code = choice - 1;
                        codeBits = 7;
                        if (kind == Vp9CompressedHeaderKernels.SegDiff) code = Code(choice - 1, out codeBits);
                    }
                }
                else if (kind == Vp9CompressedHeaderKernels.SegTxMode)
                {
                    flag = 3 * 2 + txMode - 3;   // read_tx_mode: ALLOW_32X32, then TX_MODE_SELECT or not
                    flagBits = 3;
                }
                else if (kind == Vp9CompressedHeaderKernels.SegRefMode)
                {
                    // read_frame_reference_mode: SINGLE_REFERENCE 0, REFERENCE_MODE_SELECT 11
                    flagBits = 1 + ((switches >> 2) & 1);
                    flag = flagBits == 2 ? 3 : 0;
                }
                else
                {
                    // read_coef_probs: whether any of this transform size's probabilities changes; if so each has a flag
                    int saves = -(2 * 2 * (3 + 5 * 6) * 3) * Vp9EncodeCost.Bit(t, 0, UpdateProb);
                    for (int p = 0; p < 432; p++) saves += choices[2 * (Vp9Ctx.Coef + at * 432 + p) + 1];
                    coefs = saves > 0;
                    flag = coefs ? 1 : 0;
                }
                for (int b = flagBits + codeBits - 1; b >= 0; b--)
                {
                    int bit = b >= codeBits ? (flag >> (b - codeBits)) & 1 : (code >> b) & 1;
                    Vp8BoolEncoderGpu.EncodeBool(ref state, outBuf, bit, b >= codeBits ? flagProb : 128);
                }
            }
        }
        Vp8BoolEncoderGpu.StopVp9(ref state, outBuf);
        outLen[0] = state.OutLen;
    }

    /// <summary>libvpx DIFF_UPDATE_PROB and MV_UPDATE_PROB: the probability of a flag that says "unchanged".</summary>
    private const int UpdateProb = 252;

    /// <summary>The bits of a change's index (libvpx encode_term_subexp, 0 .. 253): 0 and 4 bits, 10 and 4, 110 and 5, or 111 and 7 or 8.</summary>
    private static int Code(int delta, out int bits)
    {
        int code = delta;
        bits = 5;
        if (delta >= 128 + 1)
        {
            code = (7 << 8) | (delta - 64 + 65);
            bits = 11;
        }
        else if (delta >= 64)
        {
            code = (7 << 7) | (delta - 64);
            bits = 10;
        }
        else if (delta >= 32)
        {
            code = (6 << 5) | (delta - 32);
            bits = 8;
        }
        else if (delta >= 16)
        {
            code = (2 << 4) | (delta - 16);
            bits = 6;
        }
        return code;
    }
}

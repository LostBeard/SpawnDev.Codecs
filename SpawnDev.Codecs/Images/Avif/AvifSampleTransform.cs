// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Sample transforms ('sato' items of AOMedia's AV1 Image File Format): a picture whose samples are computed from those of others by an expression in 32-bit integers. That is how AVIF files
// hold 16 bits a sample, of which AV1 codes 12 at most. The rules, and what overflows do, are libavif's (sampletransform.c and read.c, BSD 2-Clause, see NOTICE.md).
//
// The expression is in postfix notation. The host walks through it and keeps the stack; an operator is one launch over a range of samples, whose operands are ranges of one buffer or
// constants, so that no kernel needs a stack and any expression can be computed.

using System.Buffers.Binary;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>The expression of a sato item.</summary>
internal sealed class AvifExpression
{
    public const int Negation = 64, Absolute = 65, Not = 66, Log2 = 67, Sum = 128, Difference = 129, Product = 130, Quotient = 131, And = 132, Or = 133, Xor = 134, Power = 135, Least = 136, Most = 137;

    /// <summary>0: a constant, 1 to 32: an input's sample, others: an operator.</summary>
    public readonly (int Kind, int Constant)[] Tokens;
    /// <summary>The most values the stack holds.</summary>
    public readonly int Deepest;

    /// <param name="tokens">Constants, inputs, and operators that are known.</param>
    /// <param name="inputs">How many pictures there are.</param>
    public AvifExpression((int Kind, int Constant)[] tokens, int inputs)
    {
        Tokens = tokens;
        int held = 0;
        foreach (var (kind, _) in tokens)
        {
            if (kind <= 32)
            {
                if (kind > inputs) throw AvifFile.Damaged($"a sample transform of {inputs} pictures that names number {kind}");
                held++;
            }
            else if (kind is >= Negation and <= Log2) { if (held < 1) throw AvifFile.Damaged("a sample transform with an operator without a value"); }
            else if (--held < 1) throw AvifFile.Damaged("a sample transform with an operator without two values");
            Deepest = Math.Max(Deepest, held);
        }
        if (held != 1) throw AvifFile.Damaged($"a sample transform that leaves {held} values");
    }

    /// <summary>Whether an item's data are of the form that is known here: version 0, computed in 32 bits.</summary>
    public static bool IsKnown(ReadOnlySpan<byte> d) => d.Length >= 1 && d[0] >> 6 == 0 && (d[0] & 3) == 2;

    public static AvifExpression Read(ReadOnlySpan<byte> d, int inputs)
    {
        if (d.Length < 2 || d[1] == 0) throw AvifFile.Damaged("a sample transform without an expression");
        var tokens = new (int, int)[d[1]];
        int p = 2;
        for (int k = 0; k < tokens.Length; k++)
        {
            if (p >= d.Length || d[p] == 0 && p + 5 > d.Length) throw AvifFile.Damaged("a sample transform that ends too early");
            int kind = d[p++];
            // (nobody knows how many values it takes, nor what may follow it: what comes behind it cannot be judged)
            if (kind is not (<= 32 or >= Negation and <= Log2 or >= Sum and <= Most)) throw new NotSupportedException($"AVIF: the operator {kind} of a sample transform is not known here.");
            tokens[k] = (kind, kind == 0 ? BinaryPrimitives.ReadInt32BigEndian(d[p..]) : 0);
            if (kind == 0) p += 4;
        }
        if (p != d.Length) throw AvifFile.Damaged($"a sample transform with {d.Length - p} bytes too many");
        return new AvifExpression(tokens, inputs);
    }
}

/// <summary>A picture made by a sample transform.</summary>
/// <param name="Expression">What is computed.</param>
/// <param name="Inputs">The pictures it is computed from.</param>
/// <param name="Depth">Bits a sample of the result: 8, 10, 12 or 16.</param>
internal sealed record AvifSampleTransform(AvifExpression Expression, AvifItem[] Inputs, int Depth);

/// <summary>An operator's launch: positions in the stack's buffer, or constants.</summary>
public struct AvifOperateArg
{
    /// <summary>The operator's token.</summary>
    public int Operator;
    /// <summary>Where the operands' values begin, or -1 for the constant; an operator with one operand has no right one.</summary>
    public int LeftAt, RightAt, LeftConstant, RightConstant;
    /// <summary>Where the results go.</summary>
    public int To;
}

internal sealed class AvifTransformKernels : IDisposable
{
    /// <summary>Values the stack's buffer has at most: 64 MB. Larger pictures are computed part by part.</summary>
    internal const int MostValues = 16 << 20;
    private readonly Accelerator _accelerator;
    private readonly StageBuffer<int> _stack;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int, int> _load = null!;
    private Action<Index1D, ArrayView<int>, AvifOperateArg> _operate = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, int, int, int, int> _store = null!;
    private Task? _kernelsLoad;

    public AvifTransformKernels(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _stack = new StageBuffer<int>(accelerator);
    }

    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, () => KernelLoadBatch.TogetherAsync(_accelerator,
                async () => _load = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int, int>(LoadKernel),
                async () => _operate = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, AvifOperateArg>(OperateKernel),
                async () => _store = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, int, int, int, int>(StoreKernel)));
        return _kernelsLoad;
    }

    /// <summary>
    /// Queue the expression for <paramref name="samples"/> samples. The kernels are loaded.
    /// </summary>
    /// <param name="expression">What to compute.</param>
    /// <param name="inputs">The inputs' planes and whether a sample has two bytes.</param>
    /// <param name="samples">How many samples.</param>
    /// <param name="output">Gets the results, cut to the depth: one byte each for 8 bits, else two.</param>
    /// <param name="depth">The output's bits a sample.</param>
    /// <param name="most">For tests: the most values the stack's buffer may have.</param>
    public void Apply(AvifExpression expression, IReadOnlyList<(ArrayView<byte> Planes, bool Wide)> inputs, int samples, ArrayView<byte> output, int depth, int most = MostValues)
    {
        // (a multiple of 4: parts of the output never share a 32-bit word)
        int part = Math.Min(samples, Math.Max(most / expression.Deepest & ~3, 4));
        _stack.Ensure((long)part * expression.Deepest);
        var stack = _stack.View;
        var held = new (bool IsConstant, int Constant)[expression.Deepest];
        for (int from = 0; from < samples; from += part)
        {
            int n = Math.Min(part, samples - from), top = 0;
            foreach (var (kind, constant) in expression.Tokens)
            {
                if (kind == 0) { held[top++] = (true, constant); continue; }
                if (kind <= 32)
                {
                    var (planes, wide) = inputs[kind - 1];
                    _load(n, planes, stack, from, top * part, wide ? 1 : 0);
                    held[top++] = (false, 0);
                    continue;
                }
                bool two = kind >= AvifExpression.Sum;
                var right = two ? held[--top] : (IsConstant: true, Constant: 0);
                var left = held[top - 1];
                if (left.IsConstant && right.IsConstant) { held[top - 1] = (true, Operate(kind, left.Constant, right.Constant)); continue; }
                _operate(n, stack, new AvifOperateArg
                {
                    Operator = kind, LeftAt = left.IsConstant ? -1 : (top - 1) * part, LeftConstant = left.Constant, RightAt = right.IsConstant ? -1 : top * part, RightConstant = right.Constant, To = (top - 1) * part,
                });
                held[top - 1] = (false, 0);
            }
            _store(n, stack, output, from, held[0].IsConstant ? 1 : 0, held[0].Constant, depth);
        }
    }

    private static void LoadKernel(Index1D index, ArrayView<byte> planes, ArrayView<int> stack, int from, int to, int wide)
    {
        int at = from + index;
        stack[to + index] = wide == 0 ? planes[at] : planes[2 * at] | planes[2 * at + 1] << 8;
    }

    private static void StoreKernel(Index1D index, ArrayView<int> stack, ArrayView<byte> output, int to, int isConstant, int constant, int depth)
    {
        int value = constant;
        if (isConstant == 0) value = stack[index];
        value = IntrinsicMath.Clamp(value, 0, (1 << depth) - 1);
        int at = to + index;
        if (depth == 8) output[at] = (byte)value;
        else
        {
            output[2 * at] = (byte)value;
            output[2 * at + 1] = (byte)(value >> 8);
        }
    }

    private static void OperateKernel(Index1D index, ArrayView<int> stack, AvifOperateArg a)
    {
        int left = a.LeftConstant, right = a.RightConstant;
        if (a.LeftAt >= 0) left = stack[a.LeftAt + index];
        if (a.RightAt >= 0) right = stack[a.RightAt + index];
        stack[a.To + index] = Operate(a.Operator, left, right);
    }

    // ------------------------------------------------------------------
    // The operators: what does not fit in 32 bits becomes the nearest number that does
    // ------------------------------------------------------------------

    /// <summary>The result of a sum or difference whose sign is not the one it must have (<paramref name="positive"/>) is out of range.</summary>
    private static int Kept(int result, bool overflow, bool positive)
    {
        int kept = result;
        if (overflow) kept = positive ? int.MaxValue : int.MinValue;
        return kept;
    }

    private static uint Size(int v) => v < 0 ? (uint)-(v + 1) + 1u : (uint)v;

    /// <summary>A number of a size and a sign, cut to 32 bits.</summary>
    private static int Signed(uint size, bool negative)
    {
        int value = int.MaxValue;
        if (negative) value = size >= 0x80000000u ? int.MinValue : -(int)size;
        else if (size < 0x80000000u) value = (int)size;
        return value;
    }

    /// <summary>The product of two sizes, or 0xFFFFFFFF when it has more than 32 bits.</summary>
    private static uint Times(uint a, uint b)
    {
        uint ah = a >> 16, al = a & 0xFFFF, bh = b >> 16, bl = b & 0xFFFF;
        uint cross = ah * bl + al * bh;   // (one of the two is 0 where it counts: with both high halves the product is too large anyway)
        uint low = al * bl, sum = (cross << 16) + low;
        bool large = ((ah != 0) & (bh != 0)) | (cross > 0xFFFF) | (sum < low);
        return large ? 0xFFFFFFFFu : sum;
    }

    private static int Product(int left, int right) => Signed(Times(Size(left), Size(right)), (left < 0) != (right < 0));

    private static int Power(int left, int right)
    {
        int result = 0;   // (of a negative exponent: a fraction, cut)
        if ((left == 0) | (left == 1) | (right == 1)) result = left;
        else if (left == -1) result = (right & 1) == 0 ? 1 : -1;
        else if (right == 0) result = 1;
        else if (right > 0)
        {
            uint size = Size(left), product = size;
            int rounds = IntrinsicMath.Min(right, 32) - 1;   // (2^32 is too large already)
            for (int k = 0; k < rounds; k++) product = product >= 0x80000000u ? 0xFFFFFFFFu : Times(product, size);
            result = Signed(product, (left < 0) & ((right & 1) != 0));
        }
        return result;
    }

    internal static int Operate(int kind, int left, int right)
    {
        int result = 0;
        if (kind == AvifExpression.Negation) result = left == int.MinValue ? int.MaxValue : -left;
        else if (kind == AvifExpression.Absolute) result = left == int.MinValue ? int.MaxValue : left < 0 ? -left : left;
        else if (kind == AvifExpression.Not) result = ~left;
        else if (kind == AvifExpression.Log2)
        {
            for (int v = left >> 1; v > 0; v >>= 1) result++;
        }
        else if (kind == AvifExpression.Sum)
        {
            int sum = left + right;
            result = Kept(sum, ((left ^ sum) & (right ^ sum)) < 0, left >= 0);
        }
        else if (kind == AvifExpression.Difference)
        {
            int difference = left - right;
            result = Kept(difference, ((left ^ right) & (left ^ difference)) < 0, left >= 0);
        }
        else if (kind == AvifExpression.Product) result = Product(left, right);
        else if (kind == AvifExpression.Quotient)
        {
            result = left;
            if (right != 0) result = Signed(Size(left) / Size(right), (left < 0) != (right < 0));
        }
        else if (kind == AvifExpression.And) result = left & right;
        else if (kind == AvifExpression.Or) result = left | right;
        else if (kind == AvifExpression.Xor) result = left ^ right;
        else if (kind == AvifExpression.Power) result = Power(left, right);
        else if (kind == AvifExpression.Least) result = left <= right ? left : right;
        else result = left <= right ? right : left;
        return result;
    }

    public void Dispose() => _stack.Dispose();
}

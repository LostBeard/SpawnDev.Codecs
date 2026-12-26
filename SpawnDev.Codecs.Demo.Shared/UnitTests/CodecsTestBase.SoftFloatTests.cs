// SoftFloat (binary32 in integers) against the host's own floats, on every backend: the operations the Opus encoder's analysis is made of.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static readonly string[] SoftFloatOperations =
    {
        "a + b", "a - b", "a * b", "a / b", "sqrt", "sqrt(1e-15 + a)", "log", "log10", "from int", "truncated", "rounded", "compare", "min", "max", "a * 1.2f * b", "from long",
    };

    private static void SoftFloatKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> results)
    {
        int n = i, at = n * 16;
        SoftFloat x = new(a[n]), y = new(b[n]);
        var positive = SoftFloat.Abs(x);
        results[at] = (x + y).Bits;
        results[at + 1] = (x - y).Bits;
        results[at + 2] = (x * y).Bits;
        results[at + 3] = (x / y).Bits;
        results[at + 4] = SoftFloat.Sqrt(positive).Bits;
        results[at + 5] = SoftFloat.SqrtPlus1Em15(positive).Bits;
        results[at + 6] = SoftFloat.Log(positive).Bits;
        results[at + 7] = SoftFloat.Log10(positive).Bits;
        results[at + 8] = SoftFloat.From(a[n]).Bits;
        var small = SoftFloat.Abs(x) < 1e9f ? x : (SoftFloat)3.5f;
        results[at + 9] = small.Truncated();
        results[at + 10] = small.Rounded();
        results[at + 11] = (x < y ? 1 : 0) + (x > y ? 2 : 0) + (x <= y ? 4 : 0) + (x >= y ? 8 : 0);
        results[at + 12] = SoftFloat.Min(x, y).Bits;
        results[at + 13] = SoftFloat.Max(x, y).Bits;
        results[at + 14] = (x * 1.2f * y).Bits;
        results[at + 15] = SoftFloat.From(((long)a[n] << 32) | (uint)b[n], 20).Bits;
    }

    private static int[] SoftFloatOnTheHost(int ia, int ib)
    {
        float x = BitConverter.Int32BitsToSingle(ia), y = BitConverter.Int32BitsToSingle(ib), positive = MathF.Abs(x), small = positive < 1e9f ? x : 3.5f;
        int Bits(float f) => BitConverter.SingleToInt32Bits(f);
        return new[]
        {
            Bits(x + y), Bits(x - y), Bits(x * y), Bits(x / y), Bits(MathF.Sqrt(positive)), Bits((float)Math.Sqrt(1e-15 + positive)), Bits((float)Math.Log(positive)),
            Bits((float)Math.Log10(positive)), Bits(ia), (int)small, (int)Math.Round((double)small, MidpointRounding.ToEven),
            (x < y ? 1 : 0) + (x > y ? 2 : 0) + (x <= y ? 4 : 0) + (x >= y ? 8 : 0), Bits(x < y ? x : y), Bits(x > y ? x : y), Bits(x * 1.2f * y),
            Bits((float)((((long)ia << 32) | (uint)ib) / 1048576.0)),
        };
    }

    /// <summary>Every operation gives the host's bits: random numbers of like and of unlike size, halves, powers of two, their neighbours, and zero.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task SoftFloat_EveryOperation_IsTheHostsFloat()
    {
        const int count = 8192;
        var random = new Random(20261223);
        int[] a = new int[count], b = new int[count];
        for (int i = 0; i < count; i++)
        {
            int Number(int exponent) => (random.Next(2) << 31) | (exponent << 23) | random.Next(1 << 23);
            int e = random.Next(70, 184), f = i % 3 == 0 ? random.Next(70, 184) : Math.Clamp(e + random.Next(-26, 27), 70, 183);
            a[i] = Number(e);
            b[i] = Number(f);
            if (i % 16 == 1) b[i] = a[i] ^ (i % 32 == 1 ? int.MinValue : 1);                                 // nothing, or almost nothing, is left
            if (i % 16 == 2) a[i] = e << 23;
            if (i % 16 == 3) a[i] = (e << 23) - 1;
            if (i % 16 == 4) a[i] = BitConverter.SingleToInt32Bits(random.Next(-2000, 2000) / 2f + (i % 32 == 4 ? 0f : 1e-4f));
            if (i % 16 == 5) a[i] = BitConverter.SingleToInt32Bits(1f) + random.Next(-40, 41);               // log next to 1
        }
        a[4] = 0;
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var va = acc.Allocate1D(a);
            using var vb = acc.Allocate1D(b);
            using var results = acc.Allocate1D<int>(count * 16);
            var kernel = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(SoftFloatKernel);
            kernel(count, va.View, vb.View, results.View);
            var got = await results.CopyToHostAsync();
            var wrong = new int[16];
            string? first = null;
            for (int i = 0; i < count; i++)
            {
                var want = SoftFloatOnTheHost(a[i], b[i]);
                for (int k = 0; k < 16; k++)
                {
                    if ((a[i] & int.MaxValue) == 0 && k is 6 or 7) continue;                                 // no infinities
                    if (got[i * 16 + k] == want[k]) continue;
                    wrong[k]++;
                    first ??= $"{SoftFloatOperations[k]} of {BitConverter.Int32BitsToSingle(a[i]):R} and {BitConverter.Int32BitsToSingle(b[i]):R}: {got[i * 16 + k]:X8}, not {want[k]:X8}";
                }
            }
            True(first == null, $"{first}; differences: {string.Join(", ", wrong.Select((n, k) => (n, k)).Where(w => w.n > 0).Select(w => $"{SoftFloatOperations[w.k]} {w.n}"))}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

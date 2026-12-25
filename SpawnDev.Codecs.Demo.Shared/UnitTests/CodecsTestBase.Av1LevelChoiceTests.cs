using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>One transform block of the test below, and the shape all of its launch have.</summary>
    public struct LevelChoiceShape
    {
        /// <summary>Width, height, plane, transform type and whether the coefficients go line by line.</summary>
        public int W, H, Plane, Type, ByRows;
        /// <summary>The steps, the lambda and the dead zone (Av1ForwardQuantizerGpu.DeadZone).</summary>
        public int QDc, QAc, Lambda, DeadZone;
    }

    /// <summary>
    /// Thread = block: the levels chosen, in place of the coefficients, and to <paramref name="costs"/> what the choice says that they cost, what they do cost, and what the nearest levels would.
    /// </summary>
    private static void LevelChoiceKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> coefs, ArrayView<int> plain, ArrayView<byte> levels, ArrayView<long> costs, LevelChoiceShape s)
    {
        int n = s.W * s.H, skip = s.Plane == 0 ? 0 : 7 + i % 3, sign = i % 3;
        var c = coefs.SubView((long)(int)i * n, n);
        var near = plain.SubView((long)(int)i * n, n);
        var lv = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        costs[i * 4] = Av1LevelChoice.Choose(tab, prices, c, 0, s.ByRows != 0, s.W, s.H, s.Plane, s.Type, 700, skip, sign, s.QDc, s.QAc, s.Lambda, s.DeadZone, lv);
        Av1LevelChoice.Keep(c, 0, s.ByRows != 0, s.W, s.H, s.QDc, s.QAc, s.DeadZone, lv);
        long chosen = 0, nearest = 0, none = 0;
        int any = 0, anyNear = 0;
        for (int k = 0; k < n; k++)
        {
            int v = near[k], a = v < 0 ? -v : v, q = k == 0 ? s.QDc : s.QAc, level = Av1ForwardQuantizerGpu.LevelOf(a, q, s.DeadZone);
            long e = v - (long)c[k] * q, d = a - (long)level * q;
            chosen += e * e;
            nearest += d * d;
            none += (long)v * v;
            near[k] = v < 0 ? -level : level;
            any |= c[k];
            anyNear |= level;
        }
        for (int t = 0; t < 2; t++)
        {
            int price = 0;
            Av1LargeTransformKernels.Coefficients<Av1SymbolPrice>(tab, t == 0 ? c : near, 0, s.ByRows != 0, prices, 0, ref price, 0, lv, s.W, s.H, s.Plane, skip, sign, 0, s.Type);
            if (t == 0) chosen += (long)s.Lambda * (price + (any != 0 ? 700 : 0)) >> 9;
            else nearest += (long)s.Lambda * (price + (anyNear != 0 ? 700 : 0)) >> 9;
        }
        costs[i * 4 + 1] = chosen;
        costs[i * 4 + 2] = nearest;
        costs[i * 4 + 3] = any;
    }

    /// <summary>
    /// The levels that Av1LevelChoice picks cost what it says (but for what the parts of a sum lose in rounding), block by block, for transforms of every size and kind up to 32x32, and far
    /// less than the nearest ones in all: noise that falls off towards the high frequencies, some of it with levels past 14 and past 127.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1LevelChoice_CostsWhatItsSymbolsCost()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            const int blocks = 48;
            var failures = new List<string>();
            using var tab = acc.Allocate1D(Av1TableData.Data);
            var start = new int[Av1LargeTransformKernels.PricesLength];
            for (int k = 0; k < Av1ContextLayout.Size; k++) start[k] = Av1DefaultContext.All[Av1DefaultContext.QContext(100) * Av1ContextLayout.Size + k];
            Av1LargeTransformKernels.Prices().CopyTo(start, Av1ContextLayout.Size);
            using var prices = acc.Allocate1D(start);
            using var levels = acc.Allocate1D<byte>(blocks * Av1FrameSequentialEncodeKernel.LevelsLength);
            using var costs = acc.Allocate1D<long>(blocks * 4);
            var kernel = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<long>, LevelChoiceShape>(LevelChoiceKernel);
            foreach (var (w, h, plane, type, rows, step) in new[]
            {
                (4, 4, 0, 0, 1, 40), (4, 4, 0, 10, 1, 90), (4, 4, 1, 3, 1, 60), (8, 8, 0, 0, 1, 60), (8, 8, 0, 11, 1, 60), (8, 8, 1, 0, 1, 215), (4, 8, 1, 0, 1, 100), (8, 4, 1, 1, 1, 100),
                (8, 16, 0, 0, 1, 80), (16, 8, 0, 9, 1, 80), (16, 16, 0, 0, 1, 215), (16, 16, 1, 2, 1, 30), (16, 16, 0, 0, 0, 4), (16, 32, 1, 0, 0, 100), (32, 32, 0, 0, 0, 60), (32, 32, 1, 0, 0, 215)
            })
            {
                int n = w * h;
                var random = new Random(w * 100 + h + type * 7 + plane);
                var source = new int[blocks * n];
                for (int b = 0; b < blocks; b++)
                    for (int k = 0; k < n; k++)
                    {
                        int x = rows != 0 ? k % w : k / h, y = rows != 0 ? k / w : k % h;
                        source[b * n + k] = (int)((random.NextDouble() - 0.5) * 60 * (b + 1) / (1 + (x * 16.0 / w + y * 16.0 / h) * (b % 5) * 0.4));
                    }
                using var coefs = acc.Allocate1D(source);
                using var plain = acc.Allocate1D(source);
                var shape = new LevelChoiceShape { W = w, H = h, Plane = plane, Type = type, ByRows = rows, QDc = step * 4 / 5, QAc = step, Lambda = Math.Max(1, step * step / 16), DeadZone = Av1ForwardQuantizerGpu.DeadZone(64, 64) };
                kernel(new Index1D(blocks), tab.View, prices.View, coefs.View, plain.View, levels.View, costs.View, shape);
                await acc.SynchronizeAsync();
                var cost = await costs.CopyToHostAsync();
                long chosen = 0, nearest = 0;
                int wrong = 0, worse = 0, kept = 0;
                for (int b = 0; b < blocks; b++)
                {
                    if (Math.Abs(cost[b * 4] - cost[b * 4 + 1]) > 2 * n) wrong++;
                    if (cost[b * 4 + 1] > cost[b * 4 + 2] * 1.02) worse++;
                    if (cost[b * 4 + 3] != 0) kept++;
                    chosen += cost[b * 4 + 1];
                    nearest += cost[b * 4 + 2];
                }
                string form = $"{w}x{h}, plane {plane}, type {type}, step {step}";
                Console.WriteLine($"[report] {acc.AcceleratorType}: {form}: {100.0 * chosen / nearest - 100:+0.0;-0.0} % against the nearest levels, {kept} of {blocks} blocks have levels, {worse} cost more");
                if (wrong > 0) failures.Add($"{form}: {wrong} blocks do not cost what the choice says, the first {cost[0]} against {cost[1]}");
                // (a level is chosen before those that it decides the probabilities of: now and then that is dearer)
                if (worse > blocks / 16) failures.Add($"{form}: {worse} blocks cost over 2 % more than with the nearest levels");
                if (chosen >= nearest) failures.Add($"{form}: {chosen} against {nearest} with the nearest levels");
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

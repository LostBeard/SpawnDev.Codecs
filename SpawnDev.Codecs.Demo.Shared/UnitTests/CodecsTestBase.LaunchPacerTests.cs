// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// LaunchPacer: how many launches wait together.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static void PacedKernel(Index1D i, ArrayView<int> data) => data[i] += 1;

    /// <summary>A loop whose launches take long is waited for after each of them, also by the next pacer of the same place; one whose launches are short waits less and less often.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task LaunchPacer_LongLaunches_FewerInFlight()
    {
        foreach (var (milliseconds, launches, most, together) in new[] { (260.0, 2, 32, 1), (100, 2, 32, 4), (100, 32, 32, 32), (250, 8, 32, 8), (4000, 32, 32, 2), (90000, 32, 32, 1), (0, 8, 8, 8), (1000, 1, 1, 1) })
            True(LaunchPacer.Together(milliseconds, launches, most) == together, $"{launches} launches in {milliseconds} ms: {LaunchPacer.Together(milliseconds, launches, most)} go together, not {together}");

        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var data = acc.Allocate1D<int>(16);
            data.View.MemSetToZero();
            var kernel = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(PacedKernel);
            int all = 0;
            async Task<long> WaitsAsync(int launches, int each)
            {
                LaunchPacer.Slower = each > 0 ? n => Task.Delay(n * each) : null;
                var pacer = new LaunchPacer(acc);   // one place for all of them
                long before = LaunchPacer.TotalWaits;
                for (int k = 0; k < launches; k++)
                {
                    kernel(16, data.View);
                    all++;
                    await pacer.LaunchedAsync();
                }
                return LaunchPacer.TotalWaits - before;
            }
            long first = await WaitsAsync(6, 140), second = await WaitsAsync(3, 140), quick = await WaitsAsync(63, 0), quickAgain = await WaitsAsync(63, 0);
            True(first == 5, $"6 long launches: {first} waits, not one after the first two and one after each of the others");
            True(second == 3, $"3 more: {second} waits, not one after each");
            True(quick >= 6 & quick <= 63, $"63 short ones: {quick} waits; 1 + 2 + 4 + ... + 32 launches need 6 at least");
            int[] result = await data.CopyToHostAsync();
            True(result.All(v => v == all), "a launch is missing");
            Console.WriteLine($"[report] {acc.AcceleratorType}: 63 short launches after long ones: {quick} waits, the next 63: {quickAgain}");
        }
        finally { LaunchPacer.Slower = null; ReleaseAccelerator(ctx, acc); }
    }
}

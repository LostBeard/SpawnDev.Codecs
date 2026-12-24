// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// FlacMd5Gpu against the host's FlacMd5 (itself checked with RFC 1321's vectors): every number of bytes a sample can have, at the lengths where the padding
// changes shape, and across the border between two launches.

using SpawnDev.ILGPU;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task FlacMd5Gpu_EveryPaddingAndSampleSize_MatchesHost()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var md5 = await FlacMd5Gpu.CreateAsync(acc);
            const int launch = FlacMd5Gpu.BlocksPerLaunch * 64;
            var failures = new List<string>();
            int checks = 0;
            var random = new Random(5);
            for (int bytes = 1; bytes <= 4; bytes++)
            {
                // around the message sizes that need another block (56 bytes of the last one), whole blocks, and a launch's end
                var counts = new[] { 0, 1, 2 }.Concat(new[] { 55, 56, 64, 119, 128, launch - 64, launch - 8, launch, launch + 60, 2 * launch }
                    .SelectMany(b => new[] { b / bytes - 1, b / bytes, b / bytes + 1 })).Distinct();
                foreach (int n in counts)
                {
                    var samples = new int[n];
                    int shift = 32 - 8 * bytes;
                    for (int i = 0; i < n; i++) samples[i] = random.Next(int.MinValue, int.MaxValue) >> shift;
                    byte[] expected = FlacMd5.Compute(samples, bytes * 8);
                    using var input = acc.Allocate1D<int>(Math.Max(1, n));
                    if (n > 0) input.View.CopyFromCPU(samples);
                    using var digest = acc.Allocate1D<uint>(FlacMd5Gpu.Size);
                    await md5.RunAsync(input.View, digest.View, bytes, (long)n * bytes, new LaunchPacer(acc));
                    byte[] actual = (await digest.View.SubView(FlacMd5Gpu.Digest, 16).CopyToHostAsync()).Select(x => (byte)x).ToArray();
                    checks++;
                    if (!actual.AsSpan().SequenceEqual(expected)) failures.Add($"{n} samples of {bytes} bytes: {Convert.ToHexString(actual)}, expected {Convert.ToHexString(expected)}");
                }
            }
            // how fast: 16-bit stereo, 10 s
            const int length = 882000;
            using var second = acc.Allocate1D<int>(length);
            second.View.MemSetToZero();
            using var result = acc.Allocate1D<uint>(FlacMd5Gpu.Size);
            await acc.SynchronizeAsync();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            await md5.RunAsync(second.View, result.View, 2, 2L * length, new LaunchPacer(acc));
            Console.WriteLine($"[report] {acc.AcceleratorType}: FLAC MD5, {checks} lengths right: {failures.Count == 0}; 10 s of 16-bit stereo: {clock.Elapsed.TotalMilliseconds:F1} ms");
            True(failures.Count == 0, $"{failures.Count} of {checks}:\n" + string.Join("\n", failures.Take(10)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

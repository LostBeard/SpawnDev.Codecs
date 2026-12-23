// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// How long the decoders' single launches hold the GPU: a measurement (CODECS_BENCH=1), desktop only. A serial stage (entropy decoding, prediction)
// runs one launch per superblock row, and LaunchPacer submits 8 of them together, on the assumption that each takes a few ms. Windows resets a GPU
// that works on one submission for about 2 s, and a browser loses its device then: AV1's quantizer-00 vector (200 KB a frame at 352x288) did that
// on a Radeon RX 590 in Chrome (2026-12-22). Here every launch is waited for by itself, on a backend without that limit per submission.

using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Bench_Decoders_LongestLaunch()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int pictures = 4;
            async Task Measure(string name, int bytes, Func<Task> decode)
            {
                await decode();   // kernels built, buffers allocated
                var times = LaunchPacer.LaunchTimes = new List<(string Owner, double Ms)>();
                try { await decode(); }
                finally { LaunchPacer.LaunchTimes = null; }
                if (times.Count == 0) { Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: no launch reported to a LaunchPacer"); return; }
                foreach (var o in LaunchPacer.Summarize(times))
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name} ({bytes} B), up to {pictures} pictures, {o.Owner}: {o.Launches} launches, longest {o.Longest:F0} ms, " +
                        $"longest {LaunchPacer.FlushEvery} in a row {o.LongestBatch:F0} ms, the first 24: {string.Join(" ", times.Where(t => t.Owner == o.Owner).Take(24).Select(t => t.Ms.ToString("F0")))}");
            }

            string[] av1 = { "av1-1-b10-00-quantizer-00.ivf", "av1-1-b8-00-quantizer-00.ivf", "av1-1-b10-00-quantizer-10.ivf", "av1-1-b10-00-quantizer-30.ivf",
                "av1-1-b8-02-allintra.ivf", "av1-1-b8-16-intra_only-intrabc-extreme-dv.ivf" };
            foreach (string name in av1)
            {
                byte[] file = ReadEmbedded(Av1VectorPrefix + name);
                using var dec = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
                await Measure(name, file.Length, async () => { int n = 0; await foreach (var _ in dec.DecodeFileAsync(file)) if (++n == pictures) break; });
            }
            foreach (var v in Vp9Vectors().OrderByDescending(v => v.File.Length / Math.Max(1, v.FrameMd5.Length)).Take(3))
            {
                using var dec = new SpawnDev.Codecs.Video.Vp9.Decoder.Vp9DecoderGpu(acc);
                await Measure(v.Name, v.File.Length, async () => { int n = 0; await foreach (var _ in dec.DecodeFileAsync(v.File)) if (++n == pictures) break; });
            }
            foreach (var v in Vp8Vectors().OrderByDescending(v => v.File.Length / Math.Max(1, v.FrameMd5.Length)).Take(3))
            {
                using var dec = new SpawnDev.Codecs.Video.Vp8.Vp8DecoderGpu(acc);
                await Measure(v.Name, v.File.Length, async () => { int n = 0; await foreach (var _ in dec.DecodeFileAsync(v.File)) if (++n == pictures) break; });
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

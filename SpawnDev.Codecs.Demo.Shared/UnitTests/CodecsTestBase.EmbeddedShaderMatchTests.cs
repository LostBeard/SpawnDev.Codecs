// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Which of the library's embedded WebGPU shaders this device uses. A report, not a check: a device without a match generates its
// shaders at run time (correct, slower first start). Needed to read a run on a device we do not own, such as a BrowserStack Mac.

using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Storage buffers a WebGPU shader may bind on every device we support (Chrome on every Apple GPU: exactly this many).</summary>
    private const int MaxStorageBindings = 10;

    /// <summary>
    /// No embedded shader binds more storage buffers than <see cref="MaxStorageBindings"/>. Three SILK kernels did (11 and 12): they
    /// worked on every GPU here and threw on a Mac (2026-12-16). Reads the shaders' text, so it needs no such device.
    /// </summary>
    [TestMethod(Timeout = 120000, Category = "NotOnWebGL")]
    public Task EmbeddedShaders_FitTheStorageBindingLimit()
    {
        var bundle = EmbeddedShaderBundles.Get(typeof(VideoLoaderGpu).Assembly);
        // another ILGPU code generator than the bundle's (a newer SpawnDev.ILGPU package): nothing to read, kernels compile at run time
        if (bundle == null) throw new UnsupportedTestException("no readable shader bundle in SpawnDev.Codecs");
        var counts = bundle.Entries.Select(e => (Kernel: e.Meta.KernelId.Split('(')[0], Count: (e.Source ?? "").Split("var<storage").Length - 1)).ToList();
        True(counts.Count > 50 && counts.All(c => c.Count > 0), $"{counts.Count} shaders, {counts.Count(c => c.Count == 0)} without a storage binding: the text is not what this test reads");
        var over = counts.Where(c => c.Count > MaxStorageBindings).Distinct().OrderByDescending(c => c.Count).ToList();
        Console.WriteLine($"[report] {counts.Count} embedded shaders, most storage bindings {counts.Max(c => c.Count)}: " +
            string.Join(", ", counts.Where(c => c.Count > 8).Distinct().OrderByDescending(c => c.Count).Select(c => $"{c.Kernel.Split('.')[^1]} {c.Count}")));
        True(over.Count == 0, "more storage bindings than a Mac allows: " + string.Join(", ", over.Select(c => $"{c.Kernel} {c.Count}")));
        return Task.CompletedTask;
    }

    [TestMethod(Timeout = 120000, Category = "NotOnWebGL")]
    public async Task EmbeddedShaders_MatchOnThisDevice_Report()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            if (acc is not WebGPUAccelerator webgpu) throw new UnsupportedTestException("embedded shaders are for WebGPU");
            string key = CapabilityProfiles.FromAccelerator(webgpu, webgpu.EnabledFeatures).ToCacheKeyString();
            var lines = EmbeddedShaderBundles.Explain(typeof(VideoLoaderGpu).Assembly, key).Split('\n');
            static string Kernel(string line) => line.Trim().Split(' ', StringSplitOptions.RemoveEmptyEntries)[1].Split('(')[0];
            var match = lines.Where(l => l.StartsWith("  MATCH ")).Select(Kernel).Distinct().OrderBy(k => k).ToList();
            var miss = lines.Where(l => l.StartsWith("  miss ")).Select(Kernel).Distinct().Except(match).OrderBy(k => k).ToList();
            Console.WriteLine($"[report] embedded shaders: {match.Count} kernels match, {miss.Count} do not; device {key}");
            Console.WriteLine("[report] embedded, matched: " + string.Join(", ", match));
            Console.WriteLine("[report] embedded, no match: " + string.Join(", ", miss));
            if (match.Count + miss.Count == 0) Console.WriteLine("[report] " + lines[0]);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Images.WebP.Lossless;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// `vp8l-bench [cpu|cuda] [rgba file] [width] [height] [alpha8.gz plane] [plane width] [plane height]`: the libwebp-exact
/// encoder (Vp8lEncoderGpu) against the current coder (WebPLosslessEncoderGpu) on a still and an ALPH plane: warm time
/// (best of 3 after one warm-up) and size. Defaults: the 512x512 SD-Turbo apple (scratchpad apple_512x512.rgba), the
/// blocks8_512x352 ALPH fixture plane.
/// </summary>
public static class Vp8lBench
{
    public static async Task<int> Run(string[] args)
    {
        string accName = args.Length > 1 ? args[1] : "cuda";
        Vp8lEncoderGpu.Timing = Environment.GetEnvironmentVariable("VP8L_TIMING") == "1";
        if (int.TryParse(Environment.GetEnvironmentVariable("VP8L_GROUP"), out int vg)) Vp8lEncoderGpu.GroupThreadsOverride = vg;
        if (int.TryParse(Environment.GetEnvironmentVariable("VP8L_LAUNCH_SCALE"), out int ls) && ls > 0) Vp8lEncoderGpu.LaunchScale = ls;
        string rgbaPath = args.Length > 2 ? args[2] : Path.Combine(Path.GetTempPath(), "claude", "s", "667910575524", "scratchpad", "apple_512x512.rgba");
        int w = args.Length > 3 ? int.Parse(args[3]) : 512, h = args.Length > 4 ? int.Parse(args[4]) : 512;
        string root = FindRepoRoot();
        string planePath = args.Length > 5 ? args[5] : Path.Combine(root, "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPAlphLibwebp", "blocks8_512x352.alpha8.gz");
        int pw = args.Length > 6 ? int.Parse(args[6]) : 512, ph = args.Length > 7 ? int.Parse(args[7]) : 352;
        using var ctx = accName == "cuda" ? Context.Create(b => b.Cuda()) : Context.Create(b => b.CPU());
        using Accelerator acc = accName == "cuda" ? ctx.CreateCudaAccelerator(0) : ctx.CreateCPUAccelerator(0);
        Console.WriteLine($"vp8l-bench on {acc.AcceleratorType} ({acc.Name}): still {w}x{h}, ALPH plane {pw}x{ph}");

        var rgba = File.ReadAllBytes(rgbaPath);
        using var dRgba = acc.Allocate1D(rgba.AsSpan(0, 4 * w * h).ToArray());
        using var dOut = acc.Allocate1D<byte>(8 * w * h + 65536);
        byte[] plane;
        using (var ms = new MemoryStream(File.ReadAllBytes(planePath)))
        using (var gz = new System.IO.Compression.GZipStream(ms, System.IO.Compression.CompressionMode.Decompress))
        using (var o = new MemoryStream())
        {
            gz.CopyTo(o);
            plane = o.ToArray();
        }
        using var dPlane = acc.Allocate1D(plane.AsSpan(0, pw * ph).ToArray());

        var sw = Stopwatch.StartNew();
        using var enc = await Vp8lEncoderGpu.CreateAsync(acc);
        Console.WriteLine($"  Vp8lEncoderGpu: kernels loaded in {sw.Elapsed.TotalSeconds:F1} s");
        sw.Restart();
        using var cur = new WebPLosslessEncoderGpu(acc);
        await cur.WarmUpAsync();
        Console.WriteLine($"  WebPLosslessEncoderGpu: warmed up in {sw.Elapsed.TotalSeconds:F1} s");

        static (double Ms, int Len) Best(Func<int> f)
        {
            int len = f();   // warm-up
            double best = double.MaxValue;
            for (int r = 0; r < 3; r++)
            {
                var t = Stopwatch.StartNew();
                len = f();
                best = Math.Min(best, t.Elapsed.TotalMilliseconds);
            }
            return (best, len);
        }

        foreach (int m in new[] { 0, 4, 6 })
        {
            var (ms, len) = Best(() =>
            {
                int n = enc.EncodeStill(dRgba.View, w, h, 75, m, 100, false, dOut.View);
                acc.Synchronize();
                return n;
            });
            Console.WriteLine($"  still m{m} q75 (libwebp-exact, Vp8lEncoderGpu): {ms,8:F0} ms, {len} bytes");
        }
        {
            var (ms, len) = Best(() =>
            {
                int n = cur.EncodeAsync(dRgba.View, w, h, dOut.View, new WebPEncodeOptions { Quality = 75 }).GetAwaiter().GetResult();
                acc.Synchronize();
                return n;
            });
            Console.WriteLine($"  still q75 (current WebPLosslessEncoderGpu, default):  {ms,8:F0} ms, {len} bytes");
        }
        foreach (int m in new[] { 0, 4, 6 })
        {
            var (ms, len) = Best(() =>
            {
                int n = enc.EncodeAlph(dPlane.View, pw, ph, m, 100, 1, 1, dOut.View);
                acc.Synchronize();
                return n;
            });
            Console.WriteLine($"  ALPH m{m} (libwebp-exact, fast filter): {ms,8:F0} ms, {len} bytes");
        }
        {
            // the async (recorded, paced) path the public API takes: warm time, replayed operations, per-stage profile
            var (ms, len) = Best(() =>
            {
                int n = enc.EncodeAlphAsync(dPlane.View, pw, ph, 4, 100, 1, 1, dOut.View).GetAwaiter().GetResult();
                acc.Synchronize();
                return n;
            });
            Console.WriteLine($"  ALPH m4 async (recorded + paced): {ms,8:F0} ms, {len} bytes, {Vp8lEncoderGpu.LastReplayOps} replayed operations, {Vp8lEncoderGpu.LastArenaBuffers} device buffers");
            if (Environment.GetEnvironmentVariable("VP8L_REPLAY_PROFILE") == "1")
            {
                WebPLosslessEncoderGpu.LibwebpProfileReset();
                WebPLosslessEncoderGpu.LibwebpProfiling = true;
                enc.EncodeAlphAsync(dPlane.View, pw, ph, 4, 100, 1, 1, dOut.View).GetAwaiter().GetResult();
                WebPLosslessEncoderGpu.LibwebpProfiling = false;
                foreach (var line in WebPLosslessEncoderGpu.LibwebpProfileLines()) Console.WriteLine("    " + line);
            }
        }
        {
            var (ms, len) = Best(() =>
            {
                int n = cur.EncodeAlphaAsync(dPlane.View, pw, ph, dOut.View, null).GetAwaiter().GetResult();
                acc.Synchronize();
                return n;
            });
            Console.WriteLine($"  ALPH (current, default exact-75):      {ms,8:F0} ms, {len} bytes");
        }
        if (Vp8lEncoderGpu.Timing) foreach (var line in Vp8lEncoderGpu.ProfileLines()) Console.WriteLine(line);
        return 0;
    }

    private static string FindRepoRoot()
    {
        foreach (string? start in new[] { AppContext.BaseDirectory, Environment.CurrentDirectory })
        {
            string? dir = start;
            while (dir != null && !Directory.Exists(Path.Combine(dir, "SpawnDev.Codecs.Demo.Shared"))) dir = Path.GetDirectoryName(dir);
            if (dir != null) return dir;
        }
        throw new DirectoryNotFoundException("repo root");
    }
}

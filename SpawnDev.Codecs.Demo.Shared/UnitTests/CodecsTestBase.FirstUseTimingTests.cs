// First-use cost of encoders on every lane (browser included): on the browser backends loading a kernel compiles its shader,
// and Lore measured SpawnGen's first Opus save at 59 s and first lossy WebP saves at 36-52 s in Chrome on an RTX 2060
// (2026-12-07), against encodes of well under a second once warm. Each test reports the cold first encode (with the
// kernels it loaded, KernelLoadTrace) and a warm encode, and checks the warm encode writes the same bytes. The numbers
// are the baseline for SpawnDev.ILGPU's WGSL size work (a `return` in a loop multiplied the generated code; Data, 5.4.66).

using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.WebP.Lossy;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task OggOpusEncoder_Speech24k_FirstUseAndWarmTimes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int rate = 24000, seconds = 3;
            var pcm = new float[rate * seconds];
            double phase = 0;
            for (int i = 0; i < pcm.Length; i++)
            {
                double t = (double)i / rate;
                phase += 2 * Math.PI * (140 + 40 * Math.Sin(2 * Math.PI * 0.7 * t)) / rate;
                double v = 0;
                for (int h = 1; h <= 12; h++) v += Math.Sin(h * phase) / h;
                pcm[i] = (float)(0.25 * Math.Max(0, Math.Sin(2 * Math.PI * 3.1 * t)) * v);
            }
            var loads = new List<(string Name, double Seconds)>();
            KernelLoadTrace.Sink = (name, sec) => loads.Add((name, sec));
            var sw = System.Diagnostics.Stopwatch.StartNew();
            byte[] cold;
            try { cold = await OggOpusEncoder.EncodeAsync(acc, pcm, rate, 1); }
            finally { KernelLoadTrace.Sink = null; }
            double tCold = sw.Elapsed.TotalSeconds;
            sw.Restart();
            var warm = await OggOpusEncoder.EncodeAsync(acc, pcm, rate, 1);
            double tWarm = sw.Elapsed.TotalSeconds;
            Console.WriteLine($"[report] {acc.AcceleratorType}: Opus {seconds} s of 24 kHz mono: cold first encode {tCold:F2} s " +
                $"({loads.Sum(l => l.Seconds):F2} s of kernel loads: " +
                string.Join(", ", loads.OrderByDescending(l => l.Seconds).Take(6).Select(l => $"{l.Name} {l.Seconds:F2}")) +
                $"), warm {tWarm:F2} s, {cold.Length} B, sha {Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(cold)).Substring(0, 16)}");
            True(cold.Length > 100, $"{cold.Length} B");
            EqualBytes(cold, warm, "the same input encodes to the same file");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task WebPLossyEncoderGpu_Methods046_FirstUseAndWarmTimes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            // a 512 x 352 frame (SpawnGen's LTX Example size), quality 90
            const int w = 512, h = 352;
            var rgba = new byte[w * h * 4];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = (y * w + x) * 4;
                    rgba[i] = (byte)(128 + 100 * Math.Sin(x / 17.0) * Math.Cos(y / 23.0));
                    rgba[i + 1] = (byte)(128 + 80 * Math.Sin((x + y) / 31.0));
                    rgba[i + 2] = (byte)(255 * x / w);
                    rgba[i + 3] = 255;
                }
            using var enc = new WebPLossyEncoderGpu(acc);
            var report = new List<string>();
            foreach (int m in new[] { 4, 0, 6 })
            {
                var o = new WebPLossyEncodeOptions { Quality = 90, Method = m };
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var cold = await enc.EncodeAsync(rgba, w, h, o);
                double tCold = sw.Elapsed.TotalSeconds;
                sw.Restart();
                var warm = await enc.EncodeAsync(rgba, w, h, o);
                double tWarm = sw.Elapsed.TotalSeconds;
                EqualBytes(cold, warm, $"method {m}: the same picture encodes to the same file");
                report.Add($"m{m} first {tCold:F2} s, warm {tWarm:F2} s ({cold.Length} B, sha {Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(cold)).Substring(0, 12)})");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossy WebP {w}x{h} q90, in this order: " + string.Join("; ", report));
            // warm animation at SpawnGen's LTX size (Lore: 25 frames of 512 x 352 took 13-22 s warm on an RTX 2060): the
            // picture drifts a few pixels a frame, as a generated clip does
            var frames = new List<ReadOnlyMemory<byte>>();
            for (int f = 0; f < 25; f++)
            {
                var fr = new byte[w * h * 4];
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        int i = (y * w + x) * 4, xs = x + 3 * f;
                        fr[i] = (byte)(128 + 100 * Math.Sin(xs / 17.0) * Math.Cos(y / 23.0));
                        fr[i + 1] = (byte)(128 + 80 * Math.Sin((xs + y) / 31.0));
                        fr[i + 2] = (byte)(255 * x / w);
                        fr[i + 3] = 255;
                    }
                frames.Add(fr);
            }
            var durations = Enumerable.Repeat(42, frames.Count).ToList();
            var anim = new List<string>();
            foreach (int m in new[] { 4, 0 })
            {
                var o = new WebPLossyEncodeOptions { Quality = 90, Method = m };
                await enc.EncodeAnimationAsync(frames.Take(2).ToList(), w, h, durations.Take(2).ToList(), o);   // the animation kernels loaded
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var file = await enc.EncodeAnimationAsync(frames, w, h, durations, o);
                double t = sw.Elapsed.TotalSeconds;
                anim.Add($"m{m} {t:F2} s ({t / frames.Count * 1000:F0} ms a frame, {file.Length} B)");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossy WebP animation 25 x {w}x{h} q90, warm: " + string.Join("; ", anim));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_768_FirstUseAndWarmTimes()
    {
        // Lore (SpawnGen Save Image, Chrome WebGPU, RTX 2060): two 768 x 768 pictures took 15.6 s first use and 8.1 s warm
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 768, h = 768;
            var r = new Random(768);
            var rgba = new byte[w * h * 4];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = (y * w + x) * 4;
                    // a generated picture: smooth colour fields plus fine noise (what SD output compresses like)
                    rgba[i] = (byte)Math.Clamp(128 + 90 * Math.Sin(x / 41.0) * Math.Cos(y / 57.0) + r.Next(-6, 7), 0, 255);
                    rgba[i + 1] = (byte)Math.Clamp(120 + 70 * Math.Sin((x + y) / 63.0) + r.Next(-6, 7), 0, 255);
                    rgba[i + 2] = (byte)Math.Clamp(100 + 100 * Math.Cos(x / 97.0 - y / 71.0) + r.Next(-6, 7), 0, 255);
                    rgba[i + 3] = 255;
                }
            using var enc = new PngEncoderGpu(acc);
            var loads = new List<(string Name, double Seconds)>();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var cold = await enc.EncodeAsync(rgba, w, h);
            double tCold = sw.Elapsed.TotalSeconds;
            sw.Restart();
            var warm = await enc.EncodeAsync(rgba, w, h);
            double tWarm = sw.Elapsed.TotalSeconds;
            sw.Restart();
            var warm2 = await enc.EncodeAsync(rgba, w, h);
            double tWarm2 = sw.Elapsed.TotalSeconds;
            // a NEW encoder for the same picture (a caller that makes one per save): its kernels come from the accelerator
            // again; then the same after a garbage collection (the accelerator holds compiled kernels only weakly)
            sw.Restart();
            byte[] fresh;
            using (var enc2 = new PngEncoderGpu(acc)) fresh = await enc2.EncodeAsync(rgba, w, h);
            double tNew = sw.Elapsed.TotalSeconds;
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            sw.Restart();
            using (var enc3 = new PngEncoderGpu(acc)) fresh = await enc3.EncodeAsync(rgba, w, h);
            double tNewGc = sw.Elapsed.TotalSeconds;
            Console.WriteLine($"[report] {acc.AcceleratorType}: PNG {w}x{h} RGB(A) default options: first {tCold:F2} s, warm {tWarm:F2} s, {tWarm2:F2} s, " +
                $"new encoder {tNew:F2} s, new encoder after a GC {tNewGc:F2} s, {cold.Length} B");
            EqualBytes(cold, fresh, "a new encoder writes the same file");
            EqualBytes(cold, warm, "the same picture encodes to the same file");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task WebPLossyEncoderGpu_WarmFrame_LaunchCost()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 512, h = 352;
            var rgba = new byte[w * h * 4];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = (y * w + x) * 4;
                    rgba[i] = (byte)(128 + 100 * Math.Sin(x / 17.0) * Math.Cos(y / 23.0));
                    rgba[i + 1] = (byte)(128 + 80 * Math.Sin((x + y) / 31.0));
                    rgba[i + 2] = (byte)(255 * x / w);
                    rgba[i + 3] = 255;
                }
            using var enc = new WebPLossyEncoderGpu(acc);
            var o = new WebPLossyEncodeOptions { Quality = 90, Method = 4 };
            await enc.EncodeAsync(rgba, w, h, o);
            var report = new List<string>();
            foreach (var (f, wt) in new (int?, int?)[] { (null, null), (256, 1024), (1024, 1 << 20), (8, 32) })
            {
                LaunchPacer.FlushEveryOverride = f; LaunchPacer.WaitEveryOverride = wt;
                try
                {
                    await enc.EncodeAsync(rgba, w, h, o);
                    LaunchPacer.TotalLaunches = 0;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    const int reps = 4;
                    for (int k = 0; k < reps; k++) await enc.EncodeAsync(rgba, w, h, o);
                    double per = sw.Elapsed.TotalSeconds / reps;
                    long launches = LaunchPacer.TotalLaunches / reps;
                    report.Add($"flush {(f?.ToString() ?? "64")} / wait {(wt?.ToString() ?? "256")}: {per * 1000:F1} ms, {launches} paced launches, {per * 1e6 / Math.Max(1, launches):F0} us each");
                }
                finally { LaunchPacer.FlushEveryOverride = null; LaunchPacer.WaitEveryOverride = null; }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossy WebP m4 512x352 warm frame: " + string.Join("; ", report));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

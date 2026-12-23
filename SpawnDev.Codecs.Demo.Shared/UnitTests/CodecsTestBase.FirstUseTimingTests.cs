// First-use cost of encoders on every lane (browser included): on the browser backends loading a kernel compiles its shader,
// and Lore measured SpawnGen's first Opus save at 59 s and first lossy WebP saves at 36-52 s in Chrome on an RTX 2060
// (2026-12-07), against encodes of well under a second once warm. Each test reports the cold first encode (with the
// kernels it loaded, KernelLoadTrace) and a warm encode, and checks the warm encode writes the same bytes. The numbers
// are the baseline for SpawnDev.ILGPU's WGSL size work (a `return` in a loop multiplied the generated code; Data, 5.4.66).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.WebP.Lossy;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task OggOpusEncoder_Speech24k_FirstUseAndWarmTimes()
    {
        RequireBenchmarks();   // a measurement, not a check: CODECS_BENCH=1 runs it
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
        RequireBenchmarks();   // a measurement, not a check: CODECS_BENCH=1 runs it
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
                SpawnDev.Codecs.Images.WebP.WebPAnimEncoder.StatEncodes = 0;
                SpawnDev.Codecs.Images.WebP.WebPAnimEncoder.StatEncodeMs = 0;
                SpawnDev.Codecs.Images.WebP.WebPAnimEncoder.StatSetFrameMs = 0;
                WebPLossyEncoderGpu.StatAlphaEncodes = 0; WebPLossyEncoderGpu.StatAlphaMs = 0;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var file = await enc.EncodeAnimationAsync(frames, w, h, durations, o);
                double t = sw.Elapsed.TotalSeconds;
                anim.Add($"m{m} {t:F2} s ({t / frames.Count * 1000:F0} ms a frame, {file.Length} B; " +
                    $"{SpawnDev.Codecs.Images.WebP.WebPAnimEncoder.StatEncodes} frame encodes, " +
                    $"{SpawnDev.Codecs.Images.WebP.WebPAnimEncoder.StatEncodeMs:F0} ms in them, " +
                    $"{SpawnDev.Codecs.Images.WebP.WebPAnimEncoder.StatSetFrameMs:F0} ms in SetFrame's rectangle readbacks, " +
                    $"{WebPLossyEncoderGpu.StatAlphaEncodes} ALPH encodes, {WebPLossyEncoderGpu.StatAlphaMs:F0} ms in them)");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossy WebP animation 25 x {w}x{h} q90, warm: " + string.Join("; ", anim));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_768_FirstUseAndWarmTimes()
    {
        RequireBenchmarks();   // a measurement, not a check: CODECS_BENCH=1 runs it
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
    private static void EmptyChainKernel(ArrayView<int> a, ArrayView<int> b, ArrayView<int> c, ArrayView<int> d, ArrayView<int> e,
        ArrayView<int> f, ArrayView<int> g, int k, int flag)
    {
        // never true (flag is -1): the stores keep every view bound without writing
        if (flag >= 0 && Grid.GlobalIndex.X == 0) { a[0] = k; b[0] = k; c[0] = k; d[0] = k; e[0] = k; f[0] = k; g[0] = k; }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task WebPLossyEncoderGpu_WarmFrame_LaunchCost()
    {
        RequireBenchmarks();   // a measurement, not a check: CODECS_BENCH=1 runs it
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
                    double hostMs = 0, drainMs = 0;
                    for (int k = 0; k < reps; k++)
                    {
                        await enc.EncodeAsync(rgba, w, h, o);
                        hostMs += WebPLossyEncoderGpu.LastRdLoopHostMs;
                        drainMs += WebPLossyEncoderGpu.LastRdLoopDrainMs;
                    }
                    double per = sw.Elapsed.TotalSeconds / reps;
                    long launches = LaunchPacer.TotalLaunches / reps;
                    report.Add($"flush {(f?.ToString() ?? "64")} / wait {(wt?.ToString() ?? "256")}: {per * 1000:F1} ms, {launches} paced launches, " +
                        $"{per * 1e6 / Math.Max(1, launches):F0} us each; RD loop host {hostMs / reps:F1} ms + drain {drainMs / reps:F1} ms");
                }
                finally { LaunchPacer.FlushEveryOverride = null; LaunchPacer.WaitEveryOverride = null; }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossy WebP m4 512x352 warm frame: " + string.Join("; ", report));

            // Where the GPU time goes (no mid-loop waits, so the drain is the GPU time the host loop did not hide): the RD
            // loop with one stage alone (the file is garbage: the timing is the point), with no stage (the window kernels
            // only), and a chain of 1,362 empty dispatches of the same shape (7 views + 2 ints, explicitly grouped): the
            // per-pass floor of the backend
            var split = new List<string>();
            LaunchPacer.FlushEveryOverride = 1024; LaunchPacer.WaitEveryOverride = 1 << 20;
            try
            {
                async Task<string> MaskedAsync(int mask, string name, WebPLossyEncodeOptions? opt = null)
                {
                    WebPLossyEncoderGpu.RdStageMask = mask;
                    double host = 0, drain = 0, total = 0;
                    const int reps = 3;
                    for (int k = 0; k <= reps; k++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        try { await enc.EncodeAsync(rgba, w, h, opt ?? o); } catch (Exception) { }
                        if (k == 0) continue;
                        total += sw.Elapsed.TotalMilliseconds;
                        host += WebPLossyEncoderGpu.LastRdLoopHostMs;
                        drain += WebPLossyEncoderGpu.LastRdLoopDrainMs;
                    }
                    return $"{name}: frame {total / reps:F1} ms, RD host {host / reps:F1} + drain {drain / reps:F1}";
                }
                split.Add(await MaskedAsync(-1, "all stages"));
                string[] names = { "prepare", "intra16", "intra4", "uv", "record" };
                for (int st = 0; st < names.Length; st++) split.Add(await MaskedAsync(1 << st, names[st] + " alone"));
                split.Add(await MaskedAsync(0, "no stage"));
                // method 0 (RD_OPT_NONE): prepare, RefineStage (in stage 1's slot), record
                var o0 = new WebPLossyEncodeOptions { Quality = 90, Method = 0 };
                split.Add(await MaskedAsync(-1, "m0 all stages", o0));
                split.Add(await MaskedAsync(1 << 0, "m0 prepare alone", o0));
                split.Add(await MaskedAsync(1 << 1, "m0 refine alone", o0));
                split.Add(await MaskedAsync(1 << 4, "m0 record alone", o0));
                split.Add(await MaskedAsync(0, "m0 no stage", o0));
                // the phases of one whole warm encode, from outside the RD loop's split (host clock, ms since the previous mark)
                foreach (var (po, pname) in new[] { (o, "m4"), (o0, "m0") })
                {
                    WebPLossyEncoderGpu.RdStageMask = -1;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    await enc.EncodeAsync(rgba, w, h, po);
                    double whole = sw.Elapsed.TotalMilliseconds;
                    split.Add($"{pname} phases (whole EncodeAsync {whole:F1} ms): " +
                        string.Join(", ", WebPLossyEncoderGpu.LastPhases.Select(ph => $"{ph.Name} {ph.Ms:F1}")));
                }
            }
            finally { WebPLossyEncoderGpu.RdStageMask = -1; LaunchPacer.FlushEveryOverride = null; LaunchPacer.WaitEveryOverride = null; }

            using (var b0 = acc.Allocate1D<int>(1024))
            {
                var empty = acc.LoadStreamKernel<ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(EmptyChainKernel);
                var v = b0.View;
                for (int round = 0; round < 3; round++)
                {
                    var pacer = new LaunchPacer(acc, 1024, 1 << 20);
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int k = 0; k < 1362; k++)
                    {
                        empty(new KernelConfig(10, 64), v.SubView(0, 128), v.SubView(128, 128), v.SubView(256, 128), v.SubView(384, 128), v.SubView(512, 128), v.SubView(640, 128), v.SubView(768, 128), k, -1);
                        await pacer.LaunchedAsync();
                    }
                    double hostMs = sw.Elapsed.TotalMilliseconds;
                    sw.Restart();
                    await acc.SynchronizeAsync();
                    double drainMs = sw.Elapsed.TotalMilliseconds;
                    if (round == 2) split.Add($"1362 empty dispatches: host {hostMs:F1} + drain {drainMs:F1} ms = {(hostMs + drainMs) * 1000 / 1362:F0} us each");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossy WebP m4 512x352 GPU split (flush 1024, no waits): " + string.Join("; ", split));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_FirstUseAndWarmTimes()
    {
        RequireBenchmarks();   // a measurement, not a check: CODECS_BENCH=1 runs it
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            // a key frame and an inter frame of a panning 352x288 picture
            const int w = 352, h = 288;
            var clip = Enumerable.Range(0, 2).Select(t => Vp8PanPlane(w, h, 1, 0.75, 0.25, t, 0).Select(v => v / 255f).ToArray()).ToList();
            var report = new List<string>();
            foreach (var codec in new[] { VideoCodec.Vp8, VideoCodec.Av1, VideoCodec.Vp9 })
            {
                using var encoder = new VideoFileEncoderGpu(acc);
                var options = new VideoFileEncodeOptions { Codec = codec, Container = VideoContainer.WebM, QIndex = 45, FrameChannels = 1 };
                long loaded = acc.LoadedKernelCount;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var cold = await encoder.EncodeAsync(clip, w, h, 24, 1, null, options);
                double tCold = sw.Elapsed.TotalSeconds;
                loaded = acc.LoadedKernelCount - loaded;
                sw.Restart();
                var warm = await encoder.EncodeAsync(clip, w, h, 24, 1, null, options);
                double tWarm = sw.Elapsed.TotalSeconds;
                EqualBytes(cold, warm, $"{codec}: the same clip encodes to the same file");
                report.Add($"{codec} first {tCold:F2} s ({loaded} kernels), warm {tWarm:F2} s, {cold.Length} B");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: video file, 2 frames {w}x{h}, first use: {string.Join("; ", report)}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

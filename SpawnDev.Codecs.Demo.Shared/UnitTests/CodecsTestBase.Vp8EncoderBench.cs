// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// How far the VP8 inter encoder is from libvpx on real video: a measurement (CODECS_BENCH=1), desktop only (ffmpeg's libvpx encoder
// is the yardstick). A clip is coded at four fixed quantizers by each configuration, every output is decoded (ours: the encoder's
// own reconstruction, which the other tests hold equal to the decoders'; libvpx's: ffmpeg), and the rate-distortion curves are
// compared by BD-rate: the average bitrate difference at equal luma PSNR (negative = fewer bytes than libvpx).
//
// Clips: two of libvpx's conformance vectors decoded (1410: ice hockey, 352x288, a pan with a moving player; 015: 320x240, a camera
// move behind leaves, occlusions), or the video named by VP8_BENCH_CLIP (anything ffmpeg reads); the first VP8_BENCH_FRAMES frames
// (default 30). VP8_BENCH_LAMBDAS: IntraLambdaDivisor values to sweep. VP8_BENCH_STEPS: how many times finer the quantizer steps of the key frame / the golden frames are than the others',
// such as 2/1,4/2. VP8_BENCH_ONLY: parts of configurations' names: only those. The quantizers are the same on both sides: libvpx's 0 .. 63
// scale and the quantizer index each stands for (vp8 quantizer_trans).

using System.Globalization;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000)]
    public async Task Bench_Vp8InterFrameEncoder_RateDistortionAgainstLibvpx()
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            int count = int.Parse(Environment.GetEnvironmentVariable("VP8_BENCH_FRAMES") ?? "30", CultureInfo.InvariantCulture);
            foreach (var (name, w, h, clip) in Vp8BenchClips(count))
            {
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {w}x{h}, {clip.Count} frames, one key frame, fixed quantizers");

                // the yardstick: libvpx at its best quality setting for one pass without hidden frames, at fixed quantizers
                var reference = new List<(double Bytes, double Psnr)>();
                foreach (int q in new[] { 12, 26, 40, 56 })
                {
                    var ivf = FfmpegOracle.EncodeVideoI420(clip, w, h, ".ivf", new[] { "-c:v", "libvpx", "-b:v", "200M", "-qmin", $"{q}", "-qmax", $"{q}",
                        "-deadline", "good", "-cpu-used", "0", "-auto-alt-ref", "0", "-lag-in-frames", "0", "-g", "9999" });
                    var shown = FfmpegOracle.DecodeVideoI420(ivf, ".ivf", w, h);
                    if (shown.Count != clip.Count) throw new Exception($"libvpx coded {shown.Count} of {clip.Count} frames");
                    var sizes = Vp8Packets.ReadFile(ivf).Select(p => p.Length).ToList();
                    reference.Add((sizes.Sum(), LumaPsnr(clip, shown, w, h)));
                    Console.WriteLine($"[report] libvpx q {q}: {sizes.Sum()} B (key {sizes[0]}), luma PSNR {reference[^1].Psnr:F2} dB");
                }

                using var enc = new Vp8InterFrameEncoderGpu(acc);
                int standard = enc.IntraLambdaDivisor;
                var configs = new List<(string Name, Action Set)>
                {
                    ("everything", () => { }),
                    ("no SPLITMV", () => enc.SplitMacroblocks = false),
                    ("no golden / alt-ref", () => enc.GoldenReferences = false),
                    ("no B_PRED", () => enc.BPredMacroblocks = false),
                    ("no intra", () => enc.IntraMacroblocks = false),
                };
                foreach (var part in (Environment.GetEnvironmentVariable("VP8_BENCH_LAMBDAS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
                {
                    int divisor = int.Parse(part, CultureInfo.InvariantCulture);
                    configs.Add(($"lambda divisor {divisor}", () => enc.IntraLambdaDivisor = divisor));
                }
                double[] steps = Array.ConvertAll(Vp8Quantizer.AcQLookup, s => (double)s);
                var finer = new Dictionary<string, (double Key, double Golden)>();
                foreach (string part in (Environment.GetEnvironmentVariable("VP8_BENCH_STEPS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
                {
                    double[] z = Array.ConvertAll(part.Split('/'), s => double.Parse(s, CultureInfo.InvariantCulture));
                    finer[$"steps {part} times finer"] = (z[0], z[1]);
                    configs.Add(($"steps {part} times finer", () => { }));
                }
                if (Environment.GetEnvironmentVariable("VP8_BENCH_ONLY") is { Length: > 0 } only)
                    configs = configs.Where(c => only.Split(',', StringSplitOptions.RemoveEmptyEntries).Any(c.Name.Contains)).ToList();
                foreach (var (config, set) in configs)
                {
                    enc.SplitMacroblocks = enc.BPredMacroblocks = enc.IntraMacroblocks = enc.GoldenReferences = true;
                    enc.IntraLambdaDivisor = standard;
                    set();
                    var curve = new List<(double Bytes, double Psnr)>();
                    string detail = "";
                    foreach (int q in new[] { 15, 31, 59, 106 })
                    {
                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        long bytes = 0, key = 0;
                        int split = 0, intra = 0, golden = 0, alt = 0;
                        var recon = new List<byte[]>();
                        for (int f = 0; f < clip.Count; f++)
                        {
                            var (y, u, v) = Vp8BenchPlanes(clip[f], w, h);
                            double ratio = !finer.TryGetValue(config, out var most) ? 1 : f == 0 ? most.Key : f % enc.GoldenInterval == 0 ? most.Golden : 1;
                            int at = Av1FramesAhead.AtRatio(steps, q, 1 / ratio);
                            var packet = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, at) : await enc.EncodeFrameAsync(y, u, v, w, h, at);
                            if (f == 0) key = packet.Length; else { split += enc.LastSplitMacroblocks; intra += enc.LastIntraMacroblocks; golden += enc.LastGoldenMacroblocks; alt += enc.LastAltRefMacroblocks; }
                            bytes += packet.Length;
                            recon.Add(await enc.ReadReconAsync());
                        }
                        curve.Add((bytes, LumaPsnr(clip, recon, w, h)));
                        detail += $"; q {q}: {bytes} B (key {key}), {curve[^1].Psnr:F2} dB, {split} split, {intra} intra, {golden} golden, {alt} alt-ref, {clock.Elapsed.TotalMilliseconds / clip.Count:F0} ms a frame";
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {config}: BD-rate {BdRate(reference, curve):+0.0;-0.0} % against libvpx{detail}");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private static List<(string Name, int Width, int Height, List<byte[]> Frames)> Vp8BenchClips(int count, string variable = "VP8_BENCH_CLIP")
    {
        var clips = new List<(string, int, int, List<byte[]>)>();
        void Add(string name, byte[] file, string ext)
        {
            var size = FfmpegOracle.Probe(file, ext, "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0").Trim().Split(',');
            int w = int.Parse(size[0], CultureInfo.InvariantCulture), h = int.Parse(size[1], CultureInfo.InvariantCulture);
            clips.Add((name, w, h, FfmpegOracle.DecodeVideoI420(file, ext, w, h).Take(count).ToList()));
        }
        if (Environment.GetEnvironmentVariable(variable) is { Length: > 0 } paths)
            foreach (string path in paths.Split(';', StringSplitOptions.RemoveEmptyEntries)) Add(Path.GetFileName(path), File.ReadAllBytes(path), Path.GetExtension(path));
        else
            foreach (var v in Vp8Vectors().Where(v => v.Name is "vp80-03-segmentation-1410.ivf" or "vp80-00-comprehensive-015.ivf"))
                Add(v.Name + " decoded", v.File, ".ivf");
        return clips;
    }

    private static (byte[] Y, byte[] U, byte[] V) Vp8BenchPlanes(byte[] i420, int w, int h)
    {
        int c = ((w + 1) / 2) * ((h + 1) / 2);
        return (i420.AsSpan(0, w * h).ToArray(), i420.AsSpan(w * h, c).ToArray(), i420.AsSpan(w * h + c, c).ToArray());
    }

    /// <summary>The luma PSNR of a clip: the mean squared error over every frame, then decibels.</summary>
    private static double LumaPsnr(List<byte[]> source, List<byte[]> shown, int w, int h)
    {
        double sse = 0;
        for (int f = 0; f < source.Count; f++)
            for (int k = 0; k < w * h; k++) { double d = source[f][k] - shown[f][k]; sse += d * d; }
        return 10 * Math.Log10(255.0 * 255.0 / Math.Max(1e-9, sse / ((double)source.Count * w * h)));
    }

    /// <summary>
    /// BD-rate in percent: the mean difference of the log rates over the PSNR range both curves cover (each interpolated linearly in
    /// log rate between its points), as a rate ratio. NaN when the ranges do not overlap.
    /// </summary>
    private static double BdRate(List<(double Bytes, double Psnr)> reference, List<(double Bytes, double Psnr)> test)
    {
        var a = reference.OrderBy(p => p.Psnr).ToList();
        var b = test.OrderBy(p => p.Psnr).ToList();
        double low = Math.Max(a[0].Psnr, b[0].Psnr), high = Math.Min(a[^1].Psnr, b[^1].Psnr);
        if (high <= low) return double.NaN;
        static double LogRate(List<(double Bytes, double Psnr)> c, double psnr)
        {
            int k = 1;
            while (k < c.Count - 1 && c[k].Psnr < psnr) k++;
            double t = (psnr - c[k - 1].Psnr) / (c[k].Psnr - c[k - 1].Psnr);
            return Math.Log(c[k - 1].Bytes) + t * (Math.Log(c[k].Bytes) - Math.Log(c[k - 1].Bytes));
        }
        const int Steps = 200;
        double sum = 0;
        for (int s = 0; s <= Steps; s++)
        {
            double psnr = low + (high - low) * s / Steps;
            sum += LogRate(b, psnr) - LogRate(a, psnr);
        }
        return (Math.Exp(sum / (Steps + 1)) - 1) * 100;
    }

    /// <summary>The BD-rate helper on known curves: a curve of k times the bytes at every PSNR is (k - 1) * 100 percent.</summary>
    [TestMethod(Category = "CpuOnly")]
    public Task BdRate_KnownCurves_GivesTheRateRatio()
    {
        var a = new List<(double, double)> { (1000, 30), (2100, 33), (4300, 36), (9000, 39) };
        var same = BdRate(a, a);
        var half = BdRate(a, a.Select(p => (p.Item1 * 0.5, p.Item2)).ToList());
        var more = BdRate(a, a.Select(p => (p.Item1 * 1.25, p.Item2)).ToList());
        True(Math.Abs(same) < 1e-9, $"equal curves: {same}");
        True(Math.Abs(half + 50) < 1e-6, $"half the bytes: {half}");
        True(Math.Abs(more - 25) < 1e-6, $"a quarter more: {more}");
        True(double.IsNaN(BdRate(a, new List<(double, double)> { (100, 10), (200, 20) })), "curves without a common PSNR range have no BD-rate");
        return Task.CompletedTask;
    }
}

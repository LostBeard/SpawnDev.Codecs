// The VP9 encoder's loop filter (Vp9EncoderLoopFilterGpu): whatever level and sharpness a frame has, a decoder shows what the encoder
// predicts the next frame from; the level the encoder picks brings the frames closer to the source than no filter, and never further
// away; and a measurement on real clips (CODECS_BENCH=1) of what it is worth in bytes, with libvpx as the yardstick.

using System.Globalization;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Frame <paramref name="n"/> of a picture without block edges of its own that moves by (2.5, -1.25) pixels a frame.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9SmoothClipFrame(int w, int h, int n)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) y[r * w + c] = (byte)Math.Clamp(Math.Round(Vp9SmoothTexture(c - 2.5 * n, r + 1.25 * n, 1)), 0, 255);
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                u[r * cw + c] = (byte)Math.Clamp(Math.Round(64 + Vp9SmoothTexture(2 * c - 2.5 * n, 2 * r + 1.25 * n, 11) / 2), 0, 255);
                v[r * cw + c] = (byte)Math.Clamp(Math.Round(64 + Vp9SmoothTexture(2 * c - 2.5 * n, 2 * r + 1.25 * n, 21) / 2), 0, 255);
            }
        return (y, u, v);
    }

    private static long SquaredError(byte[] a, byte[] b)
    {
        long sum = 0;
        for (int i = 0; i < a.Length; i++) { int d = a[i] - b[i]; sum += d * d; }
        return sum;
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_LoopFilter_DecoderAgreesAndCloserToTheSource()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            var report = new List<string>();
            const int frames = 5;
            // 144x72: whole blocks and more than one superblock row; 70x50: every kind of leaf at the picture's edges
            foreach (var (w, h) in new[] { (144, 72), (70, 50) })
                foreach (int q in new[] { 60, 140 })
                {
                    // null: the encoder's own choice; the fixed ones: every filter size at the strongest level, and a sharpness that changes the limits
                    var errors = new Dictionary<string, (long Key, long All, int Bytes)>();
                    foreach (var (name, on, level, sharpness) in new (string, bool, int?, int)[] { ("off", false, null, 0), ("on", true, null, 0), ("63", true, 63, 0), ("20 sharp 5", true, 20, 5) })
                    {
                        string tag = $"{w}x{h} q{q} filter {name}";
                        using var enc = new Vp9EncoderGpu(acc) { LoopFilter = on, LoopFilterLevel = level, Filter = new() { Sharpness = sharpness } };
                        using var dec = new Vp9DecoderGpu(acc);
                        long key = 0, all = 0;
                        int total = 0;
                        var levels = new List<int>();
                        for (int n = 0; n < frames; n++)
                        {
                            var (y, u, v) = Vp9SmoothClipFrame(w, h, n);
                            var (bytes, _) = await enc.EncodeFrameAsync(y, u, v, w, h, q);
                            total += bytes.Length;
                            levels.Add(enc.LastFilterLevel);
                            var recon = await enc.ReadReconAsync();
                            var shown = await dec.DecodePacketAsync(bytes);
                            if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) { failures.Add($"{tag} frame {n}: decoder != encoder reconstruction"); break; }
                            long error = SquaredError(y.Concat(u).Concat(v).ToArray(), recon);
                            all += error;
                            if (n == 0) key = error;
                        }
                        errors[name] = (key, all, total);
                        report.Add($"{tag}: {total} B, squared error {all} (key {key}), levels {string.Join(' ', levels)}");
                        int want = level ?? 0;
                        if (on ? level != null && levels.Any(l => l != want) : levels.Any(l => l != 0)) failures.Add($"{tag}: levels {string.Join(' ', levels)}");
                        if (on && level == null && levels.All(l => l == 0)) failures.Add($"{tag}: no frame was filtered");
                    }
                    if (errors.Count < 4) continue;
                    // the key frame: the same coefficients, so the picked level can only bring it closer; the clip: closer, at no more than a few bytes more
                    if (errors["on"].Key > errors["off"].Key) failures.Add($"{w}x{h} q{q}: the filtered key frame is further from the source ({errors["on"].Key} / {errors["off"].Key})");
                    if (errors["on"].All >= errors["off"].All) failures.Add($"{w}x{h} q{q}: the filtered clip is no closer to the source ({errors["on"].All} / {errors["off"].All})");
                    if (errors["on"].Bytes > errors["off"].Bytes * 1.05) failures.Add($"{w}x{h} q{q}: {errors["on"].Bytes} bytes filtered, {errors["off"].Bytes} not");
                }
            Console.WriteLine($"{acc.AcceleratorType}: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The structural similarity of the luma planes (Wang et al. 2004, over 8x8 windows every 4 pixels, their plain mean over all frames) as -10 log10(1 - SSIM). Unlike the PSNR of
    /// a clip it does not add the errors of flat and busy parts, which is what quantizing them differently is for.
    /// </summary>
    private static double LumaSsim(List<byte[]> source, List<byte[]> shown, int w, int h)
    {
        double total = 0;
        long windows = 0;
        for (int f = 0; f < source.Count; f++)
            for (int y = 0; y + 8 <= h; y += 4)
                for (int x = 0; x + 8 <= w; x += 4)
                {
                    long a = 0, b = 0, aa = 0, bb = 0, ab = 0;
                    for (int r = y; r < y + 8; r++)
                        for (int c = x; c < x + 8; c++)
                        {
                            int p = source[f][r * w + c], q = shown[f][r * w + c];
                            a += p; b += q; aa += p * p; bb += q * q; ab += p * q;
                        }
                    // 64 times the means, 4096 times the variances: so are the two constants, (0.01 * 255)^2 and (0.03 * 255)^2
                    double c1 = 6.5025 * 4096, c2 = 58.5225 * 4096, va = 64.0 * aa - (double)a * a, vb = 64.0 * bb - (double)b * b, cov = 64.0 * ab - (double)a * b;
                    total += (2.0 * a * b + c1) * (2 * cov + c2) / (((double)a * a + (double)b * b + c1) * (va + vb + c2));
                    windows++;
                }
        return -10 * Math.Log10(Math.Max(1e-10, 1 - total / windows));
    }

    /// <summary>
    /// The clips, the quantizers' range and the method of Bench_Vp8InterFrameEncoder_RateDistortionAgainstLibvpx (VP9_BENCH_CLIP, VP9_BENCH_FRAMES); BD-rate
    /// against the encoder with DC prediction only in its key frames, one block and transform size and no dropped blocks, and against libvpx, of the clip and of its key frame alone. VP9_BENCH_FILTER=1: also without the
    /// loop filter and with sharpness 3 and 7. VP9_BENCH_ONLY: parts of configurations' names, such as golden,reference: besides the first two only those (for more
    /// frames in the time). VP9_BENCH_INTRA, VP9_BENCH_INTER: lists of lambda divisor / dead zone / rounding of the intra / inter blocks, such as 16/64/64.
    /// VP9_BENCH_BOTH: the same for both kinds at once, such as 16/64/64+8/100/48. VP9_BENCH_STEPS: how many times finer the quantizer steps of the key frame / the golden frames are than the
    /// others', such as 2/1,4/2 (libvpx has 4/2). By PSNR, and by SSIM (<see cref="LumaSsim"/>) against the files' setting and libvpx: adaptive
    /// quantization is judged by the second.
    /// </summary>
    [TestMethod(Timeout = 1800000)]
    public async Task Bench_Vp9EncoderGpu_RateDistortionAgainstLibvpx()
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            int count = int.Parse(Environment.GetEnvironmentVariable("VP9_BENCH_FRAMES") ?? "30", CultureInfo.InvariantCulture);
            foreach (var (name, w, h, clip) in Vp8BenchClips(count, "VP9_BENCH_CLIP"))
            {
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {w}x{h}, {clip.Count} frames, one key frame, fixed quantizers");
                var reference = new List<(double Bytes, double Psnr)>();
                var referenceKey = new List<(double Bytes, double Psnr)>();
                var referenceSsim = new List<(double Bytes, double Psnr)>();
                foreach (int q in new[] { 15, 28, 40, 54 })
                {
                    var ivf = FfmpegOracle.EncodeVideoI420(clip, w, h, ".ivf", new[] { "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", $"{q}", "-qmin", $"{q}", "-qmax", $"{q}",
                        "-deadline", "good", "-cpu-used", "0", "-auto-alt-ref", "0", "-lag-in-frames", "0", "-g", "9999" });
                    var shown = FfmpegOracle.DecodeVideoI420(ivf, ".ivf", w, h);
                    if (shown.Count != clip.Count) throw new Exception($"libvpx coded {shown.Count} of {clip.Count} frames");
                    var sizes = Vp9Packets.ReadFile(ivf).Select(p => p.Length).ToList();
                    reference.Add((sizes.Sum(), LumaPsnr(clip, shown, w, h)));
                    referenceKey.Add((sizes[0], LumaPsnr(clip.Take(1).ToList(), shown.Take(1).ToList(), w, h)));
                    referenceSsim.Add((sizes.Sum(), LumaSsim(clip, shown, w, h)));
                    Console.WriteLine($"[report] libvpx q {q}: {sizes.Sum()} B (key {sizes[0]}), luma PSNR {reference[^1].Psnr:F2} dB, SSIM {referenceSsim[^1].Psnr:F2} dB");
                }
                List<(double Bytes, double Psnr)>? first = null, firstKey = null, filesSsim = null;
                var configs = new List<(string, Action<Vp9EncoderGpu>)> { ("DC key frames, one block and transform size", e => { e.IntraModes = false; e.TransformSizes = false; e.SmallBlocks = false; e.LargeBlocks = false; e.IntraBlocks = false; e.ForwardUpdates = false; e.InterLambdaDivisor = 0; }), ("as files have it", _ => { }) };
                if (Environment.GetEnvironmentVariable("VP9_BENCH_FILTER") == "1")
                {
                    configs.Add(("no loop filter", e => e.LoopFilter = false));
                    foreach (int sharpness in new[] { 3, 7 }) configs.Add(($"sharpness {sharpness}", e => e.Filter = new() { Sharpness = sharpness }));
                }
                foreach (string part in (Environment.GetEnvironmentVariable("VP9_BENCH_INTRA") ?? "16/64/64,32/64/64,8/80/48").Split(',', StringSplitOptions.RemoveEmptyEntries))
                {
                    int[] z = Array.ConvertAll(part.Split('/'), s => int.Parse(s, CultureInfo.InvariantCulture));
                    configs.Add(($"intra lambda divisor {z[0]}, dead zone {z[1]}/{z[2]}", e => { e.IntraLambdaDivisor = z[0]; e.IntraZbinQ7 = z[1]; e.IntraRoundQ7 = z[2]; }));
                }
                // inter blocks: lambda divisor / dead zone / rounding (VP9_BENCH_INTER), and what each new choice gives
                foreach (string part in (Environment.GetEnvironmentVariable("VP9_BENCH_INTER") ?? "16/80/48,8/100/48,32/100/48").Split(',', StringSplitOptions.RemoveEmptyEntries))
                {
                    int[] z = Array.ConvertAll(part.Split('/'), s => int.Parse(s, CultureInfo.InvariantCulture));
                    configs.Add(($"inter lambda divisor {z[0]}, dead zone {z[1]}/{z[2]}", e => { e.InterLambdaDivisor = z[0]; e.InterZbinQ7 = z[1]; e.InterRoundQ7 = z[2]; }));
                }
                foreach (string part in (Environment.GetEnvironmentVariable("VP9_BENCH_BOTH") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
                {
                    int[] z = Array.ConvertAll(part.Split('/', '+'), s => int.Parse(s, CultureInfo.InvariantCulture));
                    configs.Add(($"both lambda divisors and dead zones: intra {z[0]}, {z[1]}/{z[2]}, inter {z[3]}, {z[4]}/{z[5]}", e =>
                    {
                        (e.IntraLambdaDivisor, e.IntraZbinQ7, e.IntraRoundQ7) = (z[0], z[1], z[2]);
                        (e.InterLambdaDivisor, e.InterZbinQ7, e.InterRoundQ7) = (z[3], z[4], z[5]);
                    }));
                }
                double[] steps = Enumerable.Range(0, 256).Select(q => (double)Vp9Dequantizer.AcQuant(q, 0, 8)).ToArray();
                var finer = new Dictionary<string, (double Key, double Golden)>();
                foreach (string part in (Environment.GetEnvironmentVariable("VP9_BENCH_STEPS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
                {
                    double[] z = Array.ConvertAll(part.Split('/'), s => double.Parse(s, CultureInfo.InvariantCulture));
                    string name9 = $"steps {part} times finer";
                    finer[name9] = (z[0], z[1]);
                    configs.Add((name9, _ => { }));
                }
                configs.Add(("no 8x8 blocks", e => e.SmallBlocks = false));
                configs.Add(("no blocks below 8x8", e => e.TinyBlocks = false));
                configs.Add(("no rectangular blocks", e => e.RectangularBlocks = false));
                configs.Add(("no 32x32 and 64x64 inter blocks", e => e.LargeBlocks = false));
                configs.Add(("no large intra blocks", e => e.LargeIntraBlocks = false));
                configs.Add(("each block's largest transform", e => e.TransformSizes = false));
                configs.Add(("one interpolation filter", e => e.SwitchableFilters = false));
                configs.Add(("vectors in quarters of a pixel only", e => e.HighPrecisionVectors = false));
                configs.Add(("no intra blocks in inter frames", e => e.IntraBlocks = false));
                configs.Add(("the frame before as the only reference", e => e.GoldenReferences = false));
                foreach (int interval in new[] { 4, 12 }) configs.Add(($"a golden frame every {interval} frames", e => e.GoldenInterval = interval));
                configs.Add(("no probabilities in the headers", e => e.ForwardUpdates = false));
                foreach (double strength in new[] { 1.0 / 12, 1.0 / 6 })
                    configs.Add(($"adaptive quantization, strength {strength.ToString("F2", CultureInfo.InvariantCulture)}", e => e.Segments = Vp9Segments.AdaptiveQuantization(strength)));
                configs.Add(("none of these", e => { e.SmallBlocks = false; e.LargeBlocks = false; e.LargeIntraBlocks = false; e.TransformSizes = false; }));
                configs.Add(("none of these, no dropped inter blocks", e => { e.SmallBlocks = false; e.LargeBlocks = false; e.LargeIntraBlocks = false; e.TransformSizes = false; e.InterLambdaDivisor = 0; }));
                if (Environment.GetEnvironmentVariable("VP9_BENCH_ONLY") is { Length: > 0 } only)
                    configs = configs.Where((c, i) => i < 2 || only.Split(',', StringSplitOptions.RemoveEmptyEntries).Any(part => c.Item1.Contains(part))).ToList();
                foreach (var (config, set) in configs)
                {
                    using var enc = new Vp9EncoderGpu(acc);
                    set(enc);
                    var curve = new List<(double Bytes, double Psnr)>();
                    var keyCurve = new List<(double Bytes, double Psnr)>();
                    var ssim = new List<(double Bytes, double Psnr)>();
                    string detail = "";
                    foreach (int q in new[] { 40, 80, 125, 180 })
                    {
                        enc.Reset();
                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        long bytes = 0, key = 0;
                        var levels = new List<int>();
                        var recon = new List<byte[]>();
                        for (int f = 0; f < clip.Count; f++)
                        {
                            var (y, u, v) = Vp8BenchPlanes(clip[f], w, h);
                            double ratio = !finer.TryGetValue(config, out var most) ? 1 : f == 0 ? most.Key : f % enc.GoldenInterval == 0 ? most.Golden : 1;
                            var (packet, _) = await enc.EncodeFrameAsync(y, u, v, w, h, Av1FramesAhead.AtRatio(steps, q, 1 / ratio));
                            if (f == 0) key = packet.Length;
                            bytes += packet.Length;
                            levels.Add(enc.LastFilterLevel);
                            recon.Add(await enc.ReadReconAsync());
                        }
                        curve.Add((bytes, LumaPsnr(clip, recon, w, h)));
                        keyCurve.Add((key, LumaPsnr(clip.Take(1).ToList(), recon.Take(1).ToList(), w, h)));
                        ssim.Add((bytes, LumaSsim(clip, recon, w, h)));
                        detail += $"; q {q}: {bytes} B (key {key}), {curve[^1].Psnr:F2} dB, SSIM {ssim[^1].Psnr:F2} dB, levels {levels[0]}, then {levels.Skip(1).DefaultIfEmpty().Min()} to {levels.Skip(1).DefaultIfEmpty().Max()} " +
                            $"(guesses {Vp9EncoderLoopFilterGpu.GuessLevel(q, true)}, {Vp9EncoderLoopFilterGpu.GuessLevel(q, false)}), {clock.Elapsed.TotalMilliseconds / clip.Count:F0} ms a frame";
                    }
                    first ??= curve;
                    firstKey ??= keyCurve;
                    if (config == "as files have it") filesSsim = ssim;
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {config}: BD-rate {BdRate(first, curve):+0.0;-0.0} % against the first (the key frame alone {BdRate(firstKey, keyCurve):+0.0;-0.0} %), " +
                        $"{BdRate(reference, curve):+0.0;-0.0} % against libvpx (the key frame alone {BdRate(referenceKey, keyCurve):+0.0;-0.0} %); by SSIM {BdRate(filesSsim ?? ssim, ssim):+0.0;-0.0} % against the files' setting, {BdRate(referenceSsim, ssim):+0.0;-0.0} % against libvpx{detail}");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Where the bits of inter frames go, in libvpx's streams and in ours, on the clips of <see cref="Bench_Vp9EncoderGpu_RateDistortionAgainstLibvpx"/>: the symbols our decoder counts,
    /// each kind at its own entropy (what perfectly adapted probabilities would make of it); the coefficients have the rest. Then the blocks: how many of each size, how many
    /// vectors and nonzero levels are coded.
    /// </summary>
    [TestMethod(Timeout = 1800000)]
    public async Task Bench_Vp9_WhereTheBitsOfInterFramesGo()
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            int count = int.Parse(Environment.GetEnvironmentVariable("VP9_BENCH_FRAMES") ?? "8", CultureInfo.InvariantCulture);
            // groups of counts: how many symbols each group's tree has
            static double Bits(int[] c, int at, int groups, int symbols)
            {
                double bits = 0;
                for (int g = 0; g < groups; g++)
                {
                    double all = 0;
                    for (int k = 0; k < symbols; k++) all += c[at + g * symbols + k];
                    for (int k = 0; k < symbols; k++)
                        if (c[at + g * symbols + k] is > 0 and var n) bits -= n * Math.Log2(n / all);
                }
                return bits;
            }
            string[] kinds = { "partitions", "skip flags", "intra modes", "references", "inter modes", "filters", "transform sizes", "vectors" };
            foreach (var (name, w, h, clip) in Vp8BenchClips(count, "VP9_BENCH_CLIP"))
            {
                async Task ReportAsync(string stream, List<byte[]> packets, double psnr)
                {
                    using var dec = new Vp9DecoderGpu(acc);
                    var bits = new double[kinds.Length];
                    var sizes = new long[16];
                    long total = 0, vectors = 0, blocks = 0, levels = 0, chroma = 0, tokens = 0, intra = 0;
                    var transforms = new long[4];   // nonzero levels by transform size
                    for (int n = 0; n < packets.Count; n++)
                    {
                        await dec.DecodePacketAsync(packets[n]);
                        if (n == 0) continue;
                        total += packets[n].Length;
                        var c = await dec.Pipeline.Parser.ReadCountsAsync();
                        bits[0] += Bits(c, Vp9Cnt.Partition, 16, 4);
                        bits[1] += Bits(c, Vp9Cnt.Skip, 3, 2);
                        bits[2] += Bits(c, Vp9Cnt.YMode, 4, 10) + Bits(c, Vp9Cnt.UvMode, 10, 10);
                        bits[3] += Bits(c, Vp9Cnt.IntraInter, 4, 2) + Bits(c, Vp9Cnt.CompInter, 5, 2) + Bits(c, Vp9Cnt.SingleRef, 10, 2) + Bits(c, Vp9Cnt.CompRef, 5, 2);
                        bits[4] += Bits(c, Vp9Cnt.InterMode, 7, 4);
                        bits[5] += Bits(c, Vp9Cnt.SwitchableInterp, 4, 3);
                        bits[6] += Bits(c, Vp9Cnt.Tx32, 2, 4) + Bits(c, Vp9Cnt.Tx16, 2, 3) + Bits(c, Vp9Cnt.Tx8, 2, 2);
                        bits[7] += Bits(c, Vp9Cnt.MvJoints, 1, 4);
                        for (int k = 0; k < 2; k++)
                        {
                            int m = Vp9Cnt.MvComp + k * Vp9Cnt.MvCompStride;
                            bits[7] += Bits(c, m + Vp9Cnt.MvSign, 1, 2) + Bits(c, m + Vp9Cnt.MvClasses, 1, 11) + Bits(c, m + Vp9Cnt.MvClass0, 1, 2) + Bits(c, m + Vp9Cnt.MvBits, 10, 2)
                                + Bits(c, m + Vp9Cnt.MvClass0Fp, 2, 4) + Bits(c, m + Vp9Cnt.MvFp, 1, 4) + Bits(c, m + Vp9Cnt.MvClass0Hp, 1, 2) + Bits(c, m + Vp9Cnt.MvHp, 1, 2);
                        }
                        for (int g = 0; g < 16; g++)   // four contexts a size: 8x8, 16x16, 32x32, 64x64; whole, two halves over each other, two beside each other, quarters
                            for (int k = 0; k < 4; k++) sizes[g / 4 * 4 + k] += c[Vp9Cnt.Partition + g * 4 + k];
                        for (int k = 0; k < 4; k++) vectors += c[Vp9Cnt.MvJoints + k];
                        for (int k = 0; k < 28; k++) blocks += c[Vp9Cnt.InterMode + k];
                        for (int k = 0; k < 4; k++) intra += c[Vp9Cnt.IntraInter + 2 * k];
                        for (int k = 0; k < 576; k++)
                        {
                            long some = c[Vp9Cnt.Coef + 4 * k + 1] + c[Vp9Cnt.Coef + 4 * k + 2];   // transform size, plane type, intra or inter, six bands of six contexts
                            levels += some;
                            transforms[k / 144] += some;
                            if (k / 72 % 2 == 1) chroma += some;
                            tokens += c[Vp9Cnt.Coef + 4 * k] + c[Vp9Cnt.Coef + 4 * k + 1] + c[Vp9Cnt.Coef + 4 * k + 2];
                        }
                    }
                    int frames = packets.Count - 1;
                    double rest = 8.0 * total - bits.Sum();
                    Console.WriteLine($"[report] {name}, {stream}: {psnr:F2} dB, {(double)total / frames:F0} B an inter frame; of these " +
                        string.Join(", ", kinds.Select((k, i) => $"{k} {bits[i] / 8 / frames:F0}")) + $", coefficients {rest / 8 / frames:F0} B ({(double)levels / frames:F0} levels, {(double)chroma / frames:F0} of them chroma, by transform size {string.Join("/", transforms.Select(k => $"{(double)k / frames:F0}"))}, {(double)tokens / frames:F0} tokens, " +
                        $"{rest / Math.Max(1, levels):F2} bits a level); {(double)blocks / frames:F0} inter and {(double)intra / frames:F0} intra blocks, {(double)vectors / frames:F0} vectors; " +
                        string.Join(", ", Enumerable.Range(0, 4).Reverse().Select(k => $"{8 << k}: {string.Join("/", Enumerable.Range(0, 4).Select(i => $"{(double)sizes[k * 4 + i] / frames:F0}"))}")));
                }
                foreach (int q in new[] { 15, 28, 40, 54 })
                {
                    var ivf = FfmpegOracle.EncodeVideoI420(clip, w, h, ".ivf", new[] { "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", $"{q}", "-qmin", $"{q}", "-qmax", $"{q}",
                        "-deadline", "good", "-cpu-used", "0", "-auto-alt-ref", "0", "-lag-in-frames", "0", "-g", "9999", "-frame-parallel", "0" });
                    await ReportAsync($"libvpx q {q}", Vp9Packets.ReadFile(ivf).ToList(), LumaPsnr(clip, FfmpegOracle.DecodeVideoI420(ivf, ".ivf", w, h), w, h));
                }
                using var enc = new Vp9EncoderGpu(acc);
                foreach (int q in new[] { 40, 80, 125, 180 })
                {
                    enc.Reset();
                    var packets = new List<byte[]>();
                    var recon = new List<byte[]>();
                    foreach (var frame in clip)
                    {
                        var (y, u, v) = Vp8BenchPlanes(frame, w, h);
                        packets.Add((await enc.EncodeFrameAsync(y, u, v, w, h, q)).Bytes);
                        recon.Add(await enc.ReadReconAsync());
                    }
                    await ReportAsync($"ours q {q}", packets, LumaPsnr(clip, recon, w, h));
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

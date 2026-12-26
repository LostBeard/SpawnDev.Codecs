// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// JpegDecoderGpu's way to decode a scan without restart markers on many threads (JpegParallelKernels), against its way with one thread a scan, which the fixtures of
// CodecsTestBase.JpegDecoderGpuTests.cs hold to libjpeg-turbo's pixels: the same pixels for every file, with small and usual parts, and the same refusals for damaged ones.
//
// JpegEncoderGpu's way to code such scans on many threads (JpegParallelEncoderKernels): the files of libjpeg-turbo, small and large ones, and the same files as with one thread.
//
// What they are worth is a measurement (CODECS_BENCH=1).

using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>What a file gives: its pixels with 16 bits a sample, or why it is refused.</summary>
    private static async Task<(byte[] Pixels, string Refusal)> JpegOutcome(JpegDecoderGpu decoder, byte[] file)
    {
        try { return ((await decoder.DecodeAsync(file, PixelFormat.Rgba16)).Pixels, ""); }
        catch (ImageDecodeException e) { return (System.Array.Empty<byte>(), e.Message); }
    }

    private static string? JpegOutcomesDiffer((byte[] Pixels, string Refusal) one, (byte[] Pixels, string Refusal) many)
    {
        if (one.Refusal != many.Refusal) return $"one thread says \"{one.Refusal}\", many \"{many.Refusal}\"";
        int at = one.Pixels.AsSpan().CommonPrefixLength(many.Pixels);
        return one.Pixels.Length == many.Pixels.Length && at == one.Pixels.Length ? null : $"other pixels from byte {at} of {one.Pixels.Length} on";
    }

    private static byte[] JpegParallelInput(string picture, int w, int h) => JpegEncoderPicture(picture, w, h).Select(v => (byte)(v >> 8)).ToArray();

    /// <summary>Every fixture, damaged ones too, in parts of 16 and 48 bytes: small files with many parts, which take many rounds.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task JpegDecoderGpu_ManyThreads_EveryFixture_AsOneThread()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var one = new JpegDecoderGpu(acc) { ParallelFromBytes = int.MaxValue };
            using var small = new JpegDecoderGpu(acc) { ParallelFromBytes = 1, ParallelPartBytes = 16 };
            using var middle = new JpegDecoderGpu(acc) { ParallelFromBytes = 1, ParallelPartBytes = 48 };
            var names = typeof(CodecsTestBase).Assembly.GetManifestResourceNames()
                .Where(n => n.StartsWith(JpegFixturePrefix, StringComparison.Ordinal) && n.EndsWith(".jpg", StringComparison.Ordinal))
                .Select(n => n.Substring(JpegFixturePrefix.Length, n.Length - JpegFixturePrefix.Length - 4)).OrderBy(n => n, StringComparer.Ordinal).ToArray();
            var failures = new List<string>();
            int healthy = 0;
            foreach (string name in names)
                try
                {
                    byte[] file = ReadEmbedded(JpegFixturePrefix + name + ".jpg");
                    var want = await JpegOutcome(one, file);
                    if (want.Refusal == "") healthy++;
                    foreach (var decoder in new[] { small, middle })
                    {
                        int irregular = decoder.ParallelFacts.Irregular;
                        string? differs = JpegOutcomesDiffer(want, await JpegOutcome(decoder, file));
                        if (differs != null) failures.Add($"{name}, parts of {decoder.ParallelPartBytes}: {differs}");
                        if (want.Refusal == "" && decoder.ParallelFacts.Irregular != irregular) failures.Add($"{name}, parts of {decoder.ParallelPartBytes}: a good file was left to one thread");
                    }
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {names.Length} JPEG files, {healthy} of them good; in parts of 16 bytes {small.ParallelFacts}, of 48 {middle.ParallelFacts}; {failures.Count} failures");
            Equal(0, one.ParallelFacts.Scans, "scans of the decoder with one thread");
            True(healthy > 100 && small.ParallelFacts.Scans >= healthy / 2 && middle.ParallelFacts.Scans >= healthy / 2, $"{healthy} good files, {small.ParallelFacts.Scans} and {middle.ParallelFacts.Scans} scans on many threads");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Larger pictures of many kinds as every caller gets them, with the parts the decoder chooses.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task JpegDecoderGpu_ManyThreads_LargerPictures_AsOneThread()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new JpegEncoderGpu(acc);
            using var one = new JpegDecoderGpu(acc) { ParallelFromBytes = int.MaxValue };
            using var many = new JpegDecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (name, picture, w, h, o) in new (string, string, int, int, JpegEncodeOptions)[]
            {
                ("4:2:0", "photo", 1280, 720, new() { Quality = 85 }),
                ("4:4:4 with its own tables", "photo", 801, 603, new() { Quality = 92, Subsampling = JpegSubsampling.Yuv444, OptimizeHuffman = true }),
                ("noise 4:2:2", "noise", 320, 240, new() { Quality = 95, Subsampling = JpegSubsampling.Yuv422 }),
                ("areas", "flat", 1024, 768, new() { Quality = 75 }),
                ("one colour", "even", 2048, 1024, new() { Quality = 85 }),
                ("grey", "dither", 700, 500, new() { Quality = 60, Subsampling = JpegSubsampling.Gray }),
                ("progressive", "photo", 1000, 700, new() { Quality = 85, Progressive = true }),
                ("progressive noise 4:4:4", "noise", 256, 256, new() { Quality = 80, Progressive = true, Subsampling = JpegSubsampling.Yuv444 }),
                ("12 bits", "photo", 640, 480, new() { Quality = 90, Precision = 12 }),
                ("a scan for each component", "photo", 640, 480, new() { Quality = 90, Scans = [new([0]), new([1]), new([2])] }),
                ("RGB, one table for all", "photo", 500, 400, new() { Quality = 85, Colors = JpegFileColors.Rgb }),
                ("lossless", "photo", 500, 400, new() { Lossless = true, Predictor = 4 }),
                ("lossless noise, grey", "noise", 400, 300, new() { Lossless = true, Subsampling = JpegSubsampling.Gray }),
                ("restart markers", "photo", 640, 480, new() { Quality = 90, RestartRows = 1 }),
            })
                try
                {
                    byte[] file = await enc.EncodeAsync(JpegParallelInput(picture, w, h), w, h, o);
                    var before = many.ParallelFacts;
                    var want = await JpegOutcome(one, file);
                    string? differs = JpegOutcomesDiffer(want, await JpegOutcome(many, file));
                    var facts = many.ParallelFacts;
                    if (want.Refusal != "") failures.Add($"{name}: refused: {want.Refusal}");
                    if (differs != null) failures.Add($"{name}: {differs}");
                    int scans = facts.Scans - before.Scans;
                    if (o.RestartRows == 0 ? scans == 0 : scans != 0) failures.Add($"{name}: {scans} scans on many threads");
                    if (facts.Irregular != before.Irregular) failures.Add($"{name}: left to one thread");
                    report.Add($"{name} {w}x{h}: {file.Length} B, {scans} scans in {facts.Rounds - before.Rounds} rounds");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            Console.WriteLine($"[report] {acc.AcceleratorType}: JPEG on many threads: {string.Join("; ", report)}; {many.ParallelFacts.Unsettled} scans did not settle");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Damage of every kind behind the headers: the same pixels, or the same refusal, as with one thread.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task JpegDecoderGpu_ManyThreads_Damage_AsOneThread()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new JpegEncoderGpu(acc);
            using var one = new JpegDecoderGpu(acc) { ParallelFromBytes = int.MaxValue };
            using var many = new JpegDecoderGpu(acc) { ParallelFromBytes = 1, ParallelPartBytes = 64 };
            var failures = new List<string>();
            int refused = 0, shown = 0;
            foreach (var (name, o) in new (string, JpegEncodeOptions)[] { ("sequential", new() { Quality = 80 }), ("progressive", new() { Quality = 80, Progressive = true }) })
            {
                byte[] good = await enc.EncodeAsync(JpegParallelInput("photo", 200, 152), 200, 152, o);
                int data = good.AsSpan().IndexOf((ReadOnlySpan<byte>)[0xFF, 0xDA]) + 14, end = good.Length - 2;
                uint random = 7;
                for (int k = 0; k < 34; k++)
                {
                    random = unchecked(random * 1664525 + 1013904223);
                    int at = data + (int)(random % (uint)(end - data - 16));
                    byte[] file = (k % 8) switch
                    {
                        0 => good[..at],
                        1 => [.. good[..at], (byte)(good[at] ^ (1 << (k / 8))), .. good[(at + 1)..]],
                        2 => [.. good[..at], 0xFF, .. good[(at + 1)..]],
                        3 => [.. good[..at], 0xFF, 0xFF, .. good[at..]],
                        4 => [.. good[..at], .. good[(at + 1 + k / 8)..]],
                        5 => [.. good[..at], .. new byte[12], .. good[(at + 12)..]],
                        6 => [.. good[..at], 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, .. good[at..]],
                        _ => [.. good[..at], 0xFF, 0xD9],
                    };
                    // more data than the picture needs is no damage, nor are fill bytes before a marker
                    if (k == 32) file = [.. good[..end], .. Enumerable.Repeat((byte)0x55, 300), .. good[end..]];
                    if (k == 33) file = [.. good[..end], 0xFF, 0xFF, .. good[end..]];
                    try
                    {
                        var want = await JpegOutcome(one, file);
                        if (want.Refusal == "") shown++;
                        else refused++;
                        string? differs = JpegOutcomesDiffer(want, await JpegOutcome(many, file));
                        if (differs != null) failures.Add($"{name}, damage {k} at {at}: {differs}");
                        if (k >= 32 && want.Refusal != "") failures.Add($"{name}, damage {k}: refused: {want.Refusal}");
                    }
                    catch (Exception e) { failures.Add($"{name}, damage {k} at {at}: {Cause(e)}"); }
                }
                string? after = JpegOutcomesDiffer(await JpegOutcome(one, good), await JpegOutcome(many, good));
                if (after != null) failures.Add($"{name}, the good file afterwards: {after}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {shown + refused} damaged JPEG files, {refused} refused; many threads: {many.ParallelFacts}; {failures.Count} failures");
            True(shown > 4 && refused > 4 && many.ParallelFacts.Irregular > 4, $"{shown} shown, {refused} refused, {many.ParallelFacts.Irregular} left to one thread");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The time a file on the accelerator takes to pixels on the accelerator, with one thread a scan and with many: what JpegDecoderGpu.ParallelFromBytes should be, and what the way is worth.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task JpegDecoderGpu_ManyThreads_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var png = new PngDecoderGpu(acc);
            using var enc = new JpegEncoderGpu(acc);
            using var one = new JpegDecoderGpu(acc) { ParallelFromBytes = int.MaxValue };
            using var many = new JpegDecoderGpu(acc) { ParallelFromBytes = 1 };
            var photo = await png.DecodeAsync(ReadEmbedded(PngPhotoPrefix + "sdturbo_apple_512_rgb.png"));
            foreach (var (w, h) in new[] { (96, 64), (160, 120), (256, 192), (512, 384), (1024, 768), (2048, 1536), (4096, 3072) })
            {
                byte[] rgba = JpegMirroredPhoto(photo.Pixels, w, h);
                foreach (bool progressive in new[] { false, true })
                {
                    byte[] file = await enc.EncodeAsync(rgba, w, h, new JpegEncodeOptions { Quality = 85, Progressive = progressive });
                    using var input = DeviceVerify.Upload(acc, file);
                    using var output = acc.Allocate1D<byte>(w * h * 4);
                    async Task<double> Best(JpegDecoderGpu decoder)
                    {
                        double best = double.MaxValue;
                        for (int run = 0; run < 5; run++)
                        {
                            var watch = Stopwatch.StartNew();
                            await decoder.DecodeAsync(input.View, file.Length, output.View);
                            if (run > 0) best = Math.Min(best, watch.Elapsed.TotalMilliseconds);
                        }
                        return best;
                    }
                    many.ParallelFacts = default;
                    double serial = await Best(one), parallel = await Best(many);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: JPEG {w}x{h}{(progressive ? " progressive" : "")}, {file.Length} B: one thread {serial:F1} ms, many {parallel:F1} ms ({serial / parallel:F1} times), {many.ParallelFacts.Scans / 5} scans in {many.ParallelFacts.Rounds / 5} rounds");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    /// <summary>
    /// Every Huffman coded file libjpeg-turbo and Pillow made for the encoder's tests, coded by many threads, however small it is: with one block a thread and with the usual number.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task JpegEncoderGpu_ManyThreads_EveryCase_ByteIdenticalToLibjpegTurbo()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var usual = new JpegEncoderGpu(acc) { ParallelFromBlocks = 1 };
            using var small = new JpegEncoderGpu(acc) { ParallelFromBlocks = 1, ParallelChunkBlocks = 1 };
            var failures = new List<string>();
            int files = 0;
            async Task Check(string name, byte[] input, int w, int h, JpegEncodeOptions options, Func<byte[], string?> compare)
            {
                files++;
                foreach (var enc in new[] { usual, small })
                    try
                    {
                        int before = enc.ParallelFacts.Scans;
                        string? differs = compare(await enc.EncodeAsync(input, w, h, options));
                        if (differs != null) failures.Add($"{name}, {enc.ParallelChunkBlocks ?? 16} blocks a thread: {differs}");
                        if (enc.ParallelFacts.Scans == before) failures.Add($"{name}: no scan by many threads");
                    }
                    catch (Exception e) { failures.Add($"{name}, {enc.ParallelChunkBlocks ?? 16} blocks a thread: {Cause(e)}"); }
            }
            foreach (string name in JpegEncodeFixtureNames())
            {
                var (source, w, h, options) = ParseJpegEncodeFixture(name);
                byte[] expected = ReadEmbedded(JpegFixturePrefix + name + ".jpg");
                await Check(name, ReadEmbedded(JpegFixturePrefix + "encsrc_" + source + ".rgba8"), w, h, options, file => CompareBytes(expected, file));
            }
            foreach (var k in JpegEncoderCases())
            {
                var (input, options) = JpegEncoderInput(k);
                // Lossless files, by the option or by their scans' predictors, have many threads of their own.
                if (options.Arithmetic || options.Lossless || options.Scans?.Any(s => s.SpectralStart > s.SpectralEnd) == true) continue;
                await Check(k.Name, input, k.Width, k.Height, options, file => k.Expected == "file"
                    ? CompareBytes(ReadEmbedded(JpegEncPrefix + k.Name + ".jpg"), file)
                    : $"{file.Length} {Sha256Hex(file)}" == k.Expected ? null : $"{file.Length} {Sha256Hex(file)}, expected {k.Expected}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files} JPEG files coded by many threads: {usual.ParallelFacts.Scans} scans, {failures.Count} failures");
            True(files > 140 && usual.ParallelFacts.LongRuns == 0 && small.ParallelFacts.LongRuns == 0, $"{files} files, {usual.ParallelFacts}, {small.ParallelFacts}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Larger pictures as every caller gets them, against one thread a restart segment: among them runs of blocks with nothing to code that are longer than one code can say,
    /// and a pattern whose blocks have correction bits and nothing new, where a run ends because of their number, or is too long for many threads.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task JpegEncoderGpu_ManyThreads_LargerPictures_AsOneThread()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var one = new JpegEncoderGpu(acc) { ParallelFromBlocks = int.MaxValue };
            using var many = new JpegEncoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            JpegScan[] scans =
            [
                new([0, 1, 2], 0, 0, 0, 3), new([0], 1, 9, 0, 2), new([2], 1, 63, 0, 3), new([1], 1, 63, 0, 3), new([0], 10, 63, 0, 2), new([0], 1, 63, 2, 1), new([0, 1, 2], 0, 0, 3, 2),
                new([0, 1, 2], 0, 0, 2, 1), new([2], 1, 63, 3, 2), new([1], 1, 63, 3, 2), new([2], 1, 63, 2, 1), new([1], 1, 63, 2, 1), new([0, 1, 2], 0, 0, 1, 0), new([2], 1, 63, 1, 0),
                new([1], 1, 63, 1, 0), new([0], 1, 63, 1, 0),
            ];
            foreach (var (name, picture, w, h, longRuns, o) in new (string, string, int, int, bool, JpegEncodeOptions)[]
            {
                ("4:2:0", "photo", 1280, 720, false, new() { Quality = 85 }),
                ("4:4:4 with its own tables", "photo", 801, 603, false, new() { Quality = 92, Subsampling = JpegSubsampling.Yuv444, OptimizeHuffman = true }),
                ("noise 4:2:2", "noise", 640, 360, false, new() { Quality = 100, Subsampling = JpegSubsampling.Yuv422 }),
                ("areas", "flat", 1024, 768, false, new() { Quality = 75, OptimizeHuffman = true }),
                ("one colour", "even", 2048, 1024, false, new() { Quality = 85 }),
                ("grey", "dither", 700, 500, false, new() { Quality = 60, Subsampling = JpegSubsampling.Gray }),
                ("progressive", "photo", 1000, 700, false, new() { Quality = 85, Progressive = true }),
                ("progressive noise 4:4:4", "noise", 400, 300, false, new() { Quality = 90, Progressive = true, Subsampling = JpegSubsampling.Yuv444 }),
                ("progressive areas", "flat", 1600, 1000, false, new() { Quality = 85, Progressive = true }),
                ("progressive, one colour with a corner", "corner", 1600, 1480, false, new() { Quality = 85, Progressive = true }),
                ("a pattern", "pattern", 512, 360, false, new() { Quality = 90, Progressive = true }),
                ("a pattern that is too large", "pattern", 800, 640, true, new() { Quality = 90, Progressive = true }),
                ("sixteen scans", "photo", 640, 480, false, new() { Quality = 88, Scans = scans }),
                ("sixteen scans of areas", "flat", 1000, 800, false, new() { Quality = 88, Scans = scans }),
                ("12 bits", "photo", 640, 480, false, new() { Quality = 90, Precision = 12 }),
                ("12 bits, progressive", "photo", 640, 480, false, new() { Quality = 95, Precision = 12, Progressive = true }),
                ("RGB", "photo", 500, 400, false, new() { Quality = 85, Colors = JpegFileColors.Rgb }),
                ("restart markers", "photo", 1280, 720, false, new() { Quality = 90, RestartInterval = 1000 }),
                ("progressive with restart markers", "flat", 1280, 720, false, new() { Quality = 90, Progressive = true, RestartInterval = 777 }),
            })
                try
                {
                    byte[] input = picture is "pattern" or "corner" ? JpegPlainPicture(picture, w, h) : JpegParallelInput(picture, w, h);
                    var before = many.ParallelFacts;
                    byte[] want = await one.EncodeAsync(input, w, h, o), file = await many.EncodeAsync(input, w, h, o);
                    var (coded, left) = (many.ParallelFacts.Scans - before.Scans, many.ParallelFacts.LongRuns - before.LongRuns);
                    if (CompareBytes(want, file) is { } differs) failures.Add($"{name}: {differs}");
                    if (coded == 0) failures.Add($"{name}: no scan by many threads");
                    if (longRuns != left > 0) failures.Add($"{name}: {left} scans left to one thread");
                    report.Add($"{name} {w}x{h}: {file.Length} B, {coded} scans{(left > 0 ? $", {left} left to one thread" : "")}");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            Equal(0, one.ParallelFacts.Scans, "scans by many threads in the encoder without");
            Console.WriteLine($"[report] {acc.AcceleratorType}: JPEG files coded by many threads: {string.Join("; ", report)}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>"pattern": the same block again and again. "corner": one colour, and something else near the top and in the last corner.</summary>
    private static byte[] JpegPlainPicture(string kind, int w, int h)
    {
        var p = new byte[w * h * 4];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                double v = kind == "pattern"
                    ? 128 + 60 * Math.Cos((2 * x + 1) * 3 * Math.PI / 16) * Math.Cos((2 * y + 1) * 2 * Math.PI / 16) + 40 * Math.Cos((2 * x + 1) * Math.PI / 16)
                    : (x is >= 100 and < 200 && y is >= 8 and < 60) || (x >= w - 10 && y >= h - 10) ? (x * 37 + y * 59) % 256 : 180;
                int i = 4 * (y * w + x);
                p[i] = p[i + 1] = p[i + 2] = (byte)Math.Clamp((int)Math.Floor(v), 0, 255);
                p[i + 3] = 255;
            }
        return p;
    }

    /// <summary>The time a picture on the accelerator takes to a file on the accelerator, coded by one thread and by many: what JpegEncoderGpu.ParallelFromBlocks should be, and what the way is worth.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task JpegEncoderGpu_ManyThreads_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var png = new PngDecoderGpu(acc);
            using var one = new JpegEncoderGpu(acc) { ParallelFromBlocks = int.MaxValue };
            using var many = new JpegEncoderGpu(acc) { ParallelFromBlocks = 1 };
            var photo = await png.DecodeAsync(ReadEmbedded(PngPhotoPrefix + "sdturbo_apple_512_rgb.png"));
            foreach (var (w, h) in new[] { (96, 64), (160, 120), (256, 192), (512, 384), (1024, 768), (2048, 1536), (4096, 3072) })
            {
                byte[] rgba = JpegMirroredPhoto(photo.Pixels, w, h);
                using var input = DeviceVerify.Upload(acc, rgba);
                foreach (var (name, options) in new (string, JpegEncodeOptions)[]
                    { ("the usual tables", new() { Quality = 85 }), ("its own tables", new() { Quality = 85, OptimizeHuffman = true }), ("progressive", new() { Quality = 85, Progressive = true }) })
                {
                    using var output = acc.Allocate1D<byte>(JpegEncoderGpu.GetMaxEncodedSize(w, h, options));
                    int length = 0;
                    async Task<double> Best(JpegEncoderGpu encoder)
                    {
                        double best = double.MaxValue;
                        for (int run = 0; run < 5; run++)
                        {
                            var watch = Stopwatch.StartNew();
                            length = await encoder.EncodeAsync(input.View, w, h, output.View, options);
                            if (run > 0) best = Math.Min(best, watch.Elapsed.TotalMilliseconds);
                        }
                        return best;
                    }
                    double serial = await Best(one), parallel = await Best(many);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: JPEG {w}x{h}, {name}, {length} B: one thread {serial:F1} ms, many {parallel:F1} ms");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The photo of 512x512 pixels, mirrored side by side.</summary>
    private static byte[] JpegMirroredPhoto(byte[] photo, int w, int h)
    {
        var rgba = new byte[w * h * 4];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int px = (x / 512 & 1) == 0 ? x % 512 : 511 - x % 512, py = (y / 512 & 1) == 0 ? y % 512 : 511 - y % 512;
                photo.AsSpan((py * 512 + px) * 4, 4).CopyTo(rgba.AsSpan((y * w + x) * 4));
            }
        return rgba;
    }
}

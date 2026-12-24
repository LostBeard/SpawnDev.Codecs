// Tests for the settings of WebPLossyEncoderGpu beyond quality and method: the file must be libwebp's, byte for byte.
//
// Fixtures (TestData/WebPLossyOptions; truth = libwebp 1.6.0 itself, never our code):
//   manifest.tsv  scripts/images/make_webp_lossy_option_fixtures.py: 1500 encodes of the planes in WebPLossyEnc, every setting alone at
//                 its edges and with the methods it depends on, then random combinations. Length and SHA-256 of the file.
//   pictures.tsv  scripts/images/make_webp_import_fixtures.py: RGBA pictures with the presets, noise and the sharp conversion.
//                 Length and SHA-256 of the VP8 chunk (the ALPH chunk of a transparent picture is ours).
//   import.tsv    the same script: SHA-256 of the planes the two other colour conversions make.
//
// What can fail: the statistics that go on from pass to pass, the search's next quality, the sample the statistics passes look at,
// the final probabilities, the order of the rows in the partitions and their size table, the filter's profile, sharpness and searched
// strengths, the segments' smoothing, the quantizer curve, the noise's order, the sharp conversion's order of the rows.

using System.Security.Cryptography;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Images.WebP.Lossy;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string WebPLossyOptionsPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.WebPLossyOptions.";

    private static List<string[]> WebPLossyOptionRows(string file) =>
        System.Text.Encoding.UTF8.GetString(ReadEmbedded(WebPLossyOptionsPrefix + file)).Split('\n')
            .Select(r => r.TrimEnd('\r')).Where(r => r.Length > 0).Select(r => r.Split('\t')).ToList();

    /// <summary>Settings as libwebp names them ("method=3;target_PSNR=35.0") on top of <paramref name="o"/>.</summary>
    private static WebPLossyEncodeOptions LibwebpSettings(string text, WebPLossyEncodeOptions o)
    {
        foreach (var setting in text.Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            int at = setting.IndexOf('=');
            string name = setting[..at];
            float v = float.Parse(setting[(at + 1)..], System.Globalization.CultureInfo.InvariantCulture);
            int n = (int)v;
            o = name switch
            {
                "quality" => o with { Quality = v },
                "method" => o with { Method = n },
                "segments" => o with { Segments = n },
                "sns_strength" => o with { SnsStrength = n },
                "filter_strength" => o with { FilterStrength = n },
                "filter_sharpness" => o with { FilterSharpness = n },
                "filter_type" => o with { StrongFilter = n != 0 },
                "autofilter" => o with { AutoFilter = n != 0 },
                "pass" => o with { Passes = n },
                "target_size" => o with { TargetSize = n },
                "target_PSNR" => o with { TargetPsnr = v },
                "qmin" => o with { MinQuality = n },
                "qmax" => o with { MaxQuality = n },
                "partitions" => o with { Partitions = 1 << n },
                "partition_limit" => o with { PartitionLimit = n },
                "preprocessing" => o with { SmoothSegments = (n & 1) != 0, Dithering = (n & 2) != 0 },
                "use_sharp_yuv" => o with { SharpYuv = n != 0 },
                "emulate_jpeg_size" => o with { EmulateJpegSize = n != 0 },
                "low_memory" => o with { LowMemory = n != 0 },
                "exact" => o with { Exact = n != 0 },
                _ => throw new Exception($"unknown setting {name}"),
            };
        }
        return o;
    }

    private static string Sha256Text(ReadOnlySpan<byte> data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();

    /// <summary>The exception <paramref name="action"/> must end with.</summary>
    private static async Task<T> CaughtAsync<T>(Func<Task> action) where T : Exception
    {
        try { await action(); }
        catch (T ex) { return ex; }
        throw new Exception($"no {typeof(T).Name}");
    }

    private async Task WebPLossyOptionsAsync(int part, int parts)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new WebPLossyEncoderGpu(acc);
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            var planes = new Dictionary<string, byte[]>();
            var failures = new List<string>();
            var rows = WebPLossyOptionRows("manifest.tsv");
            int count = 0;
            for (int k = part; k < rows.Count; k += parts)
            {
                var c = rows[k];
                string source = c[0], settings = c[3];
                count++;
                try
                {
                    if (!planes.TryGetValue(source, out var yuv)) planes[source] = yuv = Gunzip(ReadEmbedded(WebPLossyEncPrefix + source + ".yuv.gz"));
                    var got = await enc.EncodeYuvAsync(yuv, int.Parse(c[1]), int.Parse(c[2]), LibwebpSettings(settings, new WebPLossyEncodeOptions()));
                    if (got.Length == int.Parse(c[4]) && Sha256Text(got) == c[5]) continue;
                    if (!string.IsNullOrEmpty(dump)) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, $"{k:0000}.webp"), got);
                    failures.Add($"{k} {source} {settings}: {got.Length} bytes, libwebp {c[4]}");
                }
                catch (Exception ex)
                {
                    failures.Add($"{k} {source} {settings}: {ex.GetType().Name}: {ex.Message}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {count - failures.Count} of {count} files are libwebp's");
            True(count >= rows.Count / parts, $"only {count} cases");
            True(failures.Count == 0, $"{failures.Count} of {count} differ from libwebp:\n" + string.Join("\n", failures.Take(60)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_EverySetting_ByteIdenticalWithLibwebp_1of5() => WebPLossyOptionsAsync(0, 5);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_EverySetting_ByteIdenticalWithLibwebp_2of5() => WebPLossyOptionsAsync(1, 5);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_EverySetting_ByteIdenticalWithLibwebp_3of5() => WebPLossyOptionsAsync(2, 5);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_EverySetting_ByteIdenticalWithLibwebp_4of5() => WebPLossyOptionsAsync(3, 5);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_EverySetting_ByteIdenticalWithLibwebp_5of5() => WebPLossyOptionsAsync(4, 5);

    /// <summary>A picture of make_webp_import_fixtures.py: stored (WebPRgbToYuv), or one of the two formulas.</summary>
    private static byte[] WebPImportPicture(string name, int w, int h)
    {
        if (name.StartsWith("procedural")) return ProceduralRgba(w, h);
        if (!name.StartsWith("stripes")) return Gunzip(ReadEmbedded(WebPRgbToYuvPrefix + name + ".rgba.gz"));
        var p = new byte[w * h * 4];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                byte on = (byte)(((x / 3 + y / 2) & 1) * 255);
                int i = (y * w + x) * 4;
                p[i] = on; p[i + 1] = (byte)(255 - on); p[i + 2] = on; p[i + 3] = 255;
            }
        return p;
    }

    private async Task WebPLossyPicturesAsync(int part, int parts)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new WebPLossyEncoderGpu(acc);
            var pictures = new Dictionary<string, byte[]>();
            var failures = new List<string>();
            var rows = WebPLossyOptionRows("pictures.tsv");
            int count = 0;
            for (int k = part; k < rows.Count; k += parts)
            {
                var c = rows[k];
                string name = c[0], what = $"{k} {c[0]} {c[3]} {c[4]}";
                int w = int.Parse(c[1]), h = int.Parse(c[2]);
                count++;
                try
                {
                    if (!pictures.TryGetValue(name, out var rgba)) pictures[name] = rgba = WebPImportPicture(name, w, h);
                    var preset = WebPLossyEncodeOptions.ForPreset(Enum.Parse<WebPPreset>(c[3], ignoreCase: true));
                    // libwebp's alpha filter choice: this test is about the VP8 chunk, not about the smallest ALPH
                    var options = LibwebpSettings(c[4], preset) with { Alpha = new WebPAlphaEncodeOptions { Filter = WebPAlphaFilter.Fast, FilterEffort = 4 } };
                    var file = await enc.EncodeAsync(rgba, w, h, options);
                    var chunks = WebPChunks(file, out var error);
                    if (error != null) { failures.Add($"{what}: {error}"); continue; }
                    var (_, at, size) = chunks.Single(x => x.Tag == "VP8 ");
                    if (size == int.Parse(c[5]) && Sha256Text(file.AsSpan(at, size)) == c[6]) continue;
                    failures.Add($"{what}: {size} bytes, libwebp {c[5]}");
                }
                catch (Exception ex)
                {
                    failures.Add($"{what}: {ex.GetType().Name}: {ex.Message}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {count - failures.Count} of {count} VP8 chunks are libwebp's");
            True(count >= rows.Count / parts, $"only {count} cases");
            True(failures.Count == 0, $"{failures.Count} of {count} differ from libwebp:\n" + string.Join("\n", failures.Take(60)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_PresetsNoiseAndSharp_ByteIdenticalWithLibwebp_1of4() => WebPLossyPicturesAsync(0, 4);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_PresetsNoiseAndSharp_ByteIdenticalWithLibwebp_2of4() => WebPLossyPicturesAsync(1, 4);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_PresetsNoiseAndSharp_ByteIdenticalWithLibwebp_3of4() => WebPLossyPicturesAsync(2, 4);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task WebPLossyEncoderGpu_PresetsNoiseAndSharp_ByteIdenticalWithLibwebp_4of4() => WebPLossyPicturesAsync(3, 4);

    /// <summary>The planes of the sharp conversion and of the one with noise, 1x1 to 1920x1080 (more numbers than one band makes).</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task WebPRgbaToYuvGpu_SharpAndWithNoise_MatchLibwebp()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var conv = new WebPRgbaToYuvGpu(acc);
            var failures = new List<string>();
            var rows = WebPLossyOptionRows("import.tsv");
            byte[] rgba = Array.Empty<byte>();
            string last = "";
            foreach (var c in rows)
            {
                int w = int.Parse(c[1]), h = int.Parse(c[2]);
                bool sharp = c[3] == "sharp";
                if (c[0] != last) (rgba, last) = (WebPImportPicture(c[0], w, h), c[0]);
                long n = (long)w * h, half = WebPRgbaToYuvGpu.ChromaPlaneSize(w, h);
                using var input = acc.Allocate1D<byte>(rgba.Length);
                DeviceTransfer.Upload(input.View, rgba);
                using var y = acc.Allocate1D<byte>(n + 7);
                using var u = acc.Allocate1D<byte>(half + 7);
                using var v = acc.Allocate1D<byte>(half + 7);
                using var a = acc.Allocate1D<byte>(n + 7);
                foreach (var b in new[] { y, u, v, a }) DeviceTransfer.Upload(b.View, Poison((int)b.Length));
                await conv.ConvertAsync(input.View, w, h, y.View, u.View, v.View, a.View, cleanupTransparent: false,
                    dithering: sharp ? 0f : float.Parse(c[3], System.Globalization.CultureInfo.InvariantCulture), sharp: sharp);
                await acc.SynchronizeAsync();
                var all = new byte[2 * n + 2 * half];
                long at = 0;
                foreach (var (plane, length) in new[] { (y, n), (u, half), (v, half), (a, n) })
                {
                    var got = await DeviceTransfer.DownloadAsync(plane.View, plane.Length);
                    Buffer.BlockCopy(got, 0, all, (int)at, (int)length);
                    at += length;
                    for (long i = length; i < got.Length; i++)
                        if (got[i] != 0xAB) { failures.Add($"{c[0]} {c[3]}: wrote past the end of a plane"); break; }
                }
                if (Sha256Text(all) != c[4]) failures.Add($"{c[0]} {c[3]}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {rows.Count - failures.Count} of {rows.Count} conversions are libwebp's");
            True(rows.Count >= 300, $"only {rows.Count} conversions");
            True(failures.Count == 0, $"{failures.Count} of {rows.Count} differ from libwebp:\n" + string.Join("\n", failures.Take(60)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// 90,000 macroblocks of noise, whose 4x4 modes need more than the 512 KB partition 0 can have: the token loop starts over with
    /// fewer bits for them, as libwebp does; where libwebp gives up, so does the encoder. Expected values: make_webp_partition0_fixtures.py.
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task WebPLossyEncoderGpu_HugeNoisyPicture_KeepsTheModesBelow512KB()
    {
        RequireBenchmarks();   // a 23 megapixel picture, more than five passes over it
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 4800, h = 4800;
            var planes = new byte[w * h + w * h / 2];
            planes.AsSpan(w * h).Fill(128);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    uint v = unchecked((uint)x * 374761393u + (uint)y * 668265263u);
                    v = unchecked((v ^ (v >> 13)) * 1274126177u);
                    v ^= v >> 16;
                    planes[y * w + x] = (byte)((v & 255) * 40 / 256 + 60);
                }
            Equal("159a7ce80421ab5891c818d61770402f86f830a69260b6edc263a604f80f4b9a", Sha256Text(planes));
            using var enc = new WebPLossyEncoderGpu(acc);
            foreach (var (settings, length, hash) in new[]
            {
                ("quality=95.0;method=3", 11066444, "ab2f9902d8dfc88b558a45c6aaa4aba99616f099853072a8cb58ca36712470dd"),   // modes 416071 bytes
                ("quality=95.0;method=4;target_size=9000000;pass=3", 8611922, "b79f33556f93c055ef04d3981977f66d6e9b1b12ea19a31d42d0bc257687b8d2"),
            })
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                var file = await enc.EncodeYuvAsync(planes, w, h, LibwebpSettings(settings, new WebPLossyEncodeOptions()));
                Console.WriteLine($"[report] {acc.AcceleratorType}: {settings}: {file.Length} bytes in {clock.Elapsed.TotalSeconds:F1} s");
                Equal(length, file.Length);
                Equal(hash, Sha256Text(file));
            }
            foreach (var settings in new[] { "quality=95.0;method=3;low_memory=1;partitions=1", "quality=95.0;method=1" })
            {
                var ex = await CaughtAsync<InvalidOperationException>(() => enc.EncodeYuvAsync(planes, w, h, LibwebpSettings(settings, new WebPLossyEncodeOptions())));
                True(ex.Message.Contains("Partition0TooBig"), ex.Message);
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What WebPValidateConfig refuses, and that a refused call leaves the encoder working.</summary>
    [TestMethod(Category = "NotOnWebGL")]
    public async Task WebPLossyEncoderGpu_SettingsOutOfRange_AreRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new WebPLossyEncoderGpu(acc);
            var rgba = new byte[16 * 16 * 4];
            var o = new WebPLossyEncodeOptions();
            foreach (var (name, wrong) in new (string, WebPLossyEncodeOptions)[]
            {
                (nameof(o.Quality), o with { Quality = -1 }), (nameof(o.Quality), o with { Quality = 100.5f }), (nameof(o.Quality), o with { Quality = float.NaN }),
                (nameof(o.Segments), o with { Segments = 0 }), (nameof(o.Segments), o with { Segments = 5 }),
                (nameof(o.SnsStrength), o with { SnsStrength = 101 }), (nameof(o.SnsStrength), o with { SnsStrength = -1 }),
                (nameof(o.FilterStrength), o with { FilterStrength = 101 }), (nameof(o.FilterSharpness), o with { FilterSharpness = 8 }),
                (nameof(o.Passes), o with { Passes = 0 }), (nameof(o.Passes), o with { Passes = 11 }),
                (nameof(o.TargetSize), o with { TargetSize = -1 }), (nameof(o.TargetPsnr), o with { TargetPsnr = -1 }), (nameof(o.TargetPsnr), o with { TargetPsnr = float.NaN }),
                (nameof(o.MinQuality), o with { MinQuality = -1 }), (nameof(o.MaxQuality), o with { MaxQuality = 101 }), (nameof(o.MaxQuality), o with { MinQuality = 60, MaxQuality = 50 }),
                (nameof(o.Partitions), o with { Partitions = 0 }), (nameof(o.Partitions), o with { Partitions = 3 }), (nameof(o.Partitions), o with { Partitions = 16 }),
                (nameof(o.PartitionLimit), o with { PartitionLimit = 101 }),
            })
            {
                var ex = await CaughtAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 16, 16, wrong));
                Equal(name, ex.ParamName);
            }
            True((await enc.EncodeAsync(rgba, 16, 16, o)).Length > 20, "the encoder works after refused settings");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

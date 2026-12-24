// Tests for the layouts, the compression and the metadata of BmpEncoderGpu.
//
// TestData/BmpEnc (scripts/images/make_bmp_encoder_fixtures.py) has the files that a writer of its own makes of the same pictures. Pillow and ffmpeg have read every one of
// them and found the right samples, and the RLE codes are as short as a search that leaves nothing out finds. The encoder must write the same bytes.

using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Bmp;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string BmpEncPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.BmpEnc.";

    private sealed record BmpEncodeCase(string Name, string Picture, int Width, int Height, BmpEncodeOptions Options);

    private static List<BmpEncodeCase> BmpEncodeCases()
    {
        using var doc = JsonDocument.Parse(ReadEmbedded(BmpEncPrefix + "cases.json"));
        byte[] profile = ReadEmbedded(BmpEncPrefix + "profile.icc");
        var cases = new List<BmpEncodeCase>();
        foreach (var e in doc.RootElement.EnumerateArray())
        {
            bool Is(string name) => e.TryGetProperty(name, out var v) && v.GetBoolean();
            cases.Add(new BmpEncodeCase(e.GetProperty("Name").GetString()!, e.GetProperty("Picture").GetString()!, e.GetProperty("Width").GetInt32(), e.GetProperty("Height").GetInt32(),
                new BmpEncodeOptions
                {
                    Format = e.TryGetProperty("Format", out var f) ? Enum.Parse<BmpEncodeFormat>(f.GetString()!) : BmpEncodeFormat.Bgra32,
                    Compressed = Is("Compressed"),
                    TopDown = Is("TopDown"),
                    DotsPerInch = e.TryGetProperty("DotsPerInch", out var d) ? d.GetDouble() : 72,
                    IccProfile = Is("IccProfile") ? profile : null,
                }));
        }
        return cases;
    }

    /// <summary>What a decoder shows of a sample that was stored with so many bits: the nearest level, its bits repeated.</summary>
    private static byte ThroughBits(byte v, int bits)
    {
        if (bits == 0) return 255;
        int level = (v * ((1 << bits) - 1) + 127) / 255, all = 0;
        for (int at = 8 - bits; at > -bits; at -= bits) all |= at >= 0 ? level << at : level >> -at;
        return (byte)all;
    }

    private static byte[] ThroughFormat(byte[] rgba, BmpEncodeFormat format)
    {
        var (colour, green, alpha) = format switch
        {
            BmpEncodeFormat.Bgra32 => (8, 8, 8),
            BmpEncodeFormat.Rgb565 => (5, 6, 0),
            BmpEncodeFormat.Rgb555 => (5, 5, 0),
            BmpEncodeFormat.Argb1555 => (5, 5, 1),
            BmpEncodeFormat.Argb4444 => (4, 4, 4),
            _ => (8, 8, 0),
        };
        var seen = new byte[rgba.Length];
        for (int i = 0; i < rgba.Length; i++) seen[i] = ThroughBits(rgba[i], (i & 3) == 3 ? alpha : (i & 3) == 1 ? green : colour);
        return seen;
    }

    [TestMethod(Category = "NotOnWebGL")]
    public async Task BmpEncoderGpu_EveryFormat_WritesTheReferencesFiles()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new BmpEncoderGpu(acc);
            using var dec = new BmpDecoderGpu(acc);
            var failures = new List<string>();
            var cases = BmpEncodeCases();
            foreach (var c in cases)
            {
                try
                {
                    byte[] rgba = ReadEmbedded($"{BmpEncPrefix}{c.Picture}.rgba8"), want = ReadEmbedded($"{BmpEncPrefix}{c.Name}.bmp");
                    byte[] file = await enc.EncodeAsync(rgba, c.Width, c.Height, c.Options);
                    int first = 0;
                    while (first < Math.Min(file.Length, want.Length) && file[first] == want[first]) first++;
                    if (file.Length != want.Length || first < want.Length) failures.Add($"{c.Name}: {file.Length} bytes, want {want.Length}; the first difference is at {first}");
                    if (file.Length > BmpEncoderGpu.GetMaxEncodedSize(c.Width, c.Height, c.Options)) failures.Add($"{c.Name}: longer than GetMaxEncodedSize");
                    if (ComparePixels(ThroughFormat(rgba, c.Options.Format), (await dec.DecodeAsync(file)).Pixels, 4, c.Width) is { } diff) failures.Add($"{c.Name}: our decoder: {diff}");
                }
                catch (Exception e) { failures.Add($"{c.Name}: {Cause(e)}"); }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases.Count} BMP files; {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The fewest bytes that a row of colour numbers takes in RLE, end code included: every run and every literal from every pixel.</summary>
    private static int ShortestRle(ReadOnlySpan<byte> row, bool four)
    {
        int word = four ? 4 : 2, turn = four ? 2 : 1, sum = 2;
        var best = new int[256];
        for (int from = 0; from < row.Length; from += 255)
        {
            int n = Math.Min(255, row.Length - from);
            System.Array.Fill(best, int.MaxValue);
            best[0] = 0;
            for (int i = 0; i < n; i++)
            {
                for (int j = i; j < n && (j - i < turn || row[from + j] == row[from + j - turn]); j++) best[j + 1] = Math.Min(best[j + 1], best[i] + 2);
                for (int m = 3; m <= n - i; m++) best[i + m] = Math.Min(best[i + m], best[i] + 2 + 2 * ((m + word - 1) / word));
            }
            sum += best[n];
        }
        return sum;
    }

    /// <summary>Many chunks (their places are summed in two steps), codes of every kind, the longest file there can be, and reduced pictures.</summary>
    [TestMethod(Category = "NotOnWebGL")]
    public async Task BmpEncoderGpu_Rle_IsAsShortAsItGets()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new BmpEncoderGpu(acc);
            using var dec = new BmpDecoderGpu(acc);
            var failures = new List<string>();
            var rng = new Random(0x524C45);
            foreach (var (w, h, count, noise) in new[] { (600, 130, 16, 0.02), (600, 130, 200, 0.02), (256, 40, 16, 0.3), (511, 9, 250, 0.3), (1, 700, 3, 1.0), (255, 20, 16, 1.0), (3, 5, 2, 0.5) })
                foreach (var format in new[] { BmpEncodeFormat.Indexed4, BmpEncodeFormat.Indexed8 })
                {
                    if (format == BmpEncodeFormat.Indexed4 && count > 16) continue;
                    string what = $"{w}x{h}, {count} colours, {format}";
                    // a colour goes on, or takes turns with another, until noise breaks in; the numbers ascend as the palette will
                    var at = new byte[w * h];
                    for (int i = 0; i < at.Length; i++)
                        at[i] = i < count ? (byte)i : rng.NextDouble() < noise ? (byte)rng.Next(count) : at[i - (i / 97 % 2 + 1)];
                    var rgba = new byte[w * h * 4];
                    for (int i = 0; i < at.Length; i++) (rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]) = (at[i], (byte)(at[i] * 77), (byte)(255 - at[i]), 255);
                    var options = new BmpEncodeOptions { Format = format, Compressed = true };
                    try
                    {
                        byte[] file = await enc.EncodeAsync(rgba, w, h, options);
                        int want = 54 + 4 * count;
                        for (int y = 0; y < h; y++) want += ShortestRle(at.AsSpan(y * w, w), format == BmpEncodeFormat.Indexed4);
                        if (file.Length != want) failures.Add($"{what}: {file.Length} bytes, {want} are enough");
                        if (Le32At(file, 2) != file.Length || Le32At(file, 34) != file.Length - 54 - 4 * count) failures.Add($"{what}: the header has other sizes");
                        if (file.Length > BmpEncoderGpu.GetMaxEncodedSize(w, h, options)) failures.Add($"{what}: longer than GetMaxEncodedSize");
                        if (ComparePixels(rgba, (await dec.DecodeAsync(file)).Pixels, 4, w) is { } diff) failures.Add($"{what}: {diff}");
                    }
                    catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
                }

            // a reduced picture is the same with and without compression, and has no more colours than its format can number
            var many = MakeRgba(300, 40, 0x4D31);
            foreach (var (format, most, room) in new[] { (BmpEncodeFormat.Indexed4, 256, 16), (BmpEncodeFormat.Indexed4, 7, 7), (BmpEncodeFormat.Indexed8, 60, 60), (BmpEncodeFormat.Indexed1, 2, 2) })
                try
                {
                    var options = new BmpEncodeOptions { Format = format, MaxColors = most, Dither = PaletteDither.Ordered };
                    var plain = await enc.EncodeAsync(many, 300, 40, options);
                    if (Le32At(plain, 46) > room || Le32At(plain, 46) < 2) failures.Add($"{format}, at most {most}: {Le32At(plain, 46)} colours");
                    if (format == BmpEncodeFormat.Indexed1) continue;
                    var coded = await enc.EncodeAsync(many, 300, 40, options with { Compressed = true });
                    if (ComparePixels((await dec.DecodeAsync(plain)).Pixels, (await dec.DecodeAsync(coded)).Pixels, 4, 300) is { } other) failures.Add($"{format}, at most {most}: {other}");
                }
                catch (Exception e) { failures.Add($"{format}, at most {most}: {Cause(e)}"); }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "NotOnWebGL")]
    public async Task BmpEncoderGpu_WrongOptions_AreRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new BmpEncoderGpu(acc);
            var failures = new List<string>();
            var rgba = MakeRgba(20, 10, 0x5752, 17);
            foreach (var (what, options) in new (string, BmpEncodeOptions)[]
            {
                ("compressed 24 bits", new() { Format = BmpEncodeFormat.Bgr24, Compressed = true }), ("compressed 1 bit", new() { Format = BmpEncodeFormat.Indexed1, Compressed = true }),
                ("compressed top-down", new() { Format = BmpEncodeFormat.Indexed8, Compressed = true, TopDown = true }), ("an unknown format", new() { Format = (BmpEncodeFormat)10 }),
                ("a negative density", new() { DotsPerInch = -1 }), ("no density", new() { DotsPerInch = double.NaN }),
            })
                try { await enc.EncodeAsync(rgba, 20, 10, options); failures.Add($"{what} was not refused"); }
                catch (ArgumentException) { }
            foreach (var format in new[] { BmpEncodeFormat.Indexed4, BmpEncodeFormat.Indexed1 })
                try { await enc.EncodeAsync(rgba, 20, 10, new BmpEncodeOptions { Format = format }); failures.Add($"17 colours as {format} were not refused"); }
                catch (InvalidOperationException) { }
            if (Le32At(await enc.EncodeAsync(rgba, 20, 10, new BmpEncodeOptions { Format = BmpEncodeFormat.Indexed8, Compressed = true }), 46) != 17) failures.Add("the encoder no longer works");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// Tests for ColorQuantizerGpu and for the encoders that use it with MaxColors: PNG and BMP (GIF: CodecsTestBase.GifEncoderGpuTests.cs, whose files must be equal
// byte for byte).
//
// Oracle: scripts/images/color_quantizer.py, the same algorithm in numpy. Its palettes, dithering strengths and drawn pictures are in TestData/Quant
// (make_quantizer_fixtures.py), and every backend must produce just these.

using System.Diagnostics;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Bmp;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string QuantPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Quant.";

    private sealed record QuantCase(string Name, string[] Pictures, int Width, int Height, int Colours, int Threshold, int[]? Limits, int Strength, int[] Dithers, uint[] Palette)
    {
        public byte[] Picture(int k) => ReadEmbedded(QuantPrefix + Pictures[k] + ".rgba8");

        /// <summary>The first picture in the palette's colours.</summary>
        public byte[] Drawn(int dither)
        {
            byte[] indices = ReadEmbedded(QuantPrefix + Name + ".d" + dither + ".idx8");
            var rgba = new byte[indices.Length * 4];
            for (int i = 0; i < indices.Length; i++)
            {
                uint c = Palette[indices[i]];
                (rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2], rgba[4 * i + 3]) = ((byte)(c >> 16), (byte)(c >> 8), (byte)c, (byte)(c >> 24));
            }
            return rgba;
        }
    }

    private static List<QuantCase> QuantCases()
    {
        using var doc = JsonDocument.Parse(ReadEmbedded(QuantPrefix + "cases.json"));
        int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();
        return doc.RootElement.EnumerateArray().Select(c => new QuantCase(c.GetProperty("name").GetString()!,
            c.GetProperty("pictures").EnumerateArray().Select(p => p.GetString()!).ToArray(), c.GetProperty("width").GetInt32(), c.GetProperty("height").GetInt32(),
            c.GetProperty("colours").GetInt32(), c.GetProperty("threshold").GetInt32(), c.GetProperty("limits").ValueKind == JsonValueKind.Null ? null : Ints(c.GetProperty("limits")),
            c.GetProperty("strength").GetInt32(), Ints(c.GetProperty("dithers")), c.GetProperty("palette").EnumerateArray().Select(v => v.GetUInt32()).ToArray())).ToList();
    }

    /// <summary>8-bit samples as 16-bit ones that round to them, not all in the middle.</summary>
    private static byte[] QuantWide(byte[] rgba)
    {
        var rng = new Random(0x5141);
        var wide = new byte[rgba.Length * 2];
        for (int i = 0; i < rgba.Length; i++)
        {
            int v = Math.Clamp(rgba[i] * 257 + rng.Next(-128, 129), 0, 65535);
            (wide[2 * i], wide[2 * i + 1]) = ((byte)v, (byte)(v >> 8));
        }
        return wide;
    }

    private static int DistinctColours(byte[] rgba)
    {
        var seen = new HashSet<uint>();
        for (int i = 0; i < rgba.Length; i += 4) seen.Add(BitConverter.ToUInt32(rgba, i));
        return seen.Count;
    }

    /// <summary>
    /// Opaque and transparent pictures, 1 to 256 colours, one and several pictures, with and without alpha: the palettes, the strengths of ordered dithering and the pictures
    /// drawn with them are the reference's, from 8-bit and 16-bit input, and from pictures that do not begin where the buffer does.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task ColorQuantizerGpu_PalettesAndPictures_AreTheReferences()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var quantizer = new ColorQuantizerGpu(acc);
            var usual = quantizer.Limits;
            var failures = new List<string>();
            int palettes = 0, drawn = 0;
            foreach (var c in QuantCases())
            {
                quantizer.Limits = c.Limits is { } l ? (l[0], l[1], l[2], l[3]) : usual;
                int pixels = c.Width * c.Height;
                foreach (var (inBpp, first) in new[] { (4, 0), (8, 0), (4, 37) })
                {
                    string what = $"{c.Name}, {inBpp} bytes a pixel, from {first}";
                    var inputs = new List<MemoryBuffer1D<byte, Stride1D.Dense>>();
                    try
                    {
                        for (int k = 0; k < c.Pictures.Length; k++)
                        {
                            var bytes = new byte[(first + pixels) * inBpp];
                            System.Array.Fill(bytes, (byte)0xA7);
                            (inBpp == 8 ? QuantWide(c.Picture(k)) : c.Picture(k)).CopyTo(bytes, first * inBpp);
                            inputs.Add(DeviceVerify.Upload(acc, bytes));
                        }
                        var palette = await quantizer.FindPaletteAsync(inputs.Select(b => (b.View, first)).ToList(), pixels, inBpp, c.Colours, c.Threshold);
                        palettes++;
                        int at = 0;
                        while (at < c.Palette.Length && at < palette.Colours.Length && c.Palette[at] == (uint)palette.Colours[at]) at++;
                        if (palette.Colours.Length != c.Palette.Length || at < c.Palette.Length)
                        {
                            failures.Add($"{what}: {palette.Colours.Length} colours, want {c.Palette.Length}; the first {at} are right");
                            continue;
                        }
                        if (palette.Strength != c.Strength) failures.Add($"{what}: strength {palette.Strength}, want {c.Strength}");
                        foreach (int dither in c.Dithers)
                        {
                            const int before = 3, behind = 5;
                            var marked = new byte[(before + pixels + behind) * 4];
                            System.Array.Fill(marked, (byte)0x5B);
                            using var target = DeviceVerify.Upload(acc, marked);
                            await quantizer.RemapAsync(inputs[0].View, first, c.Width, c.Height, inBpp, target.View, before, (PaletteDither)dither, ignoreAlpha: c.Threshold >= 0);
                            await acc.SynchronizeAsync();
                            byte[] got = await target.View.CopyToHostAsync();
                            drawn++;
                            if (ComparePixels(c.Drawn(dither), got[(before * 4)..^(behind * 4)], 4, c.Width) is { } diff) failures.Add($"{what}, dither {dither}: {diff}");
                            if (got.Take(before * 4).Concat(got.TakeLast(behind * 4)).Any(b => b != 0x5B)) failures.Add($"{what}, dither {dither}: wrote outside of its picture");
                        }
                    }
                    catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
                    finally { foreach (var b in inputs) b.Dispose(); }
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {palettes} palettes and {drawn} pictures as the reference's; {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// PNG files with MaxColors: the reference's picture, a palette of the colours it uses with as few bits as they need; a picture that has no more colours keeps its own.
    /// By a host reader and our decoder. Then BitDepth as the limit, Adam7, 16-bit input, an animation with one palette, and what is refused.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_MaxColors_ReducesToAPalette()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            var failures = new List<string>();
            int files = 0;
            async Task Check(string what, byte[] file, byte[] want, int width)
            {
                files++;
                var png = ReadAnyPngOnHost(file);
                int used = DistinctColours(want), depth = used <= 2 ? 1 : used <= 4 ? 2 : used <= 16 ? 4 : 8;
                if ((png.ColorType, png.Depth, png.Colours) != (3, depth, used)) failures.Add($"{what}: type {png.ColorType}, {png.Depth} bits, {png.Colours} colours; want 3, {depth}, {used}");
                if (ComparePixels(want, RgbaBytes(png.Rgba, PixelFormat.Rgba8), 4, width) is { } a) failures.Add($"{what}: {a}");
                if (ComparePixels(want, (await dec.DecodeAsync(file)).Pixels, 4, width) is { } b) failures.Add($"{what}: our decoder: {b}");
            }

            var cases = QuantCases();
            foreach (var c in cases.Where(c => c.Threshold < 0 && c.Pictures.Length == 1 && c.Limits is null))
            {
                byte[] source = c.Picture(0);
                foreach (int dither in c.Dithers)
                {
                    string what = $"{c.Name}, dither {dither}";
                    try
                    {
                        byte[] want = DistinctColours(source) <= c.Colours ? source : c.Drawn(dither);
                        var options = new PngEncodeOptions { ColorMode = PngColorMode.Palette, MaxColors = c.Colours, Dither = (PaletteDither)dither };
                        await Check(what, await enc.EncodeAsync(source, c.Width, c.Height, options), want, c.Width);
                        if (c.Colours != 16) continue;
                        await Check($"{what}, 4 bits", await enc.EncodeAsync(source, c.Width, c.Height, options with { MaxColors = 256, BitDepth = 4 }), want, c.Width);
                        await Check($"{what}, Adam7", await enc.EncodeAsync(source, c.Width, c.Height, options with { Interlaced = true }), want, c.Width);
                        await Check($"{what}, 16-bit input", await enc.EncodeAsync(QuantWide(source), c.Width, c.Height, options with { InputFormat = PixelFormat.Rgba16 }), want, c.Width);
                    }
                    catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
                }
            }

            // an animation: one palette for its pictures, and each pixel in the nearest of its colours
            var three = cases.Single(c => c.Pictures.Length == 3);
            byte[] pictures = Enumerable.Range(0, 3).SelectMany(three.Picture).ToArray();
            byte[] animation = await enc.EncodeAnimationAsync(pictures, three.Width, three.Height, 3, new PngEncodeOptions { ColorMode = PngColorMode.Palette, MaxColors = three.Colours });
            files++;
            byte[] plte = PngChunksOf(animation).Single(c => c.Type == "PLTE").Data;
            True(plte.Length / 3 <= three.Colours, $"the animation has {plte.Length / 3} colours");
            for (int k = 0; k < 3; k++)
            {
                byte[] shown = (await dec.DecodeFrameAsync(animation, k)).Pixels;
                if (ComparePixels(QuantNearest(three.Picture(k), three.Palette), shown, 4, three.Width) is { } diff) failures.Add($"the animation's picture {k}: {diff}");
                if (k == 0 && ComparePixels(three.Drawn(0), shown, 4, three.Width) is { } d) failures.Add($"the animation's first picture: {d}");
            }

            byte[] photo = cases.Single(c => c.Name == "photo_256").Picture(0);
            int w = three.Width, h = three.Height;
            async Task Refused(string what, PngEncodeOptions options)
            {
                try { await enc.EncodeAsync(photo, w, h, options); failures.Add($"{what} was not refused"); }
                catch (ArgumentException) { }
            }
            await Refused("no colours", new() { ColorMode = PngColorMode.Palette, MaxColors = 0 });
            await Refused("257 colours", new() { ColorMode = PngColorMode.Palette, MaxColors = 257 });
            await Refused("MaxColors for another type", new() { ColorMode = PngColorMode.Rgb, MaxColors = 16 });
            await Refused("an unknown dither", new() { ColorMode = PngColorMode.Palette, MaxColors = 16, Dither = (PaletteDither)3 });
            await Refused("many colours without MaxColors", new() { ColorMode = PngColorMode.Palette });
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files} PNG files with MaxColors; {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A picture in the palette's nearest colours: the squared error over black and over white, opaque pixels in opaque colours, the first of equal ones.</summary>
    private static byte[] QuantNearest(byte[] rgba, uint[] palette)
    {
        int[] Seen(int r, int g, int b, int a) => [(r * a + 127) / 255, (g * a + 127) / 255, (b * a + 127) / 255, a];
        var colours = palette.Select(c => Seen((int)(c >> 16) & 255, (int)(c >> 8) & 255, (int)c & 255, (int)(c >> 24))).ToArray();
        var known = new Dictionary<uint, uint>();
        var drawn = new byte[rgba.Length];
        for (int i = 0; i < rgba.Length; i += 4)
        {
            uint key = BitConverter.ToUInt32(rgba, i);
            if (!known.TryGetValue(key, out uint best))
            {
                int[] p = Seen(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]);
                int least = int.MaxValue;
                for (int k = 0; k < palette.Length; k++)
                {
                    if (p[3] == 255 && colours[k][3] != 255) continue;
                    int sum = 0;
                    for (int j = 0; j < 3; j++)
                    {
                        int black = p[j] - colours[k][j], white = black - (p[3] - colours[k][3]);
                        sum += black * black + white * white;
                    }
                    if (sum >> 1 < least) (least, best) = (sum >> 1, palette[k]);
                }
                known[key] = best;
            }
            (drawn[i], drawn[i + 1], drawn[i + 2], drawn[i + 3]) = ((byte)(best >> 16), (byte)(best >> 8), (byte)best, (byte)(best >> 24));
        }
        return drawn;
    }

    /// <summary>8-bit BMP files with MaxColors, alpha ignored: the reference's picture; one with no more colours keeps its own.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task BmpEncoderGpu_MaxColors_ReducesToAPalette()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new BmpEncoderGpu(acc);
            using var dec = new BmpDecoderGpu(acc);
            var failures = new List<string>();
            int files = 0;
            foreach (var c in QuantCases().Where(c => c.Pictures.Length == 1 && c.Limits is null && (c.Threshold == 0 || c.Pictures[0] == "photo")))
                foreach (int dither in c.Dithers)
                {
                    string what = $"{c.Name}, dither {dither}";
                    try
                    {
                        byte[] file = await enc.EncodeAsync(c.Picture(0), c.Width, c.Height, new BmpEncodeOptions { Format = BmpEncodeFormat.Indexed8, MaxColors = c.Colours, Dither = (PaletteDither)dither });
                        files++;
                        byte[] want = c.Drawn(dither);
                        uint used = Le32At(file, 46);
                        if (used != DistinctColours(want)) failures.Add($"{what}: {used} colours, want {DistinctColours(want)}");
                        if (ComparePixels(want, (await dec.DecodeAsync(file)).Pixels, 4, c.Width) is { } diff) failures.Add($"{what}: {diff}");
                    }
                    catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
                }
            byte[] few = MakeRgba(40, 30, 0x5142, 50);
            var kept = await enc.EncodeAsync(few, 40, 30, new BmpEncodeOptions { Format = BmpEncodeFormat.Indexed8, MaxColors = 50 });
            if (ComparePixels(few, (await dec.DecodeAsync(kept)).Pixels, 4, 40) is { } lost) failures.Add($"50 of 50 colours: {lost}");
            foreach (var (what, options) in new (string, BmpEncodeOptions)[]
            {
                ("no colours", new() { Format = BmpEncodeFormat.Indexed8, MaxColors = 0 }), ("257 colours", new() { Format = BmpEncodeFormat.Indexed8, MaxColors = 257 }),
                ("MaxColors for 24 bits", new() { Format = BmpEncodeFormat.Bgr24, MaxColors = 16 }), ("an unknown dither", new() { Format = BmpEncodeFormat.Indexed8, MaxColors = 16, Dither = (PaletteDither)3 }),
            })
                try { await enc.EncodeAsync(few, 40, 30, options); failures.Add($"{what} was not refused"); }
                catch (ArgumentException) { }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files} BMP files with MaxColors; {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What a palette of 256 colours and the picture drawn with it cost.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task ColorQuantizerGpu_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var png = new PngDecoderGpu(acc);
            using var quantizer = new ColorQuantizerGpu(acc);
            var photo = await png.DecodeAsync(ReadEmbedded(PngPhotoPrefix + "sdturbo_apple_512_rgb.png"));
            var load = Stopwatch.StartNew();
            await quantizer.EnsureKernelsAsync(remap: true);
            Console.WriteLine($"[report] {acc.AcceleratorType}: the quantizer's kernels loaded in {load.Elapsed.TotalMilliseconds:F0} ms");
            foreach (var (w, h) in new[] { (256, 192), (1024, 768), (1920, 1080), (4096, 3072) })
            {
                using var input = DeviceVerify.Upload(acc, JpegMirroredPhoto(photo.Pixels, w, h));
                using var output = acc.Allocate1D<byte>((long)w * h * 4);
                async Task<double> Best(Func<Task> work)
                {
                    double best = double.MaxValue;
                    for (int run = 0; run < 5; run++)
                    {
                        var watch = Stopwatch.StartNew();
                        await work();
                        await acc.SynchronizeAsync();
                        if (run > 0) best = Math.Min(best, watch.Elapsed.TotalMilliseconds);
                    }
                    return best;
                }
                double find = await Best(() => quantizer.FindPaletteAsync([(input.View, 0)], w * h, 4, 256));
                var draw = new List<string>();
                foreach (var dither in Enum.GetValues<PaletteDither>())
                    draw.Add($"{dither} {await Best(() => quantizer.RemapAsync(input.View, 0, w, h, 4, output.View, 0, dither)):F1}");
                Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h}: 256 colours found in {find:F1} ms, drawn in {string.Join(", ", draw)} ms");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// Tests for PngEncoderGpu's sample types (palettes, 1 / 2 / 4 bits, a transparent colour, depth conversion), Adam7 output and
// metadata chunks, and for PngDecoderGpu.ReadMetadataAsync / ReadChunksAsync.
//
// Oracle: ReadAnyPngOnHost below, a plain reader of every PNG type that shares no code with the library. It is checked itself
// against the decoder fixtures, whose pixels Pillow wrote. On the desktop ffmpeg reads a part of the files as well.

using System.Buffers.Binary;
using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private sealed class HostAnyPng
    {
        public int Width, Height, Depth, ColorType, Interlace, Colours;
        public bool HasTransparency;
        public ushort[] Rgba = System.Array.Empty<ushort>();   // 16 bits a sample
        public List<(string Type, byte[] Data)> Chunks = new();
    }

    private static HostAnyPng ReadAnyPngOnHost(byte[] file)
    {
        var png = new HostAnyPng { Chunks = PngChunksOf(file) };
        int pos = 8;
        foreach (var (type, data) in png.Chunks)
        {
            Equal(HostCrc(file.AsSpan(pos + 4, 4 + data.Length)), BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(pos + 8 + data.Length)), $"CRC of {type}");
            pos += 12 + data.Length;
        }
        byte[] ihdr = png.Chunks[0].Data;
        Equal("IHDR", png.Chunks[0].Type, "first chunk");
        Equal("IEND", png.Chunks[^1].Type, "last chunk");
        png.Width = BinaryPrimitives.ReadInt32BigEndian(ihdr);
        png.Height = BinaryPrimitives.ReadInt32BigEndian(ihdr.AsSpan(4));
        (png.Depth, png.ColorType, png.Interlace) = (ihdr[8], ihdr[9], ihdr[12]);
        byte[]? plte = png.Chunks.FirstOrDefault(c => c.Type == "PLTE").Data, trns = png.Chunks.FirstOrDefault(c => c.Type == "tRNS").Data;
        png.Colours = (plte?.Length ?? 0) / 3;
        png.HasTransparency = trns != null;

        byte[] raw;
        using (var z = new ZLibStream(new MemoryStream(png.Chunks.Where(c => c.Type == "IDAT").SelectMany(c => c.Data).ToArray()), CompressionMode.Decompress))
        using (var o = new MemoryStream()) { z.CopyTo(o); raw = o.ToArray(); }

        int depth = png.Depth, channels = png.ColorType switch { 0 or 3 => 1, 2 => 3, 4 => 2, 6 => 4, _ => throw new Exception("colour type " + png.ColorType) };
        int bits = channels * depth, bpp = Math.Max(1, bits / 8), at = 0;
        png.Rgba = new ushort[png.Width * png.Height * 4];
        var passes = png.Interlace == 0
            ? new (int X, int Y, int Dx, int Dy)[] { (0, 0, 1, 1) }
            : new (int X, int Y, int Dx, int Dy)[] { (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2) };
        foreach (var pass in passes)
        {
            int w = 0, h = 0;
            for (int x = pass.X; x < png.Width; x += pass.Dx) w++;
            for (int y = pass.Y; y < png.Height; y += pass.Dy) h++;
            if (w == 0 || h == 0) continue;
            int rowBytes = (w * bits + 7) / 8;
            var before = new byte[rowBytes];
            for (int y = 0; y < h; y++)
            {
                int filter = raw[at++];
                True(filter <= 4, $"filter {filter}");
                var row = raw.AsSpan(at, rowBytes).ToArray();
                at += rowBytes;
                for (int i = 0; i < rowBytes; i++)
                {
                    int a = i >= bpp ? row[i - bpp] : 0, b = before[i], c = i >= bpp ? before[i - bpp] : 0;
                    row[i] = (byte)(row[i] + filter switch { 0 => 0, 1 => a, 2 => b, 3 => (a + b) >> 1, _ => HostPaeth(a, b, c) });
                }
                before = row;
                for (int x = 0; x < w; x++)
                {
                    int Sample(int k) => depth == 16 ? row[(x * channels + k) * 2] << 8 | row[(x * channels + k) * 2 + 1]
                        : depth == 8 ? row[x * channels + k]
                        : (row[x * depth / 8] >> (8 - depth - x * depth % 8)) & ((1 << depth) - 1);
                    int max = (1 << depth) - 1;
                    ushort Wide(int k) => (ushort)(Sample(k) * (65535 / max));
                    int o = ((pass.Y + y * pass.Dy) * png.Width + pass.X + x * pass.Dx) * 4;
                    var p = png.Rgba.AsSpan(o, 4);
                    p[3] = 65535;
                    if (png.ColorType == 3)
                    {
                        int n = Sample(0);
                        True(n < png.Colours, $"palette index {n} of {png.Colours}");
                        for (int k = 0; k < 3; k++) p[k] = (ushort)(plte![n * 3 + k] * 257);
                        if (trns != null && n < trns.Length) p[3] = (ushort)(trns[n] * 257);
                    }
                    else
                    {
                        bool gray = png.ColorType is 0 or 4;
                        for (int k = 0; k < 3; k++) p[k] = Wide(gray ? 0 : k);
                        if (png.ColorType is 4 or 6) p[3] = Wide(channels - 1);
                        else if (trns != null)
                        {
                            bool key = true;
                            for (int k = 0; k < channels; k++) key &= Sample(k) == BinaryPrimitives.ReadUInt16BigEndian(trns.AsSpan(2 * k));
                            if (key) p[3] = 0;
                        }
                    }
                }
            }
        }
        Equal(raw.Length, at, "bytes of the scanlines");
        return png;
    }

    /// <summary>RGBA samples of 16 bits as the encoder's or decoder's bytes in <paramref name="format"/>.</summary>
    private static byte[] RgbaBytes(ushort[] rgba, PixelFormat format)
    {
        if (format == PixelFormat.Rgba8) return rgba.Select(v => (byte)(v >> 8)).ToArray();
        var b = new byte[rgba.Length * 2];
        for (int i = 0; i < rgba.Length; i++) BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(2 * i), rgba[i]);
        return b;
    }

    private static string? CompareSamples(ushort[] expected, ushort[] actual, int width)
    {
        if (expected.Length != actual.Length) return $"{actual.Length} samples, want {expected.Length}";
        for (int i = 0; i < expected.Length; i++)
            if (expected[i] != actual[i]) return $"x {i / 4 % width} y {i / 4 / width} sample {i % 4}: {actual[i]}, want {expected[i]}";
        return null;
    }

    /// <summary>The reader the tests below rely on reads every fixture of the decoder as Pillow does.</summary>
    [TestMethod(Category = "CpuOnly")]
    public Task PngHostReader_ReadsEveryFixture()
    {
        CpuOnlyTest();
        var failures = new List<string>();
        foreach (string name in PngFixtureNames())
        {
            var png = ReadAnyPngOnHost(ReadEmbedded(PngFixturePrefix + name + ".png"));
            bool wide = png.Depth == 16;
            byte[] want = ReadEmbedded(PngFixturePrefix + name + (wide ? ".rgba16" : ".rgba8"));
            if (ComparePixels(want, RgbaBytes(png.Rgba, wide ? PixelFormat.Rgba16 : PixelFormat.Rgba8), wide ? 8 : 4, png.Width) is { } diff) failures.Add($"{name}: {diff}");
        }
        NoFailures(failures);
        return Task.CompletedTask;
    }

    private static uint HostColour(int a, int r, int g, int b) => (uint)(a << 24 | r << 16 | g << 8 | b);

    /// <summary>A picture that has every one of <paramref name="colours"/> (0xAARRGGBB) if it has room for them, the rest at random.</summary>
    private static ushort[] PictureOfColours(int w, int h, uint[] colours, int seed)
    {
        var rng = new Random(seed);
        var order = Enumerable.Range(0, w * h).Select(i => i < colours.Length ? i : rng.Next(colours.Length)).ToArray();
        rng.Shuffle(order);
        var rgba = new ushort[w * h * 4];
        for (int i = 0; i < order.Length; i++)
        {
            uint c = colours[order[i]];
            rgba[4 * i] = (ushort)((c >> 16 & 255) * 257);
            rgba[4 * i + 1] = (ushort)((c >> 8 & 255) * 257);
            rgba[4 * i + 2] = (ushort)((c & 255) * 257);
            rgba[4 * i + 3] = (ushort)((c >> 24) * 257);
        }
        return rgba;
    }

    /// <summary>
    /// Pictures of every kind that <see cref="PngColorMode.Smallest"/> tells apart: the file has the expected type and depth, and its pixels are the source's, by the host
    /// reader, our decoder and (on the desktop) ffmpeg. The same pictures with <see cref="PngColorMode.Palette"/>, which refuses those of more than 256 colours.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_SmallestType_AndPalettes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            bool ffmpeg = !OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable();
            var rng = new Random(0x5F20);
            uint[] Many(int n, Func<int, uint> colour)
            {
                var set = new HashSet<uint>();
                for (int i = 0; set.Count < n; i++) set.Add(colour(i));
                return set.ToArray();
            }
            uint Opaque() => HostColour(255, rng.Next(256), rng.Next(256), rng.Next(1, 256));   // (blue is not 0: the transparent colours below have none)
            uint Gray(int v, int a = 255) => HostColour(a, v, v, v);
            const uint Clear = 0x00102000;   // transparent, but with a colour
            var manyOpaque = Many(300, _ => Opaque());
            var grays = Enumerable.Range(0, 256).Where(v => v != 100).Select(v => Gray(v)).ToArray();

            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (name, colours, type, depth, transparency) in new (string, uint[], int, int, bool)[]
            {
                ("one colour", new[] { Opaque() }, 3, 1, false),
                ("black and white", new[] { Gray(0), Gray(255) }, 0, 1, false),
                ("two colours", new[] { Opaque(), Opaque() }, 3, 1, false),
                ("two grays", new[] { Gray(0), Gray(200) }, 3, 1, false),
                ("four levels", Enumerable.Range(0, 4).Select(v => Gray(v * 85)).ToArray(), 0, 2, false),
                ("sixteen levels", Enumerable.Range(0, 16).Select(v => Gray(v * 17)).ToArray(), 0, 4, false),
                ("five grays", new[] { Gray(0), Gray(10), Gray(77), Gray(200), Gray(255) }, 3, 4, false),
                ("all levels", Enumerable.Range(0, 256).Select(v => Gray(v)).ToArray(), 0, 8, false),
                ("three colours and nothing", new[] { Opaque(), 0u, Opaque(), HostColour(128, 1, 2, 3) }, 3, 2, true),
                ("17 colours", Many(17, _ => Opaque()), 3, 8, false),
                ("200 colours with alpha", Many(200, i => HostColour(rng.Next(256), rng.Next(256), rng.Next(256), rng.Next(256))), 3, 8, true),
                ("256 colours and nothing among them", Many(255, _ => Opaque()).Append(0u).ToArray(), 3, 8, true),
                ("300 colours", manyOpaque, 2, 8, false),
                ("300 colours and one transparent", manyOpaque.Append(Clear).ToArray(), 2, 8, true),
                ("300 colours, one also transparent", manyOpaque.Append(manyOpaque[7] & 0xFFFFFF).ToArray(), 6, 8, false),
                ("300 colours and two transparent", manyOpaque.Append(Clear).Append(0u).ToArray(), 6, 8, false),
                ("300 colours, one translucent", manyOpaque.Append(0x80102000u).ToArray(), 6, 8, false),
                ("255 levels and one transparent", grays.Append(Gray(100, 0)).ToArray(), 0, 8, true),
                ("three levels and one transparent", new[] { Gray(0), Gray(255), Gray(85, 0), Gray(170) }, 3, 2, true),   // (gray of 2 bits with a transparent colour: few programs read it)
                ("300 grays with alpha", Many(300, i => Gray(rng.Next(256), rng.Next(256))), 4, 8, false),
            })
            {
                foreach (var (w, h) in new[] { (33, 21), (64, 40), (5, 1) })
                {
                    ushort[] picture = PictureOfColours(w, h, colours, 0x5F30 + colours.Length);
                    bool holds = w * h >= 2 * colours.Length && w > 5;   // (a small picture has fewer colours, and the palette costs more than it saves)
                    foreach (var (input, interlaced) in new[] { (PixelFormat.Rgba8, false), (PixelFormat.Rgba16, false), (PixelFormat.Rgba8, true) })
                    {
                        string what = $"{name} {w}x{h} {input}{(interlaced ? " interlaced" : "")}";
                        try
                        {
                            byte[] file = await enc.EncodeAsync(RgbaBytes(picture, input), w, h, new PngEncodeOptions { InputFormat = input, ColorMode = PngColorMode.Smallest, Interlaced = interlaced });
                            var png = ReadAnyPngOnHost(file);
                            if (holds && (png.ColorType, png.Depth, png.HasTransparency) != (type, depth, transparency))
                                failures.Add($"{what}: type {png.ColorType} with {png.Depth} bits, tRNS {png.HasTransparency}; want {type}, {depth}, {transparency}");
                            if (holds && type == 3 && png.Colours != colours.Distinct().Count()) failures.Add($"{what}: {png.Colours} palette entries for {colours.Length} colours");
                            if (CompareSamples(picture, png.Rgba, w) is { } a) failures.Add($"{what}: {a}");
                            if (ComparePixels(RgbaBytes(picture, PixelFormat.Rgba8), (await dec.DecodeAsync(file)).Pixels, 4, w) is { } b) failures.Add($"{what}: our decoder: {b}");
                            if (ffmpeg && w == 33 && input == PixelFormat.Rgba8 && ComparePixels(RgbaBytes(picture, PixelFormat.Rgba8), FfmpegOracle.DecodeVideo(file, ".png", "rgba", w * h * 4)[0], 4, w) is { } c)
                                failures.Add($"{what}: ffmpeg: {c}");
                            if (w == 64 && !interlaced && input == PixelFormat.Rgba8)
                                report.Add($"{name} {file.Length}/{(await enc.EncodeAsync(RgbaBytes(picture, input), w, h)).Length}");

                            var options = new PngEncodeOptions { InputFormat = input, ColorMode = PngColorMode.Palette, Interlaced = interlaced };
                            int used = Enumerable.Range(0, w * h).Select(i => (picture[4 * i], picture[4 * i + 1], picture[4 * i + 2], picture[4 * i + 3])).Distinct().Count();
                            if (used > 256)
                            {
                                try { await enc.EncodeAsync(RgbaBytes(picture, input), w, h, options); failures.Add($"{what}: a palette of {used} colours"); }
                                catch (ArgumentException) { }
                                continue;
                            }
                            png = ReadAnyPngOnHost(await enc.EncodeAsync(RgbaBytes(picture, input), w, h, options));
                            int want = used <= 2 ? 1 : used <= 4 ? 2 : used <= 16 ? 4 : 8;
                            if ((png.ColorType, png.Depth, png.Colours) != (3, want, used)) failures.Add($"{what}: palette of {png.Colours} with {png.Depth} bits, want {used} with {want}");
                            if (CompareSamples(picture, png.Rgba, w) is { } d) failures.Add($"{what}: palette: {d}");
                        }
                        catch (Exception e) { failures.Add($"{what}: {e.GetType().Name}: {e.Message}"); }
                    }
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: smallest PNG type{(ffmpeg ? ", ffmpeg agrees" : "")}, bytes Smallest/Auto at 64x40: {string.Join(" | ", report)}; {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Every colour type at every depth from 8-bit and 16-bit input, plain and interlaced, with every filter: samples are the input's, rounded to the nearest level.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_BitDepths_FiltersAndAdam7()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            bool ffmpeg = !OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable();
            var failures = new List<string>();
            int files = 0;
            var rng = new Random(0x5F40);
            int filter = 0;
            foreach (var (mode, depth) in new[]
            {
                (PngColorMode.Gray, 1), (PngColorMode.Gray, 2), (PngColorMode.Gray, 4), (PngColorMode.Gray, 8), (PngColorMode.Gray, 16), (PngColorMode.GrayAlpha, 8), (PngColorMode.GrayAlpha, 16),
                (PngColorMode.Rgb, 8), (PngColorMode.Rgb, 16), (PngColorMode.Rgba, 8), (PngColorMode.Rgba, 16),
            })
                foreach (var input in new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 })
                    foreach (var (w, h, interlaced) in new[] { (37, 19, false), (37, 19, true), (8, 8, true), (1, 9, true), (5, 5, true), (3, 2, true), (1, 1, true) })
                    {
                        var options = new PngEncodeOptions { InputFormat = input, ColorMode = mode, BitDepth = depth, Interlaced = interlaced, Filter = (PngFilterMode)(filter++ % 6), BlockSize = 1024 };
                        string what = $"{mode} {depth} bits from {input} {w}x{h}{(interlaced ? " interlaced" : "")} {options.Filter}";
                        try
                        {
                            var source = new ushort[w * h * 4];
                            for (int i = 0; i < source.Length; i++) source[i] = input == PixelFormat.Rgba16 ? (ushort)rng.Next(65536) : (ushort)(rng.Next(256) * 257);
                            int max = (1 << depth) - 1;
                            ushort Nearest(ushort v) => (ushort)((int)Math.Floor((double)v * max / 65535 + 0.5) * (65535 / max));
                            var want = new ushort[source.Length];
                            for (int i = 0; i < source.Length; i++)
                            {
                                int k = i % 4;
                                bool gray = mode is PngColorMode.Gray or PngColorMode.GrayAlpha, alpha = mode is PngColorMode.GrayAlpha or PngColorMode.Rgba;
                                want[i] = k == 3 ? (alpha ? Nearest(source[i]) : (ushort)65535) : Nearest(source[gray ? i - k : i]);
                            }
                            byte[] file = await enc.EncodeAsync(RgbaBytes(source, input), w, h, options);
                            files++;
                            var png = ReadAnyPngOnHost(file);
                            int type = mode switch { PngColorMode.Gray => 0, PngColorMode.GrayAlpha => 4, PngColorMode.Rgb => 2, _ => 6 };
                            if ((png.ColorType, png.Depth, png.Interlace) != (type, depth, interlaced ? 1 : 0)) failures.Add($"{what}: type {png.ColorType}, {png.Depth} bits, interlace {png.Interlace}");
                            if (CompareSamples(want, png.Rgba, w) is { } a) failures.Add($"{what}: {a}");
                            var decoded = await dec.DecodeAsync(file, PixelFormat.Rgba16);
                            if (ComparePixels(RgbaBytes(want, PixelFormat.Rgba16), decoded.Pixels, 8, w) is { } b) failures.Add($"{what}: our decoder: {b}");
                            var format = depth == 16 ? PixelFormat.Rgba16 : PixelFormat.Rgba8;
                            int size = w * h * ImageInfo.BytesPerPixel(format);
                            if (ffmpeg && w == 37 && ComparePixels(RgbaBytes(want, format), FfmpegOracle.DecodeVideo(file, ".png", depth == 16 ? "rgba64le" : "rgba", size)[0], size / (w * h), w) is { } c)
                                failures.Add($"{what}: ffmpeg: {c}");
                        }
                        catch (Exception e) { failures.Add($"{what}: {e.GetType().Name}: {e.Message}"); }
                    }

            async Task Refused(string what, PngEncodeOptions options)
            {
                try { await enc.EncodeAsync(new byte[64], 4, 2, options); failures.Add($"{what} was not refused"); }
                catch (ArgumentException) { }
            }
            await Refused("RGB with 4 bits", new PngEncodeOptions { ColorMode = PngColorMode.Rgb, BitDepth = 4 });
            await Refused("a palette of 16 bits", new PngEncodeOptions { ColorMode = PngColorMode.Palette, BitDepth = 16 });
            await Refused("3 bits", new PngEncodeOptions { ColorMode = PngColorMode.Gray, BitDepth = 3 });
            await Refused("Smallest with a depth", new PngEncodeOptions { ColorMode = PngColorMode.Smallest, BitDepth = 8 });
            await Refused("level 5", new PngEncodeOptions { CompressionLevel = 5 });
            Console.WriteLine($"[report] {acc.AcceleratorType}: PNG depths, filters, Adam7: {files} files{(ffmpeg ? ", ffmpeg agrees" : "")}, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Profile, EXIF, XMP, density and the caller's own chunks: in the file where the format wants them, and read back.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_Metadata_RoundTrips()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            const int w = 9, h = 7;
            byte[] pixels = RgbaBytes(PictureOfColours(w, h, new[] { 0xFF0000FFu, 0xFFFF0000u, 0x00000000u }, 1), PixelFormat.Rgba8);
            var icc = new byte[3144];
            new Random(5).NextBytes(icc.AsSpan(0, 1000));
            // a TIFF block with one entry: orientation 6
            byte[] tiff = { 0x4D, 0x4D, 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0 };
            byte[] xmp = System.Text.Encoding.UTF8.GetBytes("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\u00e9\u4e2d</x:xmpmeta>");
            byte[] gamma = { 0, 0, 0xB1, 0x8F }, time = { 0x07, 0xEA, 12, 23, 23, 59, 60 };
            var options = new PngEncodeOptions
            {
                ColorMode = PngColorMode.Palette, IccProfile = icc, Exif = "Exif\0\0"u8.ToArray().Concat(tiff).ToArray(), Xmp = xmp, DotsPerInch = 300,
                TextChunks = new Dictionary<string, string> { ["prompt"] = "{}" },
                ExtraChunks = new[] { ("gAMA", gamma), ("bKGD", new byte[] { 1 }), ("tIME", time) },
            };
            byte[] file = await enc.EncodeAsync(pixels, w, h, options);
            var png = ReadAnyPngOnHost(file);
            Equal("IHDR iCCP pHYs eXIf gAMA tIME PLTE tRNS bKGD iTXt tEXt IDAT IEND", string.Join(" ", png.Chunks.Select(c => c.Type)), "order of the chunks");
            Equal(null, ComparePixels(pixels, (await dec.DecodeAsync(file)).Pixels, 4, w), "pixels");
            Equal(6, (await dec.ReadInfoAsync(file)).Orientation, "orientation from the EXIF block");

            var read = await dec.ReadMetadataAsync(file);
            EqualBytes(icc, read.IccProfile!, "colour profile");
            EqualBytes(tiff, read.Exif!, "EXIF");
            EqualBytes(xmp, read.Xmp!, "XMP");
            True(Math.Abs(read.DotsPerInchX - 300) < 0.01 && read.DotsPerInchX == read.DotsPerInchY, $"{read.DotsPerInchX} x {read.DotsPerInchY} dots per inch");
            var text = await dec.ReadTextAsync(file);
            Equal("{}", text["prompt"], "text");
            Equal(System.Text.Encoding.UTF8.GetString(xmp), text["XML:com.adobe.xmp"], "XMP is also a text chunk");
            var some = await dec.ReadChunksAsync(file, new[] { "tIME", "gAMA" });
            Equal("gAMA tIME", string.Join(" ", some.Select(c => c.Type)), "chunks asked for");
            EqualBytes(time, some[1].Data, "tIME");
            Equal("IHDR iCCP pHYs eXIf gAMA tIME PLTE tRNS bKGD iTXt tEXt IEND", string.Join(" ", (await dec.ReadChunksAsync(file)).Select(c => c.Type)), "all chunks but the pixels'");

            // nothing said, nothing found
            file = await enc.EncodeAsync(pixels, w, h);
            Equal(new PngMetadata(null, null, null, 0, 0), await dec.ReadMetadataAsync(file), "a file without metadata");
            // a damaged profile is none
            var chunks = png.Chunks.Select(c => c.Type == "iCCP" ? (c.Type, c.Data.Select((b, i) => i > 40 ? (byte)(b ^ 0x5A) : b).ToArray()) : c).ToList();
            read = await dec.ReadMetadataAsync(PngOfChunks(chunks));
            True(read.IccProfile == null && read.Exif != null, "a damaged profile");

            foreach (string bad in new[] { "IDAT", "PLTE", "tRNS", "fcTL", "gam", "gama", "ga1A" })
                await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(pixels, w, h, new PngEncodeOptions { ExtraChunks = new[] { (bad, gamma) } }), $"a chunk of type {bad}");

            // the bounds hold with everything in the file
            using var input = acc.Allocate1D<byte>(pixels.Length);
            DeviceTransfer.Upload(input.View, pixels);
            using var output = acc.Allocate1D<byte>(PngEncoderGpu.GetMaxEncodedSize(w, h, options));
            int n = await enc.EncodeAsync(input.View, w, h, output.View, options);
            True(n <= output.Length, $"{n} bytes in {output.Length}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Animations with one palette for all frames, few bits a pixel, and interlaced frames.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_Animations_InSmallTypesAndInterlaced()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            bool ffmpeg = !OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable();
            const int w = 41, h = 27, count = 4, size = w * h * 4;
            var failures = new List<string>();
            foreach (var (name, colours, type, depth) in new (string, uint[], int, int)[]
            {
                ("seven colours", new[] { 0xFF102030u, 0xFFFF0000u, 0xFF00FF00u, 0x80FFFFFFu, 0u, 0xFF000000u, 0x20304050u }, 3, 4),
                ("black and white", new[] { 0xFF000000u, 0xFFFFFFFFu }, 0, 1),
                ("three colours", new[] { 0xFF000001u, 0xFFFFFFFFu, 0xFF800000u }, 3, 2),
                ("twenty colours", Enumerable.Range(0, 20).Select(i => 0xFF000000u | (uint)(i * 0x0C0A07)).ToArray(), 3, 8),
            })
                foreach (bool interlaced in new[] { false, true })
                {
                    string what = $"{name}{(interlaced ? " interlaced" : "")}";
                    try
                    {
                        // each picture is the one before with other pixels in a rectangle; every picture alone has only a part of the colours
                        var pictures = new byte[count * size];
                        for (int k = 0; k < count; k++)
                        {
                            if (k > 0) System.Array.Copy(pictures, (k - 1) * size, pictures, k * size, size);
                            byte[] other = RgbaBytes(PictureOfColours(w, h, colours.Skip(k * colours.Length / count).Take(colours.Length / count + 1).ToArray(), 60 + k), PixelFormat.Rgba8);
                            int x0 = k * 5, y0 = k * 3, x1 = k == 0 ? w : x0 + 11, y1 = k == 0 ? h : y0 + 9;
                            for (int y = y0; y < y1; y++) System.Array.Copy(other, (y * w + x0) * 4, pictures, k * size + (y * w + x0) * 4, (x1 - x0) * 4);
                        }
                        int used = Enumerable.Range(0, count * w * h).Select(i => BitConverter.ToUInt32(pictures, 4 * i)).Distinct().Count();
                        byte[] file = await enc.EncodeAnimationAsync(pictures, w, h, count, new PngEncodeOptions { ColorMode = PngColorMode.Smallest, Interlaced = interlaced, BlockSize = 1024 });
                        byte[] ihdr = PngChunksOf(file)[0].Data;
                        if (used == colours.Length && (ihdr[9], ihdr[8]) != (type, depth)) failures.Add($"{what}: type {ihdr[9]} with {ihdr[8]} bits, want {type} with {depth}");
                        Equal(interlaced ? 1 : 0, ihdr[12], "interlace");
                        int frames = 0;
                        await dec.DecodeFramesAsync(file, (frame, image) =>
                        {
                            frames++;
                            if (ComparePixels(pictures.AsSpan(frame.Index * size, size).ToArray(), image.Pixels, 4, w) is { } diff) failures.Add($"{what}: frame {frame.Index}: {diff}");
                            return Task.CompletedTask;
                        });
                        Equal(count, frames, $"{what}: frames");
                        // ffmpeg puts partial frames of fewer than 8 bits a pixel together wrongly, also in files of another writer (Pillow
                        // shows those right); it refuses grey of 1 bit
                        if (ffmpeg && depth > 1)
                        {
                            var shown = FfmpegOracle.DecodeVideo(file, ".png", "rgba", size);
                            Equal(count, shown.Count, $"{what}: ffmpeg's frames");
                            for (int k = 0; k < (depth < 8 ? 1 : count); k++)
                                if (ComparePixels(pictures.AsSpan(k * size, size).ToArray(), shown[k], 4, w) is { } diff) failures.Add($"{what}: ffmpeg, frame {k}: {diff}");
                        }
                    }
                    catch (Exception e) { failures.Add($"{what}: {e.GetType().Name}: {e.Message}"); }
                }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

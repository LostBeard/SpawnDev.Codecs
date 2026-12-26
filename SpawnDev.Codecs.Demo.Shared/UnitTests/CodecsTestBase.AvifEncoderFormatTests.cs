// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AVIF encoder's formats beyond 8 bits 4:2:0: 10 and 12 bits, 4:4:4, the matrices, 16-bit pixels, lossless files and grids. Files are read back by this library's
// decoder, their AV1 pictures by ffmpeg's, and with CODECS_DUMP_DIR set they are written there for scripts/images/check_avif_files.py (libavif).

using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>16-bit pixels with <paramref name="bits"/> bits each: 8-bit ones with bits of their own behind them, each value the nearest one to what it stands for.</summary>
    private static byte[] AvifWidePixels(byte[] rgba, int bits)
    {
        var wide = new byte[2 * rgba.Length];
        int top = (1 << bits) - 1;
        for (int i = 0; i < rgba.Length; i++)
        {
            // (a grey pixel stays grey)
            int pixel = i / 4 * 4, channel = i % 4;
            if (channel < 3 && rgba[pixel] == rgba[pixel + 1] && rgba[pixel] == rgba[pixel + 2]) channel = 0;
            int below = (i / 4 * 5 + channel * 3) & ((1 << (bits - 8)) - 1);
            // (alpha that is all or nothing stays that)
            int level = i % 4 == 3 && rgba[i] is 0 or 255 ? rgba[i] / 255 * top : rgba[i] << (bits - 8) | below, value = (int)((level * 65535L + top / 2) / top);
            wide[2 * i] = (byte)value;
            wide[2 * i + 1] = (byte)(value >> 8);
        }
        return wide;
    }

    /// <summary>16-bit pixels as 8-bit ones.</summary>
    private static byte[] AvifNarrowPixels(byte[] wide)
    {
        var rgba = new byte[wide.Length / 2];
        for (int i = 0; i < rgba.Length; i++) rgba[i] = (byte)(((wide[2 * i] | wide[2 * i + 1] << 8) + 128) / 257);
        return rgba;
    }

    /// <summary>The PSNR of the colours that can be seen, and of alpha, of 16-bit pixels.</summary>
    private static (double Colour, double Alpha) AvifWidePsnr(byte[] source, byte[] got)
    {
        double colour = 0, alpha = 0;
        long seen = 0;
        int At(byte[] p, int i) => p[2 * i] | p[2 * i + 1] << 8;
        for (int i = 0; i < source.Length / 2; i += 4)
        {
            double d = At(source, i + 3) - At(got, i + 3);
            alpha += d * d;
            if (At(source, i + 3) == 0) continue;
            seen++;
            for (int c = 0; c < 3; c++)
            {
                d = At(source, i + c) - At(got, i + c);
                colour += d * d;
            }
        }
        static double Of(double squares, double count) => squares == 0 ? 999 : 10 * Math.Log10(65535.0 * 65535.0 * count / squares);
        return (Of(colour, 3 * seen), Of(alpha, source.Length / 8));
    }

    /// <summary>Pixels by chance, alpha too.</summary>
    private static byte[] AvifNoise(int w, int h)
    {
        var rgba = new byte[w * h * 4];
        new Random(w * h).NextBytes(rgba);
        return rgba;
    }

    /// <summary>
    /// Still pictures of every depth, chroma format and matrix, lossless ones and grids: the file says what was asked for, our decoder shows the source (every bit of it where the
    /// file is lossless), and ffmpeg decodes the same AV1 pictures.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_Formats_ReadBackAsWritten()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new AvifEncoderGpu(acc);
            using var dec = new AvifDecoderGpu(acc);
            using var av1 = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            const double exact = 999;
            const ChromaSampling full = ChromaSampling.Yuv444, across = ChromaSampling.Yuv422;
            const PixelFormat wide = PixelFormat.Rgba16;
            // (Least: the lowest PSNR of the colours; Bits: what 16-bit pixels have; a null look is noise)
            var cases = new (string Name, int W, int H, AvifLook? Look, int Bits, AvifEncodeOptions Options, double Least)[]
            {
                ("10 bits", 176, 144, AvifLook.Colour, 0, new() { BitDepth = 10 }, 32),
                ("12 bits, alpha", 99, 77, AvifLook.SoftEdge, 0, new() { BitDepth = 12 }, 29),
                ("4 4 4", 175, 143, AvifLook.SoftEdge, 0, new() { Chroma = full }, 32),
                ("4 4 4, 12 bits", 130, 97, AvifLook.CutOut, 0, new() { Chroma = full, BitDepth = 12 }, 32),
                ("4 2 2", 175, 143, AvifLook.SoftEdge, 0, new() { Chroma = across }, 31),
                ("4 2 2, 10 bits", 98, 77, AvifLook.Colour, 0, new() { Chroma = across, BitDepth = 10, MatrixCoefficients = 1 }, 30),
                ("4 2 2, 12 bits, alpha", 65, 40, AvifLook.CutOut, 0, new() { Chroma = across, BitDepth = 12 }, 29),
                ("BT 2020, PQ, 16 bit pixels", 176, 144, AvifLook.Colour, 10, new() { InputFormat = wide, Chroma = full, BitDepth = 10, ColorPrimaries = 9, TransferCharacteristics = 16, MatrixCoefficients = 9 }, 32),
                ("BT 709", 160, 120, AvifLook.Colour, 0, new() { MatrixCoefficients = 1 }, 32),
                ("YCgCo", 160, 120, AvifLook.Colour, 0, new() { MatrixCoefficients = 8, Chroma = full }, 30),
                ("Display P3 by its primaries", 160, 120, AvifLook.Colour, 0, new() { ColorPrimaries = 12, MatrixCoefficients = 12 }, 32),
                ("16 bit pixels, 8 bits", 96, 64, AvifLook.SoftEdge, 12, new() { InputFormat = wide }, 29),
                ("quality 100, 12 bits", 96, 64, AvifLook.Colour, 12, new() { InputFormat = wide, Chroma = full, BitDepth = 12, Quality = 100 }, 68),
                ("RGB, not lossless", 96, 64, AvifLook.Colour, 0, new() { MatrixCoefficients = 0, Quality = 90 }, 32),
                ("lossless", 175, 143, AvifLook.SoftEdge, 0, new() { Lossless = true }, exact),
                ("lossless cut out", 64, 64, AvifLook.CutOut, 0, new() { Lossless = true }, exact),
                ("lossless grey", 200, 120, AvifLook.Grey, 0, new() { Lossless = true }, exact),
                ("lossless noise", 70, 33, null, 0, new() { Lossless = true }, exact),
                ("lossless pixel", 1, 1, AvifLook.Colour, 0, new() { Lossless = true }, exact),
                ("lossless, 10 bits", 98, 51, AvifLook.SoftEdge, 10, new() { InputFormat = wide, Lossless = true, BitDepth = 10 }, exact),
                ("lossless, 12 bits", 98, 51, AvifLook.SoftEdge, 12, new() { InputFormat = wide, Lossless = true, BitDepth = 12 }, exact),
                ("lossless, 16 bits", 98, 51, AvifLook.SoftEdge, 16, new() { InputFormat = wide, Lossless = true, BitDepth = 16 }, exact),
                ("lossless, 16 bits, opaque", 65, 40, AvifLook.Colour, 16, new() { InputFormat = wide, Lossless = true, BitDepth = 16, Orientation = 5 }, exact),
                ("lossless, 16 bits, grey", 65, 40, AvifLook.Grey, 16, new() { InputFormat = wide, Lossless = true, BitDepth = 16 }, exact),
                ("lossless, 16 bits, grid", 140, 131, AvifLook.CutOut, 16, new() { InputFormat = wide, Lossless = true, BitDepth = 16, GridColumns = 2, GridRows = 2 }, exact),
                ("lossless YCgCo Re", 175, 143, AvifLook.SoftEdge, 0, new() { Lossless = true, MatrixCoefficients = 16, BitDepth = 10 }, exact),
                ("lossless YCgCo Re, noise", 70, 33, null, 0, new() { Lossless = true, MatrixCoefficients = 16, BitDepth = 10 }, exact),
                ("lossless YCgCo Re, 12 bits", 98, 51, AvifLook.Colour, 10, new() { InputFormat = wide, Lossless = true, MatrixCoefficients = 16, BitDepth = 12 }, exact),
                ("lossless YCgCo Re, grey", 98, 51, AvifLook.Grey, 0, new() { Lossless = true, MatrixCoefficients = 16, BitDepth = 10 }, exact),
                ("lossless colours", 96, 64, AvifLook.SoftEdge, 0, new() { Lossless = true, AlphaQuality = 50 }, exact),
                ("grid", 256, 192, AvifLook.Colour, 0, new() { GridColumns = 2, GridRows = 2 }, 31),
                ("grid with cells that are not full", 270, 200, AvifLook.SoftEdge, 0, new() { GridColumns = 4, GridRows = 3 }, 30),
                ("grid of 4 2 2", 270, 131, AvifLook.SoftEdge, 0, new() { GridColumns = 3, GridRows = 2, Chroma = across }, 30),
                ("grid of odd cells", 299, 131, AvifLook.SoftEdge, 0, new() { GridColumns = 3, GridRows = 2, Chroma = full, Orientation = 6 }, 31),
                ("grid, lossless", 200, 140, AvifLook.SoftEdge, 10, new() { InputFormat = wide, GridRows = 2, Lossless = true, BitDepth = 10 }, exact),
                ("grid of one", 64, 40, AvifLook.Colour, 0, new() { GridColumns = 0, GridRows = 0 }, 30),
            };
            var lengths = new Dictionary<string, int>();
            foreach (var (name, w, h, look, bits, o, least) in cases)
                try
                {
                    byte[] narrow = look is { } l ? AvifPicture(w, h, 0, l) : AvifNoise(w, h), source = o.InputFormat == wide ? AvifWidePixels(narrow, bits) : narrow;
                    if (o.InputFormat == wide) narrow = AvifNarrowPixels(source);
                    bool alpha = Enumerable.Range(0, w * h).Any(i => narrow[4 * i + 3] != 255), grey = look == AvifLook.Grey;
                    byte[] file = await enc.EncodeAsync(source, w, h, o);
                    lengths[name] = file.Length;
                    int matrix = o.MatrixCoefficients ?? (o.Lossless ? 0 : 6), depth = o.BitDepth;
                    if (grey && matrix is 0 or 16) (matrix, depth) = (6, matrix == 16 ? depth - 2 : depth);
                    int columns = Math.Max(1, o.GridColumns), rows = Math.Max(1, o.GridRows);
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal(new ImageInfo(ImageFormat.Avif, w, h, alpha, depth, 1, o.Orientation ?? 1), facts.Info, "info");
                    Equal((grey, true, columns, rows, depth == 16), (facts.Monochrome, facts.FullRange, facts.GridColumns, facts.GridRows, facts.IsComputed), "kind");
                    Equal((o.ColorPrimaries, o.TransferCharacteristics, matrix), (facts.ColorPrimaries, facts.TransferCharacteristics, facts.MatrixCoefficients), "colours");
                    if (!grey) Equal(o.Chroma ?? (matrix is 0 or 16 ? full : ChromaSampling.Yuv420), facts.Chroma, "chroma");
                    byte[] shown = (await dec.DecodeAsync(file, wide)).Pixels, shownNarrow = (await dec.DecodeAsync(file)).Pixels;
                    DumpAvif(name, file, narrow, shownNarrow, w, h);
                    var (colours, alphas) = o.InputFormat == wide ? AvifWidePsnr(source, shown) : AvifWidePsnr(source.SelectMany(b => new[] { b, b }).ToArray(), shown);
                    if (o.InputFormat != wide && look != null) colours = Math.Max(colours, AvifPsnr(source, shownNarrow).Colour);   // (more bits than the source has show what lies between its steps)
                    if (colours < least && least != exact) failures.Add($"{name}: {colours:F1} dB, at least {least} expected");
                    if (alphas < 29) failures.Add($"{name}: alpha {alphas:F1} dB");
                    if (least == exact)
                    {
                        // the colours of what cannot be seen too
                        byte[] got = o.InputFormat == wide ? shown : shownNarrow;
                        int size = o.InputFormat == wide ? 2 : 1, first = -1;
                        for (int i = 0; i < source.Length && first < 0; i++)
                            if (source[i] != got[i] && (o.AlphaQuality == null || i / size % 4 != 3)) first = i;
                        if (first >= 0) failures.Add($"{name}: not lossless: byte {first} is {got[first]}, was {source[first]}");
                    }

                    if (depth == 16)
                    {
                        // the picture for readers that do not know sample transforms: the upper 12 bits
                        depth = 12;
                        var plain = await dec.DecodeAsync(file, wide, new() { PrimaryItemOnly = true });
                        Equal(12, plain.Info.BitDepth, "bits of the primary item");
                        int wrong = Enumerable.Range(0, source.Length / 2).Count(i => (plain.Pixels[2 * i] | plain.Pixels[2 * i + 1] << 8) != (((source[2 * i] | source[2 * i + 1] << 8) >> 4) * 65535 + 2047) / 4095);
                        Equal(0, wrong, "values of the primary item");
                    }
                    string ffmpeg = "not run";
                    if (FfmpegOracle.IsAvailable())
                    {
                        var parts = AvifFile.Read(file);
                        foreach (var item in new[] { parts.Primary!, parts.Alpha })
                        {
                            if (item == null) continue;
                            var ids = item.Type == "grid" ? item.References["dimg"].ToArray() : new[] { item.Id };
                            Equal(columns * rows, ids.Length, $"coded pictures of item {item.Id}");
                            foreach (uint id in ids)
                            {
                                byte[] stream = parts.Data(parts.Find(id)!);
                                av1.Reset();
                                var ours = await av1.DecodePacketAsync(stream);
                                if (ours == null) { failures.Add($"{name}: item {id} does not decode"); continue; }
                                bool luma = ours.Format.Monochrome, planar = matrix == 0 && !luma;
                                string pixels = (planar ? "gbrp" : luma ? "gray" : ours.Format.SubsamplingX == 0 ? "yuv444p" : ours.Format.SubsamplingY == 0 ? "yuv422p" : "yuv420p") + (depth == 8 ? "" : $"{depth}le");
                                int bytes = luma ? ours.Format.Width * ours.Format.Height * (depth > 8 ? 2 : 1) : ours.Planes.Length;
                                var theirs = FfmpegOracle.DecodeVideo([0x12, 0x00, .. stream], ".obu", pixels, bytes, planar ? "setpts=N/TB" : "setrange=pc,setpts=N/TB");
                                if (theirs.Count != 1 || !theirs[0].AsSpan().SequenceEqual(ours.Planes.AsSpan(0, bytes))) failures.Add($"{name}: item {id}: ffmpeg shows another picture");
                            }
                        }
                        ffmpeg = "the same pictures";
                        if (columns * rows == 1 && string.Concat(FfmpegOracle.Probe(file, ".avif", "-show_entries", "stream=width", "-of", "csv=p=0").Where(char.IsDigit)) is var width && !width.StartsWith($"{w}"))
                            failures.Add($"{name}: ffprobe says a width of {width}");
                    }
                    report.Add($"{name} {w}x{h}: {file.Length} B, {(colours >= exact ? "exact" : $"{colours:F1} dB")}{(alpha ? alphas >= exact ? ", alpha exact" : $", alpha {alphas:F1} dB" : "")}, ffmpeg {ffmpeg}");
                    True(file.Length <= AvifEncoderGpu.GetMaxEncodedSize(w, h, 1, o), "GetMaxEncodedSize is smaller than a file");
                    if (name is not ("lossless" or "grid with cells that are not full" or "10 bits")) continue;
                    using var other = new AvifEncoderGpu(acc);
                    EqualBytes(file, await other.EncodeAsync(source, w, h, o), "file of a new encoder");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            if (failures.Count == 0) True(lengths["lossless YCgCo Re"] < lengths["lossless"], $"YCgCo-Re takes {lengths["lossless YCgCo Re"]} bytes, R, G and B {lengths["lossless"]}");

            // the grid that is chosen: as few cells of level 5.1 as possible
            foreach (var (w, h, chroma, want) in new[]
            {
                (3400, 2600, ChromaSampling.Yuv420, (1, 1, 3400, 2600)), (4000, 3000, ChromaSampling.Yuv420, (2, 1, 2000, 3000)), (8192, 1088, ChromaSampling.Yuv420, (1, 1, 8192, 1088)), (8194, 100, ChromaSampling.Yuv420, (2, 1, 4098, 100)),
                (4000, 4354, ChromaSampling.Yuv420, (1, 2, 4000, 2178)), (4097, 8193, full, (1, 4, 4097, 2049)), (8192, 8192, ChromaSampling.Yuv420, (2, 4, 4096, 2048)), (7998, 4353, across, (2, 2, 4000, 2177)),
            })
                if (AvifEncoderGpu.CellsOf(w, h, new() { GridColumns = 0, Chroma = chroma }) is var cells && cells != want) failures.Add($"the grid of {w}x{h} is {cells}, not {want}");

            byte[] small = new byte[130 * 130 * 4];
            foreach (var (o, w, h) in new (AvifEncodeOptions, int, int)[]
            {
                (new() { BitDepth = 9 }, 8, 8), (new() { BitDepth = 16 }, 8, 8), (new() { BitDepth = 16, Lossless = true }, 8, 8), (new() { BitDepth = 16, InputFormat = PixelFormat.Rgba16 }, 8, 4), (new() { Chroma = ChromaSampling.Yuv440 }, 8, 8), (new() { MatrixCoefficients = 2 }, 8, 8), (new() { MatrixCoefficients = 14 }, 8, 8),
                (new() { MatrixCoefficients = 0, Chroma = ChromaSampling.Yuv420 }, 8, 8), (new() { MatrixCoefficients = 16 }, 8, 8), (new() { Lossless = true, MatrixCoefficients = 6 }, 8, 8),
                (new() { Lossless = true, Chroma = ChromaSampling.Yuv420 }, 8, 8), (new() { GridColumns = -1 }, 8, 8), (new() { GridColumns = 257 }, 8, 8), (new() { GridColumns = 2 }, 100, 100),
                (new() { GridRows = 2 }, 129, 129), (new() { GridColumns = 2, Chroma = across }, 129, 130), (new() { Lossless = true, Chroma = across }, 8, 8), (new() { InputFormat = PixelFormat.Rgba16 }, 130, 130),
            })
                await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(small.AsMemory(0, w * h * 4), w, h, o), $"{o}");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAnimationAsync(small, 130, 65, 2, new() { GridColumns = 2 }), "an animation with a grid");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF formats: " + string.Join("; ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Animations with more bits, 4:4:4 and without a loss: every frame.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_AnimationFormats_ReadBackAsWritten()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new AvifEncoderGpu(acc);
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (name, w, h, look, o, least) in new (string, int, int, AvifLook, AvifEncodeOptions, double)[]
            {
                ("lossless animation", 131, 99, AvifLook.SoftEdge, new() { Lossless = true }, 99), ("lossless grey animation", 96, 64, AvifLook.Grey, new() { Lossless = true, MatrixCoefficients = 16, BitDepth = 10 }, 99),
                ("animation, 10 bits, 4 4 4", 131, 99, AvifLook.SoftEdge, new() { BitDepth = 10, Chroma = ChromaSampling.Yuv444, MatrixCoefficients = 1 }, 30), ("animation, 12 bits", 96, 64, AvifLook.Colour, new() { BitDepth = 12 }, 30),
                ("animation, 4 2 2", 98, 65, AvifLook.Colour, new() { Chroma = ChromaSampling.Yuv422 }, 30),
            })
                try
                {
                    byte[][] pictures = Enumerable.Range(0, 4).Select(k => AvifPicture(w, h, k, look)).ToArray();
                    byte[] source = pictures.SelectMany(p => p).ToArray(), file = await enc.EncodeAnimationAsync(source, w, h, 4, o);
                    var shown = new List<byte[]>();
                    await dec.DecodeFramesAsync(file, (_, image) => { shown.Add(image.Pixels); return Task.CompletedTask; });
                    Equal(4, shown.Count, "frames");
                    DumpAvif(name, file, source, shown.SelectMany(p => p).ToArray(), w, h);
                    var levels = pictures.Select((p, k) => AvifPsnr(p, shown[k])).ToArray();
                    if (levels.Any(l => l.Colour < least || l.Alpha < least)) failures.Add($"{name}: {string.Join(", ", levels)} dB, at least {least} expected");
                    if (o.Lossless && !shown.SelectMany(p => p).SequenceEqual(source)) failures.Add($"{name}: not lossless");
                    int alone = 0;
                    foreach (byte[] p in pictures) alone += (await enc.EncodeAsync(p, w, h, o)).Length;
                    if (file.Length >= alone) failures.Add($"{name}: {file.Length} B, the frames as files {alone} B");
                    string ffmpeg = FfmpegOracle.IsAvailable() ? $"{FfmpegLuma(file, ".avif", w, h, look == AvifLook.SoftEdge ? "0:v:2" : "0:v:1").Count} frames" : "not run";
                    if (ffmpeg is not ("4 frames" or "not run")) failures.Add($"{name}: ffmpeg shows {ffmpeg}");
                    report.Add($"{name} {w}x{h}: {file.Length} B (as files {alone} B), {string.Join(' ', levels.Select(l => $"{l.Colour:F1}/{l.Alpha:F1}"))} dB, ffmpeg {ffmpeg}");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF animations' formats: " + string.Join("; ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

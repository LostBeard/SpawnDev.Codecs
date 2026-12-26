// Tests of the AVIF encoder, and of what it needs of the AV1 encoder: streams without chroma, in the full range, of one picture.
//
// Files are read back by this library's decoder (which libavif's and ffmpeg's files check, CodecsTestBase.AvifTests.cs) and their AV1 pictures by ffmpeg's. With
// CODECS_DUMP_DIR set (desktop runs) every file is written there with its source and what this library reads from it, for scripts/images/check_avif_files.py: libavif's
// opinion of them.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private enum AvifLook { Colour, Grey, SoftEdge, CutOut }

    private const int AvifOtherScene = 400;

    /// <summary>A moving picture with fine luma and slow colours; with a soft disc of alpha, or a disc cut out of black.</summary>
    private static byte[] AvifPicture(int w, int h, int f, AvifLook look)   // f: AvifOtherScene and on, other waves
    {
        bool other = f >= AvifOtherScene;
        byte[] luma = Av1SmoothPan(w, h, other ? 1.7 : 1, f), warm = Av1SmoothPan(w, h, 0.2, f), cold = Av1SmoothPan(w, h, 0.25, f + 30);
        if (other) for (int i = 0; i < luma.Length; i++) luma[i] = (byte)(255 - luma[i]);
        var rgba = new byte[w * h * 4];
        static byte Byte(double v) => (byte)Math.Clamp((int)Math.Round(v), 0, 255);
        double colour = look == AvifLook.Grey ? 0 : 0.6, radius = 0.45 * Math.Min(w, h);
        for (int i = 0; i < w * h; i++)
        {
            double far = Math.Sqrt(Math.Pow(i % w + 0.5 - w / 2.0, 2) + Math.Pow(i / w + 0.5 - h / 2.0, 2)) / radius;
            byte alpha = look switch { AvifLook.SoftEdge => Byte(255 * (1.3 - far) / 0.5), AvifLook.CutOut => far < 1 ? (byte)255 : (byte)0, _ => 255 };
            bool black = look == AvifLook.CutOut && alpha == 0;
            rgba[4 * i] = black ? (byte)0 : Byte(luma[i] + colour * (warm[i] - 128));
            rgba[4 * i + 1] = black ? (byte)0 : luma[i];
            rgba[4 * i + 2] = black ? (byte)0 : Byte(luma[i] + colour * (cold[i] - 128));
            rgba[4 * i + 3] = alpha;
        }
        return rgba;
    }

    /// <summary>The PSNR of the colours of the pixels that can be seen, and of alpha.</summary>
    private static (double Colour, double Alpha) AvifPsnr(ReadOnlySpan<byte> source, ReadOnlySpan<byte> got)
    {
        double colour = 0, alpha = 0;
        long seen = 0;
        for (int i = 0; i < source.Length; i += 4)
        {
            double d = source[i + 3] - got[i + 3];
            alpha += d * d;
            if (source[i + 3] == 0) continue;
            seen++;
            for (int c = 0; c < 3; c++)
            {
                d = source[i + c] - got[i + c];
                colour += d * d;
            }
        }
        static double Of(double squares, double count) => squares == 0 ? 99 : 10 * Math.Log10(255.0 * 255.0 * count / squares);
        return (Of(colour, 3 * seen), Of(alpha, source.Length / 4));
    }

    private static void DumpAvif(string name, byte[] file, byte[] source, byte[] shown, int w, int h)
    {
        if (OperatingSystem.IsBrowser() || Environment.GetEnvironmentVariable("CODECS_DUMP_DIR") is not { Length: > 0 } folder) return;
        folder = Path.Combine(folder, "avif");
        Directory.CreateDirectory(folder);
        string at = Path.Combine(folder, $"{string.Concat(name.Select(c => char.IsLetterOrDigit(c) ? c : '_'))}_{w}x{h}");
        System.IO.File.WriteAllBytes(at + ".avif", file);
        System.IO.File.WriteAllBytes(at + ".source.rgba", source);
        System.IO.File.WriteAllBytes(at + ".shown.rgba", shown);
    }

    /// <summary>ffmpeg's luma of a stream's pictures, as they are stored.</summary>
    [System.Runtime.Versioning.UnsupportedOSPlatform("browser")]
    /// <summary>The luma of the pictures ffmpeg shows. (A second for each: its output counts in 1/25 s and complains of pictures that are closer together.)</summary>
    private static List<byte[]> FfmpegLuma(byte[] file, string extension, int w, int h, string? map = null) => FfmpegOracle.DecodeVideo(file, extension, "gray", w * h, "setrange=pc,setpts=N/TB", map);

    /// <summary>
    /// Streams without chroma, still pictures, the full range and named colours: our decoder and ffmpeg show the encoder's reconstruction, the headers say what was asked
    /// for, and an encoder that goes from one kind to the other codes each as a new one does.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_MonochromeAndStillPictures_DecodeToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            using var dec = new Av1DecoderGpu(acc);
            using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
            var failures = new List<string>();
            var report = new List<string>();
            var still = new Av1StreamFormat(Monochrome: true, StillPicture: true, FullRange: true);
            var kinds = new (string Name, Av1StreamFormat Format, int Frames)[]
            {
                ("grey still", still, 1), ("colour still", new(false, true, true, (12, 13, 6)), 1), ("grey video", new(true, false, false, (1, 1, 1)), 4), ("grey still again", still, 1),
            };
            foreach (var (w, h) in new[] { (352, 288), (354, 290), (17, 33), (1, 1) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = layouts.GetTileLayout(w, h);
                byte[]? firstStill = null;
                foreach (var (name, format, frames) in kinds)
                {
                    string what = $"{name} {w}x{h}";
                    enc.Format = format;
                    enc.KeyFramesOnly = frames == 1;
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    dec.Reset();
                    for (int f = 0; f < frames; f++)
                    {
                        byte[] y = Av1SmoothPan(w, h, 1, f), u = format.Monochrome ? System.Array.Empty<byte>() : Av1SmoothPan(cw, ch, 2, f), v = format.Monochrome ? u : Av1SmoothPan(cw, ch, 2, f + 40);
                        units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, 60, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, 90, tiles));
                        recons.Add(await enc.ReadReconAsync());
                        double error = LumaMae(recons[f], y, w, h);
                        if (error > 4 && w * h >= 64) failures.Add($"{what} frame {f}: luma MAE {error:F2}");   // (what is left out of a single pixel is worth less than the bits for it)
                        var shown = await dec.DecodePacketAsync(units[f]);
                        if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{what} frame {f}: decodes to another picture than the encoder's reconstruction");
                        else
                        {
                            var said = shown.Format;
                            var (primaries, transfer, matrix) = format.Color ?? (2, 2, 2);
                            if ((said.Monochrome, said.FullRange, said.ColorPrimaries, said.TransferCharacteristics, said.MatrixCoefficients) != (format.Monochrome, format.FullRange, primaries, transfer, matrix))
                                failures.Add($"{what} frame {f}: the stream says {said}");
                            if (format.Monochrome && shown.Planes.AsSpan(w * h).ContainsAnyExcept((byte)128)) failures.Add($"{what} frame {f}: chroma that is not neutral");
                        }
                    }
                    if (!Av1Isobmff.SplitHead(units[0], units[0].Length, out _, out byte[] sequence)) failures.Add($"{what}: no head");
                    else if (Av1SequenceHeaderParser.Parse(sequence.AsSpan(2)).StillPicture != format.StillPicture) failures.Add($"{what}: still_picture is {!format.StillPicture}");
                    if (name == "grey still") firstStill = units[0];
                    else if (name == "grey still again" && !units[0].AsSpan().SequenceEqual(firstStill)) failures.Add($"{what}: {units[0].Length} bytes after other kinds, {firstStill!.Length} other ones before");
                    string ffmpeg = "not run";
                    if (FfmpegOracle.IsAvailable())
                    {
                        var theirs = FfmpegLuma(units.SelectMany(b => b).ToArray(), ".obu", w, h);
                        ffmpeg = $"{theirs.Count} pictures";
                        if (theirs.Count != frames) failures.Add($"{what}: ffmpeg shows {theirs.Count} pictures of {frames}");
                        for (int f = 0; f < Math.Min(frames, theirs.Count); f++)
                            if (!theirs[f].AsSpan().SequenceEqual(recons[f].AsSpan(0, w * h))) failures.Add($"{what} frame {f}: ffmpeg's luma differs");
                    }
                    report.Add($"{what}: {string.Join(" + ", units.Select(b => b.Length))} B, ffmpeg {ffmpeg}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 without chroma: " + string.Join("; ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Y, U and V (or what a matrix has in their place) of a colour, exactly: 1 is the largest value, chroma lies around 0 (but for matrix 0).</summary>
    private static (double Y, double U, double V) AvifExact(double r, double g, double b, int matrix)
    {
        if (matrix == 0) return (g, b, r);
        if (matrix == 8) return ((r + 2 * g + b) / 4, (2 * g - r - b) / 4, (r - b) / 2);
        var (red, blue) = matrix switch { 1 => (0.2126, 0.0722), 9 => (0.2627, 0.0593), _ => (0.299, 0.114) };
        double y = red * r + (1 - red - blue) * g + blue * b;
        return (y, (b - y) / (2 * (1 - blue)), (r - y) / (2 * (1 - red)));
    }

    /// <summary>The planes made of RGBA pixels against exact arithmetic, for every kind of pixels and planes: the nearest value; chroma of what can be seen; a part of a picture, with pixels repeated behind its edge.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_Planes_AreTheNearestValues()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            var kernels = new AvifEncodeKernels(acc);
            await kernels.EnsureKernelsAsync();
            var failures = new List<string>();
            var random = new Random(92);
            const PixelFormat narrow = PixelFormat.Rgba8, wide = PixelFormat.Rgba16;
            const ChromaSampling half = ChromaSampling.Yuv420, full = ChromaSampling.Yuv444;
            foreach (var format in new AvifPlanesFormat[]
            {
                new(narrow), new(narrow, 10, 9, 9, half), new(wide, 10, 1, 1, half), new(wide, 12, 6, 1, full), new(narrow, 8, 6, 1, full), new(narrow, 8, 0, 1, full), new(wide, 12, 0, 1, full),
                new(narrow, 10, 16, 1, full), new(wide, 12, 16, 1, full), new(narrow, 8, 8, 1, half), new(wide, 8, 6, 1, half), new(narrow, 10, 6, 1, ChromaSampling.Yuv422),
            })
                foreach (var (w, h) in new[] { (64, 48), (33, 17), (2, 3), (1, 1) })
                    foreach (int kind in new[] { 0, 1, 2, 3 })   // colours and alpha, opaque colours, greys and alpha, opaque greys
                    {
                        // the planes are of a part of a picture: pixels in front of it, longer rows, and with kind 1 a column and a row more than there are pixels for
                        int bytes = format.Input == wide ? 2 : 1, most = bytes == 2 ? 65535 : 255, stride = w + 3, beyond = kind == 1 && w > 1 ? 1 : 0;
                        const int first = 5;
                        var values = new int[(first + stride * h) * 4];
                        for (int i = 0; i < values.Length; i++) values[i] = random.Next(most + 1);
                        for (int i = 0; i < values.Length; i += 4)
                        {
                            if (kind >= 2) values[i + 1] = values[i + 2] = values[i];
                            values[i + 3] = (kind & 1) != 0 ? most : random.Next(4) switch { 0 => 0, 1 => most, _ => values[i + 3] };
                        }
                        values[4 * first + 3] = (kind & 1) != 0 ? most : most / 30;   // (some transparency also in the smallest one)
                        if (kind < 2) (values[4 * first], values[4 * first + 1]) = (most * 4 / 5, most * 2 / 5);
                        var rgba = new byte[values.Length * bytes];
                        for (int i = 0; i < values.Length; i++)
                        {
                            rgba[i * bytes] = (byte)values[i];
                            if (bytes == 2) rgba[2 * i + 1] = (byte)(values[i] >> 8);
                        }
                        var a = AvifEncodeKernels.Arguments(w, h, format, out long length);
                        (a.First, a.Stride, a.LastX, a.LastY) = (first, stride, w - 1 - beyond, h - 1 - beyond);
                        using var source = DeviceVerify.Upload(acc, rgba);
                        using var planes = DeviceVerify.Poisoned(acc, length);
                        using var found = acc.Allocate1D(new int[1]);
                        kernels.Planes(source.View, planes.View, found.View, a);
                        byte[] got = await DeviceTransfer.DownloadAsync(planes.View, length);
                        int facts = (await found.View.CopyToHostAsync())[0];
                        string what = $"{format.Input}, {format.BitDepth} bits, matrix {format.Matrix}, {format.Chroma}, {w}x{h} kind {kind}";
                        Equal((kind < 2 ? AvifEncodeKernels.Coloured : 0) | ((kind & 1) == 0 ? AvifEncodeKernels.Transparent : 0), facts, $"{what}: found");
                        int top = (1 << format.BitDepth) - 1, middle = format.Matrix == 0 ? 0 : 1 << (format.BitDepth - 1);
                        int Got(int start, int i) => format.BitDepth == 8 ? got[start + i] : got[start + 2 * i] | got[start + 2 * i + 1] << 8;
                        void Near(double exact, int value, string where)
                        {
                            if (Math.Abs(Math.Clamp(exact, 0, top) - value) > 0.50001) failures.Add($"{what} {where}: {value}, exactly {exact:F5}");
                        }
                        double At(int x, int y, int channel) => values[4 * (first + Math.Min(y, a.LastY) * stride + Math.Min(x, a.LastX)) + channel] / (double)most;
                        int Whole(int x, int y, int channel) => (int)Math.Floor(At(x, y, channel) * (top >> 2) + 0.5);   // YCgCo-Re's integers
                        for (int y = 0; y < h; y++)
                            for (int x = 0; x < w; x++)
                            {
                                Near(At(x, y, 3) * top, Got(a.AlphaAt, y * w + x), $"alpha ({x}, {y})");
                                if (format.Matrix != 16)
                                {
                                    Near(AvifExact(At(x, y, 0), At(x, y, 1), At(x, y, 2), format.Matrix).Y * top, Got(0, y * w + x), $"luma ({x}, {y})");
                                    continue;
                                }
                                int co = Whole(x, y, 0) - Whole(x, y, 2), t = Whole(x, y, 2) + (co >> 1), cg = Whole(x, y, 1) - t;
                                var three = (Got(0, y * w + x), Got(a.UAt, y * w + x) - middle, Got(a.VAt, y * w + x) - middle);
                                if (three != (t + (cg >> 1), cg, co)) failures.Add($"{what} ({x}, {y}): {three}, is {(t + (cg >> 1), cg, co)}");
                            }
                        if (format.Matrix == 16) continue;
                        int sx = format.SubsamplingX, sy = format.SubsamplingY, cw = (w + sx) >> sx, ch = (h + sy) >> sy;
                        for (int y = 0; y < ch; y++)
                            for (int x = 0; x < cw; x++)
                            {
                                var pixels = (from dy in Enumerable.Range(0, sy + 1) from dx in Enumerable.Range(0, sx + 1) select (X: Math.Min((x << sx) + dx, w - 1), Y: Math.Min((y << sy) + dy, h - 1))).ToArray();
                                var seen = pixels.Where(p => Math.Floor(At(p.X, p.Y, 3) * top + 0.5) > 0).ToArray();
                                if (seen.Length == 0) seen = pixels;
                                double Mean(int channel) => seen.Average(p => At(p.X, p.Y, channel));
                                var (_, u, v) = AvifExact(Mean(0), Mean(1), Mean(2), format.Matrix);
                                Near(middle + u * top, Got(a.UAt, y * cw + x), $"U ({x}, {y})");
                                Near(middle + v * top, Got(a.VAt, y * cw + x), $"V ({x}, {y})");
                            }
                    }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Still pictures of many kinds: the file says what was asked for, shows the source at the quality, has the AV1 pictures ffmpeg decodes too, and is the same from every
    /// overload and every time.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_StillPictures_ReadBackAsWritten()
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
            byte[] icc = ReadEmbedded(AvifPrefix + "libavif_metadata.icc"), exif = ReadEmbedded(AvifPrefix + "libavif_metadata.exif"), xmp = ReadEmbedded(AvifPrefix + "libavif_metadata.xmp");
            // a TIFF structure of one entry, the orientation 6, and as JPEG has it
            byte[] turned = { (byte)'M', (byte)'M', 0, 42, 0, 0, 0, 8, 0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0 };
            var cases = new List<(string Name, int W, int H, AvifLook Look, AvifEncodeOptions Options, double Least)>
            {
                ("colour", 352, 288, AvifLook.Colour, new(), 32),
                ("soft alpha", 175, 143, AvifLook.SoftEdge, new() { Quality = 60, AlphaQuality = 90 }, 29),
                ("cut out", 130, 97, AvifLook.CutOut, new() { Quality = 85 }, 32),
                ("grey", 200, 120, AvifLook.Grey, new(), 33),
                ("grey with an RGB profile and metadata", 96, 64, AvifLook.Grey, new() { IccProfile = icc, Exif = exif, Xmp = xmp }, 32),
                ("a pixel", 1, 1, AvifLook.Colour, new(), 28),
                ("a row", 17, 1, AvifLook.Colour, new(), 22),
                ("a column with alpha", 1, 18, AvifLook.SoftEdge, new(), 15),
                ("coarsest", 160, 120, AvifLook.Colour, new() { Quality = 0 }, 14),
                ("middle", 160, 120, AvifLook.Colour, new() { Quality = 50 }, 27),
                ("finest", 160, 120, AvifLook.Colour, new() { Quality = 100 }, 38),
                ("Display P3 with a longer EXIF block", 64, 64, AvifLook.Colour, new() { ColorPrimaries = 12, Exif = "Exif\0\0"u8.ToArray().Concat(turned).ToArray() }, 30),
                ("EXIF turn overruled", 64, 40, AvifLook.Colour, new() { Orientation = 1, Exif = turned }, 30),
            };
            for (int k = 2; k <= 8; k++) cases.Add(($"turn {k}", 62, 40, k == 5 ? AvifLook.SoftEdge : AvifLook.Colour, new() { Orientation = k }, 28));
            var lengths = new Dictionary<string, int>();
            foreach (var (name, w, h, look, o, least) in cases)
                try
                {
                    byte[] source = AvifPicture(w, h, 0, look);
                    bool alpha = Enumerable.Range(0, w * h).Any(i => source[4 * i + 3] != 255), grey = look == AvifLook.Grey && o.IccProfile == null;
                    byte[] file = await enc.EncodeAsync(source, w, h, o);
                    lengths[name] = file.Length;
                    int orientation = o.Orientation ?? (o.Exif is { } e && e.AsSpan().EndsWith(turned) ? 6 : 1);
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal(new ImageInfo(ImageFormat.Avif, w, h, alpha, 8, 1, orientation), facts.Info, "info");
                    Equal((grey, false, true, false, 1, 1), (facts.Monochrome, facts.Premultiplied, facts.FullRange, facts.IsSequence, facts.GridColumns, facts.GridRows), "kind");
                    Equal((o.ColorPrimaries, 13, 6), (facts.ColorPrimaries, facts.TransferCharacteristics, facts.MatrixCoefficients), "colours");
                    if (!grey) Equal(ChromaSampling.Yuv420, facts.Chroma, "chroma");
                    var metadata = await dec.ReadMetadataAsync(file);
                    void Same(byte[]? want, byte[]? got, string what)
                    {
                        if (want == null) True(got == null, $"{what} out of nothing");
                        else EqualBytes(want, got ?? System.Array.Empty<byte>(), what);
                    }
                    Same(o.IccProfile, metadata.IccProfile, "ICC");
                    Same(o.Exif is { } x && x.AsSpan().StartsWith("Exif"u8) ? x[6..] : o.Exif, metadata.Exif, "EXIF");
                    Same(o.Xmp, metadata.Xmp, "XMP");
                    byte[] shown = (await dec.DecodeAsync(file)).Pixels;
                    DumpAvif(name, file, source, shown, w, h);
                    var (colours, alphas) = AvifPsnr(source, shown);
                    if (colours < least) failures.Add($"{name}: {colours:F1} dB, at least {least} expected");
                    if (alphas < least) failures.Add($"{name}: alpha {alphas:F1} dB, at least {least} expected");
                    if (look == AvifLook.Grey && Enumerable.Range(0, w * h).Any(i => shown[4 * i] != shown[4 * i + 1] || shown[4 * i] != shown[4 * i + 2])) failures.Add($"{name}: grey came back with a colour");

                    // the AV1 pictures, by ffmpeg
                    string ffmpeg = "not run";
                    if (FfmpegOracle.IsAvailable())
                    {
                        var parts = AvifFile.Read(file);
                        foreach (var item in new[] { parts.Primary!, parts.Alpha })
                        {
                            if (item == null) continue;
                            byte[] stream = parts.Data(item);
                            av1.Reset();
                            var ours = await av1.DecodePacketAsync(stream);
                            byte[] unit = [0x12, 0x00, .. stream];   // an item has no temporal delimiter, and ffmpeg knows an AV1 stream by it
                            var theirs = FfmpegLuma(unit, ".obu", w, h);
                            if (ours == null || theirs.Count != 1 || !theirs[0].AsSpan().SequenceEqual(ours.Planes.AsSpan(0, w * h))) failures.Add($"{name}: item {item.Id}: ffmpeg shows another picture");
                        }
                        ffmpeg = "the same pictures";
                        // the file itself (ffmpeg turns what is to be turned)
                        if (orientation == 1)
                        {
                            av1.Reset();
                            var ours = await av1.DecodePacketAsync(parts.Data(parts.Primary!));
                            var theirs = FfmpegLuma(file, ".avif", w, h);
                            if (theirs.Count != 1 || !theirs[0].AsSpan().SequenceEqual(ours!.Planes.AsSpan(0, w * h))) failures.Add($"{name}: ffmpeg reads another picture from the file");
                        }
                    }
                    report.Add($"{name} {w}x{h} q{o.Quality}: {file.Length} B, {colours:F1} dB{(alpha ? $", alpha {alphas:F1} dB" : "")}, ffmpeg {ffmpeg}");

                    if (name is not ("soft alpha" or "grey" or "colour")) continue;
                    // through views, the output full of other values; one that is too small names the size
                    using var input = DeviceVerify.Upload(acc, source);
                    using var output = DeviceVerify.Poisoned(acc, file.Length);
                    Equal(file.Length, await enc.EncodeAsync(input.View, w, h, output.View, o), "length through views");
                    EqualBytes(file, await DeviceTransfer.DownloadAsync(output.View, file.Length), "file through views");
                    True(file.Length <= AvifEncoderGpu.GetMaxEncodedSize(w, h, 1, o), "GetMaxEncodedSize is smaller than a file");
                    await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(input.View, w, h, output.View.SubView(0, file.Length - 1), o), "an output that is too small");
                    using var other = new AvifEncoderGpu(acc);
                    EqualBytes(file, await other.EncodeAsync(source, w, h, o), "file of a new encoder");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            if (failures.Count == 0) True(lengths["coarsest"] < lengths["middle"] && lengths["middle"] < lengths["finest"], $"bytes by quality: {lengths["coarsest"]}, {lengths["middle"]}, {lengths["finest"]}");

            byte[] small = AvifPicture(8, 8, 0, AvifLook.Colour);
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(small, 8, 9), "too few pixels");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(small, 0, 8), "no width");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(small, 8, 8, new() { Quality = 101 }), "quality 101");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(small, 8, 8, new() { AlphaQuality = -1 }), "alpha quality -1");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(small, 8, 8, new() { Orientation = 9 }), "orientation 9");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF encoder: " + string.Join("; ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Animations: every frame, its time, the repetitions, a new scene in the middle; with alpha that begins late, grey, and of a single frame.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_Animations_ReadBackAsWritten()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new AvifEncoderGpu(acc);
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            var cases = new (string Name, int W, int H, int Frames, Func<int, AvifLook> Look, int Scene, AvifEncodeOptions Options, double Least)[]
            {
                ("forever", 176, 144, 6, _ => AvifLook.Colour, 4, new(), 30),
                ("three times, own delays, late alpha", 131, 99, 5, k => k < 2 ? AvifLook.Colour : AvifLook.SoftEdge, 9, new() { LoopCount = 3, FrameDelaysMs = new[] { 40, 40, 250, 1, 1000 }, Quality = 70 }, 28),
                ("once, grey, turned", 96, 64, 4, _ => AvifLook.Grey, 9, new() { LoopCount = 1, FrameDelayMs = 33, Orientation = 6 }, 30),
                ("one frame", 40, 40, 1, _ => AvifLook.CutOut, 9, new() { LoopCount = 2 }, 28),
            };
            foreach (var (name, w, h, frames, look, scene, o, least) in cases)
                try
                {
                    byte[][] pictures = Enumerable.Range(0, frames).Select(k => AvifPicture(w, h, k < scene ? k : AvifOtherScene + k, look(k))).ToArray();
                    byte[] source = pictures.SelectMany(p => p).ToArray();
                    bool alpha = Enumerable.Range(0, source.Length / 4).Any(i => source[4 * i + 3] != 255);
                    byte[] file = await enc.EncodeAnimationAsync(source, w, h, frames, o);
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal(new ImageInfo(ImageFormat.Avif, w, h, alpha, 8, frames, o.Orientation ?? 1), facts.Info, "info");
                    Equal((true, look(0) == AvifLook.Grey, true), (facts.IsSequence, facts.Monochrome, facts.FullRange), "kind");
                    Equal(o.LoopCount, await dec.ReadLoopCountAsync(file), "plays");
                    int[] delays = o.FrameDelaysMs?.ToArray() ?? Enumerable.Repeat(o.FrameDelayMs, frames).ToArray();
                    Equal(string.Join(",", delays), string.Join(",", (await dec.ReadFramesAsync(file)).Select(f => f.DurationMs)), "delays");
                    var shown = new List<byte[]>();
                    await dec.DecodeFramesAsync(file, (_, image) => { shown.Add(image.Pixels); return Task.CompletedTask; });
                    Equal(frames, shown.Count, "frames");
                    DumpAvif(name, file, source, shown.SelectMany(p => p).ToArray(), w, h);
                    var levels = new List<string>();
                    for (int k = 0; k < frames; k++)
                    {
                        var (colours, alphas) = AvifPsnr(pictures[k], shown[k]);
                        levels.Add(alpha ? $"{colours:F1}/{alphas:F1}" : $"{colours:F1}");
                        if (colours < least || alphas < least) failures.Add($"{name} frame {k}: {colours:F1} dB, alpha {alphas:F1} dB, at least {least} expected");
                    }
                    var parts = AvifFile.Read(file);
                    int keys = parts.ColorTrack!.Samples.Count(s => s.IsSync);
                    if (keys != (scene < frames ? 2 : 1)) failures.Add($"{name}: {keys} key frames");
                    // the picture for readers without animations is the first frame
                    EqualBytes(shown[0], (await dec.DecodeFrameAsync(file, 0)).Pixels, "the first frame alone");
                    EqualBytes(parts.Data(parts.Primary!), parts.ColorTrack.Samples[0].Data, "the still picture is the first frame");
                    string ffmpeg = "not run";
                    if (FfmpegOracle.IsAvailable() && (o.Orientation ?? 1) == 1)
                    {
                        // (its first streams are the still picture and that one's alpha)
                        var theirs = FfmpegLuma(file, ".avif", w, h, alpha ? "0:v:2" : "0:v:1");
                        ffmpeg = $"{theirs.Count} frames";
                        if (theirs.Count != frames) failures.Add($"{name}: ffmpeg shows {theirs.Count} frames of {frames}");
                    }
                    // each frame as a file of its own, against the animation
                    int alone = 0;
                    foreach (byte[] p in pictures) alone += (await enc.EncodeAsync(p, w, h, new AvifEncodeOptions { Quality = o.Quality })).Length;
                    if (frames > 1 && file.Length >= alone) failures.Add($"{name}: {file.Length} B, the frames as files {alone} B");
                    report.Add($"{name} {w}x{h}: {file.Length} B (as files {alone} B), {keys} key frames, {string.Join(' ', levels)} dB, ffmpeg {ffmpeg}");

                    using var input = DeviceVerify.Upload(acc, source);
                    using var output = DeviceVerify.Poisoned(acc, file.Length);
                    Equal(file.Length, await enc.EncodeAnimationAsync(input.View, w, h, frames, output.View, o), "length through views");
                    EqualBytes(file, await DeviceTransfer.DownloadAsync(output.View, file.Length), "file through views");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }

            byte[] two = new byte[2 * 8 * 8 * 4];
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAnimationAsync(two, 8, 8, 3), "too few pictures");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAnimationAsync(two, 8, 8, 0), "no pictures");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAnimationAsync(two, 8, 8, 2, new() { FrameDelaysMs = new[] { 1 } }), "a delay for two frames");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAnimationAsync(two, 8, 8, 2, new() { FrameDelayMs = 0 }), "no delay");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAnimationAsync(two, 8, 8, 2, new() { LoopCount = -1 }), "a negative loop count");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF animations: " + string.Join("; ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1800000, Category = "BrowserOnly,NotOnWebGL")]
    public async Task AvifEncoderGpu_TypedArrays()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            await RunAvifEncoderTypedArraysAsync(acc);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunAvifEncoderTypedArraysAsync(Accelerator acc)
    {
        using var enc = new AvifEncoderGpu(acc);
        const int w = 70, h = 50, frames = 3;
        byte[] source = Enumerable.Range(0, frames).SelectMany(k => AvifPicture(w, h, k, AvifLook.SoftEdge)).ToArray(), first = source[..(w * h * 4)];
        using var js = new Uint8Array(source.Length);
        js.Set(source);
        using var one = new Uint8Array(first.Length);
        one.Set(first);
        using var still = await enc.EncodeAsync(one, w, h);
        EqualBytes(await enc.EncodeAsync(first, w, h), still.ReadBytes(), "still picture");
        using var moving = await enc.EncodeAnimationAsync(js, w, h, frames);
        EqualBytes(await enc.EncodeAnimationAsync(source, w, h, frames), moving.ReadBytes(), "animation");
    }
}

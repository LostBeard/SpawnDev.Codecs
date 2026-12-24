// Tests for JpegEncoderGpu's options: 12 bits, lossless files, arithmetic coding, every sampling, smoothing, scan scripts, quantization tables, RGB, CMYK
// and YCCK files, 16-bit input, metadata.
//
// Truth: files of libjpeg-turbo 3.2.2 (cjpeg, TurboJPEG) and Pillow from the same samples (TestData/JpegEnc, scripts/images/make_jpeg_encoder_fixtures.py).
// The whole file has to be the same, byte for byte. The pictures are computed by the same integer formula here and in the script. What libjpeg-turbo's
// programs cannot be told (another conditioning of the arithmetic coder, some metadata) is checked through our decoder and marker by marker.

using System.Text;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string JpegEncPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.JpegEnc.";

    private sealed record JpegEncoderCase(string Name, string Picture, int Width, int Height, string Input, string Options, string Expected);

    private static List<JpegEncoderCase> JpegEncoderCases()
        => ReadEmbeddedText(JpegEncPrefix + "manifest.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => l.TrimEnd('\r').Split('\t'))
            .Select(f => new JpegEncoderCase(f[0], f[1], int.Parse(f[2]), int.Parse(f[3]), f[4], f[5], f[6])).ToList();

    /// <summary>The script's picture(): four channels of 16 bits.</summary>
    private static ushort[] JpegEncoderPicture(string kind, int w, int h)
    {
        var p = new ushort[w * h * 4];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int c = 0; c < 4; c++)
                {
                    uint n;
                    unchecked
                    {
                        n = (uint)x * 374761393u + (uint)y * 668265263u + (uint)c * 2246822519u + 12345u;
                        n = (n ^ (n >> 13)) * 1274126177u;
                        n ^= n >> 16;
                    }
                    int noise = (int)(n & 0xFFFF);
                    int wave = Math.Abs((x * (3 + c) + y * (2 + 2 * c) + c * 37) % 194 - 97) * 470;
                    int edge = (x / 13 + y / 11 + c) % 3 == 0 ? 15000 : 0;
                    int v = kind switch
                    {
                        "photo" => wave + edge + (noise >> 5),
                        "flat" => (x / 40 + y / 24) % 5 == 0 ? wave : 9000 + 11000 * c,
                        "noise" => noise,
                        "dither" => noise < wave ? 65535 : 0,
                        "even" => 40000,
                        _ => throw new InvalidOperationException(kind),
                    };
                    p[4 * (y * w + x) + c] = (ushort)Math.Min(v, 65535);
                }
        return p;
    }

    /// <summary>The picture as the encoder takes it, and the options of the case.</summary>
    private static (byte[] Input, JpegEncodeOptions Options) JpegEncoderInput(JpegEncoderCase k)
    {
        var o = JpegOptionsOf(k.Options);
        var p = JpegEncoderPicture(k.Picture, k.Width, k.Height);
        string input = k.Input;
        if (input.StartsWith("gray", StringComparison.Ordinal))
        {
            for (int i = 0; i < p.Length; i++) p[i] = p[(i & ~3) + 1];
            input = "rgb" + input[4..];
        }
        bool native = input.EndsWith('n');
        if (native) o = o with { NativeSamples = true, InputFormat = PixelFormat.Rgba16 };
        else if (input == "rgb16") o = o with { InputFormat = PixelFormat.Rgba16 };
        else if (input == "cmyk8") o = o with { InputColors = JpegInputColors.Cmyk };
        else if (input == "ycc8") o = o with { InputColors = JpegInputColors.YCbCr };
        else if (input != "rgb8") throw new InvalidOperationException(input);
        int shift = native ? 16 - int.Parse(input[3..^1]) : input == "rgb16" ? 0 : 8;
        if (o.InputFormat == PixelFormat.Rgba8) return (p.Select(v => (byte)(v >> shift)).ToArray(), o);
        var bytes = new byte[2 * p.Length];
        for (int i = 0; i < p.Length; i++)
        {
            int v = p[i] >> shift;
            bytes[2 * i] = (byte)v;
            bytes[2 * i + 1] = (byte)(v >> 8);
        }
        return (bytes, o);
    }

    /// <summary>The options as the manifest spells them.</summary>
    private static JpegEncodeOptions JpegOptionsOf(string text)
    {
        var o = new JpegEncodeOptions();
        foreach (string part in text.Split(';'))
        {
            var kv = part.Split('=', 2);
            string v = kv.Length > 1 ? kv[1] : "";
            o = kv[0] switch
            {
                "q" => o with { Quality = int.Parse(v) },
                "cq" => o with { ChromaQuality = int.Parse(v) },
                "baseline" => o with { BaselineQuantTables = v != "0" },
                "sub" => o with { Subsampling = v == "gray" ? JpegSubsampling.Gray : Enum.Parse<JpegSubsampling>("Yuv" + v) },
                "f" => o with { SamplingFactors = v.Split(',').Select(s => (s[0] - '0', s[2] - '0')).ToArray() },
                "smooth" => o with { Smoothing = int.Parse(v) },
                "prec" => o with { Precision = int.Parse(v) },
                "opt" => o with { OptimizeHuffman = true },
                "prog" => o with { Progressive = true },
                "arith" => o with { Arithmetic = true },
                "restart" => o with { RestartInterval = int.Parse(v) },
                "rows" => o with { RestartRows = int.Parse(v) },
                "colors" => o with { Colors = v == "rgb" ? JpegFileColors.Rgb : JpegFileColors.Ycck },
                "gray" => o with { Subsampling = JpegSubsampling.Gray },
                "lossless" => o with { Lossless = true, Predictor = v[0] - '0', PointTransform = v.Length > 1 ? int.Parse(v[2..]) : 0 },
                "scans" => o with { Scans = v.Split('/').Select(JpegScanOf).ToArray() },
                "qt" => o with { QuantTables = v.Split(',').Select((most, t) => (IReadOnlyList<int>)Enumerable.Range(0, 64).Select(i => 1 + (i * (t + 3) * 7 + t * 11) % int.Parse(most)).ToArray()).ToArray() },
                "slots" => o with { QuantSlots = v.Split(',').Select(int.Parse).ToArray() },
                "icc" => o with { IccProfile = Enumerable.Range(0, int.Parse(v)).Select(i => (byte)(i * 7 + (i >> 8))).ToArray() },
                _ => throw new InvalidOperationException($"option {kv[0]}"),
            };
        }
        return o;
    }

    private static JpegScan JpegScanOf(string s)
    {
        var parts = s.Split(':');
        var rest = parts[1].Split(',');
        var band = rest[0].Split('-');
        return new JpegScan(parts[0].Split('.').Select(int.Parse).ToArray(), int.Parse(band[0]), int.Parse(band[1]), int.Parse(rest[1]), int.Parse(rest[2]));
    }

    /// <summary>Every case of the manifest that <paramref name="which"/> picks, by one encoder: managed, and through a buffer that is no longer than promised.</summary>
    private async Task RunJpegEncoderCases(string what, int atLeast, Func<JpegEncoderCase, bool> which)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new JpegEncoderGpu(acc);
            var failures = new List<string>();
            var cases = JpegEncoderCases().Where(which).ToList();
            foreach (var k in cases)
            {
                try
                {
                    var (input, options) = JpegEncoderInput(k);
                    byte[] file = await enc.EncodeAsync(input, k.Width, k.Height, options);
                    if (k.Expected == "file")
                    {
                        var diff = CompareBytes(ReadEmbedded(JpegEncPrefix + k.Name + ".jpg"), file);
                        if (diff != null) { failures.Add($"{k.Name}: {diff}"); continue; }
                    }
                    else if ($"{file.Length} {Sha256Hex(file)}" != k.Expected) { failures.Add($"{k.Name}: {file.Length} {Sha256Hex(file)}, expected {k.Expected}"); continue; }

                    // through views: the pixels in a longer buffer, the output no longer than GetMaxEncodedSize, full of other bytes
                    int most = JpegEncoderGpu.GetMaxEncodedSize(k.Width, k.Height, options);
                    using var dIn = acc.Allocate1D<byte>(input.Length + 13);
                    DeviceTransfer.Upload(dIn.View, input);
                    using var dOut = DeviceVerify.Poisoned(acc, most);
                    int length = await enc.EncodeAsync(dIn.View, k.Width, k.Height, dOut.View, options);
                    if (length != file.Length || CompareBytes(file, await DeviceTransfer.DownloadAsync(dOut.View, length)) is not null) failures.Add($"{k.Name}: another file through views");
                }
                catch (Exception e) { failures.Add($"{k.Name}: {e.GetType().Name}: {e.Message}"); }
            }
            True(cases.Count >= atLeast, $"only {cases.Count} cases");
            Console.WriteLine($"[report] {acc.AcceleratorType}: JPEG encoder, {what}: {cases.Count - failures.Count} of {cases.Count} files are libjpeg-turbo's");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private static bool JpegCaseIs(JpegEncoderCase k, params string[] starts) => starts.Any(s => k.Name.StartsWith(s, StringComparison.Ordinal));

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public Task JpegEncoderGpu_SamplingAndSmoothing_ByteIdenticalToLibjpegTurbo()
        => RunJpegEncoderCases("sampling and smoothing", 30, k => JpegCaseIs(k, "sub", "factors", "smooth"));

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public Task JpegEncoderGpu_Lossless_ByteIdenticalToLibjpegTurbo()
        => RunJpegEncoderCases("lossless", 40, k => JpegCaseIs(k, "lossless"));

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public Task JpegEncoderGpu_ArithmeticAndScanScripts_ByteIdenticalToLibjpegTurbo()
        => RunJpegEncoderCases("arithmetic coding and scan scripts", 24, k => JpegCaseIs(k, "arithmetic", "scans", "progressive"));

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public Task JpegEncoderGpu_DepthsColoursAndTables_ByteIdenticalToLibjpegTurbo()
        => RunJpegEncoderCases("depths, colours, quantization tables and profiles", 30, k => !JpegCaseIs(k, "sub", "factors", "smooth", "lossless", "arithmetic", "scans", "progressive"));

    /// <summary>
    /// What libjpeg-turbo's programs have no option for: other conditionings of the arithmetic coder. The coefficients are those of the Huffman file of the same picture, so
    /// the decoder has to show the same pixels. And lossless files give back what went in, in a picture of several launches and work groups.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task JpegEncoderGpu_OwnConditioningAndLossless_DecodeToTheSamePixels()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new JpegEncoderGpu(acc);
            using var dec = new JpegDecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            byte[] pixels = JpegEncoderPicture("photo", 150, 97).Select(v => (byte)(v >> 8)).ToArray();
            foreach (var (progressive, sub) in new[] { (false, JpegSubsampling.Yuv420), (true, JpegSubsampling.Yuv444) })
            {
                var plain = new JpegEncodeOptions { Quality = 93, Subsampling = sub, Progressive = progressive };
                byte[] shown = (await dec.DecodeAsync(await enc.EncodeAsync(pixels, 150, 97, plain))).Pixels;
                foreach (var (luma, chroma) in new (JpegArithmeticConditioning, JpegArithmeticConditioning)[]
                         { (new(0, 0, 1), new(15, 15, 63)), (new(2, 5, 9), new(1, 3, 20)), (new(0, 15, 63), new(4, 4, 2)) })
                {
                    byte[] file = await enc.EncodeAsync(pixels, 150, 97, plain with { Arithmetic = true, LuminanceConditioning = luma, ChrominanceConditioning = chroma });
                    var diff = ComparePixels(shown, (await dec.DecodeAsync(file)).Pixels, 4, 150);
                    if (diff != null) failures.Add($"conditioning {luma}, {chroma}, progressive {progressive}: {diff}");
                    report.Add($"{file.Length} B");
                }
            }

            const int w = 1100, h = 700;
            var deep = JpegEncoderPicture("photo", w, h);
            foreach (var (bits, predictor, rows) in new[] { (8, 4, 0), (12, 7, 16), (16, 1, 1), (16, 6, 0) })
            {
                var input = new byte[deep.Length * 2];
                var expected = new byte[deep.Length * 2];
                for (int i = 0; i < deep.Length; i++)
                {
                    int v = deep[i] >> (16 - bits);
                    input[2 * i] = (byte)v;
                    input[2 * i + 1] = (byte)(v >> 8);
                    if (i % 4 == 3) v = (1 << bits) - 1;
                    expected[2 * i] = (byte)v;
                    expected[2 * i + 1] = (byte)(v >> 8);
                }
                byte[] file = await enc.EncodeAsync(input, w, h, new JpegEncodeOptions { Lossless = true, Precision = bits, Predictor = predictor, RestartRows = rows, InputFormat = PixelFormat.Rgba16, NativeSamples = true });
                var image = await dec.DecodeAsync(file, PixelFormat.Rgba16, new JpegDecodeOptions { NativeSamples = true });
                Equal(bits, image.Info.BitDepth, "bit depth");
                var diff = ComparePixels(expected, image.Pixels, 8, w);
                if (diff != null) failures.Add($"lossless, {bits} bits, predictor {predictor}, {rows} rows: {diff}");
                report.Add($"lossless {bits} bits: {file.Length} B");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: JPEG encoder: {string.Join(", ", report)}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The markers of a JPEG file up to its first scan.</summary>
    private static List<(byte Marker, byte[] Data)> JpegMarkers(byte[] file)
    {
        var found = new List<(byte, byte[])>();
        for (int at = 2; file[at + 1] != 0xDA;)
        {
            Equal(0xFF, (int)file[at], $"a marker at {at}");
            int length = file[at + 2] << 8 | file[at + 3];
            found.Add((file[at + 1], file.AsSpan(at + 4, length - 2).ToArray()));
            at += 2 + length;
        }
        return found;
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task JpegEncoderGpu_Metadata_IsInTheFile_AndWrongOptionsAreRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new JpegEncoderGpu(acc);
            using var dec = new JpegDecoderGpu(acc);
            byte[] pixels = JpegEncoderPicture("photo", 24, 16).Select(v => (byte)(v >> 8)).ToArray();
            // little-endian TIFF: one entry, Orientation = 6
            byte[] exif = [0x49, 0x49, 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0];
            byte[] xmp = Encoding.UTF8.GetBytes("<x:xmpmeta xmlns:x='adobe:ns:meta/'/>"), icc = Enumerable.Range(0, 140000).Select(i => (byte)(i * 31 >> 3)).ToArray();
            var all = new JpegEncodeOptions
            {
                Exif = exif, Xmp = xmp, IccProfile = icc, Comments = ["one", "zwei: ü"], ExtraSegments = [(0xED, [1, 2, 3]), (0xEF, new byte[65533])],
                Density = (300, 299), DensityUnit = JpegDensityUnit.PerInch, AdobeMarker = true,
            };
            byte[] file = await enc.EncodeAsync(pixels, 24, 16, all);
            var markers = JpegMarkers(file);
            Equal("E0 EE E1 E1 E2 E2 E2 FE FE ED EF DB DB C0 C4 C4 C4 C4", string.Join(' ', markers.Select(m => m.Marker.ToString("X2"))), "markers");
            EqualBytes([.. "JFIF\0"u8, 1, 1, 1, 1, 44, 1, 43, 0, 0], markers[0].Data, "JFIF");
            EqualBytes([.. "Adobe"u8, 0, 100, 0, 0, 0, 0, 1], markers[1].Data, "Adobe");
            EqualBytes([.. "Exif\0\0"u8, .. exif], markers[2].Data, "Exif");
            EqualBytes([.. "http://ns.adobe.com/xap/1.0/\0"u8, .. xmp], markers[3].Data, "XMP");
            var parts = markers.Where(m => m.Marker == 0xE2).Select(m => m.Data).ToList();
            for (int i = 0; i < 3; i++) EqualBytes([.. "ICC_PROFILE\0"u8, (byte)(i + 1), 3], parts[i].AsSpan(0, 14).ToArray(), "ICC part");
            EqualBytes(icc, parts.SelectMany(p => p.Skip(14)).ToArray(), "ICC profile");
            Equal("one|zwei: ü", string.Join('|', markers.Where(m => m.Marker == 0xFE).Select(m => Encoding.UTF8.GetString(m.Data))), "comments");
            EqualBytes([1, 2, 3], markers[9].Data, "own segment");
            Equal(65533, markers[10].Data.Length, "largest segment");

            // the pixels are those of the file without all this, turned as the EXIF block says
            byte[] plain = await enc.EncodeAsync(pixels, 24, 16);
            var image = await dec.DecodeAsync(file);
            Equal(6, image.Info.Orientation, "orientation");
            EqualBytes((await dec.DecodeAsync(plain)).Pixels, image.Pixels, "pixels");
            Equal("DB DB C0 C4 C4 C4 C4", string.Join(' ', JpegMarkers(await enc.EncodeAsync(pixels, 24, 16, new() { JfifHeader = false })).Select(m => m.Marker.ToString("X2"))), "no JFIF header");

            async Task Refused<T>(JpegEncodeOptions o, string why) where T : Exception => await ThrowsAsync<T>(() => enc.EncodeAsync(new byte[24 * 16 * 8], 24, 16, o), why);
            await Refused<ArgumentOutOfRangeException>(new() { Precision = 10 }, "10 bits, not lossless");
            await Refused<ArgumentOutOfRangeException>(new() { Precision = 17, Lossless = true }, "17 bits");
            await Refused<ArgumentException>(new() { Lossless = true, Arithmetic = true }, "lossless and arithmetic");
            await Refused<ArgumentException>(new() { Lossless = true, Progressive = true }, "lossless and progressive");
            await Refused<ArgumentException>(new() { Lossless = true, Colors = JpegFileColors.YCbCr }, "a conversion in a lossless file");
            await Refused<ArgumentOutOfRangeException>(new() { Lossless = true, RestartInterval = 25 }, "a restart within a row of a lossless file");
            await Refused<ArgumentOutOfRangeException>(new() { Lossless = true, Predictor = 8 }, "predictor 8");
            await Refused<ArgumentOutOfRangeException>(new() { Lossless = true, PointTransform = 8 }, "point transform of all bits");
            await Refused<ArgumentException>(new() { InputColors = JpegInputColors.Cmyk, Colors = JpegFileColors.Rgb }, "CMYK as RGB");
            await Refused<ArgumentException>(new() { InputColors = JpegInputColors.Cmyk, Subsampling = JpegSubsampling.Gray, Colors = JpegFileColors.Ycck }, "gray YCCK");
            await Refused<ArgumentOutOfRangeException>(new() { SamplingFactors = [(3, 1), (2, 1), (1, 1)] }, "factors that do not divide");
            await Refused<ArgumentOutOfRangeException>(new() { SamplingFactors = [(4, 2), (2, 1), (1, 2)] }, "12 blocks in one scan");
            await Refused<ArgumentOutOfRangeException>(new() { SamplingFactors = [(2, 2)] }, "factors for one of three components");
            await Refused<ArgumentOutOfRangeException>(new() { Smoothing = 101 }, "smoothing 101");
            await Refused<ArgumentOutOfRangeException>(new() { QuantTables = [new int[64]] }, "steps of 0");
            await Refused<ArgumentOutOfRangeException>(new() { QuantSlots = [0, 1, 2] }, "a table that is not there");
            await Refused<ArgumentOutOfRangeException>(new() { Arithmetic = true, LuminanceConditioning = new(3, 2, 5) }, "L above U");
            await Refused<ArgumentException>(new() { Scans = [new([0]), new([1])] }, "a script without the third component");
            await Refused<ArgumentException>(new() { Scans = [new([0, 1, 2]), new([1])] }, "a component twice");
            await Refused<ArgumentException>(new() { Scans = [new([0, 1, 2], 0, 0, 0, 1), new([0, 1], 1, 63, 0, 0)] }, "an AC scan of two components");
            await Refused<ArgumentException>(new() { Scans = [new([0, 1, 2], 0, 0, 0, 2), new([0, 1, 2], 0, 0, 2, 0)] }, "a refinement by two bits");
            await Refused<ArgumentException>(new() { ExifOrientation = 3, Exif = exif }, "orientation and EXIF data");
            await Refused<ArgumentOutOfRangeException>(new() { Exif = [1, 2, 3, 4, 5, 6, 7, 8] }, "EXIF data without its header");
            await Refused<ArgumentOutOfRangeException>(new() { ExtraSegments = [(0xDB, [1])] }, "a segment that is not for applications");
            await Refused<ArgumentException>(new() { Comments = [new string('x', 65534)] }, "a comment that is too long");
            // after all these the encoder still works
            EqualBytes(plain, await enc.EncodeAsync(pixels, 24, 16), "a plain file afterwards");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The largest coefficients there can be: no file may need more than GetMaxEncodedSize promises, and all kinds of files show the same pixels.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task JpegEncoderGpu_WorstCaseNoise_EveryOption_FitsAndDecodes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new JpegEncoderGpu(acc);
            using var dec = new JpegDecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            const int w = 67, h = 45;
            // white noise, and samples that are all either 0 or the largest
            var noise = JpegEncoderPicture("noise", w, h);
            foreach (var (name, picture) in new[] { ("noise", noise), ("extremes", noise.Select(v => (ushort)(v > 32767 ? 65535 : 0)).ToArray()) })
                foreach (int bits in new[] { 8, 12 })
                {
                    var input = new byte[picture.Length * 2];
                    for (int i = 0; i < picture.Length; i++) { input[2 * i] = (byte)picture[i]; input[2 * i + 1] = (byte)(picture[i] >> 8); }
                    byte[]? shown = null;
                    var plain = new JpegEncodeOptions { Quality = 100, Colors = JpegFileColors.Rgb, Precision = bits, InputFormat = PixelFormat.Rgba16 };
                    JpegScan[] slow = Enumerable.Range(0, 14).SelectMany(k => new[] { 0, 1, 2 }.Select(c => k == 0 ? new JpegScan([c], 0, 0, 0, 6) : k < 7 ? new JpegScan([c], 0, 0, 7 - k, 6 - k)
                        : k == 7 ? new JpegScan([c], 1, 63, 0, 6) : new JpegScan([c], 1, 63, 14 - k, 13 - k))).ToArray();
                    foreach (var (kind, o) in new[]
                    {
                        ("sequential", plain), ("optimized", plain with { OptimizeHuffman = true }), ("progressive", plain with { Progressive = true }),
                        ("arithmetic", plain with { Arithmetic = true }), ("arithmetic progressive", plain with { Arithmetic = true, Progressive = true }),
                        ("bit by bit", plain with { Scans = slow }), ("arithmetic, bit by bit", plain with { Scans = slow, Arithmetic = true }),
                        ("restarts", plain with { RestartInterval = 1 }), ("arithmetic restarts", plain with { Arithmetic = true, RestartInterval = 1 }),
                    })
                    {
                        string what = $"{name}, {bits} bits, {kind}";
                        try
                        {
                            int most = JpegEncoderGpu.GetMaxEncodedSize(w, h, o);
                            byte[] file = await enc.EncodeAsync(input, w, h, o);
                            var image = await dec.DecodeAsync(file, PixelFormat.Rgba16, new JpegDecodeOptions { NativeSamples = true });
                            shown ??= image.Pixels;
                            var diff = ComparePixels(shown, image.Pixels, 8, w);
                            if (diff != null) failures.Add($"{what}: other pixels than the sequential file's: {diff}");
                            report.Add($"{what} {file.Length} of {most}");
                        }
                        catch (Exception e) { failures.Add($"{what}: {e.GetType().Name}: {e.Message}"); }
                    }
                }
            Console.WriteLine($"[report] {acc.AcceleratorType}: JPEG encoder, largest files: {string.Join("; ", report)}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// Tests of the PSD / PSB reader. The files and their truth come from scripts/images/make_psd_decoder_fixtures.py: 38 of psd-tools' own test files (Photoshop's and GIMP's;
// MIT licence, psd-tools-LICENSE.txt) and 40 of a small writer for what those do not have. Every sample and every fact about the layers is what psd-tools reads; the
// colours are converted there in whole numbers or double precision and rounded to the nearest value.
//
// Exact, but for Lab and 32 bits a sample: their curve is computed in single precision, a value may be 1 off.

using System.Security.Cryptography;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Psd;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string PsdPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Psd.";

    /// <summary>A folder with more such files (the script's third argument) for PsdDecoderGpu_AFolderOfFiles, or null.</summary>
    private static string? PsdFolder => Environment.GetEnvironmentVariable("CODECS_PSD_DIR");

    private static byte[] ReadPsdPart(string name, string end, string? folder) => folder == null ? ReadEmbedded(PsdPrefix + name + end) : System.IO.File.ReadAllBytes(Path.Combine(folder, name + end));

    private static List<string> PsdFiles()
    {
        var names = typeof(CodecsTestBase).Assembly.GetManifestResourceNames().Where(n => n.StartsWith(PsdPrefix) && n.EndsWith(".psd")).Select(n => n[PsdPrefix.Length..^4]).Order(StringComparer.Ordinal).ToList();
        True(names.Count >= 77, $"only {names.Count} PSD files");
        return names;
    }

    private static byte[] PsdFileBytes(string name, string? folder = null) => ReadPsdPart(name, ".psd", folder);

    private static JsonElement PsdFacts(string name, string? folder = null)
    {
        using var json = JsonDocument.Parse(ReadPsdPart(name, ".json", folder));
        return json.RootElement.Clone();
    }

    /// <summary>The merged picture, then every layer that has pixels.</summary>
    private static byte[] PsdTruth(string name, PixelFormat format, string? folder = null)
    {
        using var zlib = new System.IO.Compression.ZLibStream(new MemoryStream(ReadPsdPart(name, format == PixelFormat.Rgba16 ? ".16.z" : ".8.z", folder)), System.IO.Compression.CompressionMode.Decompress);
        var all = new MemoryStream();
        zlib.CopyTo(all);
        return all.ToArray();
    }

    private static string PsdSha(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();

    /// <summary>What is wrong with a picture, or null.</summary>
    private static string? PsdDifference(ReadOnlySpan<byte> want, ReadOnlySpan<byte> have, PixelFormat format, int width, int allowed)
    {
        if (want.Length != have.Length) return $"{have.Length} bytes, want {want.Length}";
        int each = format == PixelFormat.Rgba16 ? 2 : 1;
        for (int i = 0; i < want.Length / each; i++)
        {
            int a = each == 1 ? want[i] : want[2 * i] | want[2 * i + 1] << 8, b = each == 1 ? have[i] : have[2 * i] | have[2 * i + 1] << 8;
            if (Math.Abs(a - b) > allowed) return $"pixel ({i / 4 % width}, {i / 4 / width}) channel {i & 3}: {b}, want {a}";
        }
        return null;
    }

    private static string? PsdText(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : e.GetString();

    /// <summary>What a file says about itself, against psd-tools.</summary>
    private static void ComparePsdFacts(JsonElement want, PsdFileInfo got, PsdMetadata metadata)
    {
        int depth = want.GetProperty("depth").GetInt32(), alpha = want.GetProperty("alpha").GetInt32();
        Equal(new ImageInfo(ImageFormat.Psd, want.GetProperty("width").GetInt32(), want.GetProperty("height").GetInt32(), alpha >= 0 || want.GetProperty("transparent").GetInt32() >= 0, depth), got.Info, "info");
        Equal(want.GetProperty("version").GetInt32() == 2, got.IsLargeDocument, "large document");
        Equal((PsdColorMode)want.GetProperty("mode").GetInt32(), got.ColorMode, "colour mode");
        Equal(want.GetProperty("channels").GetInt32(), got.ChannelCount, "channels");
        Equal(alpha, got.TransparencyChannel, "transparency channel");
        Equal(want.GetProperty("merged").GetBoolean(), got.HasMergedPicture, "has a merged picture");
        Equal(PsdText(want.GetProperty("icc")), metadata.IccProfile == null ? null : PsdSha(metadata.IccProfile), "ICC");
        Equal(PsdText(want.GetProperty("exif")), metadata.Exif == null ? null : PsdSha(metadata.Exif), "EXIF");
        Equal(PsdText(want.GetProperty("xmp")), metadata.Xmp == null ? null : PsdSha(metadata.Xmp), "XMP");
        if (want.GetProperty("dpi") is { ValueKind: JsonValueKind.Array } dpi) Equal((dpi[0].GetDouble(), dpi[1].GetDouble()), (metadata.DotsPerInchX, metadata.DotsPerInchY), "resolution");
        else Equal((0.0, 0.0), (metadata.DotsPerInchX, metadata.DotsPerInchY), "resolution");
        // (psd-tools keeps one of each number)
        foreach (var id in want.GetProperty("resources").EnumerateArray()) True(metadata.Resources.Any(r => r.Id == id.GetInt32()), $"no resource {id}");

        var layers = want.GetProperty("layers");
        Equal(layers.GetArrayLength(), got.Layers.Count, "layers");
        for (int k = 0; k < got.Layers.Count; k++)
        {
            var (w, g) = (layers[k], got.Layers[k]);
            string at = $"layer {k}: ";
            int Number(string name) => w.GetProperty(name).GetInt32();
            Equal(k, g.Index, at + "index");
            Equal(w.GetProperty("name").GetString(), g.Name, at + "name");
            Equal((Number("left"), Number("top")), (g.Left, g.Top), at + "place");
            bool empty = Number("width") <= 0 || Number("height") <= 0;
            Equal(empty ? (0, 0) : (Number("width"), Number("height")), (g.Width, g.Height), at + "size");
            Equal(w.GetProperty("blend").GetString(), g.BlendKey, at + "blend key");
            Equal(g.BlendKey, PsdFormat.BlendKey(g.Blend), at + "blend mode");
            Equal((Number("opacity"), Number("fill")), ((int)g.Opacity, (int)g.FillOpacity), at + "opacity");
            Equal((Number("clipped") != 0, w.GetProperty("visible").GetBoolean(), w.GetProperty("protected").GetBoolean()), (g.Clipped, g.Visible, g.TransparencyProtected), at + "clipped, visible, protected");
            Equal((PsdLayerKind)Number("kind"), g.Kind, at + "kind");
            // (psd-tools has no place in a group for the layers that end one)
            if (w.GetProperty("group").ValueKind != JsonValueKind.Null) Equal(Number("group"), g.Group, at + "group");
            Equal(Number("id"), g.Id, at + "id");
            Equal(string.Join(",", w.GetProperty("blocks").EnumerateArray().Select(b => b.GetString()).Distinct()), string.Join(",", g.Blocks.Distinct()), at + "blocks");
            var masks = w.GetProperty("masks").EnumerateArray().Select(m => m.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToList();
            var got2 = new[] { g.Mask, g.JoinedMask }.Where(m => m != null).ToList();
            Equal(masks.Count, got2.Count, at + "masks");
            for (int m = 0; m < masks.Count; m++)
            {
                var (a, b) = (masks[m], got2[m]!);
                bool none = a[2] <= 0 || a[3] <= 0;
                EqualInts(new[] { a[0], a[1], none ? 0 : a[2], none ? 0 : a[3], a[4], a[5], a[6], a[7], a[8] },
                    new[] { b.Left, b.Top, b.Width, b.Height, b.DefaultValue, b.RelativeToLayer ? 1 : 0, b.Disabled ? 1 : 0, b.Inverted ? 1 : 0, b.Rendered ? 1 : 0 }, at + $"mask {m}");
            }
            if (w.TryGetProperty("parameters", out var p) && p.ValueKind == JsonValueKind.Array)
            {
                double? Value(int i) => p[i].ValueKind == JsonValueKind.Null ? null : p[i].GetDouble();
                Equal((Value(0), Value(1), Value(2), Value(3)), ((double?)g.Mask!.Density, g.Mask.Feather, (double?)g.Mask.VectorDensity, g.Mask.VectorFeather), at + "mask parameters");
            }
            Equal(string.Join(" ", w.GetProperty("channels").EnumerateArray().Select(c => $"{c[0]}:{c[1]}:{c[2]}")),
                string.Join(" ", g.Channels.Select(c => $"{c.Id}:{(c.Compression == null ? -1 : (int)c.Compression)}:{c.Length}")), at + "channels");
            Equal(w.GetProperty("pixels").GetBoolean(), g.HasPixels, at + "has pixels");
        }
    }

    /// <summary>Facts, both pixel formats of the merged picture and of every layer, and the samples of every channel.</summary>
    private async Task CheckPsdFilesAsync(Func<string, bool> which, string? folder = null)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new PsdDecoderGpu(acc);
            var failures = new List<string>();
            int files = 0, pictures = 0, channels = 0;
            var names = folder == null ? PsdFiles() : Directory.GetFiles(folder, "*.json").Select(p => Path.GetFileNameWithoutExtension(p)).Order(StringComparer.Ordinal).ToList();
            foreach (string name in names.Where(which))
                try
                {
                    files++;
                    byte[] file = PsdFileBytes(name, folder);
                    var want = PsdFacts(name, folder);
                    Equal(ImageFormat.Psd, ImageDecoderGpu.Detect(file.AsSpan(0, Math.Min(file.Length, ImageFormatDetector.SniffLength))), "detected format");
                    var facts = await dec.ReadFileInfoAsync(file);
                    ComparePsdFacts(want, facts, await dec.ReadMetadataAsync(file));
                    Equal(facts.Info, await dec.ReadInfoAsync(file), "info alone");
                    bool real = facts.Info.BitDepth == 32 || facts.ColorMode == PsdColorMode.Lab;
                    foreach (var format in new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 })
                    {
                        int allowed = real ? 1 : 0;
                        byte[] truth = PsdTruth(name, format, folder);
                        var picture = await dec.DecodeAsync(file, format);
                        Equal(facts.Info, picture.Info, "info of the picture");
                        int at = picture.Pixels.Length;
                        pictures++;
                        if (PsdDifference(truth.AsSpan(0, Math.Min(at, truth.Length)), picture.Pixels, format, facts.Info.Width, allowed) is { } d) failures.Add($"{name}: {format}: {d}");
                        var seen = new List<int>();
                        await dec.DecodeLayersAsync(file, (layer, image) =>
                        {
                            seen.Add(layer.Index);
                            pictures++;
                            Equal((layer.Width, layer.Height, layer.HasAlpha), (image.Info.Width, image.Info.Height, image.Info.HasAlpha), $"layer {layer.Index}: info");
                            int n = image.Pixels.Length;
                            if (PsdDifference(truth.AsSpan(at, Math.Min(n, truth.Length - at)), image.Pixels, format, layer.Width, allowed) is { } e) failures.Add($"{name}: {format}: layer {layer.Index}: {e}");
                            at += n;
                            return Task.CompletedTask;
                        }, format: format);
                        Equal(truth.Length, at, "bytes of all pictures");
                        True(seen.SequenceEqual(facts.Layers.Where(l => l.HasPixels).Select(l => l.Index)), $"layers {string.Join(",", seen)}");
                    }
                    async Task Samples(int layer, int channel, string? sha)
                    {
                        if (sha == null)
                        {
                            await ThrowsAsync<ImageDecodeException>(() => dec.DecodeChannelAsync(file, layer, channel), $"layer {layer} channel {channel} without data");
                            return;
                        }
                        channels++;
                        var got = await dec.DecodeChannelAsync(file, layer, channel);
                        Equal((long)got.Width * got.Height * got.BytesPerSample, got.Samples.LongLength, "bytes of a channel");
                        if (PsdSha(got.Samples) != sha) failures.Add($"{name}: layer {layer} channel {channel}: other samples");
                    }
                    int c = 0;
                    foreach (var sha in want.GetProperty("samples").EnumerateArray()) await Samples(-1, c++, sha.GetString());
                    var layers = want.GetProperty("layers");
                    for (int k = 0; k < layers.GetArrayLength(); k++)
                        foreach (var x in layers[k].GetProperty("channels").EnumerateArray()) await Samples(k, x[0].GetInt32(), PsdText(x[3]));
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files} PSD files, {pictures} pictures, {channels} channels, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task PsdDecoderGpu_PhotoshopFiles_AsPsdToolsReadsThem() => CheckPsdFilesAsync(n => !n.StartsWith("made_"));

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task PsdDecoderGpu_EveryCompressionDepthAndVersion() => CheckPsdFilesAsync(n => n.StartsWith("made_v"));

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task PsdDecoderGpu_ColourModes_Layers_Masks_LargePictures() => CheckPsdFilesAsync(n => n.StartsWith("made_") && !n.StartsWith("made_v"));

    /// <summary>All of psd-tools' 648 test files, which are too large for the repository: set CODECS_PSD_DIR to the folder the script made of them.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task PsdDecoderGpu_AFolderOfFiles()
    {
        if (PsdFolder is not { } folder) throw new UnsupportedTestException("CODECS_PSD_DIR is not set.");
        return CheckPsdFilesAsync(_ => true, folder);
    }

    /// <summary>The file on the accelerator, longer than it is, pixels into views of the caller; the same through ImageDecoderGpu.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PsdDecoderGpu_Views_SingleLayers_AndTheImageDecoder()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new PsdDecoderGpu(acc);
            using var any = new ImageDecoderGpu(acc);
            foreach (string name in new[] { "made_layers", "made_v2_16_c3", "made_v1_8_c1", "group_psb" })
            {
                byte[] file = PsdFileBytes(name), truth = PsdTruth(name, PixelFormat.Rgba8);
                using var device = acc.Allocate1D<byte>(file.Length + 300);
                device.View.SubView(0, file.Length).CopyFromCPU(file);
                var facts = await dec.ReadFileInfoAsync(device.View, file.Length);
                ComparePsdFacts(PsdFacts(name), facts, await dec.ReadMetadataAsync(device.View, file.Length));
                Equal(facts.Info, await dec.ReadInfoAsync(device.View, file.Length), $"{name}: info");
                int size = (int)facts.Info.GetPixelBufferSize();
                using var output = acc.Allocate1D<byte>(Math.Max(size, facts.GetLargestLayerSize()) + 64);
                Equal(facts.Info, await dec.DecodeAsync(device.View, file.Length, output.View), $"{name}: info of the picture");
                EqualBytes(truth[..size], await output.View.SubView(0, size).CopyToHostAsync(), $"{name}: merged picture");
                int at = size;
                var offsets = new Dictionary<int, int>();
                await dec.DecodeLayersAsync(device.View, file.Length, output.View, async layer =>
                {
                    int n = (int)layer.GetPixelBufferSize();
                    offsets[layer.Index] = at;
                    EqualBytes(truth[at..(at + n)], await output.View.SubView(0, n).CopyToHostAsync(), $"{name}: layer {layer.Index}");
                    at += n;
                });
                // one alone, of either way in, and only some of them
                int last = offsets.Keys.Max();
                var alone = await dec.DecodeLayerAsync(device.View, file.Length, last, output.View);
                EqualBytes(truth[offsets[last]..(offsets[last] + (int)alone.GetPixelBufferSize())], await output.View.SubView(0, alone.GetPixelBufferSize()).CopyToHostAsync(), $"{name}: layer {last} alone");
                EqualBytes(truth[offsets[last]..(offsets[last] + (int)alone.GetPixelBufferSize())], (await dec.DecodeLayerAsync(file, last)).Pixels, $"{name}: layer {last} alone, managed");
                var some = new List<int>();
                await dec.DecodeLayersAsync(file, (layer, _) => { some.Add(layer.Index); return Task.CompletedTask; }, l => l.Index % 2 == 0);
                True(some.SequenceEqual(offsets.Keys.Where(k => k % 2 == 0)), $"{name}: wanted layers {string.Join(",", some)}");
                var channel = facts.Layers[last].Channels.Last(c => c.Length > 2);
                var samples = await dec.DecodeChannelAsync(file, last, channel.Id);
                var (cw, ch) = await dec.DecodeChannelAsync(device.View, file.Length, last, channel.Id, output.View);
                Equal((samples.Width, samples.Height), (cw, ch), $"{name}: size of a channel");
                EqualBytes(samples.Samples, await output.View.SubView(0, samples.Samples.Length).CopyToHostAsync(), $"{name}: channel {channel.Id} of layer {last}");

                Equal(facts.Info, await any.ReadInfoAsync(file), $"{name}: ImageDecoderGpu info");
                EqualBytes(truth[..size], (await any.DecodeAsync(file)).Pixels, $"{name}: ImageDecoderGpu");
                Equal(facts.Info, await any.DecodeAsync(device.View, file.Length, output.View), $"{name}: ImageDecoderGpu info of the picture");
                EqualBytes(truth[..size], await output.View.SubView(0, size).CopyToHostAsync(), $"{name}: ImageDecoderGpu, views");
                Equal(1, (await any.ReadFramesAsync(device.View, file.Length)).Length, $"{name}: frames");
                Equal(1, await any.ReadPlayCountAsync(file), $"{name}: plays");
                int frames = 0;
                await any.DecodeFramesAsync(file, (_, image) => { frames++; EqualBytes(truth[..size], image.Pixels, $"{name}: frame"); return Task.CompletedTask; });
                Equal(1, frames, $"{name}: frames of the pass");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What PsdEncoderGpu writes comes back: every layer with its facts, and the merged picture with the alpha it had.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PsdDecoderGpu_ReadsWhatThePsdEncoderWrites()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PsdEncoderGpu(acc);
            using var dec = new PsdDecoderGpu(acc);
            const int w = 90, h = 61;
            var modes = Enum.GetValues<PsdBlendMode>().Where(m => m is not (PsdBlendMode.GrainExtract or PsdBlendMode.GrainMerge or PsdBlendMode.PassThrough)).ToArray();
            var layers = modes.Select((m, i) => new PsdLayer
            {
                Name = $"Ebene {i} \u00e4\u4e2d", Left = i * 3 - 20, Top = 30 - i * 2, Width = 1 + i * 5 % 37, Height = 1 + i * 7 % 23, Blend = m, Opacity = (byte)(255 - i), Visible = i % 3 != 0,
                Rgba = PsdPixels(1 + i * 5 % 37, 1 + i * 7 % 23, i, i % 3),
            }).ToArray();
            foreach (bool alpha in new[] { false, true })
                foreach (bool some in new[] { true, false })
                {
                    byte[] composite = CompositeOf(w, h, 5);
                    // whole and no opacity: only those colours survive the white below exactly
                    if (alpha) for (int i = 0; i < w * h; i++) composite[4 * i + 3] = (byte)(i % 7 < 3 ? 0 : 255);
                    byte[] file = await enc.EncodeAsync(new PsdDocument { Width = w, Height = h, Layers = some ? layers : System.Array.Empty<PsdLayer>(), Composite = new PsdComposite { Rgba = composite, HasAlpha = alpha } });
                    string what = $"alpha {alpha}, layers {some}: ";
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal(alpha ? 3 : -1, facts.TransparencyChannel, what + "transparency channel");
                    Equal(some ? layers.Length : 0, facts.Layers.Count, what + "layers");
                    var merged = await dec.DecodeAsync(file);
                    for (int i = 0; i < w * h; i++)
                    {
                        int a = alpha ? composite[4 * i + 3] : 255;
                        Equal(a, merged.Pixels[4 * i + 3], what + $"alpha of pixel {i}");
                        for (int c = 0; c < 3 && a != 0; c++) Equal(composite[4 * i + c], merged.Pixels[4 * i + c], what + $"pixel {i} channel {c}");
                    }
                    int next = 0;
                    await dec.DecodeLayersAsync(file, (g, image) =>
                    {
                        var l = layers[next++];
                        Equal((l.Name, l.Left, l.Top, l.Width, l.Height, l.Blend, l.Opacity, l.Visible), (g.Name, g.Left, g.Top, g.Width, g.Height, g.Blend, g.Opacity, g.Visible), what + $"layer {g.Index}");
                        EqualBytes(l.Rgba.ToArray(), image.Pixels, what + $"pixels of layer {g.Index}");
                        return Task.CompletedTask;
                    });
                    Equal(facts.Layers.Count, next, what + "layers of the pass");
                }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Files cut at many places and files with changed bytes are read or refused as damaged, in no other way; so are wrong arguments.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PsdDecoderGpu_DamagedFiles_AreRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new PsdDecoderGpu(acc);
            var random = new Random(1988);
            int refused = 0, read = 0;
            async Task Try(string name, byte[] bad, bool pixels)
            {
                try
                {
                    var facts = await dec.ReadFileInfoAsync(bad);
                    await dec.ReadMetadataAsync(bad);
                    // (a changed size may ask for gigabytes; that is not what this is about)
                    if (pixels && (long)facts.Info.Width * facts.Info.Height < 1 << 20)
                    {
                        await dec.DecodeAsync(bad);
                        await dec.DecodeLayersAsync(bad, (_, _) => Task.CompletedTask, l => l.Index < 3 && (long)l.Width * l.Height < 1 << 20);
                    }
                    read++;
                }
                catch (ImageDecodeException) { refused++; }
                catch (Exception e) { throw new Exception($"{name}: {Cause(e)}", e); }
            }
            foreach (string name in new[] { "made_layers", "made_v1_8_c1", "made_v2_16_c3", "made_v1_32_c2", "made_indexed", "16bit5x5_psb", "mask-vector-density" })
            {
                byte[] good = PsdFileBytes(name);
                for (int k = 0; k < 300; k++) await Try($"{name} cut {k}", good.AsSpan(0, 1 + random.Next(good.Length - 1)).ToArray(), k < 12);
                for (int k = 0; k < 300; k++)
                {
                    byte[] bad = (byte[])good.Clone();
                    for (int n = k % 3; n >= 0; n--) bad[random.Next(bad.Length)] = (byte)(k % 2 == 0 ? random.Next(256) : k % 4 == 1 ? 255 : 0);
                    await Try($"{name} changed {k}", bad, k < 25);
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: damaged PSD files: {refused} refused, {read} read");
            True(refused > 500 && read > 300, $"{refused} refused, {read} read");

            // the samples alone: run lengths that lead out of the channel, a zlib stream with another checksum or too few bytes
            async Task Refused(string what, byte[] bad) => await ThrowsAsync<ImageDecodeException>(() => dec.DecodeAsync(bad), what);
            byte[] rle = PsdFileBytes("made_gray_alpha_8");
            int merged = await MergedAt(rle);
            rle[merged] = 0x7f;
            await Refused("a row of 32 KB in a small file", rle);
            byte[] zip = PsdFileBytes("made_v1_8_c2");
            zip[^1] ^= 1;
            await Refused("wrong Adler-32", zip);
            byte[] small = PsdFileBytes("made_v1_8_c2");
            small[17]--;     // one row less than the stream has
            await Refused("a stream of more bytes than the picture", small);
            byte[] raw = PsdFileBytes("made_v1_8_c0");
            await Refused("no compression, one byte short", raw[..^1]);
            async Task<int> MergedAt(byte[] file)
            {
                // the merged picture of this file is run lengths: two channels of 9 rows, a list of 36 bytes in front
                var facts = await dec.ReadFileInfoAsync(file);
                Equal((65, 9, 2), (facts.Info.Width, facts.Info.Height, facts.ChannelCount), "the file for the damaged run lengths");
                return 26 + 4 + 4 + 4 + 2;
            }

            byte[] ok = PsdFileBytes("made_layers");
            var info = await dec.ReadFileInfoAsync(ok);
            int without = info.Layers.First(l => !l.HasPixels).Index;
            await ThrowsAsync<ImageDecodeException>(() => dec.DecodeLayerAsync(ok, without), "a layer without pixels");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeLayerAsync(ok, info.Layers.Count), "a layer that is not there");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeChannelAsync(ok, -1, info.ChannelCount), "a channel that is not there");
            await ThrowsAsync<ImageDecodeException>(() => dec.DecodeChannelAsync(ok, 0, -2), "a mask that is not there");
            await ThrowsAsync<ArgumentException>(() => dec.DecodeAsync(ReadOnlyMemory<byte>.Empty), "no file");
            using var tiny = acc.Allocate1D<byte>(64);
            using var device = acc.Allocate1D<byte>(ok.Length);
            device.View.CopyFromCPU(ok);
            await ThrowsAsync<ArgumentException>(() => dec.DecodeAsync(device.View, ok.Length, tiny.View), "too little room");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeAsync(device.View, ok.Length + 1, tiny.View), "a file longer than its view");
            // and after all that the decoder still works
            EqualBytes(PsdTruth("made_layers", PixelFormat.Rgba8)[..(int)info.Info.GetPixelBufferSize()], (await dec.DecodeAsync(ok)).Pixels, "after the damaged files");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "BrowserOnly,NotOnWebGL")]
    public async Task PsdDecoderGpu_TypedArrays()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            await RunPsdTypedArraysAsync(acc);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunPsdTypedArraysAsync(Accelerator acc)
    {
        using var dec = new PsdDecoderGpu(acc);
        using var any = new ImageDecoderGpu(acc);
        foreach (string name in new[] { "made_layers", "made_v2_16_c3", "made_v1_8_c1", "group_psb" })
        {
            byte[] file = PsdFileBytes(name), truth = PsdTruth(name, PixelFormat.Rgba8);
            using var whole = new Uint8Array(file.Length + 40);
            whole.Set(file, 24);
            using var js = whole.SubArray(24, 24 + file.Length);     // a part of a longer buffer
            var facts = await dec.ReadFileInfoAsync(js);
            ComparePsdFacts(PsdFacts(name), facts, await dec.ReadMetadataAsync(js));
            Equal(facts.Info, await dec.ReadInfoAsync(js), $"{name}: info");
            int at = (int)facts.Info.GetPixelBufferSize(), last = -1, lastAt = 0, lastSize = 0;
            using (var merged = await dec.DecodeAsync(js)) EqualBytes(truth[..at], merged.Pixels.ReadBytes(), $"{name}: merged picture");
            using (var merged = await any.DecodeAsync(js)) EqualBytes(truth[..at], merged.Pixels.ReadBytes(), $"{name}: ImageDecoderGpu");
            await dec.DecodeLayersAsync(js, (layer, image) =>
            {
                using (image)
                {
                    byte[] got = image.Pixels.ReadBytes();
                    EqualBytes(truth[at..(at + got.Length)], got, $"{name}: layer {layer.Index}");
                    (last, lastAt, lastSize) = (layer.Index, at, got.Length);
                    at += got.Length;
                }
                return Task.CompletedTask;
            });
            Equal(truth.Length, at, $"{name}: bytes of all pictures");
            using var alone = await dec.DecodeLayerAsync(js, last);
            EqualBytes(truth[lastAt..(lastAt + lastSize)], alone.Pixels.ReadBytes(), $"{name}: layer {last} alone");
        }
    }
}

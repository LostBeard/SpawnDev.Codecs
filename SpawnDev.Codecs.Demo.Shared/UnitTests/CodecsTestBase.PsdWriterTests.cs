// The PSD writer's variants (PsdEncoderGpu): PSD and PSB, 8, 16 and 32 bits, every colour mode, every compression, masks, groups, further channels, metadata.
//
// Every document is turned into a list of lines that say what its file has to hold: the facts, and the SHA-256 of every channel's samples computed here from the
// document. PsdDecoderGpu, which reads all of psd-tools' test files as psd-tools does, has to give the same lines. With CODECS_DUMP_DIR set (desktop runs) every
// file is written to its folder "psd" with its lines, for scripts/images/check_psd_files.py: there psd-tools itself has to give the same lines.

using System.Globalization;
using System.Text;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Psd;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Slopes, boxes of one colour and rows of noise, <paramref name="components"/> samples a pixel; the last of several is transparency with whole, half and no opacity.</summary>
    private static byte[] PsdSamples(int w, int h, int components, int depth, int seed)
    {
        var random = new Random(seed);
        int each = Math.Max(1, depth / 8);
        var o = new byte[w * h * components * each];
        for (int y = 0, i = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int c = 0; c < components; c++, i += each)
                {
                    bool alpha = components > 1 && c == components - 1;
                    int v = y % 7 == 3 ? random.Next(65536) : (x / 9 + y / 5) % 3 == 0 ? (seed * 4099 + c * 9001) & 0xffff : (x * (c + 1) * 655 + y * 211) & 0xffff;
                    int part = (x / 5 + y / 4 + seed) % 3;
                    if (alpha && part < 2) v = part == 0 ? 65535 : 0;
                    if (depth <= 8) o[i] = (byte)(v >> 8);
                    else if (depth == 16) BitConverter.TryWriteBytes(o.AsSpan(i), (ushort)v);
                    // (numbers whose place over white has no rounding: up to 4 in steps of 1/256, opacity 0, 1/2, 1)
                    else BitConverter.TryWriteBytes(o.AsSpan(i), alpha ? v == 65535 ? 1f : v == 0 ? 0f : 0.5f : (v >> 6) / 256f);
                }
        return o;
    }

    /// <summary>The samples of one plane as DecodeChannelAsync gives them: component <paramref name="c"/> of every pixel, laid over white by component <paramref name="alpha"/> if that is one.</summary>
    private static byte[] PsdPlane(ReadOnlyMemory<byte> pixels, int components, int c, int depth, int alpha = -1)
    {
        int each = Math.Max(1, depth / 8), n = pixels.Length / (components * each);
        var s = pixels.Span;
        var o = new byte[n * each];
        for (int i = 0; i < n; i++)
        {
            int at = i * components * each;
            var v = s.Slice(at + c * each, each);
            var a = alpha < 0 || alpha == c ? default : s.Slice(at + alpha * each, each);
            if (depth == 1) o[i] = (byte)(v[0] < 128 ? 0 : 255);
            else if (a.IsEmpty) v.CopyTo(o.AsSpan(i * each));
            else if (depth == 8) o[i] = (byte)((v[0] * a[0] + 255 * (255 - a[0]) + 127) / 255);
            else if (depth == 16)
            {
                long x = BitConverter.ToUInt16(v), t = BitConverter.ToUInt16(a);
                BitConverter.TryWriteBytes(o.AsSpan(i * 2), (ushort)((x * t + 65535 * (65535 - t) + 32767) / 65535));
            }
            else
            {
                float t = BitConverter.ToSingle(a);
                BitConverter.TryWriteBytes(o.AsSpan(i * 4), BitConverter.ToSingle(v) * t + (1 - t));
            }
        }
        return o;
    }

    private static int PsdColours(PsdColorMode mode) => mode switch { PsdColorMode.Rgb or PsdColorMode.Lab => 3, PsdColorMode.Cmyk => 4, PsdColorMode.Multichannel => 0, _ => 1 };

    private static readonly int[] PsdOwnResources = { 1005, 1006, 1039, 1045, 1046, 1047, 1053, 1058, 1060, 1077 };

    private static string PsdNumber(double? v) => v is { } n ? n.ToString("G6", CultureInfo.InvariantCulture) : "-";

    private static string PsdMaskLine(PsdMaskInfo m) =>
        $"{m.Left},{m.Top} {m.Width}x{m.Height} outside {m.DefaultValue} relative {(m.RelativeToLayer ? 1 : 0)} off {(m.Disabled ? 1 : 0)} inverted {(m.Inverted ? 1 : 0)} rendered {(m.Rendered ? 1 : 0)}";

    private static string PsdNames(IEnumerable<string> names) => "channel names " + string.Join("|", names);

    /// <summary>What the file of a document has to say and hold. Lines that begin with "* " are for psd-tools only.</summary>
    private static List<string> PsdExpected(PsdDocument d)
    {
        int depth = d.ColorMode == PsdColorMode.Bitmap ? 1 : d.BitDepth, colours = PsdColours(d.ColorMode);
        bool layered = d.ColorMode is not (PsdColorMode.Bitmap or PsdColorMode.Indexed), transparent = d.Composite.HasAlpha;
        int channels = colours + (transparent ? 1 : 0) + d.Channels.Count;
        var lines = new List<string>
        {
            $"version {(d.LargeDocument ? 2 : 1)} mode {(int)d.ColorMode} depth {depth} {d.Width}x{d.Height} channels {channels} transparency {(transparent ? colours : -1)}",
            $"dpi {PsdNumber(d.DotsPerInch)}",
            $"icc {(d.IccProfile == null ? "-" : PsdSha(d.IccProfile))} exif {(d.Exif == null ? "-" : PsdSha(d.Exif))} xmp {(d.Xmp == null ? "-" : PsdSha(d.Xmp))}",
            PsdNames((transparent ? new[] { "Transparency" } : System.Array.Empty<string>()).Concat(d.Channels.Select(c => c.Name))),
        };
        foreach (var r in d.Resources.Where(r => !PsdOwnResources.Contains(r.Id)).OrderBy(r => r.Id)) lines.Add($"resource {r.Id} '{r.Name}' {PsdSha(r.Data)}");
        if (d.ColorMode == PsdColorMode.Indexed)
        {
            var table = new byte[768];
            for (int i = 0; i < d.Palette.Length; i++) table[i % 3 * 256 + i / 3] = d.Palette.Span[i];
            lines.Add($"* palette {PsdSha(table)} of {d.Palette.Length / 3} transparent {d.TransparentIndex ?? -1}");
        }
        if (d.ColorModeData != null) lines.Add($"* colour mode data {PsdSha(d.ColorModeData)}");
        foreach (var b in d.Blocks) lines.Add($"* document block {b.Key} {PsdSha(b.Data)}");
        if (d.ColorMode != PsdColorMode.Multichannel)
        {
            var pixels = d.Composite.Samples.IsEmpty ? d.Composite.Rgba : d.Composite.Samples;
            for (int c = 0; c < colours + (transparent ? 1 : 0); c++)
                lines.Add($"merged {c}: {PsdSha(PsdPlane(pixels, layered ? colours + 1 : 1, c, depth, transparent && d.ColorMode is (PsdColorMode.Rgb or PsdColorMode.Grayscale) ? colours : -1))}");
        }
        for (int c = 0; c < d.Channels.Count; c++) lines.Add($"merged {channels - d.Channels.Count + c}: {PsdSha(d.Channels[c].Samples.ToArray())}");
        var groups = new int[d.Layers.Count];
        var open = new Stack<int>();
        for (int k = d.Layers.Count - 1; k >= 0; k--)
        {
            groups[k] = open.Count > 0 ? open.Peek() : -1;
            if (d.Layers[k].Kind == PsdLayerKind.GroupEnd) open.Pop();
            else if (d.Layers[k].Kind != PsdLayerKind.Layer) open.Push(k);
        }
        for (int k = 0; k < d.Layers.Count; k++)
        {
            var l = d.Layers[k];
            lines.Add($"layer {k}: '{l.Name}' at {l.Left},{l.Top} {l.Width}x{l.Height} {PsdFormat.BlendKey(l.Blend)} opacity {l.Opacity} fill {l.FillOpacity} clipped {(l.Clipped ? 1 : 0)} "
                + $"visible {(l.Visible ? 1 : 0)} protected {(l.TransparencyProtected ? 1 : 0)} kind {(int)l.Kind} group {groups[k]} id {l.Id ?? -1}");
            foreach (var b in l.Blocks) lines.Add($"* layer {k} block {b.Key} {PsdSha(b.Data.Concat(new byte[b.Data.Length & 1]).ToArray())}");
            if (l.Mask is { } m)
            {
                lines.Add($"layer {k} mask {PsdMaskLine(m.Info)}");
                if (l.JoinedMask is { } j) lines.Add($"layer {k} joined mask {PsdMaskLine(j.Info)}");
                lines.Add($"layer {k} density {PsdNumber(m.Info.Density)} feather {PsdNumber(m.Info.Feather)} vector {PsdNumber(m.Info.VectorDensity)} {PsdNumber(m.Info.VectorFeather)}");
            }
            var pixels = l.Samples.IsEmpty ? l.Rgba : l.Samples;
            for (int c = l.HasAlpha || l.Width == 0 ? -1 : 0; c < colours; c++) lines.Add($"layer {k} channel {c}: {(l.Width == 0 ? "none" : PsdSha(PsdPlane(pixels, colours + 1, c < 0 ? colours : c, depth)))}");
            if (l.Mask != null) lines.Add($"layer {k} channel -2: {(l.Mask.Info.Width == 0 ? "none" : PsdSha(l.Mask.Samples.ToArray()))}");
            if (l.JoinedMask != null) lines.Add($"layer {k} channel -3: {(l.JoinedMask.Info.Width == 0 ? "none" : PsdSha(l.JoinedMask.Samples.ToArray()))}");
        }
        return lines;
    }

    /// <summary>What <see cref="PsdDecoderGpu"/> reads, in the lines of <see cref="PsdExpected"/>.</summary>
    private static async Task<List<string>> PsdReadAsync(PsdDecoderGpu dec, byte[] file)
    {
        var f = await dec.ReadFileInfoAsync(file);
        var data = await dec.ReadMetadataAsync(file);
        var lines = new List<string>
        {
            $"version {(f.IsLargeDocument ? 2 : 1)} mode {(int)f.ColorMode} depth {f.Info.BitDepth} {f.Info.Width}x{f.Info.Height} channels {f.ChannelCount} transparency {f.TransparencyChannel}",
            $"dpi {PsdNumber(data.DotsPerInchX)}",
            $"icc {(data.IccProfile == null ? "-" : PsdSha(data.IccProfile))} exif {(data.Exif == null ? "-" : PsdSha(data.Exif))} xmp {(data.Xmp == null ? "-" : PsdSha(data.Xmp))}",
        };
        var names = new List<string>();
        if (data.Resources.FirstOrDefault(r => r.Id == 1045)?.Data is { } packed)
            for (int p = 0; p + 4 <= packed.Length;)
            {
                int n = packed[p] << 24 | packed[p + 1] << 16 | packed[p + 2] << 8 | packed[p + 3];
                names.Add(Encoding.BigEndianUnicode.GetString(packed, p + 4, 2 * (n - 1)));
                p += 4 + 2 * n;
            }
        lines.Add(PsdNames(names));
        foreach (var r in data.Resources.Where(r => !PsdOwnResources.Contains(r.Id)).OrderBy(r => r.Id)) lines.Add($"resource {r.Id} '{r.Name}' {PsdSha(r.Data)}");
        for (int c = 0; c < f.ChannelCount; c++) lines.Add($"merged {c}: {PsdSha((await dec.DecodeChannelAsync(file, -1, c)).Samples)}");
        for (int k = 0; k < f.Layers.Count; k++)
        {
            var l = f.Layers[k];
            lines.Add($"layer {k}: '{l.Name}' at {l.Left},{l.Top} {l.Width}x{l.Height} {l.BlendKey} opacity {l.Opacity} fill {l.FillOpacity} clipped {(l.Clipped ? 1 : 0)} "
                + $"visible {(l.Visible ? 1 : 0)} protected {(l.TransparencyProtected ? 1 : 0)} kind {(int)l.Kind} group {l.Group} id {l.Id}");
            if (l.Mask is { } m)
            {
                lines.Add($"layer {k} mask {PsdMaskLine(m)}");
                if (l.JoinedMask is { } j) lines.Add($"layer {k} joined mask {PsdMaskLine(j)}");
                lines.Add($"layer {k} density {PsdNumber(m.Density)} feather {PsdNumber(m.Feather)} vector {PsdNumber(m.VectorDensity)} {PsdNumber(m.VectorFeather)}");
            }
            foreach (var c in l.Channels) lines.Add($"layer {k} channel {c.Id}: {(c.Length <= 2 ? "none" : PsdSha((await dec.DecodeChannelAsync(file, k, c.Id)).Samples))}");
        }
        return lines;
    }

    private static PsdMask PsdMaskOf(PsdMaskInfo info, int depth, int seed) => new() { Info = info, Samples = PsdSamples(info.Width, info.Height, 1, depth, seed) };

    /// <summary>A document with everything a layer can have, in the given mode.</summary>
    private static PsdDocument PsdVariant(PsdColorMode mode, int depth, bool large, PsdCompression? layers, PsdCompression? merged, int seed)
    {
        const int w = 37, h = 23;
        int samples = PsdColours(mode) + 1;
        PsdLayer Layer(string name, int left, int top, int width, int height) =>
            new() { Name = name, Left = left, Top = top, Width = width, Height = height, Samples = PsdSamples(width, height, samples, depth, seed + 31 * width + height) };
        return new PsdDocument
        {
            Width = w, Height = h, ColorMode = mode, BitDepth = depth, LargeDocument = large, LayerCompression = layers, CompositeCompression = merged, CompressionLevel = seed % 5,
            DotsPerInch = 299.5,
            Layers = new[]
            {
                Layer("Background", 0, 0, w, h) with { HasAlpha = false, TransparencyProtected = true, Id = 1 },
                new PsdLayer { Name = "</Layer group>", Kind = PsdLayerKind.GroupEnd },
                Layer("Ünïcødé 層 \U0001f642", -5, 7, 11, 40) with
                {
                    Blend = PsdBlendMode.LinearBurn, Opacity = 200, FillOpacity = 77, Id = 42,
                    Mask = PsdMaskOf(new PsdMaskInfo(-3, 2, 9, 14, 255, false, true, false, false) { Density = 128, Feather = 2.25, VectorDensity = 64, VectorFeather = 0.75 }, depth, seed + 5),
                },
                new PsdLayer { Name = "</Layer group>", Kind = PsdLayerKind.GroupEnd },
                Layer("one pixel", 36, 22, 1, 1) with { Clipped = true, Visible = false },
                new PsdLayer { Name = "closed", Kind = PsdLayerKind.ClosedGroup, Blend = PsdBlendMode.Multiply, Opacity = 99, Id = 7 },
                new PsdLayer { Name = "Gruppe ä", Kind = PsdLayerKind.OpenGroup, Blend = PsdBlendMode.PassThrough, Mask = PsdMaskOf(new PsdMaskInfo(3, 2, 8, 5, 0, true, false, true, false), depth, seed + 6) },
                Layer("two masks", 4, 4, 65, 3) with
                {
                    Mask = PsdMaskOf(new PsdMaskInfo(0, 0, 7, 3, 0, false, false, false, true) { Density = 0 }, depth, seed + 7),
                    JoinedMask = PsdMaskOf(new PsdMaskInfo(2, 1, 6, 7, 255, false, false, false, true), depth, seed + 8),
                },
                new PsdLayer { Name = "adjustment", Blocks = new[] { new PsdBlock("levl", new byte[632]), new PsdBlock("ZZZZ", "abc"u8.ToArray()) }, Mask = new PsdMask { Info = new PsdMaskInfo(0, 0, 0, 0, 255, false, false, false, false) } },
            },
            Composite = new PsdComposite { Samples = PsdSamples(w, h, samples, depth, seed + 1), HasAlpha = seed % 2 == 0 },
            Channels = seed % 3 != 0 ? System.Array.Empty<PsdExtraChannel>() : new[]
            {
                new PsdExtraChannel { Name = "Auswahl ß", Samples = PsdSamples(w, h, 1, depth, seed + 2) },
                new PsdExtraChannel { Name = "gold", Samples = PsdSamples(w, h, 1, depth, seed + 3), Kind = PsdChannelKind.Spot, ColorSpace = 2, Color = new ushort[] { 40000, 45000, 20000, 65535 }, Opacity = 100 },
            },
        };
    }

    /// <summary>Encodes, stays within the bound, and is read as the document says; the file goes to the dump folder if there is one.</summary>
    private static async Task<byte[]?> CheckPsdFileAsync(PsdEncoderGpu enc, PsdDecoderGpu dec, PsdDocument d, string what, List<string> failures)
    {
        try
        {
            byte[] file = await enc.EncodeAsync(d);
            var want = PsdExpected(d);
            if (!OperatingSystem.IsBrowser() && Environment.GetEnvironmentVariable("CODECS_DUMP_DIR") is { Length: > 0 } dump)
            {
                string folder = Path.Combine(dump, "psd");
                Directory.CreateDirectory(folder);
                System.IO.File.WriteAllBytes(Path.Combine(folder, what.Replace(' ', '_') + ".psd"), file);
                System.IO.File.WriteAllText(Path.Combine(folder, what.Replace(' ', '_') + ".txt"), string.Join("\n", want));
            }
            if (file.Length > PsdEncoderGpu.GetMaxEncodedSize(d)) failures.Add($"{what}: {file.Length} bytes, at most {PsdEncoderGpu.GetMaxEncodedSize(d)} said");
            var got = await PsdReadAsync(dec, file);
            want.RemoveAll(l => l.StartsWith("* "));
            for (int i = 0; i < Math.Max(want.Count, got.Count); i++)
                if (i >= want.Count || i >= got.Count || want[i] != got[i])
                {
                    failures.Add($"{what}: got '{(i < got.Count ? got[i] : "nothing")}', want '{(i < want.Count ? want[i] : "nothing")}'");
                    break;
                }
            return file;
        }
        catch (Exception e)
        {
            failures.Add($"{what}: {Cause(e)}");
            return null;
        }
    }

    /// <summary>RGB, gray, CMYK and Lab with all their depths, as PSD and PSB, in every compression: facts, masks, groups, channels.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PsdEncoderGpu_EveryModeDepthAndCompression()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PsdEncoderGpu(acc);
            using var dec = new PsdDecoderGpu(acc);
            var failures = new List<string>();
            int seed = 0, files = 0;
            long bytes = 0;
            foreach (var (mode, depths) in new[] { (PsdColorMode.Rgb, new[] { 8, 16, 32 }), (PsdColorMode.Grayscale, new[] { 8, 16, 32 }), (PsdColorMode.Cmyk, new[] { 8, 16 }), (PsdColorMode.Lab, new[] { 8, 16 }), (PsdColorMode.Duotone, new[] { 8 }) })
                foreach (int depth in depths)
                    foreach (bool large in new[] { false, true })
                        for (int c = 0; c < 4; c++, seed++)
                        {
                            var d = PsdVariant(mode, depth, large, (PsdCompression)c, (PsdCompression)((c + seed / 4) % 4), seed);
                            if (mode == PsdColorMode.Duotone) d = d with { ColorModeData = Enumerable.Range(0, 536).Select(i => (byte)(i * 7)).ToArray() };
                            bytes += (await CheckPsdFileAsync(enc, dec, d, $"{mode} {depth} {(large ? "psb" : "psd")} layers {(PsdCompression)c} merged {d.CompositeCompression}", failures))?.Length ?? 0;
                            files++;
                        }
            Console.WriteLine($"[report] {acc.AcceleratorType}: PSD writer: {files} documents, {bytes} bytes, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Bitmaps, palettes, multichannel pictures, documents without layers, and what is written when nothing is said about compression.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PsdEncoderGpu_FlatDocuments_AndDefaults()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PsdEncoderGpu(acc);
            using var dec = new PsdDecoderGpu(acc);
            var failures = new List<string>();
            foreach (var c in new[] { PsdCompression.Raw, PsdCompression.Rle, PsdCompression.Zip })
                foreach (var (w, h) in new[] { (43, 7), (8, 6), (1, 1), (257, 19) })
                {
                    var d = new PsdDocument { Width = w, Height = h, ColorMode = PsdColorMode.Bitmap, LargeDocument = w == 257, CompositeCompression = c, Composite = new PsdComposite { Samples = PsdSamples(w, h, 1, 1, w) } };
                    if (await CheckPsdFileAsync(enc, dec, d, $"bitmap {w}x{h} {c}", failures) is not { } file) continue;
                    byte[] rgba = (await dec.DecodeAsync(file)).Pixels;
                    for (int i = 0; i < w * h; i++)
                        if (rgba[4 * i] != (d.Composite.Samples.Span[i] < 128 ? 0 : 255)) { failures.Add($"bitmap {w}x{h} {c}: pixel {i} is {rgba[4 * i]}"); break; }
                }
            var random = new Random(1990);
            var palette = new byte[3 * 200];
            random.NextBytes(palette);
            for (int c = 0; c < 4; c++)
            {
                var index = Enumerable.Range(0, 26 * 31).Select(_ => (byte)random.Next(200)).ToArray();
                var d = new PsdDocument
                {
                    Width = 26, Height = 31, ColorMode = PsdColorMode.Indexed, CompositeCompression = (PsdCompression)c, Palette = palette, TransparentIndex = c % 2 == 0 ? 17 : null, Composite = new PsdComposite { Samples = index },
                    Channels = c < 2 ? System.Array.Empty<PsdExtraChannel>() : new[] { new PsdExtraChannel { Name = "saved", Samples = PsdSamples(26, 31, 1, 8, c) } },
                };
                if (await CheckPsdFileAsync(enc, dec, d, $"palette {(PsdCompression)c}", failures) is not { } file) continue;
                byte[] rgba = (await dec.DecodeAsync(file)).Pixels;
                for (int i = 0; i < index.Length; i++)
                    if (rgba[4 * i + 3] != (index[i] == d.TransparentIndex ? 0 : 255) || rgba[4 * i + 3] != 0 && !rgba.AsSpan(4 * i, 3).SequenceEqual(palette.AsSpan(3 * index[i], 3))) { failures.Add($"palette {c}: pixel {i}"); break; }
            }
            foreach (int depth in new[] { 8, 16 })
                await CheckPsdFileAsync(enc, dec, new PsdDocument
                {
                    Width = 9, Height = 8, ColorMode = PsdColorMode.Multichannel, BitDepth = depth, CompositeCompression = PsdCompression.ZipPrediction,
                    Channels = Enumerable.Range(0, 6).Select(i => new PsdExtraChannel { Name = $"ink {i}", Kind = PsdChannelKind.Spot, Samples = PsdSamples(9, 8, 1, depth, i) }).ToArray(),
                }, $"multichannel {depth}", failures);
            // nothing said: the compression that Photoshop takes; without layers; one row, one column
            foreach (int depth in new[] { 8, 16, 32 })
                foreach (bool alpha in new[] { false, true })
                {
                    var flat = new PsdDocument { Width = 300, Height = 1, BitDepth = depth, Composite = new PsdComposite { Samples = PsdSamples(300, 1, 4, depth, depth), HasAlpha = alpha } };
                    await CheckPsdFileAsync(enc, dec, flat, $"flat {depth} alpha {alpha}", failures);
                    var column = new PsdDocument
                    {
                        Width = 1, Height = 700, BitDepth = depth, LargeDocument = alpha, Composite = new PsdComposite { Samples = PsdSamples(1, 700, 4, depth, depth), HasAlpha = alpha },
                        Layers = new[] { new PsdLayer { Name = "column", Width = 1, Height = 700, Samples = PsdSamples(1, 700, 4, depth, 3) } },
                    };
                    if (await CheckPsdFileAsync(enc, dec, column, $"column {depth} alpha {alpha}", failures) is not { } file) continue;
                    var said = (await dec.ReadFileInfoAsync(file)).Layers[0].Channels[0].Compression;
                    if (said != (depth == 8 ? PsdCompression.Rle : PsdCompression.ZipPrediction)) failures.Add($"column {depth}: a layer's compression is {said}");
                }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>ICC, EXIF, XMP, further resources and blocks: those of a file of Photoshop's written again, and made ones.</summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task PsdEncoderGpu_Metadata_IsKept()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PsdEncoderGpu(acc);
            using var dec = new PsdDecoderGpu(acc);
            var failures = new List<string>();
            var small = new PsdDocument { Width = 4, Height = 3, Composite = new PsdComposite { Rgba = PsdPixels(4, 3, 1, 2) }, Layers = new[] { new PsdLayer { Width = 4, Height = 3, Rgba = PsdPixels(4, 3, 2, 2) } } };
            foreach (bool large in new[] { false, true })
                foreach (int depth in new[] { 8, 16 })
                    await CheckPsdFileAsync(enc, dec, small with
                    {
                        LargeDocument = large, BitDepth = depth, DotsPerInch = 72.25, IccProfile = PsdSamples(77, 5, 1, 8, 1), Exif = PsdSamples(20, 5, 1, 8, 2), Xmp = "<x:xmpmeta/>"u8.ToArray(),
                        Composite = new PsdComposite { Samples = PsdSamples(4, 3, 4, depth, 1) }, Layers = new[] { new PsdLayer { Width = 4, Height = 3, Samples = PsdSamples(4, 3, 4, depth, 2) } },
                        Resources = new[] { new PsdResource(4000, "even", "xyz"u8.ToArray()), new PsdResource(1057, "odd", new byte[] { 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }) },
                        Blocks = new[] { new PsdBlock("Patt", new byte[6]), new PsdBlock("cinf", new byte[] { 0, 0, 0, 16, 1, 2, 3 }), new PsdBlock("ZZZZ", System.Array.Empty<byte>()) },
                    }, $"metadata {depth} {large}", failures);

            // all resources of a file: one that is given replaces the writer's own
            var from = await dec.ReadMetadataAsync(PsdFileBytes("metadata"));
            True(from.Resources.Count > 10, $"metadata.psd has {from.Resources.Count} resources");
            var to = await dec.ReadMetadataAsync(await enc.EncodeAsync(small with { DotsPerInch = 11, IccProfile = new byte[4], Resources = from.Resources }));
            Equal(string.Join(" ", from.Resources.Select(r => $"{r.Id} '{r.Name}' {PsdSha(r.Data)}")), string.Join(" ", to.Resources.Where(r => r.Id != 1039 || from.IccProfile != null).Select(r => $"{r.Id} '{r.Name}' {PsdSha(r.Data)}")), "resources written again");
            Equal((from.DotsPerInchX, from.DotsPerInchY), (to.DotsPerInchX, to.DotsPerInchY), "resolution written again");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The file does not depend on the size of the batches or on where the pixels are; planes of several launches; and memory that was used before.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PsdEncoderGpu_Batches_Views_LargePlanes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PsdEncoderGpu(acc);
            using var dec = new PsdDecoderGpu(acc);
            var failures = new List<string>();
            // larger than one launch, in this order: later files find old bytes in all buffers
            const int w = 2300, h = 1900;
            var pixels = PsdSamples(w, h, 2, 16, 4);
            foreach (var (large, c) in new[] { (false, PsdCompression.Rle), (true, PsdCompression.ZipPrediction), (true, PsdCompression.Rle) })
                await CheckPsdFileAsync(enc, dec, new PsdDocument
                {
                    Width = w, Height = h, ColorMode = PsdColorMode.Grayscale, BitDepth = 16, LargeDocument = large, LayerCompression = c, CompositeCompression = c == PsdCompression.Rle && !large ? PsdCompression.Raw : c,
                    CompressionLevel = 1, Composite = new PsdComposite { Samples = pixels }, Layers = new[] { new PsdLayer { Name = "large", Width = w, Height = h, HasAlpha = false, Samples = pixels } },
                }, $"large {c} {large}", failures);

            long budget = enc.GatherBudget;
            for (int c = 0; c < 4; c++)
            {
                var d = PsdVariant(PsdColorMode.Rgb, 16, c % 2 == 0, (PsdCompression)c, (PsdCompression)c, 3 * c);
                string what = $"batches {(PsdCompression)c}";
                if (await CheckPsdFileAsync(enc, dec, d, what, failures) is not { } file) continue;
                foreach (long small in new long[] { 1, 5000, 200000 })
                {
                    enc.GatherBudget = small;
                    if (!(await enc.EncodeAsync(d)).AsSpan().SequenceEqual(file)) failures.Add($"{what}: another file with batches of {small} bytes");
                }
                enc.GatherBudget = budget;

                // the same from views, into a view that is no longer than the file
                var held = new List<MemoryBuffer1D<byte, Stride1D.Dense>>();
                ArrayView1D<byte, Stride1D.Dense>? Up(ReadOnlyMemory<byte> bytes)
                {
                    if (bytes.IsEmpty) return null;
                    held.Add(acc.Allocate1D(bytes.ToArray()));
                    return held[^1].View;
                }
                PsdMask? UpMask(PsdMask? m) => m == null ? null : m with { Samples = default, SamplesView = Up(m.Samples) };
                try
                {
                    var views = d with
                    {
                        Composite = d.Composite with { Samples = default, SamplesView = Up(d.Composite.Samples) },
                        Layers = d.Layers.Select(l => l with { Samples = default, SamplesView = Up(l.Samples), Mask = UpMask(l.Mask), JoinedMask = UpMask(l.JoinedMask) }).ToArray(),
                        Channels = d.Channels.Select(x => x with { Samples = default, SamplesView = Up(x.Samples) }).ToArray(),
                    };
                    var room = Up(new byte[file.Length])!.Value;
                    int length = await enc.EncodeAsync(views, room);
                    if (length != file.Length || !(await DeviceTransfer.DownloadAsync(room, length)).AsSpan().SequenceEqual(file)) failures.Add($"{what}: another file from views");
                    bool threw = false;
                    try { await enc.EncodeAsync(views, room.SubView(0, file.Length - 1)); } catch (ArgumentException) { threw = true; }
                    if (!threw) failures.Add($"{what}: an output one byte too short was taken");
                }
                finally { foreach (var b in held) b.Dispose(); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Documents that no PSD can hold are refused, with the reason.</summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task PsdEncoderGpu_WrongDocuments_AreRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PsdEncoderGpu(acc);
            var rgb = PsdVariant(PsdColorMode.Rgb, 8, false, null, null, 0);
            var pixels = new byte[37 * 23 * 5 * 4];
            var layer = new PsdLayer { Width = 2, Height = 2, Samples = pixels };
            PsdDocument With(params PsdLayer[] layers) => rgb with { Layers = layers };
            var flat = rgb with { Layers = System.Array.Empty<PsdLayer>(), Channels = System.Array.Empty<PsdExtraChannel>(), Composite = new PsdComposite { Samples = pixels } };
            var mask = new PsdMask { Info = new PsdMaskInfo(0, 0, 2, 2, 0, false, false, false, false), Samples = pixels };
            foreach (var (bad, why) in new (PsdDocument, string)[]
            {
                (rgb with { BitDepth = 12 }, "12 bits"),
                (flat with { ColorMode = PsdColorMode.Cmyk, BitDepth = 32 }, "CMYK of 32 bits"),
                (flat with { ColorMode = PsdColorMode.Duotone, BitDepth = 16 }, "duotone of 16 bits"),
                (rgb with { ColorMode = PsdColorMode.Bitmap }, "a bitmap with layers"),
                (rgb with { ColorMode = PsdColorMode.Indexed, Palette = new byte[6] }, "a palette with layers"),
                (flat with { ColorMode = PsdColorMode.Indexed }, "no palette"),
                (flat with { ColorMode = PsdColorMode.Indexed, Palette = new byte[7] }, "a palette of 7 bytes"),
                (flat with { ColorMode = PsdColorMode.Indexed, Palette = new byte[6], Composite = flat.Composite with { HasAlpha = true } }, "a palette and transparency"),
                (flat with { Palette = new byte[6] }, "RGB with a palette"),
                (flat with { ColorMode = PsdColorMode.Bitmap, CompositeCompression = PsdCompression.ZipPrediction }, "differences of bits"),
                (flat with { ColorMode = PsdColorMode.Multichannel }, "multichannel without channels"),
                (flat with { ColorMode = PsdColorMode.Multichannel, Channels = new[] { new PsdExtraChannel { Samples = pixels } } }, "multichannel with a merged picture"),
                (flat with { ColorMode = PsdColorMode.Grayscale, Composite = new PsdComposite { Rgba = pixels } }, "RGBA for gray"),
                (flat with { BitDepth = 16, Composite = new PsdComposite { Rgba = pixels } }, "RGBA8 for 16 bits"),
                (flat with { Composite = new PsdComposite { Rgba = pixels, Samples = pixels } }, "pixels twice"),
                (flat with { CompositeCompression = (PsdCompression)4 }, "compression 4"),
                (flat with { CompressionLevel = 5 }, "level 5"),
                (flat with { DotsPerInch = 0 }, "0 dpi"),
                (flat with { Channels = Enumerable.Repeat(new PsdExtraChannel { Samples = pixels }, 54).ToArray() }, "57 channels"),
                (flat with { Channels = new[] { new PsdExtraChannel { Samples = new byte[37 * 23 - 1] } } }, "a channel too short"),
                (flat with { Blocks = new[] { new PsdBlock("abc", new byte[2]) } }, "a key of three characters"),
                (flat with { Width = 20000, Height = 1, BitDepth = 32, CompositeCompression = PsdCompression.Rle, Composite = new PsdComposite { Samples = new byte[20000 * 16] } }, "rows too long for run lengths"),
                (With(layer with { Blend = PsdBlendMode.PassThrough }), "a layer that passes through"),
                (With(new PsdLayer { Kind = PsdLayerKind.OpenGroup }), "a group without a lower end"),
                (With(new PsdLayer { Kind = PsdLayerKind.GroupEnd }), "a group without an upper end"),
                (With(layer with { Kind = PsdLayerKind.GroupEnd }, new PsdLayer { Kind = PsdLayerKind.OpenGroup }), "a group's end with pixels"),
                (With(layer with { Width = 0, Height = 0 }), "pixels without a size"),
                (With(layer with { Left = int.MaxValue }), "an edge past 32 bits"),
                (With(layer with { JoinedMask = mask }), "a joined mask alone"),
                (With(layer with { Mask = mask with { Samples = new byte[3] } }), "a mask too short"),
                (With(layer with { Mask = mask with { Info = mask.Info with { Density = 256 } } }), "a mask's density of 256"),
            })
            {
                string? said = null;
                try { await enc.EncodeAsync(bad); } catch (ArgumentException e) { said = e.Message; }
                True(said != null, $"must refuse: {why}");
                Console.WriteLine($"[report] {why}: {said}");
            }
            // the same documents without the mistake are taken
            foreach (var good in new[]
            {
                flat, With(layer), With(layer with { Mask = mask, JoinedMask = mask }), flat with { ColorMode = PsdColorMode.Indexed, Palette = new byte[6] },
                flat with { Width = 20000, Height = 1, BitDepth = 32, LargeDocument = true, CompositeCompression = PsdCompression.Rle, Composite = new PsdComposite { Samples = new byte[20000 * 16] } },
            }) True((await enc.EncodeAsync(good)).Length > 0, "taken");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

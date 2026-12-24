// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Sample transforms in AVIF files ('sato' items), which is how these hold 16 bits a sample. The operators are checked against libavif 1.4.2 (scripts/images/make_avif_sato_fixtures.py). The files
// are put together here from the coded pictures of other test files; what they must give is computed in 64-bit integers and double precision from the planes the AV1 decoder has for each.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using System.Buffers.Binary;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string AvifSatoPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.AvifSato.";

    /// <summary>Every operator over the edges of 32 bits, and expressions of up to 120 parts: once with constants as they are, once with all of them on the accelerator.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_SampleTransform_Expressions_MatchLibavif()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            byte[] data = Gunzip(ReadEmbedded(AvifSatoPrefix + "expressions.gz"));
            int p = 0;
            int Int()
            {
                p += 4;
                return BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(p - 4));
            }
            int samples = Int();
            int[] depths = { Int(), Int(), Int() };
            using var kernels = new AvifTransformKernels(acc);
            await kernels.EnsureKernelsAsync();
            var planes = new List<MemoryBuffer1D<byte, Stride1D.Dense>>();
            for (int k = 0; k < 3; k++, p += 2 * samples)
            {
                byte[] plane = data.AsSpan(p, 2 * samples).ToArray();
                planes.Add(DeviceVerify.Upload(acc, depths[k] > 8 ? plane : plane.Where((_, i) => i % 2 == 0).ToArray()));
            }
            var inputs = planes.Select((b, k) => ((ArrayView<byte>)b.View, depths[k] > 8)).ToList();
            int cases = Int(), each = 256;
            var wanted = new List<(int Depth, (int Kind, int Constant)[] Tokens, byte[] Results)>();
            for (int n = 0; n < cases; n++)
            {
                int depth = data[p], count = data[p + 1];
                p += 2;
                var tokens = new (int, int)[count];
                for (int k = 0; k < count; k++, p += 5) tokens[k] = (data[p], BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(p + 1)));
                wanted.Add((depth, tokens, data.AsSpan(p, 2 * samples).ToArray()));
                p += 2 * samples;
            }
            Equal(data.Length, p, "bytes of the file");
            var failures = new List<string>();
            using var output = DeviceVerify.Poisoned(acc, cases * each);
            for (int way = 0; way < 3; way++)
            {
                for (int n = 0; n < cases; n++)
                {
                    var tokens = wanted[n].Tokens;
                    // way 1: a constant c as (x ^ x) | c, so that the accelerator has it
                    if (way == 1) tokens = tokens.SelectMany(t => t.Kind != 0 ? new[] { t } : new[] { (1, 0), (1, 0), (AvifExpression.Xor, 0), t, (AvifExpression.Or, 0) }).ToArray();
                    var expression = new AvifExpression(tokens, 3);
                    // way 2: a few samples at a time
                    kernels.Apply(expression, inputs, samples, output.View.SubView(n * each, each), wanted[n].Depth, way == 2 ? 20 * expression.Deepest : AvifTransformKernels.MostValues);
                    if (n % 200 == 199) await acc.SynchronizeAsync();
                }
                byte[] got = await DeviceTransfer.DownloadAsync(output.View, cases * each);
                for (int n = 0; n < cases; n++)
                    for (int i = 0; i < samples; i++)
                    {
                        int want = BinaryPrimitives.ReadUInt16LittleEndian(wanted[n].Results.AsSpan(2 * i));
                        int have = wanted[n].Depth == 8 ? got[n * each + i] : BinaryPrimitives.ReadUInt16LittleEndian(got.AsSpan(n * each + 2 * i));
                        if (want == have) continue;
                        failures.Add($"way {way}, case {n}, {string.Join(" ", wanted[n].Tokens.Take(12).Select(t => t.Kind == 0 ? $"({t.Constant})" : $"{t.Kind}"))}, sample {i}: {have}, libavif {want}");
                        break;
                    }
                output.View.SubView(0, cases * each).MemSetToZero();
            }
            foreach (var b in planes) b.Dispose();
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases} sample transforms in three ways, {failures.Count} failures");
            NoFailures(failures.Take(30).ToList());
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    // ------------------------------------------------------------------
    // Files
    // ------------------------------------------------------------------

    private static byte[] BigEndian(int bytes, long value) => Enumerable.Range(0, bytes).Select(k => (byte)(value >> 8 * (bytes - 1 - k))).ToArray();

    private static byte[] AvifBox(string type, params byte[][] content)
        => BigEndian(4, 8 + content.Sum(c => c.Length)).Concat(System.Text.Encoding.ASCII.GetBytes(type)).Concat(content.SelectMany(c => c)).ToArray();

    private static byte[] AvifFullBox(string type, int version, params byte[][] content) => AvifBox(type, content.Prepend(BigEndian(4, (long)version << 24)).ToArray());

    private sealed record AvifPart(int Id, string Type, byte[] Data, (string Kind, int[] To)[] References, params (byte[] Box, bool Essential)[] Properties);

    /// <summary>An AVIF file of these items; <paramref name="group"/> are items that stand for each other, the preferred one first.</summary>
    private static byte[] AvifOf(int primary, int[] group, params AvifPart[] items)
    {
        byte[] ftyp = AvifBox("ftyp", "avif"u8.ToArray(), BigEndian(4, 0), "avifmif1miaf"u8.ToArray());
        var boxes = items.SelectMany(i => i.Properties.Select(p => p.Box)).ToList();   // (each item has its own)
        int next = 0;
        byte[] ipma = AvifFullBox("ipma", 0, BigEndian(4, items.Length), items.SelectMany(i => BigEndian(2, i.Id).Append((byte)i.Properties.Length).Concat(i.Properties.Select(p => (byte)(++next | (p.Essential ? 128 : 0))))).ToArray());
        byte[] iinf = AvifFullBox("iinf", 0, BigEndian(2, items.Length), items.SelectMany(i => AvifFullBox("infe", 2, BigEndian(2, i.Id), BigEndian(2, 0), System.Text.Encoding.ASCII.GetBytes(i.Type), new byte[1])).ToArray());
        byte[] iref = AvifFullBox("iref", 0, items.SelectMany(i => i.References.SelectMany(r => AvifBox(r.Kind, BigEndian(2, i.Id), BigEndian(2, r.To.Length), r.To.SelectMany(t => BigEndian(2, t)).ToArray()))).ToArray());
        byte[] grpl = group.Length == 0 ? Array.Empty<byte>() : AvifBox("grpl", AvifFullBox("altr", 0, BigEndian(4, 99), BigEndian(4, group.Length), group.SelectMany(g => BigEndian(4, g)).ToArray()));
        byte[] Meta(int start)
        {
            int at = start;
            byte[] places = items.SelectMany(i =>
            {
                byte[] place = BigEndian(2, i.Id).Concat(BigEndian(2, 0)).Concat(BigEndian(2, 1)).Concat(BigEndian(4, at)).Concat(BigEndian(4, i.Data.Length)).ToArray();
                at += i.Data.Length;
                return place;
            }).ToArray();
            return AvifFullBox("meta", 0, AvifFullBox("hdlr", 0, BigEndian(4, 0), "pict"u8.ToArray(), new byte[13]), AvifFullBox("pitm", 0, BigEndian(2, primary)),
                AvifFullBox("iloc", 0, new byte[] { 0x44, 0 }, BigEndian(2, items.Length), places), iinf, iref, AvifBox("iprp", AvifBox("ipco", boxes.ToArray()), ipma), grpl);
        }
        int before = ftyp.Length + Meta(0).Length + 8;
        return ftyp.Concat(Meta(before)).Concat(AvifBox("mdat", items.Select(i => i.Data).ToArray())).ToArray();
    }

    private static readonly byte[] AvifAlphaBox = AvifFullBox("auxC", 0, "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0"u8.ToArray());

    private static byte[] AvifSize(int width, int height) => AvifFullBox("ispe", 0, BigEndian(4, width), BigEndian(4, height));

    private static byte[] AvifDepth(int bits, int channels = 3) => AvifFullBox("pixi", 0, new[] { (byte)channels }, Enumerable.Repeat((byte)bits, channels).ToArray());

    private static byte[] AvifColour(int primaries, int transfer, int matrix, bool full)
        => AvifBox("colr", "nclx"u8.ToArray(), BigEndian(2, primaries), BigEndian(2, transfer), BigEndian(2, matrix), new[] { (byte)(full ? 128 : 0) });

    private static byte[] SatoData(params (int Kind, int Constant)[] tokens) => new byte[] { 2, (byte)tokens.Length }.Concat(tokens.SelectMany(t => t.Kind == 0 ? BigEndian(4, t.Constant).Prepend((byte)0) : new[] { (byte)t.Kind })).ToArray();

    // libavif's recipes for 16 bits: 8 and 8, 12 and 4, 12 and 8 whose upper 4 correct the first ones
    private static readonly (int, int)[] Sato8And8 = { (0, 256), (1, 0), (130, 0), (2, 0), (133, 0) }, Sato12And4 = { (0, 16), (1, 0), (130, 0), (2, 0), (0, 16), (131, 0), (128, 0) },
        Sato12Over8 = { (0, 16), (1, 0), (130, 0), (2, 0), (128, 0), (0, 128), (129, 0) };

    /// <summary>The expression in 64-bit integers, for those that stay below 32 bits.</summary>
    private static int[] SatoTruth((int Kind, int Constant)[] tokens, int[][] inputs, int depth)
    {
        var result = new int[inputs[0].Length];
        var stack = new Stack<long>();
        for (int i = 0; i < result.Length; i++)
        {
            foreach (var (kind, constant) in tokens)
            {
                if (kind == 0) stack.Push(constant);
                else if (kind <= 32) stack.Push(inputs[kind - 1][i]);
                else
                {
                    long right = stack.Pop(), left = stack.Pop();
                    stack.Push(kind switch { 128 => left + right, 129 => left - right, 130 => left * right, 131 => left / right, 133 => left | right, _ => throw new NotSupportedException() });
                }
            }
            result[i] = (int)Math.Clamp(stack.Pop(), 0, (1 << depth) - 1);
        }
        return result;
    }

    /// <summary>16-bit files of every kind: libavif's recipes, chroma formats, matrices, alpha in its three places, grids, the item as the primary one; and libavif's own.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_SampleTransform_Files()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            using var av1 = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            var fixtures = AvifFixtures().ToDictionary(x => x.Name);
            var coded = new Dictionary<string, (byte[] Data, byte[] Config, Av1PictureFormat Format, int[] Samples)>();
            async Task<(byte[] Data, byte[] Config, Av1PictureFormat Format, int[] Samples)> CodedAsync(string name, byte[] file, AvifItem? item = null)
            {
                if (coded.TryGetValue(name, out var known)) return known;
                var avif = AvifFile.Read(file);
                item ??= avif.Primary!;
                byte[] data = avif.Data(item);
                av1.Reset();
                var (format, planes) = (await av1.DecodePacketOnDeviceAsync(data))!.Value;
                byte[] bytes = await DeviceTransfer.DownloadAsync(planes, format.PlanarBytes);
                int[] samples = Enumerable.Range(0, bytes.Length / format.BytesPerSample).Select(i => format.BitDepth > 8 ? bytes[2 * i] | bytes[2 * i + 1] << 8 : bytes[i]).ToArray();
                return coded[name] = (data, AvifBox("av1C", item.Property("av1C")!), format, samples);
            }
            Task<(byte[] Data, byte[] Config, Av1PictureFormat Format, int[] Samples)> Fixture(string name) => CodedAsync(name, fixtures[name].File);

            async Task Check(string name, byte[] file, Av1PictureFormat format, int[] samples, bool full, int matrix, int primaries, int transfer, double[]? alpha, bool premultiplied)
            {
                try
                {
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal((format.BitDepth, true, alpha != null, premultiplied), (facts.Info.BitDepth, facts.IsComputed, facts.Info.HasAlpha, facts.Premultiplied), "facts");
                    byte[] planes = format.BitDepth == 8 ? samples.Select(v => (byte)v).ToArray() : samples.SelectMany(v => new[] { (byte)v, (byte)(v >> 8) }).ToArray();
                    foreach (var wanted in new[] { PixelFormat.Rgba16, PixelFormat.Rgba8 })
                    {
                        var got = await dec.DecodeAsync(file, wanted);
                        if (CurvedDifference(planes, format, full, matrix, primaries, transfer, got.Pixels, wanted, alpha, premultiplied).Wrong is { } wrong) failures.Add($"{name}, {wanted}: {wrong}");
                    }
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }

            int files = 0;
            // chroma formats, recipes and depths of the result
            foreach (var (one, two, recipe, depth) in new[]
            {
                ("aom_yuv444p12", "libavif_444_full", Sato12Over8, 16), ("aom_yuv444p12", "libavif_444_full", Sato12And4, 16), ("libavif_444_full", "matrix1_1_limited_8", Sato8And8, 16),
                ("aom_yuv420p12", "libavif_420_full", Sato12Over8, 16), ("aom_yuv422p12", "aom_yuv422p", Sato12Over8, 16), ("aom_gray12", "libavif_400_full", Sato12Over8, 16),
                ("aom_yuv444p12", "aom_yuv444p10", new[] { (1, 0), (2, 0), (0, 4), (130, 0), (128, 0), (0, 8), (131, 0) }, 10), ("aom_yuv420p12", "aom_yuv420p10", new[] { (1, 0), (0, 16), (131, 0) }, 8),
                ("aom_yuv444p10", "libavif_444_full", new[] { (1, 0), (0, 4), (130, 0) }, 12),
            })
            {
                var (a, b) = (await Fixture(one), await Fixture(two));
                var format = a.Format with { BitDepth = depth };
                int[] result = SatoTruth(recipe, new[] { a.Samples, b.Samples }, depth);
                foreach (var (primaries, transfer, matrix, full) in depth == 16 && one == "aom_yuv444p12" && recipe == Sato12Over8
                    ? new[] { (1, 13, 1, true), (1, 13, 1, false), (9, 16, 9, false), (1, 13, 0, true), (1, 13, 0, false), (1, 13, 8, true), (1, 13, 8, false), (1, 13, 16, true), (1, 13, 17, true), (9, 14, 10, true), (12, 13, 13, true), (9, 16, 14, true), (9, 18, 14, false) }
                    : new[] { (1, 13, 1, true), (9, 16, 9, false) })
                {
                    byte[] file = AvifOf(1, new[] { 2, 1 },
                        new AvifPart(1, "av01", a.Data, Array.Empty<(string, int[])>(), (AvifSize(64, 48), false), (a.Config, true), (AvifColour(primaries, transfer, matrix, full), false)),
                        new AvifPart(3, "av01", b.Data, Array.Empty<(string, int[])>(), (AvifSize(64, 48), false), (b.Config, true)),
                        new AvifPart(2, "sato", SatoData(recipe), new[] { ("dimg", new[] { 1, 3 }) }, (AvifSize(64, 48), false), (AvifDepth(depth), false)));
                    await Check($"{one} and {two} to {depth} bits, matrix {matrix}, {(full ? "full" : "limited")} range", file, format, result, full, matrix, primaries, transfer, null, false);
                    files++;
                    // the primary item instead: the bytes of a file without the group
                    byte[] plain = AvifOf(1, Array.Empty<int>(), new AvifPart(1, "av01", a.Data, Array.Empty<(string, int[])>(), (AvifSize(64, 48), false), (a.Config, true), (AvifColour(primaries, transfer, matrix, full), false)));
                    try
                    {
                        var options = new AvifDecodeOptions { PrimaryItemOnly = true };
                        Equal(await dec.ReadFileInfoAsync(plain), await dec.ReadFileInfoAsync(file, options), "facts of the primary item");
                        EqualBytes((await dec.DecodeAsync(plain, PixelFormat.Rgba16)).Pixels, (await dec.DecodeAsync(file, PixelFormat.Rgba16, options)).Pixels, "the primary item");
                    }
                    catch (Exception e) when (matrix is not (16 or 17)) { failures.Add($"{one}, matrix {matrix}, the primary item: {Cause(e)}"); }
                }
            }

            // alpha: each input's own, computed like the colours; one of the result; one that is itself computed; and the computed picture as the primary item
            {
                var (a, b, c, d) = (await Fixture("aom_yuv444p12"), await Fixture("libavif_444_full"), await Fixture("aom_gray12"), await Fixture("libavif_400_full"));
                int[] colours = SatoTruth(Sato12Over8, new[] { a.Samples, b.Samples }, 16), luma = SatoTruth(Sato12Over8, new[] { c.Samples[..(64 * 48)], d.Samples[..(64 * 48)] }, 16);
                double[] Alpha(int[] samples, bool full, int depth) => samples.Take(64 * 48).Select(v => full ? v / ((1 << depth) - 1.0) : (v - (16 << depth - 8)) / (double)(219 << depth - 8)).ToArray();
                (byte[], bool) size = (AvifSize(64, 48), false), nclx = (AvifColour(1, 13, 1, true), false), deep = (AvifDepth(16), false), aux = (AvifAlphaBox, true);
                AvifPart One(params (string, int[])[] more) => new(1, "av01", a.Data, more, size, (a.Config, true), nclx);
                AvifPart Two(params (string, int[])[] more) => new(3, "av01", b.Data, more, size, (b.Config, true));
                AvifPart Made(params (string, int[])[] more) => new(2, "sato", SatoData(Sato12Over8), more.Prepend(("dimg", new[] { 1, 3 })).ToArray(), size, deep, nclx);
                AvifPart AlphaOne(params (string, int[])[] more) => new(4, "av01", c.Data, more, size, (c.Config, true), aux);
                AvifPart AlphaTwo(params (string, int[])[] more) => new(5, "av01", d.Data, more, size, (d.Config, true), aux);
                var format = a.Format with { BitDepth = 16 };
                double[] computed = Alpha(luma, c.Format.FullRange, 16);
                await Check("alpha of each input", AvifOf(1, new[] { 2, 1 }, One(), Two(), Made(), AlphaOne(("auxl", new[] { 1 })), AlphaTwo(("auxl", new[] { 3 }))), format, colours, true, 1, 1, 13, computed, false);
                await Check("alpha of each input, multiplied", AvifOf(1, new[] { 2, 1 }, One(("prem", new[] { 4 })), Two(("prem", new[] { 5 })), Made(), AlphaOne(("auxl", new[] { 1 })), AlphaTwo(("auxl", new[] { 3 }))),
                    format, colours, true, 1, 1, 13, computed, true);
                await Check("alpha of the result", AvifOf(1, new[] { 2, 1 }, One(), Two(), Made(), AlphaTwo(("auxl", new[] { 2 }))), format, colours, true, 1, 1, 13, Alpha(d.Samples, d.Format.FullRange, 8), false);
                await Check("the primary item is computed, and so is its alpha", AvifOf(2, Array.Empty<int>(), One(), Two(), Made(), AlphaOne(), AlphaTwo(),
                    new AvifPart(6, "sato", SatoData(Sato12Over8), new[] { ("dimg", new[] { 4, 5 }), ("auxl", new[] { 2 }) }, size, (AvifDepth(16, 1), false), aux)), format, colours, true, 1, 1, 13, computed, false);
                files += 4;

                // two cells beside each other in each input
                (byte[], bool) broad = (AvifSize(128, 48), false);
                byte[] grid = new byte[] { 0, 0, 0, 1, 0, 128, 0, 48 };
                int[] Beside(int[] s) => Enumerable.Range(0, 3 * 128 * 48).Select(i => s[i / (128 * 48) * (64 * 48) + i % (128 * 48) / 128 * 64 + i % 64]).ToArray();
                await Check("grids", AvifOf(1, new[] { 2, 1 }, new AvifPart(1, "grid", grid, new[] { ("dimg", new[] { 11, 12 }) }, broad, nclx), new AvifPart(3, "grid", grid, new[] { ("dimg", new[] { 13, 14 }) }, broad),
                    new AvifPart(2, "sato", SatoData(Sato12Over8), new[] { ("dimg", new[] { 1, 3 }) }, broad, deep),
                    new AvifPart(11, "av01", a.Data, Array.Empty<(string, int[])>(), size, (a.Config, true)), new AvifPart(12, "av01", a.Data, Array.Empty<(string, int[])>(), size, (a.Config, true)),
                    new AvifPart(13, "av01", b.Data, Array.Empty<(string, int[])>(), size, (b.Config, true)), new AvifPart(14, "av01", b.Data, Array.Empty<(string, int[])>(), size, (b.Config, true))),
                    format with { Width = 128 }, Beside(colours), true, 1, 1, 13, null, false);
                files++;
            }

            // libavif's own file
            {
                byte[] weld = ReadEmbedded(AvifSatoPrefix + "weld_sato_12B_8B_q0.avif");
                var avif = AvifFile.Read(weld);
                var inputs = avif.TransformOf(avif.Shown(false).Item).Inputs;
                var (a, b) = (await CodedAsync("weld 1", weld, inputs[0]), await CodedAsync("weld 2", weld, inputs[1]));
                await Check("weld_sato_12B_8B_q0", weld, a.Format with { BitDepth = 16 }, SatoTruth(Sato12Over8, new[] { a.Samples, b.Samples }, 16), avif.Nclx!.Value.FullRange, avif.Nclx!.Value.Matrix, 1, 13, null, false);
                files++;
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files} files with sample transforms, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What cannot be computed here is passed over for the primary item; what is damaged is refused, but for who asks for the primary item.</summary>
    [TestMethod(Category = "CpuOnly", Timeout = 120000)]
    public async Task AvifDecoderGpu_SampleTransform_PassedOverOrRefused()
    {
        CpuOnlyTest();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            var source = AvifFile.Read(AvifFixtures().Single(x => x.Name == "aom_yuv444p12").File);
            byte[] picture = source.Data(source.Primary!), config = AvifBox("av1C", source.Primary!.Property("av1C")!), recipe = SatoData(Sato12Over8);
            byte[] FileWith(byte[]? data = null, string input = "av01", int[]? inputs = null, int[]? group = null, int width = 64, params (byte[], bool)[] properties)
                => AvifOf(1, group ?? new[] { 2, 1 },
                    new AvifPart(1, "av01", picture, Array.Empty<(string, int[])>(), (AvifSize(64, 48), false), (config, true)),
                    new AvifPart(3, input, picture, Array.Empty<(string, int[])>(), (AvifSize(64, 48), false), (config, true)),
                    new AvifPart(2, "sato", data ?? recipe, new[] { ("dimg", inputs ?? new[] { 1, 3 }) }, properties.Prepend((AvifSize(width, 48), false)).ToArray()));
            (byte[], bool) deep = (AvifDepth(16), false);
            async Task Is(string how, byte[] file, int depth, bool computed)
            {
                try
                {
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal((depth, computed), (facts.Info.BitDepth, facts.IsComputed), "depth");
                    var plain = await dec.ReadFileInfoAsync(file, new AvifDecodeOptions { PrimaryItemOnly = true });
                    Equal((12, false), (plain.Info.BitDepth, plain.IsComputed), "the primary item");
                }
                catch (Exception e) { failures.Add($"{how}: {Cause(e)}"); }
            }
            async Task Refused(string how, byte[] file)
            {
                try
                {
                    await ThrowsAsync<ImageDecodeException>(() => dec.ReadFileInfoAsync(file), "facts");
                    await ThrowsAsync<ImageDecodeException>(() => dec.ReadInfoAsync(file), "info");
                    await ThrowsAsync<ImageDecodeException>(() => dec.DecodeAsync(file), "pixels");
                    Equal(12, (await dec.ReadInfoAsync(file, new AvifDecodeOptions { PrimaryItemOnly = true })).BitDepth, "the primary item");
                }
                catch (Exception e) { failures.Add($"{how}: {Cause(e)}"); }
            }

            await Is("as it should be", FileWith(properties: deep), 16, true);
            await Is("to 10 bits", FileWith(properties: (AvifDepth(10), false)), 10, true);
            await Is("the primary item is preferred", FileWith(group: new[] { 1, 2 }, properties: deep), 12, false);
            await Is("no group", FileWith(group: Array.Empty<int>(), properties: deep), 12, false);
            await Is("another version", FileWith(recipe.Select((v, i) => i == 0 ? (byte)0x42 : v).ToArray(), properties: deep), 12, false);
            await Is("computed in 64 bits", FileWith(recipe.Select((v, i) => i == 0 ? (byte)3 : v).ToArray(), properties: deep), 12, false);
            await Is("an operator that is not known", FileWith(SatoData((1, 0), (2, 0), (138, 0)), properties: deep), 12, false);
            await Is("an operator that is not known, with bytes of its own", FileWith(SatoData((1, 0), (2, 0), (138, 0)).Concat(new byte[] { 7, 7, 7 }).ToArray(), properties: deep), 12, false);
            await Is("an operator that is not known, alone", FileWith(SatoData((60, 0)), properties: deep), 12, false);
            await Is("an input of another codec", FileWith(input: "hvc1", properties: deep), 12, false);
            await Is("a depth that is not known", FileWith(properties: (AvifDepth(14), false)), 12, false);
            await Is("a property that is not known and needed", FileWith(properties: new[] { deep, (AvifBox("what", new byte[4]), true) }), 12, false);
            // the turn is the primary item's, whatever the computed one says; a clean aperture of its own is libavif's limit too
            await Is("a turn on the computed picture", FileWith(properties: new[] { deep, (AvifBox("irot", new byte[] { 1 }), true) }), 16, true);
            Equal(1, (await dec.ReadInfoAsync(FileWith(properties: new[] { deep, (AvifBox("irot", new byte[] { 1 }), true) }))).Orientation, "orientation");
            await Is("a clean aperture on the computed picture", FileWith(properties: new[] { deep, (AvifBox("clap", new byte[32]), true) }), 12, false);
            await Is("a property that is not known", FileWith(properties: new[] { deep, (AvifBox("what", new byte[4]), false) }), 16, true);

            await Refused("no depth", FileWith());
            await Refused("two depths", FileWith(properties: (AvifFullBox("pixi", 0, new byte[] { 3, 16, 16, 12 }), false)));
            await Refused("another size", FileWith(width: 65, properties: deep));
            await Refused("no inputs", FileWith(inputs: Array.Empty<int>(), properties: deep));
            await Refused("an input that is not there", FileWith(inputs: new[] { 1, 9 }, properties: deep));
            await Refused("an input that is not listed", FileWith(SatoData((1, 0), (3, 0), (128, 0)), properties: deep));
            await Refused("an operator without values", FileWith(SatoData((1, 0), (128, 0)), properties: deep));
            await Refused("an operator without a value", FileWith(SatoData((64, 0), (1, 0)), properties: deep));
            await Refused("two values left", FileWith(SatoData((1, 0), (2, 0)), properties: deep));
            await Refused("no tokens", FileWith(new byte[] { 2, 0 }, properties: deep));
            await Refused("no expression", FileWith(new byte[] { 2 }, properties: deep));
            await Refused("bytes too many", FileWith(recipe.Append((byte)1).ToArray(), properties: deep));
            for (int n = 2; n < recipe.Length; n++) await Refused($"{n} of {recipe.Length} bytes", FileWith(recipe[..n], properties: deep));

            byte[] good = FileWith(properties: deep);
            var random = new Random(16);
            int refused = 0, read = 0, first = FindBytes(good, "meta"u8), end = FindBytes(good, "mdat"u8), expression = FindBytes(good, recipe);
            for (int k = 0; k < 3000; k++)
            {
                byte[] bad = (byte[])good.Clone();
                for (int n = k % 3; n >= 0; n--) bad[k % 3 == 0 ? random.Next(expression, expression + recipe.Length) : random.Next(first, end)] = (byte)(k % 2 == 0 ? random.Next(256) : k % 4 == 1 ? 255 : 0);
                try
                {
                    await dec.ReadFileInfoAsync(bad);
                    read++;
                }
                catch (ImageDecodeException) { refused++; }
                catch (NotSupportedException) { refused++; }
                catch (Exception e) { failures.Add($"damage {k}: {Cause(e)}"); }
            }
            Console.WriteLine($"[report] AVIF sample transforms: {refused} damaged files refused, {read} still readable, {failures.Count} failures");
            NoFailures(failures.Take(40).ToList());
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

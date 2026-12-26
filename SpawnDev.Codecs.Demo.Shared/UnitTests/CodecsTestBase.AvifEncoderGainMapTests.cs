// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Gain maps the AVIF encoder writes: the map against the formula in double precision, and whole files read back by the decoder, which the tests of its own hold against libavif.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static int GainValue(byte[] pixels, int k, bool wide) => wide ? pixels[2 * k] | pixels[2 * k + 1] << 8 : pixels[k] * 257;

    /// <summary>The picture for an HDR display that belongs to an sRGB one: its lights brighter, up to <paramref name="boost"/> times, a little more so in red; RGBA with 16 bits a colour.</summary>
    private static byte[] GainBrighter(byte[] rgba, double boost, int primaries, int transfer)
    {
        double[]? m = primaries == 1 ? null : AvifCurves.Primaries(1, primaries)!;
        var wide = new byte[2 * rgba.Length];
        var light = new double[3];
        for (int i = 0; i < rgba.Length; i += 4)
        {
            for (int c = 0; c < 3; c++) light[c] = GainLight(13, rgba[i + c] / 255.0);
            double most = light.Max(), factor = 1 + (boost - 1) * most * most;
            for (int c = 0; c < 3; c++) light[c] *= factor * (c == 0 ? 1 + 0.2 * most : 1);
            for (int c = 0; c < 4; c++)
            {
                double value = c == 3 ? rgba[i + 3] / 255.0 : GainStored(transfer, Math.Max(0, m == null ? light[c] : m[3 * c] * light[0] + m[3 * c + 1] * light[1] + m[3 * c + 2] * light[2]));
                int v = (int)Math.Round(Math.Clamp(value, 0, 1) * 65535);
                (wide[2 * (i + c)], wide[2 * (i + c) + 1]) = ((byte)v, (byte)(v >> 8));
            }
        }
        return wide;
    }

    [TestMethod(Category = "CpuOnly", Timeout = 60000)]
    public Task AvifEncoderGpu_GainMap_LeavesOutliersOut()
    {
        CpuOnlyTest();
        // 10000 pixels: five on each side may be left out, where nothing lies between them and the others
        var counts = new int[100];
        for (int k = 20; k < 80; k++) counts[k] = 166;
        (counts[2], counts[95]) = (3, 5);
        Equal((2000, 8000), AvifGainMapMaker.WithoutOutliers(counts, 0, 10000, 10000), "both sides");
        counts[2] = 6;
        Equal((200, 8000), AvifGainMapMaker.WithoutOutliers(counts, 0, 10000, 10000), "too many on the left");
        Equal((-1000, 1000), AvifGainMapMaker.WithoutOutliers(new[] { 5000, 5000 }, -1000, 1000, 10000), "nothing to leave out");
        // the larger set of primaries is the one the gain counts in
        True(AvifGainMapMaker.CountsInBase(1, 1) && !AvifGainMapMaker.CountsInBase(1, 9) && AvifGainMapMaker.CountsInBase(9, 1) && !AvifGainMapMaker.CountsInBase(1, 12), "primaries");
        return Task.CompletedTask;
    }

    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_GainMap_FollowsTheFormula()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var maker = new AvifGainMapMaker(acc);
            await maker.EnsureKernelsAsync();
            var failures = new List<string>();
            var report = new List<string>();
            var cases = new (string Name, int W, int H, bool HdrIsBase, int Primaries, int Transfer, AvifGainMapOptions Options)[]
            {
                ("same primaries", 97, 61, false, 1, 16, new()),
                ("BT 2020", 97, 61, false, 9, 16, new()),
                ("BT 2020, half the size", 97, 61, false, 9, 16, new() { Scale = 2 }),
                ("Display P3, HLG, a third", 100, 63, false, 12, 18, new() { Scale = 3 }),
                ("luminance", 97, 61, false, 9, 16, new() { Monochrome = true }),
                ("luminance, an eighth", 97, 61, false, 9, 16, new() { Monochrome = true, Scale = 8 }),
                ("from HDR to SDR", 97, 61, true, 9, 16, new()),
                ("one pixel", 1, 1, false, 9, 16, new() { Scale = 4, AlternateHeadroom = 2 }),
            };
            foreach (var (name, w, h, hdrIsBase, primaries, transfer, options) in cases)
                try
                {
                    byte[] sdr = AvifPicture(w, h, 0, AvifLook.Colour), hdr = GainBrighter(sdr, 6, primaries, transfer), picture = hdrIsBase ? hdr : sdr, other = hdrIsBase ? sdr : hdr;
                    var ofSdr = (Primaries: 1, Transfer: 13);
                    var ofBase = hdrIsBase ? (Primaries: primaries, Transfer: transfer) : ofSdr;
                    var ofOther = hdrIsBase ? ofSdr : (Primaries: primaries, Transfer: transfer);
                    var o = new AvifEncodeOptions { InputFormat = hdrIsBase ? PixelFormat.Rgba16 : PixelFormat.Rgba8, ColorPrimaries = ofBase.Primaries, TransferCharacteristics = ofBase.Transfer };
                    var g = options with { AlternateFormat = hdrIsBase ? PixelFormat.Rgba8 : PixelFormat.Rgba16, AlternatePrimaries = ofOther.Primaries, AlternateTransfer = ofOther.Transfer };
                    using var pictureBuffer = acc.Allocate1D(picture);
                    using var otherBuffer = acc.Allocate1D(other);
                    var (view, info) = await maker.MakeAsync(pictureBuffer.View, otherBuffer.View, w, h, o, g);
                    byte[] map = await DeviceTransfer.DownloadAsync(view, view.Length);

                    int scale = g.Scale, mapWidth = (w + scale - 1) / scale, mapHeight = (h + scale - 1) / scale, channels = g.Monochrome ? 1 : 3;
                    Equal((mapWidth, mapHeight, g.Monochrome), (info.Width, info.Height, info.Monochrome), "size");
                    Equal(!hdrIsBase ? primaries == 1 : true, info.UsesBasePrimaries, "primaries the gain counts in");
                    if (g.AlternateHeadroom == null) True(hdrIsBase ? info.BaseHeadroom > 1 && info.AlternateHeadroom == 0 : info.AlternateHeadroom > 1 && info.BaseHeadroom == 0, $"headrooms {info.BaseHeadroom} and {info.AlternateHeadroom}");

                    // the gain of every pixel, and how far a float's rounding can lead it astray
                    int counts = info.UsesBasePrimaries ? ofBase.Primaries : ofOther.Primaries;
                    double[] same = { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, m0 = ofBase.Primaries == counts ? same : AvifCurves.Primaries(ofBase.Primaries, counts)!, m1 = ofOther.Primaries == counts ? same : AvifCurves.Primaries(ofOther.Primaries, counts)!;
                    double[] own = counts == 1 ? same : AvifCurves.Primaries(counts, 1)!, luma = Enumerable.Range(0, 3).Select(c => 0.21263900587151 * own[c] + 0.71516867876776 * own[3 + c] + 0.07219231536073 * own[6 + c]).ToArray();
                    double[] least = { info.Minimum.Red, info.Minimum.Green, info.Minimum.Blue }, most = { info.Maximum.Red, info.Maximum.Green, info.Maximum.Blue };
                    double[] add0 = { info.BaseOffset.Red, info.BaseOffset.Green, info.BaseOffset.Blue }, add1 = { info.AlternateOffset.Red, info.AlternateOffset.Green, info.AlternateOffset.Blue };
                    var gains = new double[3 * w * h];
                    var unsure = new double[3 * w * h];
                    var outside = new int[3];
                    double[] light0 = new double[3], light1 = new double[3];
                    for (int i = 0; i < w * h; i++)
                    {
                        for (int c = 0; c < 3; c++)
                        {
                            light0[c] = GainLight(ofBase.Transfer, GainValue(picture, 4 * i + c, hdrIsBase) / 65535.0);
                            light1[c] = GainLight(ofOther.Transfer, GainValue(other, 4 * i + c, !hdrIsBase) / 65535.0);
                        }
                        double bright = light0.Max() + light1.Max();
                        double In(double[] m, double[] v, int c) => m[3 * c] * v[0] + m[3 * c + 1] * v[1] + m[3 * c + 2] * v[2];
                        double[] a0 = { In(m0, light0, 0), In(m0, light0, 1), In(m0, light0, 2) }, a1 = { In(m1, light1, 0), In(m1, light1, 1), In(m1, light1, 2) };
                        if (g.Monochrome) (a0, a1) = (Enumerable.Repeat(In(luma, a0, 0), 3).ToArray(), Enumerable.Repeat(In(luma, a1, 0), 3).ToArray());
                        for (int c = 0; c < 3; c++)
                        {
                            double x0 = Math.Max(a0[c] + add0[c], 1e-10), x1 = Math.Max(a1[c] + add1[c], 1e-10), gain = Math.Log2(x1 / x0) * (hdrIsBase ? -1 : 1);
                            unsure[3 * i + c] = 6e-7 * bright * (1 / x0 + 1 / x1) + 1e-7;
                            if (gain < least[c] - unsure[3 * i + c] || gain > most[c] + unsure[3 * i + c]) outside[c]++;
                            gains[3 * i + c] = gain;
                        }
                    }
                    if (outside.Max() > 0.001 * w * h) failures.Add($"{name}: {outside.Max()} of {w * h} gains lie outside of what the map can say");

                    double worst = 0;
                    for (int i = 0; i < mapWidth * mapHeight; i++)
                        for (int c = 0; c < 3; c++)
                        {
                            int left = (int)((long)(i % mapWidth) * w / mapWidth), top = (int)((long)(i / mapWidth) * h / mapHeight);
                            double sum = 0, doubt = 0, range = most[c] - least[c];
                            for (int k = 0; k < scale * scale; k++)
                            {
                                int at = 3 * (Math.Min(top + k / scale, h - 1) * w + Math.Min(left + k % scale, w - 1)) + c;
                                sum += Math.Clamp(gains[at], least[c], most[c]) - least[c];
                                doubt = Math.Max(doubt, unsure[at]);
                            }
                            double expected = range == 0 ? 0 : 65535 * sum / (scale * scale) / range, off = Math.Abs(GainValue(map, 4 * i + c, true) - expected);
                            // (half a step from rounding, a quarter from the bits a sum leaves out)
                            if (off > 0.8 + (range == 0 ? 0 : 65535 * doubt / range) && failures.Count < 20) failures.Add($"{name}: sample {i}, colour {c} is {GainValue(map, 4 * i + c, true)}, not {expected:F2}");
                            worst = Math.Max(worst, off);
                        }
                    for (int i = 0; i < mapWidth * mapHeight; i++) if (GainValue(map, 4 * i + 3, true) != 65535) { failures.Add($"{name}: the map is not opaque"); break; }
                    report.Add($"{name}: headrooms {info.BaseHeadroom:F3} {info.AlternateHeadroom:F3}, gains {string.Join(" ", least.Zip(most, (a, b) => $"{a:F3}..{b:F3}").Take(channels))}, "
                        + $"offsets {string.Join(" ", add0.Concat(add1).Select(v => v.ToString("F4")))}, at most {worst:F2} of 65535 off");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }

            async Task Refused(string what, AvifEncodeOptions o, AvifGainMapOptions g)
            {
                using var enc = new AvifEncoderGpu(acc);
                byte[] rgba = AvifPicture(16, 16, 0, AvifLook.Colour);
                try { await CaughtAsync<ArgumentException>(() => enc.EncodeWithGainMapAsync(rgba, new byte[8 * 16 * 16], 16, 16, o, g)); }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            await Refused("two pictures for SDR displays", new(), new() { AlternateTransfer = 13, AlternatePrimaries = 1 });
            await Refused("the same headrooms", new(), new() { BaseHeadroom = 1, AlternateHeadroom = 1 });
            await Refused("scale 9", new(), new() { Scale = 9 });
            await Refused("scale 0", new(), new() { Scale = 0 });
            await Refused("a headroom below 0", new(), new() { AlternateHeadroom = -1 });
            await Refused("16 bits", new() { BitDepth = 16, Lossless = true, InputFormat = PixelFormat.Rgba16 }, new());
            await Refused("a map of 16 bits", new(), new() { BitDepth = 16 });
            Console.WriteLine("[report] " + string.Join("\n[report] ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_GainMap_ReadsBackAsWritten()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new AvifEncoderGpu(acc);
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            const PixelFormat wide = PixelFormat.Rgba16;
            const ChromaSampling full = ChromaSampling.Yuv444;
            byte[] icc = Enumerable.Range(0, 200).Select(i => (byte)(i * 7)).ToArray();
            "RGB "u8.CopyTo(icc.AsSpan(16));
            var cases = new (string Name, int W, int H, AvifLook Look, bool HdrIsBase, AvifEncodeOptions Options, AvifGainMapOptions Map, double Least)[]
            {
                ("SDR with HDR", 176, 144, AvifLook.Colour, false, new() { Quality = 90 }, new() { Quality = 90 }, 54),
                ("SDR with HDR, map of 10 bits, 4 4 4", 175, 143, AvifLook.Colour, false, new() { Quality = 100, Chroma = full }, new() { Quality = 100, BitDepth = 10, Chroma = full }, 61),
                ("alpha, half the size", 130, 98, AvifLook.SoftEdge, false, new() { Quality = 90 }, new() { Quality = 90, Scale = 2 }, 51),
                ("luminance", 130, 98, AvifLook.Colour, false, new() { Quality = 90 }, new() { Quality = 90, Monochrome = true }, 49),
                ("HDR with SDR, turned", 130, 98, AvifLook.Colour, true, new() { Quality = 95, BitDepth = 10, Chroma = full, MatrixCoefficients = 9, Orientation = 6 }, new() { Quality = 95, Chroma = full }, 46),
                ("grid", 256, 192, AvifLook.Colour, false, new() { Quality = 90, GridColumns = 2, GridRows = 2, IccProfile = icc }, new() { Quality = 90, AlternateIccProfile = icc[..150] }, 54),
            };
            foreach (var (name, w, h, look, hdrIsBase, options, mapOptions, least) in cases)
                try
                {
                    byte[] sdr = AvifPicture(w, h, 0, look), hdr = GainBrighter(sdr, 5, 9, 16), picture = hdrIsBase ? hdr : sdr, other = hdrIsBase ? sdr : hdr;
                    var o = hdrIsBase ? options with { InputFormat = wide, ColorPrimaries = 9, TransferCharacteristics = 16 } : options;
                    var g = hdrIsBase ? mapOptions with { AlternateFormat = PixelFormat.Rgba8, AlternatePrimaries = 1, AlternateTransfer = 13 } : mapOptions;
                    byte[] file = await enc.EncodeWithGainMapAsync(picture, other, w, h, o, g), alone = await enc.EncodeAsync(picture, w, h, o);
                    True(file.Length <= AvifEncoderGpu.GetMaxEncodedSize(w, h, o, g), "the most a file takes");
                    var facts = await dec.ReadFileInfoAsync(file);
                    True(facts.HasGainMap, "a gain map that counts");
                    Equal(o.Orientation ?? 1, facts.Info.Orientation, "orientation");
                    Equal((o.GridColumns, o.GridRows), (facts.GridColumns, facts.GridRows), "grid");
                    var info = await dec.ReadGainMapInfoAsync(file) ?? throw new InvalidOperationException("no gain map");
                    int scale = g.Scale;
                    Equal(((w + scale - 1) / scale, (h + scale - 1) / scale, g.BitDepth, g.Monochrome), (info.Width, info.Height, info.BitDepth, info.Monochrome), "the map");
                    Equal((g.AlternatePrimaries, g.AlternateTransfer), (info.AlternatePrimaries, info.AlternateTransfer), "the second picture's colours");
                    True((g.AlternateIccProfile ?? Array.Empty<byte>()).AsSpan().SequenceEqual(info.AlternateIccProfile ?? Array.Empty<byte>()), "the second picture's profile");

                    // for the display the picture is for: as without a gain map
                    byte[] plain = (await dec.DecodeAsync(alone, wide)).Pixels, shown = (await dec.DecodeAsync(file, wide)).Pixels;
                    if (FirstDifference(plain, shown) != plain.Length) failures.Add($"{name}: the picture itself is another one than without a gain map");
                    DumpAvif("gain map " + name, file, hdrIsBase ? AvifNarrowPixels(hdr) : sdr, (await dec.DecodeAsync(file)).Pixels, w, h);
                    // for the other: the second picture
                    byte[] made = (await dec.DecodeAsync(file, wide, new() { DisplayHeadroom = info.AlternateHeadroom })).Pixels;
                    var (colours, alphas) = AvifWidePsnr(hdrIsBase ? other.SelectMany(b => new[] { b, b }).ToArray() : other, made);
                    if (colours < least) failures.Add($"{name}: the second picture with {colours:F1} dB, at least {least} expected");
                    if (alphas < 29) failures.Add($"{name}: its alpha with {alphas:F1} dB");
                    report.Add($"{name}: {file.Length} B, {alone.Length} without the map; second picture {colours:F1} dB, headrooms {info.BaseHeadroom:F3} {info.AlternateHeadroom:F3}");

                    // the finished map into another file, as a grid where it is large enough
                    var again = info with { GridColumns = info.Width >= 128 && info.Width % 2 == 0 ? 2 : 1, BitDepth = 12, Chroma = full };
                    using var pictureBuffer = acc.Allocate1D(picture);
                    using var mapBuffer = acc.Allocate1D<byte>(8L * info.Width * info.Height);
                    using var output = acc.Allocate1D<byte>(1 << 22);
                    using var fileBuffer = acc.Allocate1D(file);
                    await dec.DecodeGainMapAsync(fileBuffer.View, file.Length, mapBuffer.View, wide);
                    int length = await enc.EncodeWithGainMapAsync(pictureBuffer.View, w, h, mapBuffer.View, wide, again, 100, output.View, o);
                    byte[] second = await DeviceTransfer.DownloadAsync(output.View, length);
                    var read = await dec.ReadGainMapInfoAsync(second) ?? throw new InvalidOperationException("no gain map in the second file");
                    Equal(again with { AlternateIccProfile = null, Chroma = info.Monochrome ? read.Chroma : full }, read with { AlternateIccProfile = null }, "what the second file says of the map");
                    byte[] madeAgain = (await dec.DecodeAsync(second, wide, new() { DisplayHeadroom = info.AlternateHeadroom })).Pixels;
                    double alike = AvifWidePsnr(made, madeAgain).Colour;
                    if (alike < 50) failures.Add($"{name}: from the copied map the second picture is another one: {alike:F1} dB");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            Console.WriteLine("[report] " + string.Join("\n[report] ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

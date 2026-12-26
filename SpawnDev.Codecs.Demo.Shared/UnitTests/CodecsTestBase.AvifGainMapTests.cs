// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Gain maps in AVIF files (ISO 21496-1). Three truths: 28 combinations of curves, primaries, gains and displays in double precision (scripts/images/
// make_avif_gainmap_fixtures.py, which checks libavif 1.4.2 against them), the same arithmetic written down here a second time in double precision, for whole files, and libavif's test files for what is to be
// read, left alone or refused.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string AvifGainPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.AvifGainMap.";

    /// <summary>Libavif's files with a gain map that counts: the picture's size, the map's, and its grid.</summary>
    private static readonly (string Name, int Width, int Height, int MapWidth, int MapHeight, int Columns, int Rows)[] AvifGainFiles =
    {
        ("unsupported_gainmap_writer_version_with_extra_bytes", 100, 100, 50, 50, 1, 1),   // (a newer writer may add some)
        ("color_nogrid_alpha_nogrid_gainmap_grid", 128, 200, 128, 160, 2, 2),
        ("color_grid_gainmap_different_grid", 512, 600, 128, 160, 2, 2),
        ("color_grid_alpha_grid_gainmap_nogrid", 512, 600, 64, 80, 1, 1),
    };

    private static byte[] AvifGainFile(string name) => ReadEmbedded(AvifGainPrefix + name + ".avif");

    private static int FindBytes(byte[] file, ReadOnlySpan<byte> what, int nth = 0)
    {
        int at = -1;
        for (int k = 0; k <= nth; k++)
        {
            int next = file.AsSpan(at + 1).IndexOf(what);
            True(next >= 0, "the bytes to change are not in the file");
            at += 1 + next;
        }
        return at;
    }

    /// <summary>Which files have a gain map, its numbers, what a display gets, and files that are wrong: their base picture must stay readable.</summary>
    [TestMethod(Category = "CpuOnly", Timeout = 120000)]
    public async Task AvifDecoderGpu_GainMap_WhatFilesSay_AndDamage()
    {
        CpuOnlyTest();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            foreach (var x in AvifGainFiles)
                try
                {
                    byte[] file = AvifGainFile(x.Name);
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal((x.Width, x.Height), (facts.Info.Width, facts.Info.Height), "size");
                    True(facts.HasGainMap, "no gain map");
                    True(facts.AppliedHeadroom == null, "a headroom without a display");
                    Equal((2, 16), (facts.ColorPrimaries, facts.TransferCharacteristics), "the base's colours");
                    var map = (await dec.ReadGainMapInfoAsync(file))!;
                    Equal((x.MapWidth, x.MapHeight, x.Columns, x.Rows), (map.Width, map.Height, map.GridColumns, map.GridRows), "the map's size and grid");
                    Equal((3.0, 0.0, true, 1, 13), (map.BaseHeadroom, map.AlternateHeadroom, map.UsesBasePrimaries, map.AlternatePrimaries, map.AlternateTransfer), "headrooms and colours");
                    Equal((-1.0, -1.0 / 2, -1.0 / 3), map.Minimum, "minimum");
                    Equal((11.0, 6.0, 13.0 / 3), map.Maximum, "maximum");
                    Equal((1.0, 0.5, 1.0 / 3), map.Gamma, "gamma");
                    Equal((0.0, 0.01, 0.02), map.BaseOffset, "base offset");
                    Equal((0.0, 0.02, 0.04), map.AlternateOffset, "alternate offset");
                    foreach (var (display, applied, primaries, transfer) in new[] { (0.0, 0.0, 1, 13), (1.5, 1.5, 1, 13), (3.0, 3.0, 2, 16), (4.0, 3.0, 2, 16) })
                    {
                        var f = await dec.ReadFileInfoAsync(file, new AvifDecodeOptions { DisplayHeadroom = display });
                        Equal(((double?)applied, primaries, transfer), (f.AppliedHeadroom, f.ColorPrimaries, f.TransferCharacteristics), $"for a display of {display}");
                    }
                    var chosen = await dec.ReadFileInfoAsync(file, new AvifDecodeOptions { DisplayHeadroom = 1, OutputPrimaries = 9, OutputTransfer = 18 });
                    Equal((9, 18), (chosen.ColorPrimaries, chosen.TransferCharacteristics), "chosen colours");
                }
                catch (Exception e) { failures.Add($"{x.Name}: {Cause(e)}"); }

            async Task None(byte[] file, string how)
            {
                try
                {
                    var facts = await dec.ReadFileInfoAsync(file, new AvifDecodeOptions { DisplayHeadroom = 1 });
                    if (facts.HasGainMap || facts.AppliedHeadroom != null || await dec.ReadGainMapInfoAsync(file) != null) failures.Add($"{how}: has a gain map");
                    await ThrowsAsync<InvalidOperationException>(() => dec.DecodeGainMapAsync(file), $"{how}: the map's picture");
                }
                catch (Exception e) { failures.Add($"{how}: {Cause(e)}"); }
            }
            async Task Refused(byte[] file, string how)
            {
                try
                {
                    True((await dec.ReadFileInfoAsync(file)).HasGainMap, "the map is not seen");
                    await ThrowsAsync<ImageDecodeException>(() => dec.ReadGainMapInfoAsync(file), "its numbers");
                    await ThrowsAsync<ImageDecodeException>(() => dec.ReadFileInfoAsync(file, new AvifDecodeOptions { DisplayHeadroom = 1 }), "for a display");
                }
                catch (Exception e) { failures.Add($"{how}: {Cause(e)}"); }
            }
            await None(AvifGainFile("unsupported_gainmap_version"), "a version that is not known");
            await None(AvifGainFile("unsupported_gainmap_minimum_version"), "a map for newer readers");
            await Refused(AvifGainFile("supported_gainmap_writer_version_with_extra_bytes"), "bytes too many");

            byte[] good = AvifGainFile("color_nogrid_alpha_nogrid_gainmap_grid");
            byte[] With(int at, params byte[] bytes)
            {
                var changed = (byte[])good.Clone();
                bytes.CopyTo(changed, at);
                return changed;
            }
            static byte[] Number(int v)
            {
                var b = new byte[4];
                BinaryPrimitives.WriteInt32BigEndian(b, v);
                return b;
            }
            // the numbers: version, two versions, flags (three colours, base's primaries), then the headrooms 6/2 and 0/1
            int numbers = FindBytes(good, new byte[] { 0, 0, 0, 0, 0, 0xC0, 0, 0, 0, 6, 0, 0, 0, 2 }), group = FindBytes(good, "altr"u8) + 16;
            Equal((3, 1), (BinaryPrimitives.ReadInt32BigEndian(good.AsSpan(group)), BinaryPrimitives.ReadInt32BigEndian(good.AsSpan(group + 4))), "the group's items");
            await None(With(FindBytes(good, "tmap"u8), "miaf"u8.ToArray()), "without the brand");
            await None(With(group, Number(1).Concat(Number(3)).ToArray()), "the base picture preferred");
            await None(With(group, Number(3).Concat(Number(2)).ToArray()), "a group without the base picture");
            await None(With(FindBytes(good, "altr"u8), "free"u8.ToArray()), "without a group");
            await Refused(With(numbers + 10, Number(0)), "a headroom over 0");
            await Refused(With(numbers + 5, 0x40), "one colour with the numbers of three");
            for (int channel = 0; channel < 3; channel++)
            {
                int at = numbers + 22 + 40 * channel;
                for (int k = 0; k < 5; k++) await Refused(With(at + 8 * k + 4, Number(0)), $"channel {channel}, number {k} over 0");
                await Refused(With(at + 8, Number(-1000)), $"channel {channel}: the largest gain below the smallest");
                await Refused(With(at + 16, Number(0)), $"channel {channel}: a gamma of 0");
            }

            var random = new Random(5);
            int refused = 0, read = 0;
            for (int k = 0; k < 3000; k++)
            {
                byte[] bad = AvifGainFile(AvifGainFiles[k % 2 == 0 ? 1 : 0].Name);
                int first = FindBytes(bad, "meta"u8), end = Math.Min(bad.Length, 1150);
                for (int n = k % 3; n >= 0; n--) bad[random.Next(first, end)] = (byte)(k % 4 < 2 ? random.Next(256) : k % 8 < 4 ? 255 : 0);
                try
                {
                    await dec.ReadGainMapInfoAsync(bad);
                    await dec.ReadFileInfoAsync(bad, new AvifDecodeOptions { DisplayHeadroom = 1 });
                    read++;
                }
                catch (ImageDecodeException) { refused++; }
                catch (NotSupportedException) { refused++; }
                catch (Exception e) { failures.Add($"damage {k}: {Cause(e)}"); }
            }

            foreach (double wrong in new[] { -0.1, double.NaN, double.PositiveInfinity })
                await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeAsync(good, options: new AvifDecodeOptions { DisplayHeadroom = wrong }), $"a headroom of {wrong}");
            await ThrowsAsync<ArgumentException>(() => dec.DecodeAsync(good, options: new AvifDecodeOptions { OutputTransfer = 13 }), "a curve without a display");
            foreach (var x in AvifFixtures()) if ((await dec.ReadFileInfoAsync(x.File)).HasGainMap) failures.Add($"{x.Name}: has a gain map");
            Console.WriteLine($"[report] AVIF gain maps: {refused} damaged files refused, {read} still readable, {failures.Count} failures");
            NoFailures(failures.Take(40).ToList());
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    // ------------------------------------------------------------------
    // The arithmetic a second time, in double precision
    // ------------------------------------------------------------------

    /// <summary>H.273's transfer curves from a stored value to light, white of an SDR picture = 1, and back.</summary>
    private static double GainLight(int transfer, double v)
    {
        static double Broken(double v, double a, double b, double slope, double power) => v < slope * b ? v / slope : Math.Pow((v + a) / (1 + a), power);
        switch (transfer)
        {
            case 1 or 6 or 14 or 15: return Broken(v, 0.09929682680944, 0.018053968510807, 4.5, 1 / 0.45);
            case 2 or 13: return Broken(v, 0.0550107189475866, 0.0030412825601275209, 12.92, 2.4);
            case 8: return v;
            case 16:
                double p = Math.Pow(v, 32.0 / 2523);
                return Math.Pow(Math.Max(p - 107.0 / 128, 0) / (2413.0 / 128 - 2392.0 / 128 * p), 8192.0 / 1305) * 10000 / 203;
            case 18: return Math.Pow((v <= 0.5 ? 4 * v * v : Math.Exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12, 1.2) * 1000 / 203;
            default: throw new ArgumentOutOfRangeException(nameof(transfer));
        }
    }

    private static double GainStored(int transfer, double light)
    {
        static double Broken(double l, double a, double b, double slope, double power) => l < b ? l * slope : (1 + a) * Math.Pow(l, power) - a;
        if (light <= 0) return 0;
        switch (transfer)
        {
            case 1 or 6 or 14 or 15: return Broken(light, 0.09929682680944, 0.018053968510807, 4.5, 0.45);
            case 2 or 13: return Broken(light, 0.0550107189475866, 0.0030412825601275209, 12.92, 1 / 2.4);
            case 8: return light;
            case 16:
                double p = Math.Pow(light * 203 / 10000, 1305.0 / 8192);
                return Math.Pow((107.0 / 128 + 2413.0 / 128 * p) / (1 + 2392.0 / 128 * p), 2523.0 / 32);
            case 18:
                double scene = 12 * Math.Pow(light * 203 / 1000, 1 / 1.2);
                return scene <= 1 ? Math.Sqrt(scene) / 2 : 0.17883277 * Math.Log(scene - 0.28466892) + 0.55991073;
            default: throw new ArgumentOutOfRangeException(nameof(transfer));
        }
    }

    /// <summary>The picture with the gain map applied, both given as RGBA16 and without a change of primaries, before it is rounded: values from 0 to <paramref name="max"/>.</summary>
    private static double[] GainTruth(byte[] picture, int width, int height, int fromTransfer, byte[] map, int mapWidth, int mapHeight, AvifGainMapInfo info, double weight, int toTransfer, int max)
    {
        static double[] Three((double Red, double Green, double Blue) v) => new[] { v.Red, v.Green, v.Blue };
        double[] low = Three(info.Minimum), high = Three(info.Maximum), gamma = Three(info.Gamma), add = Three(info.BaseOffset), take = Three(info.AlternateOffset);
        double At(int x, int y, int c) => BinaryPrimitives.ReadUInt16LittleEndian(map.AsSpan(8 * (Math.Clamp(y, 0, mapHeight - 1) * mapWidth + Math.Clamp(x, 0, mapWidth - 1)) + 2 * c)) / 65535.0;
        var result = new double[4 * width * height];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                double mx = (x + 0.5) * mapWidth / width - 0.5, my = (y + 0.5) * mapHeight / height - 0.5;
                int x0 = (int)Math.Floor(mx), y0 = (int)Math.Floor(my);
                double fx = mx - x0, fy = my - y0;
                int i = 4 * (y * width + x);
                for (int c = 0; c < 3; c++)
                {
                    double m = (At(x0, y0, c) * (1 - fx) + At(x0 + 1, y0, c) * fx) * (1 - fy) + (At(x0, y0 + 1, c) * (1 - fx) + At(x0 + 1, y0 + 1, c) * fx) * fy;
                    double light = GainLight(fromTransfer, BinaryPrimitives.ReadUInt16LittleEndian(picture.AsSpan(2 * (i + c))) / 65535.0);
                    double gain = Math.Pow(2, weight * (low[c] + (high[c] - low[c]) * Math.Pow(m, 1 / gamma[c])));
                    result[i + c] = Math.Clamp(GainStored(toTransfer, (light + add[c]) * gain - take[c]), 0, 1) * max;
                }
                result[i + 3] = BinaryPrimitives.ReadUInt16LittleEndian(picture.AsSpan(2 * (i + 3))) / 65535.0 * max;
            }
        return result;
    }

    // ------------------------------------------------------------------
    // Pixels
    // ------------------------------------------------------------------

    /// <summary>
    /// The kernel alone against the exact results: 16 bits within 1, 8 bits the nearest value; and one digest of all results, so that every backend has to write the same.
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_GainMap_IsExact_AndEveryBackendAgrees()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            const int width = 32, height = 16, pixels = width * height;
            byte[] data = Gunzip(ReadEmbedded(AvifGainPrefix + "cases.gz")), picture = data[..(8 * pixels)], map = data[(8 * pixels)..(16 * pixels)];
            string[] lines = System.Text.Encoding.ASCII.GetString(ReadEmbedded(AvifGainPrefix + "cases.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Equal(28, lines.Length, "cases");
            Equal((16 + 6 * lines.Length) * pixels, data.Length, "bytes");
            using var mapper = new AvifToneMapper(acc);
            await mapper.EnsureKernelsAsync();
            using var pictureOn = DeviceVerify.Upload(acc, picture);
            using var mapOn = DeviceVerify.Upload(acc, map);
            var failures = new List<string>();
            using var digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            int furthest = 0, off = 0;
            for (int k = 0; k < lines.Length; k++)
            {
                string[] c = lines[k].TrimEnd('\r').Split('\t');
                static double Fraction(string t) => double.Parse(t.Split('/')[0], CultureInfo.InvariantCulture) / double.Parse(t.Split('/')[1], CultureInfo.InvariantCulture);
                double[] Row(int n) => c.Skip(9 + 3 * n).Take(3).Select(Fraction).ToArray();
                var tone = new AvifToneMap(Fraction(c[7]), Fraction(c[8]), Row(0), Row(1), Row(2), Row(3), Row(4), c[3] == "1");
                var ofBase = (int.Parse(c[0]), int.Parse(c[1]));
                var goal = AvifToneMapper.Goal(tone, double.Parse(c[4], CultureInfo.InvariantCulture), ofBase, (int.Parse(c[2]), 2), int.Parse(c[5]), int.Parse(c[6]));
                foreach (var format in new[] { PixelFormat.Rgba16, PixelFormat.Rgba8 })
                {
                    int size = pixels * ImageInfo.BytesPerPixel(format), wrong = 0;
                    using var output = DeviceVerify.Poisoned(acc, size);
                    mapper.Apply(pictureOn.View, width, height, ofBase, mapOn.View, width, height, tone, int.Parse(c[2]), goal, output.View, format);
                    byte[] got = await DeviceTransfer.DownloadAsync(output.View, size);
                    digest.AppendData(got);
                    string first = "";
                    for (int i = 0; i < 4 * pixels; i++)
                    {
                        int stored = BinaryPrimitives.ReadUInt16LittleEndian(picture.AsSpan(2 * i));
                        int want = i % 4 == 3 ? stored : BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(16 * pixels + k * 6 * pixels + 2 * (i / 4 * 3 + i % 4)));
                        int have = format == PixelFormat.Rgba16 ? BinaryPrimitives.ReadUInt16LittleEndian(got.AsSpan(2 * i)) : got[i], difference;
                        if (format == PixelFormat.Rgba8) difference = Math.Max(0, Math.Abs(257 * have - want) - 128);   // (0: it is the nearest)
                        else
                        {
                            difference = Math.Abs(have - want);
                            furthest = Math.Max(furthest, difference);
                            if (difference > 0) off++;
                        }
                        if (difference > (i % 4 == 3 ? 0 : 1) && wrong++ == 0) first = $"pixel {i / 4} channel {i % 4}: {have}, exact {want}, base {stored}";
                    }
                    if (wrong > 0) failures.Add($"case {k} ({string.Join(" ", c.Take(9))}) {format}: {wrong} values, first {first}");
                }
            }
            string all = Convert.ToHexString(digest.GetHashAndReset());
            Console.WriteLine($"[report] {acc.AcceleratorType}: gain maps, {lines.Length} cases, {off} of {lines.Length * 3 * pixels} values differ, by {furthest} at most, digest {all[..16]}, {failures.Count} failures");
            if (all[..16] != "B322A4359FE93242") failures.Add($"digest {all[..16]}: not the bits other backends write");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Whole files: without a display, and for the one the base picture is made for, the bytes are those of the same file without a gain map; for others the picture is what the arithmetic
    /// above gives, map enlarged and all, also turned and through views.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_GainMap_WholeFiles()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            double furthest8 = 0, furthest16 = 0;
            foreach (var x in AvifGainFiles)
                try
                {
                    byte[] file = AvifGainFile(x.Name), without = (byte[])file.Clone();
                    "miaf"u8.CopyTo(without.AsSpan(FindBytes(without, "tmap"u8)));   // (the brand: no gain map then)
                    foreach (var format in new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 })
                    {
                        byte[] plain = (await dec.DecodeAsync(without, format)).Pixels;
                        EqualBytes(plain, (await dec.DecodeAsync(file, format)).Pixels, $"{format} without a display");
                        EqualBytes(plain, (await dec.DecodeAsync(file, format, new AvifDecodeOptions { DisplayHeadroom = 7 })).Pixels, $"{format} for the base's display");
                    }
                    byte[] picture = (await dec.DecodeAsync(without, PixelFormat.Rgba16)).Pixels;
                    var map = await dec.DecodeGainMapAsync(file, PixelFormat.Rgba16);
                    var info = (await dec.ReadGainMapInfoAsync(file))!;
                    Equal((x.MapWidth, x.MapHeight), (map.Info.Width, map.Info.Height), "the map's size");
                    byte[] small = (await dec.DecodeGainMapAsync(file)).Pixels;
                    for (int i = 0; i < small.Length; i++)
                        if (Math.Abs(257 * small[i] - BinaryPrimitives.ReadUInt16LittleEndian(map.Pixels.AsSpan(2 * i))) > 129) throw new Exception($"the map's sample {i} is {small[i]} in 8 bits, not so in 16");
                    foreach (var (display, transfer, format) in new[] { (0.0, 13, PixelFormat.Rgba8), (0.0, 13, PixelFormat.Rgba16), (1.25, 16, PixelFormat.Rgba16), (2.5, 18, PixelFormat.Rgba8) })
                    {
                        // the alternate picture (SDR) is reached with -1: the numbers go from the darker picture to the brighter one
                        double[] truth = GainTruth(picture, x.Width, x.Height, 16, map.Pixels, x.MapWidth, x.MapHeight, info, -(3 - display) / 3, transfer, format == PixelFormat.Rgba16 ? 65535 : 255);
                        var options = new AvifDecodeOptions { DisplayHeadroom = display, OutputPrimaries = 1, OutputTransfer = transfer };
                        byte[] got = (await dec.DecodeAsync(file, format, options)).Pixels;
                        double worst = 0;
                        int at = 0;
                        for (int i = 0; i < truth.Length; i++)
                        {
                            double d = Math.Abs(truth[i] - (format == PixelFormat.Rgba16 ? BinaryPrimitives.ReadUInt16LittleEndian(got.AsSpan(2 * i)) : got[i]));
                            if (d > worst) (worst, at) = (d, i);
                        }
                        if (format == PixelFormat.Rgba16) furthest16 = Math.Max(furthest16, worst); else furthest8 = Math.Max(furthest8, worst);
                        // half a step of rounding, and floats
                        if (worst > (format == PixelFormat.Rgba16 ? 0.6 : 0.501)) failures.Add($"{x.Name}, display {display}, curve {transfer}, {format}: off by {worst:F2} at pixel {at / 4 % x.Width}, {at / 4 / x.Width} channel {at % 4}, want {truth[at]:F2}");

                        using var on = DeviceVerify.Upload(acc, file.Concat(new byte[13]).ToArray());
                        using var output = DeviceVerify.Poisoned(acc, got.Length);
                        await dec.DecodeAsync(on.View, file.Length, output.View, format, options);
                        EqualBytes(got, await DeviceTransfer.DownloadAsync(output.View, got.Length), "through views");
                    }
                    using var mapOutput = DeviceVerify.Poisoned(acc, small.Length);
                    using var fileOn = DeviceVerify.Upload(acc, file);
                    await dec.DecodeGainMapAsync(fileOn.View, file.Length, mapOutput.View);
                    EqualBytes(small, await DeviceTransfer.DownloadAsync(mapOutput.View, small.Length), "the map through views");
                    using var little = acc.Allocate1D<byte>(small.Length - 1);
                    await ThrowsAsync<ArgumentException>(() => dec.DecodeGainMapAsync(fileOn.View, file.Length, little.View), "a view too small for the map");
                }
                catch (Exception e) { failures.Add($"{x.Name}: {Cause(e)}"); }

            // no gain map: a display changes nothing, a curve is applied to the base picture; and a sequence, frame by frame
            foreach (string name in new[] { "libavif_420_full", "clap_irot_imir", "ffmpeg_sequence_10" })
            {
                var x = AvifFixtures().Single(f => f.Name == name);
                var facts = await dec.ReadFileInfoAsync(x.File);
                foreach (bool shown in new[] { false, true })
                {
                    var plain = new List<byte[]>();
                    await dec.DecodeFramesAsync(x.File, (_, image) => { plain.Add(image.Pixels); return Task.CompletedTask; }, format: PixelFormat.Rgba16, options: new AvifDecodeOptions { ApplyTransforms = shown });
                    int frame = 0;
                    await dec.DecodeFramesAsync(x.File, (_, image) => { EqualBytes(plain[frame++], image.Pixels, $"{name} with a display"); return Task.CompletedTask; }, format: PixelFormat.Rgba16,
                        options: new AvifDecodeOptions { ApplyTransforms = shown, DisplayHeadroom = 1 });
                    Equal(plain.Count, frame, $"{name}: frames");
                    frame = 0;
                    await dec.DecodeFramesAsync(x.File, (_, image) =>
                    {
                        byte[] from = plain[frame++];
                        for (int i = 0; i < image.Pixels.Length / 2; i++)
                        {
                            int before = BinaryPrimitives.ReadUInt16LittleEndian(from.AsSpan(2 * i)), have = BinaryPrimitives.ReadUInt16LittleEndian(image.Pixels.AsSpan(2 * i));
                            double want = i % 4 == 3 ? before : 65535 * GainStored(8, GainLight(facts.TransferCharacteristics, before / 65535.0));
                            if (Math.Abs(have - want) > 0.52) throw new Exception($"{name}, linear, frame {frame - 1}, value {i}: {have}, want {want:F2}");
                        }
                        return Task.CompletedTask;
                    }, format: PixelFormat.Rgba16, options: new AvifDecodeOptions { ApplyTransforms = shown, DisplayHeadroom = 0, OutputTransfer = 8 });
                    Equal(plain.Count, frame, $"{name}: frames in linear light");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: files with gain maps, furthest from the exact values {furthest8:F3} of 255 and {furthest16:F2} of 65535, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

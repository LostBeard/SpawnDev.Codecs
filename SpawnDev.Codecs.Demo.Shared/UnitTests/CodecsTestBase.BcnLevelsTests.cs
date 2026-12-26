// Tests for BcnEncodeOptions (BcnEncoderGpu, RgbcxEncoderGpu): BC1 to BC5 blocks at rgbcx's quality levels.
//
// Truth: rgbcx itself (bc7enc_rdo, built by scripts/texture/bcref; TestData/BcnEnc/levels.*, scripts/texture/make_rgbcx_fixtures.py): 173 cases over a picture of all kinds of blocks,
// every level, with and without three colours and transparent black, all four interpolations, every radius class and kind of one-channel block; the blocks' SHA-256 has to be the same
// on every backend. What rgbcx does not have is judged through our decoder (bit-exact with the reference decoders): transparent pixels in BC1, BC2, and signed channels, where a
// search on the host says what the least error is.
//
// What can fail: a float that is fused, regrouped or not correctly rounded; the order in which equal candidates are met; a wrong table or rank; the two state buffers' order; blocks
// over the picture's edge; a wave's first block.
//
// CODECS_DUMP_DIR: the blocks of every case go there (scripts/texture/check_rgbcx_blocks.py names the first wrong block).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Texture;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const int BcnLevelsSide = 256;

    private sealed record BcnLevelCase(string Name, BcnFormat Format, int Width, int Height, BcnEncodeOptions Options, string Sha256);

    private static List<BcnLevelCase> BcnLevelCases()
    {
        var cases = new List<BcnLevelCase>();
        foreach (var line in ReadEmbeddedText(BcnEncPrefix + "levels.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            var c = line.TrimEnd('\r').Split('\t');
            var format = c[0] switch { "bc1" => BcnFormat.Bc1, "bc3" => BcnFormat.Bc3, "bc4" => BcnFormat.Bc4, "bc5" => BcnFormat.Bc5, _ => throw new Exception(c[0]) };
            cases.Add(new BcnLevelCase(string.Join("_", c[..9]), format, int.Parse(c[1]), int.Parse(c[2]), new BcnEncodeOptions
            {
                Level = int.Parse(c[3]), ThreeColors = c[4] == "1", TransparentBlack = c[5] == "1", Interpolation = (BcnInterpolation)int.Parse(c[6]),
                ChannelRadius = int.Parse(c[7]), ChannelModes = (BcnChannelModes)int.Parse(c[8]),
            }, c[9]));
        }
        return cases;
    }

    /// <summary>The upper left corner of the levels' picture.</summary>
    private static byte[] BcnLevelsPicture(int width, int height)
    {
        byte[] whole = Gunzip(ReadEmbedded(BcnEncPrefix + "levels.rgba.gz"));
        var part = new byte[4 * width * height];
        for (int y = 0; y < height; y++) System.Array.Copy(whole, 4 * y * BcnLevelsSide, part, 4 * y * width, 4 * width);
        return part;
    }

    private async Task BcnLevelsAsync(Func<BcnLevelCase, bool> which, int least, int wave = RgbcxEncoderGpu.DefaultWave)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc, wave);
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            if (dump != null) System.IO.Directory.CreateDirectory(System.IO.Path.Combine(dump, "bcn"));
            var failures = new List<string>();
            int cases = 0;
            foreach (var c in BcnLevelCases().Where(which))
            {
                cases++;
                using var dIn = DeviceVerify.Upload(acc, BcnLevelsPicture(c.Width, c.Height), 9);
                int size = (int)BcnDecoderGpu.BlocksSize(c.Format, c.Width, c.Height);
                using var dOut = DeviceVerify.Poisoned(acc, size + 13);
                await enc.EncodeAsync(dIn.View, c.Width, c.Height, c.Format, c.Options, dOut.View);
                byte[] all = await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length);
                if (dump != null) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, "bcn", c.Name + ".bin"), all[..size]);
                if (Sha256Text(all.AsSpan(0, size))[..32] != c.Sha256) failures.Add($"{c.Name}: not rgbcx's blocks");
                if (all.AsSpan(size).IndexOfAnyExcept(all[^1]) >= 0) failures.Add($"{c.Name}: wrote past the blocks");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases - failures.Count} of {cases} cases are rgbcx's");
            True(cases >= least, $"only {cases} cases");
            True(failures.Count == 0, $"{failures.Count} of {cases}:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Levels 0 to 8: improved ends, one to eight orderings.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Levels0To8_ByteIdenticalWithRgbcx() => BcnLevelsAsync(c => c.Format == BcnFormat.Bc1 && c.Options.Level <= 8, 45);

    /// <summary>Levels 9 to 12: the two colours next to a pixel's place (a division), up to 32 orderings.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Levels9To12_ByteIdenticalWithRgbcx() => BcnLevelsAsync(c => c.Format == BcnFormat.Bc1 && c.Options.Level is >= 9 and <= 12, 28);

    /// <summary>Levels 13 to 18: two starts, up to 128 orderings and the search.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Levels13To18_ByteIdenticalWithRgbcx() => BcnLevelsAsync(c => c.Format == BcnFormat.Bc1 && c.Options.Level >= 13, 42);

    /// <summary>BC3, BC4 and BC5: every radius class, both kinds of blocks.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Channels_ByteIdenticalWithRgbcx() => BcnLevelsAsync(c => c.Format != BcnFormat.Bc1, 55);

    /// <summary>The same blocks in launches of 100: the waves' first blocks, and the state buffers that are used again.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_LevelsInSmallWaves_ByteIdenticalWithRgbcx()
        => BcnLevelsAsync(c => c.Width == 126 && c.Options.Level is 0 or 7 or 10 && c.Options.ChannelRadius < 8, 8, 100);

    /// <summary>
    /// BC1 with transparent pixels: they come back transparent and all others opaque, blocks without any are the ones of BC1, and the opaque pixels are closer than in the quick
    /// coder's blocks; BC2: the colours of BC3 and the alphas of the quick coder.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task BcnEncoderGpu_Levels_TransparentPixels_AndBc2()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            const int w = 126, h = 127;
            byte[] rgba = BcnLevelsPicture(w, h);
            int across = (w + 3) / 4, count = across * ((h + 3) / 4);
            // a third of the blocks have no transparent pixel, some have nothing else
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int block = y / 4 * across + x / 4, i = 4 * (y * w + x) + 3;
                    if (block % 3 == 0) rgba[i] = (byte)(128 + rgba[i] / 2);
                    if (block % 13 == 1) rgba[i] = (byte)(rgba[i] / 2);
                }
            foreach (int level in new[] { 0, 4, 10, 14 })
            {
                var options = new BcnEncodeOptions { Level = level };
                byte[] clear = await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc1Alpha, options), opaque = await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc1, options);
                byte[] shown = await dec.DecodeAsync(clear, BcnFormat.Bc1Alpha, w, h), quick = await dec.DecodeAsync(await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc1Alpha), BcnFormat.Bc1Alpha, w, h);
                var some = new bool[count];
                double ours = 0, theirs = 0;
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        int i = 4 * (y * w + x);
                        bool transparent = rgba[i + 3] < 128;
                        Equal(transparent ? 0 : 255, (int)shown[i + 3], $"level {level}: alpha at {x}, {y}");
                        if (transparent) some[y / 4 * across + x / 4] = true;
                        else
                            for (int c = 0; c < 3; c++)
                            {
                                ours += (shown[i + c] - rgba[i + c]) * (shown[i + c] - rgba[i + c]);
                                theirs += (quick[i + c] - rgba[i + c]) * (quick[i + c] - rgba[i + c]);
                            }
                    }
                for (int b = 0; b < count; b++)
                    if (!some[b]) True(clear.AsSpan(8 * b, 8).SequenceEqual(opaque.AsSpan(8 * b, 8)), $"level {level}: block {b} has no transparent pixel and is not BC1's");
                Console.WriteLine($"[report] {acc.AcceleratorType} BC1 with transparent pixels, level {level}: squared error {ours}, the quick coder's {theirs}");
                True(ours < theirs, $"level {level}: squared error {ours}, the quick coder's {theirs}");

                byte[] bc2 = await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc2, options), bc3 = await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc3, options);
                byte[] alphas = await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc2);
                for (int b = 0; b < count; b++)
                {
                    True(bc2.AsSpan(16 * b + 8, 8).SequenceEqual(bc3.AsSpan(16 * b + 8, 8)), $"level {level}: BC2's colours in block {b}");
                    True(bc2.AsSpan(16 * b, 8).SequenceEqual(alphas.AsSpan(16 * b, 8)), $"level {level}: BC2's alphas in block {b}");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Signed BC4 and BC5: each block has the least error that ends within the radius can give, as a search on the host finds it.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task BcnEncoderGpu_Levels_SignedChannels()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            const int w = 62, h = 45;
            byte[] rgba = BcnLevelsPicture(w, h);
            foreach (int radius in new[] { -1, 0, 2 })
                foreach (var modes in new[] { BcnChannelModes.EightValues, BcnChannelModes.SixValues, BcnChannelModes.Both })
                {
                    if (radius < 0 && modes != BcnChannelModes.Both) continue;
                    var options = new BcnEncodeOptions { ChannelRadius = radius, ChannelModes = modes };
                    byte[] one = await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc4Signed, options), two = await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc5Signed, options);
                    byte[] shown = await dec.DecodeAsync(two, BcnFormat.Bc5Signed, w, h);
                    long quick = 0, all = 0;
                    byte[] quickly = await dec.DecodeAsync(await enc.EncodeAsync(rgba, w, h, BcnFormat.Bc5Signed), BcnFormat.Bc5Signed, w, h);
                    for (int b = 0; b < one.Length / 8; b++)
                        True(one.AsSpan(8 * b, 8).SequenceEqual(two.AsSpan(16 * b, 8)), $"radius {radius}, {modes}: BC5's first channel in block {b} is not BC4's");
                    for (int y = 0; y + 4 <= h; y += 4)
                        for (int x = 0; x + 4 <= w; x += 4)
                            for (int c = 0; c < 2; c++)
                            {
                                var v = new int[16];
                                int error = 0;
                                for (int p = 0; p < 16; p++)
                                {
                                    int i = 4 * ((y + p / 4) * w + x + p % 4) + c;
                                    v[p] = Math.Max((int)(sbyte)rgba[i], -127);
                                    error += (v[p] - (sbyte)shown[i]) * (v[p] - (sbyte)shown[i]);
                                    quick += (v[p] - (sbyte)quickly[i]) * (v[p] - (sbyte)quickly[i]);
                                }
                                all += error;
                                if (radius >= 0) Equal(LeastSignedError(v, radius, modes), error, $"radius {radius}, {modes}: squared error of the block at {x}, {y}, channel {c}");
                            }
                    Console.WriteLine($"[report] {acc.AcceleratorType} signed channels, radius {radius}, {modes}: squared error {all}, the quick coder's {quick}");
                    if (modes == BcnChannelModes.Both) True(all <= quick, $"radius {radius}: squared error {all}, the quick coder's {quick}");
                }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The least squared error of 16 signed values with ends up to <paramref name="radius"/> from their range (the values between the ends to the nearest).</summary>
    private static int LeastSignedError(int[] v, int radius, BcnChannelModes modes)
    {
        int least = v.Min(), most = v.Max(), best = int.MaxValue;
        if (least == most) return 0;
        for (int low = least - radius; low <= least + radius; low++)
            for (int high = most - radius; high <= most + radius; high++)
            {
                int a = Math.Clamp(low, -127, 127), b = Math.Clamp(high, -127, 127);
                if (a == b) continue;
                foreach (int parts in new[] { 7, 5 })
                {
                    if (!modes.HasFlag(parts == 7 ? BcnChannelModes.EightValues : BcnChannelModes.SixValues)) continue;
                    // from the end that comes first: halves do not occur, so it does not matter which one that is
                    var values = Enumerable.Range(0, parts + 1).Select(k => (int)Math.Round((a * (parts - k) + b * k) / (double)parts)).ToList();
                    if (parts == 5) values.AddRange(new[] { -127, 127 });
                    best = Math.Min(best, v.Sum(x => values.Min(y => (x - y) * (x - y))));
                }
            }
        return best;
    }

    [TestMethod]
    public async Task BcnEncoderGpu_Levels_ManagedOverload_AndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            byte[] rgba = BcnLevelsPicture(30, 18);
            var options = new BcnEncodeOptions();
            byte[] managed = await enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc3, options);
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            using var dOut = acc.Allocate1D<byte>(managed.Length);
            enc.Encode(dIn.View, 30, 18, BcnFormat.Bc3, options, dOut.View);
            EqualBytes(managed, await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length), "the launcher that does not wait");
            await ThrowsAsync<ArgumentNullException>(() => enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc1, null!), "no options");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc1, options with { Level = 19 }), "level 19");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc4, options with { ChannelRadius = 256 }), "radius 256");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc4, options with { ChannelModes = 0 }), "no kind of block");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc1, options with { Interpolation = (BcnInterpolation)4 }), "no such interpolation");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc1Alpha, options with { TransparentBlack = true }), "black and alpha");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc7, options), "BC7");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 19, BcnFormat.Bc1, options), "too few pixels");
            await ThrowsAsync<ArgumentException>(async () => await enc.EncodeAsync(dIn.View, 30, 18, BcnFormat.Bc3, options, dOut.View.SubView(0, 100)), "too little room");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "BrowserOnly")]
    public async Task BcnEncoderGpu_Levels_TypedArrayOverload()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            await RunBcnLevelsTypedArray(enc);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunBcnLevelsTypedArray(BcnEncoderGpu enc)
    {
        byte[] rgba = BcnLevelsPicture(30, 18);
        var options = new BcnEncodeOptions { Level = 6 };
        using var js = new Uint8Array(rgba.Length);
        js.Set(rgba);
        using var outp = await enc.EncodeAsync(js, 30, 18, BcnFormat.Bc1, options);
        EqualBytes(await enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc1, options), outp.ReadBytes(), "TypedArray overload");
    }

    /// <summary>Megapixels a second and squared error of every level on a film frame, 16 of them side by side.</summary>
    [TestMethod(Timeout = 900000)]
    public async Task BcnEncoderGpu_Levels_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            var frame = BcnEncCases().First(c => c.Name == "bbb" && c.Format == BcnFormat.Bc1);
            byte[] one = Gunzip(ReadEmbedded(BcnEncPrefix + "bbb.rgba.gz"));
            int copies = acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity or AcceleratorType.Wasm ? 1 : 16, w = frame.Width, h = frame.Height * copies;
            var rgba = new byte[4 * w * h];
            for (int k = 0; k < copies; k++) one.CopyTo(rgba, k * one.Length);
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            foreach (var format in new[] { BcnFormat.Bc1, BcnFormat.Bc4 })
                for (int level = -1; level <= BcnEncodeOptions.MaxLevel; level++)
                {
                    if (format == BcnFormat.Bc4 && level is > 5 or (> 3 and < 5)) continue;
                    // BC4: the level stands for the radius
                    var options = new BcnEncodeOptions { Level = format == BcnFormat.Bc1 ? Math.Max(level, 0) : 10, ChannelRadius = format == BcnFormat.Bc4 ? level : 3 };
                    using var dOut = acc.Allocate1D<byte>(BcnDecoderGpu.BlocksSize(format, w, h));
                    double best = double.MaxValue;
                    for (int run = 0; run < 3; run++)
                    {
                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        if (level < 0 && format == BcnFormat.Bc1) enc.Encode(dIn.View, w, h, format, dOut.View);
                        else await enc.EncodeAsync(dIn.View, w, h, format, options, dOut.View);
                        await acc.SynchronizeAsync();
                        // the first run also loads the kernels
                        if (run > 0) best = Math.Min(best, clock.Elapsed.TotalSeconds);
                    }
                    byte[] shown = await dec.DecodeAsync(await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length), format, w, h);
                    double error = 0;
                    int channels = format == BcnFormat.Bc1 ? 3 : 1;
                    for (int i = 0; i < 4 * w * frame.Height; i++)
                        if (i % 4 < channels) error += (shown[i] - rgba[i]) * (shown[i] - rgba[i]);
                    double psnr = 10 * Math.Log10(255.0 * 255.0 * channels * w * frame.Height / Math.Max(error, 1e-9));
                    string name = format == BcnFormat.Bc1 ? level < 0 ? "BC1 quick" : $"BC1 level {level}" : level < 0 ? "BC4 no search" : $"BC4 radius {level}";
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {w * h / best / 1e6:F1} Mpixel/s, {psnr:F2} dB");
                }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

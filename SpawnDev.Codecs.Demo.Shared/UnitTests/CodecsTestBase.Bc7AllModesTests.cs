// Tests for Bc7AllModesEncodeOptions (BcnEncoderGpu, Bc7AllModesEncoderGpu): BC7 blocks of all eight modes with every setting that bc7e has.
//
// Truth: bc7e itself (built by scripts/texture/bcref; TestData/BcnEnc/bc7e.tsv, scripts/texture/make_bc7e_fixtures.py): 164 cases over the picture of part 115's tests, a picture of all
// kinds of blocks with and without alpha: its seven presets for pictures and for data, each mode and each setting alone, and mixtures. The blocks' SHA-256 has to be the same on every
// backend.
//
// What can fail: a float that is fused, regrouped or not correctly rounded; the order of the launches (of equally good blocks the first one stays); mode 3, which reads mode 1's list of
// partitions; the best partition that is coded once more; errors above 2^31; a wave's first block; blocks over the picture's edge.
//
// CODECS_DUMP_DIR: the blocks of every case go there (scripts/texture/make_bc7e_fixtures.py check <folder> names the first wrong block).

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
    private sealed record Bc7AllModesCase(string Name, int Width, int Height, string Alphas, bool Preset, Bc7AllModesEncodeOptions Options, string Sha256);

    private static List<Bc7AllModesCase> Bc7AllModesCases()
    {
        var cases = new List<Bc7AllModesCase>();
        foreach (var line in ReadEmbeddedText(BcnEncPrefix + "bc7e.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            var c = line.TrimEnd('\r').Split('\t');
            // bc7e's settings in the order of make_bc7e_fixtures.py's COLUMNS
            var v = c[4..46].Select(int.Parse).ToArray();
            Bc7Modes modes(int at, int first, int count) => (Bc7Modes)Enumerable.Range(0, count).Sum(m => v[at + m] << (first + m));
            var options = c[3] != "-" ? Bc7AllModesEncodeOptions.ForPreset((Bc7EncodePreset)int.Parse(c[3]), v[18] != 0) : new Bc7AllModesEncodeOptions
            {
                Partitions = (v[0], v[1], v[2], v[7]), Weights = (v[8], v[9], v[10], v[11]), UberLevel = v[12], LeastSquaresPasses = v[13], Mode4Channels = (Bc7Channels)v[14],
                Mode4Indices = (Bc7Mode4Indices)v[15], Mode5Channels = (Bc7Channels)v[16], Variations = (Bc7Variations)v[17], Perceptual = v[18] != 0, SearchLastBits = v[19] != 0,
                OpaqueModes = v[20] != 0 ? Bc7Modes.Mode6 : modes(24, 0, 7), Tries = (v[22], v[21], v[23], v[31]), AlphaWeightFactors = (v[32], v[33], v[34], v[35]),
                AlphaModes = modes(36, 4, 4), Mode4ColoursWithAlpha = v[40] != 0, Mode5ColoursWithAlpha = v[41] != 0,
            };
            cases.Add(new($"bc7e_{cases.Count}", int.Parse(c[0]), int.Parse(c[1]), c[2], c[3] != "-", options, c[46]));
        }
        return cases;
    }

    private async Task Bc7AllModesAsync(Func<Bc7AllModesCase, int, bool> which, int least, int wave = RgbcxEncoderGpu.DefaultWave)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc, wave);
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            if (dump != null) System.IO.Directory.CreateDirectory(System.IO.Path.Combine(dump, "bcn"));
            var failures = new List<string>();
            int cases = 0;
            foreach (var c in Bc7AllModesCases().Where(which))
            {
                cases++;
                using var dIn = DeviceVerify.Upload(acc, Bc7OptionsPicture(c.Width, c.Height, c.Alphas), 9);
                int size = (int)BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, c.Width, c.Height);
                using var dOut = DeviceVerify.Poisoned(acc, size + 13);
                await enc.EncodeAsync(dIn.View, c.Width, c.Height, c.Options, dOut.View);
                byte[] all = await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length);
                if (dump != null) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, "bcn", c.Name + ".bin"), all[..size]);
                if (Sha256Text(all.AsSpan(0, size))[..32] != c.Sha256) failures.Add($"{c.Name} {c.Width}x{c.Height} {c.Alphas}: not bc7e's blocks: {c.Options}");
                if (all.AsSpan(size).IndexOfAnyExcept(all[^1]) >= 0) failures.Add($"{c.Name}: wrote past the blocks");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases - failures.Count} of {cases} cases are bc7e's");
            True(cases >= least, $"only {cases} cases");
            True(failures.Count == 0, $"{failures.Count} of {cases}:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The presets from the fastest to "basic", for pictures and for data, with and without alpha.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7AllModesFastPresets_ByteIdenticalWithBc7e() => Bc7AllModesAsync((c, i) => c.Preset && i < 16, 16);

    /// <summary>The presets "slow", "very slow" and "slowest".</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7AllModesSlowPresets_ByteIdenticalWithBc7e() => Bc7AllModesAsync((c, i) => c.Preset && i >= 16, 12);

    /// <summary>Each mode alone, each setting alone.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7AllModesSettings_ByteIdenticalWithBc7e() => Bc7AllModesAsync((c, i) => !c.Preset && i < SettingsEnd, SettingsEnd - 28);
    private const int SettingsEnd = 116;

    /// <summary>Settings mixed at random.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7AllModesMixtures_ByteIdenticalWithBc7e() => Bc7AllModesAsync((_, i) => i >= SettingsEnd, 48);

    /// <summary>Launches of 100 blocks: the waves' first blocks, and the buffers that are used again.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7AllModesInSmallWaves_ByteIdenticalWithBc7e() => Bc7AllModesAsync((_, i) => i >= SettingsEnd && i % 6 == 1, 8, 100);

    [TestMethod]
    public async Task BcnEncoderGpu_Bc7AllModes_ManagedOverload_AndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            byte[] rgba = Bc7OptionsPicture(30, 18, "mixed");
            True(new Bc7AllModesEncodeOptions() == Bc7AllModesEncodeOptions.ForPreset(Bc7EncodePreset.Slow), "the defaults are the preset slow");
            var options = Bc7AllModesEncodeOptions.ForPreset(Bc7EncodePreset.Fast, perceptual: false);
            await enc.WarmUpAsync(options);
            byte[] managed = await enc.EncodeAsync(rgba, 30, 18, options);
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            using var dOut = acc.Allocate1D<byte>(managed.Length);
            enc.Encode(dIn.View, 30, 18, options, dOut.View);
            EqualBytes(managed, await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length), "the launcher that does not wait");
            async Task refused<T>(Bc7AllModesEncodeOptions wrong, string what) where T : Exception => await ThrowsAsync<T>(() => enc.EncodeAsync(rgba, 30, 18, wrong), what);
            await refused<ArgumentNullException>(null!, "no options");
            await refused<ArgumentOutOfRangeException>(options with { UberLevel = 5 }, "uber level 5");
            await refused<ArgumentOutOfRangeException>(options with { LeastSquaresPasses = 9 }, "9 passes");
            await refused<ArgumentOutOfRangeException>(options with { Tries = (17, 1, 1, 1) }, "17 tries of mode 0");
            await refused<ArgumentOutOfRangeException>(options with { Tries = (1, 0, 1, 1) }, "no try");
            await refused<ArgumentOutOfRangeException>(options with { Partitions = (16, 64, 65, 64) }, "65 partitions");
            await refused<ArgumentOutOfRangeException>(options with { Weights = (1, 1, -1, 1) }, "a negative weight");
            await refused<ArgumentOutOfRangeException>(options with { Weights = (4096, 1, 0, 0) }, "weights that are too large");
            await refused<ArgumentOutOfRangeException>(options with { AlphaWeightFactors = (4094, 1, 1, 1) }, "factors that are too large");
            await refused<ArgumentOutOfRangeException>(options with { OpaqueModes = Bc7Modes.All }, "mode 7 without alpha");
            await refused<ArgumentOutOfRangeException>(options with { AlphaModes = Bc7Modes.All }, "mode 0 with alpha");
            await refused<ArgumentException>(options with { OpaqueModes = 0 }, "no mode without alpha");
            await refused<ArgumentException>(options with { AlphaModes = 0 }, "no mode with alpha");
            await refused<ArgumentException>(options with { Perceptual = true, OpaqueModes = Bc7Modes.Mode4 | Bc7Modes.Mode5 }, "modes 4 and 5 are not tried with luma and chroma");
            await refused<ArgumentException>(options with { AlphaModes = Bc7Modes.Mode4, Mode4Channels = Bc7Channels.Red, Mode4ColoursWithAlpha = false }, "no channel is left");
            await refused<ArgumentException>(options with { AlphaModes = Bc7Modes.Mode4, Mode4Indices = 0 }, "no indices are left");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 19, options), "too few pixels");
            await ThrowsAsync<ArgumentException>(async () => await enc.EncodeAsync(dIn.View, 30, 18, options, dOut.View.SubView(0, 100)), "too little room");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "BrowserOnly")]
    public async Task BcnEncoderGpu_Bc7AllModes_TypedArrayOverload()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            await RunBc7AllModesTypedArray(enc);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunBc7AllModesTypedArray(BcnEncoderGpu enc)
    {
        byte[] rgba = Bc7OptionsPicture(30, 18, "mixed");
        var options = Bc7AllModesEncodeOptions.ForPreset(Bc7EncodePreset.VeryFast);
        using var js = new Uint8Array(rgba.Length);
        js.Set(rgba);
        using var outp = await enc.EncodeAsync(js, 30, 18, options);
        EqualBytes(await enc.EncodeAsync(rgba, 30, 18, options), outp.ReadBytes(), "TypedArray overload");
    }

    /// <summary>Megapixels a second and squared error of every preset on a film frame, 16 of them side by side.</summary>
    [TestMethod(Timeout = 900000)]
    public async Task BcnEncoderGpu_Bc7AllModes_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            var frame = BcnEncCases().First(c => c.Name == "bbb" && c.Format == BcnFormat.Bc7);
            byte[] one = Gunzip(ReadEmbedded(BcnEncPrefix + "bbb.rgba.gz"));
            bool host = acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity or AcceleratorType.Wasm;
            int copies = host ? 1 : 16, w = frame.Width, h = frame.Height * copies;
            var rgba = new byte[4 * w * h];
            for (int k = 0; k < copies; k++) one.CopyTo(rgba, k * one.Length);
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            using var dOut = acc.Allocate1D<byte>(BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, w, h));
            foreach (bool perceptual in new[] { true, false })
                foreach (var preset in Enum.GetValues<Bc7EncodePreset>())
                {
                    var options = Bc7AllModesEncodeOptions.ForPreset(preset, perceptual);
                    await enc.WarmUpAsync(options);
                    double best = double.MaxValue;
                    for (int run = 0; run < (host ? 1 : 3); run++)
                    {
                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        await enc.EncodeAsync(dIn.View, w, h, options, dOut.View);
                        await acc.SynchronizeAsync();
                        best = Math.Min(best, clock.Elapsed.TotalSeconds);
                    }
                    byte[] shown = await dec.DecodeAsync(await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length), BcnFormat.Bc7, w, h);
                    double error = 0;
                    for (int i = 0; i < 4 * w * frame.Height; i++)
                        if (i % 4 < 3) error += (shown[i] - rgba[i]) * (shown[i] - rgba[i]);
                    double psnr = 10 * Math.Log10(255.0 * 255.0 * 3 * w * frame.Height / Math.Max(error, 1e-9));
                    Console.WriteLine($"[report] {acc.AcceleratorType} BC7 {preset} {(perceptual ? "perceptual" : "linear")}: {w * h / best / 1e6:F2} Mpixel/s, {psnr:F2} dB");
                }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

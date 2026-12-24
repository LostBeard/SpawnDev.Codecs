// Tests for Bc7EncodeOptions (BcnEncoderGpu, Bc7EncoderGpu): BC7 blocks with every setting that bc7enc has.
//
// Truth: bc7enc itself (bc7enc_rdo's version, built by scripts/texture/bcref; TestData/BcnEnc/bc7.tsv, scripts/texture/make_bc7_fixtures.py): 140 cases over a picture of all kinds of
// blocks with and without alpha: every uber level, both measures of errors, each setting alone, 23 choices of modes and partitions, and mixtures. The blocks' SHA-256 has to be the same
// on every backend. ExactFloat, which makes that possible, is judged by itself: in a kernel, against the host's IEEE arithmetic.
//
// What can fail: a float that is fused, regrouped or not correctly rounded; the order in which equal candidates are met; the block's best when its first mode does not apply; a wave's
// first block; blocks over the picture's edge.
//
// CODECS_DUMP_DIR: the blocks of every case go there (scripts/texture/make_bc7_fixtures.py check <folder> names the first wrong block).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Texture;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using System.Globalization;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private sealed record Bc7OptionCase(string Name, int Width, int Height, string Alphas, Bc7EncodeOptions Options, string Sha256);

    private static List<Bc7OptionCase> Bc7OptionCases()
    {
        var cases = new List<Bc7OptionCase>();
        foreach (var line in ReadEmbeddedText(BcnEncPrefix + "bc7.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            var c = line.TrimEnd('\r').Split('\t');
            var v = c[3..16].Select(int.Parse).ToArray();
            var f = c[16..22].Select(x => float.Parse(x, CultureInfo.InvariantCulture)).ToArray();
            cases.Add(new Bc7OptionCase($"bc7_{cases.Count}", int.Parse(c[0]), int.Parse(c[1]), c[2], new Bc7EncodeOptions
            {
                Modes = (Bc7Modes)v[0], MaxPartitions = v[1], UberLevel = v[2], Perceptual = v[3] != 0, LeastSquares = v[4] != 0, FilterPartitions = v[5] != 0, ForceAlpha = v[6] != 0,
                FewerMode6Ends = v[7] != 0, PlainMode1LastBits = v[8] != 0, Weights = (v[9], v[10], v[11], v[12]), LastBitWeight = f[0], Mode1Weight = f[1], Mode5Weight = f[2],
                Mode6Weight = f[3], Mode7Weight = f[4], SimplePartitionWeight = f[5],
            }, c[22]));
        }
        return cases;
    }

    private static byte[] Bc7OptionsPicture(int width, int height, string alphas)
    {
        byte[] p = BcnLevelsPicture(width, height);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                if (alphas == "opaque" || (alphas == "mixed" && (x / 4 + y / 4) % 2 == 0)) p[4 * (y * width + x) + 3] = 255;
        return p;
    }

    private async Task Bc7OptionsAsync(Func<Bc7OptionCase, int, bool> which, int least, int wave = RgbcxEncoderGpu.DefaultWave)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc, wave);
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            if (dump != null) System.IO.Directory.CreateDirectory(System.IO.Path.Combine(dump, "bcn"));
            var failures = new List<string>();
            int cases = 0;
            foreach (var c in Bc7OptionCases().Where(which))
            {
                cases++;
                using var dIn = DeviceVerify.Upload(acc, Bc7OptionsPicture(c.Width, c.Height, c.Alphas), 9);
                int size = (int)BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, c.Width, c.Height);
                using var dOut = DeviceVerify.Poisoned(acc, size + 13);
                await enc.EncodeAsync(dIn.View, c.Width, c.Height, c.Options, dOut.View);
                byte[] all = await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length);
                if (dump != null) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, "bcn", c.Name + ".bin"), all[..size]);
                if (Sha256Text(all.AsSpan(0, size))[..32] != c.Sha256) failures.Add($"{c.Name} {c.Width}x{c.Height} {c.Alphas}: not bc7enc's blocks: {c.Options}");
                if (all.AsSpan(size).IndexOfAnyExcept(all[^1]) >= 0) failures.Add($"{c.Name}: wrote past the blocks");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases - failures.Count} of {cases} cases are bc7enc's");
            True(cases >= least, $"only {cases} cases");
            True(failures.Count == 0, $"{failures.Count} of {cases}:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Every uber level, perceptual and linear, with and without alpha.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7UberLevels_ByteIdenticalWithBc7enc() => Bc7OptionsAsync((_, i) => i < 20, 20);

    /// <summary>Each setting alone, modes and partitions left out, and what bc7enc_rdo sets for blocks that compress well.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7Settings_ByteIdenticalWithBc7enc() => Bc7OptionsAsync((_, i) => i is >= 20 and < 100, 80);

    /// <summary>Settings mixed at random.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7Mixtures_ByteIdenticalWithBc7enc() => Bc7OptionsAsync((_, i) => i >= 100, 40);

    /// <summary>Launches of 100 blocks: the waves' first blocks, and the buffers that are used again.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnEncoderGpu_Bc7InSmallWaves_ByteIdenticalWithBc7enc() => Bc7OptionsAsync((_, i) => i >= 100 && i % 5 == 0, 8, 100);

    private static void ExactFloatKernel(Index1D index, ArrayView<uint> pairs, ArrayView<uint> results, int width)
    {
        int i = index.X;
        uint zero = (uint)(width >> 31);
        float a = Interop.IntAsFloat(pairs[2 * i]), b = Interop.IntAsFloat(pairs[2 * i + 1]);
        ulong whole = ((ulong)pairs[2 * i] << 32 | pairs[2 * i + 1]) >> (int)(1 + pairs[2 * i + 1] % 63);
        results[8 * i] = Interop.FloatAsInt(ExactFloat.Div(a, b));
        results[8 * i + 1] = Interop.FloatAsInt(ExactFloat.Sqrt(Interop.IntAsFloat(pairs[2 * i] & 0x7FFFFFFF)));
        // the last product and sum would be fused without the zero
        results[8 * i + 2] = Interop.FloatAsInt(ExactFloat.Add(ExactFloat.Mul(a, b, zero), a, zero));
        results[8 * i + 3] = Interop.FloatAsInt(ExactFloat.Sub(ExactFloat.Mul(a, a, zero), ExactFloat.Mul(b, b, zero), zero));
        results[8 * i + 4] = Interop.FloatAsInt(ExactFloat.FromLong(whole));
        ulong back = ExactFloat.ToLong(ExactFloat.FromLong(whole >> 1));
        results[8 * i + 5] = (uint)back ^ (uint)(back >> 32);
        ulong times = ExactFloat.TimesRounded(whole >> 25, Interop.IntAsFloat((pairs[2 * i] & 0x7FFFFF) | ((117 + (pairs[2 * i + 1] >> 8) % 20) << 23)));
        results[8 * i + 6] = (uint)times;
        results[8 * i + 7] = (uint)(times >> 32);
    }

    /// <summary>ExactFloat in a kernel against the host: quotients, roots, products and sums, and 64-bit integers to floats and back.</summary>
    [TestMethod]
    public async Task ExactFloat_SameBitsAsTheHost()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            const int count = 1 << 16;
            var random = new Random(754);
            var pairs = new uint[2 * count];
            for (int i = 0; i < pairs.Length; i++)
            {
                uint exponent = (uint)random.Next(70, 185), mantissa = (uint)random.Next(1 << 23);
                // simple numbers, and those next to a power of two, where rounding is decided by the last bit
                if (random.Next(4) == 0) mantissa = (uint)random.Next(16) << 19;
                else if (random.Next(4) == 0) mantissa = random.Next(2) == 0 ? (uint)random.Next(8) : 0x7FFFFF - (uint)random.Next(8);
                pairs[i] = (uint)random.Next(2) << 31 | exponent << 23 | mantissa;
            }
            using var input = acc.Allocate1D<uint>(pairs.Length);
            input.View.CopyFromCPU(pairs);
            using var output = acc.Allocate1D<uint>(8 * count);
            var kernel = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<uint>, int>(ExactFloatKernel);
            kernel(count, input.View, output.View, 4);
            uint[] got = await output.CopyToHostAsync<uint>();
            for (int i = 0; i < count; i++)
            {
                float a = BitConverter.UInt32BitsToSingle(pairs[2 * i]), b = BitConverter.UInt32BitsToSingle(pairs[2 * i + 1]);
                float ab = (float)(a * b), aa = (float)(a * a), bb = (float)(b * b);
                ulong whole = ((ulong)pairs[2 * i] << 32 | pairs[2 * i + 1]) >> (int)(1 + pairs[2 * i + 1] % 63);
                ulong back = (ulong)(float)(long)(whole >> 1);
                float factor = BitConverter.UInt32BitsToSingle((pairs[2 * i] & 0x7FFFFF) | ((117 + (pairs[2 * i + 1] >> 8) % 20) << 23));
                ulong times = (ulong)((double)(long)(whole >> 25) * factor + .5);
                var expected = new[]
                {
                    BitConverter.SingleToUInt32Bits(a / b), BitConverter.SingleToUInt32Bits(MathF.Sqrt(MathF.Abs(a))), BitConverter.SingleToUInt32Bits(ab + a), BitConverter.SingleToUInt32Bits(aa - bb),
                    BitConverter.SingleToUInt32Bits((float)(long)whole), (uint)back ^ (uint)(back >> 32), (uint)times, (uint)(times >> 32),
                };
                for (int k = 0; k < 8; k++)
                    True(got[8 * i + k] == expected[k], $"result {k} of {a:R}, {b:R} ({pairs[2 * i]:X8}, {pairs[2 * i + 1]:X8}): {got[8 * i + k]:X8}, the host has {expected[k]:X8}");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod]
    public async Task BcnEncoderGpu_Bc7Options_ManagedOverload_AndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            byte[] rgba = Bc7OptionsPicture(30, 18, "mixed");
            var options = new Bc7EncodeOptions();
            EqualBytes(await enc.EncodeAsync(rgba, 30, 18, BcnFormat.Bc7), await enc.EncodeAsync(rgba, 30, 18, options), "the defaults are what BC7 without options is");
            options = Bc7EncodeOptions.Linear with { UberLevel = 1 };
            await enc.WarmUpAsync(options);
            byte[] managed = await enc.EncodeAsync(rgba, 30, 18, options);
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            using var dOut = acc.Allocate1D<byte>(managed.Length);
            enc.Encode(dIn.View, 30, 18, options, dOut.View);
            EqualBytes(managed, await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length), "the launcher that does not wait");
            await ThrowsAsync<ArgumentNullException>(() => enc.EncodeAsync(rgba, 30, 18, (Bc7EncodeOptions)null!), "no options");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, options with { UberLevel = 5 }), "uber level 5");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, options with { MaxPartitions = 65 }), "65 partitions");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, options with { Weights = (1, 1, -1, 1) }), "a negative weight");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, options with { Weights = (40000, 1, 1, 1) }), "a weight that is too large");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, options with { Mode6Weight = float.NaN }), "a weight that is no number");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(rgba, 30, 18, options with { Modes = (Bc7Modes)1 }), "mode 0");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 18, options with { Modes = Bc7Modes.Mode1 }), "no mode with alpha");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 18, options with { Modes = Bc7Modes.Mode5 | Bc7Modes.Mode7 }), "no mode without alpha");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 18, options with { Modes = Bc7Modes.Mode1 | Bc7Modes.Mode7, MaxPartitions = 0 }), "mode 1 without partitions");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(rgba, 30, 19, options), "too few pixels");
            await ThrowsAsync<ArgumentException>(async () => await enc.EncodeAsync(dIn.View, 30, 18, options, dOut.View.SubView(0, 100)), "too little room");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "BrowserOnly")]
    public async Task BcnEncoderGpu_Bc7Options_TypedArrayOverload()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            await RunBc7OptionsTypedArray(enc);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunBc7OptionsTypedArray(BcnEncoderGpu enc)
    {
        byte[] rgba = Bc7OptionsPicture(30, 18, "mixed");
        using var js = new Uint8Array(rgba.Length);
        js.Set(rgba);
        using var outp = await enc.EncodeAsync(js, 30, 18, Bc7EncodeOptions.Linear);
        EqualBytes(await enc.EncodeAsync(rgba, 30, 18, Bc7EncodeOptions.Linear), outp.ReadBytes(), "TypedArray overload");
    }

    /// <summary>Megapixels a second and squared error of every uber level on a film frame, 16 of them side by side.</summary>
    [TestMethod(Timeout = 900000)]
    public async Task BcnEncoderGpu_Bc7Options_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            var frame = BcnEncCases().First(c => c.Name == "bbb" && c.Format == BcnFormat.Bc7);
            byte[] one = Gunzip(ReadEmbedded(BcnEncPrefix + "bbb.rgba.gz"));
            int copies = acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity or AcceleratorType.Wasm ? 1 : 16, w = frame.Width, h = frame.Height * copies;
            var rgba = new byte[4 * w * h];
            for (int k = 0; k < copies; k++) one.CopyTo(rgba, k * one.Length);
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            using var dOut = acc.Allocate1D<byte>(BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, w, h));
            foreach (var start in new[] { new Bc7EncodeOptions(), Bc7EncodeOptions.Linear })
                for (int level = 0; level <= 4; level++)
                {
                    double best = double.MaxValue;
                    for (int run = 0; run < 3; run++)
                    {
                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        await enc.EncodeAsync(dIn.View, w, h, start with { UberLevel = level }, dOut.View);
                        await acc.SynchronizeAsync();
                        // the first run also loads the kernels
                        if (run > 0) best = Math.Min(best, clock.Elapsed.TotalSeconds);
                    }
                    byte[] shown = await dec.DecodeAsync(await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length), BcnFormat.Bc7, w, h);
                    double error = 0;
                    for (int i = 0; i < 4 * w * frame.Height; i++)
                        if (i % 4 < 3) error += (shown[i] - rgba[i]) * (shown[i] - rgba[i]);
                    double psnr = 10 * Math.Log10(255.0 * 255.0 * 3 * w * frame.Height / Math.Max(error, 1e-9));
                    Console.WriteLine($"[report] {acc.AcceleratorType} BC7 {(start.Perceptual ? "perceptual" : "linear")} uber {level}: {w * h / best / 1e6:F1} Mpixel/s, {psnr:F2} dB");
                }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

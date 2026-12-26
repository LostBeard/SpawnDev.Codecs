// Tests for BcnRateDistortionGpu: finished BC1 to BC5 and BC7 blocks made smaller for the general compressor that comes after them.
//
// Truth: bc7enc_rdo itself (built by scripts/texture/bcref; TestData/BcnEnc/rdo.tsv, scripts/texture/make_rdo_fixtures.py): 149 cases of a film frame, a picture with flat areas of all
// sizes, and the picture of all kinds of blocks; every format it has, each setting alone, and mixtures. The blocks before come from BcnEncoderGpu (their SHA-256 is checked, too), the
// SHA-256 of those after has to be the same on every backend. What it does not have (BC2, signed channels, BC1 with alpha) is held against its BC3, and against what the pass promises.
//
// What can fail: a float that is fused, regrouped or not correctly rounded; of equally good runs the first one counts; the runs that the reference passes over because its hash takes them
// for old ones; a second run beside the first; a run that goes on in the next block; the parts' borders; a flat area's size.
//
// CODECS_DUMP_DIR: the blocks of every case go there (scripts/texture/make_rdo_fixtures.py check <folder> names the first wrong block).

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
    private sealed record BcnRdoCase(string Name, int Width, int Height, string Kind, BcnFormat Format, int Level, BcnRateDistortionOptions Options, string Before, string After);

    private static List<BcnRdoCase> BcnRdoCases()
    {
        var cases = new List<BcnRdoCase>();
        foreach (var line in ReadEmbeddedText(BcnEncPrefix + "rdo.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            var c = line.TrimEnd('\r').Split('\t');
            // the settings in the order of make_rdo_fixtures.py's COLUMNS
            var v = c[4..18].Select(int.Parse).ToArray();
            var f = c[18..22].Select(s => float.Parse(s, CultureInfo.InvariantCulture)).ToArray();
            cases.Add(new($"rdo_{cases.Count}", int.Parse(c[0]), int.Parse(c[1]), c[2], Enum.Parse<BcnFormat>(c[3], true), v[0], new BcnRateDistortionOptions
            {
                ThreeColors = v[1] != 0, TransparentBlack = v[2] != 0, Interpolation = (BcnInterpolation)v[3], LookBackBytes = v[4], TwoRuns = v[5] != 0, MovedRuns = v[6] != 0,
                ProtectFlatAreas = v[7] != 0, KeepExactBlocks = v[8] != 0, BlocksPerPart = v[9] == 0 ? int.MaxValue : v[9], Weights = (v[10], v[11], v[12], v[13]),
                Lambda = f[0], SmoothBlockScale = f[1] < 0 ? null : f[1], SmoothBlockDeviation = f[2], MostErrorGrowth = f[3],
            }, c[22], c[23]));
        }
        return cases;
    }

    /// <summary>The pictures of make_rdo_fixtures.py's picture_of.</summary>
    private static byte[] BcnRdoPicture(int width, int height, string kind)
    {
        if (kind is not ("film" or "flat")) return Bc7OptionsPicture(width, height, kind);
        var p = new byte[4 * width * height];
        if (kind == "film")
        {
            byte[] frame = Gunzip(ReadEmbedded(BcnEncPrefix + "bbb.rgba.gz"));
            for (int y = 0; y < height; y++) System.Array.Copy(frame, 4 * 320 * (y % 180), p, 4 * width * y, 4 * width);
            return p;
        }
        static uint noise(uint a, uint b, uint c)
        {
            uint n = a * 374761393u + b * 668265263u + c * 69069u;
            n = (n ^ (n >> 13)) * 1274126177u;
            return n >> 16 & 255;
        }
        for (uint y = 0; y < height; y++)
            for (uint x = 0; x < width; x++)
            {
                uint bx = x >> 2, by = y >> 2;
                bool busy = (bx % 13 == 0 && by % 7 != 3) || by % 17 == 0 || noise(bx, by, 9) < 3, some = noise(bx, by, 10) < 60;
                for (uint c = 0; c < 4; c++)
                    p[4 * (y * width + x) + c] = c == 3 ? (byte)255 : (byte)(busy ? noise(x, y, c) : 40 + 50 * c + 9 * (bx / 26) + (some ? noise(x, y, c + 4) % 7 : 0));
            }
        return p;
    }

    /// <summary>The blocks that a case starts from, by the encoder.</summary>
    private static Task<byte[]> BcnRdoBlocksAsync(BcnEncoderGpu enc, byte[] rgba, int width, int height, BcnFormat format, int level, BcnRateDistortionOptions o)
        => format == BcnFormat.Bc7
            ? enc.EncodeAsync(rgba, width, height, Bc7EncodeOptions.Linear with { UberLevel = level })
            : enc.EncodeAsync(rgba, width, height, format, new BcnEncodeOptions { Level = level, ThreeColors = o.ThreeColors, TransparentBlack = o.TransparentBlack, Interpolation = o.Interpolation });

    private async Task BcnRdoAsync(Func<BcnRdoCase, int, bool> which, int least, long? wave = null)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var reducer = new BcnRateDistortionGpu(acc) { Wave = wave };
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            if (dump != null) System.IO.Directory.CreateDirectory(System.IO.Path.Combine(dump, "bcn"));
            var failures = new List<string>();
            int cases = 0, repeated = 0;
            foreach (var c in BcnRdoCases().Where(which))
            {
                cases++;
                try
                {
                    byte[] rgba = BcnRdoPicture(c.Width, c.Height, c.Kind);
                    byte[] before = await BcnRdoBlocksAsync(enc, rgba, c.Width, c.Height, c.Format, c.Level, c.Options);
                    if (Sha256Text(before)[..32] != c.Before)
                    {
                        failures.Add($"{c.Name}: the blocks before are not the reference's");
                        continue;
                    }
                    using var dIn = DeviceVerify.Upload(acc, rgba, 9);
                    using var dBlocks = DeviceVerify.Poisoned(acc, before.Length + 13);
                    DeviceTransfer.Upload(dBlocks.View.SubView(0, before.Length), before);
                    await reducer.ReduceAsync(dIn.View, c.Width, c.Height, c.Format, dBlocks.View, c.Options);
                    if (reducer.ExtraRounds > 0) repeated++;
                    byte[] all = await DeviceTransfer.DownloadAsync(dBlocks.View, dBlocks.Length);
                    if (dump != null) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, "bcn", c.Name + ".bin"), all[..before.Length]);
                    if (Sha256Text(all.AsSpan(0, before.Length))[..32] != c.After) failures.Add($"{c.Name} {c.Format} {c.Width}x{c.Height} {c.Kind}: not bc7enc_rdo's blocks: {c.Options}");
                    if (all.AsSpan(before.Length).IndexOfAnyExcept(all[^1]) >= 0) failures.Add($"{c.Name}: wrote past the blocks");
                }
                catch (Exception e) when (e is not UnsupportedTestException) { failures.Add($"{c.Name}: {e.GetType().Name}, {e.Message}"); }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases - failures.Count} of {cases} cases are bc7enc_rdo's, {repeated} with rounds done again");
            True(cases >= least, $"only {cases} cases");
            True(failures.Count == 0, $"{failures.Count} of {cases}:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private const int RdoFormatsEnd = 40, RdoSettingsEnd = 109;

    /// <summary>Every format at three lambdas, in parts and in one.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnRateDistortionGpu_Formats_ByteIdenticalWithBc7encRdo() => BcnRdoAsync((_, i) => i < RdoFormatsEnd, RdoFormatsEnd);

    /// <summary>Each setting alone: BC1 and BC3.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnRateDistortionGpu_SettingsOfBc1ToBc5_ByteIdenticalWithBc7encRdo() => BcnRdoAsync((c, i) => i >= RdoFormatsEnd && i < RdoSettingsEnd && c.Format != BcnFormat.Bc7, 50);

    /// <summary>Each setting alone: BC7.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnRateDistortionGpu_SettingsOfBc7_ByteIdenticalWithBc7encRdo() => BcnRdoAsync((c, i) => i >= RdoFormatsEnd && i < RdoSettingsEnd && c.Format == BcnFormat.Bc7, 19);

    /// <summary>Settings mixed at random.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnRateDistortionGpu_Mixtures_ByteIdenticalWithBc7encRdo() => BcnRdoAsync((_, i) => i >= RdoSettingsEnd, 40);

    /// <summary>Launches of a few parts: the parts of later launches, and the buffers that are used again.</summary>
    [TestMethod(Timeout = 600000)]
    public Task BcnRateDistortionGpu_InSmallWaves_ByteIdenticalWithBc7encRdo() => BcnRdoAsync((c, i) => c.Options.BlocksPerPart is 32 or 64 && i % 2 == 0, 5, 5000);

    /// <summary>
    /// What the reference does not have. BC2's colours are BC3's. Signed channels do as well as the same picture's unsigned ones, whose blocks are the reference's: on this film frame it saves about
    /// 3 % of BC4 for 2 dB at this lambda, and 2 % of BC5. BC2's alpha and BC1 with alpha get smaller and stay near the original.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task BcnRateDistortionGpu_OtherFormats_SmallerAndNearTheOriginal()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            using var reducer = new BcnRateDistortionGpu(acc);
            const int w = 160, h = 92;
            byte[] film = BcnRdoPicture(w, h, "film"), alphas = (byte[])film.Clone();
            // an alpha with slopes, and with holes
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) alphas[4 * (y * w + x) + 3] = (byte)(x * y / 40 % 256);
            static int deflated(byte[] data)
            {
                using var file = new System.IO.MemoryStream();
                using (var deflate = new System.IO.Compression.DeflateStream(file, System.IO.Compression.CompressionLevel.Optimal, true)) deflate.Write(data);
                return (int)file.Length;
            }
            var options = new BcnRateDistortionOptions { Lambda = 2, BlocksPerPart = 230 };
            byte[] bc3 = await enc.EncodeAsync(alphas, w, h, BcnFormat.Bc3, new BcnEncodeOptions()), bc3After = await reducer.ReduceAsync(alphas, w, h, BcnFormat.Bc3, bc3, options);
            double sizeUnsigned = 0, lossUnsigned = 0;   // of the unsigned format before a signed one
            foreach (var format in new[] { BcnFormat.Bc2, BcnFormat.Bc4, BcnFormat.Bc4Signed, BcnFormat.Bc5, BcnFormat.Bc5Signed, BcnFormat.Bc1Alpha })
            {
                byte[] rgba = format is BcnFormat.Bc4 or BcnFormat.Bc5 ? film : alphas;
                if (format is BcnFormat.Bc4Signed or BcnFormat.Bc5Signed)
                {
                    rgba = (byte[])film.Clone();
                    for (int i = 0; i < rgba.Length; i++) rgba[i] ^= 128;
                }
                byte[] before = await enc.EncodeAsync(rgba, w, h, format, new BcnEncodeOptions()), after = await reducer.ReduceAsync(rgba, w, h, format, before, options);
                int size = BcnDecoderGpu.BlockBytes(format), wrong = 0;
                byte[] shownBefore = await dec.DecodeAsync(before, format, w, h), shown = await dec.DecodeAsync(after, format, w, h);
                double errorBefore = 0, error = 0;
                int channels = format is BcnFormat.Bc4 or BcnFormat.Bc4Signed ? 1 : (format is BcnFormat.Bc5 or BcnFormat.Bc5Signed ? 2 : (format == BcnFormat.Bc2 ? 4 : 3));
                bool signed = format is BcnFormat.Bc4Signed or BcnFormat.Bc5Signed;
                double square(byte a, byte b) => signed ? Math.Pow((sbyte)a - (sbyte)b, 2) : Math.Pow(a - b, 2);
                for (int i = 0; i < w * h; i++)
                {
                    if (format == BcnFormat.Bc1Alpha && shown[4 * i + 3] != shownBefore[4 * i + 3]) wrong++;
                    if (format == BcnFormat.Bc1Alpha && shown[4 * i + 3] == 0) continue;
                    for (int c = 0; c < channels; c++)
                    {
                        errorBefore += square(rgba[4 * i + c], shownBefore[4 * i + c]);
                        error += square(rgba[4 * i + c], shown[4 * i + c]);
                    }
                }
                double psnr(double e) => 10 * Math.Log10(255.0 * 255 * channels * w * h / Math.Max(e, 1e-9));
                Console.WriteLine($"[report] {acc.AcceleratorType} {format}: {deflated(before)} to {deflated(after)} bytes deflated, {psnr(errorBefore):F2} to {psnr(error):F2} dB, {Sha256Text(after)[..32]}");
                Equal(0, wrong, $"{format}: pixels whose transparency changed");
                double part = deflated(after) / (double)deflated(before), loss = psnr(errorBefore) - psnr(error);
                True(part < 1 && loss < 4.5, $"{format}: {part:P1} of the size for {loss:F2} dB");
                if (format is BcnFormat.Bc4 or BcnFormat.Bc5) (sizeUnsigned, lossUnsigned) = (part, loss);
                if (signed) True(part < sizeUnsigned + 0.02 && loss < lossUnsigned + 0.6, $"{format}: {part:P1} of the size for {loss:F2} dB, unsigned {sizeUnsigned:P1} for {lossUnsigned:F2}");
                if (format == BcnFormat.Bc2)
                {
                    // the same colours, so the same choices as for BC3
                    int differ = 0;
                    for (int b = 0; b < before.Length; b += size)
                    {
                        True(before.AsSpan(b + 8, 8).SequenceEqual(bc3.AsSpan(b + 8, 8)), "BC2's colours before are BC3's");
                        if (!after.AsSpan(b + 8, 8).SequenceEqual(bc3After.AsSpan(b + 8, 8))) differ++;
                    }
                    Equal(0, differ, "colour blocks that are not BC3's");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod]
    public async Task BcnRateDistortionGpu_ManagedOverload_AndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var reducer = new BcnRateDistortionGpu(acc);
            byte[] rgba = BcnRdoPicture(62, 34, "film");
            var encode = new BcnEncodeOptions { Level = 7, TransparentBlack = true, Interpolation = BcnInterpolation.Nvidia };
            var options = BcnRateDistortionOptions.For(encode, 3);
            True(options == new BcnRateDistortionOptions { Lambda = 3, TransparentBlack = true, Interpolation = BcnInterpolation.Nvidia }, "the encoder's settings");
            byte[] blocks = await enc.EncodeAsync(rgba, 62, 34, BcnFormat.Bc1, encode), kept = (byte[])blocks.Clone();
            await reducer.WarmUpAsync();
            byte[] managed = await reducer.ReduceAsync(rgba, 62, 34, BcnFormat.Bc1, blocks, options);
            EqualBytes(kept, blocks, "the caller's blocks stay");
            True(!managed.AsSpan().SequenceEqual(blocks), "blocks changed");
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            using var dBlocks = DeviceVerify.Upload(acc, blocks, 0);
            await reducer.ReduceAsync(dIn.View, 62, 34, BcnFormat.Bc1, dBlocks.View, options);
            EqualBytes(managed, await DeviceTransfer.DownloadAsync(dBlocks.View, dBlocks.Length), "in place");
            // blocks of the reserved BC7 mode mean nothing: they stay
            byte[] nothing = new byte[(int)BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, 62, 34)];
            EqualBytes(nothing, await reducer.ReduceAsync(rgba, 62, 34, BcnFormat.Bc7, nothing, options), "blocks of no mode");
            async Task refused<T>(BcnFormat format, BcnRateDistortionOptions wrong, string what) where T : Exception => await ThrowsAsync<T>(() => reducer.ReduceAsync(rgba, 62, 34, format, new byte[4096], wrong), what);
            await refused<ArgumentNullException>(BcnFormat.Bc1, null!, "no options");
            await refused<ArgumentException>(BcnFormat.Bc6hUnsigned, options, "BC6H");
            await refused<ArgumentOutOfRangeException>((BcnFormat)99, options, "no such format");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { Lambda = 0 }, "lambda 0");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { Lambda = float.NaN }, "lambda NaN");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { LookBackBytes = 0 }, "no look back");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { LookBackBytes = 65537 }, "too far back");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { BlocksPerPart = 0 }, "empty parts");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { SmoothBlockScale = -1 }, "a negative scale");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { SmoothBlockDeviation = 0 }, "no deviation");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { MostErrorGrowth = float.PositiveInfinity }, "endless growth");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc1, options with { Weights = (0, 0, 0, 1) }, "colours that do not count");
            await refused<ArgumentOutOfRangeException>(BcnFormat.Bc7, options with { Weights = (4096, 1, 0, 0) }, "weights that are too large");
            await refused<ArgumentException>(BcnFormat.Bc1Alpha, options, "transparent black with alpha");
            await ThrowsAsync<ArgumentException>(() => reducer.ReduceAsync(rgba, 62, 35, BcnFormat.Bc1, blocks, options), "too few pixels");
            await ThrowsAsync<ArgumentException>(() => reducer.ReduceAsync(rgba, 62, 34, BcnFormat.Bc3, blocks, options), "too few blocks");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "BrowserOnly")]
    public async Task BcnRateDistortionGpu_TypedArrayOverload()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var reducer = new BcnRateDistortionGpu(acc);
            await RunBcnRdoTypedArray(enc, reducer);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunBcnRdoTypedArray(BcnEncoderGpu enc, BcnRateDistortionGpu reducer)
    {
        byte[] rgba = BcnRdoPicture(62, 34, "film"), blocks = await enc.EncodeAsync(rgba, 62, 34, Bc7EncodeOptions.Linear);
        var options = new BcnRateDistortionOptions { Lambda = 2 };
        using var js = new Uint8Array(rgba.Length);
        js.Set(rgba);
        using var jsBlocks = new Uint8Array(blocks.Length);
        jsBlocks.Set(blocks);
        using var outp = await reducer.ReduceAsync(js, 62, 34, BcnFormat.Bc7, jsBlocks, options);
        EqualBytes(await reducer.ReduceAsync(rgba, 62, 34, BcnFormat.Bc7, blocks, options), outp.ReadBytes(), "TypedArray overload");
        EqualBytes(blocks, jsBlocks.ReadBytes(), "the caller's blocks stay");
    }

    /// <summary>Megapixels a second, deflated size and squared error at some settings, on 16 film frames side by side.</summary>
    [TestMethod(Timeout = 900000)]
    public async Task BcnRateDistortionGpu_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            using var reducer = new BcnRateDistortionGpu(acc);
            bool host = acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity or AcceleratorType.Wasm;
            int w = 320, h = host ? 180 : 180 * 32;
            byte[] rgba = BcnRdoPicture(w, h, "film");
            using var dIn = DeviceVerify.Upload(acc, rgba, 0);
            foreach (var format in new[] { BcnFormat.Bc1, BcnFormat.Bc7 })
            {
                byte[] blocks = await BcnRdoBlocksAsync(enc, rgba, w, h, format, format == BcnFormat.Bc7 ? 0 : 10, new());
                using var dBlocks = acc.Allocate1D<byte>(blocks.Length);
                await reducer.WarmUpAsync(format);
                foreach (var (name, options) in new (string, BcnRateDistortionOptions?)[] { ("before", null), ("lambda 0.5", new() { Lambda = .5f }), ("lambda 2", new() { Lambda = 2 }),
                    ("lambda 2, one run", new() { Lambda = 2, TwoRuns = false }), ("lambda 2, 1024 bytes back", new() { Lambda = 2, LookBackBytes = 1024 }), ("lambda 2, parts of 256", new() { Lambda = 2, BlocksPerPart = 256 }) })
                {
                    double best = double.MaxValue;
                    byte[] after = blocks;
                    for (int run = 0; run < (host ? 1 : 3) && options != null; run++)
                    {
                        DeviceTransfer.Upload(dBlocks.View, blocks);
                        await acc.SynchronizeAsync();
                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        await reducer.ReduceAsync(dIn.View, w, h, format, dBlocks.View, options);
                        await acc.SynchronizeAsync();
                        best = Math.Min(best, clock.Elapsed.TotalSeconds);
                    }
                    if (options != null) after = await DeviceTransfer.DownloadAsync(dBlocks.View, dBlocks.Length);
                    // one frame, so that the others do not make it smaller
                    int frame = (int)BcnDecoderGpu.BlocksSize(format, w, 180);
                    using var file = new System.IO.MemoryStream();
                    using (var deflate = new System.IO.Compression.DeflateStream(file, System.IO.Compression.CompressionLevel.SmallestSize, true)) deflate.Write(after, 0, frame);
                    byte[] shown = await dec.DecodeAsync(after.AsMemory(0, frame), format, w, 180);
                    double error = 0;
                    for (int i = 0; i < shown.Length; i++)
                        if (i % 4 < 3) error += (shown[i] - rgba[i]) * (shown[i] - rgba[i]);
                    Console.WriteLine($"[report] {acc.AcceleratorType} {format} {name}: {(options == null ? "" : $"{w * h / best / 1e6:F2} Mpixel/s, ")}{file.Length} of {frame} bytes deflated, {10 * Math.Log10(255.0 * 255 * 3 * w * 180 / error):F2} dB");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// Tests for GDeflateCompressorGpu: every level of Microsoft's reference, byte for byte.
//
// Fixtures (TestData/GDeflate/levels.tsv, scripts/compression/make_gdeflate_level_fixtures.py): length and SHA-256 of what the reference, built from Microsoft's sources, makes of
// texts, a filtered photo, noise, runs, periods and mixtures of them at levels 0 to 12. The data are put together here in the same way (ZlibData). And the 31 whole streams that the
// decoder's tests use. So the truth is always the reference's output.
//
// What can fail: the chains (a tile's first position counts under hash 0, its last four under none), the search and the second one behind a match, the trees' order and their room
// for matches, the ends of the blocks, the path through a block by segments that are joined afterwards, the lengths of the codes (libdeflate's own way to limit them), the kind of a
// block, the order of the 32 streams across several blocks, and launches and waves that end anywhere.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression.GDeflate;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private sealed record GDeflateLevelCase(int Row, string Group, string Data, int Level, int Length, string Sha);

    private static List<GDeflateLevelCase> GDeflateLevelCases(Func<GDeflateLevelCase, bool> which)
    {
        var rows = ReadEmbeddedText(GDeflateFixturePrefix + "levels.tsv").Split('\n').Select(r => r.TrimEnd('\r')).Where(r => r.Length > 0).ToArray();
        return rows.Select((r, k) => (k, c: r.Split('\t'))).Select(r => new GDeflateLevelCase(r.k, r.c[0], r.c[1], int.Parse(r.c[2]), int.Parse(r.c[3]), r.c[4])).Where(which).ToList();
    }

    private async Task GDeflateIdenticalAsync(Func<GDeflateLevelCase, bool> which, int least, int part = 0, int parts = 1, int wave = 0, int? budget = null, int? room = null,
        bool repeats = false)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new GDeflateCompressorGpu(acc, wave) { Budget = budget, Room = room };
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            var data = new Dictionary<string, byte[]>();
            var failures = new List<string>();
            var cases = GDeflateLevelCases(which);
            int count = 0, rounds = 0, again = 0;
            for (int k = part; k < cases.Count; k += parts)
            {
                var c = cases[k];
                count++;
                try
                {
                    if (!data.TryGetValue(c.Data, out var raw)) data[c.Data] = raw = ZlibData(c.Data);
                    var got = await comp.CompressAsync(raw, c.Level);
                    rounds = Math.Max(rounds, comp.Rounds);
                    again += comp.Repeats;
                    if (got.Length == c.Length && Sha256Text(got) == c.Sha) continue;
                    if (!string.IsNullOrEmpty(dump)) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, $"gdeflate_{c.Row:0000}_{wave}.gdf"), got);
                    failures.Add($"{c.Row} {c.Group} level {c.Level}: {got.Length} bytes, the reference {c.Length} ({c.Data[..Math.Min(80, c.Data.Length)]})");
                }
                catch (Exception ex)
                {
                    failures.Add($"{c.Row} {c.Group} level {c.Level}: {ex.GetType().Name}: {ex.Message}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {count - failures.Count} of {count} streams are the reference's; at most {rounds} rounds, {again} waves went through again");
            True(count >= least, $"only {count} cases");
            True(failures.Count == 0, $"{failures.Count} of {count} differ from the reference:\n" + string.Join("\n", failures.Take(60)));
            True(!repeats || again > 0, "no wave went through again: the test does not test what it is for");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_Levels_ByteIdenticalWithTheReference() => GDeflateIdenticalAsync(c => c.Group == "levels", 117);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_ShortTiles_ByteIdenticalWithTheReference() => GDeflateIdenticalAsync(c => c.Group == "short", 200);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_RunsAndPeriods_ByteIdenticalWithTheReference() => GDeflateIdenticalAsync(c => c.Group == "runs", 150);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_DataThatChange_ByteIdenticalWithTheReference() => GDeflateIdenticalAsync(c => c.Group == "blocks", 117);

    /// <summary>More matches than a tile has room for at first: the wave goes through again with fewer tiles.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_ManyMatches_ByteIdenticalWithTheReference() => GDeflateIdenticalAsync(c => c.Group == "matches", 40, repeats: true);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_Mixtures_ByteIdenticalWithTheReference_1of2() => GDeflateIdenticalAsync(c => c.Group == "mixtures", 200, 0, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_Mixtures_ByteIdenticalWithTheReference_2of2() => GDeflateIdenticalAsync(c => c.Group == "mixtures", 200, 1, 2);

    /// <summary>31 tiles in waves of 7, and with so little room for matches at levels 8 to 12 that waves become smaller and smaller.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_SmallWaves_ByteIdenticalWithTheReference() => GDeflateIdenticalAsync(c => c.Group == "large", 7, wave: 7, room: 20000, repeats: true);

    /// <summary>Launches of a few steps: every thread is interrupted wherever that can happen.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task GDeflateCompressorGpu_ShortLaunches_ByteIdenticalWithTheReference()
        => GDeflateIdenticalAsync(c => c.Group is "levels" or "blocks" or "runs" && c.Row % 6 == 1 && c.Level > 0, 40, wave: 2, budget: 311);

    /// <summary>The whole streams that the reference wrote for the decoder's tests, up to 8 MB.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task GDeflateCompressorGpu_WholeStreams_ByteIdenticalWithTheReference()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new GDeflateCompressorGpu(acc);
            var failures = new List<string>();
            var cases = GDeflateCases().Where(c => c.Expected == "ok").ToList();
            foreach (var c in cases)
            {
                var input = GDeflateContent(c);
                using var dIn = DeviceVerify.Upload(acc, input, 5);
                using var dOut = DeviceVerify.Poisoned(acc, GDeflateCompressorGpu.GetMaxCompressedSize(input.Length) + 64);
                int n = await comp.CompressAsync(dIn.View, input.Length, dOut.View, c.Level);
                var stream = ReadEmbedded(GDeflateFixturePrefix + c.Name + ".gdf");
                if (n != stream.Length) failures.Add($"{c.Name}: {n} bytes, the reference {stream.Length}");
                else
                {
                    string? diff = await DeviceVerify.CompareAsync(acc, dOut.View.SubView(0, n), stream);
                    if (diff != null) failures.Add($"{c.Name}: {diff}");
                }
                string? behind = await DeviceVerify.AllEqualAsync(acc, dOut.View.SubView(n, 64), 64, 0xAB);
                if (behind != null) failures.Add($"{c.Name}: bytes behind the stream were written: {behind}");
            }
            True(cases.Count >= 30, $"only {cases.Count} streams");
            True(failures.Count == 0, $"{failures.Count} of {cases.Count} differ from the reference:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The level without matches, which the reference does not have: both decoders give the data back, and it is no larger than stored. (Microsoft's decoder reads it offline:
    /// scripts/compression/check_gdeflate_encoder.py.)
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task GDeflateCompressorGpu_CodesOnly_RoundTripThroughBothDecoders()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new GDeflateCompressorGpu(acc, 3);
            using var lanes = new GDeflateDecompressorGpu(acc);
            using var serial = new GDeflateDecompressorGpu(acc, 64, GDeflateDecodeMode.ThreadPerTile);
            var failures = new List<string>();
            foreach (var spec in new[] { "t0,1", "z0,65536", "t0,60000+p0,60000+n3,30000,5+z9,50000", "n1,70000,256", "t0,30000+n8,10400,256+t30000,25136", "n5,300000,20" })
            {
                var input = ZlibData(spec);
                var stream = await comp.CompressAsync(input, GDeflateCompressorGpu.HuffmanOnly);
                int stored = (await comp.CompressAsync(input, GDeflateCompressorGpu.Stored)).Length;
                Console.WriteLine($"[report] {acc.AcceleratorType} {spec}: {input.Length} bytes, codes only {stream.Length}, stored {stored}");
                // the choice counts bits, and a stream begins with words of 32: like the reference's, a tile of a few bytes can come out one word above stored
                int tiles = (input.Length + 65535) / 65536;
                if (stream.Length > stored + 4 * tiles) failures.Add($"{spec}: {stream.Length} bytes, stored it is {stored}");
                string? a = await DecodeGDeflateAndCompareAsync(acc, lanes, $"{spec} (lanes)", stream, input);
                if (a != null) failures.Add(a);
                string? b = await DecodeGDeflateAndCompareAsync(acc, serial, $"{spec} (thread per tile)", stream, input);
                if (b != null) failures.Add(b);
            }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task GDeflateCompressorGpu_ManagedOverload_AndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new GDeflateCompressorGpu(acc, 4);
            using var dec = new GDeflateDecompressorGpu(acc);
            byte[] input = Lz4GenText(300_000, 77);
            byte[] stream = await comp.CompressAsync(input);
            EqualBytes(await comp.CompressAsync(input, 6), stream, "the default level is 6");
            EqualBytes(input, await dec.DecompressAsync(stream), "managed round trip");
            await ThrowsAsync<ArgumentOutOfRangeException>(async () => await comp.CompressAsync(System.Array.Empty<byte>()), "empty input");
            await ThrowsAsync<ArgumentOutOfRangeException>(async () => await comp.CompressAsync(input, 13), "level 13");
            await ThrowsAsync<ArgumentOutOfRangeException>(async () => await comp.CompressAsync(input, -2), "level -2");
            using var dIn = DeviceVerify.Upload(acc, input);
            using var small = acc.Allocate1D<byte>(1000);
            await ThrowsAsync<ArgumentException>(async () => await comp.CompressAsync(dIn.View, input.Length, small.View), "an output of 1000 bytes");
            EqualBytes(stream, await comp.CompressAsync(input), "after the refusals");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "BrowserOnly,NotOnWebGL")]
    public async Task GDeflateCompressorGpu_TypedArrayOverload()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new GDeflateCompressorGpu(acc);
            await RunGDeflateCompressTypedArray(comp);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunGDeflateCompressTypedArray(GDeflateCompressorGpu comp)
    {
        foreach (var c in GDeflateLevelCases(c => c.Group == "large" && c.Level is 4 or 9))
        {
            var raw = ZlibData(c.Data);
            using var js = new Uint8Array(raw.Length);
            js.Set(raw);
            using var stream = await comp.CompressAsync(js, c.Level);
            Equal(c.Sha, Sha256Text(stream.ReadBytes()), $"TypedArray overload, level {c.Level}");
        }
    }

    /// <summary>Times and sizes of the levels on 64 MB (CODECS_BENCH).</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task GDeflateCompressorGpu_Levels_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new GDeflateCompressorGpu(acc);
            foreach (var (name, spec) in new[] { ("text", "t0,60000"), ("photo", "p0,98000") })
            {
                // pieces that differ, so that matches are found within the text and not in a copy of it
                var part = ZlibData(spec);
                var raw = new byte[64 << 20];
                for (int i = 0; i < raw.Length; i++)
                {
                    int copy = i / part.Length;
                    raw[i] = (byte)(part[(int)((i + (long)copy * 7919) % part.Length)] ^ ((i * 31 + copy) % 97 == 0 ? copy : 0));
                }
                using var dIn = DeviceVerify.Upload(acc, raw);
                using var dOut = acc.Allocate1D<byte>(GDeflateCompressorGpu.GetMaxCompressedSize(raw.Length));
                for (int level = GDeflateCompressorGpu.MinLevel; level <= GDeflateCompressorGpu.MaxLevel; level++)
                {
                    await comp.CompressAsync(dIn.View, 1 << 20, dOut.View, level);
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    int n = await comp.CompressAsync(dIn.View, raw.Length, dOut.View, level);
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name} level {level}: {clock.Elapsed.TotalMilliseconds:F0} ms, {n} bytes, {comp.Rounds} rounds, {comp.Repeats} waves again");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

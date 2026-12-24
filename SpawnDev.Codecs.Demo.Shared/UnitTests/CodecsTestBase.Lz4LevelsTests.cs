// Tests for Lz4FrameCompressorGpu's levels 2 to 12, its larger and its linked blocks: BYTE-IDENTICAL with liblz4 1.10.0 (LZ4F_compressFrame).
//
// Fixtures: TestData/Lz4/levels.tsv (scripts/compression/make_lz4_level_fixtures.py) names the data, which ZlibData puts together from TestData/Zlib's text and
// photo, the settings, and the length and SHA-256 of liblz4's frame. They hold: every level with blocks of 64 KB to 4 MB, linked or not, with and without favouring
// decompression speed; blocks of 0 to 64 bytes and last blocks of 1 to 40; runs and periods that end and begin again; matches 65534 to 65536 bytes back;
// noise, whose blocks are stored; accelerations; checksums; more than one wave.
//
// What can fail: the chains, the repeats, the order of a search, where a segment's work meets the next one's, the prices, the tables that go on from block to
// block, a block that is given up, the rules at a block's end, everything that is kept from wave to wave, sizes, places and checksums.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression.Lz4;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private sealed record Lz4LevelCase(int Row, string Group, string Data, Lz4FrameOptions Options, string Text, int Length, string Sha);

    private static List<Lz4LevelCase> Lz4LevelCases(Func<Lz4LevelCase, bool> which)
    {
        var cases = new List<Lz4LevelCase>();
        var lines = ReadEmbeddedText(Lz4FixturePrefix + "levels.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries);
        for (int k = 0; k < lines.Length; k++)
        {
            var c = lines[k].TrimEnd('\r').Split('\t');
            int level = int.Parse(c[2]);
            var options = new Lz4FrameOptions
            {
                Level = Math.Max(level, 0),
                Acceleration = level < 0 ? 1 - level : 1,
                MaxBlockSize = (Lz4BlockSize)int.Parse(c[3]),
                LinkedBlocks = c[4] == "1",
                FavorDecompressionSpeed = c[5] == "1",
                BlockChecksum = c[6] == "1",
                ContentChecksum = c[7] == "1",
                StoreContentSize = c[8] == "1",
            };
            var one = new Lz4LevelCase(k, c[0], c[1], options, string.Join(' ', c[..9]), int.Parse(c[9]), c[10]);
            if (which(one)) cases.Add(one);
        }
        return cases;
    }

    /// <summary>Compresses the chosen cases, one in <paramref name="parts"/>, in waves of <paramref name="waveBlocks"/> times 64 KB, with <paramref name="budget"/> steps a launch.</summary>
    private async Task Lz4LevelsIdenticalAsync(Func<Lz4LevelCase, bool> which, int part = 0, int parts = 1, int waveBlocks = Lz4FrameCompressorGpu.DefaultWaveBlocks, int? budget = null)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc, waveBlocks);
            comp.BlockEncoder.Budget = budget;
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            var data = new Dictionary<string, byte[]>();
            var failures = new List<string>();
            var cases = Lz4LevelCases(which);
            int count = 0, rounds = 0, passes = 0;
            for (int k = part; k < cases.Count; k += parts)
            {
                var c = cases[k];
                count++;
                try
                {
                    if (!data.TryGetValue(c.Data, out var raw)) data[c.Data] = raw = ZlibData(c.Data);
                    var got = await comp.CompressAsync(raw, c.Options);
                    rounds = Math.Max(rounds, comp.BlockEncoder.Rounds);
                    passes = Math.Max(passes, comp.BlockEncoder.Passes);
                    if (got.Length == c.Length && Sha256Text(got) == c.Sha) continue;
                    if (!string.IsNullOrEmpty(dump)) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, $"lz4_{c.Row:0000}_{waveBlocks}.lz4"), got);
                    failures.Add($"{c.Row} {c.Text}: {got.Length} bytes, liblz4 {c.Length}");
                }
                catch (Exception ex)
                {
                    failures.Add($"{c.Row} {c.Text}: {ex.GetType().Name}: {ex.Message}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {count - failures.Count} of {count} frames are liblz4's; at most {rounds} rounds, {passes} passes");
            True(count > 0 && count >= cases.Count / parts, $"only {count} cases");
            True(failures.Count == 0, $"{failures.Count} of {count} differ from liblz4:\n" + string.Join("\n", failures.Take(60)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_Levels_ByteIdenticalWithLiblz4_1of2() => Lz4LevelsIdenticalAsync(c => c.Group == "levels", 0, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_Levels_ByteIdenticalWithLiblz4_2of2() => Lz4LevelsIdenticalAsync(c => c.Group == "levels", 1, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_ShortBlocks_ByteIdenticalWithLiblz4() => Lz4LevelsIdenticalAsync(c => c.Group == "sizes");

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_RunsAndPeriods_ByteIdenticalWithLiblz4_1of2() => Lz4LevelsIdenticalAsync(c => c.Group == "repeats", 0, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_RunsAndPeriods_ByteIdenticalWithLiblz4_2of2() => Lz4LevelsIdenticalAsync(c => c.Group == "repeats", 1, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_FarthestMatches_ByteIdenticalWithLiblz4() => Lz4LevelsIdenticalAsync(c => c.Group == "reach");

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_AccelerationsAndFrameSettings_ByteIdenticalWithLiblz4() => Lz4LevelsIdenticalAsync(c => c.Group is "fast" or "frames");

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_LargeBlocks_ByteIdenticalWithLiblz4_1of2() => Lz4LevelsIdenticalAsync(c => c.Group == "big", 0, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_LargeBlocks_ByteIdenticalWithLiblz4_2of2() => Lz4LevelsIdenticalAsync(c => c.Group == "big", 1, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_MoreThanAWave_ByteIdenticalWithLiblz4() => Lz4LevelsIdenticalAsync(c => c.Group == "huge");

    /// <summary>Waves of one block: everything that is kept from wave to wave is used many times.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_LevelsInSmallWaves_ByteIdenticalWithLiblz4() => Lz4LevelsIdenticalAsync(c => c.Group is not ("big" or "huge"), 1, 4, waveBlocks: 1);

    /// <summary>Launches of a few steps: a thread is interrupted everywhere it can be.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_LevelsInShortLaunches_ByteIdenticalWithLiblz4()
        => Lz4LevelsIdenticalAsync(c => c.Group == "sizes" || (c.Options.Level < 6 && c.Group is "repeats" or "reach"), 2, 6, budget: 997);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Lz4FrameCompressorGpu_Levels_Views_AndSettingsOutOfRange()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc);
            var raw = ZlibData("t0,50000+p0,50000");
            using var input = acc.Allocate1D<byte>(raw.Length + 512);
            using var output = acc.Allocate1D<byte>(Lz4FrameCompressorGpu.GetMaxCompressedSize(raw.Length) + 256);
            input.View.MemSet(0xAA);
            DeviceTransfer.Upload(input.View.SubView(256, raw.Length), raw);
            // the data in the middle of a buffer, behind and in front of other bytes; one object for all levels
            foreach (var o in new Lz4FrameOptions[]
            {
                new() { Level = 9, LinkedBlocks = true }, new() { Level = 2, MaxBlockSize = Lz4BlockSize.Max256KB }, new() { Level = 12 }, new() { Level = 0, LinkedBlocks = true }, new(), new() { Level = 3 },
            })
            {
                var expected = await comp.CompressAsync(raw, o);
                output.View.MemSet(0xBB);
                int n = await comp.CompressAsync(input.View.SubView(256, raw.Length + 256), raw.Length, output.View.SubView(256, output.Length - 256), o);
                var all = await output.View.CopyToHostAsync();
                EqualBytes(expected, all.AsSpan(256, n).ToArray(), $"{o}: from view to view");
                True(all.AsSpan(0, 256).IndexOfAnyExcept((byte)0xBB) < 0 && all.AsSpan(256 + n).IndexOfAnyExcept((byte)0xBB) < 0, $"{o}: bytes around the output were written");
            }
            EqualBytes(await comp.CompressAsync(raw), await comp.CompressAsync(raw, new Lz4FrameOptions { Level = 1 }), "level 1 is level 0");

            async Task Refuse(string what, Lz4FrameOptions o)
            {
                await CaughtAsync<ArgumentOutOfRangeException>(async () => await comp.CompressAsync(raw, o));
                await CaughtAsync<ArgumentOutOfRangeException>(async () => await comp.WarmUpAsync(o));
            }
            await Refuse("level 13", new() { Level = 13 });
            await Refuse("level -1", new() { Level = -1 });
            await Refuse("acceleration 65538", new() { Acceleration = 65538 });
            await Refuse("block size 3", new() { MaxBlockSize = (Lz4BlockSize)3 });
            await Refuse("block size 8", new() { MaxBlockSize = (Lz4BlockSize)8 });
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What the compressor writes comes back from our decoder, at every level with every form of blocks.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task Lz4FrameCompressorGpu_Levels_DecompressorGivesTheDataBack()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc);
            using var dec = new Lz4FrameDecompressorGpu(acc);
            var raw = ZlibData("t0,60000+p0,98000+n7,70000,256+c100000,90000+z0,30000+t10000,40000");
            for (int level = 0; level <= 12; level++)
                for (int form = 0; form < 4; form++)
                {
                    var o = new Lz4FrameOptions
                    {
                        Level = level, LinkedBlocks = (form & 1) != 0, MaxBlockSize = form < 2 ? Lz4BlockSize.Max64KB : Lz4BlockSize.Max256KB, BlockChecksum = true, ContentChecksum = true,
                        FavorDecompressionSpeed = form == 2,
                    };
                    EqualBytes(raw, await dec.DecompressAsync(await comp.CompressAsync(raw, o)), o.ToString());
                }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Times of the levels on 32 MB (CODECS_BENCH).</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task Lz4FrameCompressorGpu_Levels_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc);
            foreach (var (name, spec) in new[] { ("text", "t0,60000"), ("photo", "p0,98000") })
            {
                // pieces that differ, so that matches are found within the text and not in a copy of it
                var part = ZlibData(spec);
                var raw = new byte[32 << 20];
                for (int i = 0; i < raw.Length; i++)
                {
                    int copy = i / part.Length;
                    raw[i] = (byte)(part[(int)((i + (long)copy * 7919) % part.Length)] ^ ((i * 31 + copy) % 97 == 0 ? copy : 0));
                }
                foreach (var (level, size, linked) in new[]
                {
                    (0, Lz4BlockSize.Max64KB, false), (0, Lz4BlockSize.Max4MB, false), (0, Lz4BlockSize.Max64KB, true), (2, Lz4BlockSize.Max64KB, false), (3, Lz4BlockSize.Max64KB, false),
                    (6, Lz4BlockSize.Max64KB, false), (9, Lz4BlockSize.Max64KB, false), (9, Lz4BlockSize.Max4MB, true), (10, Lz4BlockSize.Max64KB, false), (12, Lz4BlockSize.Max64KB, false),
                    (12, Lz4BlockSize.Max4MB, true),
                })
                {
                    var o = new Lz4FrameOptions { Level = level, MaxBlockSize = size, LinkedBlocks = linked };
                    await comp.CompressAsync(raw.AsMemory(0, 1 << 20), o);
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    var file = await comp.CompressAsync(raw, o);
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name} level {level}, {size}{(linked ? ", linked" : "")}: {clock.Elapsed.TotalMilliseconds:F0} ms, {file.Length} bytes, "
                        + $"{comp.BlockEncoder.Rounds} rounds, {comp.BlockEncoder.Passes} passes");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

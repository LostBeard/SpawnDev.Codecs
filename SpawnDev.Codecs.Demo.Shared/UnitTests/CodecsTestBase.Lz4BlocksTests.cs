// Tests for Lz4FrameCompressorGpu's dictionaries and its blocks without a frame: BYTE-IDENTICAL with liblz4 1.10.0 (LZ4F_compressFrame_usingCDict; LZ4_compress_fast,
// LZ4_compress_HC, and with a dictionary LZ4_loadDictSlow or LZ4_loadDictHC before them).
//
// Fixtures: TestData/Lz4/blocks.tsv (scripts/compression/make_lz4_block_fixtures.py) names the data and the dictionary, which ZlibData puts together from TestData/Zlib's text
// and photo, the settings, and the length and SHA-256 of what liblz4 writes. They hold: dictionaries of 3 bytes to 100 KB, text, photo, runs and periods that go on in the
// data; data of 0 bytes to 16 MB, in particular around 4 KB, where liblz4 begins to do it in another way; every level, with and without favouring decompression speed; linked
// blocks, whose first one alone has the dictionary; noise.
//
// What can fail: everything at the dictionary's end (matches that run over it, its last three positions, repeats that go on behind it), the two ways of looking into it, the
// tables it makes, that it is there again before every block; for blocks without a frame, everything that is carried from wave to wave: where a match or a search ends, literals
// that no sequence has taken yet, the output's position, and matches that go on far behind the wave's end.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression.Lz4;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private sealed record Lz4BlockCase(int Row, string Group, bool Frame, string Data, string Dictionary, Lz4FrameOptions Options, string Text, int Length, string Sha)
    {
        public Task<byte[]> CompressAsync(Lz4FrameCompressorGpu comp, byte[] raw, byte[] dictionary)
            => Frame ? comp.CompressAsync(raw, Options with { Dictionary = dictionary }) : comp.CompressBlockAsync(raw, new Lz4BlockOptions
            {
                Level = Options.Level, Acceleration = Options.Acceleration, FavorDecompressionSpeed = Options.FavorDecompressionSpeed, Dictionary = dictionary,
            });
    }

    private static List<Lz4BlockCase> Lz4BlockCases(Func<Lz4BlockCase, bool> which)
    {
        var cases = new List<Lz4BlockCase>();
        var lines = ReadEmbeddedText(Lz4FixturePrefix + "blocks.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries);
        for (int k = 0; k < lines.Length; k++)
        {
            var c = lines[k].TrimEnd('\r').Split('\t');
            int level = int.Parse(c[4]);
            bool frame = c[1] == "frame";
            var options = new Lz4FrameOptions
            {
                Level = Math.Max(level, 0),
                Acceleration = level < 0 ? 1 - level : 1,
                MaxBlockSize = frame ? (Lz4BlockSize)int.Parse(c[5]) : Lz4BlockSize.Max64KB,
                LinkedBlocks = c[6] == "1",
                FavorDecompressionSpeed = c[7] == "1",
                DictionaryId = uint.Parse(c[8]),
            };
            var one = new Lz4BlockCase(k, c[0], frame, c[2], c[3] == "-" ? "" : c[3], options, string.Join(' ', c[..9]), int.Parse(c[9]), c[10]);
            if (which(one)) cases.Add(one);
        }
        return cases;
    }

    private async Task Lz4BlocksIdenticalAsync(Func<Lz4BlockCase, bool> which, int part = 0, int parts = 1, int waveBlocks = Lz4FrameCompressorGpu.DefaultWaveBlocks, int? budget = null)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc, waveBlocks);
            comp.BlockEncoder.Budget = budget;
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            var data = new Dictionary<string, byte[]>();
            byte[] DataOf(string spec) => data.TryGetValue(spec, out var d) ? d : data[spec] = ZlibData(spec);
            var failures = new List<string>();
            var cases = Lz4BlockCases(which);
            int count = 0, rounds = 0;
            for (int k = part; k < cases.Count; k += parts)
            {
                var c = cases[k];
                count++;
                try
                {
                    var got = await c.CompressAsync(comp, DataOf(c.Data), DataOf(c.Dictionary));
                    rounds = Math.Max(rounds, comp.BlockEncoder.Rounds);
                    if (got.Length == c.Length && Sha256Text(got) == c.Sha) continue;
                    if (!string.IsNullOrEmpty(dump)) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, $"lz4b_{c.Row:0000}_{waveBlocks}.lz4"), got);
                    failures.Add($"{c.Row} {c.Text}: {got.Length} bytes, liblz4 {c.Length}");
                }
                catch (Exception ex)
                {
                    failures.Add($"{c.Row} {c.Text}: {ex.GetType().Name}: {ex.Message}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {count - failures.Count} of {count} are liblz4's; at most {rounds} rounds");
            True(count > 0 && count >= cases.Count / parts, $"only {count} cases");
            True(failures.Count == 0, $"{failures.Count} of {count} differ from liblz4:\n" + string.Join("\n", failures.Take(60)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_PlainBlocks_ByteIdenticalWithLiblz4() => Lz4BlocksIdenticalAsync(c => c.Group == "blocks");

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_FramesWithDictionaries_ByteIdenticalWithLiblz4_1of4() => Lz4BlocksIdenticalAsync(c => c.Group == "frames", 0, 4);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_FramesWithDictionaries_ByteIdenticalWithLiblz4_2of4() => Lz4BlocksIdenticalAsync(c => c.Group == "frames", 1, 4);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_FramesWithDictionaries_ByteIdenticalWithLiblz4_3of4() => Lz4BlocksIdenticalAsync(c => c.Group == "frames", 2, 4);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_FramesWithDictionaries_ByteIdenticalWithLiblz4_4of4() => Lz4BlocksIdenticalAsync(c => c.Group == "frames", 3, 4);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_PlainBlocksWithDictionaries_ByteIdenticalWithLiblz4_1of2() => Lz4BlocksIdenticalAsync(c => c.Group == "dictionaries", 0, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_PlainBlocksWithDictionaries_ByteIdenticalWithLiblz4_2of2() => Lz4BlocksIdenticalAsync(c => c.Group == "dictionaries", 1, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_LargePlainBlocks_ByteIdenticalWithLiblz4() => Lz4BlocksIdenticalAsync(c => c.Group == "big");

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_PlainBlocksOfMoreThanAWave_ByteIdenticalWithLiblz4() => Lz4BlocksIdenticalAsync(c => c.Group == "huge");

    /// <summary>Waves of 64 KB: a block without a frame goes on from each to the next.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_PlainBlocksInSmallWaves_ByteIdenticalWithLiblz4()
        => Lz4BlocksIdenticalAsync(c => c.Group == "blocks" || (c.Group is "dictionaries" or "frames" && c.Row % 8 == 0), waveBlocks: 1);

    /// <summary>Repeats and copies over several waves of 64 and 128 KB: the matches, and the searches at their ends, go on where a wave has no links any more.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task Lz4FrameCompressorGpu_RepeatsOverManyWaves_ByteIdenticalWithLiblz4()
    {
        await Lz4BlocksIdenticalAsync(c => c.Group == "waves", waveBlocks: 1);
        await Lz4BlocksIdenticalAsync(c => c.Group == "waves", 0, 3, waveBlocks: 2);
        // and interrupted everywhere
        await Lz4BlocksIdenticalAsync(c => c.Group == "waves" && c.Options.Level < 11, 1, 5, waveBlocks: 1, budget: 613);
    }

    /// <summary>Launches of a few steps: a thread is interrupted everywhere it can be.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task Lz4FrameCompressorGpu_DictionariesInShortLaunches_ByteIdenticalWithLiblz4()
        => Lz4BlocksIdenticalAsync(c => c.Group is "dictionaries" or "frames" && c.Options.Level < 11, 5, 24, budget: 613);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task Lz4FrameCompressorGpu_PlainBlocks_Views_RoundTrips_AndSettingsOutOfRange()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc, 1);
            using var dec = new Lz4FrameDecompressorGpu(acc);
            byte[] raw = ZlibData("t0,50000+p0,50000+n3,70000,256+t20000,30000"), dictionary = ZlibData("t10000,50000"), other = ZlibData("p0,70000");
            long most = Lz4FrameCompressorGpu.GetMaxCompressedBlockSize(raw.Length);
            using var input = acc.Allocate1D<byte>(raw.Length + 512);
            using var output = acc.Allocate1D<byte>(most + 512);
            input.View.MemSet(0xAA);
            DeviceTransfer.Upload(input.View.SubView(256, raw.Length), raw);
            // one object for all levels, frames in between, and dictionaries that come and go
            foreach (int level in new[] { 9, 0, 2, 12, 3, 1, 2 })
                foreach (var d in new[] { [], dictionary, other, dictionary })
                {
                    var o = new Lz4BlockOptions { Level = level, Dictionary = d };
                    string what = $"level {level}, dictionary of {d.Length}";
                    var expected = await comp.CompressBlockAsync(raw, o);
                    output.View.MemSet(0xBB);
                    int n = await comp.CompressBlockAsync(input.View.SubView(256, raw.Length + 256), raw.Length, output.View.SubView(256, output.Length - 256), o);
                    var all = await output.View.CopyToHostAsync();
                    EqualBytes(expected, all.AsSpan(256, n).ToArray(), $"{what}: from view to view");
                    True(all.AsSpan(0, 256).IndexOfAnyExcept((byte)0xBB) < 0 && all.AsSpan(256 + n).IndexOfAnyExcept((byte)0xBB) < 0, $"{what}: bytes around the output were written");
                    EqualBytes(raw, await dec.DecompressBlockAsync(expected, raw.Length, new Lz4DecodeOptions { Dictionary = d }), $"{what}: the block comes back");
                    var frame = await comp.CompressAsync(raw, new Lz4FrameOptions { Level = level, Dictionary = d, DictionaryId = (uint)d.Length, LinkedBlocks = level == 12, ContentChecksum = true });
                    EqualBytes(raw, await dec.DecompressAsync(frame, new Lz4DecodeOptions { Dictionary = d }), $"{what}: the frame comes back");
                    var id = Lz4FrameDecompressorGpu.ReadFrameInfo(frame).DictionaryId;
                    True(id == (d.Length == 0 ? (uint?)null : (uint)d.Length), $"{what}: the header names dictionary {id}");
                }
            // a dictionary that is changed in place is another one
            var changing = (byte[])dictionary.Clone();
            var first = await comp.CompressBlockAsync(raw, new Lz4BlockOptions { Level = 5, Dictionary = changing });
            System.Array.Reverse(changing);
            var second = await comp.CompressBlockAsync(raw, new Lz4BlockOptions { Level = 5, Dictionary = changing });
            EqualBytes(raw, await dec.DecompressBlockAsync(second, raw.Length, new Lz4DecodeOptions { Dictionary = changing }), "with the reversed dictionary");
            True(!first.AsSpan().SequenceEqual(second), "the dictionary's change makes no difference");
            EqualBytes(new byte[1], await comp.CompressBlockAsync(ReadOnlyMemory<byte>.Empty), "nothing");
            Equal(1L + 1 / 255 + 16, Lz4FrameCompressorGpu.GetMaxCompressedBlockSize(1), "the most one byte can become");

            async Task Refuse(Lz4BlockOptions o)
            {
                await CaughtAsync<ArgumentOutOfRangeException>(async () => await comp.CompressBlockAsync(raw, o));
                await CaughtAsync<ArgumentOutOfRangeException>(async () => await comp.WarmUpAsync(o));
            }
            await Refuse(new() { Level = 13 });
            await Refuse(new() { Level = -1 });
            await Refuse(new() { Acceleration = 0 });
            await CaughtAsync<ArgumentException>(async () => await comp.CompressBlockAsync(input.View, raw.Length, output.View.SubView(0, most - 1)));
            await CaughtAsync<ArgumentOutOfRangeException>(async () => await comp.CompressBlockAsync(input.View, raw.Length + 513, output.View));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Lz4FrameCompressorGpu_PlainBlock_TypedArrayOverload()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArrays are the browser's.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc);
            await RunLz4CompressBlockTypedArray(comp);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunLz4CompressBlockTypedArray(Lz4FrameCompressorGpu comp)
    {
        var raw = ZlibData("t0,50000+p0,30000");
        var o = new Lz4BlockOptions { Level = 9, Dictionary = ZlibData("t10000,5000") };
        var expected = await comp.CompressBlockAsync(raw, o);
        using var js = new Uint8Array(raw.Length);
        js.Set(raw);
        using var block = await comp.CompressBlockAsync(js, o);
        EqualBytes(expected, block.ReadBytes(), "from a Uint8Array");
    }

    /// <summary>Times of many small messages with a dictionary, and of blocks without a frame (CODECS_BENCH).</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task Lz4FrameCompressorGpu_PlainBlocks_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var comp = new Lz4FrameCompressorGpu(acc);
            var text = ZlibData("t0,60000");
            foreach (int level in new[] { 0, 2, 3, 9, 12 })
                foreach (bool frame in new[] { false, true })
                    foreach (var d in new[] { [], text })
                    {
                        async Task<int> One(int k)
                        {
                            var message = text.AsMemory(k * 997 % 50000, 1500);
                            var file = frame ? await comp.CompressAsync(message, new Lz4FrameOptions { Level = level, Dictionary = d })
                                : await comp.CompressBlockAsync(message, new Lz4BlockOptions { Level = level, Dictionary = d });
                            return file.Length;
                        }
                        await One(0);
                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        long bytes = 0;
                        for (int k = 0; k < 50; k++) bytes += await One(k);
                        Console.WriteLine($"[report] {acc.AcceleratorType} level {level}, {(frame ? "frame" : "block")} of 1500 bytes, {(d.Length == 0 ? "no dictionary" : "dictionary")}: "
                            + $"{clock.Elapsed.TotalMilliseconds / 50:F2} ms, {bytes / 50} bytes");
                    }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

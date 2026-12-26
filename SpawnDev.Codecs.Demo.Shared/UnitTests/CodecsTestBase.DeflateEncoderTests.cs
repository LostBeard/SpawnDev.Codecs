// Tests for DeflateEncoderGpu (the file must be zlib's, byte for byte) and DeflateDecoderGpu.
//
// Fixtures (TestData/Zlib, scripts/compression/make_zlib_fixtures.py; truth = zlib 1.3.1 itself): 1702 encodes. The data are put together from pieces of a
// text, of filtered rows of a photo, of noise, runs and copies, the same way here and in the script; the manifest has the length and SHA-256 of the file.
//   levels      every level with every strategy: text, photo, noise (stored blocks), few values, runs, sizes at the edges of a block
//   windows     window bits 8 to 15 with memory levels 1 to 9
//   reach       a match exactly as far back as the window allows, near the end of the input, where zlib moves its window once more
//   dictionary  dictionaries from 1 byte to more than the window
//   containers  raw and gzip, all fields of the gzip header
//   limits      own limits of the search (deflateTune), also ones that no level has
//   large       5.5 MB, more than one wave
//
// What can fail: the chains across segments and waves, the state carried from wave to wave, the rounds of levels 1 to 3 (what a segment leaves to the next
// one, and when it has to start again), the order in which the heap gives out nodes, the moment a block ends, whether a block may still be stored.

using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string ZlibPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Zlib.";
    private static byte[]? _zlibText, _zlibPhoto;

    /// <summary>The data a text of the manifest stands for (see make_zlib_fixtures.py).</summary>
    private static byte[] ZlibData(string spec)
    {
        _zlibText ??= Gunzip(ReadEmbedded(ZlibPrefix + "text.bin.gz"));
        _zlibPhoto ??= Gunzip(ReadEmbedded(ZlibPrefix + "photo.bin.gz"));
        var b = new List<byte>();
        foreach (var piece in spec.Split('+', StringSplitOptions.RemoveEmptyEntries))
        {
            var v = piece[1..].Split(',').Select(int.Parse).ToArray();
            switch (piece[0])
            {
                case 't': b.AddRange(_zlibText.AsSpan(v[0], v[1])); break;
                case 'p': b.AddRange(_zlibPhoto.AsSpan(v[0], v[1])); break;
                case 'z': b.AddRange(Enumerable.Repeat((byte)v[0], v[1])); break;
                case 'n':
                    uint x = (uint)v[0];
                    for (int i = 0; i < v[1]; i++)
                    {
                        x = unchecked(x * 1664525 + 1013904223);
                        b.Add((byte)((x >> 24) % (uint)v[2]));
                    }
                    break;
                case 'c':
                    for (int i = 0; i < v[1]; i++) b.Add(b[^v[0]]);
                    break;
                default: throw new Exception($"unknown piece {piece}");
            }
        }
        return b.ToArray();
    }

    private sealed record ZlibCase(int Row, string Group, string Data, DeflateEncodeOptions Options, string Text, int Length, string Sha);

    private static List<ZlibCase> ZlibCases(Func<string, bool> group)
    {
        var cases = new List<ZlibCase>();
        var rows = System.Text.Encoding.UTF8.GetString(ReadEmbedded(ZlibPrefix + "manifest.tsv")).Split('\n').Select(r => r.TrimEnd('\r')).Where(r => r.Length > 0).ToArray();
        for (int k = 0; k < rows.Length; k++)
        {
            var c = rows[k].Split('\t');
            if (!group(c[0])) continue;
            var container = c[6] switch { "zlib" => DeflateContainer.Zlib, "raw" => DeflateContainer.Raw, _ => DeflateContainer.GZip };
            GZipHeader? header = null;
            if (c[9].Length > 0)
            {
                header = new GZipHeader();
                foreach (var field in c[9].Split(';'))
                {
                    int at = field.IndexOf('=');
                    string v = field[(at + 1)..];
                    header = field[..at] switch
                    {
                        "text" => header with { Text = v == "1" },
                        "time" => header with { Time = uint.Parse(v) },
                        "os" => header with { OperatingSystem = byte.Parse(v) },
                        "hcrc" => header with { HeaderChecksum = v == "1" },
                        "extra" => header with { Extra = Convert.FromHexString(v) },
                        "name" => header with { Name = System.Text.Encoding.Latin1.GetString(Convert.FromHexString(v)) },
                        "comment" => header with { Comment = System.Text.Encoding.Latin1.GetString(Convert.FromHexString(v)) },
                        _ => throw new Exception($"unknown field {field}"),
                    };
                }
            }
            var limits = c[8].Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
            var options = new DeflateEncodeOptions
            {
                Level = int.Parse(c[2]),
                Strategy = c[3] switch
                {
                    "default" => DeflateStrategy.Default, "filtered" => DeflateStrategy.Filtered, "huffman" => DeflateStrategy.HuffmanOnly, "rle" => DeflateStrategy.Rle, _ => DeflateStrategy.Fixed,
                },
                WindowBits = int.Parse(c[4]),
                MemoryLevel = int.Parse(c[5]),
                Container = container,
                Dictionary = c[7].Length > 0 ? ZlibData(c[7]) : null,
                SearchLimits = limits.Length == 4 ? new DeflateSearchLimits(limits[0], limits[1], limits[2], limits[3]) : null,
                Header = header,
            };
            cases.Add(new ZlibCase(k, c[0], c[1], options, string.Join(' ', c[..9].Where(x => x.Length > 0)), int.Parse(c[10]), c[11]));
        }
        return cases;
    }

    /// <summary>Encodes the cases of a group, one in <paramref name="parts"/>, in waves of <paramref name="segments"/> segments (0 = the encoder's own).</summary>
    private async Task ZlibIdenticalAsync(Func<string, bool> group, int part, int parts, int segments = 0, int? budget = null, int levels = 9)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new DeflateEncoderGpu(acc, segments) { Budget = budget };
            string? dump = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_DUMP_DIR");
            var data = new Dictionary<string, byte[]>();
            var failures = new List<string>();
            var cases = ZlibCases(group).Where(c => c.Options.Level <= levels).ToList();
            int count = 0, rounds = 0, single = 0;
            for (int k = part; k < cases.Count; k += parts)
            {
                var c = cases[k];
                count++;
                try
                {
                    if (!data.TryGetValue(c.Data, out var raw)) data[c.Data] = raw = ZlibData(c.Data);
                    var got = await enc.EncodeAsync(raw, c.Options);
                    rounds = Math.Max(rounds, enc.Rounds);
                    single += enc.SerialLaunches;
                    if (got.Length == c.Length && Sha256Text(got) == c.Sha) continue;
                    if (!string.IsNullOrEmpty(dump)) System.IO.File.WriteAllBytes(System.IO.Path.Combine(dump, $"zlib_{c.Row:0000}_{segments}.bin"), got);
                    failures.Add($"{c.Row} {c.Text}: {got.Length} bytes, zlib {c.Length}");
                }
                catch (Exception ex)
                {
                    failures.Add($"{c.Row} {c.Text}: {ex.GetType().Name}: {ex.Message}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {count - failures.Count} of {count} files are zlib's; at most {rounds} rounds, {single} launches of single threads");
            True(count > 0 && count >= cases.Count / parts, $"only {count} cases");
            True(failures.Count == 0, $"{failures.Count} of {count} differ from zlib:\n" + string.Join("\n", failures.Take(60)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_LevelsAndStrategies_ByteIdenticalWithZlib_1of2() => ZlibIdenticalAsync(g => g == "levels", 0, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_LevelsAndStrategies_ByteIdenticalWithZlib_2of2() => ZlibIdenticalAsync(g => g == "levels", 1, 2);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_WindowsAndMemoryLevels_ByteIdenticalWithZlib() => ZlibIdenticalAsync(g => g == "windows", 0, 1);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_FarthestMatches_ByteIdenticalWithZlib() => ZlibIdenticalAsync(g => g == "reach", 0, 1);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_DictionariesAndContainers_ByteIdenticalWithZlib() => ZlibIdenticalAsync(g => g is "dictionary" or "containers", 0, 1);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_OwnLimits_ByteIdenticalWithZlib() => ZlibIdenticalAsync(g => g == "limits", 0, 1);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_MoreThanAWave_ByteIdenticalWithZlib() => ZlibIdenticalAsync(g => g == "large", 0, 1);

    /// <summary>Waves of one segment: everything that goes on from wave to wave is used many times.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_SmallWaves_ByteIdenticalWithZlib_1of2() => ZlibIdenticalAsync(g => g != "large", 1, 5, segments: 1);

    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_SmallWaves_ByteIdenticalWithZlib_2of2() => ZlibIdenticalAsync(g => g != "large", 3, 5, segments: 2);

    /// <summary>Levels 1 to 3 in launches of a few steps: a segment's thread is interrupted everywhere it can be, also within a match.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public Task DeflateEncoderGpu_FastLevelsInShortLaunches_ByteIdenticalWithZlib() => ZlibIdenticalAsync(g => g != "large", 2, 6, segments: 3, budget: 613, levels: 3);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task DeflateEncoderGpu_Views_AndSettingsOutOfRange()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new DeflateEncoderGpu(acc);
            var raw = ZlibData("t0,30000");
            var expected = await enc.EncodeAsync(raw);
            using var input = acc.Allocate1D<byte>(raw.Length + 512);
            using var output = acc.Allocate1D<byte>(DeflateEncoderGpu.GetMaxCompressedSize(raw.Length) + 256);
            // the data in the middle of a buffer, behind and in front of other bytes
            input.View.MemSet(0xAA);
            output.View.MemSet(0xBB);
            DeviceTransfer.Upload(input.View.SubView(256, raw.Length), raw);
            int n = await enc.EncodeAsync(input.View.SubView(256, raw.Length + 256), raw.Length, output.View.SubView(256, output.Length - 256));
            var all = await output.View.CopyToHostAsync();
            EqualBytes(expected, all.AsSpan(256, n).ToArray(), "from view to view");
            True(all.AsSpan(0, 256).IndexOfAnyExcept((byte)0xBB) < 0 && all.AsSpan(256 + n).IndexOfAnyExcept((byte)0xBB) < 0, "bytes around the output were written");

            async Task Refuse<T>(string what, DeflateEncodeOptions o) where T : Exception
            {
                try { await enc.EncodeAsync(raw, o); }
                catch (T) { return; }
                throw new Exception($"{what} was accepted");
            }
            await Refuse<ArgumentOutOfRangeException>("level 10", new() { Level = 10 });
            await Refuse<ArgumentOutOfRangeException>("level -1", new() { Level = -1 });
            await Refuse<ArgumentOutOfRangeException>("a window of 7 bits", new() { WindowBits = 7 });
            await Refuse<ArgumentOutOfRangeException>("a window of 16 bits", new() { WindowBits = 16 });
            await Refuse<ArgumentOutOfRangeException>("a window of 8 bits without zlib's container", new() { WindowBits = 8, Container = DeflateContainer.Raw });
            await Refuse<ArgumentOutOfRangeException>("memory level 0", new() { MemoryLevel = 0 });
            await Refuse<ArgumentOutOfRangeException>("memory level 10", new() { MemoryLevel = 10 });
            await Refuse<ArgumentOutOfRangeException>("strategy 5", new() { Strategy = (DeflateStrategy)5 });
            await Refuse<ArgumentOutOfRangeException>("container 3", new() { Container = (DeflateContainer)3 });
            await Refuse<ArgumentOutOfRangeException>("a negative limit", new() { SearchLimits = new(4, 4, -1, 4) });
            await Refuse<ArgumentException>("a dictionary with gzip", new() { Container = DeflateContainer.GZip, Dictionary = new byte[] { 1 } });
            await Refuse<ArgumentException>("a gzip header with zlib's container", new() { Header = new() });
            await Refuse<ArgumentException>("a name with a zero character", new() { Container = DeflateContainer.GZip, Header = new() { Name = "a\0b" } });
            await Refuse<ArgumentException>("a name that is not Latin-1", new() { Container = DeflateContainer.GZip, Header = new() { Name = "\u4e00" } });
            await CaughtAsync<ArgumentException>(async () => await enc.EncodeAsync(input.View, raw.Length, output.View.SubView(0, 1000)));
            await CaughtAsync<ArgumentOutOfRangeException>(async () => await enc.EncodeAsync(input.View, raw.Length + 513, output.View));
            EqualBytes(expected, await enc.EncodeAsync(raw), "after the refusals");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    // ------------------------------------------------------------------
    // Decoder
    // ------------------------------------------------------------------

    /// <summary>What the encoder writes, which the tests above compare with zlib, and what .NET writes comes back; all containers, dictionaries, windows and strategies.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task DeflateDecoderGpu_EveryContainer_GivesTheDataBack()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new DeflateEncoderGpu(acc);
            using var dec = new DeflateDecoderGpu(acc);
            var failures = new List<string>();
            int count = 0;
            async Task Check(string what, byte[] raw, byte[] file, DeflateDecodeOptions? o)
            {
                count++;
                try
                {
                    var back = await dec.DecodeAsync(file, o);
                    if (!back.AsSpan().SequenceEqual(raw)) failures.Add($"{what}: {back.Length} bytes of {raw.Length}, first difference at {back.AsSpan().CommonPrefixLength(raw)}");
                }
                catch (Exception ex) { failures.Add($"{what}: {ex.GetType().Name}: {ex.Message}"); }
            }
            foreach (var c in ZlibCases(g => g is "dictionary" or "containers" or "levels" or "windows").Where((c, k) => c.Group is "containers" || k % 9 == 0))
            {
                var raw = ZlibData(c.Data);
                var file = await enc.EncodeAsync(raw, c.Options);
                // zlib and gzip are told apart by the first bytes
                await Check($"{c.Row} {c.Text}", raw, file, new() { Dictionary = c.Options.Dictionary, Container = c.Options.Container == DeflateContainer.Raw ? DeflateContainer.Raw : null });
            }
            foreach (string spec in new[] { "", "t0,50000", "n1,70000,256", "z5,300000", "t0,60000+n51,200000,17+p0,90000+c300000,500000" })
            {
                var raw = ZlibData(spec);
                foreach (var level in new[] { CompressionLevel.NoCompression, CompressionLevel.Fastest, CompressionLevel.Optimal, CompressionLevel.SmallestSize })
                {
                    byte[] Write(Func<Stream, Stream> make)
                    {
                        var m = new MemoryStream();
                        using (var s = make(m)) s.Write(raw);
                        return m.ToArray();
                    }
                    // .NET writes nothing at all for no data
                    if (raw.Length == 0) continue;
                    await Check($".NET zlib {level} {spec}", raw, Write(m => new ZLibStream(m, level)), null);
                    await Check($".NET gzip {level} {spec}", raw, Write(m => new GZipStream(m, level)), null);
                    await Check($".NET deflate {level} {spec}", raw, Write(m => new DeflateStream(m, level)), new() { Container = DeflateContainer.Raw });
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {count - failures.Count} of {count} files decoded");
            True(count > 200, $"only {count} files");
            True(failures.Count == 0, $"{failures.Count} of {count}:\n" + string.Join("\n", failures.Take(40)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task DeflateDecoderGpu_Members_Headers_DamageAndLimits()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new DeflateEncoderGpu(acc);
            using var dec = new DeflateDecoderGpu(acc);
            byte[] a = ZlibData("t0,40000"), b = ZlibData("p0,30000");
            var gzip = new DeflateEncodeOptions { Container = DeflateContainer.GZip };
            var header = new GZipHeader { Text = true, Time = 1766534400, OperatingSystem = 3, Extra = new byte[] { 65, 66, 1, 0, 7 }, Name = "donn\u00e9es", Comment = new string('c', 3000), HeaderChecksum = true };
            var fa = await enc.EncodeAsync(a, gzip with { Header = header });
            var fb = await enc.EncodeAsync(b, gzip);
            var fe = await enc.EncodeAsync(System.Array.Empty<byte>(), gzip);
            // members in a row, an empty one among them, and what is not a member behind them
            EqualBytes(a.Concat(b).Concat(b).ToArray(), await dec.DecodeAsync(fa.Concat(fe).Concat(fb).Concat(fb).ToArray()), "four members");
            EqualBytes(a, await dec.DecodeAsync(fa.Concat(new byte[100]).ToArray()), "zeros behind the file");

            var (read, length) = DeflateDecoderGpu.ReadGZipHeader(fa);
            Equal(10 + 2 + 5 + 8 + 3001 + 2, length, "length of the header");
            True(read.Text && read.Time == header.Time && read.OperatingSystem == 3 && read.Name == header.Name && read.Comment == header.Comment && read.HeaderChecksum
                && read.Extra.AsSpan().SequenceEqual(header.Extra), "fields of the header");
            var (plain, ten) = DeflateDecoderGpu.ReadGZipHeader(fb);
            True(ten == 10 && plain is { Text: false, Time: 0, OperatingSystem: 255, Name: null, Comment: null, Extra: null, HeaderChecksum: false }, "the shortest header");

            async Task Damaged(string what, byte[] file, DeflateDecodeOptions? o = null)
            {
                try { await dec.DecodeAsync(file, o); }
                catch (InvalidDataException) { return; }
                throw new Exception($"{what} was accepted");
            }
            byte[] Changed(byte[] file, int at, byte by = 1)
            {
                var f = (byte[])file.Clone();
                f[at < 0 ? f.Length + at : at] ^= by;
                return f;
            }
            var z = await enc.EncodeAsync(a);
            await Damaged("a wrong Adler-32", Changed(z, -1));
            await Damaged("a wrong CRC-32", Changed(fb, -8));
            await Damaged("a wrong length", Changed(fb, -1));
            await Damaged("a wrong checksum of the header", Changed(fa, 5));
            await Damaged("a reserved flag", Changed(fb, 3, 0x40));
            await Damaged("a wrong zlib header", Changed(z, 1));
            await Damaged("a file without its end", z[..(z.Length / 2)]);
            await Damaged("a file without its checksum", z[..^3]);
            await Damaged("a header without its end", fa[..2000]);
            await Damaged("no data", System.Array.Empty<byte>());
            await Damaged("one byte", new byte[] { 0x78 });
            await Damaged("a damaged second member", fa.Concat(Changed(fb, -8)).ToArray());
            EqualBytes(a, await dec.DecodeAsync(Changed(z, -1), new() { VerifyChecksum = false }), "a wrong checksum that is not looked at");

            // dictionaries
            var dictionary = ZlibData("t100,20000");
            var fd = await enc.EncodeAsync(a, new() { Dictionary = dictionary });
            True(fd.Length < z.Length, "the dictionary does not help");
            await Damaged("no dictionary", fd);
            await Damaged("another dictionary", fd, new() { Dictionary = b });
            EqualBytes(a, await dec.DecodeAsync(z, new() { Dictionary = dictionary }), "a dictionary that is not needed");

            // room
            var many = await enc.EncodeAsync(new byte[3_000_000], new() { Level = 9 });
            Equal(3_000_000, (await dec.DecodeAsync(many)).Length, "a small file with many bytes");
            await ThrowsAsync<DecodeLimitException>(() => dec.DecodeAsync(many, new() { MaxOutputBytes = 2_999_999 }), "more than the limit");
            Equal(3_000_000, (await dec.DecodeAsync(many, new() { MaxOutputBytes = 3_000_000 })).Length, "exactly the limit");
            using var input = acc.Allocate1D<byte>(z.Length);
            using var output = acc.Allocate1D<byte>(a.Length + 256);
            input.View.CopyFromCPU(z);
            output.View.MemSet(0xBB);
            Equal(a.Length, await dec.DecodeAsync(input.View, z.Length, output.View), "from view to view");
            var all = await output.View.CopyToHostAsync();
            EqualBytes(a, all[..a.Length], "from view to view");
            True(all.AsSpan(a.Length).IndexOfAnyExcept((byte)0xBB) < 0, "bytes behind the data were written");
            await CaughtAsync<InvalidDataException>(async () => await dec.DecodeAsync(input.View, z.Length, output.View.SubView(0, a.Length - 1)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "BrowserOnly,NotOnWebGL")]
    public async Task DeflateEncoderGpu_AndDecoder_TypedArrays()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try { await RunDeflateTypedArrays(acc); }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunDeflateTypedArrays(Accelerator acc)
    {
        using var enc = new DeflateEncoderGpu(acc);
        using var dec = new DeflateDecoderGpu(acc);
        var raw = ZlibData("t0,50000");
        using var js = new Uint8Array(raw.Length);
        js.Set(raw);
        foreach (var o in new DeflateEncodeOptions[] { new(), new() { Container = DeflateContainer.GZip, Level = 9 } })
        {
            var expected = await enc.EncodeAsync(raw, o);
            using var file = await enc.EncodeAsync(js, o);
            EqualBytes(expected, file.ReadBytes(), "encoded");
            using var back = await dec.DecodeAsync(file);
            EqualBytes(raw, back.ReadBytes(), "decoded");
        }
    }

    /// <summary>Times on 32 MB of text, filtered picture rows and few values; zlib itself on one thread for comparison.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task DeflateEncoderGpu_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new DeflateEncoderGpu(acc);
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
                foreach (int level in new[] { 1, 3, 4, 6, 9 })
                {
                    var o = new DeflateEncodeOptions { Level = level };
                    await enc.EncodeAsync(raw.AsMemory(0, 1 << 20), o);
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    var file = await enc.EncodeAsync(raw, o);
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name} level {level}: {clock.Elapsed.TotalMilliseconds:F0} ms, {file.Length} bytes, {enc.Rounds} rounds, {enc.SerialLaunches} single threads");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

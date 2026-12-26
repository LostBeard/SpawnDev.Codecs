// Tests for LZ4's dictionaries and for blocks without a frame.
//
// Fixtures: TestData/Lz4Dec/dictionary.bin (scripts/compression/make_lz4_dictionary_fixtures.py), written by liblz4 1.10.0: dictionaries of 4 bytes to more than the 64 KB that count,
// matches that begin in the dictionary and go on in the data, blocks of their own (each has the dictionary) and linked ones, blocks without a frame of 0 to 700000 bytes.
//
// What can fail: where the dictionary stands, a match that leaves it, offsets before its start, the header's field for its number, the end of a block without a frame, room that is
// too small, data that make a thread read on for long.

using System.Buffers.Binary;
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
    private sealed record Lz4DictionaryCase(int Row, bool Frame, string Data, string Dictionary, uint Id, byte[] File)
    {
        public Lz4DecodeOptions Options => new() { Dictionary = ZlibData(Dictionary), DictionaryId = Id == 0 ? null : Id };
        public string Text => $"{Row} {(Frame ? "frame" : "block")} {Data} with {Dictionary}";
    }

    private static List<Lz4DictionaryCase> Lz4DictionaryCases()
    {
        var files = ReadEmbedded(Lz4DecFixturePrefix + "dictionary.bin");
        var lines = ReadEmbeddedText(Lz4DecFixturePrefix + "dictionary.tsv").Split('\n', StringSplitOptions.RemoveEmptyEntries);
        return lines.Select((line, row) =>
        {
            var c = line.TrimEnd('\r').Split('\t');
            return new Lz4DictionaryCase(row, c[0] == "frame", c[1], c[2], uint.Parse(c[3]), files.AsSpan(int.Parse(c[4]), int.Parse(c[5])).ToArray());
        }).ToList();
    }

    private static async Task<Lz4FrameDecompressorGpu.Lz4Error> Lz4ReasonAsync(Func<Task> action)
        => (await CaughtAsync<Lz4FrameDecompressorGpu.Lz4FormatException>(action)).Reason;

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Lz4FrameDecompressorGpu_DictionariesAndPlainBlocks_DecodeToTheContent()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Lz4Requirements);
        try
        {
            using var dec = new Lz4FrameDecompressorGpu(acc);
            var failures = new List<string>();
            var cases = Lz4DictionaryCases();
            foreach (var c in cases)
            {
                try
                {
                    var raw = ZlibData(c.Data);
                    var got = c.Frame ? await dec.DecompressAsync(c.File, c.Options) : await dec.DecompressBlockAsync(c.File, raw.Length, c.Options);
                    if (!got.AsSpan().SequenceEqual(raw)) failures.Add($"{c.Text}: {got.Length} bytes of {raw.Length}, first difference at {got.AsSpan().CommonPrefixLength(raw)}");
                }
                catch (Exception ex) { failures.Add($"{c.Text}: {ex.GetType().Name}: {ex.Message}"); }
            }
            True(cases.Count > 60, $"only {cases.Count} cases");
            True(failures.Count == 0, $"{failures.Count} of {cases.Count} decoded wrong:\n" + string.Join("\n", failures));

            // from view to view, and two frames with one dictionary, one after the other
            var one = cases.First(c => c.Frame && c.Id == 7 && c.Dictionary == "t0,20000");
            var text = ZlibData(one.Data);
            var twice = one.File.Concat(one.File).ToArray();
            using var input = DeviceVerify.Upload(acc, twice);
            using var output = DeviceVerify.Poisoned(acc, 2 * text.Length + 64);
            Equal(2 * text.Length, await dec.GetDecompressedLengthAsync(input.View, twice.Length), "the length needs no dictionary");
            Equal(2 * text.Length, await dec.DecompressAsync(input.View, twice.Length, output.View, one.Options), "length of two frames");
            string? diff = await DeviceVerify.CompareAsync(acc, output.View, text.Concat(text).Concat(Enumerable.Repeat((byte)0xAB, 64)).ToArray());
            True(diff == null, $"two frames: {diff}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Lz4FrameDecompressorGpu_DictionariesAndPlainBlocks_Refusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Lz4Requirements);
        try
        {
            using var dec = new Lz4FrameDecompressorGpu(acc);
            var cases = Lz4DictionaryCases();
            var frame = cases.First(c => c.Frame && c.Id == 7 && c.Dictionary == "t0,20000");
            var block = cases.First(c => !c.Frame && c.Dictionary == "t0,20000");
            var plain = cases.First(c => !c.Frame && c.Data == "t0,5000");
            var raw = ZlibData(plain.Data);
            Equal(Lz4FrameDecompressorGpu.Lz4Error.DictionaryMissing, await Lz4ReasonAsync(() => dec.DecompressAsync(frame.File)), "a frame that names a dictionary, without one");
            Equal(Lz4FrameDecompressorGpu.Lz4Error.WrongDictionary, await Lz4ReasonAsync(() => dec.DecompressAsync(frame.File, frame.Options with { DictionaryId = 8 })), "another number");
            Equal(Lz4FrameDecompressorGpu.Lz4Error.BadOffset, await Lz4ReasonAsync(() => dec.DecompressAsync(frame.File, new() { Dictionary = new byte[10] })), "a dictionary that is too short");
            Equal(Lz4FrameDecompressorGpu.Lz4Error.BadOffset, await Lz4ReasonAsync(() => dec.DecompressBlockAsync(block.File, 10000)), "a block whose dictionary is missing");
            Equal(Lz4FrameDecompressorGpu.Lz4Error.OutputTooSmall, await Lz4ReasonAsync(() => dec.DecompressBlockAsync(plain.File, raw.Length - 1)), "a byte too little room");
            Equal(Lz4FrameDecompressorGpu.Lz4Error.BadSequence, await Lz4ReasonAsync(() => dec.DecompressBlockAsync(plain.File.AsMemory(0, plain.File.Length - 1), raw.Length)), "a cut block");
            Equal(Lz4FrameDecompressorGpu.Lz4Error.Empty, await Lz4ReasonAsync(() => dec.DecompressBlockAsync(ReadOnlyMemory<byte>.Empty, raw.Length)), "no block");
            EqualBytes(raw, await dec.DecompressBlockAsync(plain.File, raw.Length + 100000), "more room than needed");
            // lengths beyond 32 bits: a run of 4 million bytes of 255 means a literal or a match of a gigabyte
            var bomb = new byte[4 << 20];
            bomb.AsSpan().Fill(255);
            Equal(Lz4FrameDecompressorGpu.Lz4Error.BadSequence, await Lz4ReasonAsync(() => dec.DecompressBlockAsync(bomb, 1 << 20)), "endless literals");
            new byte[] { 0x1F, 65, 1, 0 }.CopyTo(bomb, 0);
            Equal(Lz4FrameDecompressorGpu.Lz4Error.OutputTooSmall, await Lz4ReasonAsync(() => dec.DecompressBlockAsync(bomb, 1 << 20)), "an endless match");
            EqualBytes(ZlibData(frame.Data), await dec.DecompressAsync(frame.File, frame.Options), "after the refusals");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "CpuOnly")]
    public Task Lz4FrameDecompressorGpu_ReadFrameInfo()
    {
        foreach (var c in Lz4DictionaryCases().Where(c => c.Frame))
        {
            var skipped = new byte[] { 0x5F, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3 };
            var info = Lz4FrameDecompressorGpu.ReadFrameInfo(skipped.Concat(c.File).ToArray());
            Equal(c.Id == 0 ? null : (uint?)c.Id, info.DictionaryId, $"{c.Text}: dictionary");
            Equal((ulong?)ZlibData(c.Data).Length, info.ContentSize, $"{c.Text}: content size");
            Equal(11, info.Offset, $"{c.Text}: offset");
            int first = BinaryPrimitives.ReadInt32LittleEndian(c.File.AsSpan(info.FirstBlockOffset - 11)) & int.MaxValue;
            True(info.FirstBlockOffset - 11 is 15 or 19 && first > 0 && first <= c.File.Length - (info.FirstBlockOffset - 11) - 8, $"{c.Text}: first block at {info.FirstBlockOffset}, {first} bytes");
        }
        foreach (var c in Lz4Cases().Where(c => c.Stored))
        {
            var info = Lz4FrameDecompressorGpu.ReadFrameInfo(ReadEmbedded(Lz4FixturePrefix + c.Name + ".lz4"));
            Equal(new Lz4FrameInfo
            {
                BlockChecksum = c.BlockChecksum, ContentChecksum = c.ContentChecksum, ContentSize = c.StoreSize && c.Length > 0 ? (ulong)c.Length : null,
                FirstBlockOffset = c.StoreSize && c.Length > 0 ? 15 : 7,
            }, info, c.Name);
        }
        var linked = Lz4FrameDecompressorGpu.ReadFrameInfo(ReadEmbedded(Lz4DecFixturePrefix + "text_700000_b256_linked.lz4"));
        True(linked.LinkedBlocks && linked.MaxBlockSize == Lz4BlockSize.Max256KB, $"a linked frame: {linked}");
        True(Lz4FrameDecompressorGpu.ReadFrameInfo(ReadEmbedded(Lz4DecFixturePrefix + "struct_9000000_legacy.lz4")).Legacy, "a legacy frame");
        foreach (var bad in new[] { "", "04224D", "04224D1864", "04224D18A04000", "04224D18644F00", "04224D186430FF", "11223344556677", "502A4D18FFFFFF7F" })
        {
            bool refused = false;
            try { Lz4FrameDecompressorGpu.ReadFrameInfo(Convert.FromHexString(bad)); }
            catch (Lz4FrameDecompressorGpu.Lz4FormatException) { refused = true; }
            True(refused, $"{bad} was accepted");
        }
        return Task.CompletedTask;
    }

    [TestMethod(Category = "BrowserOnly,NotOnWebGL")]
    public async Task Lz4FrameDecompressorGpu_PlainBlock_TypedArrayOverload()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Lz4Requirements);
        try
        {
            using var dec = new Lz4FrameDecompressorGpu(acc);
            await RunLz4PlainBlockTypedArray(dec);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunLz4PlainBlockTypedArray(Lz4FrameDecompressorGpu dec)
    {
        var c = Lz4DictionaryCases().First(c => !c.Frame && c.Dictionary == "t0,20000");
        var raw = ZlibData(c.Data);
        using var js = new Uint8Array(c.File.Length);
        js.Set(c.File);
        using var got = await dec.DecompressBlockAsync(js, raw.Length, c.Options);
        EqualBytes(raw, got.ReadBytes(), "TypedArray overload");
    }
}

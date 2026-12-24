// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Files that say what is not so: they must be read as far as they make sense, or be refused, never make a decoder read outside of them.

using SpawnDev.Codecs.Compression.GDeflate;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using System.Buffers.Binary;
using System.IO.Compression;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static byte[] StrangePngChunk(string type, byte[] data)
    {
        byte[] body = System.Text.Encoding.ASCII.GetBytes(type).Concat(data).ToArray();
        uint crc = 0xFFFFFFFF;
        foreach (byte b in body)
        {
            crc ^= b;
            for (int k = 0; k < 8; k++) crc = (crc & 1) != 0 ? crc >> 1 ^ 0xEDB88320 : crc >> 1;
        }
        return BigEndian(4, data.Length).Concat(body).Concat(BigEndian(4, ~crc)).ToArray();
    }

    /// <summary>EXIF blocks whose list of tags begins outside of them, up to where 32 bits end: the picture has no orientation then.</summary>
    [TestMethod(Timeout = 120000, Category = "NotOnWebGL")]
    public async Task StrangeFiles_ExifListOutsideOfTheFile()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var png = new PngDecoderGpu(acc);
            using var webp = new WebPDecoderGpu(acc);
            var failures = new List<string>();
            using var zlib = new MemoryStream();
            using (var z = new ZLibStream(zlib, CompressionLevel.Optimal, true)) z.Write(new byte[2]);
            foreach (uint at in new uint[] { 8, 0x7FFFFFFF, 0x7FFFFFFE, 0x7FFFFFFD, 0x7FFFFFF0, 0x40000000, 0x80000000, 0xFFFFFFFF, 1000, 27, 26, 25 })
                try
                {
                    // one tag: orientation 6
                    byte[] exif = "MM\0*"u8.ToArray().Concat(BigEndian(4, at)).Concat(new byte[] { 0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0 }).ToArray();
                    int want = at == 8 ? 6 : 1;
                    byte[] picture = new byte[] { 0x89, 0x50, 0x4E, 0x47, 13, 10, 26, 10 }.Concat(StrangePngChunk("IHDR", new byte[] { 0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0 }))
                        .Concat(StrangePngChunk("eXIf", exif)).Concat(StrangePngChunk("IDAT", zlib.ToArray())).Concat(StrangePngChunk("IEND", Array.Empty<byte>())).ToArray();
                    Equal(want, (await png.ReadInfoAsync(picture)).Orientation, $"PNG of {picture.Length} bytes");

                    static byte[] Chunk(string type, byte[] data)
                    {
                        var size = new byte[4];
                        BinaryPrimitives.WriteInt32LittleEndian(size, data.Length);
                        return System.Text.Encoding.ASCII.GetBytes(type).Concat(size).Concat(data).Concat(new byte[data.Length & 1]).ToArray();
                    }
                    // a canvas of 1x1 with EXIF, a lossless picture of 1x1 whose five codes have one symbol each
                    byte[] body = "WEBP"u8.ToArray().Concat(Chunk("VP8X", new byte[] { 8, 0, 0, 0, 0, 0, 0, 0, 0, 0 })).Concat(Chunk("VP8L", new byte[] { 0x2F, 0, 0, 0, 0, 0x88, 0x88, 8 })).Concat(Chunk("EXIF", exif)).ToArray();
                    byte[] file = Chunk("RIFF", body);
                    Equal(want, (await webp.ReadInfoAsync(file)).Orientation, $"WebP of {file.Length} bytes");
                }
                catch (Exception e) { failures.Add($"list at 0x{at:X}: {Cause(e)}"); }
            Console.WriteLine($"[report] {acc.AcceleratorType}: EXIF lists outside of the file, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A GDeflate stream has up to 65535 tiles of 64 KB, which is 4 GB: what does not fit in 32 bits is refused, before memory is taken and before anything is written. The table needs only
    /// 4 bytes a tile, so that a file of 131 KB says so.
    /// </summary>
    [TestMethod(Timeout = 120000, Category = "NotOnWebGL")]
    public async Task StrangeFiles_GDeflateOfMoreThan2GB()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var decoder = new GDeflateDecompressorGpu(acc);
            var failures = new List<string>();
            foreach (var (tiles, last) in new[] { (32767, 0), (32768, 1), (32768, 65535), (32768, 65536), (32768, 0), (32769, 0), (49152, 5), (65535, 0) })
            {
                // codec 4 and its complement, the number of tiles, 64 KB each (1) and the last one's bytes; a table of empty tiles
                var file = new byte[8 + 4 * tiles];
                (file[0], file[1]) = (4, 0xFB);
                BinaryPrimitives.WriteUInt16LittleEndian(file.AsSpan(2), (ushort)tiles);
                BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(4), 1 | last << 2);
                long size = tiles * 65536L - (last == 0 ? 0 : 65536 - last);
                using var on = DeviceVerify.Upload(acc, file);
                try
                {
                    int says = await decoder.GetDecompressedLengthAsync(on.View, file.Length);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: GDeflate, {file.Length} bytes that stand for {size}: length {says}");
                    if (says != size) failures.Add($"{tiles} tiles: length {says}, is {size}");
                    if (size > int.MaxValue) await decoder.DecompressAsync(file);
                }
                catch (GDeflateDecompressorGpu.GDeflateFormatException) when (size > int.MaxValue) { }
                catch (Exception e) { failures.Add($"{tiles} tiles: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>MP4 boxes whose 64-bit sizes lead back to where the reader has been: without a check that cannot overflow it goes round for ever and collects them.</summary>
    [TestMethod(Category = "CpuOnly", Timeout = 60000)]
    public async Task StrangeFiles_Mp4BoxesThatLeadBack()
    {
        CpuOnlyTest();
        await Task.Yield();
        // from 0 a box of 24 bytes to 24; from there one of 2^63 - 16 to 8, as 64-bit numbers go; from there one of 2^63 - 8 to 0
        static byte[] Large(long size) => BigEndian(4, 1).Concat("free"u8.ToArray()).Concat(BigEndian(8, size)).ToArray();
        byte[] circle = BigEndian(4, 24).Concat("free"u8.ToArray()).Concat(Large(long.MaxValue - 7)).Concat(Large(long.MaxValue - 15)).ToArray();
        Equal(40, circle.Length, "bytes");
        // (a reader that looks at the first box first)
        byte[] film = circle.ToArray();
        "ftyp"u8.CopyTo(film.AsSpan(4));
        var failures = new List<string>();
        foreach (var (name, file) in new[] { ("a circle", circle), ("a box of 2^63 - 1 bytes", Large(long.MaxValue)), ("one behind another box", AvifBox("free").Concat(Large(long.MaxValue - 3)).ToArray()) })
            foreach (var (how, read) in new (string, Action<byte[]>)[] { ("Av1Packets", f => Av1Packets.ReadFile(f == circle ? film : f).Count()), ("Mp4Demuxer", f => Mp4Demuxer.Read(f)), ("Mp4BoxReader", f => Mp4BoxReader.ReadAll(f)) })
                try
                {
                    read(file);
                    failures.Add($"{name}, {how}: is read");
                }
                catch (InvalidDataException) { }
                catch (Exception e) { failures.Add($"{name}, {how}: {e.GetType().Name}"); }
        NoFailures(failures);
    }

    /// <summary>MP4 boxes in boxes in boxes, 8 bytes each: refused at some depth, before the stack is used up (which would end the program).</summary>
    [TestMethod(Category = "CpuOnly", Timeout = 60000)]
    public async Task StrangeFiles_Mp4BoxesInBoxes()
    {
        CpuOnlyTest();
        await Task.Yield();
        const int depth = 200000;
        var file = new byte[8 * depth];
        for (int k = 0; k < depth; k++)
        {
            BinaryPrimitives.WriteInt32BigEndian(file.AsSpan(8 * k), 8 * (depth - k));
            "moov"u8.CopyTo(file.AsSpan(8 * k + 4));
        }
        await ThrowsAsync<InvalidDataException>(() => { Mp4BoxReader.ReadAll(file); return Task.CompletedTask; }, "200000 boxes in each other");
        // as deep as real files are, and more
        Equal(1, Mp4BoxReader.ReadAll(AvifBox("moov", AvifBox("trak", AvifBox("mdia", AvifBox("minf", AvifBox("stbl", AvifBox("sinf", AvifBox("schi", AvifBox("meta", AvifBox("udta")))))))))).Count, "nine boxes in each other");
    }

    /// <summary>
    /// WebM elements that claim a gigabyte in files of about 100 bytes: every element that is read whole, in clusters and segments of known and of unknown size. Each is an
    /// <see cref="InvalidDataException"/>, and no memory is taken for what is not there; with their true sizes the same files are read.
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 60000)]
    public async Task StrangeFiles_MatroskaElementsThatClaimMore()
    {
        CpuOnlyTest();
        await Task.Yield();
        const long claim = 1_000_000_000, unknown = 0xFFFFFFFFFFFFFF;
        static byte[] Element(string id, long size, params byte[][] content) => Convert.FromHexString(id).Append((byte)1).Concat(BigEndian(7, size)).Concat(content.SelectMany(c => c)).ToArray();
        static byte[] Whole(string id, params byte[][] content) => Element(id, content.Sum(c => c.Length), content);
        byte[] webm = "webm"u8.ToArray(), name = "V_VP8"u8.ToArray(), one = { 1 }, setup = new byte[4], block = { 0x81, 0, 0, 0x80, 1, 2, 3 };
        byte[] number = Whole("D7", one), type = Whole("83", one), codec = Whole("86", name);
        string Tracks(MatroskaContainer m) => string.Join(";", m.Tracks.Select(t => $"{t.TrackNumber} {t.CodecId} {t.CodecPrivate?.Length ?? -1}"));
        string Frames(MatroskaContainer m) => string.Join(";", m.Frames.Select(f => $"{f.Data.Length} {f.BlockAdditional?.Length ?? -1}"));
        var failures = new List<string>();
        int read = 0;
        foreach (bool open in new[] { false, true })
            foreach (long wrong in new[] { 0, claim, 1 })
            {
                // (0: the true size; 1: one byte more than the file has left, as the element is its last)
                byte[] Claims(string id, byte[] content) => wrong == 0 ? Whole(id, content) : Element(id, wrong == 1 ? content.Length + 1 : wrong, content);
                byte[] Around(string id, params byte[][] content) => open ? Element(id, unknown, content) : Whole(id, content);
                byte[] File(params byte[][] content) => Whole("1A45DFA3", Whole("4282", webm)).Concat(Around("18538067", content)).ToArray();
                byte[] Track(params byte[][] entry) => File(Whole("1654AE6B", Whole("AE", entry)));
                foreach (var (what, file, read1, want) in new (string, byte[], Func<MatroskaContainer, string>, string)[]
                {
                    ("the document type", Whole("1A45DFA3", Claims("4282", webm)), m => m.DocType ?? "", "webm"),
                    ("a codec's name", Track(number, type, Claims("86", name)), Tracks, "1 V_VP8 -1"),
                    ("a codec's set-up data", Track(number, type, codec, Claims("63A2", setup)), Tracks, "1 V_VP8 4"),
                    ("a track's number", Track(type, codec, Claims("D7", one)), Tracks, "1 V_VP8 -1"),
                    ("a simple block", File(Around("1F43B675", Whole("E7", new byte[1]), Claims("A3", block))), Frames, "3 -1"),
                    ("a block in a group", File(Around("1F43B675", Whole("E7", new byte[1]), Whole("A0", Claims("A1", block)))), Frames, "3 -1"),
                    ("what a block has besides", File(Around("1F43B675", Whole("E7", new byte[1]), Whole("A0", Whole("A1", block), Whole("75A1", Whole("A6", Claims("A5", setup)))))), Frames, "3 4"),
                })
                {
                    string how = $"{what}, {(open ? "unknown" : "known")} sizes around it, {(wrong == 0 ? "its true size" : wrong == 1 ? "a byte too many" : "1 GB")}";
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    try
                    {
                        string got = read1(new MatroskaContainer(new MemoryStream(file, writable: false)));
                        if (wrong != 0) failures.Add($"{how}: is read as \"{got}\"");
                        else if (got != want) failures.Add($"{how}: \"{got}\", not \"{want}\"");
                        read++;
                    }
                    catch (InvalidDataException) when (wrong != 0) { }
                    catch (Exception e) { failures.Add($"{how}: {Cause(e)}"); }
                    long more = GC.GetAllocatedBytesForCurrentThread() - before >> 20;
                    if (more > 20) failures.Add($"{how}: {more} MB");
                }
            }
        Console.WriteLine($"[report] WebM elements that claim more: {read} files read, {failures.Count} failures");
        NoFailures(failures);
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Files that say what is not so: they must be read as far as they make sense, or be refused, never make a decoder read outside of them.

using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.Codecs.Compression;
using SpawnDev.Codecs.Compression.GDeflate;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.Psd;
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

    private static byte[] StrangeZlib(int zeros)
    {
        using var stream = new MemoryStream();
        using (var z = new ZLibStream(stream, CompressionLevel.SmallestSize, true)) z.Write(new byte[zeros]);
        return stream.ToArray();
    }

    /// <summary>A picture of zeros: 8-bit grey.</summary>
    private static byte[] StrangePng(int width, int height, byte[] zlib) => new byte[] { 0x89, 0x50, 0x4E, 0x47, 13, 10, 26, 10 }
        .Concat(StrangePngChunk("IHDR", BigEndian(4, width).Concat(BigEndian(4, height)).Concat(new byte[] { 8, 0, 0, 0, 0 }).ToArray())).Concat(StrangePngChunk("IDAT", zlib))
        .Concat(StrangePngChunk("IEND", Array.Empty<byte>())).ToArray();

    /// <summary>A grey PSD whose merged picture is a zlib stream.</summary>
    private static byte[] StrangePsd(int width, int height, byte[] zlib) => "8BPS"u8.ToArray().Concat(BigEndian(2, 1)).Concat(new byte[6]).Concat(BigEndian(2, 1)).Concat(BigEndian(4, height)).Concat(BigEndian(4, width))
        .Concat(BigEndian(2, 8)).Concat(BigEndian(2, 1)).Concat(new byte[12]).Concat(BigEndian(2, 2)).Concat(zlib).ToArray();

    /// <summary>A FLAC file without a frame that says how long it is: 16 bits, one channel.</summary>
    private static byte[] StrangeFlac(long samples) => "fLaC"u8.ToArray().Concat(new byte[] { 0x80, 0, 0, 34 }).Concat(BigEndian(2, 4096)).Concat(BigEndian(2, 4096)).Concat(new byte[6])
        .Concat(BigEndian(8, 48000L << 44 | 15L << 36 | samples)).Concat(new byte[16]).ToArray();

    /// <summary>
    /// Headers that claim more than the data behind them can hold: refused as damaged before memory is taken. For each format one file just inside of what is possible, which is read, and one just
    /// outside. The claims are some hundred megabytes; what the process has more at the end shows whether somebody took them.
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task StrangeFiles_ClaimsTheDataCannotHold()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var png = new PngDecoderGpu(acc);
            using var psd = new PsdDecoderGpu(acc);
            using var webp = new WebPDecoderGpu(acc);
            using var flac = new FlacDecoderGpu(acc);
            using var pack = new WeightPackGpu(acc);
            var failures = new List<string>();
            long Memory()
            {
                if (OperatingSystem.IsBrowser()) return 0;
                using var process = System.Diagnostics.Process.GetCurrentProcess();
                return process.PrivateMemorySize64;
            }
            async Task Read(string what, Func<Task> read)
            {
                try { await read(); }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            async Task Refused<T>(string what, Func<Task> read) where T : Exception
            {
                long before = Memory();
                var clock = System.Diagnostics.Stopwatch.StartNew();
                try
                {
                    await read();
                    failures.Add($"{what}: is read");
                }
                catch (T) { }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
                long more = Memory() - before >> 20;
                if (more > 100) failures.Add($"{what}: {more} MB were taken");
                Console.WriteLine($"[report] {acc.AcceleratorType}: {what}: {more} MB, {clock.ElapsedMilliseconds} ms");
            }

            // DEFLATE gives 1032 bytes for one at most, and zeros come close to it
            const int side = 256;
            byte[] zeros = StrangeZlib(side * (side + 1));
            int rows = 1032 * zeros.Length / (side + 1);
            await Read("PNG", async () => Equal(side * side * 4, (await png.DecodeAsync(StrangePng(side, side, zeros))).Pixels.Length, "bytes"));
            await Refused<ImageDecodeException>("PNG, a row too many", () => png.DecodeAsync(StrangePng(side, rows + 1, zeros)));
            await Refused<ImageDecodeException>("PNG of 400 megapixels", () => png.DecodeAsync(StrangePng(20000, 20000, zeros)));
            await Refused<ImageDecodeException>("the frame of a PNG of 400 megapixels", () => png.DecodeFrameAsync(StrangePng(20000, 20000, zeros), 0));
            byte[] square = StrangeZlib(side * side);
            await Read("PSD", async () => Equal(side * side * 4, (await psd.DecodeAsync(StrangePsd(side, side, square))).Pixels.Length, "bytes"));
            await Refused<ImageDecodeException>("the facts of a lossy WebP of 268 megapixels", () => webp.ReadInfoAsync(Vp8(16383, 16383, 90)));
            await Refused<ImageDecodeException>("PSD, a row too many", () => psd.DecodeAsync(StrangePsd(side, 1032 * square.Length / side + 1, square)));
            await Refused<ImageDecodeException>("PSD of 400 megapixels", () => psd.DecodeAsync(StrangePsd(20000, 20000, square)));

            // a VP8 key frame's header (its first partition says 20 bytes) and nothing behind it: 16 macroblocks fit, 16383 x 16383 pixels do not
            byte[] Vp8(int width, int height, int bytes)
            {
                byte[] frame = new byte[] { 0x10 | 20 << 5 & 0xE0, 20 >> 3, 0, 0x9D, 1, 0x2A, (byte)width, (byte)(width >> 8), (byte)height, (byte)(height >> 8) }.Concat(new byte[bytes]).ToArray(), size = new byte[8];
                BinaryPrimitives.WriteInt32LittleEndian(size, frame.Length + 12);
                BinaryPrimitives.WriteInt32LittleEndian(size.AsSpan(4), frame.Length);
                return "RIFF"u8.ToArray().Concat(size[..4]).Concat("WEBPVP8 "u8.ToArray()).Concat(size[4..]).Concat(frame).ToArray();
            }
            await Refused<ImageDecodeException>("lossy WebP of 268 megapixels", () => webp.DecodeAsync(Vp8(16383, 16383, 90)));
            await Read("lossy WebP of 64x64", () => webp.DecodeAsync(Vp8(64, 64, 90)));

            // without a frame, or cut off within the first: silence for the 65535 samples that one can have
            await Read("FLAC", async () => Equal(65535L, (await flac.DecodeAsync(StrangeFlac(65535))).TotalSamplesPerChannel, "samples"));
            await Refused<InvalidDataException>("FLAC, one sample too many", () => flac.DecodeAsync(StrangeFlac(65536)));
            await Refused<InvalidDataException>("FLAC of 100 million samples", () => flac.DecodeAsync(StrangeFlac(100_000_000)));

            // the table has 4 bytes a chunk; the chunks themselves are not there
            byte[] whole = await pack.PackAsync(new byte[300000], 1), head = whole[..WeightPackGpu.HeaderBytes];
            await Read("WeightPack", async () => Equal(300000, (await pack.UnpackAsync(whole)).Length, "bytes"));
            BinaryPrimitives.WriteInt64LittleEndian(head.AsSpan(8), 400_000_000);
            BinaryPrimitives.WriteInt32LittleEndian(head.AsSpan(20), (int)((400_000_000L + BinaryPrimitives.ReadInt32LittleEndian(head.AsSpan(16)) - 1) / BinaryPrimitives.ReadInt32LittleEndian(head.AsSpan(16))));
            await Refused<InvalidDataException>("WeightPack of 400 MB in its header", () => pack.UnpackAsync(head));

            // Vorbis: a codebook of n entries of 5 bits (ordered 0, sparse 0), then lookup type 0
            static VorbisCodebook Codebook(int dimensions, int entries, int bytes)
            {
                var data = new byte[bytes];
                "BCV"u8.CopyTo(data);
                (data[3], data[4], data[5], data[6], data[7]) = ((byte)dimensions, (byte)(dimensions >> 8), (byte)entries, (byte)(entries >> 8), (byte)(entries >> 16));
                var reader = new VorbisBitReader(data);
                return VorbisCodebookParser.Parse(ref reader);
            }
            // 64 bits of header, 2 flags, 5 a entry, 4 for the lookup
            await Read("Vorbis codebook", () => { Equal(1000, Codebook(1, 1000, (64 + 2 + 5000 + 4 + 7) / 8).Lengths.Length, "entries"); return Task.CompletedTask; });
            await Refused<InvalidDataException>("Vorbis codebook, 2 bytes short", () => { Codebook(1, 1000, (64 + 2 + 5000 + 4 + 7) / 8 - 2); return Task.CompletedTask; });
            await Refused<InvalidDataException>("Vorbis codebook of 16 million entries", () => { Codebook(1, 0xFFFFFF, 64); return Task.CompletedTask; });
            await Refused<InvalidDataException>("Vorbis codebook of 4 million entries", () => { Codebook(1, 0x3FFFFF, 64); return Task.CompletedTask; });
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

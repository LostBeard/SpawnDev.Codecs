// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Files that say what is not so: they must be read as far as they make sense, or be refused, never make a decoder read outside of them.

using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.Codecs.Compression;
using SpawnDev.Codecs.Compression.GDeflate;
using SpawnDev.Codecs.Compression.Lz4;
using SpawnDev.Codecs.Compression.Snappy;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.Psd;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Video;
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

    /// <summary>A FLAC file with one frame, 4096 samples of silence, that says how long it is: 16 bits, one channel.</summary>
    private static byte[] StrangeFlac(long samples)
    {
        byte[] frame = { 0xFF, 0xF8, 0xC0, 0x08, 0, 0, 0, 0, 0, 0, 0 };   // sync code, 4096 samples, one channel of 16 bits, frame 0, CRC-8, "constant", 0, CRC-16
        SetFlacChecksums(frame, 0, 5, frame.Length);
        return "fLaC"u8.ToArray().Concat(new byte[] { 0x80, 0, 0, 34 }).Concat(BigEndian(2, 4096)).Concat(BigEndian(2, 4096)).Concat(new byte[6])
            .Concat(BigEndian(8, 48000L << 44 | 15L << 36 | samples)).Concat(new byte[16]).Concat(frame).ToArray();
    }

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
            using var jpeg = new JpegDecoderGpu(acc);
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

            // 400 bytes of codes of one bit, two for each block of a sequential picture (its DC code and the end of block), one for each block of a progressive one's DC scan
            await Read("JPEG", async () => Equal(320 * 320 * 4, (await jpeg.DecodeAsync(StrangeJpeg(320, 320))).Pixels.Length, "bytes"));
            await Refused<ImageDecodeException>("JPEG, a row of blocks too many", () => jpeg.DecodeAsync(StrangeJpeg(320, 328)));
            await Refused<ImageDecodeException>("JPEG of 268 megapixels", () => jpeg.DecodeAsync(StrangeJpeg(16384, 16384)));
            await Read("progressive JPEG", async () => Equal(640 * 320 * 4, (await jpeg.DecodeAsync(StrangeJpeg(640, 320, progressive: true))).Pixels.Length, "bytes"));
            await Refused<ImageDecodeException>("progressive JPEG, a row of blocks too many", () => jpeg.DecodeAsync(StrangeJpeg(640, 328, progressive: true)));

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

            // one frame of the shortest kind, and silence for the 65535 samples that one more can have; without a whole frame there is nothing to fill up
            await Read("FLAC", async () => Equal(2 * 65535L, (await flac.DecodeAsync(StrangeFlac(2 * 65535))).TotalSamplesPerChannel, "samples"));
            await Refused<InvalidDataException>("FLAC, one sample too many", () => flac.DecodeAsync(StrangeFlac(2 * 65535 + 1)));
            await Refused<InvalidDataException>("FLAC, cut off within its first frame", () => flac.DecodeAsync(StrangeFlac(4096)[..^1]));
            await Refused<InvalidDataException>("FLAC without a frame", () => flac.DecodeAsync(StrangeFlac(4096)[..42]));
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

    /// <summary>An 8-bit BMP that says its picture is run-length coded, and ends it at once: any size in 66 bytes, black.</summary>
    private static byte[] StrangeBmp(int width, int height)
    {
        var file = new byte[66];
        void Write(int at, int value) => BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(at), value);
        "BM"u8.CopyTo(file);
        Write(2, 66);
        Write(10, 58);   // the pixels, behind the headers and one colour
        Write(14, 40);
        Write(18, width);
        Write(22, height);
        Write(26, 1 | 8 << 16);   // one plane, 8 bits
        Write(30, 1);             // RLE8
        Write(34, 8);
        Write(46, 1);
        file[59] = 1;             // 0, 1: the end
        return file;
    }

    /// <summary>A GIF of any size with a frame of one pixel.</summary>
    private static byte[] StrangeGif(int width, int height) => "GIF89a"u8.ToArray()
        .Concat(new byte[] { (byte)width, (byte)(width >> 8), (byte)height, (byte)(height >> 8), 0x80, 0, 0, 0, 0, 0, 255, 255, 255, 0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 1, 0, 0x3B }).ToArray();

    /// <summary>A grey JPEG whose tables have one code each, and zeros as data: a sequential scan, or the DC scan of a progressive picture.</summary>
    private static byte[] StrangeJpeg(int width, int height, bool progressive = false)
    {
        static byte[] Segment(byte marker, params byte[][] content) => new byte[] { 0xFF, marker }.Concat(BigEndian(2, 2 + content.Sum(c => c.Length))).Concat(content.SelectMany(c => c)).ToArray();
        byte[] codes = new byte[] { 1 }.Concat(new byte[15]).Append((byte)0).ToArray();
        return new byte[] { 0xFF, 0xD8 }.Concat(Segment(0xDB, new byte[1], Enumerable.Repeat((byte)1, 64).ToArray())).Concat(Segment(progressive ? (byte)0xC2 : (byte)0xC0, new byte[] { 8 }, BigEndian(2, height), BigEndian(2, width), new byte[] { 1, 1, 0x11, 0 }))
            .Concat(Segment(0xC4, new byte[1], codes)).Concat(Segment(0xC4, new byte[] { 0x10 }, codes)).Concat(Segment(0xDA, new byte[] { 1, 1, 0, 0, progressive ? (byte)0 : (byte)63, 0 })).Concat(new byte[400]).Concat(new byte[] { 0xFF, 0xD9 }).ToArray();
    }

    /// <summary>
    /// <see cref="DecodeLimits.MaxPixels"/> in each picture decoder and in the one for all formats: a picture of exactly that many pixels is decoded, by every way there is, one pixel less allowed and it
    /// is refused with a message that says what to change, while its facts stay readable. The default lets 16384 x 16384 pass and nothing above.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task DecodeLimits_Pictures()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var any = new ImageDecoderGpu(acc);
            var failures = new List<string>();
            var fixtures = AvifFixtures().ToDictionary(x => x.Name);
            byte[] webp = "RIFF"u8.ToArray().Concat(new byte[] { 20, 0, 0, 0 }).Concat("WEBPVP8L"u8.ToArray()).Concat(new byte[] { 8, 0, 0, 0, 0x2F, 63, 47 << 6 & 0xFF, 47 >> 2, 0, 0x88, 0x88, 8 }).ToArray();
            Task Nothing(ImageFrameInfo frame, DecodedImage image) => Task.CompletedTask;
            // each format: a file of 64 x 48 pixels, its decoder's own calls
            var files = new (string Name, byte[] File, Action<DecodeLimits> Set, Func<byte[], Task>[] Calls)[]
            {
                ("PNG", StrangePng(64, 48, StrangeZlib(65 * 48)), l => any.Png.Limits = l, new Func<byte[], Task>[] { f => any.Png.DecodeAsync(f), f => any.Png.DecodeFrameAsync(f, 0), f => any.Png.DecodeFramesAsync(f, Nothing) }),
                ("GIF", StrangeGif(64, 48), l => any.Gif.Limits = l, new Func<byte[], Task>[] { f => any.Gif.DecodeAsync(f), f => any.Gif.DecodeFrameAsync(f, 0), f => any.Gif.DecodeFramesAsync(f, Nothing) }),
                ("BMP", StrangeBmp(64, 48), l => any.Bmp.Limits = l, new Func<byte[], Task>[] { f => any.Bmp.DecodeAsync(f) }),
                ("JPEG", StrangeJpeg(64, 48), l => any.Jpeg.Limits = l, new Func<byte[], Task>[] { f => any.Jpeg.DecodeAsync(f) }),
                ("WebP", webp, l => any.WebP.Limits = l, new Func<byte[], Task>[] { f => any.WebP.DecodeAsync(f), f => any.WebP.DecodeFrameAsync(f, 0), f => any.WebP.DecodeFramesAsync(f, Nothing, null, PixelFormat.Rgba16) }),
                ("PSD", StrangePsd(64, 48, StrangeZlib(64 * 48)), l => any.Psd.Limits = l, new Func<byte[], Task>[] { f => any.Psd.DecodeAsync(f), f => any.Psd.DecodeChannelAsync(f, -1, 0) }),
                ("AVIF", fixtures["libavif_420_full"].File, l => any.Avif.Limits = l, new Func<byte[], Task>[] { f => any.Avif.DecodeAsync(f), f => any.Avif.DecodeFramesAsync(f, Nothing) }),
            };
            async Task Refused(string what, Func<Task> call)
            {
                try
                {
                    await call();
                    failures.Add($"{what}: is decoded");
                }
                catch (DecodeLimitException e)
                {
                    if (!e.Message.Contains("DecodeLimits.MaxPixels") || !e.Message.Contains("64 x 48")) failures.Add($"{what}: the message is \"{e.Message}\"");
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            async Task Decoded(string what, Func<Task> call)
            {
                try { await call(); }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            DecodeLimits enough = DecodeLimits.Default with { MaxPixels = 64 * 48 }, less = enough with { MaxPixels = 64 * 48 - 1 };
            foreach (var (name, file, set, calls) in files)
            {
                foreach (var (limit, allowed) in new[] { (enough, true), (less, false), (DecodeLimits.None, true) })
                {
                    set(limit);
                    for (int k = 0; k < calls.Length; k++)
                        if (allowed) await Decoded($"{name}, call {k}, {limit.MaxPixels} pixels", () => calls[k](file));
                        else await Refused($"{name}, call {k}", () => calls[k](file));
                }
                // for all formats at once
                any.Limits = less;
                await Refused($"{name} through ImageDecoderGpu", () => any.DecodeAsync(file));
                await Decoded($"{name}: the facts", async () => Equal((64, 48), ((await any.ReadInfoAsync(file)) is var info ? (info.Width, info.Height) : default), "size"));
                any.Limits = enough;
                await Decoded($"{name} through ImageDecoderGpu", () => any.DecodeAsync(file));
                any.Limits = DecodeLimits.Default;
            }
            // set before the decoders are there
            using (var fresh = new ImageDecoderGpu(acc) { Limits = less })
                foreach (var (name, file, _, _) in files) await Refused($"{name} through a new ImageDecoderGpu", () => fresh.DecodeAsync(file));

            // the default; none of these takes memory
            DecodeLimits.Default.CheckPixels("a picture", 16384, 16384);
            foreach (var (width, height) in new[] { (16385, 16384), (268435457, 1), (int.MaxValue, int.MaxValue) })
                await ThrowsAsync<DecodeLimitException>(() => { DecodeLimits.Default.CheckPixels("a picture", width, height); return Task.CompletedTask; }, $"{width} x {height}");
            DecodeLimits.None.CheckPixels("a picture", int.MaxValue, int.MaxValue);
            await ThrowsAsync<DecodeLimitException>(() => any.Bmp.DecodeAsync(StrangeBmp(16385, 16384)), "BMP above the default");
            await ThrowsAsync<DecodeLimitException>(() => any.Gif.DecodeAsync(StrangeGif(16385, 16384)), "GIF above the default");
            await ThrowsAsync<ArgumentNullException>(() => { any.Limits = null!; return Task.CompletedTask; }, "no limits at all are DecodeLimits.None");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary><see cref="DecodeLimits.MaxOutputBytes"/>: archives, sound and films. A call that gives exactly that much is served, one byte less allowed and it is refused.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task DecodeLimits_ArchivesSoundAndFilms()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            async Task Check(string what, long bytes, Func<DecodeLimits, Task> call)
            {
                foreach (var (limits, allowed) in new[] { (DecodeLimits.Default, true), (new DecodeLimits { MaxOutputBytes = bytes }, true), (new DecodeLimits { MaxOutputBytes = bytes - 1 }, false), (DecodeLimits.None, true) })
                    try
                    {
                        await call(limits);
                        if (!allowed) failures.Add($"{what}: {bytes - 1} bytes are allowed and more are given");
                    }
                    catch (DecodeLimitException e) when (!allowed)
                    {
                        if (!e.Message.Contains("DecodeLimits.MaxOutputBytes") || !e.Message.Contains($"{bytes - 1}")) failures.Add($"{what}: the message is \"{e.Message}\"");
                    }
                    catch (Exception e) { failures.Add($"{what}, {limits.MaxOutputBytes} bytes allowed: {Cause(e)}"); }
            }
            byte[] data = new byte[100000];
            new Random(9).NextBytes(data.AsSpan(0, 5000));
            using (var c = new Lz4FrameCompressorGpu(acc))
            using (var d = new Lz4FrameDecompressorGpu(acc))
            {
                byte[] packed = await c.CompressAsync(data);
                await Check("LZ4", data.Length, async l => { d.Limits = l; EqualBytes(data, await d.DecompressAsync(packed), "LZ4"); });
            }
            using (var c = new SnappyCompressorGpu(acc))
            using (var d = new SnappyDecompressorGpu(acc))
                foreach (var format in new[] { SnappyFormat.Raw, SnappyFormat.Framed })
                {
                    byte[] packed = await c.CompressAsync(data, format);
                    await Check($"Snappy {format}", data.Length, async l => { d.Limits = l; EqualBytes(data, await d.DecompressAsync(packed, format), "Snappy"); });
                }
            using (var c = new GDeflateCompressorGpu(acc))
            using (var d = new GDeflateDecompressorGpu(acc))
            {
                byte[] packed = await c.CompressAsync(data);
                await Check("GDeflate", data.Length, async l => { d.Limits = l; EqualBytes(data, await d.DecompressAsync(packed), "GDeflate"); });
            }
            using (var p = new WeightPackGpu(acc))
            {
                byte[] packed = await p.PackAsync(data, 4);
                await Check("WeightPack", data.Length, async l => { p.Limits = l; EqualBytes(data, await p.UnpackAsync(packed), "WeightPack"); });
            }
            using (var d = new DeflateDecoderGpu(acc))
                await ThrowsAsync<DecodeLimitException>(() => d.DecodeAsync(StrangeZlib(5000), new DeflateDecodeOptions { MaxOutputBytes = 4999 }), "DeflateDecodeOptions.MaxOutputBytes");

            // sound: a FLAC frame and silence after it, and a WAV file through the loader
            using (var d = new FlacDecoderGpu(acc))
                await Check("FLAC", 4 * 60000, async l => { d.Limits = l; await d.DecodeAsync(StrangeFlac(60000)); });
            byte[] wav = "RIFF"u8.ToArray().Concat(new byte[4]).Concat("WAVEfmt "u8.ToArray()).Concat(new byte[] { 16, 0, 0, 0, 1, 0, 1, 0, 0x80, 0xBB, 0, 0, 0, 0x77, 1, 0, 2, 0, 16, 0 }).Concat("data"u8.ToArray()).Concat(new byte[] { 0x20, 0x4E, 0, 0 }).Concat(new byte[20000]).ToArray();
            using (var d = new AudioLoaderGpu(acc))
                await Check("WAV", 4 * 10000, async l => { d.Limits = l; await d.LoadAsync(wav); });

            // a film: 16 frames of 512 x 384 are 12 bytes a pixel, all together; and one of its frames has 196608 pixels
            byte[] film = ReadEmbedded(Av1VectorPrefix + "svt.cartoon_512x384_16f_crf24.mp4");
            using (var d = new VideoLoaderGpu(acc))
            {
                await Check("a film", 16L * 512 * 384 * 12, async l => { d.Limits = l; Equal(16, (await d.LoadAsync(film)).Frames.Count, "frames"); });
                d.Limits = new DecodeLimits { MaxPixels = 512 * 384 };
                Equal(16, (await d.LoadAsync(film)).Frames.Count, "frames");
                d.Limits = new DecodeLimits { MaxPixels = 512 * 384 - 1 };
                await ThrowsAsync<DecodeLimitException>(() => d.LoadAsync(film), "a frame above MaxPixels");
            }
            // the numbers of the default
            DecodeLimits.Default.CheckOutput("an archive", int.MaxValue);
            await ThrowsAsync<DecodeLimitException>(() => { DecodeLimits.Default.CheckOutput("an archive", int.MaxValue + 1L); return Task.CompletedTask; }, "2 GB");
            DecodeLimits.None.CheckOutput("an archive", long.MaxValue);
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// WebM elements that claim a gigabyte in files of about 100 bytes: every element that is read whole, in clusters and segments of known and of unknown size. Each is an
    /// <see cref="InvalidDataException"/>, or where nothing around a block has an end a film that is cut off, and no memory is taken for what is not there; with their true sizes the same files are read.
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
        int read = 0, cut = 0;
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
                    ("the document type, with a film behind it", Whole("1A45DFA3", Claims("4282", webm)).Concat(Around("18538067", Whole("1654AE6B", Whole("AE", number, type, codec)))).ToArray(), m => $"{m.DocType} {Tracks(m)}", "webm 1 V_VP8 -1"),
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
                        var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
                        string got = read1(mkv);
                        // a block behind the end of the file, and nothing around it says where that should be: a film that is cut off
                        if (wrong != 0 && open && what == "a simple block" && got == "" && mkv.IsCutOff) { cut++; continue; }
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
        Console.WriteLine($"[report] WebM elements that claim more: {read} files read, {cut} that are cut off, {failures.Count} failures");
        if (cut != 2) failures.Add($"{cut} files are said to be cut off, not the two whose block has nothing around it that ends");
        NoFailures(failures);
    }

    /// <summary>
    /// AVIF files whose item lies at places near 2^63, or is as long, in every way an iloc box can say it: refused, and the ends of the layers stay in order. The same file with the
    /// true places is read, in the file, in the idat box and in two pieces.
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 120000)]
    public async Task StrangeFiles_AvifPlacesNearTheLargestNumber()
    {
        CpuOnlyTest();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            var source = AvifFile.Read(AvifFixtures().Single(x => x.Name == "aom_yuv444p12").File);
            byte[] picture = source.Data(source.Primary!), config = AvifBox("av1C", source.Primary!.Property("av1C")!);
            // iloc with 8 bytes for each number; the places are given by where the picture is
            byte[] FileWith(bool layers, int construction, Func<long, (long Base, (long Offset, long Length)[] Extents)> places)
            {
                var properties = new List<byte[]> { AvifSize(64, 48), config };
                if (layers) properties.Add(AvifBox("a1lx", new byte[] { 0 }, BigEndian(2, 20), BigEndian(2, 30), BigEndian(2, 0)));
                byte[] Meta(long start)
                {
                    var (from, extents) = places(start);
                    byte[] iloc = AvifFullBox("iloc", 1, new byte[] { 0x88, 0x80 }, BigEndian(2, 1), BigEndian(2, 1), BigEndian(2, construction), BigEndian(2, 0), BigEndian(8, from), BigEndian(2, extents.Length),
                        extents.SelectMany(e => BigEndian(8, e.Offset).Concat(BigEndian(8, e.Length))).ToArray());
                    byte[] ipma = AvifFullBox("ipma", 0, BigEndian(4, 1), BigEndian(2, 1), new[] { (byte)properties.Count }, Enumerable.Range(1, properties.Count).Select(k => (byte)(k == 2 ? k | 128 : k)).ToArray());
                    return AvifFullBox("meta", 0, AvifFullBox("hdlr", 0, BigEndian(4, 0), "pict"u8.ToArray(), new byte[13]), AvifFullBox("pitm", 0, BigEndian(2, 1)), iloc,
                        AvifFullBox("iinf", 0, BigEndian(2, 1), AvifFullBox("infe", 2, BigEndian(2, 1), BigEndian(2, 0), "av01"u8.ToArray(), new byte[1])),
                        AvifBox("iprp", AvifBox("ipco", properties.ToArray()), ipma), construction == 1 ? AvifBox("idat", picture) : Array.Empty<byte>());
                }
                byte[] ftyp = AvifBox("ftyp", "avif"u8.ToArray(), BigEndian(4, 0), "avifmif1miaf"u8.ToArray());
                long at = construction == 1 ? 0 : ftyp.Length + Meta(0).Length + 8;
                return ftyp.Concat(Meta(at)).Concat(construction == 1 ? Array.Empty<byte>() : AvifBox("mdat", picture)).ToArray();
            }
            const long most = long.MaxValue;
            long n = picture.Length;
            byte[]? want = null;
            int refused = 0;
            foreach (bool layers in new[] { false, true })
                foreach (int construction in new[] { 0, 1 })
                    foreach (var (what, good, places) in new (string, bool, Func<long, (long, (long, long)[])>)[]
                    {
                        ("where it is", true, at => (0, new[] { (at, n) })),
                        ("where it is, from a base", true, at => (at, new[] { (0L, n) })),
                        ("in two pieces", true, at => (at, new[] { (0L, 40L), (40L, n - 40) })),
                        ("to the end", true, at => (0, new[] { (at, 0L) })),
                        ("at the largest number", false, at => (0, new[] { (most, n) })),
                        ("at the largest number, to the end", false, at => (0, new[] { (most, 0L) })),
                        ("8 bytes before it", false, at => (0, new[] { (most - 8, 16L) })),
                        ("half and half", false, at => (0, new[] { (1L << 62, 1L << 62) })),
                        ("a base at it", false, at => (most, new[] { (1L, n) })),
                        ("a base at it, nothing more", false, at => (most, new[] { (0L, n) })),
                        ("behind it", false, at => (0, new[] { (-1L, n) })),
                        ("as long", false, at => (0, new[] { (at, most) })),
                        ("longer", false, at => (0, new[] { (at, -1L) })),
                        ("as long together", false, at => (at, new[] { (0L, 40L), (40L, most) })),
                        ("the second piece far away", false, at => (0, new[] { (at, 40L), (most, n - 40) })),
                        ("4 GB away", false, at => (1L << 32, new[] { (at, n) })),
                    })
                    {
                        string how = $"{what}, {(construction == 1 ? "in the idat box" : "in the file")}{(layers ? ", with layers" : "")}";
                        byte[] file = FileWith(layers, construction, places);
                        try
                        {
                            AvifFileInfo? facts = null;
                            try { facts = await dec.ReadFileInfoAsync(file); }
                            catch (ImageDecodeException) when (!good) { }
                            if (facts?.LayerEnds is { } ends)
                            {
                                // (a layer ends where its bytes do: never before the one in front of it, never before the pictures begin)
                                if (!layers || ends.Count != 3 || ends[0] < file.Length - n - 8 || ends[1] < ends[0] || ends[2] < ends[1]) failures.Add($"{how}: the layers end at {string.Join(", ", ends)}");
                                else if (good && ends[2] != file.Length) failures.Add($"{how}: the last layer ends at {ends[2]}, the file at {file.Length}");
                            }
                            else if (good && layers) failures.Add($"{how}: no layers");   // (an item shorter than its first layer has none)
                            long before = GC.GetTotalAllocatedBytes();
                            if (good)
                            {
                                byte[] pixels = (await dec.DecodeAsync(file)).Pixels;
                                EqualBytes(want ??= pixels, pixels, "pixels");
                                continue;
                            }
                            await ThrowsAsync<ImageDecodeException>(() => dec.DecodeAsync(file), "pixels");
                            refused++;
                            if (GC.GetTotalAllocatedBytes() - before > 20 << 20) failures.Add($"{how}: takes {GC.GetTotalAllocatedBytes() - before >> 20} MB");
                        }
                        catch (Exception e) { failures.Add($"{how}: {Cause(e)}"); }
                    }
            Console.WriteLine($"[report] AVIF items near 2^63: {refused} files refused, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// MP4 files whose tables name the same bytes again and again, claim more samples than they have, or name places outside: refused, with little memory taken. Files that repeat a picture by
    /// naming it again are read, and so are plain and fragmented ones; a table that says more entries than its box has ends with the box.
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 120000)]
    public async Task StrangeFiles_Mp4EntriesThatNameTheSamePlace()
    {
        CpuOnlyTest();
        await Task.Yield();
        static byte[] Full(string type, long flags, params byte[][] content) => AvifBox(type, content.Prepend(BigEndian(4, flags)).ToArray());
        static byte[] Numbers(IEnumerable<long> numbers, int bytes = 4) => numbers.SelectMany(n => BigEndian(bytes, n)).ToArray();
        static byte[] Row(params long[] numbers) => Numbers(numbers);
        byte[] data = new byte[4000], entry = new byte[78];
        new Random(7).NextBytes(data);
        (entry[25], entry[27]) = (64, 48);
        byte[] ftyp = AvifBox("ftyp", "isom"u8.ToArray(), new byte[4], "isom"u8.ToArray());
        byte[] Track(int id, byte[]? edits, params byte[][] tables) => AvifBox("trak", Full("tkhd", 0, Row(0, 0, id), new byte[68]), edits ?? Array.Empty<byte>(), AvifBox("mdia", Full("mdhd", 0, Row(0, 0, 1000, 0, 0)),
            Full("hdlr", 0, new byte[4], "vide"u8.ToArray(), new byte[13]), AvifBox("minf", AvifBox("stbl", tables.Prepend(Full("stsd", 0, Row(1), AvifBox("av01", entry))).ToArray()))));
        byte[] Sizes(long all, params long[] sizes) => Full("stsz", 0, Row(all, sizes.Length), Numbers(sizes));
        byte[] Same(long all, long count) => Full("stsz", 0, Row(all, count));
        byte[] Chunks(params long[] entries) => Full("stsc", 0, Row(entries.Length / 3), Numbers(entries));
        byte[] Places(params long[] at) => Full("stco", 0, Row(at.Length), Numbers(at));
        byte[] Wide(params long[] at) => Full("co64", 0, Row(at.Length), Numbers(at, 8));
        // the boxes know where the data begins and how long the file is
        byte[] Film(Func<long, long, byte[][]> boxes)
        {
            byte[] Of(long at, long length) => boxes(at, length).Prepend(ftyp).Append(AvifBox("mdat", data)).SelectMany(b => b).ToArray();
            int whole = Of(0, 0).Length;
            return Of(whole - data.Length, whole);
        }
        byte[] Moov(params byte[][] tracks) => AvifBox("moov", tracks);
        byte[] Defaults(long size) => AvifBox("mvex", Full("trex", 0, Row(1, 1, 10, size, 0)));
        byte[] Empty() => Track(1, null, Sizes(0), Chunks(), Places());
        // base-data-offset is given: the places count from the start of the file
        byte[] Fragment(params byte[][] runs) => AvifBox("moof", AvifBox("traf", runs.Prepend(Full("tfhd", 1, Row(1), BigEndian(8, 0))).ToArray()));

        (int, int)[] three = { (0, 100), (100, 200), (300, 300) }, twice = Enumerable.Range(0, 2000).Select(k => (k % 2 * 1000, 1000)).ToArray(), bytes = Enumerable.Range(0, 4000).Select(k => (k, 1)).ToArray();
        var files = new (string What, (int At, int Size)[]? Samples, byte[] File)[]
        {
            ("three samples", three, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 100, 200, 300), Chunks(1, 3, 1), Places(at))) })),
            ("three samples, places of 64 bits", three, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 100, 200, 300), Chunks(1, 3, 1), Wide(at))) })),
            ("three samples in two fragments", three, Film((at, _) => new[] { Moov(Empty(), Defaults(0)), Fragment(Full("trun", 0x201, Row(2, at, 100, 200))), Fragment(Full("trun", 0x201, Row(1, at + 300, 300))) })),
            ("a sample for each byte", bytes, Film((at, _) => new[] { Moov(Track(1, null, Same(1, 4000), Chunks(1, 4000, 1), Places(at))) })),
            ("two pictures, 1000 times each", twice, Film((at, _) => new[] { Moov(Track(1, null, Same(1000, 2000), Chunks(1, 1, 1), Places(twice.Select(t => at + t.Item1).ToArray()))) })),
            ("two pictures, 1000 times each, in fragments", twice, Film((at, _) => new[] { Moov(Empty(), Defaults(1000)) }.Concat(Enumerable.Range(0, 1000).Select(_ => Fragment(Full("trun", 1, Row(2, at))))).ToArray())),
            ("an edit list that says more than it has", three, Film((at, _) => new[] { Moov(Track(1, AvifBox("edts", Full("elst", 0, Row(1 << 30, 600, 0, 0x10000))), Sizes(0, 100, 200, 300), Chunks(1, 3, 1), Places(at))) })),
            ("tables that say more than they have", three, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 100, 200, 300), Full("stsc", 0, Row(1 << 30, 1, 3, 1)), Full("stco", 0, Row(1 << 30, at)), Full("stss", 0, Row(1 << 30, 1)), Full("stts", 0, Row(1 << 30, 3, 10)))) })),

            ("samples that lie over each other", null, Film((at, _) => new[] { Moov(Track(1, null, Same(1000, 3000), Chunks(1, 1, 1), Places(Enumerable.Range(0, 3000).Select(k => at + k).ToArray()))) })),
            ("a fragment of 2 billion samples without a byte", null, Film((at, _) => new[] { Moov(Empty(), Defaults(0)), Fragment(Full("trun", 1, Row(int.MaxValue, at))) })),
            ("a fragment of 4 billion", null, Film((at, _) => new[] { Moov(Empty(), Defaults(0)), Fragment(Full("trun", 1, Row(uint.MaxValue, at))) })),
            ("300 fragments, each with a sample for every byte of the file", null, Film((at, length) => new[] { Moov(Empty(), Defaults(0)) }.Concat(Enumerable.Range(0, 300).Select(_ => Fragment(Full("trun", 1, Row(length, at))))).ToArray())),
            ("a fragment whose sizes are not there", null, Film((at, _) => new[] { Moov(Empty(), Defaults(0)), Fragment(Full("trun", 0x201, Row(3, at, 100, 200))) })),
            ("100 tracks, each with 4000 samples", null, Film((at, _) => new[] { Moov(Enumerable.Range(1, 100).Select(k => Track(k, null, Same(1, 4000), Chunks(1, 4000, 1), Places(at))).ToArray()) })),
            ("4 billion samples of a byte", null, Film((at, _) => new[] { Moov(Track(1, null, Same(1, uint.MaxValue), Chunks(1, uint.MaxValue, 1), Places(at))) })),
            ("more sizes than the box has", null, Film((at, _) => new[] { Moov(Track(1, null, Full("stsz", 0, Row(0, 1000, 100, 200, 300)), Chunks(1, 3, 1), Places(at))) })),
            ("a sample that ends behind the file", null, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 4001), Chunks(1, 1, 1), Places(at))) })),
            ("a sample 4 GB away", null, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 100), Chunks(1, 1, 1), Wide((1L << 32) + at))) })),
            ("a sample at 2^63 - 1", null, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 100), Chunks(1, 1, 1), Wide(long.MaxValue))) })),
            ("a sample in front of the file", null, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 100), Chunks(1, 1, 1), Wide(-8))) })),
            ("chunk 0", null, Film((at, _) => new[] { Moov(Track(1, null, Sizes(0, 100), Chunks(0, 1, 1), Places(at))) })),
        };
        var failures = new List<string>();
        foreach (var (what, samples, file) in files)
            foreach (var (how, read) in new (string, Func<byte[], List<byte[]>>)[] { ("Mp4Demuxer", f => Mp4Demuxer.Read(f)[0].Samples.Select(s => s.Data).ToList()), ("Av1Packets", f => Av1Packets.ReadFile(f).ToList()) })
            {
                long before = GC.GetAllocatedBytesForCurrentThread();
                var clock = System.Diagnostics.Stopwatch.StartNew();
                string result;
                try
                {
                    var got = read(file);
                    result = $"{got.Count} samples";
                    if (samples == null) failures.Add($"{what}, {how}: is read, {got.Count} samples");
                    else if (got.Count != samples.Length) failures.Add($"{what}, {how}: {got.Count} samples, not {samples.Length}");
                    else if (Enumerable.Range(0, got.Count).FirstOrDefault(k => !got[k].AsSpan().SequenceEqual(data.AsSpan(samples[k].At, samples[k].Size)), -1) is >= 0 and var k) failures.Add($"{what}, {how}: sample {k} has other bytes");
                }
                catch (InvalidDataException) when (samples == null) { result = "refused"; }
                catch (Exception e) { failures.Add($"{what}, {how}: {result = Cause(e)}"); }
                long more = GC.GetAllocatedBytesForCurrentThread() - before >> 20;
                if (more > 16) failures.Add($"{what}, {how}: {more} MB were taken for a file of {file.Length} bytes");
                Console.WriteLine($"[report] {what}, {file.Length} bytes, {how}: {result.Split('\n')[0]}, {more} MB, {clock.ElapsedMilliseconds} ms");
            }
        Equal(1, Mp4Demuxer.Read(files.Single(f => f.What.StartsWith("an edit list")).File)[0].Edits.Count, "edits");
        NoFailures(failures);
    }

    /// <summary>AV1 packets with an OBU whose size is near 2^31 or 2^56, or cut off: every reader of OBUs says that the data are damaged.</summary>
    [TestMethod(Category = "CpuOnly", Timeout = 60000)]
    public async Task StrangeFiles_Av1ObusOfImpossibleSizes()
    {
        CpuOnlyTest();
        await Task.Yield();
        // a header byte: the type in bits 3 to 6, 4: an extension byte follows, 2: a size follows (7 bits a byte, the lowest first)
        const byte sequence = 1 << 3 | 2, frame = 6 << 3 | 2;
        byte[] rest = new byte[20];
        var packets = new (string What, byte[] Data)[]
        {
            ("2^31 - 1 bytes", new byte[] { sequence, 0xFF, 0xFF, 0xFF, 0xFF, 7 }.Concat(rest).ToArray()),
            ("2^31 - 6 bytes", new byte[] { frame, 0xFA, 0xFF, 0xFF, 0xFF, 7 }.Concat(rest).ToArray()),
            ("2^31 bytes", new byte[] { sequence, 0x80, 0x80, 0x80, 0x80, 8 }.Concat(rest).ToArray()),
            ("2^32 bytes", new byte[] { sequence, 0x80, 0x80, 0x80, 0x80, 16 }.Concat(rest).ToArray()),
            ("2^56 - 1 bytes", new byte[] { sequence, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F }.Concat(rest).ToArray()),
            ("a byte too many", new byte[] { sequence, 21 }.Concat(rest).ToArray()),
            ("a size that is cut off", new byte[] { sequence, 0x80 }),
            ("an extension that is not there", new byte[] { 1 << 3 | 4 }),
        };
        var failures = new List<string>();
        foreach (var (what, data) in packets)
            foreach (var (how, read) in new (string, Action)[]
            {
                ("the decoder's parser", () => new Video.Av1.Decoder.Av1ObuParser().ParseTemporalUnit(data).Count()),
                ("EnumerateObus", () => Video.Av1.Av1ObuParser.EnumerateObus(data).Count()),
                ("BuildAv1C", () => Av1Isobmff.BuildAv1C(data)),
            })
                try
                {
                    read();
                    failures.Add($"{what}, {how}: is read");
                }
                catch (InvalidDataException) { }
                catch (Exception e) { failures.Add($"{what}, {how}: {Cause(e)}"); }
        Console.WriteLine($"[report] AV1 OBUs of impossible sizes: {packets.Length} packets, {failures.Count} failures");
        NoFailures(failures);
    }

    /// <summary>A file whose reader is stopped when it goes round: more calls than any good reading of a small file needs.</summary>
    private sealed class CountedStream(byte[] data, int most) : MemoryStream(data, writable: false)
    {
        public int Calls { get; private set; }
        public bool Stopped => Calls > most;
        private void Count()
        {
            Calls++;
            if (Stopped) throw new IOException($"The file was asked more than {most} times.");
        }
        public override int Read(byte[] buffer, int offset, int count) { Count(); return base.Read(buffer, offset, count); }
        public override int Read(Span<byte> buffer) { Count(); return base.Read(buffer); }
        public override int ReadByte() { Count(); return base.ReadByte(); }
        public override long Seek(long offset, SeekOrigin from) { Count(); return base.Seek(offset, from); }
        public override long Position { get => base.Position; set { Count(); base.Position = value; } }
    }

    /// <summary>
    /// A small WebM film with three clusters, cut at every one of its bytes, and with every byte changed to five other values; with known and with unknown sizes of segment and clusters, written
    /// with 8 bytes and as short as they can be. Whatever comes of it, the reading ends, with frames or with an <see cref="InvalidDataException"/>, and takes little memory. (Up to SpawnDev.EBML
    /// 3.1.1 a header that was cut or damaged led round for ever.)
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 300000)]
    public async Task StrangeFiles_MatroskaCutOrChangedAtAnyByte_Ends()
    {
        CpuOnlyTest();
        await Task.Yield();
        var failures = new List<string>();
        int files = 0, read = 0, refused = 0, most = 0;
        var parser = new SpawnDev.EBML.Schemas.EBMLParser();   // one for all files: making it reads the schemas, which takes longer than such a file
        foreach (bool open in new[] { false, true })
            foreach (bool brief in new[] { false, true })
            {
                byte[] Size(long n) => !brief ? BigEndian(7, n).Prepend((byte)1).ToArray() : n < 127 ? [(byte)(0x80 | n)] : [(byte)(0x40 | n >> 8), (byte)n];
                byte[] Whole(string id, params byte[][] content) => Convert.FromHexString(id).Concat(Size(content.Sum(c => c.Length))).Concat(content.SelectMany(c => c)).ToArray();
                byte[] Around(string id, params byte[][] content) => !open ? Whole(id, content) : Convert.FromHexString(id).Concat(new byte[] { 1, 255, 255, 255, 255, 255, 255, 255 }).Concat(content.SelectMany(c => c)).ToArray();
                byte[] Block(int number, int bytes) => new byte[] { 0x81, 0, (byte)number, 0x80 }.Concat(Enumerable.Repeat((byte)(0xC0 + number), bytes)).ToArray();
                byte[] Cluster(int k) => Around("1F43B675", Whole("E7", [(byte)k]), Whole("A3", Block(3 * k, 20)), Whole("A0", Whole("A1", Block(3 * k + 1, 9)), Whole("9B", [1])), Whole("A3", Block(3 * k + 2, 14)));
                byte[] film = Whole("1A45DFA3", Whole("4282", "webm"u8.ToArray())).Concat(Around("18538067", Whole("1654AE6B", Whole("AE", Whole("D7", [1]), Whole("83", [1]), Whole("86", "V_VP9"u8.ToArray()))),
                    Cluster(0), Cluster(1), Cluster(2))).ToArray();
                string sizes = $"{(open ? "unknown" : "known")} sizes of {(brief ? "few" : "8")} bytes";
                void Try(string what, byte[] file, int frames = -1)
                {
                    files++;
                    var stream = new CountedStream(file, 5000);
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    try
                    {
                        var mkv = new MatroskaContainer(stream, parser);
                        _ = (mkv.DocType, mkv.SegmentInfo, mkv.Tracks.Count());
                        int n = mkv.Frames.Count();
                        read++;
                        if (frames >= 0 && n != frames) failures.Add($"{sizes}, {what}: {n} frames");
                    }
                    catch (InvalidDataException) when (frames < 0) { refused++; }
                    catch (Exception e) { failures.Add($"{sizes}, {what}: {Cause(e)}"); }
                    // (the container makes an InvalidDataException of the stream's exception, too)
                    if (stream.Stopped) failures.Add($"{sizes}, {what}: goes round");
                    most = Math.Max(most, stream.Calls);
                    long more = GC.GetAllocatedBytesForCurrentThread() - before >> 20;
                    if (more > 60) failures.Add($"{sizes}, {what}: takes {more} MB");
                }
                Try("the whole film", film, 9);
                for (int cut = 0; cut < film.Length; cut++) Try($"cut to {cut} of {film.Length} bytes", film[..cut]);
                for (int at = 0; at < film.Length; at++)
                    foreach (byte value in new[] { (byte)0, (byte)0xFF, (byte)0x80, (byte)(film[at] ^ 1), (byte)(film[at] + 1) }.Distinct().Where(v => v != film[at]))
                    {
                        var changed = (byte[])film.Clone();
                        changed[at] = value;
                        Try($"byte {at} is {value:X2}, not {film[at]:X2}", changed);
                    }
            }
        Console.WriteLine($"[report] {files} WebM files: {read} read, {refused} refused, {failures.Count} failures; at most {most} calls of the stream");
        foreach (string f in failures.Take(12)) Console.WriteLine($"[report] {f}");
        NoFailures(failures);
    }

    /// <summary>
    /// The time to drop at a block's end keeps its sign, with however many bytes it is written. (Up to SpawnDev.EBML 3.1.1 a negative one was read as a large positive one, and the loaders cut that
    /// much sound off.)
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 60000)]
    public async Task MatroskaContainer_DiscardPadding_KeepsItsSign()
    {
        CpuOnlyTest();
        await Task.Yield();
        static byte[] Element(string id, params byte[][] content) => Convert.FromHexString(id).Append((byte)1).Concat(BigEndian(7, content.Sum(c => c.Length))).Concat(content.SelectMany(c => c)).ToArray();
        var failures = new List<string>();
        int files = 0;
        foreach (long value in new[] { 0, 1, -1, 127, -128, 200, -200, 32767, -32768, 6_500_000, -6_500_000, int.MaxValue, int.MinValue, long.MaxValue, long.MinValue })
            for (int bytes = 1; bytes <= 8; bytes++)
            {
                if (bytes < 8 && (value >= 1L << 8 * bytes - 1 || value < -(1L << 8 * bytes - 1))) continue;
                files++;
                byte[] number = Enumerable.Range(0, bytes).Select(k => (byte)(value >> 8 * (bytes - 1 - k))).ToArray();
                byte[] file = Element("1A45DFA3", Element("4282", "webm"u8.ToArray())).Concat(Element("18538067",
                    Element("1654AE6B", Element("AE", Element("D7", [1]), Element("83", [2]), Element("86", "A_OPUS"u8.ToArray()))),
                    Element("1F43B675", Element("E7", [0]), Element("A0", Element("A1", [0x81, 0, 0, 0, 1, 2, 3]), Element("75A2", number))))).ToArray();
                try
                {
                    long? got = new MatroskaContainer(new MemoryStream(file, writable: false)).Frames.Single().DiscardPaddingNs;
                    if (got != value) failures.Add($"{value} in {bytes} bytes is read as {got}");
                }
                catch (Exception e) { failures.Add($"{value} in {bytes} bytes: {Cause(e)}"); }
            }
        Console.WriteLine($"[report] {files} signed numbers, {failures.Count} failures");
        foreach (string f in failures.Take(12)) Console.WriteLine($"[report] {f}");
        NoFailures(failures);
    }
}

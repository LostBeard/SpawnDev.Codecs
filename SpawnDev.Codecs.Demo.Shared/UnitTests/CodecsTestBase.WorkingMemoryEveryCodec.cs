// CodecsTestBase.WorkingMemoryTests.cs for every other codec: the output must not depend on what the working memory held before. A run is a whole one (a video or
// audio decoder starts with a key frame or the first packet), since a decoder's references and contexts are its own from frame to frame.
//
// WorkingMemoryTables names the fields that a run may read without writing them, each with its reason.
//
// What this does not cover: one small input and one set of options for each codec; buffers that are made and freed within one call (only fields are found and filled); working memory
// that shares a buffer with a table (the buffers whose reason in WorkingMemoryTables has two parts).
//
// WORKMEM_EACH=1 fills every buffer alone and names those that matter: for a codec that fails here, and for a new one. If a fill ends the process (an index out of a filled table),
// the last [trying] line names the buffer, and WORKMEM_KEEP=Codec.field,... leaves it out of the next run.

using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.Codecs.Compression;
using SpawnDev.Codecs.Compression.GDeflate;
using SpawnDev.Codecs.Compression.Lz4;
using SpawnDev.Codecs.Compression.Snappy;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Bmp;
using SpawnDev.Codecs.Images.Gif;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.Texture;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Images.WebP.Lossy;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private async Task WorkingMemoryAsync(Func<Accelerator, Task> body)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try { await body(acc); }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The fields each codec does not have to write before it reads them. Found by filling every buffer alone (WORKMEM_EACH=1, 2026-12-23) and read in the source: tables that are
    /// uploaded where the buffer is made and that no run writes, unless a line says otherwise. A new name here needs the same two looks.
    /// </summary>
    private static readonly Dictionary<string, string[]> WorkingMemoryTables = new()
    {
        // _codes, _curve: the fax codes and the curve from linear light to sRGB; _crcTable: the PNG decoder's inside
        ["BmpDecoderGpu"] = ["_codes", "_curve", "_crcTable", "_consts"],
        ["PngEncoderGpu"] = ["_crcTable"], ["PngDecoderGpu"] = ["_crcTable"],
        // in the helper that computes the checksums (StreamChecksumGpu): uploaded for the first gzip stream
        ["DeflateEncoderGpu"] = ["_crcTable"], ["DeflateDecoderGpu"] = ["_crcTable"],
        ["JpegDecoderGpu"] = ["_consts"],
        ["BcnEncoderGpu"] = ["_tables", "_ti", "_tf"], ["BcnDecoderGpu"] = ["_tables"], ["BcnRateDistortionGpu"] = ["_table"],
        ["WebPLosslessEncoderGpu"] = ["_tables"], ["WebPDecoderGpu"] = ["_tables", "_itab"],   // also its VP8 decoder's
        // _tables: also its converter's and its alpha encoder's; _sharpTable, _randomTable: the converter's for SharpYuv and Dithering, uploaded where they are made
        ["WebPLossyEncoderGpu"] = ["_tables", "_sharpTable", "_randomTable"],
        ["FlacEncoderGpu"] = ["Crc"], ["FlacDecoderGpu"] = ["_crcTable"],
        ["Mp3EncoderGpu"] = ["_consts", "_crcTable", "_crcShift"], ["Mp3DecoderGpu"] = ["_ints", "_floats"],
        ["OpusEncoderGpu"] = ["_celtModeBuffer", "_pvqU"],
        ["VorbisAudioEncoderGpu"] = ["_dInverseDb", "_dXList", "_dClassbookCodes", "_dClassbookLengths", "_dResidueBookCodes", "_dResidueBookLengths"],
        // _tables: uploaded whole where it is made, then the probabilities change in place; _meta, _lfMeta, _q: settings, uploaded whole for the first frame and when the quantizer changes
        ["Vp8InterFrameEncoderGpu"] = ["_tables", "_meta", "_lfMeta", "_q", "_itab", "_levels", "_cost"],
        ["Vp8DecoderGpu"] = ["_tables", "_itab"],
        ["Vp9EncoderGpu"] = ["_tables", "_headerSegments", "_probNodes", "_defaults", "_invMap", "_segs"], ["Vp9DecoderGpu"] = ["_tables", "_defaults", "_invMap", "_segs", "_results"],   // _results: also whether a frame's data ended early, until it is asked for
        // _blob: the headers, uploaded when something in them changes
        ["Av1KeyframeEncoderGpu"] = ["_blob", "_dByteConsts", "_dUshortConsts", "_dDcAcQuant"],
        // _constants, _meta: uploaded whole where they are made, then the frame's settings and restoration units change in place; _prices: contexts written for each frame, then a table
        ["Av1InterFrameEncoderGpu"] = ["_tables", "_constants", "_meta", "_prices", "_constsUshort", "_constsByte", "_intraTables", "_searchArgs"],
        ["Av1DecoderGpu"] = ["_tab", "_defaults"],
    };

    private static byte[] AsBytes<T>(T[] a) where T : unmanaged => MemoryMarshal.AsBytes(a.AsSpan()).ToArray();

    /// <summary>Words with repeats: blocks have matches, codes of every kind, and the last block is short.</summary>
    private static byte[] WorkingMemoryText(int length)
    {
        var random = new Random(11);
        var words = Enumerable.Range(0, 200).Select(_ => string.Concat(Enumerable.Range(0, random.Next(2, 9)).Select(_ => (char)('a' + random.Next(26))))).ToArray();
        var text = new System.Text.StringBuilder();
        while (text.Length < length) text.Append(words[(int)(200 * Math.Pow(random.NextDouble(), 2))]).Append(' ');
        return System.Text.Encoding.ASCII.GetBytes(text.ToString())[..length];
    }

    /// <summary>A picture with a gradient, texture, flat parts and transparent pixels, whose sides are no multiple of a block's.</summary>
    private static byte[] WorkingMemoryRgba(int w, int h, bool alpha)
    {
        var random = new Random(7);
        var b = new byte[w * h * 4];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int i = (y * w + x) * 4, noise = x > w / 2 ? random.Next(24) : 0;
                b[i] = (byte)Math.Clamp(x * 255 / w + noise, 0, 255);
                b[i + 1] = (byte)(y < h / 3 ? 90 : Math.Clamp(y * 255 / h + noise, 0, 255));
                b[i + 2] = (byte)(128 + 100 * Math.Sin((x + 2 * y) * 0.2));
                b[i + 3] = alpha && (x / 9 + y / 7) % 3 == 0 ? (byte)(x * 4) : (byte)255;
            }
        return b;
    }

    /// <summary>Two channels, interleaved: tones that change, a burst of noise, a silent part.</summary>
    private static float[] WorkingMemoryPcm(int frames, int channels, int rate)
    {
        var random = new Random(5);
        var pcm = new float[frames * channels];
        for (int i = 0; i < frames; i++)
            for (int c = 0; c < channels; c++)
                pcm[i * channels + c] = i > frames * 3 / 4 ? 0 : (float)(0.4 * Math.Sin(2 * Math.PI * (300 + 200 * c + i / 50) * i / rate) + (i / 2000 % 3 == 1 ? 0.2 * (random.NextDouble() - 0.5) : 0));
        return pcm;
    }

    /// <summary>The planes of a moving picture (Av1MovingSquares).</summary>
    private static (byte[] Y, byte[] U, byte[] V) WorkingMemoryYuv(int w, int h, int frame)
        => (Av1MovingSquares(w, h, 1, frame, 56, false), Av1MovingSquares((w + 1) / 2, (h + 1) / 2, 2, frame, 56, false), Av1SmoothPan((w + 1) / 2, (h + 1) / 2, 2, frame + 40));

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_GDeflateGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] data = WorkingMemoryText(150_000), packed = System.Array.Empty<byte>();
        using var pack = new GDeflateCompressorGpu(acc, 4);
        foreach (int level in new[] { 1, 2, 3 }) await AssertWorkingMemoryIsWrittenFirstAsync(acc, pack, async () => packed = await pack.CompressAsync(data, level));
        foreach (var mode in new[] { GDeflateDecodeMode.LanesPerTile, GDeflateDecodeMode.ThreadPerTile })
        {
            using var unpack = new GDeflateDecompressorGpu(acc, 4, mode);
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, unpack, () => unpack.DecompressAsync(packed));
        }
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_Lz4Gpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] data = WorkingMemoryText(150_000), packed = System.Array.Empty<byte>();
        using var pack = new Lz4FrameCompressorGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, pack, async () => packed = await pack.CompressAsync(data));
        using var unpack = new Lz4FrameDecompressorGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, unpack, () => unpack.DecompressAsync(packed));
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_SnappyGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] data = WorkingMemoryText(150_000), packed = System.Array.Empty<byte>();
        using var pack = new SnappyCompressorGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, pack, async () => packed = await pack.CompressAsync(data));
        using var unpack = new SnappyDecompressorGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, unpack, () => unpack.DecompressAsync(packed));
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_PngGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] file = System.Array.Empty<byte>();
        using var enc = new PngEncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(WorkingMemoryRgba(131, 77, true), 131, 77));
        using var dec = new PngDecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => (await dec.DecodeAsync(file)).Pixels);
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_GifGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] file = System.Array.Empty<byte>();
        using var enc = new GifEncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(WorkingMemoryRgba(131, 77, true), 131, 77));
        using var dec = new GifDecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => (await dec.DecodeAsync(file)).Pixels);
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_JpegGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] file = System.Array.Empty<byte>();
        using var enc = new JpegEncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(WorkingMemoryRgba(131, 77, false), 131, 77));
        using var dec = new JpegDecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => (await dec.DecodeAsync(file)).Pixels);
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_BmpGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] file = System.Array.Empty<byte>();
        using var enc = new BmpEncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(WorkingMemoryRgba(131, 77, true), 131, 77));
        using var dec = new BmpDecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => (await dec.DecodeAsync(file)).Pixels);
        var rare = BmpSuite();
        foreach (string name in new[] { "own/huffman-wild", "own/rle24", "own/png-top-down", "own/jpeg", "suite/q/rgba64" })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => (await dec.DecodeAsync(rare[name + ".bmp"], PixelFormat.Rgba16)).Pixels);
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_BcnGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        using var enc = new BcnEncoderGpu(acc);
        using var dec = new BcnDecoderGpu(acc);
        foreach (var format in new[] { BcnFormat.Bc1, BcnFormat.Bc3, BcnFormat.Bc7 })
        {
            byte[] blocks = System.Array.Empty<byte>();
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => blocks = await enc.EncodeAsync(WorkingMemoryRgba(132, 76, true), 132, 76, format));
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, () => dec.DecodeAsync(blocks, format, 132, 76));
        }
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_WebPLosslessGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] file = System.Array.Empty<byte>();
        using var enc = new WebPLosslessEncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(WorkingMemoryRgba(67, 41, true), 67, 41));
        using var dec = new WebPDecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => (await dec.DecodeAsync(file)).Pixels);
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_WebPLossyGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] file = System.Array.Empty<byte>();
        using var enc = new WebPLossyEncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(WorkingMemoryRgba(67, 41, true), 67, 41, new WebPLossyEncodeOptions { Quality = 80 }));
        using var dec = new WebPDecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => (await dec.DecodeAsync(file)).Pixels);
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_FlacGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        int[] pcm = WorkingMemoryPcm(20_000, 2, 44100).Select(x => (int)(x * 32000)).ToArray();
        byte[] file = System.Array.Empty<byte>();
        using var enc = new FlacEncoderGpu(acc);
        // every window, a seek table with places to spare and the longest predictors, then the defaults
        var most = new FlacEncodeOptions { CompressionLevel = 8, Windows = FlacWindow.Parse(FlacAllWindows), MaxLpcOrder = 32, SeekPointInterval = 3000, SeekPlaceholders = 2, LimitMinBitrate = true };
        foreach (var options in new[] { most, null })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(pcm, 2, 44100, 16, options));
        using var dec = new FlacDecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => AsBytes((await dec.DecodeAsync(file)).InterleavedSamples));
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_Mp3Gpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        float[] pcm = WorkingMemoryPcm(30_000, 2, 44100);
        using var enc = new Mp3EncoderGpu(acc);
        using var dec = new Mp3DecoderGpu(acc);
        foreach (var options in new[] { new Mp3EncodeOptions { BitrateKbps = 128 }, new Mp3EncodeOptions { VbrQuality = 4 } })
        {
            byte[] file = System.Array.Empty<byte>();
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(pcm, 2, 44100, options));
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => AsBytes((await dec.DecodeAsync(file)).Interleaved));
        }
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () => AsBytes((await dec.DecodeAsync(ReadEmbedded(MpegLayer12Prefix + "sound.mpa"))).Interleaved));
    });

    /// <summary>Opus and Vorbis encoders. Their decoders have no reset: what they hold between packets is their state, so they are not here.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_OpusAndVorbisEncoderGpu_WriteBeforeTheyRead() => WorkingMemoryAsync(async acc =>
    {
        short[] pcm = WorkingMemoryPcm(960 * 3, 2, 48000).Select(x => (short)(x * 32000)).ToArray();
        using var opus = new OpusEncoderGpu(acc, 48000, 2, OpusEncoderApplication.Audio);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, opus, async () =>
        {
            opus.Reset();
            var all = new List<byte>();
            for (int p = 0; p < 3; p++) all.AddRange(await opus.EncodePacketAsync(pcm.AsMemory(p * 1920, 1920), 960));
            return all.ToArray();
        });
        float[] block = WorkingMemoryPcm(1024, 1, 44100);
        using var vorbis = new VorbisAudioEncoderGpu(acc, new VorbisAudioEncoderOptions { SampleRateHz = 44100, Channels = 1, BlockSize = 1024 });
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, vorbis, () => vorbis.EncodeAudioPacketAsync(block));
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_Vp8Gpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        const int w = 131, h = 77;
        var frames = new List<byte[]>();
        using var enc = new Vp8InterFrameEncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () =>
        {
            frames.Clear();
            for (int f = 0; f < 3; f++)
            {
                var (y, u, v) = WorkingMemoryYuv(w, h, f);
                frames.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, 30) : await enc.EncodeFrameAsync(y, u, v, w, h, 30));
            }
            return frames.SelectMany(x => x).ToArray();
        });
        using var dec = new Vp8DecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () =>
        {
            var all = new List<byte>();
            foreach (byte[] frame in frames) all.AddRange((await dec.DecodePacketAsync(frame))!.Planes);
            return all.ToArray();
        });
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_Vp9Gpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        const int w = 131, h = 77;
        var frames = new List<byte[]>();
        using var enc = new Vp9EncoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () =>
        {
            frames.Clear();
            for (int f = 0; f < 3; f++)
            {
                var (y, u, v) = WorkingMemoryYuv(w, h, f);
                frames.Add((await enc.EncodeFrameAsync(y, u, v, w, h, 60, forceKeyFrame: f == 0)).Bytes);
            }
            return frames.SelectMany(x => x).ToArray();
        });
        using var dec = new Vp9DecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () =>
        {
            var all = new List<byte>();
            foreach (byte[] frame in frames) all.AddRange((await dec.DecodePacketAsync(frame))!.Planes);
            return all.ToArray();
        });
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_Av1Gpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        const int w = 131, h = 77;
        using var key = new Av1KeyframeEncoderGpu(acc);
        var tiles = key.GetTileLayout(w, h);
        var (y0, u0, v0) = WorkingMemoryYuv(w, h, 0);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, key, () => key.EncodeKeyFrameAsync(y0, u0, v0, w, h, 80));
        var units = new List<byte[]>();
        using var enc = new Av1InterFrameEncoderGpu(acc)
        {
            Cdef = true, AdaptProbabilities = true, FilterIntra = true, IntraEdgeFilter = true, Restoration = true, SmallBlocks = true, LargeBlocks = true,
            LargeTransforms = true, DropLambdaDivisor = 16,
        };
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () =>
        {
            units.Clear();
            for (int f = 0; f < 3; f++)
            {
                var (y, u, v) = WorkingMemoryYuv(w, h, f);
                units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, 80, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, 80, tiles));
            }
            return units.SelectMany(x => x).ToArray();
        });
        using var dec = new Av1DecoderGpu(acc);
        await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () =>
        {
            var all = new List<byte>();
            foreach (byte[] unit in units) all.AddRange((await dec.DecodePacketAsync(unit))!.Planes);
            return all.ToArray();
        });
    });
}

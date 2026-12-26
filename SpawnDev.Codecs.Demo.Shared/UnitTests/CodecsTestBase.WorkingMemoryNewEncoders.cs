// CodecsTestBase.WorkingMemoryEveryCodec.cs for the codecs and settings written since: zlib's and gzip's streams at all kinds of levels, LZ4 from level 2 on, GDeflate at the
// reference's levels, BC1 to BC7 with options, palettes, Photoshop files, lossy WebP's settings.
//
// A codec keeps what it has prepared for a setting (a dictionary, a table) until the setting changes. That is not working memory, so a run here uses two such settings in turn: each
// has to be prepared again.
//
// What this does not cover: one small input for each; settings that change neither the kernels nor their buffers are left out.
// Not covered at all: SoundFileEncoderGpu, the MP3 coders, the FLAC decoder and the Vorbis encoder make and free their buffers within a call, so there is nothing here to fill.

using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.Codecs.Compression.GDeflate;
using SpawnDev.Codecs.Compression.Lz4;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Gif;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.Psd;
using SpawnDev.Codecs.Images.Texture;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Images.WebP.Lossy;
using SpawnDev.UnitTesting;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_DeflateGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] data = WorkingMemoryText(150_000), first = WorkingMemoryText(9_000), second = data[40_000..60_000];
        using var enc = new DeflateEncoderGpu(acc);
        using var dec = new DeflateDecoderGpu(acc);
        foreach (var options in new[]
        {
            new DeflateEncodeOptions { Level = 0 }, new DeflateEncodeOptions { Level = 1 }, new DeflateEncodeOptions { Level = 3, MemoryLevel = 2, WindowBits = 10 },
            new DeflateEncodeOptions { Level = 4, Container = DeflateContainer.Raw }, new DeflateEncodeOptions { Level = 6, Container = DeflateContainer.GZip }, new DeflateEncodeOptions { Level = 9 },
            new DeflateEncodeOptions { Strategy = DeflateStrategy.HuffmanOnly }, new DeflateEncodeOptions { Strategy = DeflateStrategy.Rle }, new DeflateEncodeOptions { Strategy = DeflateStrategy.Fixed },
        })
        {
            byte[] packed = System.Array.Empty<byte>();
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => packed = await enc.EncodeAsync(data, options));
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, () => dec.DecodeAsync(packed, new DeflateDecodeOptions { Container = options.Container }));
        }
        foreach (int level in new[] { 1, 6 })
        {
            byte[] a = System.Array.Empty<byte>(), b = a;
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () =>
            {
                a = await enc.EncodeAsync(data, new DeflateEncodeOptions { Level = level, Dictionary = first });
                b = await enc.EncodeAsync(data, new DeflateEncodeOptions { Level = level, Dictionary = second });
                return [.. a, .. b];
            });
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () =>
                [.. await dec.DecodeAsync(a, new DeflateDecodeOptions { Dictionary = first }), .. await dec.DecodeAsync(b, new DeflateDecodeOptions { Dictionary = second })]);
        }
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_Lz4LevelsGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        byte[] data = WorkingMemoryText(140_000), first = WorkingMemoryText(9_000), second = data[40_000..60_000];
        // waves of one block, so that a frame and a block without one go on from wave to wave
        using var enc = new Lz4FrameCompressorGpu(acc, 1);
        using var dec = new Lz4FrameDecompressorGpu(acc);
        foreach (int level in new[] { 0, 2, 3, 9, 12 })
        {
            foreach (var options in new[]
            {
                new Lz4FrameOptions { Level = level, MaxBlockSize = Lz4BlockSize.Max256KB, ContentChecksum = true }, new Lz4FrameOptions { Level = level, LinkedBlocks = true, BlockChecksum = true },
                new Lz4FrameOptions { Level = level, FavorDecompressionSpeed = true },
            })
            {
                byte[] packed = System.Array.Empty<byte>();
                await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => packed = await enc.CompressAsync(data, options));
                await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, () => dec.DecompressAsync(packed));
            }
            byte[] a = System.Array.Empty<byte>(), b = a, c = a, d = a;
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () =>
            {
                a = await enc.CompressAsync(data, new Lz4FrameOptions { Level = level, Dictionary = first });
                b = await enc.CompressBlockAsync(data, new Lz4BlockOptions { Level = level, Dictionary = second });
                c = await enc.CompressBlockAsync(data, new Lz4BlockOptions { Level = level });
                d = await enc.CompressAsync(data, new Lz4FrameOptions { Level = level, Dictionary = second, LinkedBlocks = true });
                return [.. a, .. b, .. c, .. d];
            });
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () =>
            [
                .. await dec.DecompressAsync(a, new Lz4DecodeOptions { Dictionary = first }), .. await dec.DecompressBlockAsync(b, data.Length, new Lz4DecodeOptions { Dictionary = second }),
                .. await dec.DecompressBlockAsync(c, data.Length), .. await dec.DecompressAsync(d, new Lz4DecodeOptions { Dictionary = second }),
            ]);
        }
    });

    /// <summary>Levels 1 to 3 are in WorkingMemory_GDeflateGpu_.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_GDeflateLevelsGpu_WriteBeforeTheyRead() => WorkingMemoryAsync(async acc =>
    {
        byte[] data = WorkingMemoryText(150_000);
        using var pack = new GDeflateCompressorGpu(acc, 2);
        foreach (int level in new[] { 0, 4, 5, 7, 8, 12 }) await AssertWorkingMemoryIsWrittenFirstAsync(acc, pack, () => pack.CompressAsync(data, level));
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_BcnLevelsGpu_WriteBeforeTheyRead() => WorkingMemoryAsync(async acc =>
    {
        using var enc = new BcnEncoderGpu(acc);
        byte[] rgba = WorkingMemoryRgba(68, 36, true);
        // two in turn: the table of the best ends for a flat block is kept until the interpolation changes
        var ways = Enum.GetValues<BcnInterpolation>();
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) (rgba[(y * 68 + x) * 4], rgba[(y * 68 + x) * 4 + 1], rgba[(y * 68 + x) * 4 + 2], rgba[(y * 68 + x) * 4 + 3]) = (37, 121, 202, 255);
        foreach (var (format, level) in new[] { (BcnFormat.Bc1, 0), (BcnFormat.Bc1, 10), (BcnFormat.Bc1, 18), (BcnFormat.Bc3, 5), (BcnFormat.Bc4, 10), (BcnFormat.Bc5, 10) })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () =>
                [.. await enc.EncodeAsync(rgba, 68, 36, format, new BcnEncodeOptions { Level = level, Interpolation = ways[0] }), .. await enc.EncodeAsync(rgba, 68, 36, format, new BcnEncodeOptions { Level = level, Interpolation = ways[1] })]);
        foreach (var options in new[] { new Bc7EncodeOptions(), new Bc7EncodeOptions { UberLevel = 4, Perceptual = false } })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, () => enc.EncodeAsync(rgba, 68, 36, options));
        var presets = Enum.GetValues<Bc7EncodePreset>();
        foreach (var preset in new[] { presets[0], presets[presets.Length / 2], presets[^1] })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, () => enc.EncodeAsync(rgba, 68, 36, Bc7AllModesEncodeOptions.ForPreset(preset)));
    });

    /// <summary>ColorQuantizerGpu in both encoders that have palettes, and PNG's small types, interlaced files and zlib's own streams.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_PalettesAndPngSettingsGpu_WriteBeforeTheyRead() => WorkingMemoryAsync(async acc =>
    {
        byte[] rgba = WorkingMemoryRgba(131, 77, true), solid = WorkingMemoryRgba(131, 77, false);
        using var png = new PngEncoderGpu(acc);
        using var gif = new GifEncoderGpu(acc);
        foreach (var dither in new[] { PaletteDither.None, PaletteDither.Ordered, PaletteDither.FloydSteinberg })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, png, () => png.EncodeAsync(rgba, 131, 77, new PngEncodeOptions { ColorMode = PngColorMode.Palette, MaxColors = 13, Dither = dither }));
        foreach (var options in new[]
        {
            new PngEncodeOptions { ColorMode = PngColorMode.Smallest }, new PngEncodeOptions { ColorMode = PngColorMode.Gray, BitDepth = 2, Interlaced = true },
            new PngEncodeOptions { Zlib = new DeflateEncodeOptions { Level = 9 } },
        })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, png, () => png.EncodeAsync(solid, 131, 77, options));
        foreach (var dither in new[] { GifDither.Ordered, GifDither.FloydSteinberg })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, gif, () => gif.EncodeAsync(rgba, 131, 77, new GifEncodeOptions { MaxColors = 29, Dither = dither, Interlaced = true }));
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_PsdGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        using var enc = new PsdEncoderGpu(acc);
        using var dec = new PsdDecoderGpu(acc);
        foreach (var compression in Enum.GetValues<PsdCompression>())
        {
            var document = new PsdDocument
            {
                Width = 131, Height = 77, LayerCompression = compression, CompositeCompression = compression == PsdCompression.Raw ? PsdCompression.Raw : PsdCompression.Rle,
                Composite = new PsdComposite { Rgba = WorkingMemoryRgba(131, 77, false) },
                Layers = new[]
                {
                    new PsdLayer { Name = "below", Width = 131, Height = 77, Rgba = WorkingMemoryRgba(131, 77, false) },
                    new PsdLayer { Name = "above", Left = 9, Top = -5, Width = 67, Height = 41, Rgba = WorkingMemoryRgba(67, 41, true) },
                },
            };
            byte[] file = System.Array.Empty<byte>();
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, async () => file = await enc.EncodeAsync(document));
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, dec, async () =>
                [.. (await dec.DecodeAsync(file)).Pixels, .. (await dec.DecodeLayerAsync(file, 0)).Pixels, .. (await dec.DecodeLayerAsync(file, 1)).Pixels]);
        }
    });

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_WebPLossySettingsGpu_WriteBeforeTheyRead() => WorkingMemoryAsync(async acc =>
    {
        byte[] rgba = WorkingMemoryRgba(67, 41, true);
        using var enc = new WebPLossyEncoderGpu(acc);
        foreach (var options in new[]
        {
            new WebPLossyEncodeOptions { Method = 0, Segments = 1, StrongFilter = false }, new WebPLossyEncodeOptions { Method = 2, Partitions = 4 },
            new WebPLossyEncodeOptions { Method = 6, AutoFilter = true, SmoothSegments = true, SnsStrength = 90 }, new WebPLossyEncodeOptions { Method = 5, Passes = 3, TargetSize = 900 },
            new WebPLossyEncodeOptions { Method = 3, Passes = 3, TargetPsnr = 36 }, new WebPLossyEncodeOptions { SharpYuv = true, LowMemory = true },
            new WebPLossyEncodeOptions { Alpha = new WebPAlphaEncodeOptions { Quality = 40 }, Exact = true }, new WebPLossyEncodeOptions { EmulateJpegSize = true, Dithering = true },
        })
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, enc, () => enc.EncodeAsync(rgba, 67, 41, options));
    });

    /// <summary>The rate-distortion pass: long and short looks back, runs that move, parts, colours and channels.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task WorkingMemory_BcnRateDistortionGpu_WritesBeforeItReads() => WorkingMemoryAsync(async acc =>
    {
        using var enc = new BcnEncoderGpu(acc);
        using var reducer = new BcnRateDistortionGpu(acc);
        byte[] rgba = WorkingMemoryRgba(68, 36, true);
        foreach (var (format, options) in new[]
        {
            (BcnFormat.Bc1, new BcnRateDistortionOptions { Lambda = 2 }), (BcnFormat.Bc3, new BcnRateDistortionOptions { MovedRuns = true, BlocksPerPart = 64 }),
            (BcnFormat.Bc5, new BcnRateDistortionOptions { LookBackBytes = 1024, TwoRuns = false }), (BcnFormat.Bc7, new BcnRateDistortionOptions { Lambda = 0.5f, KeepExactBlocks = true }),
        })
        {
            byte[] blocks = await enc.EncodeAsync(rgba, 68, 36, format);
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, reducer, () => reducer.ReduceAsync(rgba, 68, 36, format, blocks, options));
        }
    });
}

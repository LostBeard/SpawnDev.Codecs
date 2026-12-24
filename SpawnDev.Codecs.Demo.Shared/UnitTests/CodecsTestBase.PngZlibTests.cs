// Tests for PngEncodeOptions.Zlib: the picture's data are one zlib stream, the one zlib itself writes for the same scanlines.
//
// Truth: TestData/Zlib/png.tsv (scripts/compression/make_zlib_fixtures.py), length and SHA-256 of zlib 1.3.1's stream for the Paeth-filtered photo; for the
// other pictures DeflateEncoderGpu's stream for the scanlines that .NET's zlib reads out of the file (DeflateEncoderGpu has its own tests against zlib). The
// host readers of the other PNG tests check the chunks, their CRC-32 and numbers, and the pixels.

using System.IO.Compression;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_Zlib_WritesZlibsStream()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            using var deflate = new DeflateEncoderGpu(acc);
            await enc.WarmUpAsync(new PngEncodeOptions { Zlib = new() });
            var apple = ReadPngOnHost(ReadEmbedded(PngPhotoPrefix + "sdturbo_apple_512_rgb.png")).Rgba8;
            foreach (var row in System.Text.Encoding.ASCII.GetString(ReadEmbedded(ZlibPrefix + "png.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(r => r.TrimEnd('\r').Split('\t')))
            {
                var strategy = row[1] switch { "filtered" => DeflateStrategy.Filtered, "rle" => DeflateStrategy.Rle, _ => DeflateStrategy.Default };
                var file = await enc.EncodeAsync(apple, 512, 512, new PngEncodeOptions { ColorMode = PngColorMode.Rgb, Filter = PngFilterMode.Paeth, Zlib = new() { Level = int.Parse(row[0]), Strategy = strategy } });
                var png = ReadPngOnHost(file);
                Equal("IHDR IDAT IEND", string.Join(" ", png.Chunks.Select(c => c.Type)), "chunks");
                var stream = png.Chunks[1].Data;
                True(stream.Length == int.Parse(row[2]) && Sha256Text(stream) == row[3], $"level {row[0]} {row[1]}: {stream.Length} bytes, zlib {row[2]}, not the same");
                AssertPixelsEqual(apple, png.Rgba8, $"level {row[0]} {row[1]}");
            }

            // other types and sizes
            byte[] Picture(int w, int h, Func<int, int, (int R, int G, int B, int A)> f)
            {
                var p = new byte[w * h * 4];
                for (int i = 0; i < w * h; i++)
                {
                    var (r, g, b, a) = f(i % w, i / w);
                    (p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]) = ((byte)r, (byte)g, (byte)b, (byte)a);
                }
                return p;
            }
            var text = new Dictionary<string, string> { ["prompt"] = "a test" };
            var cases = new (string Name, int W, int H, byte[] Rgba, PngEncodeOptions Options)[]
            {
                ("one pixel", 1, 1, new byte[] { 1, 2, 3, 4 }, new() { Zlib = new() }),
                ("smooth", 300, 211, Picture(300, 211, (x, y) => (x + y, x * 2 + y, y, 255 - x / 2)), new() { Zlib = new() { Level = 9 }, TextChunks = text }),
                ("smooth, level 0", 300, 211, Picture(300, 211, (x, y) => (x + y, x * 2 + y, y, 255)), new() { Zlib = new() { Level = 0 } }),
                ("noise", 260, 100, Picture(260, 100, (x, y) => (x * 7919 + y * 104729 + x * y * 31, x * y * 17 + x, y * 131 + x * x, 255)), new() { Zlib = new() { Level = 2 } }),
                ("palette", 257, 130, Picture(257, 130, (x, y) => ((x / 9 + y / 5) % 7 * 30, 40, 200, 255)), new() { ColorMode = PngColorMode.Palette, Zlib = new() { Level = 6, MemoryLevel = 9 } }),
                ("smallest", 203, 99, Picture(203, 99, (x, y) => ((x ^ y) & 1) == 0 ? (0, 0, 0, 255) : (255, 255, 255, 255)), new() { ColorMode = PngColorMode.Smallest, Zlib = new() { Level = 7, WindowBits = 9 } }),
                ("interlaced", 131, 77, Picture(131, 77, (x, y) => (x, y, x ^ y, 255)), new() { Interlaced = true, Zlib = new() { Level = 4, Strategy = DeflateStrategy.Filtered } }),
            };
            foreach (var (name, w, h, rgba, o) in cases)
            {
                var file = await enc.EncodeAsync(rgba, w, h, o);
                True(file.Length <= PngEncoderGpu.GetMaxEncodedSize(w, h, o), $"{name}: larger than GetMaxEncodedSize");
                var idat = PngChunksOf(file).Where(c => c.Type == "IDAT").Select(c => c.Data).ToArray();
                Equal(1, idat.Length, $"{name}: IDAT chunks");
                var scanlines = DotNetZlibDecompress(idat[0]);
                EqualBytes(await deflate.EncodeAsync(scanlines, o.Zlib), idat[0], $"{name}: the stream");
                EqualBytes(rgba, (await dec.DecodeAsync(file)).Pixels, $"{name}: pixels");
                True(name != "smooth" || PngChunksOf(file).Any(c => c.Type == "tEXt"), "the text chunk is missing");
                // the same encoder without the option in between
                var plain = await enc.EncodeAsync(rgba, w, h, o with { Zlib = null });
                EqualBytes(rgba, (await dec.DecodeAsync(plain)).Pixels, $"{name}: pixels without the option");
            }

            // the option's container and dictionary are PNG's
            foreach (var bad in new DeflateEncodeOptions[] { new() { Container = DeflateContainer.GZip }, new() { Container = DeflateContainer.Raw }, new() { Dictionary = new byte[] { 1 } } })
                await CaughtAsync<ArgumentException>(async () => await enc.EncodeAsync(new byte[4], 1, 1, new PngEncodeOptions { Zlib = bad }));
            await CaughtAsync<ArgumentOutOfRangeException>(async () => await enc.EncodeAsync(new byte[4], 1, 1, new PngEncodeOptions { Zlib = new() { Level = 11 } }));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_Zlib_Animations()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            const int w = 120, h = 90, count = 5;
            var pictures = new byte[w * h * 4 * count];
            for (int k = 0; k < count; k++)
                for (int i = 0; i < w * h; i++)
                {
                    int x = i % w, y = i / w, at = (k * w * h + i) * 4;
                    // a square that moves over a gradient; nothing changes from the third to the fourth
                    int step = k > 2 ? k - 1 : k;
                    bool inside = x >= 10 + step * 15 && x < 30 + step * 15 && y >= 20 && y < 45;
                    (pictures[at], pictures[at + 1], pictures[at + 2], pictures[at + 3]) = inside ? ((byte)250, (byte)(x * 9), (byte)30, (byte)255) : ((byte)x, (byte)y, (byte)(x + y), (byte)255);
                }
            var o = new PngEncodeOptions { FrameDelayMs = 40, Zlib = new() { Level = 6 } };
            var file = await enc.EncodeAnimationAsync(pictures, w, h, count, o);
            var (_, _, frames) = ReadApngOnHost(file);
            var (_, _, plain) = ReadApngOnHost(await enc.EncodeAnimationAsync(pictures, w, h, count, o with { Zlib = null }));
            Equal(count, frames.Count, "frames");
            Equal(count - 1, PngChunksOf(file).Count(c => c.Type == "fdAT"), "one data chunk a frame");
            for (int k = 0; k < count; k++)
            {
                Equal(plain[k].Info, frames[k].Info, $"frame {k}: control");
                EqualBytes(plain[k].Png.Rgba8, frames[k].Png.Rgba8, $"frame {k}: pixels");
            }
            // from view to view
            using var input = acc.Allocate1D<byte>(pictures.Length);
            input.View.CopyFromCPU(pictures);
            using var output = acc.Allocate1D<byte>(PngEncoderGpu.GetMaxEncodedSize(w, h, count, o));
            int n = await enc.EncodeAnimationAsync(input.View, w, h, count, output.View, o);
            EqualBytes(file, await DeviceTransfer.DownloadAsync(output.View, n), "from view to view");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Block sizes in the AV1 encoder (Plans/PLAN-Encoders-Full-Coverage.md, M7e-3).

using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

// AV1 inter frames whose 16x16 positions can be four 8x8 blocks with motion vectors of their own.
public abstract partial class CodecsTestBase
{
    /// <summary>Squares of 21 pixels with a texture of their own, moving by (-3, 2) pixels a frame over a background that moves by (2.25, -1.5).</summary>
    private static byte[] Av1MovingSquares(int w, int h, double scale, int f)
    {
        byte[] plane = Av1SmoothPan(w, h, scale, f);
        int size = (int)(21 / scale), every = (int)(56 / scale);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double x = c + 3 * f / scale + 1000 * every, y = r - 2 * f / scale + 1000 * every;
                double inX = x % every, inY = y % every;
                if (inX < size && inY < size)
                    plane[r * w + c] = (byte)Math.Clamp(128 + 60 * Math.Sin(inX * scale * 0.9) + 50 * Math.Cos(inY * scale * 0.7 + inX * scale * 0.4), 0, 255);
            }
        return plane;
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_SmallBlocks_CodeLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            var failures = new List<string>();
            const int frames = 4;
            // whole positions and 8x8 blocks at the edges, several tiles, a picture smaller than a superblock, a single pixel
            foreach (var (w, h, q) in new[] { (352, 288, 60), (352, 288, 140), (834, 470, 100), (17, 33, 48), (1, 1, 48) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q}, {tiles.TileCount} tiles";
                var bytes = new int[2];
                var error = new double[2];
                int split = 0, whole = 0;
                for (int on = 0; on < 2; on++)
                {
                    using var enc = new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = on != 0 };
                    using var dec = new Av1DecoderGpu(acc);
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    for (int f = 0; f < frames; f++)
                    {
                        byte[] y = Av1MovingSquares(w, h, 1, f), u = Av1MovingSquares(cw, ch, 2, f), v = Av1SmoothPan(cw, ch, 2, f + 40);
                        units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                        recons.Add(await enc.ReadReconAsync());
                        if (f == 0) continue;
                        bytes[on] += units[f].Length;
                        error[on] += LumaMae(recons[f], y, w, h) / (frames - 1);
                        int[] motion = await enc.ReadMotionAsync();
                        int cols = (w + 15) / 16;
                        for (int i = 0; i < motion.Length; i++)
                        {
                            // positions that could be one block: all of it (in whole 8x8 units) inside the picture
                            if ((i % cols * 16 + 8 >= w) | (i / cols * 16 + 8 >= h)) continue;
                            if (motion[i] != Av1InterEncodeKernels.SplitBlock) { if (on != 0) whole++; }
                            else if (on != 0) split++;
                            else failures.Add($"{name}: position {i} of frame {f} is split with the option off");
                        }
                    }
                    for (int f = 0; f < frames; f++)
                    {
                        var decoded = await dec.DecodePacketAsync(units[f]);
                        if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f]))
                            failures.Add($"{name}, small blocks {on != 0}, frame {f}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != frames) failures.Add($"{name}, small blocks {on != 0}: ffmpeg decodes {decoded.Count} of {frames} frames");
                        for (int f = 0; f < decoded.Count; f++)
                            if (!decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, small blocks {on != 0}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 {name}, {frames - 1} inter frames: 16x16 only {bytes[0]} B, luma MAE {error[0]:F3}; "
                    + $"8x8 too {bytes[1]} B, {error[1]:F3}; {split} positions split, {whole} whole, ffmpeg {FfmpegOracle.IsAvailable()}");
                if (w < 100) continue;
                if (split == 0 || whole == 0) failures.Add($"{name}: {split} positions split and {whole} whole, the test needs both");
                if (bytes[1] > bytes[0] * 0.98) failures.Add($"{name}: {bytes[1]} bytes with small blocks, {bytes[0]} without");
                if (error[1] > error[0] * 1.02) failures.Add($"{name}: a luma error of {error[1]:F3} with small blocks, {error[0]:F3} without");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

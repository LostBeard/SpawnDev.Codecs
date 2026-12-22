// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Chroma from luma in the AV1 encoder (Plans/PLAN-Encoders-Full-Coverage.md, M7e): a fine texture whose U and V follow its luma, U with a
// positive slope and V with a negative one, which no directional or smooth chroma mode can predict. The whole picture has it on the key
// frame; on the inter frame an object with it appears on a panning background, so intra blocks of inter frames code CFL as well. Every
// decoder must get the encoder's reconstruction, CFL must really be chosen in both kinds of frame, and at the same quantizer the frames
// must be smaller than without it with chroma as near to its source.

using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Value noise on a 3-pixel lattice, 40 .. 215: a texture with detail inside every 8x8 chroma block, in no direction.</summary>
    private static int CflTexture(int x, int y)
    {
        const int cell = 3;
        int cx = x / cell, cy = y / cell, fx = x % cell, fy = y % cell;
        static int Node(int a, int b)
        {
            uint h = (uint)a * 374761393u + (uint)b * 668265263u;
            h = (h ^ (h >> 13)) * 1274126177u;
            return 40 + (int)((h ^ (h >> 16)) % 176);
        }
        int top = Node(cx, cy) * (cell - fx) + Node(cx + 1, cy) * fx, bottom = Node(cx, cy + 1) * (cell - fx) + Node(cx + 1, cy + 1) * fx;
        return (top * (cell - fy) + bottom * fy) / (cell * cell);
    }

    /// <summary>
    /// Puts the texture on the I420 planes inside the square [<paramref name="from"/>, <paramref name="to"/>) of both axes (luma pixels, even),
    /// with U = 128 + 5/8 (luma - 128) and V = 128 - 3/8 (luma - 128) of each 2x2 group's average.
    /// </summary>
    private static void AddCflTexture(byte[] y, byte[] u, byte[] v, int w, int h, int from, int to)
    {
        int cw = (w + 1) / 2;
        for (int r = from; r < Math.Min(h, to); r++)
            for (int c = from; c < Math.Min(w, to); c++) y[r * w + c] = (byte)CflTexture(c, r);
        for (int r = from; r < Math.Min(h, to); r += 2)
            for (int c = from; c < Math.Min(w, to); c += 2)
            {
                int d = (CflTexture(c, r) + CflTexture(c + 1, r) + CflTexture(c, r + 1) + CflTexture(c + 1, r + 1)) / 4 - 128;
                u[r / 2 * cw + c / 2] = (byte)(128 + d * 5 / 8);
                v[r / 2 * cw + c / 2] = (byte)(128 - d * 3 / 8);
            }
    }

    /// <summary>The mean absolute error of U and V together in a packed I420 <paramref name="recon"/>.</summary>
    private static double ChromaMae(byte[] recon, byte[] u, byte[] v, int w, int h)
    {
        long sum = 0;
        int at = w * h;
        for (int i = 0; i < u.Length; i++) sum += Math.Abs(recon[at + i] - u[i]) + Math.Abs(recon[at + u.Length + i] - v[i]);
        return sum / (2.0 * u.Length);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_ChromaFromLuma_CodesLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            using var dec = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            // whole blocks, 8x8 edge blocks and several tiles, a picture smaller than a block row, a single pixel
            foreach (var (w, h, q) in new[] { (352, 288, 60), (352, 288, 140), (834, 470, 100), (17, 33, 48), (1, 1, 48) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q}, {tiles.TileCount} tiles";
                // frame 0: the texture everywhere; frame 1: a smooth picture (a key frame); frame 2: it panned, with a textured square on it
                var frames = new List<(byte[] Y, byte[] U, byte[] V, bool Key)>();
                for (int f = 0; f < 3; f++)
                {
                    byte[] y = Av1SmoothPan(w, h, 1, f), u = Av1SmoothPan(cw, ch, 2, f), v = Av1SmoothPan(cw, ch, 2, f + 40);
                    if (f != 1) AddCflTexture(y, u, v, w, h, f == 0 ? 0 : 64, f == 0 ? int.MaxValue - 1 : 192);
                    frames.Add((y, u, v, f < 2));
                }
                var bytes = new int[2, 3];
                var chroma = new double[2, 3];
                var luma = new double[2, 3];
                var cells = new int[2, 3];
                for (int on = 0; on < 2; on++)
                {
                    using var enc = new Av1InterFrameEncoderGpu(acc) { Cdef = true, ChromaFromLuma = on != 0 };
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    for (int f = 0; f < 3; f++)
                    {
                        var (y, u, v, isKey) = frames[f];
                        units.Add(isKey ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                        cells[on, f] = await enc.CountCflCellsAsync();
                        recons.Add(await enc.ReadReconAsync());
                        bytes[on, f] = units[f].Length;
                        chroma[on, f] = ChromaMae(recons[f], u, v, w, h);
                        luma[on, f] = LumaMae(recons[f], y, w, h);
                    }
                    string which = $"{name}, CFL {(on != 0 ? "on" : "off")}";
                    for (int i = 0; i < units.Count; i++)
                    {
                        var f = await dec.DecodePacketAsync(units[i]);
                        if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"{which}, frame {i}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != units.Count) failures.Add($"{which}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                        for (int i = 0; i < Math.Min(decoded.Count, recons.Count); i++)
                            if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{which}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                string Part(int f) => $"{bytes[0, f]} -> {bytes[1, f]} B (luma MAE {luma[0, f]:F3} -> {luma[1, f]:F3}, chroma {chroma[0, f]:F3} -> {chroma[1, f]:F3}, {cells[1, f]} CFL cells)";
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, CFL off -> on: textured key frame {Part(0)}; smooth key frame {Part(1)}; " +
                    $"inter frame with a textured object {Part(2)}; ffmpeg {FfmpegVerdict(failures, name)}");
                for (int f = 0; f < 3; f++)
                    if (cells[0, f] != 0) failures.Add($"{name}, frame {f}: {cells[0, f]} CFL cells with CFL off");
                if (w * h < 1000) continue;   // tiny pictures: only that every decoder agrees
                foreach (int f in new[] { 0, 2 })
                {
                    if (cells[1, f] == 0) failures.Add($"{name}, frame {f}: CFL was never chosen");
                    if (bytes[1, f] >= bytes[0, f] * 0.97 || chroma[1, f] > chroma[0, f] + 0.05) failures.Add($"{name}, frame {f}: CFL does not pay: {Part(f)}");
                }
                // where chroma does not follow luma, trying CFL must not cost anything worth mentioning
                if (bytes[1, 1] > bytes[0, 1] * 1.01 || chroma[1, 1] > chroma[0, 1] + 0.05) failures.Add($"{name}: CFL makes the smooth key frame worse: {Part(1)}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

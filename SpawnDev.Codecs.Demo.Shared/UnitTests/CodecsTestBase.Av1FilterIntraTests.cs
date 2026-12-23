// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Filter intra in the AV1 encoder (Plans/PLAN-Encoders-Full-Coverage.md, M7e): rings and soft blobs, whose edges bend inside a block, so no
// straight direction predicts them. The whole picture has them on the first key frame; on the inter frame an object with them appears on a
// panning background, so intra blocks of inter frames code the filters as well. Every decoder must get the encoder's reconstruction, each of the
// five filters must really be chosen, and at the same quantizer the frames must not cost more than without them.

using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Rings around several centres, 11 to 23 pixels from one to the next, over a slow change of brightness.</summary>
    private static byte FilterIntraPicture(int x, int y)
    {
        int cx = x / 96 * 96 + 40, cy = y / 96 * 96 + 52;
        double r = Math.Sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)), period = 11 + (x / 96 + y / 96 * 3) % 4 * 4;
        return (byte)Math.Clamp(128 + 70 * Math.Sin(r * 2 * Math.PI / period) + 30 * Math.Sin(x / 41.0) * Math.Cos(y / 29.0), 0, 255);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_FilterIntra_CodesNoMore()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            using var dec = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            var chosen = new int[5];
            // whole blocks, 8x8 edge blocks and several tiles, a picture smaller than a block row, a single pixel
            foreach (var (w, h, q) in new[] { (352, 288, 60), (352, 288, 140), (834, 470, 100), (17, 33, 48), (1, 1, 48) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q}, {tiles.TileCount} tiles";
                // frame 0: the rings everywhere; frame 1: a smooth picture (a key frame); frame 2: it panned, with a square of rings on it
                var frames = new List<(byte[] Y, byte[] U, byte[] V, bool Key)>();
                for (int f = 0; f < 3; f++)
                {
                    byte[] y = Av1SmoothPan(w, h, 1, f), u = Av1SmoothPan(cw, ch, 2, f), v = Av1SmoothPan(cw, ch, 2, f + 40);
                    int from = f == 0 ? 0 : 64, to = f == 0 ? int.MaxValue : 192;
                    if (f != 1)
                        for (int r = from; r < Math.Min(h, to); r++)
                            for (int c = from; c < Math.Min(w, to); c++) y[r * w + c] = FilterIntraPicture(c, r);
                    frames.Add((y, u, v, f < 2));
                }
                var bytes = new int[2, 3];
                var luma = new double[2, 3];
                var cells = new int[2, 3];
                for (int on = 0; on < 2; on++)
                {
                    using var enc = new Av1InterFrameEncoderGpu(acc) { Cdef = true, FilterIntra = on != 0 };
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    for (int f = 0; f < 3; f++)
                    {
                        var (y, u, v, isKey) = frames[f];
                        units.Add(isKey ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                        int[] byMode = await enc.CountFilterIntraCellsAsync();
                        cells[on, f] = byMode.Sum();
                        if (on != 0) for (int k = 0; k < 5; k++) chosen[k] += byMode[k];
                        recons.Add(await enc.ReadReconAsync());
                        bytes[on, f] = units[f].Length;
                        luma[on, f] = LumaMae(recons[f], y, w, h);
                    }
                    string which = $"{name}, filter intra {(on != 0 ? "on" : "off")}";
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
                string Part(int f) => $"{bytes[0, f]} -> {bytes[1, f]} B (luma MAE {luma[0, f]:F3} -> {luma[1, f]:F3}, {cells[1, f]} filtered cells)";
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, filter intra off -> on: key frame of rings {Part(0)}; smooth key frame {Part(1)}; " +
                    $"inter frame with an object of rings {Part(2)}; ffmpeg {FfmpegVerdict(failures, name)}");
                for (int f = 0; f < 3; f++)
                    if (cells[0, f] != 0) failures.Add($"{name}, frame {f}: {cells[0, f]} filtered cells with filter intra off");
                if (w * h < 1000) continue;   // tiny pictures: only that every decoder agrees
                foreach (int f in new[] { 0, 2 })
                    if (cells[1, f] == 0) failures.Add($"{name}, frame {f}: filter intra was never chosen");
                for (int f = 0; f < 3; f++)
                    if (bytes[1, f] > bytes[0, f] * 1.005 + 8 || luma[1, f] > luma[0, f] * 1.02 + 0.01) failures.Add($"{name}, frame {f}: filter intra makes it worse: {Part(f)}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: cells by filter: DC {chosen[0]}, V {chosen[1]}, H {chosen[2]}, D157 {chosen[3]}, PAETH {chosen[4]}");
            for (int k = 0; k < 5; k++)
                if (chosen[k] == 0) failures.Add($"filter {k} was never chosen: its taps and its symbol are untested");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

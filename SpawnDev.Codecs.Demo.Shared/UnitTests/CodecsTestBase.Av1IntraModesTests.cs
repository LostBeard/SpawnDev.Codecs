// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The intra modes of AV1 intra blocks in inter frames (V, H, the directional modes but D203, smooth and Paeth beside DC): a panning
// picture in which a striped object appears (vertical, horizontal and both diagonal stripes, a quarter each), so the blocks inside it
// predict well from the stripes reconstructed above, to the left and above right of them. With every mode the frame must cost fewer
// bytes or come out closer to the source than with DC alone (IntraModes = false), and every decoder must get the encoder's
// reconstruction. The second size has several tiles and 8x8 blocks at its right and bottom edges.

using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A plane of <see cref="Av1SmoothPan"/> with, from frame 1 on, a box of four striped quarters over it (in luma pixels / <paramref name="sub"/>).</summary>
    private static byte[] Av1PanWithStripes(int w, int h, double scale, int f, int phase, int sub, int low, int high)
    {
        var plane = Av1SmoothPan(w, h, scale, f + phase);
        if (f == 0) return plane;
        int left = w * sub / 3 / sub, top = h / 4, size = 128 / sub, half = size / 2, period = 12 / sub;
        for (int r = top; r < Math.Min(h, top + size); r++)
            for (int c = left; c < Math.Min(w, left + size); c++)
            {
                int y = r - top, x = c - left;
                int t = y < half ? (x < half ? x : y) : (x < half ? x + y : x - y + size);   // vertical, horizontal, two diagonals
                double wave = 0.5 + 0.5 * Math.Cos(2 * Math.PI * t / period);
                plane[r * w + c] = (byte)Math.Round(low + (high - low) * wave);
            }
        return plane;
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_IntraModes_BeatDc()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            using var dec = new Av1DecoderGpu(acc);
            const int frames = 2;
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 60), (352, 288, 140), (834, 470, 100) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q}, {tiles.TileCount} tiles";
                var appears = new int[2];
                var appearsError = new double[2];
                var intra = new int[2];
                for (int mode = 0; mode < 2; mode++)
                {
                    inter.IntraModes = mode == 1;
                    byte[] Y(int f) => Av1PanWithStripes(w, h, 1, f, 0, 1, 40, 220);
                    byte[] U(int f) => Av1PanWithStripes(cw, ch, 2, f, 0, 2, 70, 170);
                    byte[] V(int f) => Av1PanWithStripes(cw, ch, 2, f, 40, 2, 90, 190);
                    var units = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) };
                    var recons = new List<byte[]> { await key.ReadReconAsync() };
                    inter.SetReference(key.ReconView, w, h, q, tiles);
                    for (int f = 1; f <= frames; f++)
                    {
                        units.Add(await inter.EncodeFrameAsync(Y(f), U(f), V(f), w, h, q, tiles));
                        recons.Add(await inter.ReadReconAsync());
                        if (f != 1) continue;
                        appears[mode] = units[^1].Length;
                        appearsError[mode] = LumaMae(recons[^1], Y(f), w, h);
                        intra[mode] = inter.LastIntraPositions;
                    }
                    for (int i = 0; i < units.Count; i++)
                    {
                        var f = await dec.DecodePacketAsync(units[i]);
                        if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"{name} intra modes {mode == 1}, frame {i}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != units.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                        for (int i = 0; i < decoded.Count; i++)
                            if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{name} intra modes {mode == 1}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, a striped object appears ({intra[1]} intra positions): DC only {appears[0]} B (luma MAE {appearsError[0]:F3}), " +
                    $"every mode {appears[1]} B ({appearsError[1]:F3}); ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                if (intra[1] < 20) failures.Add($"{name}: {intra[1]} intra positions where the object appears, it covers about 64");
                bool notWorse = appears[1] <= appears[0] * 1.02 && appearsError[1] <= appearsError[0] + 0.02;
                bool better = appears[1] < appears[0] * 0.97 || appearsError[1] < appearsError[0] - 0.05;
                if (!notWorse || !better) failures.Add($"{name}: every mode {appears[1]} B at MAE {appearsError[1]:F3}, DC only {appears[0]} B at {appearsError[0]:F3}");
            }
            inter.IntraModes = true;
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

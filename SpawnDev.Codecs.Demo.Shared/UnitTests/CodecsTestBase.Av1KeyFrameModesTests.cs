// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Key frames from the inter frame encoder (Av1InterFrameEncoderGpu.EncodeKeyFrameAsync): every block intra with every intra mode and
// the transform types of the modes, skipped where nothing is coded, the loop filter and CDEF; against Av1KeyframeEncoderGpu (DC only,
// with its loop filter and CDEF). A striped picture must cost fewer bytes or come out closer to the source, a smooth one no worse, and
// every decoder must get the encoder's reconstruction of the key frame and of two inter frames on it, at sizes with 8x8 edge blocks,
// several tiles, and a single pixel.

using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_KeyFrames_EveryIntraMode()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc) { LoopFilter = true, Cdef = true };
            using var inter = new Av1InterFrameEncoderGpu(acc) { Cdef = true };
            using var dec = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q, striped) in new[]
            {
                (352, 288, 60, true), (352, 288, 140, true), (834, 470, 100, true), (352, 288, 100, false), (17, 33, 48, true), (1, 1, 48, true),
            })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q} {(striped ? "striped" : "smooth")}, {tiles.TileCount} tiles";
                // frame f of the picture: striped from the start, or the smooth pan alone
                byte[] Y(int f) => striped ? Av1PanWithStripes(w, h, 1, f + 1, 0, 1, 40, 220) : Av1SmoothPan(w, h, 1, f);
                byte[] U(int f) => striped ? Av1PanWithStripes(cw, ch, 2, f + 1, 0, 2, 70, 170) : Av1SmoothPan(cw, ch, 2, f);
                byte[] V(int f) => striped ? Av1PanWithStripes(cw, ch, 2, f + 1, 40, 2, 90, 190) : Av1SmoothPan(cw, ch, 2, f + 40);

                byte[] dcUnit = await key.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q);
                double dcError = LumaMae(await key.ReadReconAsync(), Y(0), w, h);

                var units = new List<byte[]> { await inter.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q, tiles) };
                var recons = new List<byte[]> { await inter.ReadReconAsync() };
                double keyError = LumaMae(recons[0], Y(0), w, h);
                for (int f = 1; f <= 2; f++)
                {
                    units.Add(await inter.EncodeFrameAsync(Y(f), U(f), V(f), w, h, q, tiles));
                    recons.Add(await inter.ReadReconAsync());
                }
                for (int i = 0; i < units.Count; i++)
                {
                    var f = await dec.DecodePacketAsync(units[i]);
                    if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"{name}, frame {i}: decodes to another picture than the encoder's reconstruction");
                }
                if (FfmpegOracle.IsAvailable())
                {
                    var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                    if (decoded.Count != units.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                    for (int i = 0; i < decoded.Count; i++)
                        if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{name}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame DC only {dcUnit.Length} B (luma MAE {dcError:F3}), every mode {units[0].Length} B ({keyError:F3}); " +
                    $"inter frames on it {units[1].Length} / {units[2].Length} B; ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                if (w * h < 1000) continue;   // tiny pictures: only that every decoder agrees
                bool notWorse = units[0].Length <= dcUnit.Length * 1.02 && keyError <= dcError + 0.02;
                bool better = units[0].Length < dcUnit.Length * 0.97 || keyError < dcError - 0.05;
                if (!notWorse || (striped && !better))
                    failures.Add($"{name}: every mode {units[0].Length} B at MAE {keyError:F3}, DC only {dcUnit.Length} B at {dcError:F3}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    /// <summary>
    /// Ablation of the key frame gap above (runs only with AV1_KF_ABLATION=1): the inter encoder's key frame with DC only and no filters
    /// must reconstruct exactly as Av1KeyframeEncoderGpu without filters (same predictor, transform, quantizer); then each part (filters,
    /// modes) is added alone, so the [report] lines name the part that costs bytes or error.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Diag_Av1InterFrameEncoder_KeyFrameAblation()
    {
        if (Environment.GetEnvironmentVariable("AV1_KF_ABLATION") != "1") throw new UnsupportedTestException("AV1_KF_ABLATION=1 runs it");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            foreach (var (w, h, q, striped) in new[] { (352, 288, 100, false), (352, 288, 60, true) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                byte[] y = striped ? Av1PanWithStripes(w, h, 1, 1, 0, 1, 40, 220) : Av1SmoothPan(w, h, 1, 0);
                byte[] u = striped ? Av1PanWithStripes(cw, ch, 2, 1, 0, 2, 70, 170) : Av1SmoothPan(cw, ch, 2, 0);
                byte[] v = striped ? Av1PanWithStripes(cw, ch, 2, 1, 40, 2, 90, 190) : Av1SmoothPan(cw, ch, 2, 40);
                string name = $"{w}x{h} q{q} {(striped ? "striped" : "smooth")}";
                byte[]? keyPlainRecon = null;
                foreach (bool filters in new[] { false, true })
                {
                    using var key = new Av1KeyframeEncoderGpu(acc) { LoopFilter = filters, Cdef = filters };
                    var tiles = key.GetTileLayout(w, h);
                    byte[] keyUnit = await key.EncodeKeyFrameAsync(y, u, v, w, h, q);
                    byte[] keyRecon = await key.ReadReconAsync();
                    if (!filters) keyPlainRecon = keyRecon;
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: Av1KeyframeEncoderGpu filters {(filters ? "on" : "off")}: {keyUnit.Length} B, luma MAE {LumaMae(keyRecon, y, w, h):F3}" +
                        (filters ? $", levels {key.LastFilterLevels}" : ""));
                    // DC only, then every mode at each intra lambda divisor (AV1_KF_LAMBDAS, comma separated; the encoder's default alone without it)
                    int[] divisors = (Environment.GetEnvironmentVariable("AV1_KF_LAMBDAS") ?? Av1InterFrameEncoderGpu.DefaultIntraLambdaDivisor.ToString()).Split(',').Select(int.Parse).ToArray();
                    foreach (int divisor in new[] { 0 }.Concat(divisors))
                    {
                        bool modes = divisor != 0;
                        using var inter = new Av1InterFrameEncoderGpu(acc) { Cdef = filters, IntraModes = modes, LoopFilterLevel = filters ? null : 0 };
                        if (modes) inter.IntraLambdaDivisor = divisor;
                        byte[] unit = await inter.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles);
                        byte[] recon = await inter.ReadReconAsync();
                        string same = recon.AsSpan().SequenceEqual(keyRecon) ? "SAME reconstruction as the key encoder" : $"{Differing(recon, keyRecon)} samples differ from the key encoder's";
                        Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: inter encoder key frame, filters {(filters ? "on" : "off")}, {(modes ? $"every mode, lambda qAc^2 / {divisor}" : "DC only")}: " +
                            $"{unit.Length} B, luma MAE {LumaMae(recon, y, w, h):F3}, {same}" + (filters ? $", levels {inter.LastFilterLevels}" : ""));
                        if (!filters && !modes && !recon.AsSpan().SequenceEqual(keyPlainRecon!))
                            failures.Add($"{name}: DC only without filters reconstructs differently from Av1KeyframeEncoderGpu ({Differing(recon, keyPlainRecon!)} samples)");
                    }
                }
            }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }

        static int Differing(byte[] a, byte[] b)
        {
            int n = Math.Abs(a.Length - b.Length);
            for (int i = 0; i < Math.Min(a.Length, b.Length); i++) if (a[i] != b[i]) n++;
            return n;
        }
    }
}

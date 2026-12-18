// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// CDEF in the AV1 encoders (after the loop filter, key and inter frames): with the strengths the encoder picks, frames must come out
// no further from the source than without it and closer at coarse quantizers, a picture that stands still (its units all skipped)
// must not drift, and every decoder must get the encoder's reconstruction, also at fixed strong strengths, at a picture size with
// 8x8 edge blocks and with several tiles.

using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1Encoder_Cdef_CloserToTheSource()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc) { LoopFilter = true };
            using var inter = new Av1InterFrameEncoderGpu(acc);
            using var dec = new Av1DecoderGpu(acc);
            const int frames = 6;
            var strong = new Av1CdefChoice(Av1CdefChoice.DampingFor(140), 12, 4, 9, 2);
            var failures = new List<string>();
            // moving or standing still; 354x290 has 8x8 blocks at its right and bottom edges
            foreach (var (w, h, q, moves, superblocks) in new[]
            {
                (354, 290, 60, true, 1), (354, 290, 140, true, 1), (354, 290, 220, true, 1), (354, 290, 140, false, 1), (354, 290, 140, true, 4),
            })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                key.TileSizeSuperblocks = superblocks;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q} {(moves ? "moving" : "still")}, {tiles.TileCount} tiles";
                var bytes = new long[3];
                var keyBytes = new int[3];
                var keyErrors = new double[3];
                var errors = new double[3];
                string picked = "";
                double firstError = 0, lastError = 0;
                for (int mode = 0; mode < 3; mode++)   // no CDEF, the encoder's strengths, fixed strong strengths
                {
                    key.Cdef = inter.Cdef = mode > 0;
                    inter.CdefStrengths = mode == 2 ? strong : null;
                    byte[] Y(int f) => Av1SmoothPan(w, h, 1, moves ? f : 0);
                    byte[] U(int f) => Av1SmoothPan(cw, ch, 2, moves ? f : 0);
                    byte[] V(int f) => Av1SmoothPan(cw, ch, 2, moves ? f + 40 : 40);
                    var units = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) };
                    keyBytes[mode] = units[0].Length;
                    var recons = new List<byte[]> { await key.ReadReconAsync() };
                    keyErrors[mode] = LumaMae(recons[0], Y(0), w, h);
                    if (mode == 1) picked = Describe(key.LastCdef) + " key";
                    inter.SetReference(key.ReconView, w, h, q, tiles);
                    for (int f = 1; f <= frames; f++)
                    {
                        units.Add(await inter.EncodeFrameAsync(Y(f), U(f), V(f), w, h, q, tiles));
                        recons.Add(await inter.ReadReconAsync());
                        bytes[mode] += units[^1].Length;
                        double error = LumaMae(recons[^1], Y(f), w, h);
                        errors[mode] += error / frames;
                        if (mode != 1) continue;
                        picked += ", " + Describe(inter.LastCdef);
                        if (f == 1) firstError = error;
                        lastError = error;
                    }
                    for (int i = 0; i < units.Count; i++)
                    {
                        var f = await dec.DecodePacketAsync(units[i]);
                        if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"{name} mode {mode}, frame {i}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != units.Count) failures.Add($"{name} mode {mode}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                        for (int i = 0; i < decoded.Count; i++)
                            if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{name} mode {mode}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame {keyBytes[0]} / {keyBytes[1]} B, luma MAE {keyErrors[0]:F3} / {keyErrors[1]:F3}; " +
                    $"{frames} inter frames: no CDEF {bytes[0]} B (MAE {errors[0]:F3}), picked {bytes[1]} B ({errors[1]:F3}; Y pri/sec, UV pri/sec: {picked}), " +
                    $"strong {bytes[2]} B ({errors[2]:F3})" + (moves ? "" : $"; first / last frame {firstError:F3} / {lastError:F3}") +
                    $"; ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                // only the headers differ on the key frame: enable_cdef and 18 bits of parameters
                if (Math.Abs(keyBytes[1] - keyBytes[0]) > 3) failures.Add($"{name}: the key frame takes {keyBytes[1]} bytes with CDEF, {keyBytes[0]} without; only its headers differ");
                if (keyErrors[1] > keyErrors[0] + 0.005) failures.Add($"{name}: the key frame's luma error is {keyErrors[1]:F3} with CDEF, {keyErrors[0]:F3} without");
                if (errors[1] > errors[0] + 0.02) failures.Add($"{name}: luma error {errors[1]:F3} with CDEF, {errors[0]:F3} without");
                if (moves && q >= 140 && errors[1] >= errors[0]) failures.Add($"{name}: CDEF does not help ({errors[1]:F3} / {errors[0]:F3})");
                if (!moves && lastError > firstError + 0.05) failures.Add($"{name}: the still picture drifts away from its source, {firstError:F3} -> {lastError:F3}");
                if (moves && bytes[1] > bytes[0] * 1.03) failures.Add($"{name}: {bytes[1]} bytes with CDEF, {bytes[0]} without");
            }
            key.Cdef = inter.Cdef = false;
            inter.CdefStrengths = null;
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }

        static string Describe(Av1CdefChoice? c) => c is Av1CdefChoice p ? $"{p.YPri}/{p.YSec} {p.UvPri}/{p.UvSec}" : "off";
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The loop filter of AV1 inter frames: with the levels the encoder picks, coarse frames of a moving picture must come out closer to
// the source than without the filter, a picture that stands still must not lose detail frame by frame, and every decoder must get the
// encoder's (filtered) reconstruction, also at a fixed high level, at a picture size with 8x8 edge blocks and several tiles.

using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_LoopFilter_CloserToTheSource()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            using var dec = new Av1DecoderGpu(acc);
            const int frames = 6;
            var failures = new List<string>();
            // moving, then standing still; 354x290 has 8x8 blocks at its right and bottom edges
            foreach (var (w, h, q, moves) in new[] { (354, 290, 60, true), (354, 290, 140, true), (354, 290, 220, true), (354, 290, 140, false) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q} {(moves ? "moving" : "still")}";
                var bytes = new long[3];
                long keyBytes = 0;
                var errors = new double[3];
                string picked = "";
                double firstError = 0, lastError = 0;
                for (int mode = 0; mode < 3; mode++)   // no filter, the encoder's choice, a fixed high level
                {
                    if (mode == 2 && !moves) continue;
                    inter.LoopFilterLevel = mode == 0 ? 0 : mode == 1 ? null : 40;
                    byte[] Y(int f) => Av1SmoothPan(w, h, 1, moves ? f : 0);
                    byte[] U(int f) => Av1SmoothPan(cw, ch, 2, moves ? f : 0);
                    byte[] V(int f) => Av1SmoothPan(cw, ch, 2, moves ? f + 40 : 40);
                    var units = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) };
                    keyBytes = units[0].Length;
                    var recons = new List<byte[]> { await key.ReadReconAsync() };
                    inter.SetReference(key.ReconView, w, h, q, tiles);
                    for (int f = 1; f <= frames; f++)
                    {
                        units.Add(await inter.EncodeFrameAsync(Y(f), U(f), V(f), w, h, q, tiles));
                        recons.Add(await inter.ReadReconAsync());
                        bytes[mode] += units[^1].Length;
                        double error = LumaMae(recons[^1], Y(f), w, h);
                        errors[mode] += error / frames;
                        if (mode != 1) continue;
                        picked += (f > 1 ? ", " : "") + $"{inter.LastFilterLevels.Luma}/{inter.LastFilterLevels.Chroma}";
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
                        if (decoded.Count != units.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                        for (int i = 0; i < decoded.Count; i++)
                            if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{name} mode {mode}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                // what the filter is worth: the bytes that reach its quality without it, through a finer quantizer (the key frame
                // included), interpolated between the last quantizer that is worse and the first that is not
                long equalBytes = keyBytes + bytes[0], worseBytes = equalBytes;
                double equalError = errors[0], worseError = equalError;
                int equalQ = q;
                inter.LoopFilterLevel = 0;
                while (equalError > errors[1] && equalQ > 8)
                {
                    (worseBytes, worseError) = (equalBytes, equalError);
                    equalQ -= Math.Max(2, q / 28);
                    byte[] Y(int f) => Av1SmoothPan(w, h, 1, moves ? f : 0);
                    byte[] U(int f) => Av1SmoothPan(cw, ch, 2, moves ? f : 0);
                    byte[] V(int f) => Av1SmoothPan(cw, ch, 2, moves ? f + 40 : 40);
                    equalBytes = (await key.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, equalQ)).Length;
                    inter.SetReference(key.ReconView, w, h, equalQ, tiles);
                    equalError = 0;
                    for (int f = 1; f <= frames; f++)
                    {
                        equalBytes += (await inter.EncodeFrameAsync(Y(f), U(f), V(f), w, h, equalQ, tiles)).Length;
                        equalError += LumaMae(await inter.ReadReconAsync(), Y(f), w, h) / frames;
                    }
                }
                long total = keyBytes + bytes[1];
                double share = worseError > equalError ? (worseError - errors[1]) / (worseError - equalError) : 1;
                equalBytes = (long)(worseBytes + share * (equalBytes - worseBytes));
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: with the filter {total} B in all (MAE {errors[1]:F2}); the same quality without it: {equalBytes} B, just above q{equalQ}");
                if (total > equalBytes) failures.Add($"{name}: {total} bytes with the filter, a finer quantizer reaches its quality in {equalBytes}");
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {frames} frames: no filter {bytes[0]} B (luma MAE {errors[0]:F2}), picked levels {bytes[1]} B ({errors[1]:F2}; luma/chroma {picked})" +
                    (moves ? $", level 40 {bytes[2]} B ({errors[2]:F2})" : $", error of the first / last frame {firstError:F2} / {lastError:F2}") + $"; ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                if (errors[1] > errors[0] + 0.02) failures.Add($"{name}: luma error {errors[1]:F2} with the filter, {errors[0]:F2} without");
                if (moves && q >= 140 && errors[1] >= errors[0]) failures.Add($"{name}: the filter does not help ({errors[1]:F3} / {errors[0]:F3})");
                if (!moves && lastError > firstError + 0.05) failures.Add($"{name}: the still picture drifts away from its source, {firstError:F2} -> {lastError:F2}");
                if (moves && bytes[1] > bytes[0] * 1.03) failures.Add($"{name}: {bytes[1]} bytes with the filter, {bytes[0]} without");
            }
            inter.LoopFilterLevel = null;
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The loop filter of key frames: the same coded picture (only the header's filter fields differ), shown closer to the source, as
    /// every decoder gets it; and six inter frames on top of it, against the same frames on the unfiltered key frame.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1KeyframeEncoderGpu_LoopFilter_CloserToTheSource()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            using var dec = new Av1DecoderGpu(acc);
            const int frames = 6;
            var failures = new List<string>();
            foreach (var (w, h, q, superblocks) in new[] { (354, 290, 60, 1), (354, 290, 140, 1), (354, 290, 220, 1), (354, 290, 140, 4), (64, 64, 140, 1) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                key.TileSizeSuperblocks = superblocks;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q}, {tiles.TileCount} tiles";
                var keyBytes = new int[2];
                var total = new long[2];
                var keyError = new double[2];
                var error = new double[2];
                var levels = (Luma: 0, Chroma: 0);
                for (int mode = 0; mode < 2; mode++)
                {
                    key.LoopFilter = mode == 1;
                    byte[] Y(int f) => Av1SmoothPan(w, h, 1, f);
                    byte[] U(int f) => Av1SmoothPan(cw, ch, 2, f);
                    byte[] V(int f) => Av1SmoothPan(cw, ch, 2, f + 40);
                    var units = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) };
                    var recons = new List<byte[]> { await key.ReadReconAsync() };
                    if (mode == 1) levels = key.LastFilterLevels;
                    keyBytes[mode] = units[0].Length;
                    keyError[mode] = LumaMae(recons[0], Y(0), w, h);
                    inter.SetReference(key.ReconView, w, h, q, tiles);
                    total[mode] = units[0].Length;
                    for (int f = 1; f <= frames; f++)
                    {
                        units.Add(await inter.EncodeFrameAsync(Y(f), U(f), V(f), w, h, q, tiles));
                        recons.Add(await inter.ReadReconAsync());
                        total[mode] += units[^1].Length;
                        error[mode] += LumaMae(recons[^1], Y(f), w, h) / frames;
                    }
                    for (int i = 0; i < units.Count; i++)
                    {
                        var f = await dec.DecodePacketAsync(units[i]);
                        if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"{name} filter {mode == 1}, frame {i}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != units.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                        for (int i = 0; i < decoded.Count; i++)
                            if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{name} filter {mode == 1}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame {keyBytes[0]} / {keyBytes[1]} B, luma MAE {keyError[0]:F2} without, {keyError[1]:F2} with the filter (levels {levels.Luma}/{levels.Chroma}); " +
                    $"with {frames} inter frames {total[0]} / {total[1]} B, MAE {error[0]:F2} / {error[1]:F2}; ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                if (Math.Abs(keyBytes[1] - keyBytes[0]) > 2) failures.Add($"{name}: the key frame takes {keyBytes[1]} bytes with the filter, {keyBytes[0]} without; only its header differs");
                if (keyError[1] > keyError[0] || (q >= 140 && keyError[1] >= keyError[0])) failures.Add($"{name}: the key frame's luma error is {keyError[1]:F3} with the filter, {keyError[0]:F3} without");
                if (total[1] > total[0] * 1.01 && error[1] > error[0] - 0.01) failures.Add($"{name}: {total[1]} bytes at MAE {error[1]:F2} on the filtered key frame, {total[0]} at {error[0]:F2} on the unfiltered one");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

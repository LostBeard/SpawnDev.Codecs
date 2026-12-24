// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// CDEF in the AV1 encoders (after the loop filter, key and inter frames): with the strengths the encoder picks, frames must come out
// no further from the source than without it and closer at coarse quantizers, a picture that stands still (its units all skipped)
// must not drift, and every decoder must get the encoder's reconstruction, also at fixed strong strengths, at a picture size with
// 8x8 edge blocks and with several tiles.

using SpawnDev.Codecs.Video;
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
                    $"; ffmpeg {FfmpegVerdict(failures, name)}");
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

    /// <summary>
    /// Several CDEF strength sets a frame, one of them for each 64x64 unit: every frame decodes to the encoder's reconstruction, in our decoder and in ffmpeg's, in several formats and with the
    /// tools of files; frames have more than one set and units take different ones; a frame that is taken back is coded again as it was; and a key frame without loop restoration, whose
    /// picture before CDEF is the same either way, is no farther from its source than with one set.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_CdefSets_DecodeToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Unrestored() => new(acc)
            {
                Cdef = true, FilterIntra = true, IntraEdgeFilter = true, AdaptProbabilities = true, IntraPrices = true, SmallBlocks = true, LargeBlocks = true, LargeTransforms = true, Intra4x4 = true,
            };
            Av1InterFrameEncoderGpu Plain() => new(acc) { Cdef = true };   // fixed probabilities, 16x16 blocks
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), wide = new(Chroma: ChromaSampling.Yuv422), grey = new(Monochrome: true);
            foreach (var (name, w, h, q, frames, make, format, most) in new (string, int, int, int, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat, int[])[]
            {
                ("no restoration", 352, 288, 120, 4, Unrestored, default, new[] { 2, 4, 8 }),
                ("files' tools", 330, 190, 180, 4, Files, default, new[] { 8 }),
                ("fixed probabilities", 208, 146, 90, 3, Plain, default, new[] { 8 }),
                ("4:4:4, 10 bits", 208, 146, 140, 3, Files, deep, new[] { 4 }),
                ("4:2:2", 208, 146, 140, 3, Files, wide, new[] { 8 }),
                ("grey only", 208, 146, 140, 3, Files, grey, new[] { 8 }),
                ("lossless", 176, 144, 0, 2, Files, default, new[] { 8 }),
            })
            {
                string what = $"{w}x{h} q{q}, {name}";
                try
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    long keyError = 0;
                    string report = "";
                    foreach (int sets in most.Prepend(1))
                    {
                        using var enc = make();
                        enc.CdefSets = sets;
                        enc.Format = format;
                        using var dec = new Av1DecoderGpu(acc);
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        int severalSets = 0, differentUnits = 0;
                        for (int f = 0; f < frames; f++)
                        {
                            var (y, u, v) = Av1ReferencePicture(Av1AreasSample, w, h, f, format);
                            byte[] unit = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            if (f == 1)
                            {
                                enc.UndoFrame();
                                if (!(await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).AsSpan().SequenceEqual(unit)) failures.Add($"{what}, {sets} sets: frame {f}, taken back, is coded another way");
                            }
                            units.Add(unit);
                            recons.Add(await enc.ReadReconAsync());
                            int[] taken = await enc.CountCdefSetsAsync();
                            if (taken.Length > sets) failures.Add($"{what}, {sets} sets: frame {f} has {taken.Length}");
                            if (taken.Length > 1) severalSets++;
                            if (taken.Count(n => n > 0) > 1) differentUnits++;
                            if (f > 0 || format.BitDepth > 8 || enc.Restoration) continue;
                            long error = SquaredError(y, recons[0][..y.Length]) + SquaredError(u, recons[0][y.Length..(y.Length + u.Length)]) + SquaredError(v, recons[0][(y.Length + u.Length)..]);
                            if (sets == 1) keyError = error;
                            else if (error > keyError) failures.Add($"{what}, {sets} sets: the key frame's squared error is {error}, {keyError} with one");
                            report += $"; key frame error {error}";
                        }
                        report += $"; {sets} sets: {units.Sum(x => x.Length)} B, {severalSets} frames with several, {differentUnits} whose units differ, last {enc.LastCdef?.Sets.Length}";
                        if (sets > 1 & q > 0 && differentUnits == 0) failures.Add($"{what}, {sets} sets: no frame's units take different ones");
                        if (q == 0 & severalSets > 0) failures.Add($"{what}: a lossless frame has CDEF strengths");
                        for (int f = 0; f < frames; f++)
                        {
                            var decoded = await dec.DecodePacketAsync(units[f]);
                            if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{what}, {sets} sets, frame {f}: decodes to another picture than the encoder's reconstruction");
                        }
                        if (!FfmpegOracle.IsAvailable()) continue;
                        string pixels = format.Monochrome ? "gray" : format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : format.Chroma == ChromaSampling.Yuv422 ? "yuv422p" : "yuv420p";
                        var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, format.Monochrome ? w * h : recons[0].Length);
                        if (shown.Count != frames) failures.Add($"{what}, {sets} sets: ffmpeg decodes {shown.Count} of {frames} frames");
                        for (int f = 0; f < Math.Min(shown.Count, frames); f++)
                            if (!recons[f].AsSpan(0, shown[f].Length).SequenceEqual(shown[f])) failures.Add($"{what}, {sets} sets, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {what}{report}");
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

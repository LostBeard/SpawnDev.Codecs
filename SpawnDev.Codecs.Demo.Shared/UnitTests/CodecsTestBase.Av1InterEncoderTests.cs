// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AV1 inter frame encoder, milestone M1 (Plans/PLAN-Encoders-Full-Coverage.md): inter frames whose blocks are all skipped
// GLOBALMV on LAST_FRAME show their reference again. A key frame of Av1KeyframeEncoderGpu and three such frames decode to four
// pictures, each byte for byte the key frame's reconstruction: in Av1DecoderGpu on every backend, and in ffmpeg (an independent
// decoder) on desktop. The sizes cover pictures smaller than a block, 8x8 blocks at the edges and many tiles (832x480).
//
// Milestones M2 and M3: whole-pixel motion and the residual. A picture that pans by an odd number of pixels (so the 4:2:0 chroma
// moves by half pixels, through the interpolation filter) is coded as a key frame and motion frames. Both decoders must give
// the encoder's own reconstruction of every frame, the search must find the pan, and the pictures must be as near to their
// sources as the key frame is to its own.
//
// Milestone M4, sub-pixel motion and neighbours' vectors: a smooth picture that pans by (2.25, -1.5) pixels a frame. The search
// must find that quarter-pixel vector, and its frames must be smaller than with whole-pixel motion at the same quality.

using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const int Av1RepeatFrames = 3;

    /// <summary>A key frame and <see cref="Av1RepeatFrames"/> repeat frames: the temporal units and the key frame's reconstruction.</summary>
    private static async Task<(List<byte[]> Units, byte[] Recon)> EncodeAv1RepeatAsync(
        Av1KeyframeEncoderGpu key, Av1InterFrameEncoderGpu inter, int w, int h, int q, int seed)
    {
        var (y, u, v) = Av1EdgeTestPicture(w, h, seed);
        var units = new List<byte[]> { await key.EncodeKeyFrameAsync(y, u, v, w, h, q) };
        byte[] recon = await key.ReadReconAsync();
        for (int i = 0; i < Av1RepeatFrames; i++) units.Add(await inter.EncodeRepeatFrameAsync(w, h, q, key.GetTileLayout(w, h)));
        return (units, recon);
    }

    private static IEnumerable<(int w, int h, int q)> Av1RepeatCases()
    {
        foreach (var (w, h) in Av1EdgeSizes) yield return (w, h, 48);
        yield return (128, 64, 10);    // every coefficient q context row (the mode CDFs are the same in each)
        yield return (128, 64, 120);
        yield return (832, 480, 200);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_RepeatFrames_DecodeToTheKeyFrame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            int pictures = 0, seed = 500;
            foreach (var (w, h, q) in Av1RepeatCases())
            {
                var (units, recon) = await EncodeAv1RepeatAsync(key, inter, w, h, q, ++seed);
                using var dec = new Av1DecoderGpu(acc);
                for (int i = 0; i < units.Count; i++)
                {
                    Av1VideoFrame? f;
                    try { f = await dec.DecodePacketAsync(units[i]); }
                    catch (Exception e) when (e is InvalidDataException or NotSupportedException)
                    {
                        failures.Add($"{w}x{h} q{q} frame {i} ({units[i].Length} B): {e.Message}");
                        break;
                    }
                    if (f == null) { failures.Add($"{w}x{h} q{q} frame {i}: no picture"); continue; }
                    if (!f.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"{w}x{h} q{q} frame {i}: differs from the key frame's reconstruction");
                    pictures++;
                }
            }
            Console.WriteLine($"{acc.AcceleratorType}: {pictures} pictures == the key frame's reconstruction");
            True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(30)));
            True(pictures == Av1RepeatCases().Count() * (1 + Av1RepeatFrames), $"{pictures} pictures compared");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,DesktopOnly")]
    public async Task Av1InterFrameEncoder_RepeatFrames_FfmpegDecodesTheKeyFrame()
    {
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            int seed = 600;
            foreach (var (w, h, q) in Av1RepeatCases())
            {
                var (units, recon) = await EncodeAv1RepeatAsync(key, inter, w, h, q, ++seed);
                string tag = $"{w}x{h} q{q}";
                List<byte[]> decoded;
                try { decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(u => u).ToArray(), ".obu", w, h); }
                catch (Exception e) { failures.Add($"{tag}: ffmpeg: {e.Message}"); continue; }
                if (decoded.Count != units.Count) failures.Add($"{tag}: ffmpeg decoded {decoded.Count} frames, expected {units.Count}");
                for (int i = 0; i < decoded.Count; i++)
                    if (!decoded[i].AsSpan().SequenceEqual(recon)) failures.Add($"{tag} frame {i}: ffmpeg differs from the key frame's reconstruction");
                report.Add($"{tag}: {units[0].Length} + {units[1].Length} B");
            }
            Console.WriteLine($"{acc.AcceleratorType}: AV1 key + repeat frames decoded by ffmpeg: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private const int Av1PanX = 5, Av1PanY = -3, Av1PanFrames = 4;

    /// <summary>The luma of frame <paramref name="f"/> of the panning picture: frame f at (x, y) is frame f - 1 at (x + 5, y - 3).</summary>
    private static byte[] Av1PanLuma(int w, int h, int seed, int f)
    {
        var y = new byte[w * h];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
                y[r * w + c] = Av1EdgeTexel(c + f * Av1PanX + 64, r + f * Av1PanY + 64, seed);
        return y;
    }

    /// <summary>The panning picture as a key frame and <see cref="Av1PanFrames"/> motion frames: temporal units, the encoder's
    /// reconstructions, and how many of the 16x16 positions got the pan's vector (within a quarter pixel) in each motion frame.</summary>
    private static async Task<(List<byte[]> Units, List<byte[]> Recons, List<(int Pan, int All)> Motion)> EncodeAv1PanAsync(
        Av1KeyframeEncoderGpu key, Av1InterFrameEncoderGpu inter, int w, int h, int q, int seed)
    {
        var (_, u, v) = Av1EdgeTestPicture(w, h, seed);   // chroma that does not move: all of its change is residual
        var tiles = key.GetTileLayout(w, h);
        var units = new List<byte[]> { await key.EncodeKeyFrameAsync(Av1PanLuma(w, h, seed, 0), u, v, w, h, q) };
        var recons = new List<byte[]> { await key.ReadReconAsync() };
        var motion = new List<(int, int)>();
        inter.SetReference(key.ReconView, w, h, q, tiles);
        for (int f = 1; f <= Av1PanFrames; f++)
        {
            units.Add(await inter.EncodeFrameAsync(Av1PanLuma(w, h, seed, f), u, v, w, h, q, tiles));
            recons.Add(await inter.ReadReconAsync());
            int[] mvs = await inter.ReadMotionAsync();
            // within a quarter pixel: the reference is the coarsely quantized last frame, and a slightly shifted (smoothed) copy of
            // it can be the better match
            motion.Add((mvs.Count(m => Math.Abs(Av1Mv.Col(m) - Av1PanX * 8) <= 2 && Math.Abs(Av1Mv.Row(m) - Av1PanY * 8) <= 2), mvs.Length));
            if (w >= 800) Console.WriteLine($"[report] pan (5, -3), {w}x{h} q{q}, frame {f}: {TopVectors(mvs)}");
        }
        return (units, recons, motion);
    }

    /// <summary>The most frequent motion vectors, in pixels (x, y), with their counts.</summary>
    private static string TopVectors(int[] mvs) => string.Join(", ", mvs.GroupBy(m => m).OrderByDescending(g => g.Count()).Take(6)
        .Select(g => $"({Av1Mv.Col(g.Key) / 8.0}, {Av1Mv.Row(g.Key) / 8.0}) x {g.Count()}"));

    /// <summary>Mean absolute luma difference of two pictures.</summary>
    private static double LumaMae(byte[] a, byte[] b, int w, int h)
    {
        long sad = 0;
        for (int i = 0; i < w * h; i++) sad += Math.Abs(a[i] - b[i]);
        return (double)sad / (w * h);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_PanningPicture_DecodesToTheEncodersReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            int pictures = 0, seed = 700;
            foreach (var (w, h, q) in Av1RepeatCases())
            {
                seed++;
                var (units, recons, motion) = await EncodeAv1PanAsync(key, inter, w, h, q, seed);
                using var dec = new Av1DecoderGpu(acc);
                for (int i = 0; i < units.Count; i++)
                {
                    Av1VideoFrame? f;
                    try { f = await dec.DecodePacketAsync(units[i]); }
                    catch (Exception e) when (e is InvalidDataException or NotSupportedException)
                    {
                        failures.Add($"{w}x{h} q{q} frame {i} ({units[i].Length} B): {e.Message}");
                        break;
                    }
                    if (f == null) { failures.Add($"{w}x{h} q{q} frame {i}: no picture"); continue; }
                    int diff = 0;
                    for (int k = 0; k < recons[i].Length; k++) if (f.Planes[k] != recons[i][k]) diff++;
                    if (diff > 0 || f.Planes.Length != recons[i].Length) failures.Add($"{w}x{h} q{q} frame {i}: {diff} of {recons[i].Length} samples differ from the encoder's reconstruction");
                    pictures++;
                }
                double keyError = LumaMae(recons[0], Av1PanLuma(w, h, seed, 0), w, h);
                for (int i = 1; i < recons.Count; i++)
                {
                    double error = LumaMae(recons[i], Av1PanLuma(w, h, seed, i), w, h);
                    if (error > keyError * 1.25 + 0.5) failures.Add($"{w}x{h} q{q} frame {i}: luma error {error:F2} to its source, the key frame's is {keyError:F2}");
                }
                if (w < 800) continue;
                // a large picture: the search finds the pan (not at the borders the new content comes in from), and the moved
                // reference is a better picture of the source than the reference where it was
                for (int i = 0; i < motion.Count; i++)
                    if (motion[i].Pan < motion[i].All * 8 / 10) failures.Add($"{w}x{h} frame {i + 1}: {motion[i].Pan} of {motion[i].All} blocks have the pan's vector");
                byte[] source = Av1PanLuma(w, h, seed, 1);
                double moved = LumaMae(recons[1], source, w, h), still = LumaMae(recons[0], source, w, h);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h} q{q}: key {units[0].Length} B (luma MAE {keyError:F2}), motion frames {string.Join(" / ", units.Skip(1).Select(x => x.Length))} B, " +
                    $"pan vector in {string.Join(" / ", motion.Select(m => $"{m.Pan} of {m.All}"))} blocks, luma MAE to the source {moved:F2} (reference unmoved {still:F2})");
                if (moved > still / 2) failures.Add($"{w}x{h}: motion compensation leaves a luma error of {moved:F2}, the unmoved reference {still:F2}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(30)));
            True(pictures == Av1RepeatCases().Count() * (1 + Av1PanFrames), $"{pictures} pictures compared");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,DesktopOnly")]
    public async Task Av1InterFrameEncoder_PanningPicture_FfmpegDecodesTheEncodersReconstruction()
    {
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            int seed = 800, pictures = 0;
            foreach (var (w, h, q) in Av1RepeatCases())
            {
                var (units, recons, _) = await EncodeAv1PanAsync(key, inter, w, h, q, ++seed);
                string tag = $"{w}x{h} q{q}";
                List<byte[]> decoded;
                try { decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h); }
                catch (Exception e) { failures.Add($"{tag}: ffmpeg: {e.Message}"); continue; }
                if (decoded.Count != units.Count) failures.Add($"{tag}: ffmpeg decoded {decoded.Count} frames, expected {units.Count}");
                for (int i = 0; i < Math.Min(decoded.Count, recons.Count); i++, pictures++)
                    if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{tag} frame {i}: ffmpeg differs from the encoder's reconstruction");
            }
            Console.WriteLine($"{acc.AcceleratorType}: ffmpeg decoded {pictures} pictures");
            True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A plane of a smooth picture (no period shorter than 14 pixels) at a real-valued position: frame f shows it moved by (2.25, -1.5) pixels.</summary>
    private static byte[] Av1SmoothPan(int w, int h, double scale, int f)
    {
        var y = new byte[w * h];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double px = c * scale + f * 2.25, py = r * scale - f * 1.5;
                double v = 128 + 38 * Math.Sin(px * 0.31 + 0.7 * Math.Sin(py * 0.05)) + 30 * Math.Cos(py * 0.27 + 0.9 * Math.Sin(px * 0.043)) + 22 * Math.Sin(px * 0.13 + py * 0.17);
                y[r * w + c] = (byte)Math.Clamp((int)Math.Round(v), 0, 255);
            }
        return y;
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_SubPixelPan_FindsTheVectorAndCodesLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            const int w = 352, h = 288, q = 60, frames = 3;
            int cw = (w + 1) / 2, ch = (h + 1) / 2, vector = Av1Mv.Make(-12, 18);   // 1/8 pixel: -1.5, 2.25
            var tiles = key.GetTileLayout(w, h);
            var sizes = new long[2];
            var errors = new double[2];
            var failures = new List<string>();
            for (int mode = 0; mode < 2; mode++)
            {
                inter.SubPixelMotion = mode == 1;
                byte[] chromaU(int f) => Av1SmoothPan(cw, ch, 2, f);
                byte[] chromaV(int f) => Av1SmoothPan(cw, ch, 2, f + 40);
                var units = new List<byte[]> { await key.EncodeKeyFrameAsync(Av1SmoothPan(w, h, 1, 0), chromaU(0), chromaV(0), w, h, q) };
                var recons = new List<byte[]> { await key.ReadReconAsync() };
                inter.SetReference(key.ReconView, w, h, q, tiles);
                for (int f = 1; f <= frames; f++)
                {
                    byte[] y = Av1SmoothPan(w, h, 1, f);
                    units.Add(await inter.EncodeFrameAsync(y, chromaU(f), chromaV(f), w, h, q, tiles));
                    recons.Add(await inter.ReadReconAsync());
                    sizes[mode] += units[^1].Length;
                    errors[mode] += LumaMae(recons[^1], y, w, h) / frames;
                    if (mode == 0) continue;
                    int[] mvs = await inter.ReadMotionAsync();
                    int found = mvs.Count(m => m == vector);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: smooth pan (2.25, -1.5), frame {f}: {TopVectors(mvs)}");
                    if (found < mvs.Length * 7 / 10) failures.Add($"frame {f}: {found} of {mvs.Length} blocks have the pan's vector");
                }
                using var dec = new Av1DecoderGpu(acc);
                for (int i = 0; i < units.Count; i++)
                {
                    var f = await dec.DecodePacketAsync(units[i]);
                    if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"sub-pixel {mode == 1}, frame {i}: decodes to another picture than the encoder's reconstruction");
                }
                if (FfmpegOracle.IsAvailable())
                {
                    var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                    if (decoded.Count != units.Count) failures.Add($"ffmpeg decoded {decoded.Count} of {units.Count} frames");
                    for (int i = 0; i < decoded.Count; i++)
                        if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"sub-pixel {mode == 1}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {frames} frames of {w}x{h} q{q}: whole pixels {sizes[0]} B (luma MAE {errors[0]:F2}), quarter pixels {sizes[1]} B ({errors[1]:F2}), ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
            if (sizes[1] * 10 > sizes[0] * 8) failures.Add($"quarter-pixel motion codes {sizes[1]} bytes, whole-pixel {sizes[0]}");
            if (errors[1] > errors[0] + 0.1) failures.Add($"quarter-pixel motion has a luma error of {errors[1]:F2}, whole-pixel {errors[0]:F2}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

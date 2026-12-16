// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AV1 inter frame encoder, milestone M1 (Plans/PLAN-Encoders-Full-Coverage.md): inter frames whose blocks are all skipped
// GLOBALMV on LAST_FRAME show their reference again. A key frame of Av1KeyframeEncoderGpu and three such frames decode to four
// pictures, each byte for byte the key frame's reconstruction: in Av1DecoderGpu on every backend, and in ffmpeg (an independent
// decoder) on desktop. The sizes cover pictures smaller than a block, 8x8 blocks at the edges and many tiles (832x480).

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
}

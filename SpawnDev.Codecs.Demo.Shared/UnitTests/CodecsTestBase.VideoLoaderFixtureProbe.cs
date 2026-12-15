// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Diagnostic (desktop): VideoLoaderGpu against ComfyUI's LoadVideo output for Lore's AV1 fixtures (raw float32 IMAGE dumps,
// _DevComms/2026-12-15-1700-Lore-TO-Geordi-av1-loader-fixtures). LOADER_FIXTURE_DIR=<that folder> runs it: per file, how
// many floats are equal and the largest difference, so the colour conversion can be matched before the fixtures become
// per-frame MD5s in TestData.

using System.IO.Compression;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Probe_VideoLoaderGpu_Av1Fixtures_AgainstComfyUi()
    {
        string? dir = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("LOADER_FIXTURE_DIR");
        if (dir == null) throw new UnsupportedTestException("LOADER_FIXTURE_DIR=<fixtures folder> runs it");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            var files = new (string Name, byte[] File)[]
            {
                ("svt_crf24", ReadEmbedded(Av1VectorPrefix + "svt.cartoon_512x384_16f_crf24.mp4")),
                ("svt_lossless", ReadEmbedded(Av1VectorPrefix + "svt.cartoon_512x384_16f_lossless.mp4")),
                ("comfy_av1_webm_opus", File.ReadAllBytes(Path.Combine(dir, "comfy_av1_webm_opus.webm"))),
                ("comfy_av1_mp4_aac", File.ReadAllBytes(Path.Combine(dir, "comfy_av1_mp4_aac.mp4"))),
                ("comfy_av1_mp4_10bit", File.ReadAllBytes(Path.Combine(dir, "comfy_av1_mp4_10bit.mp4"))),
            };
            using var loader = new VideoLoaderGpu(acc);
            foreach (var (name, file) in files)
            {
                LoadedVideo v;
                try { v = await loader.LoadAsync(file); }
                catch (Exception e) { Console.WriteLine($"LOADER {name}: {e.GetType().Name}: {e.Message}"); continue; }
                using var gz = new GZipStream(File.OpenRead(Path.Combine(dir, name + ".image.f32.gz")), CompressionMode.Decompress);
                using var ms = new MemoryStream();
                gz.CopyTo(ms);
                var want = new float[ms.Length / 4];
                Buffer.BlockCopy(ms.ToArray(), 0, want, 0, (int)ms.Length);
                long same = 0, total = 0;
                double maxDiff = 0;
                int per = v.Width * v.Height * 3;
                for (int f = 0; f < v.Frames.Count && (long)(f + 1) * per <= want.Length; f++)
                    for (int i = 0; i < per; i++)
                    {
                        float a = v.Frames[f][i], b = want[(long)f * per + i];
                        total++;
                        if (a == b) same++;
                        else maxDiff = Math.Max(maxDiff, Math.Abs(a - b));
                    }
                string audioNote = "";
                string audioFile = Path.Combine(dir, name + ".audio.f32.gz");
                if (v.Audio != null && File.Exists(audioFile))
                {
                    using var ag = new GZipStream(File.OpenRead(audioFile), CompressionMode.Decompress);
                    using var am = new MemoryStream();
                    ag.CopyTo(am);
                    var wantA = new float[am.Length / 4];
                    Buffer.BlockCopy(am.ToArray(), 0, wantA, 0, (int)am.Length);
                    int chs = v.Audio.Channels, frames = wantA.Length / chs;   // planar: channel 0, then channel 1
                    double amax = 0;
                    int cmp = Math.Min(frames, v.Audio.Samples.Length / chs);
                    for (int c = 0; c < chs; c++)
                        for (int i = 0; i < cmp; i++) amax = Math.Max(amax, Math.Abs(v.Audio.Samples[i * chs + c] - wantA[c * frames + i]));
                    audioNote = $", audio vs ComfyUI: {v.Audio.Samples.Length / chs} / {frames} samples, max diff {amax:G4}";
                }
                if (v.UndecodedAudio is { } ua)
                    audioNote = $", undecoded {ua.Codec} {ua.Channels}ch {ua.SampleRate} Hz, config {ua.Config?.Length ?? 0} B, priming {ua.PrimingSamples}, " +
                        $"{ua.Packets.Count} packets, first pts {ua.Packets[0].Pts}";
                Console.WriteLine($"LOADER {name}: {v.Frames.Count} frames (ComfyUI {want.Length / per}), {v.Width}x{v.Height}, fps {v.FrameRate}, " +
                    $"equal {same}/{total}, max diff {maxDiff:G6} ({maxDiff * 65535:F1} / 65535), audio {(v.Audio == null ? "none" : $"{v.Audio.Channels}ch {v.Audio.SampleRate} Hz {v.Audio.Samples.Length / v.Audio.Channels} samples")}{audioNote}");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

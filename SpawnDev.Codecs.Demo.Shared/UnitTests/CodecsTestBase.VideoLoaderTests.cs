// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoLoaderGpu against ComfyUI's LoadVideo -> GetVideoComponents (TestData/LoadVideoAv1/SOURCES.md): every frame's float32
// bytes have ComfyUI's MD5 (untagged SVT AV1 MP4s: swscale's default BT.601; ComfyUI-written BT.709 AV1 at 8 and 10 bits, in
// WebM and MP4), the frame rate is ComfyUI's, the Opus audio is within ffmpeg's own Opus decoder's distance of ComfyUI's
// waveform, BitDepth and TransferCharacteristics are ffprobe's, and the AAC track of the MP4 comes back undecoded with its configuration and encoder delay.

using System.IO.Compression;
using System.Runtime.InteropServices;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string LoadVideoAv1Prefix = "SpawnDev.Codecs.Demo.Shared.TestData.LoadVideoAv1.";

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoLoaderGpu_ComfyUiAv1Files_MatchLoadVideo()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var files = new (string Name, byte[] File)[]
            {
                ("svt_crf24", ReadEmbedded(Av1VectorPrefix + "svt.cartoon_512x384_16f_crf24.mp4")),
                ("svt_lossless", ReadEmbedded(Av1VectorPrefix + "svt.cartoon_512x384_16f_lossless.mp4")),
                ("comfy_av1_webm_opus", ReadEmbedded(LoadVideoAv1Prefix + "comfy_av1_webm_opus.webm")),
                ("comfy_av1_mp4_aac", ReadEmbedded(LoadVideoAv1Prefix + "comfy_av1_mp4_aac.mp4")),
                ("comfy_av1_mp4_10bit", ReadEmbedded(LoadVideoAv1Prefix + "comfy_av1_mp4_10bit.mp4")),
            };
            using var loader = new VideoLoaderGpu(acc);
            // the warm-up by part (each part's instance stays alive, so the loader's own warm-up finds its kernels built)
            static string Shaders(ref long hits, ref long misses)   // browser: precompiled / stored shaders used, shaders generated
            {
                long h = SpawnDev.ILGPU.ShaderArtifactCache.Hits, m = SpawnDev.ILGPU.ShaderArtifactCache.Misses;
                string text = $"{h - hits} shader hits, {m - misses} misses";
                hits = h; misses = m;
                return text;
            }
            long hits = 0, misses = 0;
            Shaders(ref hits, ref misses);
            var part = System.Diagnostics.Stopwatch.StartNew();
            using var av1Part = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
            await av1Part.WarmUpAsync();
            double av1Ms = part.Elapsed.TotalMilliseconds; string av1Shaders = Shaders(ref hits, ref misses); part.Restart();
            using var vp9Part = new SpawnDev.Codecs.Video.Vp9.Decoder.Vp9DecoderGpu(acc);
            await vp9Part.WarmUpAsync();
            double vp9Ms = part.Elapsed.TotalMilliseconds; string vp9Shaders = Shaders(ref hits, ref misses); part.Restart();
            using var opusPart = new SpawnDev.Codecs.Audio.Opus.OpusDecoderGpu(acc, 48000, 2);
            await opusPart.WarmUpAsync();
            double opusMs = part.Elapsed.TotalMilliseconds;
            Console.WriteLine($"[report] {acc.AcceleratorType}: warm-up AV1 decoder {av1Ms:F0} ms ({av1Shaders}), " +
                $"VP9 decoder {vp9Ms:F0} ms ({vp9Shaders}), Opus decoder {opusMs:F0} ms ({Shaders(ref hits, ref misses)})");
            var warm = System.Diagnostics.Stopwatch.StartNew();
            await loader.WarmUpAsync(everyTool: true);
            Console.WriteLine($"[report] {acc.AcceleratorType}: WarmUpAsync with every tool {warm.Elapsed.TotalMilliseconds:F0} ms");
            var failures = new List<string>();
            int frames = 0;
            foreach (var (name, file) in files)
            {
                string[] want = Md5Lines(ReadEmbedded(LoadVideoAv1Prefix + name + ".loadvideo-f32.md5"));
                var v = await loader.LoadAsync(file);
                Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {v.Timings}");
                if (v.Timings is not { } tm || tm.FrameMs.Count != v.Frames.Count) failures.Add($"{name}: no timings for every frame");
                if (v.Frames.Count != want.Length) failures.Add($"{name}: {v.Frames.Count} frames, ComfyUI {want.Length}");
                if (v.FrameRate != 24) failures.Add($"{name}: {v.FrameRate} fps, ComfyUI 24");
                // ComfyUI's bit_depth / color_space inputs (ffprobe: yuv420p10le; color_transfer iec61966-2-1 = 13 on ComfyUI's files, unknown on SVT's)
                int wantBits = name.EndsWith("10bit") ? 10 : 8, wantTransfer = name.StartsWith("comfy") ? 13 : 2;
                if (v.BitDepth != wantBits || v.TransferCharacteristics != wantTransfer)
                    failures.Add($"{name}: {v.BitDepth}-bit, transfer {v.TransferCharacteristics}; ffprobe {wantBits}-bit, transfer {wantTransfer}");
                for (int f = 0; f < Math.Min(v.Frames.Count, want.Length); f++, frames++)
                    if (Md5Hex(MemoryMarshal.AsBytes(v.Frames[f].AsSpan()).ToArray()) != want[f]) failures.Add($"{name} frame {f}: differs from ComfyUI");
                if (name == "comfy_av1_webm_opus")
                {
                    if (v.Audio == null) { failures.Add($"{name}: no audio"); continue; }
                    using var gz = new GZipStream(new MemoryStream(ReadEmbedded(LoadVideoAv1Prefix + name + ".audio-f32.gz")), CompressionMode.Decompress);
                    using var ms = new MemoryStream();
                    gz.CopyTo(ms);
                    var wantA = new float[ms.Length / 4];
                    Buffer.BlockCopy(ms.ToArray(), 0, wantA, 0, (int)ms.Length);
                    int chs = v.Audio.Channels, n = wantA.Length / chs;
                    if (v.Audio.SampleRate != 48000 || chs != 2 || v.Audio.Samples.Length / chs != n)
                        failures.Add($"{name}: audio {chs} ch {v.Audio.SampleRate} Hz {v.Audio.Samples.Length / chs} samples, ComfyUI 2 ch 48000 Hz {n}");
                    else
                    {
                        // ComfyUI's ffmpeg decodes Opus with its own decoder; ours is libopus-exact: 2.4e-4 apart on this file
                        double max = 0;
                        for (int c = 0; c < chs; c++)
                            for (int i = 0; i < n; i++) max = Math.Max(max, Math.Abs(v.Audio.Samples[i * chs + c] - wantA[c * n + i]));
                        if (max > 5e-4) failures.Add($"{name}: audio differs from ComfyUI by {max:G4}");
                    }
                }
                if (name == "comfy_av1_mp4_aac")
                {
                    if (v.Audio != null || v.UndecodedAudio is not { } ua) { failures.Add($"{name}: AAC not handed over undecoded"); continue; }
                    if (ua.Codec != "mp4a" || ua.Channels != 2 || ua.SampleRate != 44100 || ua.Timescale != 44100 || ua.PrimingSamples != 1024
                        || ua.Config is not { Length: 2 or 5 } || ua.Packets.Count != 45 || ua.Packets[0].Pts != -1024)
                        failures.Add($"{name}: undecoded AAC {ua.Codec} {ua.Channels} ch {ua.SampleRate} Hz, timescale {ua.Timescale}, priming " +
                            $"{ua.PrimingSamples}, config {ua.Config?.Length} B, {ua.Packets.Count} packets, first pts {ua.Packets[0].Pts}");
                }
            }
            Console.WriteLine($"{acc.AcceleratorType}: {frames} frames == ComfyUI");
            True(frames == 104, $"{frames} frames compared, expected 104");
            True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A load that starts while WarmUpAsync is still building joins that build: one decoder of each kind is built, and the load
    /// is right. (In a browser the warm-up is still running when the load starts; on desktop it completes as it is called.)
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoLoaderGpu_LoadDuringWarmUp_JoinsItsBuilds()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new VideoLoaderGpu(acc);
            var warmUp = loader.WarmUpAsync();
            bool running = !warmUp.IsCompleted;
            var load = loader.LoadAsync(ReadEmbedded(LoadVideoAv1Prefix + "comfy_av1_webm_opus.webm"));
            await Task.WhenAll(warmUp, load);
            var v = await load;
            Console.WriteLine($"[report] {acc.AcceleratorType}: load started while the warm-up was {(running ? "running" : "done")}, {loader.HeldBuilds} builds, {v.Timings}");
            True(loader.HeldBuilds == 3, $"{loader.HeldBuilds} decoder builds, expected 3 (AV1, VP9, Opus)");
            True(v.Frames.Count == 24 && v.Audio != null, $"{v.Frames.Count} frames, audio {(v.Audio == null ? "missing" : "present")}");
            string[] want = Md5Lines(ReadEmbedded(LoadVideoAv1Prefix + "comfy_av1_webm_opus.loadvideo-f32.md5"));
            for (int f = 0; f < want.Length; f++)
                True(Md5Hex(MemoryMarshal.AsBytes(v.Frames[f].AsSpan()).ToArray()) == want[f], $"frame {f} differs from ComfyUI");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

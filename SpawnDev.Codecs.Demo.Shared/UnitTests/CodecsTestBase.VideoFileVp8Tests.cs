// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoFileEncoderGpu with VideoCodec.Vp8 (Vp8InterFrameEncoderGpu: key frames with every intra mode, inter frames, the loop
// filter): a smooth picture that pans, with a scene cut half way. Against the same clip coded with key frames only, the file must
// be much smaller at about the same quality, with a key frame at the start, at the cut and nowhere else; with KeyFrameInterval
// also at its frames. WebM and Matroska: our decoder (Vp8DecoderGpu) and ffmpeg (libvpx) decode the same pictures; MP4 (vp08):
// ffmpeg decodes the WebM's pictures.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 900000)]
    public async Task VideoFileEncoder_Vp8_KeyAndInterFrames_AllContainers()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 352, h = 288, frames = 12, cut = 6;
            var luma = Enumerable.Range(0, frames).Select(f => Av1SmoothPan(w, h, f < cut ? 1 : 1.7, f < cut ? f : f + 100)).ToList();
            var rgb = luma.Select((y, f) => y.Select(v => (f < cut ? v : 255 - v) / 255f).ToArray()).ToList();
            var expected = luma.Select((y, f) => y.Select(v => (byte)Math.Round(16 + 219 * (f < cut ? v : 255 - v) / 255.0)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            List<byte[]>? webmPictures = null;

            async Task<(byte[] File, double Error, int[] Keys)> EncodeAsync(string name, VideoContainer container, int? interval)
            {
                var options = new VideoFileEncodeOptions { Codec = VideoCodec.Vp8, Container = container, QIndex = 30, KeyFrameInterval = interval, FrameChannels = 1 };
                byte[] file = await encoder.EncodeAsync(rgb, w, h, 24, 1, null, options);
                byte[] host = await encoder.EncodeWithHostPacketsAsync(rgb, w, h, 24, 1, null, options);
                if (!file.AsSpan().SequenceEqual(host)) failures.Add($"{name}: the file built on the accelerator differs from the one built from host packets");
                string ext = container == VideoContainer.Mp4 ? ".mp4" : container == VideoContainer.Mkv ? ".mkv" : ".webm";
                var pictures = new List<byte[]>();
                int[] keys = Array.Empty<int>();
                if (container != VideoContainer.Mp4)
                {
                    using var dec = new Vp8DecoderGpu(acc);
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                    keys = Vp8Packets.ReadFile(file).Select((p, i) => (p.Length > 0 && (p[0] & 1) == 0) ? i : -1).Where(i => i >= 0).ToArray();   // tag bit 0: 0 = key frame
                    if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                }
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, ext, w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    var ours = container == VideoContainer.Mp4 ? webmPictures : pictures;
                    for (int f = 0; ours != null && f < Math.Min(theirs.Count, ours.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(ours[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                    if (pictures.Count == 0) pictures = theirs;
                }
                double error = 0;
                for (int f = 0; f < Math.Min(frames, pictures.Count); f++) error += LumaMae(pictures[f], expected[f], w, h) / frames;
                return (file, error, keys);
            }

            var keyOnly = await EncodeAsync("WebM, key frames only", VideoContainer.WebM, 1);
            var inter = await EncodeAsync("WebM, default", VideoContainer.WebM, null);
            using (var dec = new Vp8DecoderGpu(acc))
            {
                webmPictures = new List<byte[]>();
                await foreach (var f in dec.DecodeFileAsync(inter.File)) webmPictures.Add(f.Planes);
            }
            var mkv = await EncodeAsync("Matroska, interval 4", VideoContainer.Mkv, 4);
            var mp4 = await EncodeAsync("MP4 (vp08), default", VideoContainer.Mp4, null);
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP8 {frames} frames {w}x{h} q30: key frames only {keyOnly.File.Length} B (luma MAE {keyOnly.Error:F2}), " +
                $"inter frames {inter.File.Length} B ({inter.Error:F2}), key frames at {string.Join(",", inter.Keys)}; Matroska with interval 4 {mkv.File.Length} B, " +
                $"key frames at {string.Join(",", mkv.Keys)}; MP4 {mp4.File.Length} B; ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
            if (!keyOnly.Keys.SequenceEqual(Enumerable.Range(0, frames))) failures.Add($"key frames only: key frames at {string.Join(",", keyOnly.Keys)}");
            if (!inter.Keys.SequenceEqual(new[] { 0, cut })) failures.Add($"default: key frames at {string.Join(",", inter.Keys)}, expected 0,{cut}");
            if (!mkv.Keys.SequenceEqual(new[] { 0, 4, cut, 10 })) failures.Add($"interval 4: key frames at {string.Join(",", mkv.Keys)}, expected 0,4,{cut},10");
            // VP8's inter frames (V1 - V3: 16x16 vectors, default probabilities) save less than AV1's (under half): 2026-12-21 64 % of the
            // key-frames-only file at a LOWER error. The bound is what they do now; V4 (probability updates, SPLITMV, golden) tightens it
            if (inter.File.Length * 4 > keyOnly.File.Length * 3) failures.Add($"inter frames: {inter.File.Length} bytes, more than 75 % of the {keyOnly.File.Length} with key frames only");
            if (inter.Error > keyOnly.Error + 0.05) failures.Add($"inter frames: luma error {inter.Error:F2}, key frames only {keyOnly.Error:F2}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

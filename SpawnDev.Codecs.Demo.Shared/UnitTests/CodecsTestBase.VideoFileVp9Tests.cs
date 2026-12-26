// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 files with a scene cut: a smooth picture that pans, another one half way. The file has a key frame at its start, at the cut and
// nowhere else, with KeyFrameInterval also at its frames, counted from the last key frame; a file in two passes has the same ones. Our
// decoder and ffmpeg show the same pictures, close to the source.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 900000)]
    public async Task VideoFileEncoder_Vp9_SceneCut_StartsWithAKeyFrame()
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
            var report = new List<string>();
            var options = new VideoFileEncodeOptions { Codec = VideoCodec.Vp9, Container = VideoContainer.WebM, QIndex = 60, FrameChannels = 1 };
            foreach (var (name, o, keys) in new[]
            {
                ("default", options, new[] { 0, cut }),
                ("interval 4", options with { KeyFrameInterval = 4 }, new[] { 0, 4, cut, 10 }),
                ("two passes", options with { VideoBitrate = 400000, VideoTwoPass = true }, new[] { 0, cut }),
            })
            {
                byte[] file = await encoder.EncodeAsync(rgb, w, h, 24, 1, null, o);
                var packets = Vp9Packets.ReadFile(file).ToList();
                var pictures = new List<byte[]>();
                using (var dec = new Vp9DecoderGpu(acc))
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                int[] found = packets.Select((p, i) => Vp9PacketIsKey(p) ? i : -1).Where(i => i >= 0).ToArray();
                if (!found.SequenceEqual(keys)) failures.Add($"{name}: key frames at {string.Join(",", found)}, expected {string.Join(",", keys)}");
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                double worst = 0;
                for (int f = 0; f < Math.Min(frames, pictures.Count); f++) worst = Math.Max(worst, LumaMae(pictures[f], expected[f], w, h));
                if (worst > 4) failures.Add($"{name}: luma error {worst:F2}");
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (theirs.Count != pictures.Count) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                }
                report.Add($"{name}: {file.Length} B, key frames at {string.Join(",", found)}, frames of {string.Join(" ", packets.Select(p => p.Length))} B, largest luma error {worst:F2}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 {frames} frames {w}x{h}, cut at {cut}: {string.Join("; ", report)}; ffmpeg {FfmpegVerdict(failures, "")}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

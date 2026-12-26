// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What a crf means: the quality libvpx and libaom give for each crf, and which quantizer gives our files the same. A measurement (CODECS_BENCH=1), desktop
// only (ffmpeg's encoders are the yardstick), one test a codec.
//
// Each clip is coded by ffmpeg with -crf N -b:v 0 as people use it (good quality, its own hidden frames and quantizer changes from frame to frame), and by
// VideoFileEncoderGpu at five quantizer indices, for each ratio between the steps of the inter frames and of the key frame (VideoFileEncoderGpu.KeyStepRatio).
// Reported: ours at the PSNR of each crf (the index, its step against that of the crf's own index, the bytes), and each ratio's BD-rate against ratio 1 and
// against ffmpeg's encoder: the average difference in bytes at the same luma PSNR.
//
// The clips are those of the VP8 bench without their colour, so that both sides get exactly the same pictures. VIDEO_BENCH_CLIP: a video of one's own;
// VIDEO_BENCH_FRAMES: its first frames (default 30, one key frame); VIDEO_BENCH_KEYRATIOS (default 1,2,4,5,4/2;
// what follows a / is VideoFileEncoderGpu.GoldenStepRatio, which AV1 files have no use for); VIDEO_BENCH_ONLY: a part of the clips' names.
// VIDEO_BENCH_HIDDEN: hidden frames, each entry <interval>/<added to their quantizer index (VP8, VP9)>/<neighbours averaged each way>/<width>/<pictures the key frame is averaged with>/<AV1: levels>/
// <AV1: pictures looked ahead for the quantizers>; 0: none (the default).
// A desktop test stops at 300 s: one clip and fewer ratios a run on a slow accelerator.

using System.Globalization;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Bench_VideoFileEncoder_Vp8_QualityOfCrf() => QualityOfCrfAsync(VideoCodec.Vp8);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Bench_VideoFileEncoder_Vp9_QualityOfCrf() => QualityOfCrfAsync(VideoCodec.Vp9);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Bench_VideoFileEncoder_Av1_QualityOfCrf() => QualityOfCrfAsync(VideoCodec.Av1);

    private async Task QualityOfCrfAsync(VideoCodec codec)
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            int count = int.Parse(Environment.GetEnvironmentVariable("VIDEO_BENCH_FRAMES") ?? "30", CultureInfo.InvariantCulture);
            var ratios = (Environment.GetEnvironmentVariable("VIDEO_BENCH_KEYRATIOS") ?? "1,2,4,5,4/2").Split(',', StringSplitOptions.RemoveEmptyEntries)
                .Select(s => s.Split('/').Select(r => double.Parse(r, CultureInfo.InvariantCulture)).ToArray()).Select(r => (Key: r[0], Golden: r.Length > 1 ? r[1] : 1))
                .Where(r => codec != VideoCodec.Av1 || r.Golden == 1).ToList();
            string only = Environment.GetEnvironmentVariable("VIDEO_BENCH_ONLY") ?? "";
            var hidden = (Environment.GetEnvironmentVariable("VIDEO_BENCH_HIDDEN") ?? "0").Split(',', StringSplitOptions.RemoveEmptyEntries)
                .Select(s => s.Split('/').Select(r => double.Parse(r, CultureInfo.InvariantCulture)).Concat(new double[7]).ToArray()).ToList();
            int[] crfs = { 15, 24, 32, 41, 50 };
            int[] indices = codec == VideoCodec.Vp8 ? new[] { 8, 24, 45, 75, 110 } : new[] { 40, 80, 120, 165, 210 };
            double Step(int index) => codec switch
            {
                VideoCodec.Vp8 => Vp8Quantizer.AcQLookup[index],
                VideoCodec.Av1 => Av1DequantTables.AcLookup8[index],
                _ => Vp9Dequantizer.AcQLookup8[index],
            };
            // each encoder's own table from its 0 .. 63 scale to quantizer indices (libvpx: quantizer_trans for VP8; VP9 and AV1: QIndexFromCrf)
            int[] vp8Indices = { 0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 15, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 64, 67, 70, 73, 76, 79, 82, 85, 88, 91, 94, 97, 100, 103, 106, 109, 112, 115, 118, 121, 124, 127 };
            int IndexOfCrf(int crf) => codec == VideoCodec.Vp8 ? vp8Indices[crf] : VideoFileEncodeOptions.QIndexFromCrf(crf);
            foreach (var (name, w, h, clip) in Vp8BenchClips(count, "VIDEO_BENCH_CLIP"))
            {
                if (!name.Contains(only, StringComparison.OrdinalIgnoreCase)) continue;
                // the luma as grey pictures: what the file encoder makes of them is what ffmpeg's encoder gets
                var luma = clip.Select(f => f.AsSpan(0, w * h).ToArray()).ToList();
                var grey = luma.Select(y => y.Select(v => v / 255f).ToArray()).ToList();
                int chroma = 2 * ((w + 1) / 2) * ((h + 1) / 2);
                var source = luma.Select(y => y.Select(v => (byte)Math.Round(16 + 219 * v / 255.0)).Concat(Enumerable.Repeat((byte)128, chroma)).ToArray()).ToList();
                Console.WriteLine($"[report] {acc.AcceleratorType}: {codec}, {name}, {w}x{h}, {clip.Count} frames, one key frame, grey");

                var reference = new List<(double Bytes, double Psnr)>();
                foreach (int crf in crfs)
                {
                    string[] options = codec switch
                    {
                        // VP8 has no pure constant quality: crf is a floor under a bitrate, here one that never binds
                        VideoCodec.Vp8 => new[] { "-c:v", "libvpx", "-crf", $"{crf}", "-b:v", "100M", "-deadline", "good", "-cpu-used", "1", "-auto-alt-ref", "1", "-lag-in-frames", "16", "-g", "9999" },
                        VideoCodec.Vp9 => new[] { "-c:v", "libvpx-vp9", "-crf", $"{crf}", "-b:v", "0", "-deadline", "good", "-cpu-used", "2", "-g", "9999" },
                        _ => new[] { "-c:v", "libaom-av1", "-crf", $"{crf}", "-b:v", "0", "-usage", "good", "-cpu-used", "4", "-g", "9999" },
                    };
                    byte[] file = FfmpegOracle.EncodeVideoI420(source, w, h, ".webm", options);
                    var shown = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (shown.Count != clip.Count) throw new Exception($"ffmpeg coded {shown.Count} of {clip.Count} frames");
                    reference.Add((file.Length, LumaPsnr(source, shown, w, h)));
                }
                Console.WriteLine($"[report] ffmpeg: {string.Join("; ", crfs.Select((crf, i) => $"crf {crf}: {reference[i].Bytes} B, {reference[i].Psnr:F2} dB"))}");

                List<(double Bytes, double Psnr)>? same = null;
                using var encoder = new VideoFileEncoderGpu(acc);
                foreach (var (ratio, ahead) in ratios.SelectMany(r => hidden.Select(h => (r, h))))
                {
                    encoder.AltRefQuantizerOffset = (int)ahead[1];
                    encoder.HiddenSmoothingReach = (int)ahead[2];
                    encoder.HiddenSmoothingWidth = encoder.KeySmoothingWidth = ahead[3] > 0 ? ahead[3] : 1;
                    encoder.KeySmoothingReach = (int)ahead[4];
                    encoder.Av1LookAhead = (int)ahead[6];
                    encoder.KeyStepRatio = ratio.Key;
                    encoder.GoldenStepRatio = ratio.Golden;
                    var curve = new List<(double Bytes, double Psnr)>();
                    string detail = "";
                    var clock = new System.Diagnostics.Stopwatch();
                    foreach (int index in indices)
                    {
                        clock.Start();
                        byte[] file = await encoder.EncodeAsync(grey, w, h, 30, 1, null, new VideoFileEncodeOptions
                        {
                            Codec = codec, Container = VideoContainer.WebM, FrameChannels = 1, QIndex = index, KeyFrameInterval = 9999,
                            AltRefInterval = ahead[0] > 0 ? (int)ahead[0] : null, AltRefLevels = Math.Max(1, (int)ahead[5]),
                        });
                        clock.Stop();
                        var shown = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                        if (shown.Count != clip.Count) throw new Exception($"ffmpeg decoded {shown.Count} of {clip.Count} of our frames");
                        curve.Add((file.Length, LumaPsnr(source, shown, w, h)));
                        detail += $"; {index}: {file.Length} B (key {encoder.LastVideoPackets[0].Bytes}), {curve[^1].Psnr:F2} dB";
                    }
                    same ??= curve;
                    // the inter frames' step at the quality of each crf: linear in the logarithm of the step between the measured indices, and past them
                    var at = new List<string>();
                    for (int i = 0; i < crfs.Length; i++)
                    {
                        int k = 1;
                        while (k < indices.Length - 1 && curve[k].Psnr > reference[i].Psnr) k++;
                        double t = (reference[i].Psnr - curve[k - 1].Psnr) / (curve[k].Psnr - curve[k - 1].Psnr);
                        double step = Math.Exp(Math.Log(Step(indices[k - 1])) * (1 - t) + Math.Log(Step(indices[k])) * t);
                        double bytes = Math.Exp(Math.Log(curve[k - 1].Bytes) * (1 - t) + Math.Log(curve[k].Bytes) * t);
                        at.Add($"crf {crfs[i]}: step {step:F1}, {step / Step(IndexOfCrf(crfs[i])):F2} of the crf's, {100 * (bytes / reference[i].Bytes - 1):+0;-0;0} % B{(t is < -0.1 or > 1.1 ? " (extrapolated)" : "")}");
                    }
                    Console.WriteLine($"[report] key frames {FormattableString.Invariant($"{ratio.Key} times finer, golden frames {ratio.Golden}, hidden frames {string.Join("/", ahead.Take(4))}")}: BD-rate {BdRate(same, curve):+0.0;-0.0;0.0} % against {FormattableString.Invariant($"{ratios[0].Key} and {ratios[0].Golden}")}, " +
                        $"{BdRate(reference, curve):+0.0;-0.0;0.0} % against ffmpeg, {clock.Elapsed.TotalMilliseconds / clip.Count / indices.Length:F0} ms a frame; same quality as {string.Join("; ", at)}; measured{detail}");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

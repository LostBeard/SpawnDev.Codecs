// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoFileEncoderGpu's AV1 files with inter frames: a smooth picture that pans by (2.25, -1.5) pixels a frame and cuts to another
// picture half way. Against the same clip coded with key frames only, the file must be much smaller at the same quality, with a key
// frame at the start, at the cut and nowhere else; with KeyFrameInterval also at its frames. Our decoder and ffmpeg (an independent
// decoder, on desktop) must give the same pictures.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>The indices of the packets that start with a sequence header OBU (the key frames VideoFileEncoderGpu writes).</summary>
    private static int[] Av1KeyPackets(IEnumerable<byte[]> packets)
        => packets.Select((p, i) => ((p[0] >> 3) & 15) == 1 ? i : -1).Where(i => i >= 0).ToArray();

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_Av1InterFrames_SmallerFileSamePictures()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 352, h = 288, frames = 12, cut = 6;
            // grey RGB frames: the pan, then at the cut a finer, darker picture that pans too
            var luma = Enumerable.Range(0, frames).Select(f => Av1SmoothPan(w, h, f < cut ? 1 : 1.7, f < cut ? f : f + 100)).ToList();
            var rgb = luma.Select((y, f) => y.Select(v => (f < cut ? v : 255 - v) / 255f).ToArray()).ToList();
            var expected = luma.Select((y, f) => y.Select(v => (byte)Math.Round(16 + 219 * (f < cut ? v : 255 - v) / 255.0)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            async Task<(byte[] File, double Error, int[] Keys)> EncodeAsync(string name, VideoContainer container, int? interval)
            {
                var options = new VideoFileEncodeOptions { Codec = VideoCodec.Av1, Container = container, QIndex = 60, KeyFrameInterval = interval, FrameChannels = 1 };
                byte[] file = await encoder.EncodeAsync(rgb, w, h, 24, 1, null, options);
                byte[] host = await encoder.EncodeWithHostPacketsAsync(rgb, w, h, 24, 1, null, options);
                if (!file.AsSpan().SequenceEqual(host)) failures.Add($"{name}: the file built on the accelerator differs from the one built from host packets");
                using var dec = new Av1DecoderGpu(acc);
                var pictures = new List<byte[]>();
                await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                double error = 0;
                for (int f = 0; f < Math.Min(frames, pictures.Count); f++) error += LumaMae(pictures[f], expected[f], w, h) / frames;
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, container == VideoContainer.Mp4 ? ".mp4" : ".webm", w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                }
                // the packets come after the container's av1C configuration (its sequence header)
                return (file, error, Av1KeyPackets(Av1Packets.ReadFile(file).Skip(1)));
            }

            var keyOnly = await EncodeAsync("key frames only", VideoContainer.Mp4, 1);
            var inter = await EncodeAsync("default", VideoContainer.Mp4, null);
            var webm = await EncodeAsync("WebM, interval 4", VideoContainer.WebM, 4);
            if (!OperatingSystem.IsBrowser() && Environment.GetEnvironmentVariable("CODECS_DUMP_DIR") is { Length: > 0 } dump)
                File.WriteAllBytes(Path.Combine(dump, "av1_inter.mp4"), inter.File);
            Console.WriteLine($"[report] {acc.AcceleratorType}: {frames} frames {w}x{h} q60: key frames only {keyOnly.File.Length} B (luma MAE {keyOnly.Error:F2}), " +
                $"inter frames {inter.File.Length} B ({inter.Error:F2}), key frames at {string.Join(",", inter.Keys)}; WebM with interval 4 {webm.File.Length} B, " +
                $"key frames at {string.Join(",", webm.Keys)}; ffmpeg {FfmpegVerdict(failures, "")}");
            if (!keyOnly.Keys.SequenceEqual(Enumerable.Range(0, frames))) failures.Add($"key frames only: key frames at {string.Join(",", keyOnly.Keys)}");
            if (!inter.Keys.SequenceEqual(new[] { 0, cut })) failures.Add($"default: key frames at {string.Join(",", inter.Keys)}, expected 0,{cut}");
            if (!webm.Keys.SequenceEqual(new[] { 0, 4, cut, 10 })) failures.Add($"interval 4: key frames at {string.Join(",", webm.Keys)}, expected 0,4,{cut},10");
            if (inter.File.Length * 2 > keyOnly.File.Length) failures.Add($"inter frames: {inter.File.Length} bytes, more than half of the {keyOnly.File.Length} with key frames only");
            if (inter.Error > keyOnly.Error * 1.25 + 0.3) failures.Add($"inter frames: luma error {inter.Error:F2}, key frames only {keyOnly.Error:F2}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A still, smooth ground on which areas of 32x32 with <see cref="DeepEdges"/> appear, more in every frame: 4x4 pixels at a time go on with the row above or the column beside them, which only a
    /// block of 4x4 can follow. (Cells of 8x8 with a pattern in each quarter no longer ask for it: a block of 8x8 with four transforms codes them as well.)
    /// </summary>
    private static byte[] Av1EdgesAppear(int w, int h, int f)
    {
        var y = Av1SmoothPan(w, h, 0.2, 0);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
                if ((r & 63) is >= 16 and < 48 && (c & 63) is >= 16 and < 48 && ((r >> 6) * 2 + (c >> 6)) % 3 < f) y[r * w + c] = (byte)DeepEdges((c & 63) - 16, (r & 63) - 16, 0);
        return y;
    }

    /// <summary>
    /// Files have four 4x4 intra blocks where an 8x8 block is one (Av1InterFrameEncoderGpu.Intra4x4), in key frames and beside inter blocks: two clips whose pictures ask for them (the
    /// smooth pan above never does). Our decoder and ffmpeg give the same pictures, close to the source.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_Av1_FilesHaveFourByFourBlocks()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 176, h = 144;
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (name, frames, picture, container) in new (string, int, Func<int, byte[]>, VideoContainer)[]
            {
                ("a key frame of quartered cells", 1, f => Av1QuarteredCells(w, h, f).Y, VideoContainer.Mp4),
                ("areas of 4x4 that appear on a still ground", 4, f => Av1EdgesAppear(w, h, f), VideoContainer.WebM),
            })
            {
                var luma = Enumerable.Range(0, frames).Select(picture).ToList();
                var grey = luma.Select(y => y.Select(v => v / 255f).ToArray()).ToList();
                byte[] file = await encoder.EncodeAsync(grey, w, h, 24, 1, null, new VideoFileEncodeOptions { Codec = VideoCodec.Av1, Container = container, QIndex = 60, FrameChannels = 1 });
                // the blocks of the last frame, as the encoder has them
                var inner = (Av1InterFrameEncoderGpu)typeof(VideoFileEncoderGpu).GetField("_av1Inter", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(encoder)!;
                int[] blocks = await inner.CountIntra4x4Async();
                if (blocks[1] == 0) failures.Add($"{name}: the last frame has no 8x8 position of four 4x4 blocks");
                if (frames > 1 && blocks[6] == 0) failures.Add($"{name}: no four 4x4 blocks beside an inter block");
                using var dec = new Av1DecoderGpu(acc);
                var pictures = new List<byte[]>();
                await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                double error = 0;
                for (int f = 0; f < Math.Min(frames, pictures.Count); f++)
                    error += LumaMae(pictures[f], luma[f].Select(v => (byte)Math.Round(16 + 219 * v / 255.0)).ToArray(), w, h) / frames;
                if (error > 2) failures.Add($"{name}: a luma error of {error:F2}");
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, container == VideoContainer.Mp4 ? ".mp4" : ".webm", w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                }
                report.Add($"{name}: {file.Length} B, luma MAE {error:F2}, last frame {blocks[1]} times four 4x4 blocks, {blocks[6]} beside inter blocks");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 files {w}x{h} q60: {string.Join("; ", report)}; ffmpeg {FfmpegVerdict(failures, "")}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

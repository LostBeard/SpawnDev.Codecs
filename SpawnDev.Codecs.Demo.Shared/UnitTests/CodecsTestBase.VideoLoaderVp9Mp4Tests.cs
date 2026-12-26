// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoLoaderGpu loads VP9 from MP4 too: the same clip (VP9 + Opus) written as MP4 and as WebM by VideoFileEncoderGpu must load to the
// same pictures, frame rate and sound.

using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoLoaderGpu_Vp9Mp4_LoadsAsItsWebM() => LoadsAsItsWebMAsync(VideoCodec.Vp9);

    /// <summary>The same for VP8, which ffmpeg does not write into MP4 (so no fixture of its has it).</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public Task VideoLoaderGpu_Vp8Mp4_LoadsAsItsWebM() => LoadsAsItsWebMAsync(VideoCodec.Vp8);

    private async Task LoadsAsItsWebMAsync(VideoCodec codec)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 96, h = 64, n = 8, rate = 48000;
            var frames = TestFrames(w, h, n, smooth: true);
            var pcm = new float[rate / 2 * 2];
            for (int i = 0; i < rate / 2; i++) { pcm[2 * i] = 0.4f * MathF.Sin(i * 0.05f); pcm[2 * i + 1] = 0.3f * MathF.Sin(i * 0.07f); }
            using var enc = new VideoFileEncoderGpu(acc);
            var sound = new LoadedAudio(rate, 2, pcm);
            byte[] mp4 = await enc.EncodeAsync(frames, w, h, 24, 1, sound, new VideoFileEncodeOptions { Codec = codec, Container = VideoContainer.Mp4 });
            byte[] webm = await enc.EncodeAsync(frames, w, h, 24, 1, sound, new VideoFileEncodeOptions { Codec = codec, Container = VideoContainer.WebM });
            using var loader = new VideoLoaderGpu(acc);
            var fromMp4 = await loader.LoadAsync(mp4);
            var fromWebM = await loader.LoadAsync(webm);
            Console.WriteLine($"[report] {acc.AcceleratorType}: {codec} MP4 {mp4.Length} B: {fromMp4.Frames.Count} frames {fromMp4.Width}x{fromMp4.Height} at {fromMp4.FrameRate:F3} fps, " +
                $"sound {(fromMp4.Audio == null ? "none" : $"{fromMp4.Audio.Samples.Length / 2} frames")}; WebM {fromWebM.Frames.Count} frames, {fromWebM.FrameRate:F3} fps");
            Equal(n, fromMp4.Frames.Count);
            Equal(w, fromMp4.Width);
            Equal(h, fromMp4.Height);
            True(Math.Abs(fromMp4.FrameRate - 24) < 1e-6, $"MP4 frame rate {fromMp4.FrameRate}");
            for (int f = 0; f < n; f++)
                True(fromMp4.Frames[f].AsSpan().SequenceEqual(fromWebM.Frames[f]), $"frame {f}: the MP4 and the WebM load differ");
            True(fromMp4.Audio != null && fromWebM.Audio != null, "no sound");
            True(fromMp4.Audio!.Samples.AsSpan().SequenceEqual(fromWebM.Audio!.Samples), $"sound: {fromMp4.Audio.Samples.Length} / {fromWebM.Audio.Samples.Length} samples, or different ones");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

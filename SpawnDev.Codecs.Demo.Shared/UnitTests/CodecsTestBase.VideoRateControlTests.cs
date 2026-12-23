// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoFileEncodeOptions.VideoBitrate: the controller alone on simulated clips (what a frame costs follows a formula, not its own model's exponent), then
// files of every codec: the video packets' bytes against the bitrate asked for, the pictures decoded by ffmpeg.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Category = "CpuOnly")]
    public void VideoRateControl_SimulatedClips_MeetTheBitrate()
    {
        CpuOnlyTest();
        const int pixels = 352 * 288;
        var steps = Av1DequantTables.AcLookup8.Select(s => (int)s).ToArray();
        var failures = new List<string>();
        // a frame's bytes: pixels * content / step^exponent, with noise; key frames `key` times an inter frame's content
        void Clip(string name, long bitrate, int frames, int interval, double exponent, double key, Func<int, double> content, double low = 0.95, double high = 1.05, int finest = 1, double? buffer = null)
        {
            var noise = new Random(7);
            var rate = new VideoRateControl(bitrate, 30, frames, interval, pixels, steps, finest, buffer);
            // the player: its buffer starts full, each frame leaves it whole, then one frame time of the stream comes in
            double total = 0, frameBytes = bitrate / 8.0 / 30, held = frameBytes * 30 * (buffer ?? 0), lowest = held;
            int again = 0;
            int sinceKey = 0, smallest = 255;
            int Bytes(int f, bool isKey, int q) => (int)(30 + pixels * content(f) * (isKey ? key : 1) * Math.Pow(steps[q], -exponent) * (0.9 + 0.2 * noise.NextDouble()));
            for (int f = 0; f < frames; f++)
            {
                bool isKey = f == 0 || sinceKey == interval;
                int q = rate.Next(isKey), bytes = Bytes(f, isKey, q);
                for (int tries = 0; f == 0 && tries < 2 && rate.Missed(bytes); tries++)
                {
                    rate.Retry(q, bytes);
                    q = rate.Next(isKey);
                    bytes = Bytes(f, isKey, q);
                }
                while (!rate.Fits(bytes) && rate.Coarser(q, bytes) is { } coarser)
                {
                    if (coarser <= q) { failures.Add($"{name}: frame {f} again at quantizer {coarser} after {q}"); break; }
                    q = coarser;
                    bytes = Bytes(f, isKey, q);
                    again++;
                }
                rate.Coded(isKey, q, bytes);
                held -= bytes;
                lowest = Math.Min(lowest, held);
                held = Math.Min(held + frameBytes, frameBytes * 30 * (buffer ?? 0));
                sinceKey = isKey ? 1 : sinceKey + 1;
                smallest = Math.Min(smallest, q);
                total += bytes;
            }
            double part = total / (bitrate / 8.0 / 30 * frames);
            Console.WriteLine($"[report] {name}: {part:P1} of the bitrate, finest quantizer {smallest}{(buffer == null ? "" : $"; a buffer of {buffer} s: at least {lowest / (frameBytes * 30 * buffer.Value):P0} full, {again} of {frames} frames coded again")}");
            if (buffer != null && lowest < 0) failures.Add($"{name}: a frame was {-lowest:F0} bytes larger than what the player had");
            if (again > frames / 10) failures.Add($"{name}: {again} of {frames} frames coded again");
            if (part < low || part > high) failures.Add($"{name}: {part:P1} of the bitrate");
            if (smallest < finest) failures.Add($"{name}: quantizer {smallest}, the finest allowed is {finest}");
        }
        Clip("steady", 1_000_000, 300, 128, 1.2, 6, _ => 0.5);
        Clip("bytes fall slowly with the step", 1_000_000, 300, 128, 0.8, 6, _ => 0.5);
        Clip("bytes fall fast with the step", 1_000_000, 300, 128, 1.6, 6, _ => 2);
        Clip("busy second half", 1_000_000, 300, 128, 1.2, 6, f => f < 150 ? 0.5 : 2);
        Clip("still, then busy", 1_000_000, 300, 128, 1.2, 6, f => f < 150 ? 0.005 : 2);
        Clip("key frames only", 4_000_000, 60, 1, 1.2, 6, _ => 0.5);
        Clip("half a second", 400_000, 15, 128, 1.2, 6, _ => 0.5, 0.85, 1.15);
        Clip("still pictures", 1_000_000, 300, 128, 1.2, 6, _ => 0.005, 0, 1);
        // streaming: the bitrate and what the player holds; a frame larger than that would stop the picture
        Clip("1 s buffer, steady", 1_000_000, 300, 128, 1.2, 6, _ => 0.5, buffer: 1);
        Clip("1 s buffer, bytes fall slowly", 1_000_000, 300, 128, 0.8, 6, _ => 0.5, 0.9, buffer: 1);
        Clip("1 s buffer, still, then busy", 1_000_000, 300, 128, 1.2, 6, f => f < 150 ? 0.005 : 2, 0.4, buffer: 1);
        Clip("1 s buffer, busy bursts", 1_000_000, 300, 60, 1.2, 6, f => f % 50 < 5 ? 5 : 0.3, 0.7, buffer: 1);
        Clip("0.25 s buffer, busy bursts", 1_000_000, 300, 60, 1.2, 6, f => f % 50 < 5 ? 5 : 0.3, 0.5, buffer: 0.25);
        Clip("no finer than 60", 4_000_000, 120, 128, 1.2, 6, _ => 0.5, 0, 1, finest: 60);
        True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Vp8_MeetsTheBitrate() => VideoBitrateAsync(VideoCodec.Vp8);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Vp9_MeetsTheBitrate() => VideoBitrateAsync(VideoCodec.Vp9);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Av1_MeetsTheBitrate() => VideoBitrateAsync(VideoCodec.Av1);

    private async Task VideoBitrateAsync(VideoCodec codec)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 352, h = 288, frames = 24, fps = 24;
            var luma = Enumerable.Range(0, frames).Select(f => Av1SmoothPan(w, h, 1, f)).ToList();
            var rgb = luma.Select(y => y.Select(v => v / 255f).ToArray()).ToList();
            var expected = luma.Select(y => y.Select(v => (byte)Math.Round(16 + 219 * v / 255.0)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            async Task<(long Bytes, double Error)> EncodeAsync(string name, long? bitrate, int? qIndex)
            {
                byte[] file = await encoder.EncodeAsync(rgb, w, h, fps, 1, null,
                    new VideoFileEncodeOptions { Codec = codec, Container = VideoContainer.WebM, VideoBitrate = bitrate, QIndex = qIndex, FrameChannels = 1 });
                double error = double.NaN;
                if (FfmpegOracle.IsAvailable())
                {
                    var shown = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (shown.Count != frames) failures.Add($"{name}: ffmpeg decoded {shown.Count} of {frames} pictures");
                    error = 0;
                    for (int f = 0; f < Math.Min(frames, shown.Count); f++) error += LumaMae(shown[f], expected[f], w, h) / frames;
                }
                return (file.Length, error);
            }
            // the bytes the pictures take at two quantizers give bitrates this clip can have; the file's own framing is a few hundred bytes of each
            var (coarse, fine) = codec == VideoCodec.Vp8 ? (90, 25) : (180, 60);
            var small = await EncodeAsync("coarse", null, coarse);
            var large = await EncodeAsync("fine", null, fine);
            long want = (long)Math.Sqrt((double)small.Bytes * large.Bytes);
            var met = await EncodeAsync("bitrate", want * 8 * fps / frames, null);
            var limited = await EncodeAsync("bitrate and finest quantizer", large.Bytes * 8L * fps / frames, coarse);
            Console.WriteLine($"[report] {acc.AcceleratorType}: {codec}, {w}x{h}, {frames} frames: q {coarse} {small.Bytes} B (luma MAE {small.Error:F3}), q {fine} {large.Bytes} B ({large.Error:F3}); " +
                $"asked for {want} B: {met.Bytes} B ({met.Error:F3}); asked for {large.Bytes} B, none finer than q {coarse}: {limited.Bytes} B ({limited.Error:F3})");
            if (met.Bytes < want * 0.85 || met.Bytes > want * 1.15) failures.Add($"asked for {want} B, got {met.Bytes}");
            if (limited.Bytes > small.Bytes) failures.Add($"none finer than q {coarse}: {limited.Bytes} B, at that quantizer {small.Bytes} B");
            if (met.Error > small.Error) failures.Add($"{met.Bytes} B have the luma error {met.Error:F3}, {small.Bytes} B have {small.Error:F3}");
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

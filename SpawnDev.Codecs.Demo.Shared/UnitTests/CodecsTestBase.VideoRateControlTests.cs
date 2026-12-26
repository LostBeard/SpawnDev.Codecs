// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoFileEncodeOptions.VideoBitrate: the controller alone on simulated clips (what a frame costs follows a formula, not its own model's exponent), then
// files of every codec: the video packets' bytes against the bitrate asked for, the pictures decoded by ffmpeg. VideoTwoPass: the same against one pass.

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
        var steps = Av1DequantTables.AcLookup8.Select(s => (double)s).ToArray();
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

    [TestMethod(Category = "CpuOnly")]
    public void VideoRateControl_TwoPasses_DivideTheBytesBetter()
    {
        CpuOnlyTest();
        const int pixels = 352 * 288;
        var steps = Av1DequantTables.AcLookup8.Select(s => (double)s).ToArray();
        var failures = new List<string>();
        // one pass and two over the same simulated clip. gain: how much lower, in dB, the second's mean squared error must be, an error of step^1.6 for each frame
        void Clip(string name, long bitrate, int frames, int interval, double exponent, Func<int, double> content, double gain, double low = 0.98, double high = 1.02, double? buffer = null, int finest = 1, int hidden = 0)
        {
            double frameBytes = bitrate / 8.0 / 30, size = frameBytes * 30 * (buffer ?? 0);
            // coding order: with hidden frames, one before every `hidden` shown ones, three times an inter frame's content, not past the next key frame
            var order = new List<(int Frame, bool Key, bool Shown)>();
            for (int f = 0, ahead = -1; f < frames; f++)
            {
                bool isKey = f % interval == 0;
                if (isKey) ahead = f;
                else if (hidden > 0 && f > ahead)
                {
                    ahead = Math.Min(Math.Min(f + hidden, frames), (f / interval + 1) * interval) - 1;
                    if (ahead > f) order.Add((f, false, false));
                }
                order.Add((f, isKey, true));
            }
            (double Part, double Error, double Lowest, int Again) Run(VideoRateControl rate, int seed, bool fit)
            {
                var noise = new Random(seed);
                double total = 0, error = 0, held = size, lowest = size;
                int again = 0;
                foreach (var (f, isKey, isShown) in order)
                {
                    int Bytes(int q) => (int)(30 + pixels * content(f) * (isKey ? 6 : isShown ? 1 : 3) * Math.Pow(steps[q], -exponent) * (0.9 + 0.2 * noise.NextDouble()));
                    if (rate is VideoTwoPassRateControl && rate.PlannedKey != isKey) { failures.Add($"{name}: frame {f} is planned as another kind"); return default; }
                    bool guess = rate.Guessing;
                    int q = rate.Next(isKey), bytes = Bytes(q);
                    for (int tries = 0; guess && tries < 2 && rate.Missed(bytes); tries++)
                    {
                        rate.Retry(q, bytes);
                        q = rate.Next(isKey);
                        bytes = Bytes(q);
                    }
                    while (fit && !rate.Fits(bytes) && rate.Coarser(q, bytes) is { } coarser)
                    {
                        q = coarser;
                        bytes = Bytes(q);
                        again++;
                    }
                    if (q < finest) failures.Add($"{name}: frame {f} at quantizer {q}, the finest allowed is {finest}");
                    rate.Coded(isKey, q, bytes, isShown);
                    held -= bytes;
                    lowest = Math.Min(lowest, held);
                    if (isShown) held = Math.Min(held + frameBytes, size);
                    total += bytes;
                    error += Math.Pow(steps[q], 1.6) / order.Count;
                }
                return (total / (frameBytes * frames), error, lowest, again);
            }
            double worst = double.PositiveInfinity, least = double.PositiveInfinity, most = 0, lowest = double.PositiveInfinity;
            int again = 0, passes = 0;
            for (int seed = 0; seed < 5; seed++)
            {
                // the first pass and the second meet other noise: a frame does not take exactly what it took before
                var first = new VideoRateControl(bitrate, 30, frames, interval, pixels, steps, finest);
                Run(first, seed, fit: false);
                var second = new VideoTwoPassRateControl(bitrate, 30, frames, interval, pixels, steps, finest, buffer, first.Log);
                var two = Run(second, 100 + seed, buffer != null);
                // as VideoFileEncoderGpu: again when the file misses its bytes
                int more = 0;
                for (; more < 2 && Math.Abs(second.Miss) > 0.05; more++)
                {
                    second = new VideoTwoPassRateControl(bitrate, 30, frames, interval, pixels, steps, finest, buffer, second.Log, second.MeasuredExponent());
                    two = Run(second, 200 + 100 * more + seed, buffer != null);
                }
                if (more > 0 && frames > 60) failures.Add($"{name}: {more} more passes over {frames} frames");
                passes = Math.Max(passes, 2 + more);
                var one = Run(new VideoRateControl(bitrate, 30, frames, interval, pixels, steps, finest, buffer), 100 + seed, buffer != null);
                worst = Math.Min(worst, 10 * Math.Log10(one.Error / two.Error));
                least = Math.Min(least, two.Part);
                most = Math.Max(most, two.Part);
                lowest = Math.Min(lowest, two.Lowest);
                again = Math.Max(again, two.Again);
            }
            Console.WriteLine($"[report] {name}: {passes} passes, {least:P1} to {most:P1} of the bitrate, the error at least {worst:F2} dB below one pass's{(buffer == null ? "" : $"; a buffer of {buffer} s: at least {lowest / size:P0} held, {again} tries again")}");
            if (least < low || most > high) failures.Add($"{name}: {least:P1} to {most:P1} of the bitrate");
            if (worst < gain) failures.Add($"{name}: the error is only {worst:F2} dB below one pass's");
            if (buffer != null && lowest < 0) failures.Add($"{name}: a frame was {-lowest:F0} bytes larger than what the player had");
            if (again > frames / 50) failures.Add($"{name}: {again} of {frames} frames coded again");
        }
        // clips that one pass does well too: no loss; clips that change: a gain
        Clip("steady", 1_000_000, 300, 128, 1.2, _ => 0.5, -0.2);
        Clip("waves", 1_000_000, 300, 60, 1.2, f => 0.5 * (1.2 + Math.Sin(f / 20.0)), 0);
        Clip("still, then busy", 1_000_000, 300, 128, 1.2, f => f < 150 ? 0.005 : 2, 0.4);
        Clip("busy, then still", 1_000_000, 300, 128, 1.2, f => f < 150 ? 2 : 0.005, 2);
        Clip("bytes fall slowly with the step", 1_000_000, 300, 128, 0.8, f => f % 100 < 60 ? 0.3 : 0.06, 0.6, 0.97);
        Clip("bytes fall fast with the step", 1_000_000, 300, 128, 1.5, f => f % 100 < 60 ? 3 : 0.6, 0);
        Clip("half a second", 400_000, 15, 128, 1.2, _ => 0.5, 0, 0.95, 1.05);
        Clip("half a second, bytes fall slowly", 400_000, 15, 128, 0.7, _ => 0.1, 0, 0.94, 1.06);   // half of that content takes less than the bitrate at the finest quantizer
        Clip("half a second, bytes fall fast", 400_000, 15, 128, 1.6, _ => 2, 0, 0.94, 1.06);
        Clip("key frames only", 4_000_000, 60, 1, 1.2, _ => 0.5, -0.3);
        Clip("still pictures", 1_000_000, 300, 128, 1.2, _ => 0.002, 0, 0, 1);
        Clip("no finer than 60", 4_000_000, 120, 128, 1.2, _ => 0.5, 0, 0, 1, finest: 60);
        // hidden frames take bytes and no time
        Clip("hidden frames", 1_000_000, 300, 60, 1.2, f => 0.5 * (1.2 + Math.Sin(f / 20.0)), double.NegativeInfinity, hidden: 8);
        Clip("hidden frames, 1 s buffer", 1_000_000, 300, 60, 1.2, f => 0.5 * (1.2 + Math.Sin(f / 20.0)), double.NegativeInfinity, buffer: 1, hidden: 8);
        // streaming: bursts are paid for by what comes before them
        Clip("1 s buffer, steady", 1_000_000, 300, 128, 1.2, _ => 0.5, -0.2, buffer: 1);
        Clip("1 s buffer, still, then busy", 1_000_000, 300, 128, 1.2, f => f < 150 ? 0.005 : 2, 0.2, 0.5, buffer: 1);
        Clip("1 s buffer, busy bursts", 1_000_000, 300, 60, 1.2, f => f % 50 < 5 ? 5 : 0.3, 2, buffer: 1);
        Clip("0.25 s buffer, busy bursts", 1_000_000, 300, 60, 1.2, f => f % 50 < 5 ? 5 : 0.3, 2, 0.7, buffer: 0.25);
        Clip("0.5 s buffer, short bursts", 300_000, 300, 128, 1.0, f => f % 40 < 4 ? 0.6 : 0.05, 2, 0.85, buffer: 0.5);
        Clip("3 s buffer, waves", 1_000_000, 600, 60, 1.2, f => 0.5 * (1.2 + Math.Sin(f / 60.0)), 0, buffer: 3);
        True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Vp8_TwoPasses_CodeBetter() => VideoTwoPassesAsync(VideoCodec.Vp8, 40);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Vp9_TwoPasses_CodeBetter() => VideoTwoPassesAsync(VideoCodec.Vp9, 80);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Av1_TwoPasses_CodeBetter() => VideoTwoPassesAsync(VideoCodec.Av1, 80);

    /// <summary>A calm clip that cuts to another picture and has a burst of new pictures, at the bitrate it has at quantizer <paramref name="q"/>, in one pass and in two.</summary>
    private async Task VideoTwoPassesAsync(VideoCodec codec, int q)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 176, h = 144, frames = 30, fps = 15;
            const double seconds = 1;
            // a calm pan; from picture 12 on another one (a cut), pictures 18 to 21 each far from the one before
            var luma = Enumerable.Range(0, frames).Select(f => Av1SmoothPan(w, h, f < 12 ? 1 : 1.3, f < 12 ? f : f is >= 18 and < 22 ? f * 23 : 100 + f)).ToList();
            var rgb = luma.Select(y => y.Select(v => v / 255f).ToArray()).ToList();
            var expected = luma.Select(y => y.Select(v => (byte)Math.Round(16 + 219 * v / 255.0)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            long bitrate = 0;
            VideoFileEncodeOptions Options(bool twoPass, double? buffer = null, int? hidden = null) => new()
            {
                Codec = codec, Container = VideoContainer.WebM, FrameChannels = 1, VideoBitrate = bitrate, VideoTwoPass = twoPass, VideoBufferSeconds = buffer, AltRefInterval = hidden,
            };
            // the video's bytes, the mean squared error, the least the player's buffer held
            async Task<(long Bytes, double Error, double Lowest)> EncodeAsync(string name, VideoFileEncodeOptions options)
            {
                byte[] file = await encoder.EncodeAsync(rgb, w, h, fps, 1, null, options);
                long total = encoder.LastVideoPackets.Sum(p => (long)p.Bytes);
                double full = bitrate / 8.0 * seconds, held = full, lowest = full;
                foreach (var (bytes, show) in encoder.LastVideoPackets)
                {
                    held -= bytes;
                    lowest = Math.Min(lowest, held);
                    if (show) held = Math.Min(full, held + bitrate / 8.0 / fps);
                }
                double error = double.NaN;
                if (FfmpegOracle.IsAvailable())
                {
                    var shown = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (shown.Count != frames) failures.Add($"{name}: ffmpeg decoded {shown.Count} of {frames} pictures");
                    error = 0;
                    for (int f = 0; f < Math.Min(frames, shown.Count); f++)
                    {
                        double sum = 0;
                        for (int i = 0; i < w * h; i++) sum += (shown[f][i] - expected[f][i]) * (shown[f][i] - expected[f][i]);
                        error += sum / (w * h) / frames;
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {codec}, {w}x{h}, {frames} frames, {name}: {total} B{(bitrate > 0 ? $" of {bitrate / 8 * frames / fps}" : "")}, luma MSE {error:F3}" +
                    $"{(options.VideoBufferSeconds == null ? "" : $", a buffer of {seconds} s ({full:F0} B): at least {lowest:F0} B held, {encoder.LastFramesAgain} tries again")}" +
                    string.Concat(encoder.LastVideoPasses.Select((pass, n) => $"; pass {n + 1} {pass.Sum(f => (long)f.Bytes)} B (q:bytes {string.Join(' ', pass.Select(f => $"{f.QIndex}:{f.Bytes}"))})")));
                return (total, error, lowest);
            }
            var plain = await EncodeAsync($"quantizer {q}", new VideoFileEncodeOptions { Codec = codec, Container = VideoContainer.WebM, FrameChannels = 1, QIndex = q });
            bitrate = plain.Bytes * 8 * fps / frames;
            var one = await EncodeAsync("one pass", Options(twoPass: false));
            var two = await EncodeAsync("two passes", Options(twoPass: true));
            var buffered = await EncodeAsync("two passes and a buffer", Options(twoPass: true, buffer: seconds));
            if (Math.Abs(two.Bytes - plain.Bytes) > 0.07 * plain.Bytes) failures.Add($"asked for {plain.Bytes} B, two passes give {two.Bytes}");
            // the error for the bytes: it falls about as fast as they grow
            if (two.Error * two.Bytes > one.Error * one.Bytes * 1.02) failures.Add($"two passes: MSE {two.Error:F3} with {two.Bytes} B, one pass {one.Error:F3} with {one.Bytes} B");
            if (buffered.Lowest < 0) failures.Add($"a frame was {-buffered.Lowest:F0} B larger than what the player had");
            if (codec != VideoCodec.Av1)
            {
                var hidden = await EncodeAsync("two passes and hidden frames", Options(twoPass: true, hidden: 6));
                if (encoder.LastVideoPasses[^1].All(f => f.Shown)) failures.Add("no hidden frames");
                if (encoder.LastVideoPackets.Sum(p => (long)p.Bytes) < encoder.LastVideoPasses[^1].Sum(f => (long)f.Bytes)) failures.Add("the file has fewer bytes than its frames");
                if (Math.Abs(hidden.Bytes - plain.Bytes) > 0.1 * plain.Bytes) failures.Add($"asked for {plain.Bytes} B, two passes with hidden frames give {hidden.Bytes}");
            }
            bool refused = false;
            try { await encoder.EncodeAsync(rgb, w, h, fps, 1, null, new VideoFileEncodeOptions { Codec = codec, FrameChannels = 1, VideoTwoPass = true }); }
            catch (ArgumentException) { refused = true; }
            if (!refused) failures.Add("accepted: two passes without a bitrate");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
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

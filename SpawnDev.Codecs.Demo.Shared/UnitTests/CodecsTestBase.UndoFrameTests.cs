// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoFileEncodeOptions.VideoBufferSeconds: no frame larger than what a player has when it is due. The encoders' part of it is UndoFrame: an inter frame
// coded at another quantizer and undone must leave no trace, so the frames after it are, byte for byte, those of an encoder that never coded it.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// The clip twice: once as it is, once with every inter frame first coded at other quantizers and undone (frame 3 twice). <paramref name="encode"/>:
    /// frame, quantizer -> packet and reconstruction; it starts a new sequence at frame 0.
    /// </summary>
    private static async Task<string> UndoneFramesAsync(string name, int frames, int q, int coarser, List<string> failures,
        Func<int, int, Task<(byte[] Packet, byte[] Recon)>> encode, Action undo)
    {
        var once = new List<(byte[] Packet, byte[] Recon)>();
        for (int f = 0; f < frames; f++) once.Add(await encode(f, q));
        int other = 0;
        for (int f = 0; f < frames; f++)
        {
            for (int k = 0; f > 0 && k < (f == 3 ? 2 : 1); k++)
            {
                var tried = await encode(f, k == 0 ? coarser : q + 3);
                if (!tried.Packet.AsSpan().SequenceEqual(once[f].Packet)) other++;
                undo();
            }
            var again = await encode(f, q);
            if (!again.Packet.AsSpan().SequenceEqual(once[f].Packet)) failures.Add($"{name}: frame {f} after an undone try has {again.Packet.Length} B, coded once {once[f].Packet.Length} B, or other bytes");
            if (!again.Recon.AsSpan().SequenceEqual(once[f].Recon)) failures.Add($"{name}: frame {f} after an undone try has another reconstruction");
        }
        if (other != frames) failures.Add($"{name}: {other} of {frames} undone tries were other frames than the ones kept: the test shows less than it should");
        return $"{name}: {frames} frames, {string.Join(" ", once.Select(o => o.Packet.Length))} B";
    }

    private static void ExpectNothingToUndo(string name, Action undo, List<string> failures)
    {
        try { undo(); failures.Add($"{name}: a second undo was accepted"); }
        catch (InvalidOperationException) { }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Vp8InterFrameEncoder_UndoneFrame_IsCodedAsNew()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 175, h = 143, cw = 88, ch = 72;
            var failures = new List<string>();
            // golden moves every other frame, so an undone frame may have been a refresh; the map by activity follows the picture; a frame that keeps no
            // probabilities puts the old ones back itself
            foreach (var (name, setup, options) in new (string, Action<Vp8InterFrameEncoderGpu>, Func<int, Vp8FrameOptions?>)[]
            {
                ("golden every 2nd", e => e.GoldenInterval = 2, _ => null),
                ("segments by activity", e => e.Segments = Vp8Segments.AdaptiveQuantization(), _ => null),
                ("probabilities kept by some", _ => { }, f => new() { KeepProbabilities = f % 2 == 0, RefreshAltRef = f % 3 == 0, CopyToGolden = f % 3 == 1 ? Vp8ReferenceCopy.Last : Vp8ReferenceCopy.None }),
            })
            {
                using var enc = new Vp8InterFrameEncoderGpu(acc) { KeepUndo = true };
                setup(enc);
                string line = await UndoneFramesAsync(name, 7, 30, 75, failures, async (f, q) =>
                {
                    byte[] y = Vp8PanPlane(w, h, 1, 2.75, 0.5, f, 0), u = Vp8PanPlane(cw, ch, 2, 2.75, 0.5, f, 1), v = Vp8PanPlane(cw, ch, 2, 2.75, 0.5, f, 2);
                    enc.Frame = f == 0 ? null : options(f);
                    byte[] packet = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q) : await enc.EncodeFrameAsync(y, u, v, w, h, q);
                    return (packet, await enc.ReadReconAsync());
                }, enc.UndoFrame);
                enc.UndoFrame();
                ExpectNothingToUndo(name, enc.UndoFrame, failures);
                Console.WriteLine($"[report] {acc.AcceleratorType}: VP8 {w}x{h} q30, undone tries at q75, {line}, the same with and without");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Vp9InterFrameEncoder_UndoneFrame_IsCodedAsNew()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 176, h = 144, cw = 88, ch = 72;
            var failures = new List<string>();
            // golden frames among the undone ones; then hidden frames, frames that keep their probabilities to themselves, one that becomes no reference, and loop filter
            // deltas that change: a decoder holds those of the frame before, not those of the undone one, and so it is with the features and the map of segments
            // (they use all four saved sets, and the intra-only one puts two of them back to the defaults: an undone frame may have changed any)
            Vp9FrameOptions? Options(int f) => f == 4 ? new() { Show = false, IntraOnly = true, RefreshLast = false, RefreshAltRef = true, Context = 1, ResetContexts = Vp9ContextReset.One }
                : f % 3 == 1 ? new() { Show = false, RefreshLast = false, RefreshAltRef = true, Context = f % 4 }
                : new() { AltRefSignBias = f % 3 == 2, RefreshGolden = f == 3, RefreshLast = f != 5, KeepProbabilities = f != 2, Context = f == 5 ? 1 : f % 4 };
            foreach (var (adapt, script, segments) in new[] { (true, false, false), (false, false, false), (true, true, false), (true, true, true) })
            {
                using var enc = new Vp9EncoderGpu(acc) { KeepUndo = true, ErrorResilient = !adapt, GoldenInterval = 3 };
                string line = await UndoneFramesAsync($"adapting {adapt}, frame options {script}, segments {segments}", 7, 60, 150, failures, async (f, q) =>
                {
                    enc.Frame = script && f > 0 ? Options(f) : null;
                    enc.Segments = segments && f != 2 ? Vp9Segments.AdaptiveQuantization() : null;   // their features depend on the quantizer; every one after a frame without is sent
                    enc.Filter = script ? new() { ReferenceDeltas = new[] { 1 + f % 2, 0, -q / 10, -1 }, ModeDeltas = new[] { f / 3, q / 30 } } : null;
                    byte[] y = Av1SmoothPan(w, h, 1, f), u = Av1SmoothPan(cw, ch, 2, f), v = Av1SmoothPan(cw, ch, 2, f + 40);
                    var (packet, isKey) = await enc.EncodeFrameAsync(y, u, v, w, h, q, forceKeyFrame: f == 0);
                    if (isKey != (f == 0)) failures.Add($"adapting {adapt}: frame {f} is {(isKey ? "a" : "no")} key frame");
                    return (packet, await enc.ReadReconAsync());
                }, enc.UndoFrame);
                enc.UndoFrame();
                ExpectNothingToUndo($"adapting {adapt}", enc.UndoFrame, failures);
                Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 {w}x{h} q60, undone tries at q150, {line}, the same with and without");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_UndoneFrame_IsCodedAsNew()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 176, h = 144, cw = 88, ch = 72;
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            var tiles = key.GetTileLayout(w, h);
            var failures = new List<string>();
            foreach (bool adapt in new[] { true, false })
            {
                using var enc = new Av1InterFrameEncoderGpu(acc) { Cdef = true, Restoration = true, FilterIntra = true, IntraEdgeFilter = true, AdaptProbabilities = adapt };
                string line = await UndoneFramesAsync($"adapting {adapt}", 6, 60, 150, failures, async (f, q) =>
                {
                    byte[] y = Av1SmoothPan(w, h, 1, f), u = Av1SmoothPan(cw, ch, 2, f), v = Av1SmoothPan(cw, ch, 2, f + 40);
                    byte[] unit = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                    return (unit, await enc.ReadReconAsync());
                }, enc.UndoFrame);
                enc.UndoFrame();
                ExpectNothingToUndo($"adapting {adapt}", enc.UndoFrame, failures);
                Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 {w}x{h} q60, undone tries at q150, {line}, the same with and without");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Vp8_FitsThePlayersBuffer() => PlayersBufferAsync(VideoCodec.Vp8, 40, 0.5);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Vp9_FitsThePlayersBuffer() => PlayersBufferAsync(VideoCodec.Vp9, 80, 0.25);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task VideoFileEncoder_Av1_FitsThePlayersBuffer() => PlayersBufferAsync(VideoCodec.Av1, 80, 0.5);

    /// <summary>A calm clip with a burst of new pictures, at the bitrate it has at quantizer <paramref name="q"/>: a player that collects <paramref name="seconds"/> first never waits.</summary>
    private async Task PlayersBufferAsync(VideoCodec codec, int q, double seconds)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 176, h = 144, frames = 20, fps = 20;
            // pictures 8 to 11: each a pan that jumps far
            var luma = Enumerable.Range(0, frames).Select(f => Av1SmoothPan(w, h, 1, f is >= 8 and < 12 ? f * 23 : f)).ToList();
            var rgb = luma.Select(y => y.Select(v => v / 255f).ToArray()).ToList();
            var expected = luma.Select(y => y.Select(v => (byte)Math.Round(16 + 219 * v / 255.0)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            VideoFileEncodeOptions Options(long? bitrate, double? buffer, int? qIndex) => new()
            {
                Codec = codec, Container = VideoContainer.WebM, FrameChannels = 1, VideoBitrate = bitrate, VideoBufferSeconds = buffer, QIndex = qIndex,
            };
            // the least the player's buffer held after a frame, in bytes; negative: a frame was that much too large
            (double Lowest, long Total) Play(double bitrate)
            {
                double held = bitrate / 8 * seconds, full = held, lowest = held;
                long total = 0;
                foreach (var (bytes, show) in encoder.LastVideoPackets)
                {
                    held -= bytes;
                    total += bytes;
                    lowest = Math.Min(lowest, held);
                    if (show) held = Math.Min(full, held + bitrate / 8 / fps);
                }
                return (lowest, total);
            }
            await encoder.EncodeAsync(rgb, w, h, fps, 1, null, Options(null, null, q));
            long bitrate = encoder.LastVideoPackets.Sum(p => (long)p.Bytes) * 8 * fps / frames;
            await encoder.EncodeAsync(rgb, w, h, fps, 1, null, Options(bitrate, null, null));
            var average = Play(bitrate);
            byte[] file = await encoder.EncodeAsync(rgb, w, h, fps, 1, null, Options(bitrate, seconds, null));
            var fits = Play(bitrate);
            int again = encoder.LastFramesAgain;
            double error = double.NaN;
            if (FfmpegOracle.IsAvailable())
            {
                var shown = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                if (shown.Count != frames) failures.Add($"ffmpeg decoded {shown.Count} of {frames} pictures");
                error = 0;
                for (int f = 0; f < Math.Min(frames, shown.Count); f++)
                {
                    double e = LumaMae(shown[f], expected[f], w, h);
                    error += e / frames;
                    if (e > 25) failures.Add($"picture {f} has the luma error {e:F1}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {codec}, {w}x{h}, {frames} frames at {bitrate} bits/s, a buffer of {seconds} s ({bitrate / 8 * seconds:F0} B): only the average {average.Total} B, " +
                $"{(average.Lowest < 0 ? $"a frame {-average.Lowest:F0} B too large" : $"at least {average.Lowest:F0} B held")}; with the buffer {fits.Total} B, at least {fits.Lowest:F0} B held, {again} tries again (luma MAE {error:F3})");
            if (average.Lowest >= 0) failures.Add("the file fits without the buffer too: the test shows nothing");
            if (fits.Lowest < 0) failures.Add($"a frame was {-fits.Lowest:F0} B larger than what the player had");
            if (fits.Total > bitrate / 8.0 * (frames / (double)fps + seconds)) failures.Add($"{fits.Total} B are more than the bitrate and the buffer hold");
            foreach (var wrong in new[] { Options(null, 1, null), Options(bitrate, 0, null), Options(bitrate, double.NaN, null) })
            {
                bool refused = false;
                try { await encoder.EncodeAsync(rgb, w, h, fps, 1, null, wrong); }
                catch (ArgumentOutOfRangeException) { refused = true; }
                if (!refused) failures.Add($"accepted: bitrate {wrong.VideoBitrate}, buffer {wrong.VideoBufferSeconds}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

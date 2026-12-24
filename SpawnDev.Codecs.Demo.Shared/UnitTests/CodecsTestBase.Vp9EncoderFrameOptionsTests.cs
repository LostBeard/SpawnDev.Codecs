// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Vp9EncoderGpu.Frame and ShowReference: hidden and intra-only frames, frames that show a stored picture again, which references a frame becomes, sign biases, the saved
// probabilities a frame starts from, and those it keeps to itself. The files' part of it (VideoFileEncodeOptions.AltRefInterval) is in CodecsTestBase.VideoFileVp8Tests.cs, together with VP8's.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Moving shapes, and over them noisy patches that appear one after another and stay where they are: a later picture already has what the next one brings, and next
    /// to it blocks that move the other way as seen from there.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9AppearingPatchesFrame(int w, int h, int n)
    {
        const int Appear = 14;   // pictures over which the patches appear, from the second one on
        var (y, u, v) = Vp9MovingShapesFrame(w, h, n);
        int cw = (w + 1) / 2, patches = Appear + w * h / 4000;
        for (int k = 0; k < Math.Min(n, Appear); k++)
            for (int p = k; p < patches; p += Appear)
            {
                var random = new Random(5000 + p);
                int wide = Math.Min(w, 16 + random.Next(30)), high = Math.Min(h, 16 + random.Next(30)), left = random.Next(w - wide + 1), top = random.Next(h - high + 1);
                int shade = random.Next(60, 196), tint = random.Next(-60, 61);
                for (int r = top; r < top + high; r++)
                    for (int c = left; c < left + wide; c++)
                    {
                        y[r * w + c] = (byte)Math.Clamp(shade + random.Next(-40, 41), 0, 255);
                        u[(r / 2) * cw + c / 2] = (byte)(128 + tint);
                        v[(r / 2) * cw + c / 2] = (byte)(128 - tint);
                    }
            }
        return (y, u, v);
    }

    /// <summary>One frame each: the picture it codes and what it does (null: the encoder's own scheme), or the reference it shows.</summary>
    private static readonly (int Picture, Vp9FrameOptions? Options, Vp9Reference? Shows)[] Vp9FrameScript =
    {
        (0, null, null),                                                                                       // a key frame
        (4, new() { Show = false, RefreshLast = false, RefreshAltRef = true }, null),                          // a later picture, hidden
        (1, new() { AltRefSignBias = true }, null),                                                            // no vectors from the frame before: it was hidden
        (2, new() { AltRefSignBias = true, RefreshGolden = true }, null),
        (3, new() { AltRefSignBias = true, KeepProbabilities = false }, null),
        (4, null, Vp9Reference.AltRef),                                                                        // the hidden one's time
        (5, new(), null),
        (6, new() { RefreshLast = false }, null),                                                              // nothing can predict from it
        (7, new(), null),
        (7, null, Vp9Reference.Last),
        (9, new() { Show = false, RefreshLast = false, RefreshGolden = true, KeepProbabilities = false }, null),
        (8, new() { GoldenSignBias = true }, null),
        (9, null, Vp9Reference.Golden),
        (10, new() { RefreshGolden = true, RefreshAltRef = true }, null),
        (11, new() { Show = false, RefreshLast = false, RefreshAltRef = true }, null),
        (11, null, Vp9Reference.AltRef),                                                                       // straight after its hidden frame
        (12, new(), null),                                                                                     // the last coded frame was hidden, though what a player shows is its picture
        (13, null, null),                                                                                      // from here on the encoder's own scheme again
        (14, null, null),
        (15, null, null),
    };

    /// <summary>
    /// The four saved sets of probabilities in turn, and intra-only frames: hidden, starting from set 0 with none, one or all of the sets back at the defaults, some of them the reference
    /// of the frames after them.
    /// </summary>
    private static readonly (int Picture, Vp9FrameOptions? Options, Vp9Reference? Shows)[] Vp9ContextScript =
    {
        (0, null, null),
        (1, new() { Context = 1 }, null),
        (2, new() { Context = 2, RefreshGolden = true }, null),
        (3, new() { Context = 1 }, null),
        (4, new() { KeepProbabilities = false }, null),
        (6, new() { IntraOnly = true, Show = false, RefreshLast = false, RefreshAltRef = true }, null),        // starts from set 0 as it is
        (5, new() { Context = 2, AltRefSignBias = true }, null),
        (6, null, Vp9Reference.AltRef),
        (7, new() { Context = 1 }, null),
        (9, new() { IntraOnly = true, Show = false, Context = 1, ResetContexts = Vp9ContextReset.One }, null), // becomes LAST itself: the next frame predicts from it
        (9, new() { Context = 1 }, null),
        (10, new() { Context = 2 }, null),
        (12, new() { IntraOnly = true, Show = false, RefreshLast = false, RefreshGolden = true, KeepProbabilities = false, ResetContexts = Vp9ContextReset.All }, null),
        (11, new() { Context = 2, GoldenSignBias = true }, null),
        (12, null, Vp9Reference.Golden),
        (13, new() { Context = 3 }, null),
        (14, null, null),
        (15, null, null),
    };

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_FrameOptions_DecodersShowWhatTheEncoderKeeps() => Vp9FrameScriptAsync("frame options", Vp9FrameScript,
        new[] { (288, 288, 80, 0, false, false), (288, 288, 0, 0, false, false), (144, 72, 40, 0, true, false), (70, 50, 30, 0, false, false), (520, 136, 100, 1, false, false) });

    /// <summary>
    /// Intra-only frames and the saved contexts, also in frame parallel mode (whose decoders adapt nothing) and error resilient (whose frames all start from the defaults). libvpx
    /// judges every picture; ffmpeg's own decoder only the eight before the intra-only frame that resets set 1: after such a frame it shows other pictures than libvpx
    /// (<see cref="Vp9FrameOptions.ResetContexts"/>). <see cref="Vp9EncoderGpu_IntraOnlyFramesResettingSetZero_DecodersShowWhatTheEncoderKeeps"/>: every picture, without that.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_IntraOnlyFramesAndContexts_DecodersShowWhatTheEncoderKeeps() => Vp9FrameScriptAsync("intra-only frames and contexts", Vp9ContextScript,
        new[] { (288, 288, 80, 0, false, false), (288, 288, 60, 0, false, true), (144, 72, 40, 0, true, false), (70, 50, 0, 0, false, false), (70, 50, 120, 0, false, true) }, judged: 8);

    /// <summary>The same frames, but the one that resets one set resets set 0, which it starts from itself: ffmpeg's own decoder shows the encoder's pictures too, all of them.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_IntraOnlyFramesResettingSetZero_DecodersShowWhatTheEncoderKeeps() => Vp9FrameScriptAsync("intra-only frames that reset set 0",
        Vp9ContextScript.Select(f => f.Options is { ResetContexts: Vp9ContextReset.One } 
            ? (f.Picture, new Vp9FrameOptions { IntraOnly = true, Show = false, ResetContexts = Vp9ContextReset.One }, f.Shows) : f).ToArray(),
        new[] { (144, 72, 80, 0, false, false), (70, 50, 120, 0, false, true) });

    /// <summary>
    /// A script, in several sizes, lossless, and with frames that are independent of each other's probabilities: both bool coders write the same bytes, our
    /// decoder and ffmpeg show the encoder's reconstruction of every shown frame, a frame that shows a reference is one byte, a hidden frame shares the packet of the next one, and blocks
    /// next to a hidden later picture predict from it. <paramref name="setup"/>: what else changes before frame n. <paramref name="judged"/>: how many pictures ffmpeg's own decoder
    /// has to show like that, from the first one on; what it does with the others is reported. libvpx has to show all.
    /// </summary>
    private async Task Vp9FrameScriptAsync(string title, (int Picture, Vp9FrameOptions? Options, Vp9Reference? Shows)[] script, (int W, int H, int Q, int Tiles, bool Resilient, bool Parallel)[] cases,
        Action<Vp9EncoderGpu, int>? setup = null, int judged = int.MaxValue)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (w, h, q, tiles, resilient, frameParallel) in cases)
            {
                string tag = $"{w}x{h} q{q}{(resilient ? ", error resilient" : "")}{(frameParallel ? ", frame parallel" : "")}";
                using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true, TileColumnsLog2 = tiles, TileRowsLog2 = tiles, ErrorResilient = resilient, FrameParallel = frameParallel, GoldenInterval = 2 };
                using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false, TileColumnsLog2 = tiles, TileRowsLog2 = tiles, ErrorResilient = resilient, FrameParallel = frameParallel, GoldenInterval = 2 };
                using var dec = new Vp9DecoderGpu(acc);
                using var oneByte = acc.Allocate1D<byte>(16);
                var kept = new byte[3][];   // what LAST, GOLDEN and ALTREF have to be
                var expected = new List<byte[]>();
                var packets = new List<(byte[] Bytes, bool Key)>();
                byte[]? hidden = null;
                var sizes = new List<string>();
                long later = 0, blocks = 0;   // blocks of frames with a later picture as a reference: from that one, all of them
                bool whole = true;
                for (int n = 0; n < script.Length && whole; n++)
                {
                    var (picture, options, shows) = script[n];
                    string f = $"{tag} frame {n}";
                    byte[] bytes, recon;
                    bool key = false;
                    if (shows is { } reference)
                    {
                        serial.ShowReference(reference, oneByte.View);
                        int length = parallel.ShowReference(reference, oneByte.View).Length;
                        bytes = await oneByte.View.SubView(0, length).CopyToHostAsync();
                        recon = await parallel.ReadReconAsync();
                        if (!recon.AsSpan().SequenceEqual(kept[(int)reference])) failures.Add($"{f}: {reference} is another picture than the one that was stored there");
                        (kept[0], kept[(int)reference]) = (kept[(int)reference], kept[0]);
                    }
                    else
                    {
                        var (y, u, v) = Vp9AppearingPatchesFrame(w, h, picture);
                        serial.Frame = parallel.Frame = options;
                        setup?.Invoke(serial, n);
                        setup?.Invoke(parallel, n);
                        var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q);
                        (bytes, key) = await parallel.EncodeFrameAsync(y, u, v, w, h, q);
                        if (key != (n == 0)) failures.Add($"{f}: {(key ? "a" : "no")} key frame");
                        if (!a.AsSpan().SequenceEqual(bytes)) { failures.Add($"{f}: {bytes.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); whole = false; }
                        recon = await parallel.ReadReconAsync();
                        if (q == 0 && !recon.AsSpan().SequenceEqual(y.Concat(u).Concat(v).ToArray())) failures.Add($"{f}: lossless, but not the source");
                        if (key) kept[0] = kept[1] = kept[2] = recon;
                        else if (options != null)
                        {
                            if (options.RefreshLast) kept[0] = recon;
                            if (options.RefreshGolden) kept[1] = recon;
                            if (options.RefreshAltRef) kept[2] = recon;
                            if (options.IntraOnly && (await parallel.ReadReferencesAsync())[1..].Any(b => b != 0)) failures.Add($"{f}: an intra-only frame with inter blocks");
                            if (options.AltRefSignBias || options.GoldenSignBias)
                            {
                                var from = await parallel.ReadReferencesAsync();   // intra, LAST, GOLDEN, ALTREF
                                later += from[options.AltRefSignBias ? 3 : 2];
                                blocks += from.Sum();
                            }
                        }
                    }
                    sizes.Add($"{(options is { Show: false } ? options.IntraOnly ? "hidden intra " : "hidden " : shows != null ? "shows " : "")}{bytes.Length}");
                    if (options is { Show: false })
                    {
                        hidden = bytes;
                        continue;
                    }
                    byte[] packet = hidden == null ? bytes : hidden.Concat(bytes).Concat(Vp9Packets.SuperframeIndex(hidden.Length, bytes.Length)).ToArray();
                    int frames = Vp9Packets.Split(packet).Count;
                    if (frames != (hidden == null ? 1 : 2)) failures.Add($"{f}: a packet of {frames} frames");
                    hidden = null;
                    Vp9VideoFrame? shown = null;
                    try { shown = await dec.DecodePacketAsync(packet); }
                    catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); whole = false; }
                    if (whole && (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon))) { failures.Add($"{f}: decoder != encoder reconstruction"); whole = false; }
                    expected.Add(recon);
                    packets.Add((packet, key));
                }
                if (w == 288 && whole && later == 0) failures.Add($"{tag}: no block predicts from the later picture");
                string ffmpeg = "not run";
                if (whole && FfmpegOracle.IsAvailable())
                {
                    var file = new MemoryStream();
                    using (var mux = new WebMWriter(file, leaveOpen: true))
                    {
                        int track = mux.AddVideoTrack(new WebMVideoTrack { CodecId = "V_VP9", Width = w, Height = h, DefaultDurationNs = 62_500_000 });
                        for (int n = 0; n < packets.Count; n++) mux.WriteFrame(track, packets[n].Bytes, (1000L * n + 8) / 16, packets[n].Key, 63);   // 16 fps
                        mux.Finish();
                    }
                    foreach (string decoder in new[] { "libvpx-vp9", "vp9" })   // the reference decoder, and ffmpeg's own
                    {
                        var theirs = FfmpegOracle.DecodeVideoI420(file.ToArray(), ".webm", w, h, new[] { "-c:v", decoder });
                        if (theirs.Count != expected.Count) failures.Add($"{tag}: {decoder} shows {theirs.Count} pictures of {expected.Count}");
                        var others = Enumerable.Range(0, Math.Min(theirs.Count, expected.Count)).Where(n => !theirs[n].AsSpan().SequenceEqual(expected[n])).ToList();
                        ffmpeg = $"{(decoder == "vp9" ? ffmpeg + ", " : "")}{decoder} {theirs.Count} pictures{(others.Count > 0 ? $", not the encoder's: {string.Join(" ", others)}" : "")}";
                        if (others.Any(n => resilient || decoder != "vp9" || n < judged)) failures.Add($"{tag}: {decoder}'s pictures {string.Join(" ", others)} are not the encoder's reconstruction");
                    }
                }
                report.Add($"{tag}: {string.Join(", ", sizes)} B; next to a later picture {later} of {blocks} blocks predict from it; ffmpeg {ffmpeg}");
            }
            using (var enc = new Vp9EncoderGpu(acc) { Frame = new() { Show = false } })
            {
                var (y, u, v) = Vp9AppearingPatchesFrame(64, 64, 0);
                await ThrowsAsync<InvalidOperationException>(() => enc.EncodeFrameAsync(y, u, v, 64, 64, 60), "a hidden frame without one before it");
                using var output = acc.Allocate1D<byte>(16);
                await ThrowsAsync<InvalidOperationException>(() => Task.FromResult(enc.EncodeRepeatFrame(output.View)), "nothing to show again");
                enc.Frame = null;
                await enc.EncodeFrameAsync(y, u, v, 64, 64, 60);
                enc.Frame = new() { IntraOnly = true };
                await ThrowsAsync<InvalidOperationException>(() => enc.EncodeFrameAsync(y, u, v, 64, 64, 60), "an intra-only frame that is shown");
                enc.Frame = new() { IntraOnly = true, Show = false };
                enc.ColorSpace = Vp9ColorSpace.Bt709;
                await ThrowsAsync<InvalidOperationException>(() => enc.EncodeFrameAsync(y, u, v, 64, 64, 60), "an intra-only frame, which means BT.601, among pictures of BT.709");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 {title}, {script.Length} frames: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

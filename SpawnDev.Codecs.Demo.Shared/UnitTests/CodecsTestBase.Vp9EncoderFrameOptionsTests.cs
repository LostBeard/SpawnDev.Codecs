// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Vp9EncoderGpu.Frame and ShowReference: hidden frames, frames that show a stored picture again, which references a frame becomes, sign biases, probabilities a frame
// keeps to itself. The files' part of it (VideoFileEncodeOptions.AltRefInterval) is in CodecsTestBase.VideoFileVp8Tests.cs, together with VP8's.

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
    /// The script above, in several sizes, lossless, and with frames that are independent of each other's probabilities: both bool coders write the same bytes, our
    /// decoder and ffmpeg show the encoder's reconstruction of every shown frame, a frame that shows a reference is one byte, a hidden frame shares the packet of the next one, and blocks
    /// next to a hidden later picture predict from it.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_FrameOptions_DecodersShowWhatTheEncoderKeeps()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (w, h, q, tiles, adapt) in new[] { (288, 288, 80, 0, true), (288, 288, 0, 0, true), (144, 72, 40, 0, false), (70, 50, 30, 0, true), (520, 136, 100, 1, true) })
            {
                string tag = $"{w}x{h} q{q}{(adapt ? "" : ", error resilient")}";
                using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true, TileColumnsLog2 = tiles, TileRowsLog2 = tiles, BackwardAdaptation = adapt, GoldenInterval = 2 };
                using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false, TileColumnsLog2 = tiles, TileRowsLog2 = tiles, BackwardAdaptation = adapt, GoldenInterval = 2 };
                using var dec = new Vp9DecoderGpu(acc);
                using var oneByte = acc.Allocate1D<byte>(16);
                var kept = new byte[3][];   // what LAST, GOLDEN and ALTREF have to be
                var expected = new List<byte[]>();
                var packets = new List<(byte[] Bytes, bool Key)>();
                byte[]? hidden = null;
                var sizes = new List<string>();
                long later = 0, blocks = 0;   // blocks of frames with a later picture as a reference: from that one, all of them
                bool whole = true;
                for (int n = 0; n < Vp9FrameScript.Length && whole; n++)
                {
                    var (picture, options, shows) = Vp9FrameScript[n];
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
                            if (options.AltRefSignBias || options.GoldenSignBias)
                            {
                                var from = await parallel.ReadReferencesAsync();   // intra, LAST, GOLDEN, ALTREF
                                later += from[options.AltRefSignBias ? 3 : 2];
                                blocks += from.Sum();
                            }
                        }
                    }
                    sizes.Add($"{(options is { Show: false } ? "hidden " : shows != null ? "shows " : "")}{bytes.Length}");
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
                    var theirs = FfmpegOracle.DecodeVideoI420(file.ToArray(), ".webm", w, h);
                    ffmpeg = $"{theirs.Count} pictures";
                    if (theirs.Count != expected.Count) failures.Add($"{tag}: ffmpeg shows {theirs.Count} pictures of {expected.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, expected.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(expected[n])) failures.Add($"{tag}: ffmpeg's picture {n} is not the encoder's reconstruction");
                }
                report.Add($"{tag}: {string.Join(", ", sizes)} B; next to a later picture {later} of {blocks} blocks predict from it; ffmpeg {ffmpeg}");
            }
            using (var enc = new Vp9EncoderGpu(acc) { Frame = new() { Show = false } })
            {
                var (y, u, v) = Vp9AppearingPatchesFrame(64, 64, 0);
                await ThrowsAsync<InvalidOperationException>(() => enc.EncodeFrameAsync(y, u, v, 64, 64, 60), "a hidden frame without one before it");
                using var output = acc.Allocate1D<byte>(16);
                await ThrowsAsync<InvalidOperationException>(() => Task.FromResult(enc.EncodeRepeatFrame(output.View)), "nothing to show again");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 frame options, {Vp9FrameScript.Length} frames: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

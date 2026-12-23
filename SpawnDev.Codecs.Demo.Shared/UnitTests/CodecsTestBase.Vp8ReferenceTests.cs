// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What a VP8 frame does with the decoder's three reference frames and its probabilities, hidden frames, and the key frame's player hints
// (Vp8FrameOptions, Vp8KeyFrameHeader; Plans/PLAN-Encoders-Full-Coverage.md, Step 3).

using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// A panning clip in which every frame states its own refresh, copy, sign bias, probability and show fields: a hidden frame of a later picture as
    /// alt-ref, the frames up to it with its sign bias, golden and alt-ref made by every kind of copy and refresh, a frame that becomes no reference,
    /// frames whose probabilities are not kept (a key frame too). Our decoder and ffmpeg show the encoder's reconstruction, a hidden frame shows nothing.
    /// The same clip without the sign biases, and one that keeps every probability, is other bytes: the fields do something.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_ReferenceChoices_DecodeToTheEncodersReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            const Vp8ReferenceCopy Last = Vp8ReferenceCopy.Last, Other = Vp8ReferenceCopy.Other;
            // the picture each frame shows (its time in the clip), and what the frame does; null: the encoder's own choice
            (int Picture, bool Key, Func<bool, bool, Vp8FrameOptions?> Options)[] clip =
            {
                (0, true, (_, _) => null),
                (6, false, (_, _) => new() { Show = false, RefreshLast = false, RefreshAltRef = true }),
                (1, false, (bias, _) => new() { AltRefSignBias = bias }),
                (2, false, (bias, _) => new() { AltRefSignBias = bias }),
                (3, false, (bias, keep) => new() { AltRefSignBias = bias, KeepProbabilities = keep }),
                (4, false, (bias, _) => new() { AltRefSignBias = bias, CopyToGolden = Last }),
                (5, false, (bias, _) => new() { AltRefSignBias = bias, GoldenSignBias = bias, RefreshGolden = true, CopyToAltRef = Last }),
                (6, false, (_, _) => new() { RefreshLast = false }),
                (7, false, (bias, _) => new() { GoldenSignBias = bias, CopyToGolden = Other }),
                (8, false, (_, _) => new() { CopyToGolden = Last, RefreshAltRef = true }),
                (9, false, (_, keep) => new() { CopyToAltRef = Other, KeepProbabilities = keep }),
                (10, false, (_, _) => new() { CopyToAltRef = Other, CopyToGolden = Last }),
                (11, false, (bias, _) => new() { RefreshGolden = true, RefreshAltRef = true, RefreshLast = false, GoldenSignBias = bias, AltRefSignBias = bias }),
                (12, false, (_, _) => null),
                (13, true, (_, keep) => new() { KeepProbabilities = keep }),
                (14, false, (_, _) => null),
                (15, false, (_, keep) => new() { KeepProbabilities = keep }),
                (16, false, (_, _) => null),
            };
            foreach (var (w, h, q) in new[] { (352, 288, 30), (175, 143, 50), (17, 33, 20) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                // tiles that move against each other: neighbours with vectors on different references
                byte[] Plane(int pw, int ph, double scale, int t, int phase)
                {
                    var a = Vp8PanPlane(pw, ph, scale, 2.75, 0.5, t, phase);
                    var b = Vp8PanPlane(pw, ph, scale * 1.6, -3.25, 1.25, t, phase + 2);
                    for (int y = 0; y < ph; y++)
                        for (int x = 0; x < pw; x++)
                            if ((x * 6 / pw + y * 5 / ph) % 2 == 1) a[y * pw + x] = b[y * pw + x];
                    return a;
                }
                string name = $"{w}x{h} q{q}";
                var totals = new List<int>();
                int golden = 0, alt = 0, split = 0;
                string sizes = "";
                foreach (var (bias, keep) in new[] { (true, false), (false, false), (true, true) })
                {
                    string kind = $"{name}, sign bias {(bias ? "on" : "off")}, probabilities {(keep ? "all kept" : "not all kept")}";
                    var packets = new List<byte[]>();
                    var shown = new List<byte[]>();
                    using var dec = new Vp8DecoderGpu(acc);
                    for (int f = 0; f < clip.Length; f++)
                    {
                        var (t, key, options) = clip[f];
                        inter.Frame = options(bias, keep);
                        byte[] y = Plane(w, h, 1, t, 0), u = Plane(cw, ch, 2, t, 1), v = Plane(cw, ch, 2, t, 2);
                        packets.Add(key ? await inter.EncodeKeyFrameAsync(y, u, v, w, h, q) : await inter.EncodeFrameAsync(y, u, v, w, h, q));
                        if (bias && !keep && !key) { golden += inter.LastGoldenMacroblocks; alt += inter.LastAltRefMacroblocks; split += inter.LastOtherSplitMacroblocks; }
                        bool show = inter.Frame?.Show ?? true;
                        var recon = await inter.ReadReconAsync();
                        if (show) shown.Add(recon);
                        int before = failures.Count;
                        var pic = await DecodeOrFailAsync(dec, packets[f], failures, $"{kind}, frame {f}");
                        if (failures.Count != before) continue;
                        if (show != (pic != null)) failures.Add($"{kind}: frame {f} is {(show ? "shown" : "hidden")}, our decoder says otherwise");
                        else if (show && !pic!.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"{kind}: our decoder shows another frame {f} than the encoder's reconstruction");
                    }
                    totals.Add(packets.Sum(p => p.Length));
                    if (sizes == "") sizes = string.Join(" ", packets.Select(p => p.Length));
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < packets.Count; f++) ivf.WriteFrame(packets[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        if (decoded.Count != shown.Count) failures.Add($"{kind}: ffmpeg shows {decoded.Count} frames, expected {shown.Count}");
                        for (int f = 0; f < Math.Min(decoded.Count, shown.Count); f++)
                            if (!decoded[f].AsSpan().SequenceEqual(shown[f])) failures.Add($"{kind}: ffmpeg differs from the encoder's reconstruction at shown frame {f}");
                    }
                }
                inter.Frame = null;
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {clip.Length} VP8 frames with their own reference updates ({golden} golden, {alt} alt-ref macroblocks, {split} of them split): {totals[0]} B " +
                    $"({sizes}); without sign biases {totals[1]} B; every probability kept {totals[2]} B; ffmpeg {FfmpegVerdict(failures, name)}");
                if (golden == 0 || alt == 0 || (w > 100 && split == 0)) failures.Add($"{name}: {golden} golden and {alt} alt-ref macroblocks, {split} of them split, expected all three");
                if (w > 100 && (totals[1] == totals[0] || totals[2] == totals[0])) failures.Add($"{name}: {totals[0]} B, without sign biases {totals[1]}, every probability kept {totals[2]}: expected three sizes");
            }
            // what is refused: a frame copied to a reference it refreshes; the copies decoders disagree on
            foreach (var wrong in new Vp8FrameOptions[]
            {
                new() { RefreshGolden = true, CopyToGolden = Last }, new() { RefreshAltRef = true, CopyToAltRef = Other },
                new() { CopyToGolden = Other, CopyToAltRef = Other }, new() { CopyToGolden = Other, CopyToAltRef = Last },
            })
            {
                bool refused = false;
                try { inter.Frame = wrong; } catch (ArgumentException) { refused = true; }
                if (!refused) failures.Add($"accepted: refresh golden {wrong.RefreshGolden}, alt-ref {wrong.RefreshAltRef}, copy to golden {wrong.CopyToGolden}, to alt-ref {wrong.CopyToAltRef}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The key frame's player hints: the scales stand in the top two bits of the width and the height, the colour space and clamping bits first in the first
    /// partition. They change the header, not the picture: our decoder (and ffmpeg, for the scales) shows the reconstruction of the frames without them.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Vp8InterFrameEncoder_KeyFrameHints_ChangeOnlyTheHeader()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            const int w = 175, h = 143, q = 40, cw = (w + 1) / 2, ch = (h + 1) / 2;
            byte[] y = Vp8PanPlane(w, h, 1, 1, 0, 0, 0), u = Vp8PanPlane(cw, ch, 2, 1, 0, 0, 1), v = Vp8PanPlane(cw, ch, 2, 1, 0, 0, 2);
            var plain = await inter.EncodeKeyFrameAsync(y, u, v, w, h, q);
            var recon = await inter.ReadReconAsync();
            foreach (var hint in new Vp8KeyFrameHeader[]
            {
                new(), new() { HorizontalScale = 1, VerticalScale = 2 }, new() { HorizontalScale = 3 }, new() { VerticalScale = 3 }, new() { NoClampingNeeded = true }, new() { ReservedColorSpace = true },
            })
            {
                string name = $"scales {hint.HorizontalScale} / {hint.VerticalScale}, colour space {hint.ReservedColorSpace}, no clamping {hint.NoClampingNeeded}";
                inter.KeyFrameHeader = hint;
                var packet = await inter.EncodeKeyFrameAsync(y, u, v, w, h, q);
                int gotW = packet[6] | packet[7] << 8, gotH = packet[8] | packet[9] << 8;
                if (gotW != (w | hint.HorizontalScale << 14) || gotH != (h | hint.VerticalScale << 14)) failures.Add($"{name}: size fields {gotW:X4} {gotH:X4}");
                // the first two bits of the first partition, at even probability: its first byte, the split at 128 each time
                int bits = packet[10] >> 6, want = (hint.ReservedColorSpace ? 2 : 0) | (hint.NoClampingNeeded ? 1 : 0);
                if (bits != want) failures.Add($"{name}: the partition starts with {bits}, expected {want}");
                if ((want == 0) != packet.AsSpan(10).SequenceEqual(plain.AsSpan(10))) failures.Add($"{name}: the partitions are {(want == 0 ? "not " : "")}those of the frame without hints");
                using var dec = new Vp8DecoderGpu(acc);
                var pic = await DecodeOrFailAsync(dec, packet, failures, name);
                if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"{name}: our decoder shows another picture");
                if (want != 0 || !FfmpegOracle.IsAvailable()) continue;   // ffmpeg reads the clamping bit as a range and converts
                using var ms = new MemoryStream();
                var ivf = new IvfWriter(ms, "VP80", w, h);
                ivf.WriteFrame(packet, 0);
                ivf.Finish();
                var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                if (decoded.Count != 1 || !decoded[0].AsSpan().SequenceEqual(recon)) failures.Add($"{name}: ffmpeg shows another picture");
            }
            bool refused = false;
            try { inter.KeyFrameHeader = new() { VerticalScale = 4 }; } catch (ArgumentException) { refused = true; }
            if (!refused) failures.Add("a scale of 4 was accepted");
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP8 key frame hints {w}x{h}: ffmpeg {FfmpegVerdict(failures, "")}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

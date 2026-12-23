// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The VP8 inter frame encoder (Vp8InterFrameEncoderGpu, Plans/PLAN-Encoders-Full-Coverage.md Step 3). V1a: a frame that
// repeats its reference (every macroblock ZEROMV on LAST, skipped). After a key frame of Vp8KeyframeEncoderGpu, two such
// frames must decode, in our decoder and in ffmpeg (libvpx), to exactly the key frame's picture, at sizes with partial
// macroblocks and a single pixel. V1b / V1c: a panning picture (quarter pixels): our decoder and ffmpeg show the encoder's
// reconstruction of every frame, the inter frames are much smaller than the key frame at about its error.

using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A packet through our decoder. One it rejects is a failure of the case (null here), not the end of the test: the failures before it stay in the report.</summary>
    private static async Task<Vp8VideoFrame?> DecodeOrFailAsync(Vp8DecoderGpu dec, byte[] packet, List<string> failures, string name)
    {
        try { return await dec.DecodePacketAsync(packet); }
        catch (Vp8DecodeException e) { failures.Add($"{name}: our decoder rejects a packet: {e.Message}"); return null; }
    }

    [TestMethod(Timeout = 600000)]
    public async Task Vp8InterFrameEncoder_RepeatFrames_DecodeToTheKeyFrame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var key = new Vp8KeyframeEncoderGpu(acc);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 40), (17, 33, 10), (1, 1, 60), (834, 470, 100) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
                for (int i = 0; i < y.Length; i++) y[i] = (byte)(((i % w) * 7 + (i / w) * 3) & 255);
                for (int i = 0; i < u.Length; i++) { u[i] = (byte)(90 + (i % cw)); v[i] = (byte)(160 - (i / cw) % 64); }
                var frames = new List<byte[]> { await key.EncodeKeyFrameAsync(y, w, u, cw, v, w, h, q) };
                for (int f = 0; f < 2; f++) frames.Add(await inter.EncodeRepeatFrameAsync(w, h, q));
                string name = $"{w}x{h} q{q}";

                using var dec = new Vp8DecoderGpu(acc);
                var pictures = new List<byte[]>();
                foreach (var packet in frames)
                {
                    var picture = await DecodeOrFailAsync(dec, packet, failures, name);
                    if (picture == null) { failures.Add($"{name}: a frame did not decode to a picture"); break; }
                    pictures.Add(picture.Planes);
                }
                for (int f = 1; f < pictures.Count; f++)
                    if (!pictures[f].AsSpan().SequenceEqual(pictures[0])) failures.Add($"{name}, frame {f}: our decoder shows another picture than the key frame");
                if (FfmpegOracle.IsAvailable())
                {
                    using var ms = new MemoryStream();
                    var ivf = new IvfWriter(ms, "VP80", w, h);
                    for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                    ivf.Finish();
                    var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                    if (decoded.Count != frames.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {frames.Count} frames");
                    for (int f = 0; f < decoded.Count && pictures.Count > 0; f++)
                        if (!decoded[f].AsSpan().SequenceEqual(pictures[0])) failures.Add($"{name}, frame {f}: ffmpeg shows another picture than our decoder's key frame");
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame {frames[0].Length} B, repeat frames {frames[1].Length} / {frames[2].Length} B; " +
                    $"ffmpeg {FfmpegVerdict(failures, name)}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    /// <summary>A smooth textured picture panned by (dx, dy) * t pixels (fractional: sampled from a continuous function).</summary>
    private static byte[] Vp8PanPlane(int w, int h, double scale, double dx, double dy, int t, int phase)
    {
        var p = new byte[w * h];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                double u = (x * scale - dx * t) * 0.11, v = (y * scale - dy * t) * 0.09;
                double val = 128 + 60 * Math.Sin(u + phase) * Math.Cos(v * 0.7) + 35 * Math.Sin(u * 0.37 + v * 1.3);
                p[y * w + x] = (byte)Math.Clamp((int)Math.Round(val), 0, 255);
            }
        return p;
    }

    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_PanningPicture_DecodesToTheEncodersReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var key = new Vp8KeyframeEncoderGpu(acc);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 40), (834, 470, 60), (352, 288, 100), (17, 33, 20) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                const double dx = 2.25, dy = -1.5;
                var levels = new List<int>();
                byte[] Y(int t) => Vp8PanPlane(w, h, 1, dx, dy, t, 0);
                byte[] U(int t) => Vp8PanPlane(cw, ch, 2, dx, dy, t, 1);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 2, dx, dy, t, 2);
                string name = $"{w}x{h} q{q}";
                var frames = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), w, U(0), cw, V(0), w, h, q) };
                inter.Prepare(w, h);
                inter.SetReference(key);
                var recons = new List<byte[]>();
                double error = 0;
                for (int t = 1; t <= 3; t++)
                {
                    frames.Add(await inter.EncodeFrameAsync(Y(t), U(t), V(t), w, h, q));
                    levels.Add(inter.LastFilterLevel);
                    var recon = await inter.ReadReconAsync();
                    recons.Add(recon);
                    var yt = Y(t);
                    double e = 0;
                    for (int k = 0; k < w * h; k++) e += Math.Abs(recon[k] - yt[k]);
                    error = Math.Max(error, e / (w * h));
                }
                using var dec = new Vp8DecoderGpu(acc);
                var pictures = new List<byte[]>();
                foreach (var packet in frames)
                {
                    var picture = await DecodeOrFailAsync(dec, packet, failures, name);
                    if (picture == null) { failures.Add($"{name}: a frame did not decode to a picture"); break; }
                    pictures.Add(picture.Planes);
                }
                for (int t = 1; t < pictures.Count; t++)
                    if (!pictures[t].AsSpan().SequenceEqual(recons[t - 1])) failures.Add($"{name}, frame {t}: our decoder shows another picture than the encoder's reconstruction");
                if (FfmpegOracle.IsAvailable())
                {
                    using var ms = new MemoryStream();
                    var ivf = new IvfWriter(ms, "VP80", w, h);
                    for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                    ivf.Finish();
                    var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                    if (decoded.Count != frames.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {frames.Count} frames");
                    if (pictures.Count > 0 && decoded.Count > 0 && !decoded[0].AsSpan().SequenceEqual(pictures[0])) failures.Add($"{name}: ffmpeg shows another key frame than our decoder");
                    for (int f = 1; f < Math.Min(decoded.Count, frames.Count); f++)
                        if (!decoded[f].AsSpan().SequenceEqual(recons[f - 1])) failures.Add($"{name}, frame {f}: ffmpeg shows another picture than the encoder's reconstruction");
                }
                double keyError = 0;
                if (pictures.Count > 0) { var y0 = Y(0); for (int k = 0; k < w * h; k++) keyError += Math.Abs(pictures[0][k] - y0[k]); keyError /= w * h; }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame {frames[0].Length} B (luma MAE {keyError:F2}), inter frames " +
                    $"{string.Join(" / ", frames.Skip(1).Select(f => f.Length))} B, worst luma MAE {error:F2}, loop filter levels {string.Join(" / ", levels)}; " +
                    $"ffmpeg {FfmpegVerdict(failures, name)}");
                // a coarse quantizer blocks: the filter must be used there (and the decoders must agree with it, above)
                if (q >= 100 && levels.All(l => l == 0)) failures.Add($"{name}: no frame chose a loop filter level");
                if (w * h > 1000 && frames.Skip(1).Any(f => f.Length * 2 > frames[0].Length)) failures.Add($"{name}: an inter frame is more than half the key frame");
                if (error > keyError * 1.5 + 0.5) failures.Add($"{name}: inter frames' luma error {error:F2}, the key frame's {keyError:F2}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_NewObject_IntraMacroblocksCodeLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var key = new Vp8KeyframeEncoderGpu(acc);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 40), (834, 470, 70) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                // frame 1: the background panned a little, and a 96 x 96 object of vertical stripes that frame 0 does not have: the
                // reference cannot predict it, V_PRED can from the object's own row above (diagonal stripes need B_PRED: V2b)
                byte[] Y(int t)
                {
                    var p = Vp8PanPlane(w, h, 1, 1.5, 0.75, t, 0);
                    if (t > 0)
                        for (int y = h / 3; y < Math.Min(h, h / 3 + 96); y++)
                            for (int x = w / 3; x < Math.Min(w, w / 3 + 96); x++) p[y * w + x] = (byte)((x / 6 & 1) != 0 ? 230 : 25);
                    return p;
                }
                byte[] U(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 1);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 2);
                string name = $"{w}x{h} q{q}";
                var results = new List<(int Bytes, double Mae, int Intra)>();
                foreach (bool intraOn in new[] { true, false })
                {
                    var frames = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), w, U(0), cw, V(0), w, h, q) };
                    inter.IntraMacroblocks = intraOn;
                    inter.Prepare(w, h);
                    inter.SetReference(key);
                    frames.Add(await inter.EncodeFrameAsync(Y(1), U(1), V(1), w, h, q));
                    int intra = inter.LastIntraMacroblocks;
                    var recon = await inter.ReadReconAsync();
                    var y1 = Y(1);
                    double mae = 0;
                    for (int k = 0; k < w * h; k++) mae += Math.Abs(recon[k] - y1[k]);
                    mae /= w * h;
                    results.Add((frames[1].Length, mae, intra));
                    using var dec = new Vp8DecoderGpu(acc);
                    await DecodeOrFailAsync(dec, frames[0], failures, name);
                    var pic = await DecodeOrFailAsync(dec, frames[1], failures, name);
                    if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"{name}, intra {(intraOn ? "on" : "off")}: our decoder shows another picture than the encoder's reconstruction");
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        if (decoded.Count != 2 || !decoded[1].AsSpan().SequenceEqual(recon)) failures.Add($"{name}, intra {(intraOn ? "on" : "off")}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                inter.IntraMacroblocks = true;
                var (on, off) = (results[0], results[1]);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, a new vertically striped object: intra macroblocks {on.Intra} -> {on.Bytes} B (luma MAE {on.Mae:F2}), " +
                    $"inter only {off.Bytes} B ({off.Mae:F2}); ffmpeg {FfmpegVerdict(failures, name)}");
                if (on.Intra == 0) failures.Add($"{name}: no macroblock went intra");
                bool notWorse = on.Bytes <= off.Bytes * 1.02 && on.Mae <= off.Mae + 0.05;
                bool better = on.Bytes < off.Bytes * 0.97 || on.Mae < off.Mae - 0.05;
                if (!notWorse || !better) failures.Add($"{name}: intra {on.Bytes} B at MAE {on.Mae:F2}, inter only {off.Bytes} B at {off.Mae:F2}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_DiagonalObject_BPredCodesLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var key = new Vp8KeyframeEncoderGpu(acc);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 40), (834, 470, 70) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                // frame 1: a new 96 x 96 object of DIAGONAL bars of irregular width and brightness, which no 16x16 mode predicts and
                // B_RD_PRED does from the pixels above and to the left. Not regular stripes: with a period of 8 every macroblock is
                // the same, and B_PRED forced on them made the frame 7 to 14 % larger (measured 2026-12-22), so not choosing it is right
                var bars = new byte[96 * 2];
                var rng = new Random(7);
                for (int k = 0; k < bars.Length;)
                {
                    byte level = (byte)rng.Next(20, 236);
                    for (int end = Math.Min(bars.Length, k + rng.Next(2, 8)); k < end; k++) bars[k] = level;
                }
                byte[] Y(int t)
                {
                    var p = Vp8PanPlane(w, h, 1, 1.5, 0.75, t, 0);
                    if (t > 0)
                        for (int y = h / 3; y < Math.Min(h, h / 3 + 96); y++)
                            for (int x = w / 3; x < Math.Min(w, w / 3 + 96); x++) p[y * w + x] = bars[x - w / 3 - (y - h / 3) + 96];
                    return p;
                }
                byte[] U(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 1);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 2);
                string name = $"{w}x{h} q{q}";
                var results = new List<(int Bytes, double Mae, int Intra)>();
                foreach (bool bPred in new[] { true, false })
                {
                    var frames = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), w, U(0), cw, V(0), w, h, q) };
                    inter.BPredMacroblocks = bPred;
                    inter.Prepare(w, h);
                    inter.SetReference(key);
                    frames.Add(await inter.EncodeFrameAsync(Y(1), U(1), V(1), w, h, q));
                    var recon = await inter.ReadReconAsync();
                    var y1 = Y(1);
                    double mae = 0;
                    for (int k = 0; k < w * h; k++) mae += Math.Abs(recon[k] - y1[k]);
                    results.Add((frames[1].Length, mae / (w * h), inter.LastIntraMacroblocks));
                    using var dec = new Vp8DecoderGpu(acc);
                    await DecodeOrFailAsync(dec, frames[0], failures, name);
                    var pic = await DecodeOrFailAsync(dec, frames[1], failures, name);
                    if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"{name}, B_PRED {(bPred ? "on" : "off")}: our decoder shows another picture than the encoder's reconstruction");
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        if (decoded.Count != 2 || !decoded[1].AsSpan().SequenceEqual(recon)) failures.Add($"{name}, B_PRED {(bPred ? "on" : "off")}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                inter.BPredMacroblocks = true;
                var (on, off) = (results[0], results[1]);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, a new object of diagonal bars: B_PRED on {on.Bytes} B (luma MAE {on.Mae:F2}, {on.Intra} intra), " +
                    $"16x16 modes only {off.Bytes} B ({off.Mae:F2}, {off.Intra} intra); ffmpeg {FfmpegVerdict(failures, name)}");
                bool notWorse = on.Bytes <= off.Bytes * 1.02 && on.Mae <= off.Mae + 0.05;
                bool better = on.Bytes < off.Bytes * 0.97 || on.Mae < off.Mae - 0.05;
                if (!notWorse || !better) failures.Add($"{name}: B_PRED {on.Bytes} B at MAE {on.Mae:F2}, 16x16 only {off.Bytes} B at {off.Mae:F2}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
    /// <summary>
    /// V4b SPLITMV: textured objects that move apart from the panning background, their edges off the macroblock grid, so the
    /// macroblocks on an edge hold two motions. With SPLITMV the frames must be smaller at no higher error than without, and our
    /// decoder and ffmpeg must show the encoder's reconstruction (every partitioning's syntax, the sub-block vector contexts).
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_MovingObjects_SplitMvCodesLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 20), (352, 288, 60), (834, 470, 40) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                // the background pans by (1.5, 0.75) pixels a frame; the objects (52 x 44, every 97 x 83 pixels) by (-3, 2), with a texture of their own
                byte[] Y(int t)
                {
                    var p = Vp8PanPlane(w, h, 1, 1.5, 0.75, t, 0);
                    for (int oy = 21; oy + 60 < h; oy += 83)
                        for (int ox = 37; ox + 60 < w; ox += 97)
                            for (int y = 0; y < 44; y++)
                                for (int x = 0; x < 52; x++)
                                {
                                    int px = ox + x - 3 * t, py = oy + y + 2 * t;
                                    if ((px >= 0) & (px < w) & (py >= 0) & (py < h))
                                        p[py * w + px] = (byte)(128 + 70 * Math.Sin(x * 0.55 + ox) * Math.Cos(y * 0.45) + 30 * Math.Sin((x + y) * 0.21));
                                }
                    return p;
                }
                byte[] U(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 1);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 2);
                string name = $"{w}x{h} q{q}";
                var results = new List<(int Bytes, double Mae, int Split)>();
                foreach (bool split in new[] { true, false })
                {
                    inter.SplitMacroblocks = split;
                    var frames = new List<byte[]> { await inter.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) };
                    using var dec = new Vp8DecoderGpu(acc);
                    await DecodeOrFailAsync(dec, frames[0], failures, name);
                    var recons = new List<byte[]> { await inter.ReadReconAsync() };
                    int bytes = 0, splits = 0;
                    double mae = 0;
                    for (int t = 1; t <= 3; t++)
                    {
                        frames.Add(await inter.EncodeFrameAsync(Y(t), U(t), V(t), w, h, q));
                        recons.Add(await inter.ReadReconAsync());
                        bytes += frames[t].Length;
                        splits += inter.LastSplitMacroblocks;
                        var y = Y(t);
                        for (int k = 0; k < w * h; k++) mae += Math.Abs(recons[t][k] - y[k]);
                        var pic = await DecodeOrFailAsync(dec, frames[t], failures, name);
                        if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recons[t])) failures.Add($"{name}, SPLITMV {(split ? "on" : "off")}: our decoder shows another frame {t} than the encoder's reconstruction");
                    }
                    results.Add((bytes, mae / (3.0 * w * h), splits));
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        for (int f = 0; f < frames.Count; f++)
                            if (decoded.Count != frames.Count || !decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, SPLITMV {(split ? "on" : "off")}: ffmpeg differs from the encoder's reconstruction at frame {f}");
                    }
                }
                inter.SplitMacroblocks = true;
                var (on, off) = (results[0], results[1]);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, objects moving over a pan, 3 inter frames: SPLITMV on {on.Bytes} B (luma MAE {on.Mae:F2}, {on.Split} split), " +
                    $"off {off.Bytes} B ({off.Mae:F2}); ffmpeg {FfmpegVerdict(failures, name)}");
                if (on.Split == 0) failures.Add($"{name}: no macroblock is split");
                if (off.Split != 0) failures.Add($"{name}: {off.Split} macroblocks are split with SPLITMV off");
                if (on.Bytes > off.Bytes * 0.98 || on.Mae > off.Mae + 0.03) failures.Add($"{name}: SPLITMV {on.Bytes} B at MAE {on.Mae:F2}, without {off.Bytes} B at {off.Mae:F2}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The probabilities of modes and motion vectors, updated by the frames that need them: tiles that each move by their own vector, another one every
    /// frame (new vectors everywhere), some with a new texture (intra macroblocks). With the updates the inter frames are smaller than on the default
    /// probabilities at the same error; our decoder and ffmpeg show the encoder's reconstruction, also over a second key frame, which puts the
    /// decoder's probabilities back to the defaults.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_ModeAndVectorProbabilities_CodeLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            const int Frames = 7, SecondKey = 4, Tile = 40;
            foreach (var (w, h, q) in new[] { (352, 288, 30), (352, 288, 80), (834, 470, 60), (17, 33, 40) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                byte[] Plane(int pw, int ph, int tile, int t, int phase)
                {
                    var p = new byte[pw * ph];
                    for (int y = 0; y < ph; y++)
                        for (int x = 0; x < pw; x++)
                        {
                            int n = y / tile * 31 + x / tile;
                            // where the tile is after t steps of its own, uneven, walk (a step is up to 6 pixels, in quarters)
                            double dx = 0, dy = 0;
                            for (int s = 1; s <= t; s++)
                            {
                                uint r = (uint)(n * 7919 + s * 104729 + 12345) * 2654435761u;
                                dx += ((int)(r >> 8 & 31) - 16) * 0.375;
                                dy += ((int)(r >> 16 & 31) - 16) * 0.375;
                            }
                            double scale = tile / (double)Tile, u = (x - dx * scale) / scale, v = (y - dy * scale) / scale;
                            int texture = n % 9 == t ? n + 5 * t : n;   // a new texture for this frame
                            double val = 128 + 55 * Math.Sin(u * 0.31 + texture + phase) * Math.Cos(v * 0.27 - texture) + 25 * Math.Sin((u + v) * 0.17 + texture);
                            p[y * pw + x] = (byte)Math.Clamp((int)Math.Round(val), 0, 255);
                        }
                    return p;
                }
                var planes = Enumerable.Range(0, Frames).Select(t => (Y: Plane(w, h, Tile, t, 0), U: Plane(cw, ch, Tile / 2, t, 1), V: Plane(cw, ch, Tile / 2, t, 2))).ToList();
                string name = $"{w}x{h} q{q}";
                var results = new List<(int Bytes, double Mae, int Intra)>();
                foreach (bool updates in new[] { true, false })
                {
                    inter.ModeProbabilityUpdates = updates;
                    string kind = $"{name}, updates {(updates ? "on" : "off")}";
                    var frames = new List<byte[]>();
                    var recons = new List<byte[]>();
                    using var dec = new Vp8DecoderGpu(acc);
                    int bytes = 0, intra = 0;
                    double mae = 0;
                    for (int t = 0; t < Frames; t++)
                    {
                        var (y, u, v) = planes[t];
                        bool key = t is 0 or SecondKey;
                        frames.Add(key ? await inter.EncodeKeyFrameAsync(y, u, v, w, h, q) : await inter.EncodeFrameAsync(y, u, v, w, h, q));
                        recons.Add(await inter.ReadReconAsync());
                        var pic = await DecodeOrFailAsync(dec, frames[t], failures, kind);
                        if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recons[t])) failures.Add($"{kind}: our decoder shows another frame {t} than the encoder's reconstruction");
                        if (key) continue;
                        bytes += frames[t].Length;
                        intra += inter.LastIntraMacroblocks;
                        for (int k = 0; k < w * h; k++) mae += Math.Abs(recons[t][k] - y[k]) / (double)(w * h * (Frames - 2));
                    }
                    results.Add((bytes, mae, intra));
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        for (int f = 0; f < frames.Count; f++)
                            if (decoded.Count != frames.Count || !decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{kind}: ffmpeg differs from the encoder's reconstruction at frame {f}");
                    }
                }
                inter.ModeProbabilityUpdates = true;
                var (on, off) = (results[0], results[1]);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, tiles with a new vector each frame, {Frames - 2} inter frames: mode and vector probability updates on {on.Bytes} B " +
                    $"(luma MAE {on.Mae:F2}, {on.Intra} intra), off {off.Bytes} B ({off.Mae:F2}, {off.Intra} intra); ffmpeg {FfmpegVerdict(failures, name)}");
                // a tiny picture has too few vectors to pay for an update
                if (on.Bytes > off.Bytes || (w > 100 && on.Bytes == off.Bytes) || on.Mae > off.Mae + 0.03) failures.Add($"{name}: with the updates {on.Bytes} B at MAE {on.Mae:F2}, without {off.Bytes} B at {off.Mae:F2}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The loop filter's settings (simple filter, sharpness, reference and mode deltas), the quantizer deltas and the versions 1 to 3 (bilinear prediction,
    /// full-pixel chroma vectors): each alone and all together, on a key frame,
    /// inter frames and a repeated frame, with other deltas in the middle of the stream (which an inter frame then sends) and none at its end. Our decoder and
    /// ffmpeg show the encoder's reconstruction, each setting changes the pictures, a finer chroma quantizer gives a smaller chroma error.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_FilterAndQuantizerSettings_DecodeToTheEncodersReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            const int w = 175, h = 143, q = 70, cw = (w + 1) / 2, ch = (h + 1) / 2, Frames = 8, Change = 3, Repeat = 4, None = 6;
            // a panning picture with fine detail and an object that moves against it: zero, other and split vectors, intra macroblocks
            byte[] Plane(int pw, int ph, double scale, int t, int phase)
            {
                var p = Vp8PanPlane(pw, ph, scale, 1.25, 0.5, t, phase);
                for (int y = 0; y < ph; y++)
                    for (int x = 0; x < pw; x++)
                    {
                        double sx = x * scale, sy = y * scale, ox = sx - 40 - 5 * t, oy = sy - 30 - 3 * t;
                        double fine = 14 * Math.Sin((sx - 1.25 * t) * 1.7 + sy * 0.6 + phase);
                        bool still = sy > 110, moving = (ox >= 0) & (ox < 37) & (oy >= 0) & (oy < 29);
                        double v = still ? 90 + 40 * Math.Sin(sx * 0.4 + phase) : moving ? 128 + 70 * Math.Sin(ox * 0.7 + phase) * Math.Cos(oy * 0.5) : p[y * pw + x] + fine;
                        p[y * pw + x] = (byte)Math.Clamp((int)Math.Round(v), 0, 255);
                    }
                return p;
            }
            var clip = Enumerable.Range(0, Frames).Select(t => (Y: Plane(w, h, 1, t, 0), U: Plane(cw, ch, 2, t, 1), V: Plane(cw, ch, 2, t, 2))).ToList();
            // libvpx's own deltas
            int[] references = { 2, 0, -2, -2 }, modes = { 4, -2, 2, 4 };
            var cases = new (string Name, Vp8FilterOptions? Filter, Vp8FilterOptions? Then, Vp8QuantizerDeltas Quantizer, int Version)[]
            {
                ("default", null, null, default, 0),
                ("simple filter", new() { Simple = true }, new() { Simple = true }, default, 0),
                ("sharpness 4", new() { Sharpness = 4 }, new() { Sharpness = 4 }, default, 0),
                ("sharpness 7", new() { Sharpness = 7 }, new() { Sharpness = 7 }, default, 0),
                ("deltas", new() { ReferenceDeltas = references, ModeDeltas = modes }, new() { ReferenceDeltas = new[] { -9, 0, 5, 20 }, ModeDeltas = new[] { 0, 12, -12, 0 } }, default, 0),
                ("finer chroma", null, null, new(UvDc: -15, UvAc: -15), 0),
                ("other quantizers", null, null, new(Y1Dc: -7, Y2Dc: 5, Y2Ac: -11, UvDc: 3, UvAc: 15), 0),
                ("version 1", null, null, default, 1),
                ("version 2", null, null, default, 2),
                ("version 3", null, null, default, 3),
                ("everything", new() { Sharpness = 2, ModeDeltas = modes }, new() { Simple = true, Sharpness = 5, ReferenceDeltas = references }, new(15, -15, 9, -4, -8), 3),
            };
            var report = new List<string>();
            List<byte[]>? plain = null;
            double plainChroma = 0;
            foreach (var (name, filter, then, quantizer, version) in cases)
            {
                inter.Version = (Vp8Version)version;
                inter.Filter = filter;
                inter.QuantizerDeltas = quantizer;
                var frames = new List<byte[]>();
                var recons = new List<byte[]>();
                var levels = new List<int>();
                using var dec = new Vp8DecoderGpu(acc);
                double luma = 0, chroma = 0;
                for (int t = 0; t < Frames; t++)
                {
                    var (y, u, v) = clip[t];
                    if (t == Change && !ReferenceEquals(filter, then)) inter.Filter = then;
                    if (t == None) inter.Filter = null;
                    frames.Add(t == 0 ? await inter.EncodeKeyFrameAsync(y, u, v, w, h, q)
                        : t == Repeat ? await inter.EncodeRepeatFrameAsync(w, h, q)
                        : await inter.EncodeFrameAsync(y, u, v, w, h, q));
                    recons.Add(await inter.ReadReconAsync());
                    if (t != Repeat) levels.Add(inter.LastFilterLevel);
                    if ((frames[t][0] >> 1 & 7) != version) failures.Add($"{name}: frame {t} says version {frames[t][0] >> 1 & 7}");
                    var pic = await DecodeOrFailAsync(dec, frames[t], failures, name);
                    if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recons[t])) failures.Add($"{name}: our decoder shows another frame {t} than the encoder's reconstruction");
                    if (t == Repeat) continue;
                    for (int k = 0; k < w * h; k++) luma += Math.Abs(recons[t][k] - y[k]) / (double)(w * h * (Frames - 1));
                    for (int k = 0; k < cw * ch; k++)
                        chroma += (Math.Abs(recons[t][w * h + k] - u[k]) + Math.Abs(recons[t][w * h + cw * ch + k] - v[k])) / (double)(2 * cw * ch * (Frames - 1));
                }
                if (FfmpegOracle.IsAvailable())
                {
                    using var ms = new MemoryStream();
                    var ivf = new IvfWriter(ms, "VP80", w, h);
                    for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                    ivf.Finish();
                    var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                    for (int f = 0; f < frames.Count; f++)
                        if (decoded.Count != frames.Count || !decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}: ffmpeg differs from the encoder's reconstruction at frame {f}");
                }
                report.Add($"{name} {frames.Sum(f => f.Length)} B (error {luma:F2} / {chroma:F2}, levels {string.Join(",", levels)})");
                if (levels.Take(None - 1).All(l => l == 0)) failures.Add($"{name}: no frame is filtered, so the filter's settings are not tested");
                if (plain == null) { plain = recons; plainChroma = chroma; continue; }
                if (recons[1].AsSpan().SequenceEqual(plain[1])) failures.Add($"{name}: frame 1 is the default's");
                if (name == "finer chroma" && !(chroma < plainChroma * 0.95)) failures.Add($"{name}: a chroma error of {chroma:F2}, {plainChroma:F2} without");
            }
            inter.Version = 0;
            inter.Filter = null;
            inter.QuantizerDeltas = default;
            foreach (var bad in new Vp8FilterOptions[] { new() { Sharpness = 8 }, new() { ReferenceDeltas = new[] { 0, 0, 0 } }, new() { ModeDeltas = new[] { 0, 64, 0, 0 } } })
            {
                bool threw = false;
                try { inter.Filter = bad; } catch (ArgumentException) { threw = true; }
                if (!threw) failures.Add("a filter setting out of range was accepted");
            }
            bool refused = false;
            try { inter.QuantizerDeltas = new(UvAc: -16); } catch (ArgumentException) { refused = true; }
            if (!refused) failures.Add("a quantizer delta of -16 was accepted");
            refused = false;
            try { inter.Version = (Vp8Version)4; } catch (ArgumentException) { refused = true; }
            if (!refused) failures.Add("version 4 was accepted");
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP8 filter, quantizer and version settings, {Frames} frames {w}x{h} q{q}: {string.Join("; ", report)}; ffmpeg {FfmpegVerdict(failures, "")}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// V4c golden and alt-ref: two pictures that take turns (a cut and back, as in a dialogue). The key frame shows A, frames 1 .. 3 B,
    /// then A and B alternate. With a golden refresh every third frame, golden is B's frame 3 and alt-ref the key frame's A when A
    /// returns: the returning picture is predicted from the reference that holds it, not coded again. Our decoder and ffmpeg must show
    /// the encoder's reconstruction (the reference bits, the refresh and copy fields, the order they apply in).
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_ReturningPictures_GoldenAndAltRefCodeLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 40), (175, 143, 20) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                int[] shows = { 0, 1, 1, 1, 0, 1, 0, 0, 1 };   // the picture of each frame
                byte[] Y(int t) => Vp8PanPlane(w, h, shows[t] == 0 ? 1 : 1.7, 0.25, 0, t, shows[t] * 3);
                byte[] U(int t) => Vp8PanPlane(cw, ch, 2, 0.25, 0, t, 1 + shows[t]);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 2, 0.25, 0, t, 2 + shows[t]);
                string name = $"{w}x{h} q{q}";
                var results = new List<(int Bytes, double Mae, int Golden, int Alt)>();
                foreach (bool on in new[] { true, false })
                {
                    inter.GoldenReferences = on;
                    inter.GoldenInterval = 3;
                    var frames = new List<byte[]>();
                    var recons = new List<byte[]>();
                    using var dec = new Vp8DecoderGpu(acc);
                    int bytes = 0, golden = 0, alt = 0;
                    double mae = 0;
                    for (int t = 0; t < shows.Length; t++)
                    {
                        frames.Add(t == 0 ? await inter.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) : await inter.EncodeFrameAsync(Y(t), U(t), V(t), w, h, q));
                        recons.Add(await inter.ReadReconAsync());
                        if (t > 0) { bytes += frames[t].Length; golden += inter.LastGoldenMacroblocks; alt += inter.LastAltRefMacroblocks; }
                        var y = Y(t);
                        for (int k = 0; k < w * h; k++) mae += Math.Abs(recons[t][k] - y[k]);
                        var pic = await DecodeOrFailAsync(dec, frames[t], failures, name);
                        if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recons[t])) failures.Add($"{name}, golden {(on ? "on" : "off")}: our decoder shows another frame {t} than the encoder's reconstruction");
                    }
                    results.Add((bytes, mae / ((double)shows.Length * w * h), golden, alt));
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        for (int f = 0; f < frames.Count; f++)
                            if (decoded.Count != frames.Count || !decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, golden {(on ? "on" : "off")}: ffmpeg differs from the encoder's reconstruction at frame {f}");
                    }
                }
                inter.GoldenReferences = true;
                inter.GoldenInterval = 7;
                var (with, without) = (results[0], results[1]);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, two pictures taking turns, {shows.Length - 1} inter frames: golden / alt-ref on {with.Bytes} B (luma MAE {with.Mae:F2}, " +
                    $"{with.Golden} golden and {with.Alt} alt-ref macroblocks), off {without.Bytes} B ({without.Mae:F2}); ffmpeg {FfmpegVerdict(failures, name)}");
                if (with.Golden == 0 || with.Alt == 0) failures.Add($"{name}: {with.Golden} golden and {with.Alt} alt-ref macroblocks, expected both");
                if (without.Golden + without.Alt != 0) failures.Add($"{name}: golden / alt-ref macroblocks with the references off");
                if (with.Bytes > without.Bytes * 0.7 || with.Mae > without.Mae + 0.1) failures.Add($"{name}: golden / alt-ref {with.Bytes} B at MAE {with.Mae:F2}, without {without.Bytes} B at {without.Mae:F2}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// V4d segments: a region map with quantizers and filter levels relative to the frame's, the same absolute, and the map by activity. Our
    /// decoder and ffmpeg must show the encoder's reconstruction (the header's data, the map and its probabilities, each segment's
    /// quantizers and filter level, a map kept by the frames that do not send it, one sent again after a frame without segments); the
    /// map travels only when it changed; the finely quantized region is closer to the source than the coarse one.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_Segments_DecodeWithTheirOwnQuantizers()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 40), (175, 143, 70) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2, mbCols = (w + 15) / 16, mbRows = (h + 15) / 16;
                // fine detail (every block has a residual), panning; the left half of the picture with a little of it, for the activity map
                byte[] Y(int t)
                {
                    var p = Vp8PanPlane(w, h, 1, 0.75, 0.25, t, 0);
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++)
                        {
                            double fine = Math.Sin((x - 0.75 * t) * 1.9 + y * 0.7) * Math.Cos((y - 0.25 * t) * 1.6);
                            p[y * w + x] = (byte)Math.Clamp((int)Math.Round(p[y * w + x] + fine * (x < w / 2 ? 3 : 34)), 0, 255);
                        }
                    return p;
                }
                byte[] U(int t) => Vp8PanPlane(cw, ch, 2, 0.75, 0.25, t, 1);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 2, 0.75, 0.25, t, 2);
                // the four segments as columns; at "moved" one macroblock more in each
                byte[] Map(int moved)
                {
                    var m = new byte[mbCols * mbRows];
                    for (int k = 0; k < m.Length; k++) m[k] = (byte)Math.Min(3, (k % mbCols + moved) * 4 / mbCols);
                    return m;
                }
                using var map = acc.Allocate1D(Map(0));
                const int MapChanges = 3, NoSegments = 5, Frames = 8;
                foreach (var (kind, segments) in new[]
                {
                    ("relative", new Vp8Segments { Quantizer = new[] { -30, 0, 12, 40 }, FilterLevel = new[] { -6, 0, 3, 12 }, Map = map.View }),
                    ("absolute", new Vp8Segments { Absolute = true, Quantizer = new[] { 10, 40, 60, 110 }, FilterLevel = new[] { 2, 0, 12, 40 }, Map = map.View }),
                    ("by activity", Vp8Segments.AdaptiveQuantization()),
                })
                {
                    string name = $"{w}x{h} q{q} {kind}";
                    map.View.CopyFromCPU(Map(0));
                    inter.Segments = segments;
                    var frames = new List<byte[]>();
                    var recons = new List<byte[]>();
                    var sent = new List<bool>();
                    var error = new double[4];
                    var pixels = new int[4];
                    using var dec = new Vp8DecoderGpu(acc);
                    int bytes = 0;
                    for (int t = 0; t < Frames; t++)
                    {
                        if (t == MapChanges) map.View.CopyFromCPU(Map(1));
                        frames.Add(t == 0 ? await inter.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q)
                            : t == NoSegments ? await inter.EncodeRepeatFrameAsync(w, h, q)
                            : await inter.EncodeFrameAsync(Y(t), U(t), V(t), w, h, q));
                        recons.Add(await inter.ReadReconAsync());
                        sent.Add(t != NoSegments && inter.LastSegmentMapSent);
                        bytes += frames[t].Length;
                        var pic = await DecodeOrFailAsync(dec, frames[t], failures, name);
                        if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recons[t])) failures.Add($"{name}: our decoder shows another frame {t} than the encoder's reconstruction");
                        if (t == NoSegments) continue;
                        var source = Y(t);
                        var where = Map(t < MapChanges ? 0 : 1);
                        for (int y = 0; y < h; y++)
                            for (int x = 0; x < w; x++)
                            {
                                int s = where[y / 16 * mbCols + x / 16];
                                error[s] += Math.Abs(recons[t][y * w + x] - source[y * w + x]);
                                pixels[s]++;
                            }
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        for (int f = 0; f < frames.Count; f++)
                            if (decoded.Count != frames.Count || !decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}: ffmpeg differs from the encoder's reconstruction at frame {f}");
                    }
                    var mae = Enumerable.Range(0, 4).Select(s => error[s] / Math.Max(1, pixels[s])).ToArray();
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {bytes} B in {Frames} frames, luma MAE by map column {string.Join(" / ", mae.Select(m => $"{m:F2}"))}, " +
                        $"map sent in frames {string.Join(",", Enumerable.Range(0, Frames).Where(t => sent[t]))}; ffmpeg {FfmpegVerdict(failures, name)}");
                    if (segments.Map != null)
                    {
                        // the key frame, the changed map, the first frame with segments after one without
                        var expected = new[] { 0, MapChanges, NoSegments + 1 };
                        for (int t = 0; t < Frames; t++)
                            if (sent[t] != expected.Contains(t)) failures.Add($"{name}: frame {t} {(sent[t] ? "sent" : "did not send")} the map");
                        if (mae[2] * 1.3 > mae[3]) failures.Add($"{name}: the coarse segment's error {mae[3]:F2}, a finer one's {mae[2]:F2} on the same detail");
                    }
                }
                inter.Segments = null;
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The bool encoders stop after so many macroblocks and go on in the next launch, so that no launch grows with the picture: the frames must
    /// not depend on where they stop. A key frame and two inter frames with 1, 7 and more macroblocks than the picture has a launch, against the
    /// default; with one token partition, with four, and with more partitions than macroblock rows.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_LaunchSizes_WriteTheSameFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q, parts) in new[] { (175, 143, 8, 1), (175, 143, 40, 4), (16, 40, 10, 8) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                inter.TokenPartitions = parts;
                async Task<List<byte[]>> EncodeAsync(int? macroblocks)
                {
                    Vp8InterFrameEncoderGpu.MbsPerLaunchOverride = macroblocks;
                    try
                    {
                        var frames = new List<byte[]>();
                        for (int t = 0; t < 3; t++)
                        {
                            byte[] y = Vp8PanPlane(w, h, 2.5, 0.75, 0.5, t, 0), u = Vp8PanPlane(cw, ch, 3, 0.75, 0.5, t, 1), v = Vp8PanPlane(cw, ch, 3, 0.75, 0.5, t, 2);
                            frames.Add(t == 0 ? await inter.EncodeKeyFrameAsync(y, u, v, w, h, q) : await inter.EncodeFrameAsync(y, u, v, w, h, q));
                        }
                        return frames;
                    }
                    finally { Vp8InterFrameEncoderGpu.MbsPerLaunchOverride = null; }
                }
                var expected = await EncodeAsync(null);
                foreach (int macroblocks in new[] { 1, 7, 1000 })
                {
                    var frames = await EncodeAsync(macroblocks);
                    for (int t = 0; t < 3; t++)
                        if (!frames[t].AsSpan().SequenceEqual(expected[t]))
                            failures.Add($"{w}x{h} q{q}, {parts} partitions: frame {t} with {macroblocks} macroblocks a launch is {frames[t].Length} bytes, others than the {expected[t].Length} by default");
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h} q{q}, {parts} partitions: {string.Join(", ", expected.Select(f => f.Length))} bytes, the same for 1, 7 and 1000 macroblocks a launch: {failures.Count == 0}");
                inter.TokenPartitions = 0;
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// V4e token partitions: the same three frames with 1, 2, 4 and 8 partitions. Which partition a row's tokens are in changes no decision:
    /// the reconstructions are the same, our decoder and ffmpeg show them, and each partition past the first costs its size field and its
    /// coder's end. 16 x 40 has fewer macroblock rows than partitions (empty ones).
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_TokenPartitions_ShowTheSamePictures()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 20), (175, 143, 50), (16, 40, 10) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                byte[] Y(int t) => Vp8PanPlane(w, h, 2.5, 0.75, 0.5, t, 0);
                byte[] U(int t) => Vp8PanPlane(cw, ch, 3, 0.75, 0.5, t, 1);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 3, 0.75, 0.5, t, 2);
                List<byte[]>? one = null, oneRecons = null;
                string sizes = "";
                foreach (int parts in new[] { 1, 2, 4, 8 })
                {
                    string name = $"{w}x{h} q{q}, {parts} partitions";
                    inter.TokenPartitions = parts;
                    var frames = new List<byte[]>();
                    var recons = new List<byte[]>();
                    using var dec = new Vp8DecoderGpu(acc);
                    for (int t = 0; t < 3; t++)
                    {
                        frames.Add(t == 0 ? await inter.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) : await inter.EncodeFrameAsync(Y(t), U(t), V(t), w, h, q));
                        recons.Add(await inter.ReadReconAsync());
                        var pic = await DecodeOrFailAsync(dec, frames[t], failures, name);
                        if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recons[t])) failures.Add($"{name}: our decoder shows another frame {t} than the encoder's reconstruction");
                    }
                    one ??= frames;
                    oneRecons ??= recons;
                    for (int t = 0; t < 3; t++)
                    {
                        if (!recons[t].AsSpan().SequenceEqual(oneRecons[t])) failures.Add($"{name}: frame {t} is another picture than with one partition");
                        int more = frames[t].Length - one[t].Length;
                        if (more < 3 * (parts - 1) || more > 10 * (parts - 1)) failures.Add($"{name}: frame {t} is {more} bytes longer than with one partition, expected {3 * (parts - 1)} .. {10 * (parts - 1)}");
                    }
                    sizes += $" {parts}: {frames.Sum(f => f.Length)} B";
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        for (int f = 0; f < frames.Count; f++)
                            if (decoded.Count != frames.Count || !decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}: ffmpeg differs from the encoder's reconstruction at frame {f}");
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h} q{q}, 3 frames by token partitions:{sizes}; ffmpeg {FfmpegVerdict(failures, $"{w}x{h} q{q}")}");
                inter.TokenPartitions = 0;
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 900000)]
    public async Task Vp8InterFrameEncoder_KeyFrames_EveryIntraMode()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var dcKey = new Vp8KeyframeEncoderGpu(acc);
            using var enc = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            // kind 0 smooth, 1 diagonal stripes over the right half (B_PRED's ground), 2 a flat left half (DC) and vertical stripes on
            // the right (V_PRED from the row above): every key frame luma mode gets used.
            // maxMae bounds both encoders' luma error (CUDA and WebGPU: DC only 3.42, 3.30, 0.01, 5.89, 1.98, 29): "not worse than DC only"
            // alone passed on an RX 590 (OpenCL) whose DC-only pictures were garbage (41 to 210)
            foreach (var (w, h, q, kind, maxMae) in new[] { (352, 288, 40, 1, 4.0), (352, 288, 60, 0, 4.0), (352, 288, 40, 2, 1.0), (834, 470, 70, 1, 7.0), (17, 33, 20, 1, 3.0), (1, 1, 60, 1, 32.0) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                bool striped = kind != 0;
                byte[] Y(int t)
                {
                    var p = Vp8PanPlane(w, h, 1, 1.5, 0.75, t, 0);
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++)
                        {
                            if (kind == 1 && x >= w / 2) p[y * w + x] = (byte)((((x + 1) + y) / 5 & 1) != 0 ? 210 : 45);
                            if (kind == 2) p[y * w + x] = x < w / 2 ? (byte)120 : (byte)((x / 4 & 1) != 0 ? 200 : 60);
                        }
                    return p;
                }
                byte[] U(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 1);
                byte[] V(int t) => Vp8PanPlane(cw, ch, 2, 1.5, 0.75, t, 2);
                string name = $"{w}x{h} q{q} {(kind == 0 ? "smooth" : kind == 1 ? "diagonal stripes" : "flat + vertical stripes")}";
                var y0 = Y(0);
                byte[] dcUnit = await dcKey.EncodeKeyFrameAsync(y0, w, U(0), cw, V(0), w, h, q);
                using (var d0 = new Vp8DecoderGpu(acc))
                {
                    var dcPic = await d0.DecodePacketAsync(dcUnit);
                    double dcErr = Mae(dcPic!.Planes, y0, w, h);
                    var frames = new List<byte[]> { await enc.EncodeKeyFrameAsync(y0, U(0), V(0), w, h, q) };
                    var recons = new List<byte[]> { await enc.ReadReconAsync() };
                    double keyErr = Mae(recons[0], y0, w, h);
                    int keyIntra = enc.LastIntraMacroblocks, keyLevel = enc.LastFilterLevel;
                    for (int t = 1; t <= 2; t++)
                    {
                        frames.Add(await enc.EncodeFrameAsync(Y(t), U(t), V(t), w, h, q));
                        recons.Add(await enc.ReadReconAsync());
                    }
                    using var dec = new Vp8DecoderGpu(acc);
                    for (int f = 0; f < frames.Count; f++)
                    {
                        var pic = await DecodeOrFailAsync(dec, frames[f], failures, name);
                        if (pic == null || !pic.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, frame {f}: our decoder shows another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        using var ms = new MemoryStream();
                        var ivf = new IvfWriter(ms, "VP80", w, h);
                        for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                        ivf.Finish();
                        var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                        if (decoded.Count != frames.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {frames.Count} frames");
                        for (int f = 0; f < Math.Min(decoded.Count, frames.Count); f++)
                            if (!decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame DC only {dcUnit.Length} B (luma MAE {dcErr:F2}), every mode {frames[0].Length} B " +
                        $"({keyErr:F2}; {keyIntra} macroblocks, loop filter {keyLevel}); inter frames on it {frames[1].Length} / {frames[2].Length} B; " +
                        $"ffmpeg {FfmpegVerdict(failures, name)}");
                    if (dcErr > maxMae) failures.Add($"{name}: the DC-only encoder's key frame is wrong (luma MAE {dcErr:F2}, at most {maxMae:F2}), so it is no yardstick");
                    if (keyErr > maxMae) failures.Add($"{name}: the key frame's luma MAE is {keyErr:F2}, at most {maxMae:F2} expected");
                    if (w * h < 1000) continue;   // tiny pictures: no size comparison
                    // kind 2 covers the DC / V key frame modes (decoders, red-check); its stripes sit on the 4x4 grid, so the DC-only
                    // encoder codes it almost losslessly (MAE 0.01) and any rate saving costs error against that: no quality bound
                    if (kind == 2) continue;
                    bool notWorse = frames[0].Length <= dcUnit.Length * 1.02 && keyErr <= dcErr + 0.05;
                    bool better = frames[0].Length < dcUnit.Length * 0.97 || keyErr < dcErr - 0.05;
                    if (!notWorse || (striped && !better))
                        failures.Add($"{name}: every mode {frames[0].Length} B at MAE {keyErr:F2}, DC only {dcUnit.Length} B at {dcErr:F2}");
                }
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }

        static double Mae(byte[] a, byte[] b, int w, int h)
        {
            double e = 0;
            for (int k = 0; k < w * h; k++) e += Math.Abs(a[k] - b[k]);
            return e / (w * h);
        }
    }
}

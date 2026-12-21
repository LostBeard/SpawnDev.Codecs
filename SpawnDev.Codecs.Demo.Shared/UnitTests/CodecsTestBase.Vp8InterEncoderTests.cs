// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The VP8 inter frame encoder (Vp8InterFrameEncoderGpu, Plans/PLAN-Encoders-Full-Coverage.md Step 3). V1a: a frame that
// repeats its reference (every macroblock ZEROMV on LAST, skipped). After a key frame of Vp8KeyframeEncoderGpu, two such
// frames must decode, in our decoder and in ffmpeg (libvpx), to exactly the key frame's picture, at sizes with partial
// macroblocks and a single pixel. V1b / V1c: a panning picture (quarter pixels): our decoder and ffmpeg show the encoder's
// reconstruction of every frame, the inter frames are much smaller than the key frame at about its error.

using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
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
                    var picture = await dec.DecodePacketAsync(packet);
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
                    $"ffmpeg {(FfmpegOracle.IsAvailable() ? "decoded them" : "not here")}");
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
                    var picture = await dec.DecodePacketAsync(packet);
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
                    for (int f = 0; f < Math.Min(decoded.Count, pictures.Count); f++)
                        if (!decoded[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name}, frame {f}: ffmpeg shows another picture than our decoder");
                }
                double keyError = 0;
                if (pictures.Count > 0) { var y0 = Y(0); for (int k = 0; k < w * h; k++) keyError += Math.Abs(pictures[0][k] - y0[k]); keyError /= w * h; }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame {frames[0].Length} B (luma MAE {keyError:F2}), inter frames " +
                    $"{string.Join(" / ", frames.Skip(1).Select(f => f.Length))} B, worst luma MAE {error:F2}, loop filter levels {string.Join(" / ", levels)}; " +
                    $"ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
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
                    await dec.DecodePacketAsync(frames[0]);
                    var pic = await dec.DecodePacketAsync(frames[1]);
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
                    $"inter only {off.Bytes} B ({off.Mae:F2}); ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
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
                // frame 1: a new 96 x 96 object of DIAGONAL stripes, which no 16x16 mode predicts and the 4x4 diagonal modes do
                byte[] Y(int t)
                {
                    var p = Vp8PanPlane(w, h, 1, 1.5, 0.75, t, 0);
                    if (t > 0)
                        for (int y = h / 3; y < Math.Min(h, h / 3 + 96); y++)
                            for (int x = w / 3; x < Math.Min(w, w / 3 + 96); x++) p[y * w + x] = (byte)(((x + y) / 4 & 1) != 0 ? 220 : 35);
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
                    await dec.DecodePacketAsync(frames[0]);
                    var pic = await dec.DecodePacketAsync(frames[1]);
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
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, a new diagonally striped object: B_PRED on {on.Bytes} B (luma MAE {on.Mae:F2}, {on.Intra} intra), " +
                    $"16x16 modes only {off.Bytes} B ({off.Mae:F2}, {off.Intra} intra); ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                bool notWorse = on.Bytes <= off.Bytes * 1.02 && on.Mae <= off.Mae + 0.05;
                bool better = on.Bytes < off.Bytes * 0.97 || on.Mae < off.Mae - 0.05;
                if (!notWorse || !better) failures.Add($"{name}: B_PRED {on.Bytes} B at MAE {on.Mae:F2}, 16x16 only {off.Bytes} B at {off.Mae:F2}");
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
            // the right (V_PRED from the row above): every key frame luma mode gets used
            foreach (var (w, h, q, kind) in new[] { (352, 288, 40, 1), (352, 288, 60, 0), (352, 288, 40, 2), (834, 470, 70, 1), (17, 33, 20, 1), (1, 1, 60, 1) })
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
                        var pic = await dec.DecodePacketAsync(frames[f]);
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
                        $"ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                    if (w * h < 1000) continue;   // tiny pictures: only that every decoder agrees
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

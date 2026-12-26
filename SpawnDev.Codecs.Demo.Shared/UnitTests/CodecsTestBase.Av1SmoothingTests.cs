// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Hidden AV1 frames from pictures that are averaged with their neighbours in time (Av1InterFrameEncoderGpu.SmoothAsync). The scenes are computed, so what a picture is without its noise is known:
// the average has to be much closer to that, of a picture that stands still and of one that moves; pictures of another scene must leave no trace, and without noise nothing may change.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A plane of samples in the encoder's bytes.</summary>
    private static byte[] Av1SmoothingPlane(int w, int h, int bits, Func<int, int, double> value)
    {
        var plane = new byte[w * h * (bits > 8 ? 2 : 1)];
        for (int k = 0; k < w * h; k++)
        {
            int s = (int)Math.Round(Math.Clamp(value(k % w, k / w), 0, 255) * ((1 << bits) - 1) / 255);
            if (bits > 8) { plane[2 * k] = (byte)s; plane[2 * k + 1] = (byte)(s >> 8); }
            else plane[k] = (byte)s;
        }
        return plane;
    }

    /// <summary>Mean squared difference of two planes, in 8-bit samples.</summary>
    private static double Av1SmoothingError(byte[] a, byte[] b, int bits)
    {
        double sum = 0;
        int size = bits > 8 ? 2 : 1, samples = a.Length / size;
        for (int k = 0; k < samples; k++)
        {
            double d = size == 2 ? (a[2 * k] | a[2 * k + 1] << 8) - (b[2 * k] | b[2 * k + 1] << 8) : a[k] - b[k];
            sum += d * d;
        }
        return sum / samples / Math.Pow(4, bits - 8);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_Smoothing_TakesTheNoiseOnly()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), grey = new(Monochrome: true);
            const int own = 3;
            // what is left of the noise's squared error, luma and chroma: guesses, seven pictures of equal weight would leave a seventh
            foreach (var (name, w, h, sigma, speed, cut, format, most) in new (string, int, int, double, double, bool, Av1StreamFormat, double)[]
            {
                ("stands still", 208, 146, 5, 0, false, default, 0.4),
                ("moves", 208, 146, 5, 1.25, false, default, 0.6),
                ("moves, 10 bits 4:4:4", 176, 144, 4, 0.75, false, deep, 0.6),
                ("grey only", 176, 144, 5, 0, false, grey, 0.4),
                ("other scenes around", 208, 146, 3, 0, true, default, 1.02),
                ("no noise", 208, 146, 0, 0, false, default, 0),
            })
            {
                try
                {
                    int bits = format.BitDepth, cw = format.Chroma == ChromaSampling.Yuv444 ? w : (w + 1) / 2, ch = format.Chroma == ChromaSampling.Yuv444 ? h : (h + 1) / 2;
                    (byte[] Y, byte[] U, byte[] V) Picture(int f, bool noisy)
                    {
                        var random = new Random(1000 + f);
                        double Noise() => noisy ? sigma * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()) : 0;
                        bool other = cut & f != own;
                        double Scene(double x, double y, double size) => other ? 128 + 100 * Math.Sign(Math.Sin((x + 3 * f) * 0.4 / size) * Math.Cos(y * 0.3 / size))
                            : 128 + 40 * Math.Sin((x + speed * f / size) * 0.09 * size) + 30 * Math.Cos((y + speed * f / size / 2) * 0.11 * size) + 6 * Math.Sin((x * 0.5 + y * 0.3) * size + speed * f * 0.65);
                        double part = (double)w / cw;
                        return (Av1SmoothingPlane(w, h, bits, (x, y) => Scene(x, y, 1) + Noise()), Av1SmoothingPlane(cw, ch, bits, (x, y) => 128 + (Scene(x, y, part) - 128) / 2 + Noise()),
                            Av1SmoothingPlane(cw, ch, bits, (x, y) => 128 - (Scene(x, y, part) - 128) / 2 + Noise()));
                    }
                    using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
                    enc.FramesAhead = 1;
                    enc.Format = format;
                    var tiles = layouts.GetTileLayout(w, h);
                    var first = Picture(0, true);
                    byte[] key = await enc.EncodeKeyFrameAsync(first.Y, first.U, first.V, w, h, 60, tiles);
                    byte[] keyRecon = await enc.ReadReconAsync();
                    var smooth = await enc.SmoothAsync(f => Picture(f, true), own, new[] { 2, 4, 1, 5, 0, 6 }, w, h, 60, tiles);
                    var (clean, noise) = (Picture(own, false), Picture(own, true));
                    double y0 = Av1SmoothingError(noise.Y, clean.Y, bits), y1 = Av1SmoothingError(smooth.Y, clean.Y, bits);
                    double c0 = Av1SmoothingError(noise.U, clean.U, bits) + Av1SmoothingError(noise.V, clean.V, bits), c1 = Av1SmoothingError(smooth.U, clean.U, bits) + Av1SmoothingError(smooth.V, clean.V, bits);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h}, {name}: noise {sigma} estimated as {enc.LastNoise:F2}; squared error of luma {y0:F2} -> {y1:F2}, of chroma {c0:F2} -> {c1:F2}");
                    if (Math.Abs(enc.LastNoise - sigma) > 0.5 + 0.3 * sigma) failures.Add($"{name}: noise of {sigma} estimated as {enc.LastNoise:F2}");
                    if (sigma == 0 && !(smooth.Y.AsSpan().SequenceEqual(noise.Y) && smooth.U.AsSpan().SequenceEqual(noise.U) && smooth.V.AsSpan().SequenceEqual(noise.V))) failures.Add($"{name}: a picture that stands still is changed");
                    if (sigma > 0 && y1 > y0 * most) failures.Add($"{name}: luma error {y1:F2}, {y0:F2} before");
                    if (sigma > 0 && !format.Monochrome && c1 > c0 * most) failures.Add($"{name}: chroma error {c1:F2}, {c0:F2} before");

                    // the encoder's references are what they were: a hidden frame of the average and the frames before it decode to the reconstruction
                    using var dec = new Av1DecoderGpu(acc);
                    enc.CodeAhead = 1;
                    byte[] hidden = await enc.EncodeFrameAsync(smooth.Y, smooth.U, smooth.V, w, h, 60, tiles);
                    byte[] hiddenRecon = await enc.ReadReconAsync();
                    enc.CodeAhead = null;
                    var second = Picture(1, true);
                    byte[] between = await enc.EncodeFrameAsync(second.Y, second.U, second.V, w, h, 60, tiles);
                    byte[] betweenRecon = await enc.ReadReconAsync();
                    var units = new[] { key, hidden.Concat(between).ToArray(), enc.ShowAhead() };
                    var expected = new[] { keyRecon, betweenRecon, hiddenRecon };
                    for (int f = 0; f < units.Length; f++)
                    {
                        var decoded = await dec.DecodePacketAsync(units[f]);
                        if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(expected[f])) failures.Add($"{name}: unit {f} decodes to another picture than the encoder's reconstruction");
                    }
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A file whose hidden frames come from averaged pictures, then one with an averaged key frame and quantizers by what later pictures need too, shows every picture in its place, in our decoder and
    /// in ffmpeg.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_Av1_SmoothedHiddenFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 176, h = 144, frames = 18;
            float[] Grey(int t)
            {
                var random = new Random(t);
                var f = new float[w * h];
                for (int k = 0; k < f.Length; k++)
                    f[k] = (float)((128 + 40 * Math.Sin((k % w + t * 1.25) * 0.09) + 30 * Math.Cos((k / w + t * 0.5) * 0.11) + 8 * (random.NextDouble() + random.NextDouble() - 1)) / 255);
                return f;
            }
            var clip = Enumerable.Range(0, frames).Select(Grey).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            string report = "";
            foreach (var (reach, ofKey, ahead) in new[] { (0, 0, 0), (3, 0, 0), (3, 6, 8) })
            {
                (encoder.HiddenSmoothingReach, encoder.KeySmoothingReach, encoder.Av1LookAhead) = (reach, ofKey, ahead);
                byte[] file = await encoder.EncodeAsync(clip, w, h, 25, 1, null, new() { Codec = VideoCodec.Av1, FrameChannels = 1, QIndex = 90, AltRefInterval = 8, AltRefLevels = 2 });
                using var dec = new Av1DecoderGpu(acc);
                var pictures = new List<byte[]>();
                await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"reach {reach}: {pictures.Count} pictures decoded, {frames} encoded");
                double most = 0;
                for (int f = 0; f < Math.Min(pictures.Count, frames); f++)
                {
                    double off = 0;
                    for (int k = 0; k < w * h; k++) off += Math.Abs(pictures[f][k] - (16 + 219 * (double)clip[f][k])) / (w * h);
                    most = Math.Max(most, off);
                }
                if (most > 6) failures.Add($"reach {reach}: a picture is another one (luma off by {most:F1})");
                report += $"; {reach} on either side{(ahead > 0 ? $", the key frame with {ofKey}, quantizers by {ahead} pictures" : "")}: {file.Length} B, luma off by at most {most:F2}";
                if (!FfmpegOracle.IsAvailable()) continue;
                var theirs = FfmpegOracle.DecodeVideoI420(file, ".mp4", w, h);
                if (theirs.Count != pictures.Count) failures.Add($"reach {reach}: ffmpeg decoded {theirs.Count} pictures");
                for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                    if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"reach {reach}, picture {f}: ffmpeg's differs from ours");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 file of {frames} noisy pictures {w}x{h}, hidden frames averaged{report}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

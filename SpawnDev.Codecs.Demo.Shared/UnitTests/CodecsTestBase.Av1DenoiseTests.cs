// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Noise taken out of films and pictures and described as film grain (Av1GrainEstimatorGpu): the denoiser and the noise model against libaom's own functions (TestData/Av1Grain/SOURCES.md), and
// AV1 and AVIF files made with it.

using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;
using Av1FilmGrainParams = SpawnDev.Codecs.Video.Av1.Decoder.Av1FilmGrainParams;   // (the reference parser has one of its own)

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string Av1GrainPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Av1Grain.";

    /// <summary>
    /// Picture <paramref name="k"/> of a film that moves slowly, with a camera's noise and without: planes one behind the other, above 8 bits two bytes a sample. In integers, the same that
    /// scripts/video/libaom_ref/make_grain_films.py makes.
    /// </summary>
    private static (byte[] Noisy, byte[] Clean) NoisyPicture(int w, int h, ChromaSampling chroma, int depth, int k, int strength)
    {
        int sx = chroma is ChromaSampling.Yuv420 or ChromaSampling.Yuv422 ? 1 : 0, sy = chroma == ChromaSampling.Yuv420 ? 1 : 0, cw = (w + sx) >> sx, ch = (h + sy) >> sy, size = depth > 8 ? 2 : 1;
        var noisy = new byte[(w * h + 2 * cw * ch) * size];
        var clean = new byte[noisy.Length];
        uint random = (uint)(12345 + k);
        int at = 0;
        for (int plane = 0; plane < 3; plane++)
        {
            int pw = plane == 0 ? w : cw, ph = plane == 0 ? h : ch;
            var white = new int[ph + 2, pw + 2];
            for (int y = 0; y < ph + 2; y++) for (int x = 0; x < pw + 2; x++) white[y, x] = Next();
            for (int y = 0; y < ph; y++)
                for (int x = 0; x < pw; x++)
                {
                    int light = plane == 0 ? Luma(x, y) : Luma(x << sx, y << sy), v = plane == 0 ? light : plane == 1 ? 110 + y * 40 / h : 150 - x * 40 / w;
                    int g = 4 * white[y + 1, x + 1] + 2 * white[y + 1, x] + white[y, x + 1];
                    Put(noisy, (v * 4096 + (g * strength * (64 + light) >> 6)) >> 12);
                    Put(clean, v);
                    at++;
                }
        }
        return (noisy, clean);

        int Luma(int x, int y) => 30 + (x + k) * 170 / w + ((x / 48 + y / 48) % 3 == 1 ? 40 : 0);
        int Next()
        {
            int sum = 0;
            for (int i = 0; i < 4; i++)
            {
                random = random * 1664525 + 1013904223;
                sum += (int)(random >> 24);
            }
            return sum - 510;
        }
        void Put(byte[] to, int value)
        {
            value = Math.Clamp(value, 0, 255) << (depth - 8);
            to[at * size] = (byte)value;
            if (size == 2) to[2 * at + 1] = (byte)(value >> 8);
        }
    }

    private static int[] PlaneSizes(int w, int h, ChromaSampling chroma, int depth)
    {
        int sx = chroma is ChromaSampling.Yuv420 or ChromaSampling.Yuv422 ? 1 : 0, sy = chroma == ChromaSampling.Yuv420 ? 1 : 0, size = depth > 8 ? 2 : 1, each = ((w + sx) >> sx) * ((h + sy) >> sy) * size;
        return new[] { w * h * size, each, each };
    }

    /// <summary>A picture's planes in buffers of their own.</summary>
    private static MemoryBuffer1D<byte, Stride1D.Dense>[] UploadPlanes(Accelerator acc, byte[] picture, int[] sizes)
    {
        int at = 0;
        return sizes.Select(n =>
        {
            var buffer = acc.Allocate1D(picture[at..(at + n)]);
            at += n;
            return buffer;
        }).ToArray();
    }

    /// <summary>
    /// The noise of films in every format, measured between their pictures and the same without noise: libaom's tables, every number, and new ones at the same pictures. Told as this library tells
    /// another noise, it is another at the fourth picture, where it becomes twice as strong, and nowhere else.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Av1NoiseModel_IsLibaoms()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            var failures = new List<string>();
            foreach (var (name, w, h, chroma, depth, strength) in new[]
            {
                ("m420_8", 160, 128, ChromaSampling.Yuv420, 8, 12), ("m444_10", 96, 128, ChromaSampling.Yuv444, 10, 10), ("m422_8", 130, 98, ChromaSampling.Yuv422, 8, 14),
                ("m420_12", 128, 98, ChromaSampling.Yuv420, 12, 8),
            })
            {
                using var libaoms = new Av1GrainEstimatorGpu(acc, w, h, chroma, depth, monochrome: false, fullRange: true, asLibaom: true);
                using var own = new Av1GrainEstimatorGpu(acc, w, h, chroma, depth, monochrome: false, fullRange: true);
                int[] sizes = PlaneSizes(w, h, chroma, depth);
                var segments = new List<Av1FilmGrainSegment>();
                var findings = new List<Av1NoiseModel.Finding>();
                Av1FilmGrainParams? grain = null;
                long start = 0;
                for (int k = 0; k < 5; k++)
                {
                    var (noisy, clean) = NoisyPicture(w, h, chroma, depth, k, k >= 3 ? 2 * strength : strength);
                    var pictures = UploadPlanes(acc, noisy, sizes).Concat(UploadPlanes(acc, clean, sizes)).ToArray();
                    var views = pictures.Select(b => b.View).ToArray();
                    var found = await libaoms.CompareAsync(views[..3], views[3..]);
                    if (found == Av1NoiseModel.Finding.Another)
                    {
                        long now = k * 10000000L / 25;
                        segments.Add(new(TimeSpan.FromTicks(start), TimeSpan.FromTicks(now), grain!));
                        start = now;
                    }
                    grain = libaoms.Model.Grain();
                    if (grain == null) failures.Add($"{name}, picture {k + 1}: no grain");
                    else if (segments.Count > 0) grain.GrainSeed = 0;     // (as the tool writes it)
                    findings.Add(await own.CompareAsync(views[..3], views[3..]));
                    foreach (var buffer in pictures) buffer.Dispose();
                }
                if (grain != null) segments.Add(new(TimeSpan.FromTicks(start), TimeSpan.MaxValue, grain));
                string expected = System.Text.Encoding.ASCII.GetString(ReadEmbedded(Av1GrainPrefix + name + ".tbl")).Replace("\r", ""), table = new Av1FilmGrainTable(segments).ToString();
                if (table != expected) failures.Add($"{name}: not libaom's table but\n{table}");
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {segments.Count} grains as libaom tells them apart; as we do: {string.Join(", ", findings)}");
                for (int k = 0; k < 5; k++)
                    if (findings[k] != (k == 3 ? Av1NoiseModel.Finding.Another : Av1NoiseModel.Finding.AsBefore)) failures.Add($"{name}, picture {k + 1}: its noise is found to be: {findings[k]}");
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The denoiser leaves of a picture what libaom's does, but for its dither, which moves samples by 1; and the same in launches of single rows of blocks.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Av1Denoiser_IsLibaoms()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            var failures = new List<string>();
            foreach (var (name, w, h, chroma, depth, strength, level) in new[] { ("m420_8", 160, 128, ChromaSampling.Yuv420, 8, 12, 50), ("m444_10", 96, 128, ChromaSampling.Yuv444, 10, 10, 25) })
            {
                byte[] noisy = NoisyPicture(w, h, chroma, depth, 0, strength).Noisy;
                int[] sizes = PlaneSizes(w, h, chroma, depth);
                var planes = UploadPlanes(acc, noisy, sizes);
                using var estimator = new Av1GrainEstimatorGpu(acc, w, h, chroma, depth, monochrome: false, fullRange: true);
                using var inRows = new Av1GrainEstimatorGpu(acc, w, h, chroma, depth, monochrome: false, fullRange: true) { MostWork = 1 };
                await estimator.TakeNoiseAsync(planes[0].View, planes[1].View, planes[2].View, level);
                await inRows.TakeNoiseAsync(planes[0].View, planes[1].View, planes[2].View, level);
                int[] ours = await estimator.CleanSamplesAsync(), again = await inRows.CleanSamplesAsync();
                if (!ours.AsSpan().SequenceEqual(again)) failures.Add($"{name}: another picture when each launch has one row of blocks");
                using var packed = new GZipStream(new MemoryStream(ReadEmbedded(Av1GrainPrefix + name + "_clean.bin.gz")), CompressionMode.Decompress);
                using var bytes = new MemoryStream();
                packed.CopyTo(bytes);
                byte[] file = bytes.ToArray();
                Equal(sizes.Sum(), file.Length, $"{name}: libaom's bytes");
                int most = 0;
                double sum = 0, moved = 0;
                for (int i = 0; i < ours.Length; i++)
                {
                    int Of(byte[] picture) => depth == 8 ? picture[i] : picture[2 * i] | picture[2 * i + 1] << 8;
                    int d = ours[i] - Of(file);
                    most = Math.Max(most, Math.Abs(d));
                    sum += d;
                    moved += Math.Pow(ours[i] - Of(noisy), 2);
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: up to {most} from libaom's, {sum / ours.Length:F4} on average; the noise taken out has a deviation of {Math.Sqrt(moved / ours.Length):F3}");
                if (most > 1 || Math.Abs(sum / ours.Length) > 0.02) failures.Add($"{name}: up to {most} and on average {sum / ours.Length:F4} from libaom's picture");
                foreach (var plane in planes) plane.Dispose();
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Noisy films coded without their noise: the files are much smaller, what is coded is nearer to the film without noise than the noisy one was, and what is shown is as noisy as before. dav1d
    /// shows the same pictures.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Av1DenoiseLevel_IsSmallerAndLooksTheSame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 160, h = 128, frames = 7;
            using var encoder = new VideoFileEncoderGpu(acc);
            using var dec = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            // R, G and B are the three planes of a 4:4:4 film
            var source = Enumerable.Range(0, frames).Select(_ => new float[w * h * 3]).ToList();
            double[][] noisy = new double[frames][], clean = new double[frames][];
            for (int k = 0; k < frames; k++)
            {
                var (rough, smooth) = NoisyPicture(w, h, ChromaSampling.Yuv444, 8, k, 14);
                for (int i = 0; i < w * h; i++) for (int c = 0; c < 3; c++) source[k][i * 3 + c] = rough[c * w * h + i] / 255f;
                (noisy[k], clean[k]) = (Luma(rough), Luma(smooth));
            }
            double[] Luma(byte[] planes) => Enumerable.Range(0, w * h).Select(i => 16 + (65.481 * planes[i] + 128.553 * planes[w * h + i] + 24.966 * planes[2 * w * h + i]) / 255).ToArray();
            double noise = Rms(noisy.SelectMany(p => p).ToArray(), clean.SelectMany(p => p).ToArray());
            foreach (var (name, options) in new (string, VideoFileEncodeOptions)[]
            {
                ("4:2:0", new()),
                ("4:4:4, 10 bits, hidden frames", new() { Av1BitDepth = 10, Av1Chroma = ChromaSampling.Yuv444, AltRefInterval = 4, AltRefLevels = 2, Container = VideoContainer.WebM }),
                ("no colour, a bitrate", new() { Av1Monochrome = true, VideoBitrate = 200_000, QIndex = null }),
            })
            {
                var asked = options with { Codec = VideoCodec.Av1, QIndex = options.VideoBitrate == null ? 60 : null };
                byte[] file = await encoder.EncodeAsync(source, w, h, 25, 1, null, asked with { Av1DenoiseLevel = 35 }), plain = await encoder.EncodeAsync(source, w, h, 25, 1, null, asked);
                var shown = await PicturesAsync(file, grain: true);
                var bare = await PicturesAsync(file, grain: false);
                if (shown.Count != frames || bare.Count != frames)
                {
                    failures.Add($"{name}: {shown.Count} and {bare.Count} pictures of {frames}");
                    continue;
                }
                double scale = 1 << (asked.Av1BitDepth - 8);
                double[] Of(List<Av1VideoFrame> pictures) => pictures.SelectMany(p => Enumerable.Range(0, w * h).Select(i => (asked.Av1BitDepth == 8 ? p.Planes[i] : p.Planes[2 * i] | p.Planes[2 * i + 1] << 8) / scale)).ToArray();
                double[] seen = Of(shown), coded = Of(bare);
                double added = Rms(seen, coded), left = Rms(coded, clean.SelectMany(p => p).ToArray());
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {file.Length} bytes, with the noise coded {plain.Length}; the film's noise {noise:F2}, the grain {added:F2}, what is coded is {left:F2} from the film without noise");
                if (asked.VideoBitrate == null && file.Length > 0.6 * plain.Length) failures.Add($"{name}: {file.Length} bytes against {plain.Length} with the noise");
                if (added < 0.65 * noise || added > 1.35 * noise) failures.Add($"{name}: grain of {added:F2} for noise of {noise:F2}");
                if (left > 0.7 * noise) failures.Add($"{name}: what is coded is {left:F2} from the film without its noise of {noise:F2}");
                if (OperatingSystem.IsBrowser() || !FfmpegOracle.IsAvailable()) continue;
                bool mono = asked.Av1Monochrome;
                int bytes = mono ? w * h : shown[0].Planes.Length;
                var theirs = FfmpegOracle.DecodeVideo(file, asked.Container == VideoContainer.WebM ? ".webm" : ".mp4", mono ? "gray" : asked.Av1Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : "yuv420p", bytes);
                if (theirs.Count != frames) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures");
                for (int n = 0; n < Math.Min(theirs.Count, frames); n++)
                    if (!shown[n].Planes.AsSpan(0, bytes).SequenceEqual(theirs[n])) failures.Add($"{name}, picture {n + 1}: not what ffmpeg shows");
            }
            foreach (var (what, wrong) in new (string, VideoFileEncodeOptions)[]
            {
                ("level 0", new() { Av1DenoiseLevel = 0 }), ("level 51", new() { Av1DenoiseLevel = 51 }), ("lossless", new() { Av1DenoiseLevel = 25, QIndex = 0 }),
                ("with an ISO", new() { Av1DenoiseLevel = 25, Av1FilmGrainIso = 400 }),
            })
            {
                bool refused = false;
                try { await encoder.EncodeAsync(source, w, h, 25, 1, null, wrong with { Codec = VideoCodec.Av1 }); }
                catch (ArgumentException) { refused = true; }
                if (!refused) failures.Add($"{what}: not refused");
            }
            NoFailures(failures);

            async Task<List<Av1VideoFrame>> PicturesAsync(byte[] of, bool grain)
            {
                dec.ApplyFilmGrain = grain;
                var list = new List<Av1VideoFrame>();
                await foreach (var p in dec.DecodeFileAsync(of)) list.Add(p);
                return list;
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }

        static double Rms(double[] a, double[] b)
        {
            double sum = 0;
            for (int i = 0; i < a.Length; i++) sum += (a[i] - b[i]) * (a[i] - b[i]);
            return Math.Sqrt(sum / a.Length);
        }
    }

    /// <summary>AVIF pictures without their noise: much smaller, and about as noisy when they are shown; of luma alone, in colour and as a grid.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL,GiantShader")]
    public async Task AvifEncoderGpu_DenoiseLevel_IsSmallerAndLooksTheSame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 256, h = 160;
            using var encoder = new AvifEncoderGpu(acc);
            using var decoder = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            var (noisy, clean) = NoisyPicture(w, h, ChromaSampling.Yuv444, 8, 0, 14);
            foreach (var (name, grey, options) in new[]
            {
                ("in colour", false, new AvifEncodeOptions { Quality = 70 }), ("grey", true, new AvifEncodeOptions { Quality = 70, BitDepth = 10 }),
                ("R, G and B in a grid", false, new AvifEncodeOptions { Quality = 70, MatrixCoefficients = 0, Chroma = ChromaSampling.Yuv444, GridColumns = 2, GridRows = 1 }),
            })
            {
                byte[] pixels = Pixels(noisy, grey), without = Pixels(clean, grey);
                byte[] file = await encoder.EncodeAsync(pixels, w, h, options with { DenoiseLevel = name == "in colour" ? 35 : 50 }), plain = await encoder.EncodeAsync(pixels, w, h, options);
                byte[] shown = (await decoder.DecodeAsync(file)).Pixels;
                // (against the noise that the other file shows: fewer colours than pixels have less of it)
                double before = Noise((await decoder.DecodeAsync(plain)).Pixels), after = Noise(shown);
                double Noise(byte[] of)
                {
                    double sum = 0;
                    for (int i = 0; i < w * h; i++) sum += Math.Pow(of[4 * i + 1] - without[4 * i + 1], 2);
                    return Math.Sqrt(sum / (w * h));
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF {name}: {file.Length} bytes, with the noise coded {plain.Length}; green's noise {Noise(pixels):F2}, that file shows {before:F2}, the one with grain {after:F2}");
                if (file.Length > 0.6 * plain.Length) failures.Add($"{name}: {file.Length} bytes against {plain.Length} with the noise");
                if (after < 0.6 * before || after > 1.4 * before) failures.Add($"{name}: noise of {after:F2} shown for {before:F2}");
            }
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(Pixels(noisy, false), w, h, new AvifEncodeOptions { DenoiseLevel = 25, Lossless = true }), "lossless");
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(Pixels(noisy, false), w, h, new AvifEncodeOptions { DenoiseLevel = 25, FilmGrainIso = 400 }), "with an ISO");
            NoFailures(failures);

            static byte[] Pixels(byte[] planes, bool grey)
            {
                var pixels = new byte[w * h * 4];
                for (int i = 0; i < w * h; i++)
                    (pixels[4 * i], pixels[4 * i + 1], pixels[4 * i + 2], pixels[4 * i + 3]) = (planes[i], planes[grey ? i : w * h + i], planes[grey ? i : 2 * w * h + i], 255);
                return pixels;
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

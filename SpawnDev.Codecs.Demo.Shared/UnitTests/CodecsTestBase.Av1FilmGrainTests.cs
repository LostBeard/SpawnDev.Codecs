// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Film grain in files of the AV1 and AVIF encoders: the camera noise tables against libaom's photon_noise_table (v3.15.3, built from its source), grain table files, and pictures with grain
// against dav1d's, which ffmpeg decodes AV1 with.

using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Two stretches of time with grain that uses all there is: 3 lags, chroma by points of its own; then chroma by luma's points, and none after the eighth picture (of 25 a second).</summary>
    private const string TwoGrains = "filmgrn1\n" +
        "E 0 1600000 1 1234 1\n\tp 3 7 1 9 0 1 128 192 256 140 180 250\n\tsY 3  16 40 128 80 235 60\n\tsCb 2 32 60 224 90\n\tsCr 2 0 50 255 70\n" +
        "\tcY 0 1 -2 3 -1 0 2 -3 5 -4 2 1 0 -2 8 -12 6 1 1 -3 9 -20 14 30\n" +
        "\tcCb 1 0 -1 2 0 0 1 -2 3 -2 1 0 0 -1 4 -6 3 0 1 -2 5 -10 7 16 20\n" +
        "\tcCr 0 1 0 -1 1 0 -1 2 -3 2 -1 0 0 1 -4 6 -3 0 -1 2 -5 10 -7 12 -9\n" +
        "E 1600000 3200000 1 99 1\n\tp 1 6 0 10 1 0 0 0 0 0 0 0\n\tsY 2  0 90 255 120\n\tsCb 0\n\tsCr 0\n\tcY 3 -4 5 10\n\tcCb 2 1 -1 6 32\n\tcCr -2 4 1 5 -28\n";

    /// <summary>The noise of a camera is what libaom's photon_noise_table makes of the same ISO, size and curve; also what that tool does not have can be written.</summary>
    [TestMethod(Category = "CpuOnly")]
    public Task Av1FilmGrainTable_PhotonNoise_IsLibaoms()
    {
        CpuOnlyTest();
        foreach (var (iso, w, h, transfer, points) in new[]
        {
            (100, 1920, 1080, 13, "0 0 20 2 39 2 59 2 78 2 98 2 118 3 137 3 157 3 177 3 196 4 216 4 235 4 255 5"),
            (800, 1280, 720, 13, "0 0 20 4 39 3 59 3 78 3 98 3 118 3 137 4 157 4 177 4 196 4 216 4 235 5 255 5"),
            (6400, 640, 480, 13, "0 1 20 6 39 5 59 5 78 5 98 5 118 5 137 5 157 5 177 5 196 5 216 5 235 6 255 6"),
            (400, 3840, 2160, 16, "0 25 20 11 39 7 59 5 78 3 98 2 118 2 137 2 157 1 177 1 196 1 216 1 235 1 255 1"),
            (1600, 1920, 1080, 18, "0 16 20 6 39 5 59 5 78 5 98 4 118 4 137 4 157 3 177 3 196 2 216 2 235 2 255 2"),
            (3200, 352, 288, 4, "0 5 20 2 39 2 59 2 78 2 98 2 118 3 137 3 157 3 177 4 196 4 216 4 235 5 255 5"),
            (3200, 352, 288, 5, "0 16 20 4 39 3 59 2 78 2 98 2 118 2 137 3 157 3 177 3 196 3 216 3 235 4 255 4"),
        })
            Equal("filmgrn1\nE 0 9223372036854775807 1 7391 1\n\tp 0 6 0 8 0 1 0 0 0 0 0 0\n\tsY 14  " + points + "\n\tsCb 0\n\tsCr 0\n\tcY\n\tcCb 0\n\tcCr 0\n",
                Av1FilmGrainTable.PhotonNoise(iso, w, h, transfer).ToString(), $"ISO {iso}, {w}x{h}, transfer characteristics {transfer}");
        var studio = Av1FilmGrainTable.PhotonNoise(1600, 1920, 1080, 1, fullRange: false).Segments[0].Grain;
        Equal((16, 235, true), (studio.PointYValue[0], studio.PointYValue[13], studio.ClipToRestrictedRange), "studio range: the first and last point");
        var rgb = Av1FilmGrainTable.PhotonNoise(1600, 1920, 1080, rgb: true).Segments[0].Grain;
        Equal((14, 10, 10), (rgb.NumYPoints, rgb.NumCbPoints, rgb.NumCrPoints), "R, G and B: points of each plane");
        Equal((rgb.PointYScaling[0], rgb.PointYScaling[13]), (rgb.PointCrScaling[0], rgb.PointCrScaling[9]), "R, G and B: as much noise in each plane");
        return Task.CompletedTask;
    }

    /// <summary>Grain table files are read and written as libaom does it; texts that are none are refused with a reason.</summary>
    [TestMethod(Category = "CpuOnly")]
    public async Task Av1FilmGrainTable_ReadsAndWritesLibaomsFiles()
    {
        CpuOnlyTest();
        var table = Av1FilmGrainTable.Parse(TwoGrains);
        Equal(TwoGrains, table.ToString(), "the table written again");
        var first = table.Segments[0].Grain;
        Equal((3, 158, 148, 119, 1, 1), (first.ArCoeffLag, first.ArCoeffsYPlus128[23], first.ArCoeffsCbPlus128[24], first.ArCoeffsCrPlus128[24], first.GrainScalingMinus8, first.ArCoeffShiftMinus6), "the first grain");
        Equal(1234, table.At(TimeSpan.Zero, 0)!.GrainSeed, "the first picture's seed");
        Equal((1234 + 3 * 3381) & 0xFFFF, table.At(TimeSpan.FromMilliseconds(120), 3)!.GrainSeed, "the fourth one's");
        True(table.At(TimeSpan.FromMilliseconds(160), 4)!.ChromaScalingFromLuma, "a stretch ends where the next begins");
        True(table.At(TimeSpan.FromMilliseconds(320), 8) == null, "no grain behind the last stretch");
        // an entry that keeps the parameters of the one before, and one without grain
        var kept = Av1FilmGrainTable.Parse(TwoGrains + "E 3200000 4000000 1 5 0\nE 4000000 5000000 0 0 0\n");
        Equal((4, true, false), (kept.Segments.Count, kept.Segments[2].Grain.ChromaScalingFromLuma, kept.Segments[3].Grain.ApplyGrain), "entries without parameters");
        foreach (var (what, text) in new[]
        {
            ("nothing", ""), ("another file", "filmgrn2\n"), ("the end within an entry", TwoGrains[..200]), ("too many points", TwoGrains.Replace("sY 3 ", "sY 15 ")),
            ("points that go down", TwoGrains.Replace("16 40 128 80", "129 40 128 80")), ("a lag of 4", TwoGrains.Replace("\tp 3 7", "\tp 4 7")), ("a word for a number", TwoGrains.Replace("1234", "seed")),
            ("no parameters at first", "filmgrn1\nE 0 100 1 5 0\n"),
        })
            await ThrowsAsync<InvalidDataException>(() => Task.FromResult(Av1FilmGrainTable.Parse(text)), what);
    }

    /// <summary>
    /// AV1 files with film grain, by ISO and by a table, of every kind of samples and with hidden frames: our decoder shows the pictures dav1d shows, every sample; without the grain they are
    /// those of the file that has none; and what the headers say of it is a few bytes a picture.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Av1FilmGrain_IsWhatDav1dShows()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 98, h = 70, frames = 10;
            using var encoder = new VideoFileEncoderGpu(acc);
            using var dec = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            var source = TestFrames(w, h, frames, smooth: true);
            var two = Av1FilmGrainTable.Parse(TwoGrains);
            foreach (var (name, options) in new (string, VideoFileEncodeOptions)[]
            {
                ("ISO 6400", new() { Av1FilmGrainIso = 6400 }),
                ("ISO 12800, 10 bits, hidden frames", new() { Av1FilmGrainIso = 12800, Av1BitDepth = 10, AltRefInterval = 4, AltRefLevels = 2, Container = VideoContainer.WebM }),
                ("ISO 25600, RGB", new() { Av1FilmGrainIso = 25600, Av1Chroma = ChromaSampling.Yuv444, Av1Colors = VideoColors.Srgb }),
                ("ISO 6400, 12 bits, PQ, 4:2:2", new() { Av1FilmGrainIso = 6400, Av1BitDepth = 12, Av1Chroma = ChromaSampling.Yuv422, Av1Colors = VideoColors.Bt2020Pq, Container = VideoContainer.Mkv }),
                ("a table", new() { Av1FilmGrain = two }),
                ("a table, 4:4:4, 10 bits, hidden frames", new() { Av1FilmGrain = two, Av1BitDepth = 10, Av1Chroma = ChromaSampling.Yuv444, AltRefInterval = 5 }),
                ("a table, no colour, key frames", new() { Av1FilmGrain = two, Av1Monochrome = true, KeyFrameInterval = 1 }),
            })
            {
                var asked = options with { Codec = VideoCodec.Av1, QIndex = 80 };
                byte[] file = await encoder.EncodeAsync(source, w, h, 25, 1, null, asked), plain = await encoder.EncodeAsync(source, w, h, 25, 1, null, asked with { Av1FilmGrainIso = null, Av1FilmGrain = null });
                async Task<List<Av1VideoFrame>> PicturesAsync(byte[] of, bool grain)
                {
                    dec.ApplyFilmGrain = grain;
                    var list = new List<Av1VideoFrame>();
                    await foreach (var p in dec.DecodeFileAsync(of)) list.Add(p);
                    return list;
                }
                var shown = await PicturesAsync(file, grain: true);
                var bare = await PicturesAsync(file, grain: false);
                var without = await PicturesAsync(plain, grain: true);
                if (shown.Count != frames || bare.Count != frames || without.Count != frames) failures.Add($"{name}: {shown.Count}, {bare.Count} and {without.Count} pictures of {frames}");
                int grainy = 0;
                double most = 0;
                for (int n = 0; n < Math.Min(shown.Count, Math.Min(bare.Count, without.Count)); n++)
                {
                    if (!bare[n].Planes.AsSpan().SequenceEqual(without[n].Planes)) failures.Add($"{name}, picture {n + 1}: without its grain it is not that of the file without grain");
                    if (shown[n].Planes.AsSpan().SequenceEqual(bare[n].Planes)) continue;
                    grainy++;
                    int size = asked.Av1BitDepth > 8 ? 2 : 1;
                    double sum = 0;
                    for (int i = 0; i < w * h; i++) sum += Math.Pow(Sample(shown[n].Planes, i, size) - Sample(bare[n].Planes, i, size), 2);
                    most = Math.Max(most, Math.Sqrt(sum / (w * h)) / (1 << (asked.Av1BitDepth - 8)));
                }
                int expected = asked.Av1FilmGrain != null ? 8 : frames;   // (the table ends with the eighth)
                if (grainy != expected) failures.Add($"{name}: {grainy} pictures with grain, not {expected}");
                // two different grains: 200 bytes each at most, and in every picture after the first of a kind three bytes
                int more = file.Length - plain.Length, limit = asked.KeyFrameInterval == 1 ? 200 * frames : 400 + 4 * frames;
                if (more > limit) failures.Add($"{name}: {more} bytes more than without grain, over {limit}");
                Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 film grain, {name}: {plain.Length} bytes and {more} for the grain, luma's up to {most:F2} (root mean square, 8-bit steps)");
                if (OperatingSystem.IsBrowser() || !FfmpegOracle.IsAvailable()) continue;
                bool mono = asked.Av1Monochrome;
                string pixels = asked.Av1Colors is { Matrix: 0 } ? "gbrp" : mono ? "gray" : asked.Av1Chroma switch { ChromaSampling.Yuv444 => "yuv444p", ChromaSampling.Yuv422 => "yuv422p", _ => "yuv420p" };
                if (asked.Av1BitDepth > 8) pixels += $"{asked.Av1BitDepth}le";
                int bytes = mono ? w * h * (asked.Av1BitDepth > 8 ? 2 : 1) : shown[0].Planes.Length;
                var theirs = FfmpegOracle.DecodeVideo(file, asked.Container switch { VideoContainer.WebM => ".webm", VideoContainer.Mkv => ".mkv", _ => ".mp4" }, pixels, bytes);
                if (theirs.Count != frames) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures");
                for (int n = 0; n < Math.Min(theirs.Count, shown.Count); n++)
                    if (!shown[n].Planes.AsSpan(0, bytes).SequenceEqual(theirs[n])) failures.Add($"{name}, picture {n + 1}: not what ffmpeg shows");
            }
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(source, w, h, 25, 1, null, new() { Codec = VideoCodec.Av1, QIndex = 0, Av1FilmGrainIso = 400 }), "lossless with grain");
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(source, w, h, 25, 1, null, new() { Codec = VideoCodec.Av1, Av1FilmGrain = two, Av1FilmGrainIso = 400 }), "two kinds of grain");
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(source, w, h, 25, 1, null, new() { Codec = VideoCodec.Av1, Av1FilmGrainIso = 0 }), "ISO 0");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }

        static int Sample(byte[] planes, int i, int size) => size == 1 ? planes[i] : planes[2 * i] | planes[2 * i + 1] << 8;
    }

    /// <summary>AVIF pictures with film grain: R, G and B as ffmpeg shows them, every sample; animations, layers and grids have it too, each picture and cell its own.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL,GiantShader")]
    public async Task AvifEncoderGpu_FilmGrain_IsWhatOthersShow()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 160, h = 72;
            var rgba = new byte[w * h * 4];
            for (int i = 0; i < w * h; i++) (rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2], rgba[4 * i + 3]) = ((byte)(40 + i % w), (byte)(60 + i / w), (byte)(200 - i % w / 2), 255);
            using var encoder = new AvifEncoderGpu(acc);
            using var decoder = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            // (the grain of a picture of 3840x2160: this small one would have hardly any at the same ISO)
            Av1FilmGrainTable strong = Av1FilmGrainTable.PhotonNoise(6400, 3840, 2160), inEach = Av1FilmGrainTable.PhotonNoise(6400, 3840, 2160, rgb: true);
            var options = new AvifEncodeOptions { MatrixCoefficients = 0, Chroma = ChromaSampling.Yuv444, FilmGrain = inEach, Quality = 80 };
            byte[] file = await encoder.EncodeAsync(rgba, w, h, options), plain = await encoder.EncodeAsync(rgba, w, h, options with { FilmGrain = null });
            byte[] shown = (await decoder.DecodeAsync(file)).Pixels, bare = (await decoder.DecodeAsync(plain)).Pixels;
            var noise = new double[3];
            for (int i = 0; i < w * h; i++)
                for (int c = 0; c < 3; c++) noise[c] += Math.Pow(shown[4 * i + c] - bare[4 * i + c], 2) / (w * h);
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF film grain: {plain.Length} bytes and {file.Length - plain.Length} for the grain; R, G, B up to {string.Join(", ", noise.Select(n => Math.Sqrt(n).ToString("F2")))} (root mean square)");
            if (noise.Min() < 0.5) failures.Add("a channel without grain");
            if (noise.Max() > 2.5 * noise.Min()) failures.Add("the channels' grain differs too much");
            if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
            {
                byte[] planes = FfmpegOracle.DecodeVideo(file, ".avif", "gbrp", w * h * 3)[0];
                int wrong = 0;
                for (int i = 0; i < w * h; i++)
                    if (shown[4 * i] != planes[2 * w * h + i] || shown[4 * i + 1] != planes[i] || shown[4 * i + 2] != planes[w * h + i]) wrong++;
                if (wrong > 0) failures.Add($"{wrong} pixels are not those ffmpeg shows");
            }
            byte[] byIso = await encoder.EncodeAsync(rgba, w, h, options with { FilmGrain = null, FilmGrainIso = 6400 });
            byte[] byTable = await encoder.EncodeAsync(rgba, w, h, options with { FilmGrain = Av1FilmGrainTable.PhotonNoise(6400, w, h, rgb: true) });
            if (!byIso.AsSpan().SequenceEqual(byTable)) failures.Add("an ISO is not its table");
            // a grid: the same grey in both cells, not the same grain
            var grey = Enumerable.Repeat((byte)128, w * h * 4).ToArray();
            for (int i = 3; i < grey.Length; i += 4) grey[i] = 255;
            byte[] grid = (await decoder.DecodeAsync(await encoder.EncodeAsync(grey, w, h, new() { GridColumns = 2, FilmGrain = strong, Chroma = ChromaSampling.Yuv444 }))).Pixels;
            int same = 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w / 2; x++) if (grid[4 * (y * w + x)] == grid[4 * (y * w + x + w / 2)]) same++;
            if (same > w / 2 * h * 3 / 4) failures.Add($"{same} of {w / 2 * h} pixels of a grid's cells are the same");
            // an animation: two pictures alike with grain of their own
            byte[] animation = await encoder.EncodeAnimationAsync(grey.Concat(grey).ToArray(), w, h, 2, new() { FilmGrain = strong });
            byte[] first = (await decoder.DecodeFrameAsync(animation, 0)).Pixels, second = (await decoder.DecodeFrameAsync(animation, 1)).Pixels;
            if (first.AsSpan().SequenceEqual(second)) failures.Add("two pictures of an animation have the same grain");
            if (first.Distinct().Count() < 4 || second.Distinct().Count() < 4) failures.Add("a picture of an animation has no grain");
            // layers: the last one's picture has grain
            byte[] layered = (await decoder.DecodeAsync(await encoder.EncodeAsync(grey, w, h, new() { LayerQualities = new[] { 20 }, FilmGrain = strong }))).Pixels;
            if (layered.Distinct().Count() < 4) failures.Add("a picture with layers has no grain");
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(grey, w, h, new() { Lossless = true, FilmGrainIso = 400 }), "lossless with grain");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

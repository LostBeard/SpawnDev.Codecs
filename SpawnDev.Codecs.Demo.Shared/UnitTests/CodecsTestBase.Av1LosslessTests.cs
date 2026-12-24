// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Lossless AV1 (quantizer 0): what a decoder shows is the source, every sample, by our own decoder and by FFmpeg (run as a program: dav1d or libaom decode there).

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A screen that scrolls three lines a frame, in its colours; from frame 3 on it stands still.</summary>
    private static double LosslessScreen(int x, int y, int f, int plane) => plane == 0 ? PalettePicture(x, y + 3 * Math.Min(f, 3)) : PaletteColors(x + 64 * plane, y + 3 * Math.Min(f, 3));

    /// <summary>Every value there is, by chance.</summary>
    private static double LosslessNoise(int x, int y, int f, int plane)
    {
        uint h = (uint)x * 374761393u + (uint)y * 668265263u + (uint)(Math.Min(f, 3) * 4 + plane) * 2246822519u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h = (h ^ (h >> 16)) * 2654435761u;
        return (h >> 8) * (255.0 / 0xFFFFFF);
    }

    /// <summary>
    /// Lossless frames of every depth, with 4:2:0, 4:2:2, 4:4:4 and no chroma, among lossy ones: our decoder and ffmpeg show the source, and the frames use what they may.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_Lossless_EverySampleComesBack()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            using var dec = new Av1DecoderGpu(acc);
            using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
            using var plain = new Av1InterFrameEncoderGpu(acc);   // without any of the tools
            var failures = new List<string>();
            var report = new List<string>();
            // the lossy frame between lossless ones: nothing of either kind may stay behind; the last frame is the one before it again
            int[] quantizers = { 0, 0, 60, 0, 0 };
            string[] names = { "inter 16x16", "inter 8x8", "intra 16x16", "intra 8x8 and smaller", "four 4x4", "luma palettes", "chroma palettes", "chroma from luma", "filter intra", "32x32", "64x64" };
            var used = new long[names.Length];
            foreach (var (name, picture, w, h) in new (string, Func<int, int, int, int, double>, int, int)[]
            {
                ("slopes", (x, y, f, plane) => plane == 0 ? DeepSlopes(x, y, Math.Min(f, 3)) : DeepSlopes(x * 2, y * 2 + 64 * plane, Math.Min(f, 3)), 176, 144),
                ("screen", LosslessScreen, 192, 160), ("noise", LosslessNoise, 80, 64), ("odd slopes", (x, y, f, plane) => DeepSlopes(x + 50 * plane, y, Math.Min(f, 3)), 79, 45),
                ("narrow screen", LosslessScreen, 17, 66),
            })
                foreach (var (kind, chroma, mono) in new[] { ("4:2:0", ChromaSampling.Yuv420, false), ("4:2:2", ChromaSampling.Yuv422, false), ("4:4:4", ChromaSampling.Yuv444, false), ("grey", ChromaSampling.Yuv420, true) })
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    var line = new List<string>();
                    foreach (int bits in new[] { 8, 10, 12 })
                    {
                        string what = $"{name} {w}x{h}, {kind}, {bits} bits";
                        int ssx = chroma.SubsamplingX(), ssy = chroma.SubsamplingY(), cw = (w + ssx) >> ssx, ch = (h + ssy) >> ssy, size = bits > 8 ? 2 : 1;
                        enc.Format = plain.Format = new Av1StreamFormat(ExtraBits: bits - 8, Monochrome: mono, Chroma: chroma);
                        dec.Reset();
                        var units = new List<byte[]>();
                        var shownAs = new List<byte[]>();
                        long raw = 0, bytes = 0, plainBytes = 0;
                        for (int f = 0; f < quantizers.Length; f++)
                        {
                            int q = quantizers[f];
                            byte[] y = DeepPlane(w, h, bits, (a, b) => picture(a, b, f, 0));
                            byte[] u = mono ? System.Array.Empty<byte>() : DeepPlane(cw, ch, bits, (a, b) => picture(a, b, f, 1)), v = mono ? u : DeepPlane(cw, ch, bits, (a, b) => picture(a, b, f, 2));
                            byte[] source = y.Concat(u).Concat(v).ToArray();
                            units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                            byte[] recon = (await enc.ReadReconAsync()).AsSpan(0, source.Length).ToArray();
                            var shown = await dec.DecodePacketAsync(units[f]);
                            if (shown == null) { failures.Add($"{what} frame {f}: does not decode"); shownAs.Add(source); continue; }
                            int same = FirstDifference(recon, shown.Planes);
                            if (same < source.Length) failures.Add($"{what} frame {f}, q {q}: our decoder shows another picture than the encoder has, from byte {same} of {source.Length}");
                            shownAs.Add(q == 0 ? source : recon);
                            // the same frames without the tools
                            byte[] other = f == 0 ? await plain.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await plain.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            if (q != 0) continue;
                            same = FirstDifference(source, shown.Planes);
                            if (same < source.Length) failures.Add($"{what} frame {f}: not the source, from byte {same} of {source.Length} on");
                            if (!(await plain.ReadReconAsync()).AsSpan(0, source.Length).SequenceEqual(source)) failures.Add($"{what} frame {f} without tools: not the source");
                            if (enc.LastFilterLevels != (0, 0) || enc.LastRestoration.Any) failures.Add($"{what} frame {f}: a filter is on");
                            raw += source.Length * 8L / size * bits / 8;
                            bytes += units[f].Length;
                            plainBytes += other.Length;
                            if (f == 4)
                            {
                                if (units[f].Length > 60 + units[3].Length / 20) failures.Add($"{what}: {units[f].Length} bytes for a picture that is there already");
                                int[] blocks = await enc.CountBlocksAsync();
                                used[9] += blocks[2];
                                used[10] += blocks[3];
                                continue;
                            }
                            int[] n = await enc.CountPositionsAsync();
                            for (int k = 0; k < 4; k++) used[k] += n[k];
                            used[4] += (await enc.CountIntra4x4Async())[1];
                            n = await enc.CountPalettesAsync();
                            used[5] += n.Take(7).Sum();
                            used[6] += n[7];
                            used[7] += await enc.CountCflCellsAsync();
                            used[8] += (await enc.CountFilterIntraCellsAsync()).Sum();
                        }
                        if (FfmpegOracle.IsAvailable())
                        {
                            string pixels = (mono ? "gray" : ssx == 0 ? "yuv444p" : ssy == 0 ? "yuv422p" : "yuv420p") + (bits == 8 ? "" : $"{bits}le");
                            var theirs = FfmpegOracle.DecodeVideo(units.SelectMany(b => b).ToArray(), ".obu", pixels, shownAs[0].Length);
                            if (theirs.Count != quantizers.Length) failures.Add($"{what}: ffmpeg shows {theirs.Count} pictures of {quantizers.Length}");
                            for (int f = 0; f < Math.Min(quantizers.Length, theirs.Count); f++)
                                if (!theirs[f].AsSpan().SequenceEqual(shownAs[f])) failures.Add($"{what} frame {f}, q {quantizers[f]}: ffmpeg shows another picture");
                        }
                        // noise has no fewer bits than it has, and the way it is coded costs some
                        if (bytes > raw / 8.0 * (name == "noise" ? 1.35 : 1)) failures.Add($"{what}: {bytes} bytes for {raw / 8} of pictures");
                        if (bytes > plainBytes * 1.01) failures.Add($"{what}: {bytes} bytes, without tools {plainBytes}");
                        line.Add($"{bits} bits {8.0 * bits * bytes / raw:0.00} a sample ({(double)plainBytes / bytes - 1:+0.0 %;-0.0 %} without tools)");
                    }
                    report.Add($"{name} {kind}: {string.Join(", ", line)}");
                }
            foreach (string s in report) Console.WriteLine($"[report] {acc.AcceleratorType}: lossless AV1, {s}");
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossless AV1, {string.Join(", ", names.Select((n, k) => $"{n} {used[k]}"))}");
            for (int k = 0; k < names.Length; k++) if (used[k] == 0) failures.Add($"not used: {names[k]}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Lossless AV1 files: R, G and B come back as the frames were, in steps of the file's depth, by our decoder and ffmpeg; a file's other formats show what their planes were.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Av1Lossless_ShowsTheFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 79, h = 45, frames = 4;
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            var source = TestFrames(w, h, frames, smooth: true);
            foreach (var (name, asked) in new (string, VideoFileEncodeOptions)[]
            {
                ("RGB", new() { Av1Chroma = ChromaSampling.Yuv444, Av1Colors = VideoColors.Srgb }),
                ("RGB, 10 bits", new() { Av1Chroma = ChromaSampling.Yuv444, Av1BitDepth = 10, Av1Colors = VideoColors.Srgb, Container = VideoContainer.WebM }),
                ("RGB, 12 bits", new() { Av1Chroma = ChromaSampling.Yuv444, Av1BitDepth = 12, Av1Colors = VideoColors.Srgb, Container = VideoContainer.Mkv }),
                ("4:4:4, BT.709", new() { Av1Chroma = ChromaSampling.Yuv444, Av1Colors = VideoColors.Bt709 }),
                ("4:2:0, 10 bits, BT.709", new() { Av1BitDepth = 10, Av1Colors = VideoColors.Bt709 }),
                ("4:2:2, 10 bits, BT.709", new() { Av1Chroma = ChromaSampling.Yuv422, Av1BitDepth = 10, Av1Colors = VideoColors.Bt709 }),
            })
            {
                var options = asked with { Codec = VideoCodec.Av1, QIndex = 0 };
                int depth = options.Av1BitDepth, matrix = options.Av1Colors!.Value.Matrix;
                int ssx = options.Av1Chroma.SubsamplingX(), ssy = options.Av1Chroma.SubsamplingY(), samples = w * h + 2 * ((w + ssx) >> ssx) * ((h + ssy) >> ssy);
                byte[] file = await encoder.EncodeAsync(source, w, h, 24, 1, null, options);
                var pictures = new List<byte[]>();
                using (var dec = new Av1DecoderGpu(acc))
                    foreach (byte[] packet in Av1Packets.ReadFile(file))
                        if (await dec.DecodePacketAsync(packet) is { } shown) pictures.Add(shown.Planes);
                if (pictures.Count != frames) { failures.Add($"{name}: {pictures.Count} pictures of {frames}"); continue; }
                double worst = 0;
                for (int n = 0; n < frames; n++)
                {
                    double[] exact = ExactPlanes(source[n], 3, w, h, options.Av1Chroma, depth, matrix);
                    for (int k = 0; k < samples; k++) worst = Math.Max(worst, Math.Abs(Vp9SampleAt(pictures[n], k, depth) - exact[k]));
                }
                // rounded to the nearest sample; above 8 bits the frames' floats count in 2^-16
                if (worst > 0.505 + (depth > 8 ? 1.5 * (1 << depth) / 65536 : 0)) failures.Add($"{name}: a sample is {worst:F3} steps from its frame's");
                string ffmpeg = "not run";
                if (FfmpegOracle.IsAvailable())
                {
                    string kind = options.Container switch { VideoContainer.Mp4 => ".mp4", VideoContainer.Mkv => ".mkv", _ => ".webm" };
                    string pixels = (matrix == 0 ? "gbrp" : ssx == 0 ? "yuv444p" : ssy == 0 ? "yuv422p" : "yuv420p") + (depth == 8 ? "" : $"{depth}le");
                    var theirs = FfmpegOracle.DecodeVideo(file, kind, pixels, samples * (depth > 8 ? 2 : 1));
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures of {frames}");
                    for (int n = 0; n < Math.Min(frames, theirs.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(pictures[n].AsSpan(0, theirs[n].Length))) failures.Add($"{name}: ffmpeg's picture {n} is not ours");
                    ffmpeg = $"{theirs.Count} pictures";
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: lossless AV1 file, {name}: {encoder.LastVideoPackets.Sum(p => p.Bytes)} B, at most {worst:F3} steps from the frames, ffmpeg {ffmpeg}");
            }
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(source, w, h, 24, 1, null, new VideoFileEncodeOptions { Codec = VideoCodec.Av1, QIndex = 0, VideoBitrate = 100_000 }),
                "lossless for a bitrate");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What lossless AV1 takes on real clips (AV1_BENCH_CLIP), against libaom's and our VP9's.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader,DesktopOnly")]
    public async Task Bench_Av1InterFrameEncoder_LosslessAgainstLibaom()
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            int count = int.Parse(Environment.GetEnvironmentVariable("AV1_BENCH_FRAMES") ?? "6", System.Globalization.CultureInfo.InvariantCulture);
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };
            foreach (var (name, w, h, clip) in Vp8BenchClips(count, "AV1_BENCH_CLIP"))
            {
                var tiles = layouts.GetTileLayout(w, h);
                double samples = (double)clip.Count * clip[0].Length;
                foreach (var (what, options) in new[]
                {
                    ("libaom, cpu-used 4", new[] { "-c:v", "libaom-av1", "-crf", "0", "-b:v", "0", "-cpu-used", "4", "-lag-in-frames", "0", "-aom-params", "lossless=1", "-g", "9999" }),
                    ("libaom, cpu-used 8", new[] { "-c:v", "libaom-av1", "-crf", "0", "-b:v", "0", "-cpu-used", "8", "-lag-in-frames", "0", "-aom-params", "lossless=1", "-g", "9999" }),
                })
                {
                    byte[] obu = FfmpegOracle.EncodeVideoI420(clip, w, h, ".obu", options);
                    var shown = FfmpegOracle.DecodeVideoI420(obu, ".obu", w, h);
                    bool exact = shown.Count == clip.Count && shown.Zip(clip, (a, b) => a.AsSpan().SequenceEqual(b)).All(b => b);
                    Console.WriteLine($"[report] {name} {w}x{h}, {clip.Count} frames: {what}: {obu.Length} B, {8 * obu.Length / samples:F3} bits a sample{(exact ? "" : ", NOT LOSSLESS")}");
                }
                foreach (var (what, make) in new (string, Func<Av1InterFrameEncoderGpu>)[]
                {
                    ("ours, as files have it", () => VideoFileEncoderGpu.NewAv1Encoder(acc)),
                    ("ours, vectors almost free", () =>
                    {
                        var free = VideoFileEncoderGpu.NewAv1Encoder(acc);
                        free.LosslessNoiseStep = 0;
                        return free;
                    }),
                    ("ours with nothing but inter and intra blocks", () => new Av1InterFrameEncoderGpu(acc) { AdaptProbabilities = true, SubPixelMotion = true, SmallBlocks = true, IntraPrices = true }),
                })
                {
                    using var enc = make();
                    long bytes = 0, key = 0;
                    bool exact = true;
                    var clock = new System.Diagnostics.Stopwatch();
                    for (int f = 0; f < clip.Count; f++)
                    {
                        var (y, u, v) = Vp8BenchPlanes(clip[f], w, h);
                        clock.Start();
                        var packet = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, 0, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, 0, tiles);
                        clock.Stop();
                        if (f == 0) key = packet.Length;
                        bytes += packet.Length;
                        exact &= (await enc.ReadReconAsync()).AsSpan().SequenceEqual(clip[f]);
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {what}: {bytes} B (key {key}), {8 * bytes / samples:F3} bits a sample, {clock.Elapsed.TotalMilliseconds / clip.Count:F0} ms a frame{(exact ? "" : ", NOT LOSSLESS")}");
                    True(exact, $"{name}: {what}: not lossless");
                }
                using (var vp9 = new Vp9EncoderGpu(acc))
                {
                    long bytes = 0;
                    foreach (byte[] frame in clip)
                    {
                        var (y, u, v) = Vp8BenchPlanes(frame, w, h);
                        bytes += (await vp9.EncodeFrameAsync(y, u, v, w, h, 0)).Bytes.Length;
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: our VP9: {bytes} B, {8 * bytes / samples:F3} bits a sample");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

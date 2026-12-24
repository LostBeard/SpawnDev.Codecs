using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A plane of samples of any depth, two bytes each above 8 bits: <paramref name="picture"/> gives 0 .. 255 with a fraction.</summary>
    private static byte[] DeepPlane(int w, int h, int bits, Func<int, int, double> picture)
    {
        int size = bits > 8 ? 2 : 1, most = (1 << bits) - 1;
        var plane = new byte[w * h * size];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int v = Math.Clamp((int)Math.Round(picture(x, y) * most / 255), 0, most), at = (y * w + x) * size;
                plane[at] = (byte)v;
                if (size == 2) plane[at + 1] = (byte)(v >> 8);
            }
        return plane;
    }

    /// <summary>The PSNR of the first <paramref name="samples"/> samples, against the largest value of their depth.</summary>
    private static double DeepPsnr(byte[] a, byte[] b, int samples, int bits)
    {
        double sum = 0, most = (1 << bits) - 1;
        for (int i = 0; i < samples; i++)
        {
            double d = bits > 8 ? (a[2 * i] | a[2 * i + 1] << 8) - (b[2 * i] | b[2 * i + 1] << 8) : a[i] - b[i];
            sum += d * d;
        }
        return sum == 0 ? 99 : 10 * Math.Log10(most * most * samples / sum);
    }

    /// <summary>Soft slopes and waves that move: what more bits a sample are for.</summary>
    private static double DeepSlopes(int x, int y, int f)
    {
        double px = x + f * 2.25, py = y - f * 1.5;
        return 118 + 60 * Math.Sin(px * 0.021 + 0.4 * Math.Sin(py * 0.013)) + 40 * Math.Cos(py * 0.017) + 3 * Math.Sin(px * 0.31 + py * 0.27);
    }

    /// <summary>In windows of 64x64: a screen's few colours, black and white dots, a moving stripe pattern, soft slopes. The largest differences a depth has, for the kernels' sums.</summary>
    private static double DeepExtremes(int x, int y, int f) => (((x >> 6) + (y >> 6)) % 4) switch
    {
        0 => PalettePicture(x, y) + 0.3,
        1 => ((uint)(x * 374761393 ^ (y + f * 5) * 668265263) * 1274126177u >> 17 & 1) * 255.0,
        2 => (x + f * 3 >> 3 & 1) != (y >> 4 & 1) ? 255 : 0,
        _ => DeepSlopes(x, y, f),
    };

    /// <summary>A picture that turns from black to white and back, with a few dots: blocks of every size with the largest residual there is.</summary>
    private static double DeepFlash(int x, int y, int f) => (f & 1) != ((x & y & 31) == 31 ? 1 : 0) ? 255 : 0;

    /// <summary>
    /// Streams of 10 and 12 bits a sample: our decoder and ffmpeg show the encoder's reconstruction, the header names the depth, the same picture is as close to its
    /// source as in 8 bits at the same quantizer index and closer than 8 bits can be at a low one, and an encoder that changes its depth codes as a new one does.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_DeepSamples_DecodeToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            using var dec = new Av1DecoderGpu(acc);
            using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
            var failures = new List<string>();
            var report = new List<string>();
            byte[]? first = null;
            var kinds = new (string Name, Func<int, int, int, double> Picture, int W, int H, int[] Q)[]
            {
                ("slopes", DeepSlopes, 352, 288, new[] { 4, 60, 160 }), ("extremes", DeepExtremes, 320, 256, new[] { 1, 40, 120, 255 }), ("flash", DeepFlash, 192, 128, new[] { 1, 90, 255 }), ("small", DeepExtremes, 17, 33, new[] { 30 }),
            };
            foreach (var (name, picture, w, h, quantizers) in kinds)
                foreach (int q in quantizers)
                {
                    int cw = (w + 1) / 2, ch = (h + 1) / 2;
                    var tiles = layouts.GetTileLayout(w, h);
                    var line = new List<string>();
                    double eight = 0;
                    foreach (var (bits, grey) in new[] { (8, false), (10, false), (12, false), (10, true) })
                    {
                        if (grey && q != quantizers[^1]) continue;
                        string what = $"{name} {w}x{h} q{q}, {bits} bits{(grey ? ", grey" : "")}";
                        const int frames = 3;
                        int size = bits > 8 ? 2 : 1;
                        enc.Format = new Av1StreamFormat(Monochrome: grey, ExtraBits: bits - 8);
                        dec.Reset();
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        double worst = 99;
                        for (int f = 0; f < frames; f++)
                        {
                            byte[] y = DeepPlane(w, h, bits, (a, b) => picture(a, b, f));
                            byte[] u = grey ? System.Array.Empty<byte>() : DeepPlane(cw, ch, bits, (a, b) => picture(a * 2 + 64, b * 2, f)), v = grey ? u : DeepPlane(cw, ch, bits, (a, b) => 255 - picture(a * 2, b * 2 + 64, f));
                            units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                            recons.Add(await enc.ReadReconAsync());
                            worst = Math.Min(worst, DeepPsnr(recons[f], y, w * h, bits));
                            var shown = await dec.DecodePacketAsync(units[f]);
                            if (shown == null) { failures.Add($"{what} frame {f}: does not decode"); continue; }
                            if ((shown.Format.BitDepth, shown.Format.Monochrome) != (bits, grey)) failures.Add($"{what} frame {f}: the stream says {shown.Format}");
                            int same = FirstDifference(recons[f], shown.Planes);
                            if (same < recons[f].Length || shown.Planes.Length != recons[f].Length)
                                failures.Add($"{what} frame {f}: decodes to another picture than the encoder's reconstruction from sample {same / size} on (of {w * h} and {cw * ch} twice)");
                        }
                        if (FfmpegOracle.IsAvailable())
                        {
                            string format = (grey ? "gray" : "yuv420p") + (bits == 8 ? "" : $"{bits}le");
                            int bytes = (w * h + (grey ? 0 : 2 * cw * ch)) * size;
                            var theirs = FfmpegOracle.DecodeVideo(units.SelectMany(b => b).ToArray(), ".obu", format, bytes);
                            if (theirs.Count != frames) failures.Add($"{what}: ffmpeg shows {theirs.Count} pictures of {frames}");
                            for (int f = 0; f < Math.Min(frames, theirs.Count); f++)
                                if (!theirs[f].AsSpan().SequenceEqual(recons[f].AsSpan(0, bytes))) failures.Add($"{what} frame {f}: ffmpeg shows another picture");
                        }
                        if (bits == 8) eight = worst;
                        // (from 60 dB on 8 bits come out exact by rounding to whole samples, where deeper ones are off by one of their smaller steps)
                        else if (worst < Math.Min(eight, 60) - 0.3) failures.Add($"{what}: {worst:F2} dB, of 8 bits {eight:F2}");
                        else if (bits > 8 && name == "slopes" && q == 4 && worst < eight + 3) failures.Add($"{what}: {worst:F2} dB, not much closer than 8 bits' {eight:F2}");
                        line.Add($"{bits}{(grey ? " grey" : "")}: {units.Sum(b => b.Length)} B, {worst:F2} dB");
                        if (name == "slopes" && q == 60 && bits == 10) first = units[0];
                    }
                    report.Add($"{name} q{q}: {string.Join(", ", line)}");
                }
            {
                var (_, picture, w, h, _) = kinds[0];
                byte[] y = DeepPlane(w, h, 10, (a, b) => picture(a, b, 0)), u = DeepPlane(w / 2, h / 2, 10, (a, b) => picture(a * 2 + 64, b * 2, 0)), v = DeepPlane(w / 2, h / 2, 10, (a, b) => 255 - picture(a * 2, b * 2 + 64, 0));
                using var fresh = VideoFileEncoderGpu.NewAv1Encoder(acc);
                fresh.Format = new Av1StreamFormat(ExtraBits: 2);
                if (!(await fresh.EncodeKeyFrameAsync(y, u, v, w, h, 60, layouts.GetTileLayout(w, h))).AsSpan().SequenceEqual(first)) failures.Add("a new encoder codes another 10-bit key frame than one that coded 8 bits before");
                await ThrowsAsync<ArgumentException>(() => fresh.EncodeKeyFrameAsync(y.AsMemory(1), u, v, w, h, 60, layouts.GetTileLayout(w, h)), "a plane that is a byte short");
                fresh.Format = new Av1StreamFormat(ExtraBits: 1);
                await ThrowsAsync<ArgumentOutOfRangeException>(() => fresh.EncodeKeyFrameAsync(y, u, v, w, h, 60, layouts.GetTileLayout(w, h)), "9 bits");
            }
            foreach (string s in report) Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 depth, {s}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// AV1 files of 8, 10 and 12 bits, with and without named colours, without colour and for a bitrate: our decoder and ffmpeg show the same pictures in the file's own format,
    /// close to the frames converted by the formulas; the stream and the container name the colours; our loader makes RGB of each again, float for float what ffmpeg makes of it.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Av1Formats_PlayersShowTheFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 79, h = 45, cw = 40, ch = 23, fps = 24;
            using var encoder = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (name, asked, frames) in new (string, VideoFileEncodeOptions, int)[]
            {
                ("10 bits", new() { Av1BitDepth = 10 }, 4),
                ("10 bits, PQ", new() { Av1BitDepth = 10, Av1Colors = VideoColors.Bt2020Pq, Container = VideoContainer.WebM }, 4),
                ("10 bits, HLG, MP4", new() { Av1BitDepth = 10, Av1Colors = VideoColors.Bt2020Hlg }, 2),
                ("12 bits, BT.709", new() { Av1BitDepth = 12, Av1Colors = VideoColors.Bt709, Container = VideoContainer.Mkv }, 4),
                ("8 bits, BT.709", new() { Av1Colors = VideoColors.Bt709 }, 4),
                ("10 bits, no colour", new() { Av1BitDepth = 10, Av1Monochrome = true }, 4),
                ("8 bits, no colour", new() { Av1Monochrome = true, Container = VideoContainer.WebM }, 4),
                ("10 bits, for a bitrate", new() { Av1BitDepth = 10, VideoTwoPass = true, VideoBitrate = 200_000, Container = VideoContainer.WebM }, 16),
                ("8 bits again", new(), 2),
            })
            {
                var options = asked with { Codec = VideoCodec.Av1 };
                bool mono = options.Av1Monochrome;
                int depth = options.Av1BitDepth, matrix = options.Av1Colors?.Matrix ?? 2, size = depth > 8 ? 2 : 1, samples = w * h + (mono ? 0 : 2 * cw * ch);
                var (primaries, transfer, _) = options.Av1Colors ?? new VideoColors(2, 2, 2);
                var source = TestFrames(w, h, frames, smooth: true);
                byte[] file = await encoder.EncodeAsync(source, w, h, fps, 1, null, options);
                var pictures = new List<byte[]>();
                using (var dec = new Av1DecoderGpu(acc))
                    foreach (byte[] packet in Av1Packets.ReadFile(file))
                    {
                        var shown = await dec.DecodePacketAsync(packet);
                        if (shown == null) { failures.Add($"{name}: packet {pictures.Count} shows nothing"); break; }
                        if (shown.Format != new Av1PictureFormat(w, h, 1, 1, depth, mono, matrix, false, transfer) { ColorPrimaries = primaries }) failures.Add($"{name}: the decoder says {shown.Format}");
                        pictures.Add(shown.Planes);
                    }
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures of {frames}");

                // the pictures against the frames, in 8-bit steps
                double error = 0;
                if (matrix != 2 || depth > 8)   // (8 bits without colours are WebPRgbaToYuvGpu's, whose chroma is averaged in linear light)
                    for (int n = 0; n < pictures.Count; n++)
                    {
                        double[] exact = ExactPlanes(source[n], 3, w, h, ChromaSampling.Yuv420, depth, matrix == 2 ? 6 : matrix);
                        for (int k = 0; k < samples; k++) error += Math.Abs(Vp9SampleAt(pictures[n], k, depth) - exact[k]) / (1 << (depth - 8)) / ((double)frames * samples);
                    }
                if (options.VideoBitrate == null && error > 2.5) failures.Add($"{name}: an error of {error:F2} steps");

                int bytes = encoder.LastVideoPackets.Sum(p => p.Bytes);
                if (options.VideoBitrate is { } bitrate && Math.Abs(bytes - bitrate / 8.0 * frames / fps) > 0.1 * bitrate / 8.0 * frames / fps) failures.Add($"{name}: {bytes} B of {bitrate / 8.0 * frames / fps:F0}");

                if (options.Container != VideoContainer.Mp4)
                {
                    var track = new MatroskaContainer(new MemoryStream(file)).Tracks.First();
                    var said = (track.ColourPrimaries, track.ColourTransferCharacteristics, track.ColourMatrixCoefficients, track.ColourRange);
                    if (matrix == 2 ? said != (null, null, null, null) : (said.Item1, said.Item2, said.Item3, said.Item4) != ((ulong)primaries, (ulong)transfer, (ulong)matrix, 1ul)) failures.Add($"{name}: the container says {said}");
                }
                else
                {
                    int at = file.AsSpan().IndexOf("nclx"u8);
                    byte[] expected = { 0, (byte)primaries, 0, (byte)transfer, 0, (byte)matrix, 0 };
                    if (matrix == 2 ? at >= 0 : at < 0 || !file.AsSpan(at + 4, 7).SequenceEqual(expected)) failures.Add($"{name}: the container's colours are {(at < 0 ? "missing" : Convert.ToHexString(file, at + 4, 7))}");
                }

                // RGB again
                var loaded = await loader.LoadAsync(file);
                if ((loaded.Width, loaded.Height, loaded.BitDepth, loaded.Frames.Count, loaded.TransferCharacteristics) != (w, h, depth, frames, transfer))
                    failures.Add($"{name}: loaded {loaded.Frames.Count} pictures of {loaded.Width}x{loaded.Height}, {loaded.BitDepth} bits, transfer {loaded.TransferCharacteristics}");
                double back = 0;
                for (int n = 0; n < Math.Min(frames, loaded.Frames.Count) & !mono; n++)
                    for (int k = 0; k < source[n].Length; k++) back += Math.Abs(Math.Clamp(source[n][k], 0f, 1f) - loaded.Frames[n][k]) * 255.0 / ((double)frames * source[n].Length);
                if (options.VideoBitrate == null && back > 6) failures.Add($"{name}: the loaded pictures are {back:F2} steps from the frames");

                string ffmpeg = "not run";
                if (FfmpegOracle.IsAvailable())
                {
                    string kind = options.Container switch { VideoContainer.Mp4 => ".mp4", VideoContainer.Mkv => ".mkv", _ => ".webm" }, pixels = (mono ? "gray" : "yuv420p") + (depth == 8 ? "" : $"{depth}le");
                    var theirs = FfmpegOracle.DecodeVideo(file, kind, pixels, samples * size);
                    if (theirs.Count != pictures.Count) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures, we {pictures.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, pictures.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(pictures[n].AsSpan(0, samples * size))) { failures.Add($"{name}: ffmpeg's picture {n} is not ours"); break; }
                    string stream = FfmpegOracle.Probe(file, kind, "-select_streams", "v", "-show_entries", "stream=profile,pix_fmt,color_space,color_transfer,color_primaries", "-of", "default=nw=1").Replace("\r", "");
                    foreach (string line in new[]
                    {
                        $"pix_fmt={pixels}", $"profile={(depth == 12 ? "Professional" : "Main")}",
                        $"color_space={matrix switch { 1 => "bt709", 9 => "bt2020nc", _ => "unknown" }}",
                        $"color_transfer={transfer switch { 1 => "bt709", 16 => "smpte2084", 18 => "arib-std-b67", _ => "unknown" }}",
                    })
                        if (!stream.Contains(line)) failures.Add($"{name}: ffprobe does not say {line}, but {stream.Replace('\n', ' ')}");
                    ffmpeg = $"{theirs.Count} pictures";
                    if (!mono)
                    {
                        var rgb = FfmpegOracle.DecodeVideo(file, kind, "gbrp16le", w * h * 6, "scale=flags=bilinear,format=gbrp16le");
                        for (int n = 0; n < Math.Min(rgb.Count, loaded.Frames.Count); n++)
                        {
                            int other = 0;
                            for (int k = 0; k < w * h * 3; k++)
                            {
                                int at = 2 * ((k % 3 == 0 ? 2 : k % 3 - 1) * w * h + k / 3);   // G, B, R
                                if (loaded.Frames[n][k] != (rgb[n][at] | rgb[n][at + 1] << 8) * (1f / 65535f)) other++;
                            }
                            if (other > 0) { failures.Add($"{name}: {other} values of loaded picture {n} are not ffmpeg's"); break; }
                        }
                    }
                }
                report.Add($"{name}: {bytes} B, error {error:F2}, as RGB {back:F2}, ffmpeg {ffmpeg}");
            }
            var frame = TestFrames(16, 16, 1);
            foreach (var (name, options) in new (string, VideoFileEncodeOptions)[]
            {
                ("9 bits", new() { Av1BitDepth = 9 }), ("the matrix of ICtCp", new() { Av1Colors = new(9, 16, 14) }), ("a reserved transfer", new() { Av1Colors = new(9, 3, 9) }),
            })
                await ThrowsAsync<ArgumentOutOfRangeException>(() => encoder.EncodeAsync(frame, 16, 16, fps, 1, null, options with { Codec = VideoCodec.Av1 }), name);
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 files of {w}x{h}, errors in 8-bit steps: {string.Join(" | ", report)}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

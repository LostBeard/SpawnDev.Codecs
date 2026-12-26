// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP9 files beyond 4:2:0 with 8 bits and BT.601: VideoFileEncodeOptions.Vp9Chroma, Vp9BitDepth and Vp9ColorSpace, and the conversion behind them (RgbToYuvGpu).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// The planes of a float picture by the colour spaces' formulas, not rounded. <paramref name="matrix"/> is H.273's code (0: G, B, R in the full range). For 8 bits a value counts
    /// as the byte ComfyUI saves it as, x * 255 without its fraction.
    /// </summary>
    private static double[] ExactPlanes(float[] rgb, int channels, int w, int h, ChromaSampling chroma, int depth, int matrix)
    {
        int ssX = chroma.SubsamplingX(), ssY = chroma.SubsamplingY(), cw = (w + ssX) >> ssX, ch = (h + ssY) >> ssY;
        double steps = 1 << (depth - 8), all = (1 << depth) - 1;
        var (kr, kb) = matrix switch { 1 => (0.2126, 0.0722), 7 => (0.212, 0.087), 9 => (0.2627, 0.0593), _ => (0.299, 0.114) };
        double Value(int x, int y, int c)
        {
            float v = rgb[(y * w + x) * channels + (channels == 1 ? 0 : c)];
            v = v > 0 ? Math.Min(v, 1) : 0;
            return depth == 8 ? (int)(v * 255f) / 255.0 : v;
        }
        double Sample(int plane, double r, double g, double b)
        {
            if (matrix == 0) return all * (plane == 0 ? g : plane == 1 ? b : r);
            double y = kr * r + (1 - kr - kb) * g + kb * b;
            return steps * (plane == 0 ? 16 + 219 * y : plane == 1 ? 128 + 112 * (b - y) / (1 - kb) : 128 + 112 * (r - y) / (1 - kr));
        }
        var planes = new double[w * h + 2 * cw * ch];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) planes[y * w + x] = Sample(0, Value(x, y, 0), Value(x, y, 1), Value(x, y, 2));
        for (int row = 0; row < ch; row++)
            for (int c = 0; c < cw; c++)
            {
                double[] mean = new double[3];
                for (int dy = 0; dy <= ssY; dy++)
                    for (int dx = 0; dx <= ssX; dx++)
                        for (int k = 0; k < 3; k++) mean[k] += Value(Math.Min(w - 1, (c << ssX) + dx), Math.Min(h - 1, (row << ssY) + dy), k) / (1 << (ssX + ssY));
                for (int plane = 1; plane < 3; plane++) planes[w * h + (plane - 1) * cw * ch + row * cw + c] = Sample(plane, mean[0], mean[1], mean[2]);
            }
        return planes;
    }

    /// <summary>Every chroma format, bit depth and matrix, on a picture of odd size with values below 0, above 1 and not a number: each sample is the formula's, rounded.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task RgbToYuvGpu_EveryFormat_FollowsTheFormulas()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 13, h = 7;
            var converter = new RgbToYuvGpu(acc);
            await converter.EnsureKernelsAsync();
            var failures = new List<string>();
            int formats = 0;
            double[] worst = new double[3];
            foreach (int channels in new[] { 3, 4, 1 })
            {
                var random = new Random(5);
                float[] rgb = Enumerable.Range(0, w * h * channels).Select(_ => (float)(random.NextDouble() * 1.2 - 0.1)).ToArray();
                float[] special = { 1, 0, 0.5f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, 1 / 255f, 254 / 255f };   // white, black, grey ...: whole pixels
                for (int i = 0; i < special.Length * channels; i++) rgb[i] = special[i / channels];
                using var source = acc.Allocate1D<float>(rgb.Length);
                source.View.CopyFromCPU(rgb);
                foreach (var chroma in Enum.GetValues<ChromaSampling>())
                    foreach (int depth in new[] { 8, 10, 12 })
                        foreach (int matrix in new[] { 1, 6, 7, 9, 0 })
                        {
                            if (matrix == 0 && chroma != ChromaSampling.Yuv444) continue;
                            if (channels != 3 && (depth == 12 || matrix is not (0 or 6))) continue;   // where a pixel's floats are does not depend on them
                            string tag = $"{chroma}, {depth} bits, matrix {matrix}, {channels} floats a pixel";
                            var (luma, each) = RgbToYuvGpu.PlaneBytes(w, h, chroma, depth);
                            using var y = acc.Allocate1D<byte>(luma);
                            using var u = acc.Allocate1D<byte>(each);
                            using var v = acc.Allocate1D<byte>(each);
                            converter.Convert(source.View, channels, w, h, chroma, depth, matrix, y.View, u.View, v.View);
                            await acc.SynchronizeAsync();
                            byte[] planes = (await y.View.CopyToHostAsync()).Concat(await u.View.CopyToHostAsync()).Concat(await v.View.CopyToHostAsync()).ToArray();
                            double[] exact = ExactPlanes(rgb, channels, w, h, chroma, depth, matrix);
                            if (planes.Length != exact.Length * (depth == 8 ? 1 : 2)) { failures.Add($"{tag}: {planes.Length} bytes for {exact.Length} samples"); continue; }
                            // half a step of rounding, and what 15-bit factors and 16-bit values leave out
                            double limit = 0.5 + 0.2 * (1 << (depth - 8)) / 16;
                            int wrong = 0;
                            for (int k = 0; k < exact.Length; k++)
                            {
                                double off = Math.Abs(Vp9SampleAt(planes, k, depth) - exact[k]);
                                worst[(depth - 8) / 2] = Math.Max(worst[(depth - 8) / 2], off);
                                if (off > limit && wrong++ == 0) failures.Add($"{tag}: sample {k} is {Vp9SampleAt(planes, k, depth)}, the formula gives {exact[k]:F3}");
                            }
                            formats++;
                        }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: RGB to YUV, {formats} formats of {w}x{h}: at most {worst[0]:F3} / {worst[1]:F3} / {worst[2]:F3} from the formulas with 8 / 10 / 12 bits");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>One encoder makes files of large pictures, then of smaller ones, in every codec and in other VP9 formats: each file is the one a new encoder makes.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_LargePicturesThenSmall_SameFilesAsNewEncoders()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (name, options) in new (string, VideoFileEncodeOptions)[]
            {
                ("VP8", new() { Codec = VideoCodec.Vp8, Container = VideoContainer.WebM }),
                ("VP9", new() { Codec = VideoCodec.Vp9, Container = VideoContainer.WebM }),
                ("VP9 4:4:4, 10 bits", new() { Codec = VideoCodec.Vp9, Vp9Chroma = ChromaSampling.Yuv444, Vp9BitDepth = 10, Container = VideoContainer.WebM }),
                ("AV1", new() { Codec = VideoCodec.Av1, Container = VideoContainer.WebM }),
                ("AV1, 10 bits", new() { Codec = VideoCodec.Av1, Av1BitDepth = 10, Av1Colors = VideoColors.Bt709, Container = VideoContainer.WebM }),
                ("AV1 4:4:4", new() { Codec = VideoCodec.Av1, Av1Chroma = ChromaSampling.Yuv444, Container = VideoContainer.WebM }),
                ("AV1 without colour", new() { Codec = VideoCodec.Av1, Av1Monochrome = true, Container = VideoContainer.WebM }),
            })
                foreach (var (w, h) in new[] { (272, 144), (79, 45), (64, 64), (144, 80) })
                {
                    var frames = TestFrames(w, h, 3, smooth: true);
                    byte[] file;
                    try { file = await encoder.EncodeAsync(frames, w, h, 24, 1, null, options); }
                    catch (Exception ex) { failures.Add($"{name} {w}x{h}: {ex.GetType().Name}: {ex.Message}"); continue; }
                    using var other = new VideoFileEncoderGpu(acc);
                    byte[] expected = await other.EncodeAsync(frames, w, h, 24, 1, null, options);
                    if (!file.AsSpan().SequenceEqual(expected)) failures.Add($"{name} {w}x{h}: {file.Length} bytes, {expected.Length} from a new encoder, not the same");
                }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Files of every kind of format: our decoder and ffmpeg show the same pictures in the file's own format, close to the frames converted by the formulas (lossless RGB: the
    /// frames' own bytes), and the container says what they are. One is coded for a bitrate, in two passes. Our loader makes RGB of each again, float for float what ffmpeg makes of
    /// it (lossless RGB: what saving the frames as bytes keeps).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Vp9Formats_PlayersShowTheFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 79, h = 45, fps = 24;
            using var encoder = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            var rgb8 = new VideoFileEncodeOptions { Vp9Chroma = ChromaSampling.Yuv444, Vp9ColorSpace = Vp9ColorSpace.Srgb };
            foreach (var (name, options, frames, profile, matrix, colours) in new (string, VideoFileEncodeOptions, int, int, int, int[])[]
            {
                // colours: primaries, transfer, matrix, full range, as MP4 has them
                ("lossless RGB", rgb8 with { QIndex = 0 }, 4, 1, 0, new[] { 1, 13, 0, 1 }),
                ("RGB, 12 bits", rgb8 with { Vp9BitDepth = 12, Container = VideoContainer.WebM }, 4, 3, 0, new[] { 1, 13, 0, 1 }),
                ("4:4:4, 10 bits, BT.709, hidden frames", new() { Vp9Chroma = ChromaSampling.Yuv444, Vp9BitDepth = 10, Vp9ColorSpace = Vp9ColorSpace.Bt709, AltRefInterval = 3, Container = VideoContainer.WebM },
                    7, 3, 1, new[] { 1, 1, 1, 0 }),
                ("4:2:2, 12 bits, BT.2020", new() { Vp9Chroma = ChromaSampling.Yuv422, Vp9BitDepth = 12, Vp9ColorSpace = Vp9ColorSpace.Bt2020 }, 4, 3, 9, new[] { 9, 2, 9, 0 }),
                ("4:4:0", new() { Vp9Chroma = ChromaSampling.Yuv440, Container = VideoContainer.Mkv }, 4, 1, 6, new[] { 2, 2, 2, 0 }),
                ("4:2:0, 10 bits", new() { Vp9BitDepth = 10 }, 4, 2, 6, new[] { 2, 2, 2, 0 }),
                ("4:2:0, BT.709", new() { Vp9ColorSpace = Vp9ColorSpace.Bt709, Container = VideoContainer.WebM }, 4, 0, 1, new[] { 1, 1, 1, 0 }),
                ("4:2:0, 10 bits, for a bitrate", new() { Vp9BitDepth = 10, VideoTwoPass = true, VideoBitrate = 250_000, Container = VideoContainer.WebM }, 16, 2, 6, new[] { 2, 2, 2, 0 }),
            })
            {
                bool mp4 = options.Container == VideoContainer.Mp4;
                int depth = options.Vp9BitDepth, ssX = options.Vp9Chroma.SubsamplingX(), ssY = options.Vp9Chroma.SubsamplingY(), cw = (w + ssX) >> ssX, ch = (h + ssY) >> ssY;
                var source = TestFrames(w, h, frames, smooth: true);
                byte[] file = await encoder.EncodeAsync(source, w, h, fps, 1, null, options);

                var packets = mp4 ? Mp4Samples(file, out _) : Vp9Packets.ReadFile(file).ToList();
                if (packets.Count != frames) failures.Add($"{name}: {packets.Count} packets for {frames} frames");
                foreach (byte[] p in packets)
                    if ((p[0] >> 5 & 1 | p[0] >> 3 & 2) != profile) { failures.Add($"{name}: a packet of profile {p[0] >> 5 & 1 | p[0] >> 3 & 2}, not {profile}"); break; }
                if (options.AltRefInterval != null && !packets.Any(p => (p[^1] & 0xE0) == 0xC0)) failures.Add($"{name}: no packet has a hidden frame");

                var pictures = new List<byte[]>();
                using (var dec = new Vp9DecoderGpu(acc))
                    foreach (byte[] p in packets)
                    {
                        var shown = await dec.DecodePacketAsync(p);
                        if (shown == null) { failures.Add($"{name}: packet {pictures.Count} shows nothing"); break; }
                        if (shown.Format != new Vp9PictureFormat(w, h, ssX, ssY, depth, options.Vp9ColorSpace, matrix == 0) || shown.Format.MatrixCoefficients != matrix)
                            failures.Add($"{name}: the decoder says {shown.Format}");
                        pictures.Add(shown.Planes);
                    }

                // the pictures against the frames, in 8-bit steps, for each plane
                double[] error = new double[3];
                bool same = true;
                for (int n = 0; n < Math.Min(frames, pictures.Count); n++)
                {
                    double[] exact = ExactPlanes(source[n], 3, w, h, options.Vp9Chroma, depth, matrix);
                    if (pictures[n].Length != exact.Length * (depth == 8 ? 1 : 2)) { failures.Add($"{name}: picture {n} has {pictures[n].Length} bytes for {exact.Length} samples"); break; }
                    for (int k = 0; k < exact.Length; k++)
                    {
                        int plane = k < w * h ? 0 : k < w * h + cw * ch ? 1 : 2;
                        error[plane] += Math.Abs(Vp9SampleAt(pictures[n], k, depth) - exact[k]) / (1 << (depth - 8)) / (frames * (plane == 0 ? w * h : cw * ch));
                        same &= Vp9SampleAt(pictures[n], k, depth) == (int)Math.Round(exact[k]);
                    }
                }
                if (options.QIndex == 0 && !same) failures.Add($"{name}: not the frames' own bytes");
                // at quantizer 30 a coefficient is off by at most half a step of 37 / 8 a sample, a little more where the dead zone drops one: about 1.3 on average
                if (options.VideoBitrate == null && error.Max() > 2.5) failures.Add($"{name}: errors of {error[0]:F2} / {error[1]:F2} / {error[2]:F2} steps");

                // what the container says
                int[] said;
                if (mp4)
                {
                    int at = file.AsSpan().IndexOf("vpcC"u8) + 8;   // behind the box's name, version and flags
                    said = new[] { file[at + 3], file[at + 4], file[at + 5], file[at + 2] & 1 }.Select(k => (int)k).ToArray();
                    int code = file[at + 2] >> 1 & 7, expectedCode = options.Vp9Chroma switch { ChromaSampling.Yuv444 => 3, ChromaSampling.Yuv422 => 2, _ => 1 };
                    if (file[at] != profile || file[at + 2] >> 4 != depth || code != expectedCode) failures.Add($"{name}: vpcC says profile {file[at]}, {file[at + 2] >> 4} bits, chroma {code}");
                }
                else
                {
                    var track = new MatroskaContainer(new MemoryStream(file)).Tracks.First();
                    said = new[] { (int)(track.ColourPrimaries ?? 2), (int)(track.ColourTransferCharacteristics ?? 2), (int)(track.ColourMatrixCoefficients ?? 2), track.ColourRange == 2 ? 1 : 0 };
                    byte[]? expected = profile == 0 ? null : new byte[] { 1, 1, (byte)profile, 2, 1, 10, 3, 1, (byte)depth }
                        .Concat(options.Vp9Chroma switch { ChromaSampling.Yuv440 => System.Array.Empty<byte>(), ChromaSampling.Yuv444 => new byte[] { 4, 1, 3 }, ChromaSampling.Yuv422 => new byte[] { 4, 1, 2 }, _ => new byte[] { 4, 1, 1 } }).ToArray();
                    if (!(track.CodecPrivate ?? System.Array.Empty<byte>()).SequenceEqual(expected ?? System.Array.Empty<byte>())) failures.Add($"{name}: CodecPrivate {Convert.ToHexString(track.CodecPrivate ?? System.Array.Empty<byte>())}");
                }
                if (!said.SequenceEqual(colours)) failures.Add($"{name}: the file says primaries, transfer, matrix, full range {string.Join(", ", said)}, not {string.Join(", ", colours)}");

                int bytes = encoder.LastVideoPackets.Sum(p => p.Bytes);
                if (options.VideoBitrate is { } bitrate)
                {
                    double want = bitrate / 8.0 * frames / fps;
                    if (Math.Abs(bytes - want) > 0.1 * want) failures.Add($"{name}: {bytes} B of {want:F0}");
                }

                // RGB again
                var loaded = await loader.LoadAsync(file);
                if (loaded.Width != w || loaded.Height != h || loaded.BitDepth != depth || loaded.Frames.Count != frames || loaded.TransferCharacteristics != colours[1])
                    failures.Add($"{name}: loaded {loaded.Frames.Count} pictures of {loaded.Width}x{loaded.Height}, {loaded.BitDepth} bits, transfer {loaded.TransferCharacteristics}");
                double back = 0;
                int changed = 0;
                for (int n = 0; n < Math.Min(frames, loaded.Frames.Count); n++)
                    for (int k = 0; k < Math.Min(source[n].Length, loaded.Frames[n].Length); k++)
                    {
                        float was = Math.Clamp(source[n][k], 0f, 1f), now = loaded.Frames[n][k];
                        back += Math.Abs(was - now) * 255.0 / ((double)frames * source[n].Length);
                        if ((int)(was * 255f) != (int)(now * 255f)) changed++;
                    }
                if (options.QIndex == 0 && changed > 0) failures.Add($"{name}: {changed} values of the loaded pictures are not saved as the frames' bytes");
                if (options.VideoBitrate == null && back > 6) failures.Add($"{name}: the loaded pictures are {back:F2} steps from the frames");

                string ffmpeg = "not run";
                if (FfmpegOracle.IsAvailable())
                {
                    string pixels = (matrix == 0 ? "gbrp" : options.Vp9Chroma switch { ChromaSampling.Yuv422 => "yuv422p", ChromaSampling.Yuv440 => "yuv440p", ChromaSampling.Yuv444 => "yuv444p", _ => "yuv420p" })
                        + (depth == 8 ? "" : $"{depth}le");
                    string kind = mp4 ? ".mp4" : options.Container == VideoContainer.Mkv ? ".mkv" : ".webm";
                    var theirs = FfmpegOracle.DecodeVideo(file, kind, pixels, (w * h + 2 * cw * ch) * (depth == 8 ? 1 : 2));
                    ffmpeg = $"{theirs.Count} pictures";
                    if (theirs.Count != pictures.Count) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures, we {pictures.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, pictures.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(pictures[n])) { failures.Add($"{name}: ffmpeg's picture {n} is not ours"); break; }
                    if (matrix != 0)   // swscale takes RGB planes through YUV: up to a step off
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
                report.Add($"{name}: {bytes} B, errors {error[0]:F2} / {error[1]:F2} / {error[2]:F2}, as RGB {back:F2}, ffmpeg {ffmpeg}");
            }

            // what no file can have
            var frame = TestFrames(16, 16, 1);
            foreach (var (name, options) in new (string, VideoFileEncodeOptions)[]
            {
                ("RGB with 4:2:0", new() { Vp9ColorSpace = Vp9ColorSpace.Srgb }),
                ("4:4:0 in MP4", new() { Vp9Chroma = ChromaSampling.Yuv440 }),
                ("9 bits", new() { Vp9BitDepth = 9 }),
                ("no colour space", new() { Vp9ColorSpace = Vp9ColorSpace.Unknown }),
                ("a chroma format of its own", new() { Vp9Chroma = (ChromaSampling)4 }),
            })
            {
                bool refused = false;
                try { await encoder.EncodeAsync(frame, 16, 16, fps, 1, null, options); }
                catch (Exception ex) when (ex is ArgumentException or NotSupportedException) { refused = true; }
                if (!refused) failures.Add($"accepted: {name}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 files of {w}x{h}, errors in 8-bit steps for each plane: {string.Join(" | ", report)}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

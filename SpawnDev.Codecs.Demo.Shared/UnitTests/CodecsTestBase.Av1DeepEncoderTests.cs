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
    /// Areas of 4x4 pixels: each goes on with the row above it, downwards, or with the column to its left, to the right, and which of the two is another matter for every one; with noise of a few
    /// levels. Only a block of its own can predict each, no larger one with a single direction, and no palette has it. <see cref="Av1OtherChroma"/> gives it chroma that is a straight line of the luma,
    /// for the tools that smooth pictures leave alone: chroma from luma, and four blocks of 4x4.
    /// </summary>
    private static double DeepEdges(int x, int y, int f)
    {
        static uint Hash(int a, int b) => (uint)(a * 374761393 ^ b * 668265263) * 1274126177u;
        int cx = x, cy = y;
        while (cx >= 4 && cy >= 4)
            if ((Hash(cx >> 2, cy >> 2) >> 29 & 1) != 0) cy = (cy & ~3) - 1;
            else cx = (cx & ~3) - 1;
        return 60 + (Hash(cx, cy) >> 25) + ((uint)(x * 73856093 ^ y * 19349663 ^ f * 83492791) * 2654435761u >> 30);
    }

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
    /// Streams with full chroma (4:4:4) of 8 bits (10 and 12: the next two tests): our decoder and ffmpeg show the encoder's reconstruction, the header names the format, chroma is as close to its
    /// source as luma or as its quantizer's step lets it be, every coding tool is used with it, and an encoder that changes to it codes as a new one does.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FullChroma_DecodesToTheReconstruction() => Av1OtherChroma(ChromaSampling.Yuv444, 8);

    /// <summary>The same with 10 bits, by an encoder that coded 8 and 12 bits before.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FullChroma_10Bits_DecodesToTheReconstruction() => Av1OtherChroma(ChromaSampling.Yuv444, 10);

    /// <summary>The same with 12 bits, by an encoder that coded 8 and 10 bits before.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FullChroma_12Bits_DecodesToTheReconstruction() => Av1OtherChroma(ChromaSampling.Yuv444, 12);

    /// <summary>The same with 4:2:2, whose chroma transforms are twice as high as wide, of 8, 10 and 12 bits.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_HalvedChroma_DecodesToTheReconstruction() => Av1OtherChroma(ChromaSampling.Yuv422, 8, 10, 12);

    private async Task Av1OtherChroma(ChromaSampling chroma, params int[] depths)
    {
        string title = chroma == ChromaSampling.Yuv422 ? "4:2:2" : "4:4:4";
        int ssx = chroma.SubsamplingX();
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
            int compared = depths.Contains(10) ? 10 : depths[0];   // the depth of the key frame that a new encoder codes, too
            const int frames = 3;
            // what the frames use, in all: blocks with coefficients by size, chroma palettes, cells with chroma from luma, blocks of four 4x4, chroma's restoration units
            int[] coded = new int[4];
            int palettes = 0, fromLuma = 0, small = 0, restored = 0, wholes64 = 0;
            Func<int, int, int, double> edges = DeepEdges;
            byte[][] Planes(Func<int, int, int, double> picture, int w, int h, int bits, int f)
            {
                double Follows(int a, int b, double times) => 128 + times * ((picture(a << ssx, b, f) + picture((a << ssx) + ssx, b, f)) / 2 - 128);
                bool follows = picture == edges;
                return new[]
                {
                    DeepPlane(w, h, bits, (a, b) => picture(a, b, f)), DeepPlane((w + ssx) >> ssx, h, bits, (a, b) => follows ? Follows(a, b, 0.5) : picture((a << ssx) + 64, b, f)),
                    DeepPlane((w + ssx) >> ssx, h, bits, (a, b) => follows ? Follows(a, b, -0.375) : 255 - picture(a << ssx, b + 64, f)),
                };
            }
            // one depth alone: the encoder codes the others first, so that it changes to this one
            foreach (int bits in depths.Length > 1 ? System.Array.Empty<int>() : new[] { 8, 10, 12 }.Except(depths))
            {
                byte[][] p = Planes(DeepFlash, 192, 128, bits, 0);
                enc.Format = new Av1StreamFormat(ExtraBits: bits - 8, Chroma: chroma);
                await enc.EncodeKeyFrameAsync(p[0], p[1], p[2], 192, 128, 90, layouts.GetTileLayout(192, 128));
            }
            foreach (var (name, picture, w, h, quantizers) in new (string Name, Func<int, int, int, double> Picture, int W, int H, int[] Q)[]
            {
                ("slopes", DeepSlopes, 352, 288, new[] { 4, 60, 160 }), ("extremes", DeepExtremes, 320, 256, new[] { 1, 40, 120, 255 }), ("flash", DeepFlash, 192, 128, new[] { 1, 90, 255 }),
                ("small", DeepExtremes, 17, 33, new[] { 30 }), ("odd", DeepSlopes, 79, 45, new[] { 20 }), ("edges", DeepEdges, 96, 64, new[] { 40 }),
            })
                foreach (int q in quantizers)
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    var line = new List<string>();
                    foreach (int bits in depths)
                    {
                        string what = $"{name} {w}x{h} q{q}, {bits} bits";
                        int size = bits > 8 ? 2 : 1, wide = (w + ssx) >> ssx;   // (of chroma)
                        int[] starts = { 0, w * h, w * h + wide * h, w * h + 2 * wide * h };
                        enc.Format = new Av1StreamFormat(ExtraBits: bits - 8, Chroma: chroma);
                        dec.Reset();
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        double[] worst = { 99, 99, 99 };
                        var byKind = new double[3, 4];   // extremes: the squared errors of each plane in the four kinds of windows
                        for (int f = 0; f < frames; f++)
                        {
                            byte[][] p = Planes(picture, w, h, bits, f);
                            units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(p[0], p[1], p[2], w, h, q, tiles) : await enc.EncodeFrameAsync(p[0], p[1], p[2], w, h, q, tiles));
                            recons.Add(await enc.ReadReconAsync());
                            for (int plane = 0; plane < 3; plane++)
                                worst[plane] = Math.Min(worst[plane], DeepPsnr(recons[f].AsSpan(starts[plane] * size, (starts[plane + 1] - starts[plane]) * size).ToArray(), p[plane], starts[plane + 1] - starts[plane], bits));
                            for (int plane = 0; plane < 3; plane++)
                                for (int i = 0; i < starts[plane + 1] - starts[plane]; i++)
                                {
                                    double d = Vp9SampleAt(recons[f], starts[plane] + i, bits) - Vp9SampleAt(p[plane], i, bits);
                                    int across = plane == 0 ? w : wide;
                                    byKind[plane, ((i % across * w / across >> 6) + (i / across >> 6) + (plane > 0 ? 1 : 0)) % 4] += d * d;
                                }
                            var shown = await dec.DecodePacketAsync(units[f]);
                            if (shown == null) { failures.Add($"{what} frame {f}: does not decode"); continue; }
                            if ((shown.Format.BitDepth, shown.Format.SubsamplingX, shown.Format.SubsamplingY) != (bits, ssx, 0)) failures.Add($"{what} frame {f}: the stream says {shown.Format}");
                            int same = FirstDifference(recons[f], shown.Planes);
                            if (same < recons[f].Length || shown.Planes.Length != recons[f].Length)
                                failures.Add($"{what} frame {f}: decodes to another picture than the encoder's reconstruction from sample {same / size} on, the planes start at {starts[1]} and {starts[2]}");
                            int[] n = await enc.CountCodedBlocksAsync();
                            for (int k = 0; k < 4; k++) coded[k] += n[k];
                            wholes64 += (await enc.CountBlocksAsync())[3];
                            palettes += (await enc.CountPalettesAsync())[7];
                            fromLuma += await enc.CountCflCellsAsync();
                            small += (await enc.CountIntra4x4Async())[1];
                            n = await enc.CountRestorationUnitsAsync();
                            restored += n[2] + n[3];
                        }
                        if (FfmpegOracle.IsAvailable())
                        {
                            var theirs = FfmpegOracle.DecodeVideo(units.SelectMany(b => b).ToArray(), ".obu", (ssx == 0 ? "yuv444p" : "yuv422p") + (bits == 8 ? "" : $"{bits}le"), starts[3] * size);
                            if (theirs.Count != frames) failures.Add($"{what}: ffmpeg shows {theirs.Count} pictures of {frames}");
                            for (int f = 0; f < Math.Min(frames, theirs.Count); f++)
                                if (!theirs[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{what} frame {f}: ffmpeg shows another picture");
                        }
                        // the planes are of one kind of picture, so chroma may not be much worse than luma, unless luma's own palettes show it better than coefficients could: what a
                        // quantizer's step leaves of a coefficient is spread evenly over it (a coefficient is 8 times a sample's scale)
                        double step = Av1DequantTables.AcQuantQtx(q, 0, bits) / 8.0, byStep = 10 * Math.Log10(Math.Pow((1 << bits) - 1, 2) * 12 / (step * step));
                        if (name == "extremes" && q <= 40)
                            report.Add($"{what}, dB by the kind of window: " + string.Join("; ", Enumerable.Range(0, 3).Select(plane => string.Join(" / ", Enumerable.Range(0, 4).Select(kind =>
                                $"{10 * Math.Log10(Math.Pow((1 << bits) - 1, 2) * (starts[plane + 1] - starts[plane]) / 4 * frames / Math.Max(1e-9, byKind[plane, kind])):F1}")))));
                        if (Math.Min(worst[1], worst[2]) < Math.Min(Math.Min(worst[0], 60) - 6, byStep)) failures.Add($"{what}: {worst[0]:F2} / {worst[1]:F2} / {worst[2]:F2} dB, by the step {byStep:F2}");
                        line.Add($"{bits}: {units.Sum(b => b.Length)} B, {worst[0]:F2} / {worst[1]:F2} / {worst[2]:F2} dB");
                        if (name == "slopes" && q == 60 && bits == compared) first = units[0];
                    }
                    report.Add($"{name} q{q}: {string.Join(", ", line)}");
                }
            {
                byte[][] p = Planes(DeepSlopes, 352, 288, compared, 0);
                using var fresh = VideoFileEncoderGpu.NewAv1Encoder(acc);
                fresh.Format = new Av1StreamFormat(ExtraBits: compared - 8, Chroma: chroma);
                if (!(await fresh.EncodeKeyFrameAsync(p[0], p[1], p[2], 352, 288, 60, layouts.GetTileLayout(352, 288))).AsSpan().SequenceEqual(first)) failures.Add("a new encoder codes another key frame than one that coded others before");
                await ThrowsAsync<ArgumentException>(() => fresh.EncodeKeyFrameAsync(p[0], p[1].AsMemory(2), p[2], 352, 288, 60, layouts.GetTileLayout(352, 288)), "a chroma plane that is a sample short");
                fresh.Format = new Av1StreamFormat(Monochrome: true, Chroma: chroma);
                await ThrowsAsync<ArgumentException>(() => fresh.EncodeKeyFrameAsync(p[0], p[1], p[2], 352, 288, 60, layouts.GetTileLayout(352, 288)), "another chroma format of a stream without chroma");
                fresh.Format = new Av1StreamFormat(Chroma: ChromaSampling.Yuv440);
                await ThrowsAsync<ArgumentException>(() => fresh.EncodeKeyFrameAsync(p[0], p[1], p[2], 352, 288, 60, layouts.GetTileLayout(352, 288)), "4:4:0");
            }
            string used = $"blocks with coefficients {string.Join(" / ", coded)}, 64x64 blocks {wholes64}, chroma palettes {palettes}, cells with chroma from luma {fromLuma}, blocks of four 4x4 {small}, chroma restoration units {restored}";
            if (coded.Take(3).Min() == 0 || coded[3] != 0 || wholes64 == 0 || palettes == 0 || fromLuma == 0 || small == 0 || restored == 0) failures.Add($"a tool is not used: {used}");
            foreach (string s in report) Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 {title}, {s}");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 {title}, {used}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// AV1 files of 8, 10 and 12 bits, 4:2:0, 4:2:2 and 4:4:4, with and without named colours, as R, G and B, without colour and for a bitrate: our decoder and ffmpeg show the same pictures in the file's own format,
    /// close to the frames converted by the formulas; the stream and the container name the colours; our loader makes RGB of each again, float for float what ffmpeg makes of it.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Av1Formats_PlayersShowTheFrames()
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
                ("4:4:4", new() { Av1Chroma = ChromaSampling.Yuv444 }, 4),
                ("4:4:4, 10 bits, PQ", new() { Av1Chroma = ChromaSampling.Yuv444, Av1BitDepth = 10, Av1Colors = VideoColors.Bt2020Pq, Container = VideoContainer.WebM }, 4),
                ("4:4:4, 12 bits, BT.709", new() { Av1Chroma = ChromaSampling.Yuv444, Av1BitDepth = 12, Av1Colors = VideoColors.Bt709, Container = VideoContainer.Mkv }, 2),
                ("RGB", new() { Av1Chroma = ChromaSampling.Yuv444, Av1Colors = VideoColors.Srgb }, 4),
                ("RGB, 10 bits", new() { Av1Chroma = ChromaSampling.Yuv444, Av1BitDepth = 10, Av1Colors = VideoColors.Srgb, Container = VideoContainer.WebM }, 4),
                ("RGB, 12 bits, BT.2020 PQ", new() { Av1Chroma = ChromaSampling.Yuv444, Av1BitDepth = 12, Av1Colors = new(9, 16, 0) }, 2),
                ("4:4:4, for a bitrate", new() { Av1Chroma = ChromaSampling.Yuv444, VideoBitrate = 300_000 }, 16),
                ("4:2:2", new() { Av1Chroma = ChromaSampling.Yuv422 }, 4),
                ("4:2:2, 10 bits, BT.709", new() { Av1Chroma = ChromaSampling.Yuv422, Av1BitDepth = 10, Av1Colors = VideoColors.Bt709, Container = VideoContainer.Mkv }, 4),
                ("4:2:2, 12 bits, PQ", new() { Av1Chroma = ChromaSampling.Yuv422, Av1BitDepth = 12, Av1Colors = VideoColors.Bt2020Pq, Container = VideoContainer.WebM }, 2),
                ("8 bits again", new(), 2),
            })
            {
                var options = asked with { Codec = VideoCodec.Av1 };
                bool mono = options.Av1Monochrome, full = options.Av1Chroma == ChromaSampling.Yuv444;
                int ssx = options.Av1Chroma.SubsamplingX(), ssy = options.Av1Chroma.SubsamplingY(), cw = (w + ssx) >> ssx, ch = (h + ssy) >> ssy;
                string sampling = full ? "yuv444p" : ssy == 0 ? "yuv422p" : "yuv420p";
                int depth = options.Av1BitDepth, matrix = options.Av1Colors?.Matrix ?? 2, size = depth > 8 ? 2 : 1, samples = w * h + (mono ? 0 : 2 * cw * ch);
                var (primaries, transfer, _) = options.Av1Colors ?? new VideoColors(2, 2, 2);
                var source = TestFrames(w, h, frames, smooth: true);
                byte[] file = await encoder.EncodeAsync(source, w, h, fps, 1, null, options);
                var pictures = new List<byte[]>();
                using (var dec = new Av1DecoderGpu(acc))
                    foreach (byte[] packet in Av1Packets.ReadFile(file))
                    {
                        var shown = await dec.DecodePacketAsync(packet);
                        if (shown == null) continue;   // (the sequence header the container has too)
                        if (shown.Format != new Av1PictureFormat(w, h, ssx, ssy, depth, mono, matrix, matrix == 0, transfer) { ColorPrimaries = primaries }) failures.Add($"{name}: the decoder says {shown.Format}");
                        pictures.Add(shown.Planes);
                    }
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures of {frames}");

                // the pictures against the frames, in 8-bit steps
                double error = 0;
                if (matrix != 2 || depth > 8 || ssy == 0)   // (4:2:0 of 8 bits without colours are WebPRgbaToYuvGpu's, whose chroma is averaged in linear light)
                    for (int n = 0; n < pictures.Count; n++)
                    {
                        double[] exact = ExactPlanes(source[n], 3, w, h, options.Av1Chroma, depth, matrix == 2 ? 6 : matrix);
                        for (int k = 0; k < samples; k++) error += Math.Abs(Vp9SampleAt(pictures[n], k, depth) - exact[k]) / (1 << (depth - 8)) / ((double)frames * samples);
                    }
                if (options.VideoBitrate == null && error > 2.5) failures.Add($"{name}: an error of {error:F2} steps");

                int bytes = encoder.LastVideoPackets.Sum(p => p.Bytes);
                if (options.VideoBitrate is { } bitrate && Math.Abs(bytes - bitrate / 8.0 * frames / fps) > 0.1 * bitrate / 8.0 * frames / fps) failures.Add($"{name}: {bytes} B of {bitrate / 8.0 * frames / fps:F0}");

                if (options.Container != VideoContainer.Mp4)
                {
                    var track = new MatroskaContainer(new MemoryStream(file)).Tracks.First();
                    var said = (track.ColourPrimaries, track.ColourTransferCharacteristics, track.ColourMatrixCoefficients, track.ColourRange);
                    if (matrix == 2 ? said != (null, null, null, null) : (said.Item1, said.Item2, said.Item3, said.Item4) != ((ulong)primaries, (ulong)transfer, (ulong)matrix, matrix == 0 ? 2ul : 1ul)) failures.Add($"{name}: the container says {said}");
                }
                else
                {
                    int at = file.AsSpan().IndexOf("nclx"u8);
                    byte[] expected = { 0, (byte)primaries, 0, (byte)transfer, 0, (byte)matrix, (byte)(matrix == 0 ? 0x80 : 0) };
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
                    string kind = options.Container switch { VideoContainer.Mp4 => ".mp4", VideoContainer.Mkv => ".mkv", _ => ".webm" }, pixels = (mono ? "gray" : matrix == 0 ? "gbrp" : sampling) + (depth == 8 ? "" : $"{depth}le");
                    var theirs = FfmpegOracle.DecodeVideo(file, kind, pixels, samples * size);
                    if (theirs.Count != pictures.Count) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures, we {pictures.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, pictures.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(pictures[n].AsSpan(0, samples * size))) { failures.Add($"{name}: ffmpeg's picture {n} is not ours"); break; }
                    string stream = FfmpegOracle.Probe(file, kind, "-select_streams", "v", "-show_entries", "stream=profile,pix_fmt,color_space,color_transfer,color_primaries", "-of", "default=nw=1").Replace("\r", "");
                    foreach (string line in new[]
                    {
                        $"pix_fmt={pixels}", $"profile={(depth == 12 | ssx != ssy ? "Professional" : full ? "High" : "Main")}",
                        $"color_space={matrix switch { 0 => "gbr", 1 => "bt709", 9 => "bt2020nc", _ => "unknown" }}",
                        $"color_transfer={transfer switch { 1 => "bt709", 13 => "iec61966-2-1", 16 => "smpte2084", 18 => "arib-std-b67", _ => "unknown" }}",
                    })
                        if (!stream.Contains(line)) failures.Add($"{name}: ffprobe does not say {line}, but {stream.Replace('\n', ' ')}");
                    ffmpeg = $"{theirs.Count} pictures";
                    if (!mono & matrix != 0)   // (swscale takes RGB planes through YUV: up to a step off)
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
                ("4:4:0", new() { Av1Chroma = ChromaSampling.Yuv440 }),
            })
                await ThrowsAsync<ArgumentOutOfRangeException>(() => encoder.EncodeAsync(frame, 16, 16, fps, 1, null, options with { Codec = VideoCodec.Av1 }), name);
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(frame, 16, 16, fps, 1, null, new() { Codec = VideoCodec.Av1, Av1Colors = VideoColors.Srgb }), "RGB with 4:2:0");
            await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(frame, 16, 16, fps, 1, null, new() { Codec = VideoCodec.Av1, Av1Monochrome = true, Av1Chroma = ChromaSampling.Yuv444 }), "4:4:4 without colour");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 files of {w}x{h}, errors in 8-bit steps: {string.Join(" | ", report)}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 frames that are coded narrower than they are shown (Av1SuperResolutionGpu).

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Key, inter and intra-only frames of which only a part of the width is coded, in every format, with several sets of tools, one tile and many, odd widths, one frame taken back and coded again.
    /// Every frame decodes to the encoder's reconstruction, here and in ffmpeg, and that is as wide as the picture and close to it.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_SuperResolution_DecodesToTheReconstruction()
    {
        const int frames = 6, undone = 2, intraAt = 4;
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Pairs() { var e = Files(); e.OlderReference = e.CompoundPrediction = true; e.OlderInterval = 2; return e; }
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), wide = new(Chroma: ChromaSampling.Yuv422), grey = new(Monochrome: true);
            foreach (var (name, denominator, w, h, q, make, format, tileSuperblocks) in new (string, int, int, int, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat, int)[]
            {
                ("files' tools", 9, 208, 146, 100, Files, default, 4),
                ("half the width, tiles of one superblock", 16, 331, 146, 120, Files, default, 1),
                ("two references", 13, 235, 130, 90, Pairs, default, 1),
                ("one reference, fixed probabilities", 12, 208, 146, 60, () => new(acc), default, 4),
                ("4:4:4, 10 bits", 11, 209, 98, 80, Files, deep, 1),
                ("4:2:2", 14, 207, 98, 80, Files, wide, 4),
                ("grey only", 15, 208, 98, 80, Files, grey, 4),
            })
            {
                try
                {
                    int coded = Av1SuperResolutionGpu.CodedWidth(w, denominator);
                    using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = tileSuperblocks };
                    var tiles = layouts.GetTileLayout(coded, h);
                    using var enc = make();
                    enc.Format = format with { SuperResolution = denominator };
                    using var dec = new Av1DecoderGpu(acc);
                    var parser = new SpawnDev.Codecs.Video.Av1.Decoder.Av1ObuParser();
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    double worst = double.MaxValue;
                    int size = format.BitDepth > 8 ? 2 : 1, restored = 0;
                    for (int f = 0; f < frames; f++)
                    {
                        var (y, u, v) = Av1ReferencePicture(Av1AreasSample, w, h, f, format);
                        Task<byte[]> FrameAsync() => f == 0 ? enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles)
                            : f == intraAt ? enc.EncodeIntraOnlyFrameAsync(y, u, v, w, h, q, tiles) : enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                        byte[] unit = await FrameAsync();
                        if (f == undone)
                        {
                            enc.UndoFrame();
                            if (!(await FrameAsync()).AsSpan().SequenceEqual(unit)) failures.Add($"{name}: frame {f}, taken back, is coded another way");
                        }
                        if (enc.LastRestoration.Any) restored++;
                        byte[] recon = await enc.ReadReconAsync();
                        units.Add(unit);
                        recons.Add(recon);
                        foreach (var frame in parser.ParseTemporalUnit(unit))
                        {
                            var head = frame.Header;
                            if ((head.FrameWidth, head.UpscaledWidth, head.FrameHeight) != (coded, w, h))
                                failures.Add($"{name}: frame {f} is {head.FrameWidth}x{head.FrameHeight}, made {head.UpscaledWidth} wide, instead of {coded}x{h}, made {w} wide");
                            Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, head);
                        }
                        var picture = await dec.DecodePacketAsync(unit);
                        if (picture == null) failures.Add($"{name}: no picture {f}");
                        else if (!picture.Planes.AsSpan().SequenceEqual(recon.AsSpan(0, picture.Planes.Length))) failures.Add($"{name}: frame {f} is another picture than the encoder's reconstruction");
                        double error = 0;
                        for (int i = 0; i < w * h; i++)
                        {
                            double d = size == 2 ? (BitConverter.ToUInt16(recon, 2 * i) - BitConverter.ToUInt16(y, 2 * i)) / 4.0 : recon[i] - y[i];
                            error += d * d / (w * h);
                        }
                        worst = Math.Min(worst, 10 * Math.Log10(255 * 255 / Math.Max(error, 1e-6)));
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        string pixels = format.Monochrome ? "gray" : format.BitDepth > 8 ? "yuv444p10le" : format.Chroma == ChromaSampling.Yuv422 ? "yuv422p" : "yuv420p";
                        var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, format.Monochrome ? w * h : recons[0].Length);
                        if (shown.Count != frames) failures.Add($"{name}: ffmpeg decodes {shown.Count} of {frames} frames");
                        for (int f = 0; f < Math.Min(shown.Count, frames); f++)
                            if (!shown[f].AsSpan().SequenceEqual(recons[f].AsSpan(0, shown[f].Length))) failures.Add($"{name}: frame {f} is another picture in ffmpeg");
                    }
                    if (worst < 22) failures.Add($"{name}: a picture is only {worst:F1} dB from its source");
                    Console.WriteLine($"[report] {acc.AcceleratorType}: super-resolution, {name}, {coded} of {w} columns coded, {tiles.TileCount} tiles: {string.Join(' ', units.Select(x => x.Length))} B, {worst:F1} dB at least, {restored} of {frames} frames with loop restoration");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// When super-resolution pays: films at coarse quantizers with the whole width and with parts of it, luma PSNR and SSIM of what ffmpeg shows (CODECS_BENCH=1, desktop).
    /// VIDEO_BENCH_CLIP, VIDEO_BENCH_ONLY, VIDEO_BENCH_FRAMES (12), VIDEO_BENCH_INDICES (170,200,225,250), VIDEO_BENCH_SUPERRES (10,12,16).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Bench_VideoFileEncoder_Av1SuperResolution()
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            static int[] Numbers(string name, string usual) => (Environment.GetEnvironmentVariable(name) ?? usual).Split(',').Select(int.Parse).ToArray();
            int[] indices = Numbers("VIDEO_BENCH_INDICES", "170,200,225,250"), parts = Numbers("VIDEO_BENCH_SUPERRES", "10,12,16");
            using var encoder = new VideoFileEncoderGpu(acc);
            foreach (var (name, w, h, clip) in Vp8BenchClips(Numbers("VIDEO_BENCH_FRAMES", "12")[0], "VIDEO_BENCH_CLIP"))
            {
                if (!name.Contains(Environment.GetEnvironmentVariable("VIDEO_BENCH_ONLY") ?? "", StringComparison.OrdinalIgnoreCase)) continue;
                var luma = clip.Select(f => f.AsSpan(0, w * h).ToArray()).ToList();
                var grey = luma.Select(y => y.Select(v => v / 255f).ToArray()).ToList();
                var source = luma.Select(y => y.Select(v => (byte)Math.Round(16 + 219 * v / 255.0)).Concat(Enumerable.Repeat((byte)128, 2 * ((w + 1) / 2) * ((h + 1) / 2))).ToArray()).ToList();
                List<(double, double)>? whole = null, wholeSsim = null;
                foreach (int part in parts.Prepend(0))
                {
                    List<(double, double)> psnr = new(), ssim = new();
                    string detail = "";
                    foreach (int index in indices)
                    {
                        byte[] file = await encoder.EncodeAsync(grey, w, h, 30, 1, null, new VideoFileEncodeOptions
                        {
                            Codec = VideoCodec.Av1, Container = VideoContainer.WebM, FrameChannels = 1, QIndex = index, KeyFrameInterval = 9999, Av1SuperResolution = part,
                        });
                        var shown = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                        if (shown.Count != clip.Count) throw new Exception($"ffmpeg decoded {shown.Count} of {clip.Count} frames");
                        double p = LumaPsnr(source, shown, w, h), q = LumaSsim(source, shown, w, h);
                        psnr.Add((file.Length, p));
                        ssim.Add((file.Length, q));
                        detail += $"; {index}: {file.Length} B, {p:F2} dB, SSIM {q:F2} dB";
                    }
                    whole ??= psnr;
                    wholeSsim ??= ssim;
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {(part == 0 ? "the whole width" : $"8/{part} of the width")}: {BdRate(whole, psnr):+0.0;-0.0;0.0} % by PSNR, {BdRate(wholeSsim, ssim):+0.0;-0.0;0.0} % by SSIM{detail}");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

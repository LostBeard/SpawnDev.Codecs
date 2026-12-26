// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 films whose frames are coded in several sizes (Av1SizedReferencesGpu, Av1PlaneScalerGpu).

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Frames of several sizes, some with super-resolution, predicted from frames of other sizes: every format, several sets of tools, one tile and many, odd sizes, two frames taken back and coded again
    /// (one of them the first of its size), intra-only and switch frames, temporal layers. Every frame decodes to the encoder's reconstruction, here and in ffmpeg, has the size that was asked for, is to
    /// be shown as large as the picture, and is close to it.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_Resize_DecodesToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Pairs() { var e = Files(); e.OlderReference = e.CompoundPrediction = e.MaskedCompound = e.DistanceWeights = true; e.OlderInterval = 2; return e; }
            Av1InterFrameEncoderGpu Warps() { var e = Files(); e.WarpedMotion = e.OverlappedBlocks = e.EarlierVectors = e.DualFilters = true; return e; }
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), wide = new(Chroma: ChromaSampling.Yuv422), grey = new(Monochrome: true), layers = new(TemporalLayers: 3);
            // of each frame: how much of both sides, then of the width
            (int, int)[] sizes = { (0, 0), (12, 0), (16, 0), (16, 0), (0, 0), (0, 0), (9, 0), (0, 0) }, both = { (13, 0), (0, 0), (0, 16), (10, 12), (12, 0), (0, 9), (0, 0), (11, 0) };
            foreach (var (name, w, h, q, make, format, tileSuperblocks, plan, intraAt, switchAt) in new (string, int, int, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat, int, (int, int)[], int, int)[]
            {
                ("files' tools", 208, 146, 100, Files, default, 4, sizes, -1, -1),
                ("with super-resolution, tiles of one superblock", 331, 147, 120, Files, default, 1, both, -1, -1),
                ("two references", 235, 130, 90, Pairs, default, 1, both, 4, -1),
                ("warped and overlapped blocks, vectors of earlier frames", 208, 146, 90, Warps, default, 4, sizes, -1, 6),
                ("one reference, fixed probabilities", 208, 146, 60, () => new(acc), default, 4, both, -1, 5),
                ("4:4:4, 10 bits", 209, 99, 80, Files, deep, 1, sizes, 5, -1),
                ("4:2:2", 207, 98, 80, Files, wide, 4, both, -1, -1),
                ("grey only", 208, 98, 80, Files, grey, 4, sizes, -1, -1),
                ("three temporal layers", 208, 98, 80, Files, layers, 4, both, -1, -1),
            })
            {
                try
                {
                    using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = tileSuperblocks };
                    using var enc = make();
                    enc.RenderSize = (w, h);
                    using var dec = new Av1DecoderGpu(acc);
                    var parser = new SpawnDev.Codecs.Video.Av1.Decoder.Av1ObuParser();
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    double worst = double.MaxValue;
                    int size = format.BitDepth > 8 ? 2 : 1, scaled = 0;
                    for (int f = 0; f < plan.Length; f++)
                    {
                        var (y, u, v) = Av1ReferencePicture(Av1AreasSample, w, h, f, format);
                        void Next((int Resize, int Super) at)
                        {
                            enc.Format = format with { Resizes = true, SuperResolution = at.Super };
                            enc.Resize = at.Resize;
                        }
                        Task<byte[]> FrameAsync()
                        {
                            var (codedWidth, codedHeight) = enc.CodedSize(w, h);
                            var tiles = layouts.GetTileLayout(codedWidth, codedHeight);
                            enc.SwitchFrame = f == switchAt;
                            enc.TemporalLayer = Av1FramesAhead.TemporalLayer(f, Math.Max(1, format.TemporalLayers));
                            return f == 0 ? enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : f == intraAt ? enc.EncodeIntraOnlyFrameAsync(y, u, v, w, h, q, tiles) : enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                        }
                        Next(plan[f]);
                        byte[] unit = await FrameAsync();
                        if (f is 1 or 3)
                        {
                            // taken back; the first time another size comes in between, which is taken back too
                            enc.UndoFrame();
                            if (f == 1)
                            {
                                Next((14, 0));
                                await FrameAsync();
                                enc.UndoFrame();
                                Next(plan[f]);
                            }
                            if (!(await FrameAsync()).AsSpan().SequenceEqual(unit)) failures.Add($"{name}: frame {f}, taken back, is coded another way");
                        }
                        byte[] recon = await enc.ReadReconAsync();
                        units.Add(unit);
                        recons.Add(recon);
                        int shownWidth = Av1SuperResolutionGpu.CodedWidth(w, plan[f].Item1), shownHeight = Av1SuperResolutionGpu.CodedWidth(h, plan[f].Item1);
                        int coded = Av1SuperResolutionGpu.CodedWidth(shownWidth, plan[f].Item2);
                        foreach (var frame in parser.ParseTemporalUnit(unit))
                        {
                            var head = frame.Header;
                            if ((head.FrameWidth, head.UpscaledWidth, head.FrameHeight) != (coded, shownWidth, shownHeight))
                                failures.Add($"{name}: frame {f} is {head.FrameWidth}x{head.FrameHeight}, made {head.UpscaledWidth} wide, instead of {coded}x{shownHeight}, made {shownWidth} wide");
                            if ((head.RenderWidth, head.RenderHeight) != (w, h)) failures.Add($"{name}: frame {f} is to be shown as {head.RenderWidth}x{head.RenderHeight}");
                            Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, head);
                        }
                        if (f > 0 && (coded, shownHeight) != (w, h)) scaled++;
                        var picture = await dec.DecodePacketAsync(unit);
                        if (picture == null) failures.Add($"{name}: no picture {f}");
                        else if ((picture.Format.Width, picture.Format.Height) != (shownWidth, shownHeight)) failures.Add($"{name}: picture {f} is {picture.Format.Width}x{picture.Format.Height}");
                        else if (!picture.Planes.AsSpan().SequenceEqual(recon.AsSpan(0, picture.Planes.Length))) failures.Add($"{name}: frame {f} is another picture than the encoder's reconstruction");
                        // enlarged again, between the four pixels around each place
                        double error = 0;
                        double Shown(int px, int py) => size == 2 ? BitConverter.ToUInt16(recon, 2 * (py * shownWidth + px)) / 4.0 : recon[py * shownWidth + px];
                        for (int i = 0; i < w * h; i++)
                        {
                            double sx = Math.Clamp((i % w + 0.5) * shownWidth / w - 0.5, 0, shownWidth - 1), sy = Math.Clamp((i / w + 0.5) * shownHeight / h - 0.5, 0, shownHeight - 1);
                            int x0 = (int)sx, y0 = (int)sy, x1 = Math.Min(x0 + 1, shownWidth - 1), y1 = Math.Min(y0 + 1, shownHeight - 1);
                            double d = (1 - (sy - y0)) * ((1 - (sx - x0)) * Shown(x0, y0) + (sx - x0) * Shown(x1, y0)) + (sy - y0) * ((1 - (sx - x0)) * Shown(x0, y1) + (sx - x0) * Shown(x1, y1))
                                - (size == 2 ? BitConverter.ToUInt16(y, 2 * i) / 4.0 : y[i]);
                            error += d * d / (w * h);
                        }
                        worst = Math.Min(worst, 10 * Math.Log10(255 * 255 / Math.Max(error, 1e-6)));
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        string pixels = format.Monochrome ? "gray" : format.BitDepth > 8 ? "yuv444p10le" : format.Chroma == ChromaSampling.Yuv422 ? "yuv422p" : "yuv420p";
                        int Bytes(int f) => format.Monochrome ? Av1SuperResolutionGpu.CodedWidth(w, plan[f].Item1) * Av1SuperResolutionGpu.CodedWidth(h, plan[f].Item1) : recons[f].Length;
                        var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, Enumerable.Range(0, plan.Length).Select(Bytes).ToArray());
                        for (int f = 0; f < plan.Length; f++)
                            if (!shown[f].AsSpan().SequenceEqual(recons[f].AsSpan(0, shown[f].Length))) failures.Add($"{name}: frame {f} is another picture in ffmpeg");
                    }
                    if (worst < 20) failures.Add($"{name}: a picture is only {worst:F1} dB from its source");
                    Console.WriteLine($"[report] {acc.AcceleratorType}: frames of several sizes, {name}: {string.Join(' ', units.Select(x => x.Length))} B, {worst:F1} dB at least, {scaled} smaller frames");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Films with <see cref="VideoFileEncodeOptions.Resize"/>, with the options that touch the frames' headers: the pictures have the sizes that were asked for, ffmpeg decodes the same, and the
    /// loader hands all of them out as large as the film. What cannot go together is refused.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_Resize_LoadsAtOneSize()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 176, h = 112, frames = 7;
            var clip = Enumerable.Range(0, frames).Select(n =>
            {
                byte[] patches = Vp9AppearingPatchesFrame(w, h, n).Y;
                return Enumerable.Range(0, w * h * 3).Select(i => patches[i / 3] / 255f).ToArray();
            }).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            using var map = acc.Allocate1D<byte>(((w + 15) / 16) * ((h + 15) / 16) * frames);
            var failures = new List<string>();
            VideoFileEncodeOptions With(Func<int, int> resize) => new() { Codec = VideoCodec.Av1, Container = VideoContainer.WebM, QIndex = 80, FrameChannels = 3, Resize = resize };
            int[] some = { 0, 12, 12, 16, 0, 9, 0 };
            VideoFileEncodeOptions Vp9(VideoFileEncodeOptions o) => o with { Codec = VideoCodec.Vp9 };
            foreach (var (name, resize, options) in new (string, Func<int, int>, Func<VideoFileEncodeOptions, VideoFileEncodeOptions>)[]
            {
                ("several sizes", f => some[f], o => o),
                ("all of one smaller size, in MP4", _ => 12, o => o with { Container = VideoContainer.Mp4 }),
                ("the first ones smaller, with key frames between", f => f < 4 ? 14 : 0, o => o with { KeyFrameInterval = 3 }),
                ("with super-resolution, an intra-only and a switch frame, for a bitrate", f => f % 2 * 10, o => o with { Av1SuperResolution = 11, Av1IntraOnlyInterval = 2, Av1SwitchFrameInterval = 3, VideoBitrate = 400_000 }),
                ("three temporal layers, shown wider", f => some[f], o => o with { Av1TemporalLayers = 3, DisplaySize = (352, 112) }),
                ("VP9, several sizes", f => some[f], Vp9),
                ("VP9, all of one smaller size, in MP4", _ => 12, o => Vp9(o) with { Container = VideoContainer.Mp4 }),
                ("VP9, the first ones smaller, with key frames between, shown wider", f => f < 4 ? 14 : 0, o => Vp9(o) with { KeyFrameInterval = 3, DisplaySize = (352, 112) }),
                ("VP9, hidden frames, segments, for a bitrate", f => some[f], o => Vp9(o) with { AltRefInterval = 3, Vp9Segments = Vp9Segments.AdaptiveQuantization(), VideoBitrate = 400_000 }),
            })
            {
                try
                {
                    byte[] file = await encoder.EncodeAsync(clip, w, h, 24, 1, null, options(With(resize)));
                    var pictures = new List<byte[]>();
                    void Picture(int width, int height, byte[] planes)
                    {
                        var size = (Av1SuperResolutionGpu.CodedWidth(w, resize(pictures.Count)), Av1SuperResolutionGpu.CodedWidth(h, resize(pictures.Count)));
                        if ((width, height) != size) failures.Add($"{name}: picture {pictures.Count} is {width}x{height} instead of {size}");
                        pictures.Add(planes);
                    }
                    if (options(With(resize)).Codec == VideoCodec.Vp9)
                    {
                        using var dec = new Vp9DecoderGpu(acc);
                        await foreach (var f in dec.DecodeFileAsync(file)) Picture(f.Format.Width, f.Format.Height, f.Planes);
                    }
                    else
                    {
                        using var dec = new Av1DecoderGpu(acc);
                        await foreach (var f in dec.DecodeFileAsync(file)) Picture(f.Format.Width, f.Format.Height, f.Planes);
                    }
                    if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                    if (FfmpegOracle.IsAvailable())
                    {
                        var theirs = FfmpegOracle.DecodeVideo(file, file[4] == (byte)'f' ? ".mp4" : ".webm", "yuv420p", pictures.Select(p => p.Length).ToArray());
                        for (int f = 0; f < pictures.Count; f++)
                            if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name}: picture {f} is another one in ffmpeg");
                    }
                    var film = await loader.LoadAsync(file);
                    bool whole = Enumerable.Range(0, frames).Any(f => resize(f) == 0);   // the loader's size is that of the largest picture
                    if (whole && ((film.Width, film.Height) != (w, h) || film.Frames.Any(f => f.Length != w * h * 3))) failures.Add($"{name}: loaded as {film.Width}x{film.Height}, pictures of {string.Join(' ', film.Frames.Select(f => f.Length))} values");
                    if (!whole && film.Frames.Any(f => f.Length != film.Width * film.Height * 3)) failures.Add($"{name}: pictures of several lengths");
                    if (film.DisplaySize != (options(With(resize)).DisplaySize ?? (w, h))) failures.Add($"{name}: to be shown as {film.DisplaySize}");
                    double worst = double.MaxValue;
                    for (int f = 0; whole && f < frames; f++)
                        worst = Math.Min(worst, -10 * Math.Log10(film.Frames[f].Zip(clip[f]).Average(p => (p.First - p.Second) * (double)(p.First - p.Second))));
                    if (worst < 20) failures.Add($"{name}: a loaded picture is only {worst:F1} dB from its source");
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {file.Length} B, {(whole ? $"{worst:F1} dB at least" : $"{film.Width}x{film.Height}")}");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            foreach (var (name, wrong) in new[]
            {
                ("hidden frames", With(_ => 12) with { AltRefInterval = 3 }),
                ("a lossless film", With(_ => 12) with { QIndex = 0 }),
                ("a lossless VP9 film", Vp9(With(_ => 12)) with { QIndex = 0 }),
                ("a map of segments", Vp9(With(_ => 12)) with { Vp9Segments = new Vp9Segments { Map = map.View, Quantizer = new int?[] { 0, 9 } } }),
                ("a VP8 film", With(_ => 12) with { Codec = VideoCodec.Vp8 }),
            })
                if (await CaughtAsync<NotSupportedException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, wrong)) == null) failures.Add($"{name}: not refused");
            foreach (var (name, wrong) in new[] { ("7", With(_ => 7)), ("17", With(_ => 17)), ("less than half of the width", With(_ => 12) with { Av1SuperResolution = 12 }) })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, wrong)) == null) failures.Add($"{name}: not refused");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The loader's scaler: every weight's line adds up to one, an even picture stays even, a slope a slope, larger and smaller, and the kernel does what the weights say.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task RgbScalerGpu_ScalesAsItsWeightsSay()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var scaler = new RgbScalerGpu(acc);
            foreach (var (w, h, tw, th) in new[] { (40, 30, 80, 60), (64, 36, 48, 27), (31, 47, 7, 90), (50, 20, 50, 33), (16, 16, 16, 16) })
            {
                float Source(int x, int y, int c) => c == 0 ? 0.5f : c == 1 ? (x + 0.5f) / w : ((x * 7 + y * 13) % 32) / 31f;
                float[] rgb = Enumerable.Range(0, w * h * 3).Select(i => Source(i / 3 % w, i / 3 / w, i % 3)).ToArray();
                float[] scaled = await scaler.ScaleAsync(rgb, w, h, tw, th);
                True(scaled.Length == tw * th * 3, $"{w}x{h} to {tw}x{th}: {scaled.Length} values");
                var (across, acrossTaps) = RgbScalerGpu.Weights(w, tw);
                var (down, downTaps) = RgbScalerGpu.Weights(h, th);
                double Line(float[] weights, int taps, int at, int length, Func<int, double> value)
                    => Enumerable.Range(0, taps).Sum(k => weights[at * (taps + 1) + 1 + k] * value(Math.Clamp((int)weights[at * (taps + 1)] + k, 0, length - 1)));
                double worst = 0;
                var between = new double[tw * h * 3];
                for (int i = 0; i < between.Length; i++) between[i] = Math.Clamp(Line(across, acrossTaps, i / 3 % tw, w, x => rgb[3 * (i / 3 / tw * w + x) + i % 3]), 0, 1);
                for (int i = 0; i < scaled.Length; i++) worst = Math.Max(worst, Math.Abs(scaled[i] - Math.Clamp(Line(down, downTaps, i / 3 / tw, h, y => between[3 * (y * tw + i / 3 % tw) + i % 3]), 0, 1)));
                double slope = 0, even = 0;
                for (int i = 0; i < tw * th; i++)
                {
                    int x = i % tw;
                    even = Math.Max(even, Math.Abs(scaled[3 * i] - 0.5));
                    if (x > tw / 4 && x < 3 * tw / 4) slope = Math.Max(slope, Math.Abs(scaled[3 * i + 1] - (x + 0.5) / tw));
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h} to {tw}x{th}: {worst:E1} from the host's, even {even:E1}, slope {slope:E1}");
                True(worst < 1e-5 && even < 1e-5 && slope < 0.02, $"{w}x{h} to {tw}x{th}: {worst:E2} from the host's, even {even:E2}, slope {slope:E2}");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

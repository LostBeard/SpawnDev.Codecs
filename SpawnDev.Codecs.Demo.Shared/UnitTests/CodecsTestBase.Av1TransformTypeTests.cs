// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AV1 encoder's transform types for inter blocks, its blocks of 16x8 and 8x16 and its overlapped blocks (Plans/PLAN-Encoders-Full-Coverage.md, M10 c). The scenes are made for them. Types: in every frame each
// cell of 8x8 pixels of a still picture changes by a pattern of its own, which one of the sixteen types codes with few levels: even, rising, falling or a single line, each way. Blocks: areas
// that move each its own way, with edges in the middle of the 16x16 positions. Overlap: a texture that turns and grows. Our decoder and ffmpeg's are the judges of the reconstruction.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A smooth still picture; each 8x8 cell of frame f changes by one of sixteen patterns, by hash.</summary>
    private static int Av1PatternSample(int w, int x, int y, int f, int most)
    {
        double v = 128 + 40 * Math.Sin(x * 0.031 + 1.1 * Math.Sin(y * 0.023)) + 30 * Math.Cos(y * 0.037);
        if (f > 0)
        {
            uint hash = (uint)((x >> 3) * 73856093 ^ (y >> 3) * 19349663 ^ f * 83492791) * 2654435761u;
            hash = (hash ^ (hash >> 15)) * 2246822519u;
            hash ^= hash >> 13;
            double Along(int kind, int at, int line) => kind switch { 0 => 0.6, 1 => (at + 1) / 8.0, 2 => (8 - at) / 8.0, _ => at == line ? 1 : 0 };
            v += ((hash & 256) != 0 ? 60 : -60) * Along((int)(hash & 3), y & 7, (int)(hash >> 9 & 7)) * Along((int)(hash >> 2 & 3), x & 7, (int)(hash >> 12 & 7));
        }
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>Areas of 48x40 pixels, whose edges are in the middle of 16x16 positions both ways, each with a texture that moves its own way.</summary>
    private static int Av1AreasSample(int w, int x, int y, int f, int most)
    {
        int column = (x + 8) / 48, row = (y + 8) / 40;
        uint hash = (uint)(column * 73856093 ^ row * 19349663) * 2654435761u;
        hash ^= hash >> 15;
        double px = x + f * ((int)(hash & 15) - 7.5) * 0.5 + column * 31, py = y + f * ((int)(hash >> 4 & 15) - 7.5) * 0.5 + row * 57;
        double v = 128 + 40 * Math.Sin(px * 0.41 + 2.1 * Math.Sin(py * 0.093)) + 36 * Math.Cos(py * 0.37 + 1.9 * Math.Sin(px * 0.071)) + 14 * Math.Sin(px * 0.9 - py * 0.7);
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>With and without the choice of transform types: every type is in use.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_TransformTypes_DecodesToTheReconstruction()
        => Av1ChoiceAsync("every transform type", Av1PatternSample, (enc, on) => enc.TransformTypes = on, enc => enc.CountTransformTypesAsync(), 0.995);

    /// <summary>
    /// Key frames, and inter frames of a new scene, with and without the choice of intra blocks' transform types: from the five of the reduced set and, where the frame has them all, from seven.
    /// Every frame decodes to the encoder's reconstruction, in our decoder and in ffmpeg's; every type is in use; the key frames have fewer bytes, all in all.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraTypes_DecodesToTheReconstruction()
        => Av1IntraChoiceAsync("the choice", ("the reduced sets", "every type"), Av1PatternSample, (enc, all, on) => { enc.TransformTypes = all; enc.IntraTypes = on; }, enc => enc.CountIntraTypesAsync(),
            (all, type) => type < 4 | type == 9 | (all & type is 10 or 11));   // DCT and ADST each way, none, and one way only

    /// <summary>Bands of 8 rows here and of 8 columns there, each with stripes of its own direction and brightness: blocks of 16x8 and 8x16.</summary>
    private static int Av1BandsSample(int w, int x, int y, int scene, int most) => Av1Bands(x, y, scene, most, 3, 5);

    /// <summary>The same in bands of 4, in areas of 16x16 on the left of each 64 columns and of 8x8 on the right: blocks of 16x4, 4x16, 8x4 and 4x8.</summary>
    private static int Av1NarrowBandsSample(int w, int x, int y, int scene, int most) => Av1Bands(x, y, scene, most, 2, (x & 32) == 0 ? 4 : 3);

    /// <summary>Bands of 1 &lt;&lt; <paramref name="band2"/> rows or columns in areas of 1 &lt;&lt; <paramref name="area2"/> each way.</summary>
    private static int Av1Bands(int x, int y, int scene, int most, int band2, int area2)
    {
        bool upright = ((x >> area2) + (y >> area2) + scene & 1) != 0;
        int band = upright ? x >> band2 : y >> band2, along = upright ? y : x, across = upright ? x : y;
        uint hash = (uint)(band * 374761393 + (along >> area2) * 668265263 + scene * 91138233);
        hash = (hash ^ (hash >> 13)) * 1274126177;
        double slope = ((int)(hash >> 8 & 7) - 3.5) * 0.35, v = 70 + (hash >> 16 & 127) + 24 * Math.Sin((along + across * slope) * (0.25 + (hash >> 24 & 3) * 0.15));
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>
    /// Key frames, and inter frames of a new scene, with and without intra blocks of 16x8 and 8x16, with the tools that files have and with rectangular inter blocks, smaller transforms, more
    /// transform types and trimmed levels.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraRectangles_DecodesToTheReconstruction()
        => Av1IntraChoiceAsync("rectangles", ("the files' tools", "newer tools"), Av1BandsSample, (enc, newer, on) =>
        {
            enc.IntraRectangles = on;
            enc.RectangularBlocks = enc.SplitTransforms = enc.TransformTypes = enc.IntraTypes = enc.IntraTrim = enc.InterTrim = newer;
        }, enc => enc.CountIntraRectanglesAsync(), (_, kind) => kind switch { 5 or 6 => null, _ => true });   // (skipped ones, and those next to inter blocks: as it comes)

    /// <summary>
    /// Key frames, and inter frames of a new scene, with and without intra blocks whose luma has several transforms, with the tools that files have, and with blocks of 32x32, quantizer matrices and
    /// segments by activity.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraDepths_DecodesToTheReconstruction()
        => Av1IntraChoiceAsync("smaller transforms", ("the files' tools", "quantizers of their own"), Av1AreasSample, (enc, rich, on) =>
        {
            enc.IntraDepths = on;
            if (!rich) return;
            enc.LargeIntraBlocks = true;
            enc.Matrices = new(2, 14);
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
        }, enc => enc.CountIntraDepthsAsync(), (_, _) => true);

    /// <summary>
    /// Key frames, and inter frames of a new scene, with and without intra blocks of 16x4, 4x16, 8x4 and 4x8, with the tools that files have, and with more modes tried in full, quantizer matrices and
    /// segments by activity besides.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraStrips_DecodesToTheReconstruction()
        => Av1IntraChoiceAsync("blocks with a side of 4", ("the files' tools", "more modes, quantizers of their own"), Av1NarrowBandsSample, (enc, rich, on) =>
        {
            enc.IntraStrips = on;
            if (!rich) return;
            enc.IntraRunners = 2;
            enc.Matrices = new(2, 14);
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
        }, enc => enc.CountIntraStripsAsync(), (_, _) => true);

    /// <summary>Areas of 16x16, each a half of one texture and two quarters of others: stripes with a direction and a brightness of their own.</summary>
    private static int Av1ThreePartsSample(int w, int x, int y, int scene, int most)
    {
        uint Hash(int part)
        {
            uint hash = (uint)((x >> 4) * 374761393 + (y >> 4) * 668265263 + scene * 91138233 + part * 1431655781);
            hash = (hash ^ (hash >> 13)) * 1274126177;
            return hash ^ (hash >> 16);
        }
        uint kind = Hash(0);
        bool turned = (kind & 1) != 0, after = (kind & 2) != 0;
        int over = (turned ? x : y) & 15, along = (turned ? y : x) & 15;
        uint own = Hash(over < 8 == after ? 1 : 2 + (along >> 3));
        double angle = (own & 15) * Math.PI / 16, v = 70 + (own >> 8 & 127) + 24 * Math.Sin((x * Math.Cos(angle) + y * Math.Sin(angle)) * (0.3 + (own >> 16 & 3) * 0.15));
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>
    /// Key frames, and inter frames of a new scene, with and without three intra blocks in a 16x16 position, with the tools that files have, and with narrower blocks, more modes tried in full,
    /// quantizer matrices and segments by activity besides.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraThrees_DecodesToTheReconstruction()
        => Av1IntraChoiceAsync("three blocks", ("the files' tools", "narrower blocks, more modes, quantizers of their own"), Av1ThreePartsSample, (enc, rich, on) =>
        {
            enc.IntraThrees = on;
            if (!rich) return;
            enc.IntraStrips = true;
            enc.IntraRunners = 2;
            enc.Matrices = new(2, 14);
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
        }, enc => enc.CountIntraThreesAsync(), (_, _) => true);

    /// <summary>
    /// Key frames, and inter frames of a new scene, with and without the next-best luma modes tried in full: three with the tools that files have, eight without transforms smaller than their block and
    /// without blocks of 32x32, with quantizers of their own.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraRunners_DecodesToTheReconstruction()
        => Av1IntraChoiceAsync("more modes tried in full", ("the files' tools", "one transform size, quantizers of their own"), Av1AreasSample, (enc, rich, on) =>
        {
            enc.IntraRunners = !on ? 0 : rich ? 8 : 3;
            if (!rich) return;
            enc.IntraDepths = enc.LargeIntraBlocks = false;
            enc.Matrices = new(2, 14);
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
        }, _ => Task.FromResult(Array.Empty<int>()), (_, _) => null);

    /// <summary>Areas of 64x64: slopes, soft stripes of one direction, and those with a small busy square in every other 16x16.</summary>
    private static int Av1WideAreasSample(int w, int x, int y, int scene, int most)
    {
        uint hash = (uint)((x >> 6) * 374761393 + (y >> 6) * 668265263 + scene * 91138233);
        hash = (hash ^ (hash >> 13)) * 1274126177;
        double middle = 90 + (hash >> 16 & 63), v, angle = (hash >> 4 & 15) * Math.PI / 16, along = x * Math.Cos(angle) + y * Math.Sin(angle);
        if ((hash >> 24 & 3) == 0) v = middle + ((int)(hash >> 8 & 7) - 3.5) * 0.35 * ((x & 63) - 32) + ((int)(hash >> 11 & 7) - 3.5) * 0.35 * ((y & 63) - 32);
        else v = middle + 26 * Math.Sin(along * (0.08 + (hash >> 26 & 3) * 0.05));
        if ((hash >> 24 & 3) == 3 && ((x >> 4) + (y >> 4) & 1) != 0) v += 40 * Math.Sin(x * 1.3) * Math.Cos(y * 1.1);
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>
    /// Key frames with and without intra blocks of 32x32, with the tools that files have, and with quantizer matrices, segments by activity and superblocks with quantizers of their own besides (blocks
    /// of one quantizer only). Inter frames have none.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_LargeIntraBlocks_DecodesToTheReconstruction()
    {
        MemoryBuffer1D<int, Stride1D.Dense>? quantizers = null;
        try
        {
            await Av1IntraChoiceAsync("blocks of 32x32", ("the files' tools", "quantizers of their own"), Av1WideAreasSample, (enc, rich, on) =>
            {
                enc.LargeIntraBlocks = on;
                if (!rich) return;
                quantizers ??= enc.Device.Allocate1D(Enumerable.Range(0, 64).Select(i => i * 37 % 41 - 20).ToArray());
                enc.Matrices = new(2, 14);
                enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
                enc.Superblocks = new() { Quantizer = quantizers.View, QuantizerStep = 2 };
            }, enc => enc.CountLargeIntraAsync(), (rich, kind) => kind == 6 | (rich & kind == 3) ? null : true);   // (without levels, and smooth ones where few areas have one quantizer: as it comes)
        }
        finally { quantizers?.Dispose(); }
    }

    /// <summary>Bands of 16 on the left of each 128 columns, of 8 on the right, in areas of 32x32: a brightness and a soft texture of its own in each, so weak that a block as long as the area is worth it.</summary>
    private static int Av1LargeBandsSample(int w, int x, int y, int scene, int most)
    {
        int band2 = (x & 64) == 0 ? 4 : 3;
        bool upright = ((x >> 5) + (y >> 5) + scene & 1) != 0;
        int band = upright ? x >> band2 : y >> band2, along = upright ? y : x;
        uint hash = (uint)(band * 374761393 + (along >> 5) * 668265263 + scene * 91138233);
        hash = (hash ^ (hash >> 13)) * 1274126177;
        double v = 60 + (hash >> 16 & 127) + 3 * Math.Sin(along * (0.12 + (hash >> 24 & 3) * 0.06) + (hash >> 8 & 7));
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>
    /// Key frames with and without intra blocks of 32x16, 16x32, 32x8 and 8x32 beside those of 32x32, with the tools that files have, and with narrower blocks, more modes tried, quantizer matrices
    /// and segments by activity besides.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeIntraShapes_DecodesToTheReconstruction()
        => Av1IntraChoiceAsync("halves and strips of 32x32", ("the files' tools", "narrower blocks, more modes, quantizers of their own"), Av1LargeBandsSample, (enc, rich, on) =>
        {
            enc.LargeIntraShapes = on;
            if (!rich) return;
            enc.IntraStrips = enc.IntraThrees = true;
            enc.IntraRunners = 2;
            enc.Matrices = new(2, 14);
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
        }, enc => enc.CountLargeIntraShapesAsync(), (_, kind) => kind == 5 ? null : true);   // (without levels: as it comes)

    /// <summary>
    /// Key frames, and inter frames of a new scene, with and without a choice of intra blocks (<paramref name="set"/>), each in two sets of tools (<paramref name="tools"/>; the second argument:
    /// the second one). Every frame decodes to the encoder's reconstruction, in our decoder and in ffmpeg's; of what <paramref name="count"/> counts everything is in use that
    /// <paramref name="allowed"/> says, and nothing else (null: either); the key frames have fewer bytes, all in all.
    /// </summary>
    private async Task Av1IntraChoiceAsync(string option, (string Plain, string Rich) tools, Func<int, int, int, int, int, int> picture, Action<Av1InterFrameEncoderGpu, bool, bool> set,
        Func<Av1InterFrameEncoderGpu, Task<int[]>> count, Func<bool, int, bool?> allowed)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            var every = new long[2, 16];   // [the second set of tools, what is counted]
            int kinds = 0;
            long[] keys = new long[2];
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), wide = new(Chroma: ChromaSampling.Yuv422), grey = new(Monochrome: true);
            foreach (var (name, w, h, q, format) in new (string, int, int, int, Av1StreamFormat)[]
            {
                ("4:2:0", 208, 146, 60, default), ("4:2:0", 176, 144, 140, default), ("4:4:4, 10 bits", 144, 112, 80, deep), ("4:2:2", 144, 112, 80, wide), ("grey only", 144, 112, 80, grey),
            })
                foreach (bool all in new[] { false, true })
                {
                    string what = $"{w}x{h} q{q}, {name}, {(all ? tools.Rich : tools.Plain)}";
                    try
                    {
                        var tiles = layouts.GetTileLayout(w, h);
                        var bytes = new long[2, 2];
                        var used = new int[16];
                        foreach (bool on in new[] { false, true })
                        {
                            using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
                            set(enc, all, on);
                            enc.Format = format;
                            using var dec = new Av1DecoderGpu(acc);
                            var units = new List<byte[]>();
                            var recons = new List<byte[]>();
                            for (int f = 0; f < 3; f++)
                            {
                                // another part of the picture in every frame: little of the last one is of use
                                int scene = f;
                                var (y, u, v) = Av1ReferencePicture((a, x, line, _, most) => picture(a, x + scene * 517, line + scene * 233, scene + 1, most), w, h, f, format);
                                units.Add(f < 2 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                                recons.Add(await enc.ReadReconAsync());
                                bytes[on ? 1 : 0, f < 2 ? 0 : 1] += units[f].Length;
                                if (f < 2) keys[on ? 1 : 0] += units[f].Length;
                                if (!on) continue;
                                int[] n = await count(enc);
                                kinds = n.Length;
                                for (int t = 0; t < kinds; t++) { used[t] += n[t]; every[all ? 1 : 0, t] += n[t]; }
                            }
                            string form = $"{what}, {(on ? "with" : "without")} {option}";
                            for (int f = 0; f < units.Count; f++)
                            {
                                var decoded = await dec.DecodePacketAsync(units[f]);
                                if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{form}, frame {f}: decodes to another picture than the encoder's reconstruction");
                            }
                            if (!FfmpegOracle.IsAvailable()) continue;
                            string pixels = format.Monochrome ? "gray" : format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : format.Chroma == ChromaSampling.Yuv422 ? "yuv422p" : "yuv420p";
                            var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, format.Monochrome ? w * h : recons[0].Length);
                            if (shown.Count != units.Count) failures.Add($"{form}: ffmpeg decodes {shown.Count} of {units.Count} frames");
                            for (int f = 0; f < Math.Min(shown.Count, units.Count); f++)
                                if (!recons[f].AsSpan(0, shown[f].Length).SequenceEqual(shown[f])) failures.Add($"{form}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                        }
                        Console.WriteLine($"[report] {acc.AcceleratorType}: {what}: 2 key frames of {bytes[0, 0]} B, with {option} of {bytes[1, 0]} B; an inter frame of {bytes[0, 1]} B, with {option} of {bytes[1, 1]} B; used: {string.Join(" ", used.Take(kinds))}");
                    }
                    catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
                }
            if (keys[1] >= keys[0]) failures.Add($"the key frames have {keys[1]} B with {option}, {keys[0]} B without");
            for (int all = 0; all < 2; all++)
                for (int t = 0; t < kinds; t++)
                    if (allowed(all == 1, t) is { } use && use != every[all, t] > 0) failures.Add($"{(all == 1 ? tools.Rich : tools.Plain)}: {every[all, t]} blocks of kind {t}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>With and without blocks of 16x8 and 8x16: both are in use, also with coefficients.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_RectangularBlocks_DecodesToTheReconstruction()
        => Av1ChoiceAsync("blocks of 16x8 and 8x16", Av1AreasSample, (enc, on) => { enc.SmallBlocks = true; enc.RectangularBlocks = on; }, enc => enc.CountHalvesAsync(), 0.99);

    /// <summary>A texture that turns and grows around the picture's middle: no two blocks of it move the same way.</summary>
    private static int Av1TurningSample(int w, int x, int y, int f, int most)
    {
        double angle = f * 0.022, scale = 1 - f * 0.012, dx = x - w * 0.5, dy = y - w * 0.35;
        double px = (dx * Math.Cos(angle) - dy * Math.Sin(angle)) * scale, py = (dx * Math.Sin(angle) + dy * Math.Cos(angle)) * scale;
        double v = 126 + 42 * Math.Sin(px * 0.33 + 2.3 * Math.Sin(py * 0.081)) + 38 * Math.Cos(py * 0.29 + 2.1 * Math.Sin(px * 0.067)) + 12 * Math.Sin(px * 0.8 + py * 0.61);
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>With and without overlapped block motion: large and small blocks use it.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_OverlappedBlocks_DecodesToTheReconstruction()
        => Av1ChoiceAsync("overlapped blocks", Av1TurningSample, (enc, on) => { enc.SmallBlocks = true; enc.OverlappedBlocks = on; }, enc => enc.CountOverlapsAsync(), 0.995);

    /// <summary>With and without vectors predicted from those of earlier frames: where every block goes on moving as it did, but no two move alike.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_EarlierVectors_DecodesToTheReconstruction()
        => Av1ChoiceAsync("vectors of earlier frames", Av1TurningSample, (enc, on) => { enc.SmallBlocks = true; enc.EarlierVectors = on; },
            enc => Task.FromResult(new[] { enc.LastSyntax.EarlierVectors ? 1 : 0 }), 1);

    /// <summary>The same where frames repeat and one of them is taken back, with two references: what is kept of each frame must stay what its decoder has.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_EarlierVectors_WithRepeatedFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 208, h = 146, q = 90;
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var tiles = layouts.GetTileLayout(w, h);
            var failures = new List<string>();
            foreach (bool two in new[] { false, true })
            {
                using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
                enc.EarlierVectors = enc.WarpedMotion = true;
                enc.OlderReference = enc.CompoundPrediction = two;
                enc.OlderInterval = 3;
                using var dec = new Av1DecoderGpu(acc);
                int frame = 0, projected = 0;
                foreach (char kind in "KIIRIIURRIKII")   // key, inter, repeated, inter that is taken back and coded again
                {
                    var (y, u, v) = Av1ReferencePicture(Av1TurningSample, w, h, frame, default);
                    if (kind != 'R') frame++;
                    byte[] unit = kind == 'K' ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : kind == 'R' ? await enc.EncodeRepeatFrameAsync(w, h, q, tiles)
                        : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                    if (kind == 'U')
                    {
                        enc.UndoFrame();
                        byte[] again = await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                        if (!again.AsSpan().SequenceEqual(unit)) failures.Add($"{(two ? "two references" : "one")}: frame {frame}, taken back, is coded another way");
                        unit = again;
                    }
                    if (kind is 'I' or 'U' && enc.LastSyntax.EarlierVectors) projected++;
                    byte[] recon = await enc.ReadReconAsync();
                    var picture = await dec.DecodePacketAsync(unit);
                    if (picture == null || !picture.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"{(two ? "two references" : "one")}: frame {frame} ({kind}) decodes to another picture");
                }
                if (projected != 6) failures.Add($"{(two ? "two references" : "one")}: {projected} frames have a motion field instead of the 6 that are not behind a key frame");
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>With and without warped motion: large and small blocks use it.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_WarpedMotion_DecodesToTheReconstruction()
        => Av1ChoiceAsync("warped motion", Av1TurningSample, (enc, on) => { enc.SmallBlocks = true; enc.WarpedMotion = on; }, enc => enc.CountWarpsAsync(), 0.995);

    /// <summary>
    /// The same beside everything that depends on it: neighbours that overlap a warped block, blocks of 16x8 and 8x16, a filter for each direction, larger transforms and blocks that merge, in
    /// a picture with areas that turn no further than others.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_WarpedMotion_WithOverlapsAndHalves()
        => Av1ChoiceAsync("warped motion beside overlaps and halves", (w, x, y, f, most) => x < w / 2 ? Av1TurningSample(w, x, y, f, most) : Av1AreasSample(w, x, y, f, most), (enc, on) =>
        {
            enc.SmallBlocks = enc.RectangularBlocks = enc.OverlappedBlocks = enc.InterpolationFilters = enc.DualFilters = true;
            enc.WarpedMotion = on;
        }, async enc => (await enc.CountWarpsAsync()).Append((await enc.CountOverlapsAsync()).Sum()).ToArray(), 1);

    /// <summary>
    /// Bars that lean, of two textures, over a picture that stands still: three frames before (<see cref="Av1InterFrameEncoderGpu.OlderInterval"/>) and in the last one they cover other parts of it, with
    /// edges in every direction through the blocks. Both have noise of their own in every frame, so that the mean is of use too.
    /// </summary>
    private static int Av1CoveringSample(int w, int x, int y, int f, int most)
    {
        uint hash = (uint)(x * 73856093 ^ y * 19349663 ^ f * 83492791) * 2654435761u;
        hash = (hash ^ (hash >> 15)) * 2246822519u;
        double lean = Math.Sin(y * 0.021) * 40, at = x + lean - f * 11, bar = at - Math.Floor(at / 90) * 90;
        double v = bar < 34 ? 70 + 30 * Math.Sin(bar * 0.55 + y * 0.31) + 22 * Math.Cos(y * 0.47 - bar * 0.2)
            : 140 + 36 * Math.Sin(x * 0.59 + 2.1 * Math.Sin(y * 0.093)) + 30 * Math.Cos(y * 0.53 + 1.9 * Math.Sin(x * 0.071));
        return Math.Clamp((int)Math.Round((v + (hash >> 30) - 2) * most / 255), 0, most);
    }

    /// <summary>With and without masks between two references: edges and differences are both in use. The frames' other options are what depends on them: halves, filters, overlaps.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_MaskedCompound_DecodesToTheReconstruction()
        => Av1ChoiceAsync("masks between two references", Av1CoveringSample, (enc, on) =>
        {
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.RectangularBlocks = enc.InterpolationFilters = enc.OverlappedBlocks = true;
            enc.OlderInterval = 3;
            enc.MaskedCompound = on;
        }, enc => enc.CountMasksAsync(), 1.02);   // up to +1.2 % beside files' other tools

    /// <summary>
    /// Every tool a block may have, chosen by what it really costs instead of by differences: other references, pairs, masks, warps and overlaps are all in use, beside everything they depend on.
    /// The picture has leaning bars that cover others (masks, two references) and areas that turn (warps, overlaps).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_ToolPrices_DecodesToTheReconstruction()
        => Av1ChoiceAsync("tools by their real prices", (w, x, y, f, most) => x < w / 2 ? Av1TurningSample(w, x, y, f, most) : Av1CoveringSample(w, x, y, f, most), (enc, on) =>
        {
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.RectangularBlocks = enc.InterpolationFilters = enc.OverlappedBlocks = enc.WarpedMotion = enc.MaskedCompound = true;
            enc.OlderInterval = 3;
            enc.ToolPrices = on;
        }, async enc => { int[] n = await enc.CountAlternativesAsync(); Console.WriteLine($"[report] taken: {string.Join(" ", n)}"); return n; }, 1);

    /// <summary>Choices by transformed differences, with two references and halved blocks to choose from in both runs; the pictures are the same size give or take some.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_TransformedCosts_DecodesToTheReconstruction()
        => Av1ChoiceAsync("choices by transformed differences", Av1AreasSample, (enc, on) =>
        {
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.RectangularBlocks = true;
            enc.OlderInterval = 3;
            enc.TransformedCosts = on;
        }, enc => enc.CountHalvesAsync(), 1.03);

    /// <summary>
    /// Areas of 48x48 pixels that move by half pixels both ways. Each direction has a texture of its own: near the finest a picture can have, which only the sharp filter keeps, the same but
    /// fading from frame to frame, where the smooth filter is closest, or a gentle one, and each of the nine pairs has its areas.
    /// </summary>
    private static int Av1TwoWaySample(int w, int x, int y, int f, int most)
    {
        double px = x + f * 2.5, py = y - f * 1.5;
        double Fine(int kind) => kind == 0 ? 0 : kind == 1 ? 34 : 34 * Math.Pow(0.65, f);
        double v = 128 + 18 * Math.Sin(px * 0.31 + 0.7 * Math.Sin(py * 0.05)) + 16 * Math.Cos(py * 0.27 + 0.9 * Math.Sin(px * 0.043))
            + Fine(x / 48 % 3) * Math.Sin(px * 1.9 + 1.1 * Math.Sin(py * 0.06)) + Fine(y / 48 % 3) * Math.Cos(py * 1.8 + 1.1 * Math.Sin(px * 0.05));
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>With and without a filter for each direction: all nine pairs are in use. Bytes for the same quality, seven cases: +0.1 to -10.2 % (2026-12-24, luma 0.15 to 0.24 dB closer in each).</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_DualFilters_DecodesToTheReconstruction()
        => Av1ChoiceAsync("a filter for each direction", Av1TwoWaySample, (enc, on) => { enc.SmallBlocks = enc.InterpolationFilters = true; enc.DualFilters = on; },
            enc => enc.CountFilterPairsAsync(), 1.02);   // 2026-12-25, with files' newer tools beside it: -5.2 to -0.7 % in six cases, +1.8 % in the one of 330x190

    /// <summary>With and without luma transforms smaller than their block, where a part of a block is another than the rest: 8x8 units of larger blocks have one transform or four.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_SplitTransforms_DecodesToTheReconstruction()
        => Av1ChoiceAsync("smaller transforms", Av1AreasSample, (enc, on) => { enc.SmallBlocks = true; enc.SplitTransforms = on; }, enc => enc.CountSplitsAsync(), 1.01);   // up to +0.4 % where files' other tools leave little to find

    /// <summary>The same with everything that touches it: every transform type, blocks of 16x8 and 8x16, shapes by their real price, and levels worth their bits alone.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_SplitTransforms_WithTypesAndShapes()
        => Av1ChoiceAsync("smaller transforms beside types and shapes", Av1TurningSample, (enc, on) =>
        {
            enc.SmallBlocks = enc.RectangularBlocks = enc.TransformTypes = enc.ShapePrices = enc.InterTrim = true;
            enc.SplitTransforms = on;
        }, async enc => (await enc.CountSplitsAsync()).Append((await enc.CountTransformTypesAsync()).Skip(1).Sum()).ToArray(), 1.03);   // beside types, shapes and vectors by price they find nothing in this picture: up to +2.5 %; real films are 0.7 to 2.6 % smaller by them

    /// <summary>
    /// Areas of 16x16 pixels, each cut into parts of one size, 16x4, 4x16, 8x4, 4x8 or 4x4, and every part is a window on a texture of its own that moves by up to 2 pixels a frame each way.
    /// </summary>
    private static int Av1NarrowPartsSample(int w, int x, int y, int f, int most)
    {
        static uint Mix(uint v) { v = (v ^ (v >> 15)) * 2654435761u; return v ^ (v >> 13); }
        int kind = (int)(Mix((uint)((x >> 4) * 73856093 ^ (y >> 4) * 19349663)) % 5);
        int wide2 = kind == 0 ? 4 : kind == 2 ? 3 : 2, high2 = kind == 1 ? 4 : kind == 3 ? 3 : 2;
        uint part = Mix((uint)((x >> wide2) * 374761393 + (y >> high2) * 668265263));
        double px = x + f * ((int)(part % 5) - 2) + (part >> 8 & 63), py = y + f * ((int)(part / 5 % 5) - 2) + (part >> 14 & 63);
        double v = 128 + 42 * Math.Sin(px * 0.93 + 1.7 * Math.Sin(py * 0.31)) + 38 * Math.Cos(py * 0.87 + 1.5 * Math.Sin(px * 0.27));
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>With and without inter blocks of 4 pixels in width or height, beside what files have: every size is in use.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_NarrowBlocks_DecodesToTheReconstruction()
        => Av1ChoiceAsync("narrow blocks", Av1NarrowPartsSample, (enc, on) => { enc.SmallBlocks = true; enc.NarrowBlocks = on; }, enc => enc.CountNarrowBlocksAsync(), 1);

    /// <summary>The same beside the tools whose blocks they lie between: blocks of 16x8 and 8x16, pairs of references, blocks that overlap or turn, a filter for each direction, vectors of earlier frames.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_NarrowBlocks_BesideOtherTools()
        => Av1ChoiceAsync("narrow blocks beside other tools", (w, x, y, f, most) => (x / 64 + y / 64 & 1) == 0 ? Av1NarrowPartsSample(w, x, y, f, most) : Av1AreasSample(w, x, y, f, most), (enc, on) =>
        {
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.TransformTypes = enc.RectangularBlocks = enc.OverlappedBlocks = enc.WarpedMotion = enc.MaskedCompound = true;
            enc.InterpolationFilters = enc.DualFilters = enc.SplitTransforms = enc.EarlierVectors = enc.InterTrim = true;
            enc.OlderInterval = 3;
            enc.NarrowBlocks = on;
        }, async enc => (await enc.CountNarrowBlocksAsync()).Concat(await enc.CountOverlapsAsync()).ToArray(), 1);

    /// <summary>Areas of 16x16 pixels, each in one half and two quarters, in turn all four ways; every part is a window on a texture of its own that moves by up to 2 pixels a frame each way.</summary>
    private static int Av1InterThreesSample(int w, int x, int y, int f, int most)
    {
        static uint Mix(uint v) { v = (v ^ (v >> 15)) * 2654435761u; return v ^ (v >> 13); }
        uint area = Mix((uint)((x >> 4) * 73856093 ^ (y >> 4) * 19349663));
        bool tall = (area & 1) != 0, second = (area & 2) != 0;
        int along = tall ? x >> 3 & 1 : y >> 3 & 1, across = tall ? y >> 3 & 1 : x >> 3 & 1;
        uint part = Mix(area + 77 * (uint)(along * 2 + (along == 1 == second ? 0 : across)) + 5);
        double px = x + f * ((int)(part % 5) - 2) + (part >> 8 & 63), py = y + f * ((int)(part / 5 % 5) - 2) + (part >> 14 & 63);
        double v = 128 + 42 * Math.Sin(px * 0.93 + 1.7 * Math.Sin(py * 0.31)) + 38 * Math.Cos(py * 0.87 + 1.5 * Math.Sin(px * 0.27));
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>With and without 16x16 positions of three inter blocks: every one of the four ways is in use, and the files are smaller.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_InterThrees_DecodesToTheReconstruction()
        => Av1ChoiceAsync("three inter blocks", Av1InterThreesSample, (enc, on) => { enc.SmallBlocks = enc.RectangularBlocks = enc.ShapePrices = true; enc.InterThrees = on; },
            async enc => (await enc.CountShapesAsync()).Skip(4).ToArray(), 1.01);   // (at coarse quantizers they are worth nothing here)

    /// <summary>The same beside the tools whose blocks they lie between or that take them over: narrow blocks, large ones with their own motion, pairs, blocks that overlap or turn.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_InterThrees_BesideOtherTools()
        => Av1ChoiceAsync("three inter blocks beside other tools", (w, x, y, f, most) => ((x / 64 + y / 64) % 3) switch
        {
            0 => Av1InterThreesSample(w, x, y, f, most), 1 => Av1NarrowPartsSample(w, x, y, f, most), _ => Av1NoisyPartsSample(w, x, y, f, most),
        }, (enc, on) =>
        {
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.TransformTypes = enc.RectangularBlocks = enc.ShapePrices = enc.OverlappedBlocks = enc.WarpedMotion = enc.MaskedCompound = true;
            enc.InterpolationFilters = enc.DualFilters = enc.SplitTransforms = enc.EarlierVectors = enc.InterTrim = enc.NarrowBlocks = true;
            enc.LargeBlocks = enc.LargeTransforms = enc.LargeRectangles = enc.LargeVectors = true;
            enc.OlderInterval = 3;
            enc.InterThrees = on;
        }, async enc => (await enc.CountShapesAsync()).Skip(4).ToArray(), 1.02);

    /// <summary>
    /// Areas of 64x64 and of 32x32, each in two halves or in one half and two quarters, in turn all six ways; in each part lies a patch that moves by up to a pixel a frame each way, on an even
    /// ground, so that a block with its vector leaves nothing.
    /// </summary>
    private static int Av1LargePartsSample(int w, int x, int y, int f, int most) => Av1LargePart(x, y, f, most, undivided: false);

    /// <summary><see cref="Av1LargePartsSample"/>'s, or that of a square of 64 pixels which is one part (<paramref name="undivided"/>).</summary>
    private static int Av1LargePart(int x, int y, int f, int most, bool undivided)
    {
        static uint Mix(uint v) { v = (v ^ (v >> 15)) * 2654435761u; return v ^ (v >> 13); }
        int column = x >> 6, line = y >> 6;
        bool large = undivided || (column + line & 1) == 0;
        int size = large ? 64 : 32, half = size / 2, inX = x & (size - 1), inY = y & (size - 1);
        int kind = large ? (line * 5 + column) / 2 % 6 : (int)(Mix((uint)((x >> 5) * 73856093 ^ (y >> 5) * 19349663)) % 6);
        bool right = inX >= half, low = inY >= half;
        bool wide = undivided || kind == 0 || kind == 2 && low || kind == 3 && !low, high = undivided || kind == 1 || kind == 4 && right || kind == 5 && !right;
        int left = wide || !right ? 0 : half, top = high || !low ? 0 : half, across = wide ? size : half, down = high ? size : half;
        uint part = Mix((uint)((x - inX + left) * 374761393 + (y - inY + top) * 668265263));
        double px = inX - left - ((int)(part % 3) - 1) * (f - 2), py = inY - top - ((int)(part / 3 % 3) - 1) * (f - 2);
        static double Patch(double at, int length) => Math.Clamp((Math.Min(at, length - 1 - at) - 2) / 3, 0, 1);
        double v = 128 + Patch(px, across) * Patch(py, down) * (34 * Math.Sin(px * 0.63 + (part >> 8 & 7) + 1.3 * Math.Sin(py * 0.21)) + 30 * Math.Cos(py * 0.57 + (part >> 11 & 7)));
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>
    /// The parts of <see cref="Av1LargePartsSample"/>, a third as strong, with a little noise that is new in every frame: the squares of 16 pixels of a part find vectors that differ by an eighth of a pixel or more,
    /// although all of it moves as one. Every fourth square of 64 pixels is one part.
    /// </summary>
    private static int Av1NoisyPartsSample(int w, int x, int y, int f, int most)
    {
        uint v = (uint)(x * 73856093 ^ y * 19349663 ^ f * 83492791);
        v = (v ^ (v >> 15)) * 2654435761u;
        v = (v ^ (v >> 13)) * 3266489917u;
        int part = Av1LargePart(x, y, f, most, undivided: ((x >> 6) * 3 + (y >> 6) * 5) % 4 == 1), even = most / 2 + 1;
        return Math.Clamp(even + (int)Math.Round(0.3 * (part - even) + ((int)(v >> 28) - 7) * most / 2550.0), 0, most);
    }

    /// <summary>With and without large blocks that have the motion of one of their quarters where these are not alike, beside what files have.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeVectors_DecodesToTheReconstruction()
        => Av1ChoiceAsync("motions of their own for large blocks", Av1NoisyPartsSample, (enc, on) => { enc.LargeBlocks = enc.LargeTransforms = enc.LargeRectangles = true; enc.LargeVectors = on; }, enc => enc.CountLargeMotionsAsync(), 1);

    /// <summary>The same beside segments, narrow blocks, warps, overlaps and masks.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeVectors_BesideOtherTools()
        => Av1ChoiceAsync("motions of their own for large blocks beside other tools", Av1NoisyPartsSample, (enc, on) =>
        {
            enc.LargeBlocks = enc.LargeTransforms = enc.LargeRectangles = true;
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.TransformTypes = enc.RectangularBlocks = enc.OverlappedBlocks = enc.WarpedMotion = enc.MaskedCompound = true;
            enc.InterpolationFilters = enc.DualFilters = enc.SplitTransforms = enc.EarlierVectors = enc.InterTrim = enc.NarrowBlocks = true;
            enc.OlderInterval = 3;
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
            enc.LargeVectors = on;
        }, enc => enc.CountLargeMotionsAsync(), 1.01);

    /// <summary>
    /// Strips of 8 by 32 or 16 by 64 pixels, in every square of 64 or 32 lying or upright, each with a pattern that moves by up to a pixel a frame each way, and a little noise that is new in every
    /// frame: four long narrow blocks an area. Those of 16 by 64 lie on an even ground and are weak: a stronger pattern is worth smaller blocks.
    /// </summary>
    private static int Av1StripPartsSample(int w, int x, int y, int f, int most)
    {
        static uint Mix(uint v) { v = (v ^ (v >> 15)) * 2654435761u; return v ^ (v >> 13); }
        int column = x >> 6, line = y >> 6, size = (column + line * 3) % 4 < 2 ? 64 : 32;
        bool upright = size == 64 ? (column + line & 1) != 0 : ((x >> 5) + (y >> 5) & 1) != 0;
        int thin = size / 4, inX = x & (size - 1), inY = y & (size - 1), number = (upright ? inX : inY) / thin;
        uint part = Mix((uint)((x - inX) * 374761393 + (y - inY) * 668265263 + number * 69069 + 12345)), v = (uint)(x * 73856093 ^ y * 19349663 ^ f * 83492791);
        double px = (upright ? inX - number * thin : inX) - ((int)(part % 3) - 1) * (f - 2), py = (upright ? inY : inY - number * thin) - ((int)(part / 3 % 3) - 1) * (f - 2);
        static double Patch(double at, int length) => Math.Clamp((Math.Min(at, length - 1 - at) - 2) / 2, 0, 1);
        double strength = size == 32 ? 1 : 0.2 * Patch(px, upright ? thin : size) * Patch(py, upright ? size : thin), noise = size == 32 ? 1 : 0.4;
        double value = 128 + strength * (40 * Math.Sin(px * 0.63 + (part >> 8 & 7) + 1.3 * Math.Sin(py * 0.21)) + 36 * Math.Cos(py * 0.57 + (part >> 11 & 7)));
        v = (v ^ (v >> 15)) * 2654435761u;
        v = (v ^ (v >> 13)) * 3266489917u;
        return Math.Clamp((int)Math.Round((value + noise * ((int)(v >> 28) - 7) / 5) * most / 255), 0, most);
    }

    /// <summary>With and without inter blocks of 32x8, 8x32, 64x16 and 16x64.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeStrips_DecodesToTheReconstruction()
        => Av1ChoiceAsync("long narrow blocks", Av1StripPartsSample, (enc, on) =>
        {
            enc.LargeBlocks = enc.LargeTransforms = enc.LargeRectangles = enc.LargeVectors = enc.SmallBlocks = enc.RectangularBlocks = true;
            enc.LargeStrips = on;
        }, enc => enc.CountLargeStripsAsync(), 1);

    /// <summary>The same without the halves, beside segments, narrow blocks, warps, overlaps and masks.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeStrips_BesideOtherTools()
        => Av1ChoiceAsync("long narrow blocks beside other tools", Av1StripPartsSample, (enc, on) =>
        {
            enc.LargeBlocks = enc.LargeTransforms = enc.LargeVectors = true;
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.TransformTypes = enc.RectangularBlocks = enc.OverlappedBlocks = enc.WarpedMotion = enc.MaskedCompound = true;
            enc.InterpolationFilters = enc.DualFilters = enc.SplitTransforms = enc.EarlierVectors = enc.InterTrim = enc.NarrowBlocks = true;
            enc.OlderInterval = 3;
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
            enc.LargeStrips = on;
        }, enc => enc.CountLargeStripsAsync(), 1.01);

    /// <summary>With and without inter blocks of 32x16, 16x32, 64x32 and 32x64, beside what files have: every way to divide 32x32 and 64x64 is in use.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeRectangles_DecodesToTheReconstruction()
        => Av1ChoiceAsync("large rectangles", Av1LargePartsSample, (enc, on) => { enc.LargeBlocks = true; enc.LargeRectangles = on; }, enc => enc.CountLargePartitionsAsync(), 1.03);   // (frames of 200 bytes: 3 % are 6 of them)

    /// <summary>The same beside the tools whose blocks look at their neighbours' sizes and vectors, with segments, and with pictures of which a part does not repeat.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeRectangles_BesideOtherTools()
        => Av1ChoiceAsync("large rectangles beside other tools", (w, x, y, f, most) => (x / 96 + y / 64) % 3 != 0 ? Av1LargePartsSample(w, x, y, f, most) : Av1AreasSample(w, x, y, f, most), (enc, on) =>
        {
            enc.LargeBlocks = enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.TransformTypes = enc.RectangularBlocks = enc.OverlappedBlocks = enc.WarpedMotion = enc.MaskedCompound = true;
            enc.InterpolationFilters = enc.DualFilters = enc.SplitTransforms = enc.EarlierVectors = enc.InterTrim = enc.NarrowBlocks = true;
            enc.OlderInterval = 3;
            enc.Segments = Av1Segments.AdaptiveQuantization(0.4);
            enc.LargeRectangles = on;
        }, async enc => { int[] n = await enc.CountLargePartitionsAsync(); return n.Take(6).Zip(n.Skip(6), (small, large) => small + large).ToArray(); }, 1);

    /// <summary>With and without the picture's own movement in the frame's header: blocks take it instead of a vector.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_GlobalMotion_DecodesToTheReconstruction()
        => Av1ChoiceAsync("global motion", Av1TurningSample, (enc, on) => { enc.SmallBlocks = enc.ToolPrices = true; enc.GlobalMotion = on; }, async enc => new[] { await enc.CountGlobalBlocksAsync() }, 1);

    /// <summary>
    /// A picture that gets wider and leans over, which only a model of six numbers follows, with a disc before it that moves on its own; beside the tools whose blocks predict their vectors and
    /// samples from their neighbours'.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_GlobalMotion_BesideOtherTools()
        => Av1ChoiceAsync("global motion beside other tools", (w, x, y, f, most) =>
        {
            int dx = x - w / 4 - 4 * f, dy = y - w / 5 - 2 * f;
            double px = x * (1 - f * 0.014) + y * f * 0.017, py = y + x * f * 0.004;
            double v = dx * dx + dy * dy < w * w / 64 ? 120 + 50 * Math.Sin(dx * 0.41) * Math.Cos(dy * 0.37) : 126 + 42 * Math.Sin(px * 0.33 + 2.3 * Math.Sin(py * 0.081)) + 38 * Math.Cos(py * 0.29 + 2.1 * Math.Sin(px * 0.067));
            return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
        }, (enc, on) =>
        {
            enc.SmallBlocks = enc.OlderReference = enc.CompoundPrediction = enc.TransformTypes = enc.RectangularBlocks = enc.OverlappedBlocks = enc.WarpedMotion = enc.MaskedCompound = true;
            enc.InterpolationFilters = enc.DualFilters = enc.SplitTransforms = enc.EarlierVectors = enc.InterTrim = enc.ToolPrices = enc.NarrowBlocks = true;
            enc.OlderInterval = 3;
            enc.GlobalMotion = enc.AffineModels = on;
        }, async enc => (await enc.CountOverlapsAsync()).Append(await enc.CountGlobalBlocksAsync()).ToArray(), 1);

    /// <summary>All of the inter frames' options that files do not have yet, at once: what each finds must hold beside the others.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_EveryNewTool_DecodesToTheReconstruction()
        => Av1ChoiceAsync("every new tool", Av1AreasSample, (enc, on) =>
        {
            enc.SmallBlocks = true;
            enc.OlderReference = enc.CompoundPrediction = enc.TransformTypes = enc.RectangularBlocks = enc.OverlappedBlocks = enc.IntraTypes = enc.DualFilters = enc.SplitTransforms = enc.WarpedMotion = enc.MaskedCompound = enc.EarlierVectors = enc.IntraRectangles = on;
            if (on) enc.InterpolationFilters = true;
            enc.OlderInterval = 3;
        }, async enc => (await enc.CountHalvesAsync()).Concat(await enc.CountOverlapsAsync()).Append((await enc.CountTransformTypesAsync()).Skip(1).Sum())
            .Append((await enc.CountFilterPairsAsync()).Where((_, pair) => pair % 4 != 0).Sum()).ToArray(), 1);

    /// <summary>
    /// With and without a choice (<paramref name="set"/>), in several formats and with several sets of tools: every frame decodes to the encoder's reconstruction, in our decoder and in
    /// ffmpeg's, the inter frames of the files' tools have less than <paramref name="limit"/> of the bytes for the same quality, a frame that is taken back is coded again as it was, and
    /// everything that <paramref name="count"/> counts is in use.
    /// </summary>
    /// <remarks>
    /// The same quality: at one quantizer a better prediction gives fewer bytes or a better picture, where the coefficients are left out only the second. A decibel of luma counts as 20 % of the
    /// bytes, as in G. Bjontegaard's measure (0.05 dB for 1 %).
    /// </remarks>
    private async Task Av1ChoiceAsync(string option, Func<int, int, int, int, int, int> picture, Action<Av1InterFrameEncoderGpu, bool> set, Func<Av1InterFrameEncoderGpu, Task<int[]>> count,
        double limit)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            long[] every = System.Array.Empty<long>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Plain() => new(acc);   // fixed probabilities, one filter, no coefficient left out
            Av1InterFrameEncoderGpu Pairs() { var e = Files(); e.OlderReference = e.CompoundPrediction = true; e.OlderInterval = 3; return e; }
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), wide = new(Chroma: ChromaSampling.Yuv422), grey = new(Monochrome: true);
            foreach (var (name, w, h, q, frames, make, format) in new (string, int, int, int, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat)[]
            {
                ("files' tools", 352, 288, 60, 4, Files, default),
                ("files' tools", 330, 190, 140, 4, Files, default),
                ("two references", 208, 146, 90, 5, Pairs, default),
                ("fixed probabilities", 208, 146, 40, 3, Plain, default),
                ("4:4:4, 10 bits", 208, 146, 80, 3, Files, deep),
                ("4:2:2", 208, 146, 80, 3, Files, wide),
                ("grey only", 208, 146, 80, 3, Files, grey),
            })
            {
                string what = $"{w}x{h} q{q}, {name}";
                try
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    var bytes = new long[2];
                    var error = new double[2];
                    long[] used = System.Array.Empty<long>();
                    foreach (bool on in new[] { false, true })
                    {
                        using var enc = make();
                        set(enc, on);
                        enc.Format = format;
                        using var dec = new Av1DecoderGpu(acc);
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        for (int f = 0; f < frames; f++)
                        {
                            var (y, u, v) = Av1ReferencePicture(picture, w, h, f, format);
                            byte[] unit = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            if (on && f == 1)
                            {
                                enc.UndoFrame();
                                byte[] again = await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                                if (!again.AsSpan().SequenceEqual(unit)) failures.Add($"{what}: frame {f}, taken back, is coded another way");
                                unit = again;   // whose reconstruction is there
                            }
                            units.Add(unit);
                            recons.Add(await enc.ReadReconAsync());
                            if (f == 0) continue;
                            bytes[on ? 1 : 0] += unit.Length;
                            for (int i = 0; i < w * h; i++)
                            {
                                double d = format.BitDepth > 8 ? BitConverter.ToUInt16(y, 2 * i) - BitConverter.ToUInt16(recons[f], 2 * i) : y[i] - recons[f][i];
                                error[on ? 1 : 0] += d * d / (w * h) / (frames - 1);
                            }
                            if (!on) continue;
                            int[] n = await count(enc);
                            used = n.Select((v, t) => v + (t < used.Length ? used[t] : 0)).ToArray();
                        }
                        string form = $"{what}, {(on ? "with" : "without")} {option}";
                        for (int f = 0; f < frames; f++)
                        {
                            var decoded = await dec.DecodePacketAsync(units[f]);
                            if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{form}, frame {f}: decodes to another picture than the encoder's reconstruction");
                        }
                        if (!FfmpegOracle.IsAvailable()) continue;
                        string pixels = format.Monochrome ? "gray" : format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : format.Chroma == ChromaSampling.Yuv422 ? "yuv422p" : "yuv420p";
                        var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, format.Monochrome ? w * h : recons[0].Length);
                        if (shown.Count != frames) failures.Add($"{form}: ffmpeg decodes {shown.Count} of {frames} frames");
                        for (int f = 0; f < Math.Min(shown.Count, frames); f++)
                            if (!recons[f].AsSpan(0, shown[f].Length).SequenceEqual(shown[f])) failures.Add($"{form}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                    double better = 10 * Math.Log10(Math.Max(error[0], 1e-6) / Math.Max(error[1], 1e-6)), share = bytes[1] / (double)bytes[0] * Math.Pow(1.2, -better);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {what}: {frames - 1} inter frames of {bytes[0]} B, with {option} of {bytes[1]} B; luma {better:+0.000;-0.000} dB; {100 * (share - 1):+0.0;-0.0} % for the same quality; blocks: {string.Join(" ", used)}");
                    if (name == "files' tools" && share >= limit) failures.Add($"{what}: {bytes[1]} B with {option} and luma {better:+0.000;-0.000} dB, {bytes[0]} B without: {100 * (share - 1):+0.0;-0.0} %");
                    every = used.Select((v, t) => v + (t < every.Length ? every[t] : 0)).ToArray();
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            if (every.Length == 0) failures.Add("nothing was counted");
            for (int t = 0; t < every.Length; t++)
                if (every[t] == 0) failures.Add($"{option}: no block of kind {t}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

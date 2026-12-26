// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What an AV1 frame header can say besides the picture's quantizer, as options of the encoder: every frame must decode to the encoder's reconstruction, in our decoder and in ffmpeg's.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;
using Av1DecodedType = SpawnDev.Codecs.Video.Av1.Decoder.Av1FrameType;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>The loop filter with a sharpness and with deltas by reference and mode: other pictures than without, the same in every decoder.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FilterSettings_DecodeToTheReconstruction()
        => Av1ChoiceAsync("a sharpness of 3 and deltas", Av1AreasSample,
            (enc, on) => enc.Filter = on ? new() { Sharpness = 3, ReferenceDeltas = new[] { 10, -6, 0, 0, -12, 0, 5, -8 }, ModeDeltas = new[] { -10, 8 } } : null,
            enc => Task.FromResult(new[] { enc.LastFilterLevels.IsOff ? 0 : 1 }), 1.3);

    /// <summary>The deltas every AV1 decoder begins with (libaom's), which the header then need not say; and a sharpness alone.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FilterDefaultDeltas_DecodeToTheReconstruction()
        => Av1ChoiceAsync("libaom's deltas", Av1NoisySample, (enc, on) => enc.Filter = on ? new() { ReferenceDeltas = new[] { 1, 0, 0, 0, -1, 0, -1, -1 } } : new() { Sharpness = 7 },
            enc => Task.FromResult(new[] { enc.LastFilterLevels.IsOff ? 0 : 1 }), 1.3);

    /// <summary>Four levels that differ, and one direction or one chroma plane that is not filtered at all.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FourFilterLevels_DecodeToTheReconstruction()
    {
        var levels = new Av1FilterLevels[] { new(12, 30, 5, 40), new(0, 24, 9, 0), new(63, 0, 0, 14), new(33, 7, 63, 1) };
        int frame = 0;   // counted when one is done: a frame that is taken back has the same levels when it is coded again
        return Av1ChoiceAsync("levels of their own", Av1AreasSample, (enc, on) => enc.LoopFilterLevels = on ? _ => levels[frame % levels.Length] : null, enc =>
        {
            frame++;
            return Task.FromResult(new[] { 1 });
        }, 2);
    }

    /// <summary>Levels chosen for each direction and each chroma plane: never farther from the source than one level for luma and one for chroma.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FilterLevelRounds_CloserToTheSource()
        => Av1ChoiceAsync("filter levels by direction and plane", Av1TurningSample, (enc, on) => enc.FilterLevelRounds = on ? 2 : 0,
            enc => Task.FromResult(new[] { enc.LastFilterLevels.Vertical != enc.LastFilterLevels.Horizontal ? 1 : 0, enc.LastFilterLevels.U != enc.LastFilterLevels.V ? 1 : 0 }), 1.02);   // (levels closer to this frame's source are not always the next one's best: -2.5 to +0.9 %)

    /// <summary>A quantizer of its own for luma DC, for U and for V (which the sequence header announces): the levels, their prices and the header all have the same steps.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_QuantizerDeltas_DecodeToTheReconstruction()
        => Av1ChoiceAsync("a quantizer for each plane", Av1AreasSample, (enc, on) => enc.QuantizerDeltas = on ? new(-12, -30, -24, 20, 28) : default,
            enc => Task.FromResult(new[] { enc.QuantizerDeltas.Separate ? 1 : 0 }), 1.6);

    /// <summary>
    /// Quantizer matrices, from the steepest (level 0) to a flat one: levels are chosen by the steps the decoder has, in every size and type of transform, with V's level apart from U's.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_QuantizerMatrices_DecodeToTheReconstruction()
    {
        foreach (var matrices in new Av1QuantizerMatrices[] { new(0, 0), new(2, 14) })
            await Av1ChoiceAsync($"quantizer matrices {matrices.Least} to {matrices.Most}", Av1AreasSample, (enc, on) =>
            {
                enc.Matrices = on ? matrices : null;
                enc.QuantizerDeltas = on && matrices.Most > 0 ? new(0, -20, -20, 40, 40) : default;
            }, enc => Task.FromResult(new[] { enc.Matrices != null ? 1 : 0 }), 2);
    }

    /// <summary>
    /// Segments, in turn from frame to frame: quantizers by a map with single positions and large areas (skipped blocks have the segment a decoder predicts); with loop filter levels too (every block
    /// says its segment, before the skip flag); all eight in use with filter levels (skipped blocks are filtered as the segment next to them); by activity, where larger blocks have one of their own, also with filter levels.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_Segments_DecodeToTheReconstruction()
    {
        MemoryBuffer1D<byte, Stride1D.Dense>? few = null, all = null;
        Av1Segments[] kinds = System.Array.Empty<Av1Segments>();
        int turn = 0;
        try
        {
            await Av1ChoiceAsync("segments", Av1AreasSample, (enc, on) =>
            {
                if (few == null)
                {
                    // for every size of picture: the harness's have 13 to 22 positions a row
                    few = enc.Device.Allocate1D(Enumerable.Range(0, 1024).Select(i => (byte)(i % 7 == 3 ? 4 : i / 45 % 3)).ToArray());
                    all = enc.Device.Allocate1D(Enumerable.Range(0, 1024).Select(i => (byte)(i / 3 % 8)).ToArray());
                    kinds = new Av1Segments[]
                    {
                        new() { Quantizer = new[] { 0, -30, 25, 0, -255 }, Map = few.View },
                        new() { Quantizer = new[] { 10, 0, -10 }, FilterLevel = new[] { 0, -63, 12 }, ChromaFilterLevel = new[] { 3, 0, -9, 0, 20 }, Map = few.View },
                        new() { Quantizer = new[] { 0, 5, -5, 40, 0, -40, 255, 1 }, FilterLevel = new[] { 0, 0, 20, -20, 6, 0, -63, 63 }, Map = all!.View },
                        Av1Segments.AdaptiveQuantization(0.4),
                        new() { Quantizer = new[] { -40, -30, -20, -10, 0, 10, 20, 30 }, FilterLevel = new[] { 9, 8, 7, 0, 0, -7, -8, -9 } },
                    };
                }
                enc.Segments = on ? kinds[turn % kinds.Length] : null;
            }, async enc =>
            {
                int[] mi = await enc.ReadModeInfoAsync();
                int coded = 0, skipped = 0;
                for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
                    if (mi[m + Av1Mi.Segment] != 0 && mi[m + Av1Mi.Skip] == 0) coded++; else if (mi[m + Av1Mi.Segment] != 0) skipped++;
                bool has = enc.LastSegments != null;
                enc.Segments = kinds[++turn % kinds.Length];
                return new[] { has ? 1 : 0, coded, skipped };
            }, double.PositiveInfinity);   // (quantizers scattered over the picture without a reason: what they cost says nothing)
        }
        finally { few?.Dispose(); all?.Dispose(); }
    }

    /// <summary>
    /// The map of segments coded against the last frame's: the same map again, a few positions of it changed, all of them, a frame without segments between, and as busy as the picture is. Every
    /// frame decodes to the encoder's reconstruction here and in ffmpeg, which is the one of maps coded alone wherever skipped blocks have nothing of their segment; the inter frames take
    /// fewer bytes; a frame that is taken back is coded again as it was; frames that go on from no other, or from one without segments, say their map alone.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_SegmentMapAgainstTheLast_DecodesToTheReconstruction()
    {
        const int w = 208, h = 146, positions = 13 * 10;
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };
            var tiles = layouts.GetTileLayout(w, h);
            // three maps: areas; the same but for five positions; every position in another segment than in the first
            byte Of(int map, int i) => (byte)(map == 2 ? (i / 45 % 3 + 1 + i % 2) % 3 : map == 1 & i % 29 == 7 ? (i / 45 + 1) % 3 : i / 45 % 3);
            using var maps = acc.Allocate1D(Enumerable.Range(0, 3 * positions).Select(i => Of(i / positions, i % positions)).ToArray());
            int[] plan = { 0, 0, 1, 1, -1, 1, 2, 2, 0 };   // the map of each frame, -1: no segments
            Av1Segments quantizers = new() { Quantizer = new[] { 0, -30, 25 }, Map = maps.View }, filters = new() { Quantizer = new[] { 10, 0, -10 }, FilterLevel = new[] { 0, -20, 12 }, Map = maps.View },
                eight = new() { Quantizer = new[] { 0, 5, -5, 40, 0, -40, 25, 1 }, FilterLevel = new[] { 0, 0, 20, -20, 6, 0, -63, 63 } };
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Pairs() { var e = Files(); e.OlderReference = e.CompoundPrediction = true; e.OlderInterval = 2; return e; }
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), grey = new(Monochrome: true);
            var failures = new List<string>();
            var ways = new int[3];
            foreach (var (name, q, make, format, segments, compared, same) in new (string, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat, Av1Segments, bool, bool)[]
            {
                ("quantizers", 60, Files, default, quantizers, true, true),
                ("quantizers and filter levels, many skipped blocks", 150, Files, default, filters, true, true),
                ("two references", 90, Pairs, default, quantizers, true, true),
                ("4:4:4, 10 bits", 80, Files, deep, filters, true, true),
                ("grey only, by activity", 80, Files, grey, Av1Segments.AdaptiveQuantization(0.4), true, true),
                ("all eight by activity, with filter levels", 120, Files, default, eight, true, false),
                ("no frame needs another's end", 60, () => { var e = Files(); e.FrameParallel = true; return e; }, default, quantizers, false, true),
                ("fixed probabilities", 60, () => new(acc), default, quantizers, false, true),
            })
            {
                try
                {
                    async Task<(List<byte[]> Units, List<byte[]> Recons, List<Av1SegmentMap> Ways)> EncodeAsync(bool against)
                    {
                        using var enc = make();
                        (enc.Format, enc.MapsAgainstLast) = (format, against);
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        var codings = new List<Av1SegmentMap>();
                        for (int f = 0; f < plan.Length; f++)
                        {
                            var (y, u, v) = Av1ReferencePicture(Av1NoisySample, w, h, f, format);
                            enc.Segments = plan[f] < 0 ? null : segments;
                            enc.SegmentMapStart = Math.Max(0, plan[f]) * positions;
                            byte[] unit = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            if (f is 1 or 3)
                            {
                                enc.UndoFrame();
                                if (!(await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).AsSpan().SequenceEqual(unit)) failures.Add($"{name}: frame {f}, taken back, is coded another way");
                            }
                            units.Add(unit);
                            recons.Add(await enc.ReadReconAsync());
                            codings.Add(enc.LastSegmentMap);
                        }
                        return (units, recons, codings);
                    }
                    var alone = await EncodeAsync(false);
                    var (units, recons, codings) = await EncodeAsync(true);
                    for (int f = 0; f < plan.Length; f++) if (plan[f] >= 0 & f > 0) ways[(int)codings[f]]++;
                    if (alone.Ways.Concat(compared ? new[] { codings[0], codings[4], codings[5] } : codings).Any(c => c != Av1SegmentMap.Alone)) failures.Add($"{name}: a map is coded against one that no decoder has: {string.Join(' ', codings)}");
                    long before = alone.Units.Skip(1).Sum(x => (long)x.Length), after = units.Skip(1).Sum(x => (long)x.Length);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {plan.Length - 1} inter frames with maps coded alone {before} B, against the last {after} B: {string.Join(' ', codings)}");
                    if (compared ? after >= before : after != before) failures.Add($"{name}: {after} B, {before} B with maps coded alone");
                    using var dec = new Av1DecoderGpu(acc);
                    for (int f = 0; f < plan.Length; f++)
                    {
                        if (same && !recons[f].AsSpan().SequenceEqual(alone.Recons[f])) failures.Add($"{name}, frame {f}: another picture than with maps coded alone");
                        var decoded = await dec.DecodePacketAsync(units[f]);
                        if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, frame {f}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (!FfmpegOracle.IsAvailable()) continue;
                    var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", format.Monochrome ? "gray" : format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : "yuv420p",
                        format.Monochrome ? w * h : recons[0].Length);
                    if (shown.Count != plan.Length) failures.Add($"{name}: ffmpeg decodes {shown.Count} of {plan.Length} frames");
                    for (int f = 0; f < Math.Min(shown.Count, plan.Length); f++)
                        if (!recons[f].AsSpan(0, shown[f].Length).SequenceEqual(shown[f])) failures.Add($"{name}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            for (int way = 0; way < 3; way++) if (ways[way] == 0) failures.Add($"no map is coded {(Av1SegmentMap)way}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Segments that give their blocks what they predict from (the last frame, an older one, nothing outside the picture) or stand still, in turn from frame to frame, by a map with single positions and
    /// with large areas, also with quantizers and filter levels, and by activity: every block does as its segment says, and the frames decode to the encoder's reconstruction.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_SegmentsWithReferences_DecodeToTheReconstruction()
    {
        MemoryBuffer1D<byte, Stride1D.Dense>? single = null, areas = null;
        Av1Segments[] kinds = System.Array.Empty<Av1Segments>();
        int turn = 0;
        try
        {
            const Av1SegmentReference last = Av1SegmentReference.Last, golden = Av1SegmentReference.Golden, intra = Av1SegmentReference.Intra, altRef = Av1SegmentReference.AltRef;
            await Av1ChoiceAsync("references by segment", Av1AreasSample, (enc, on) =>
            {
                if (single == null)
                {
                    single = enc.Device.Allocate1D(Enumerable.Range(0, 1024).Select(i => (byte)(i % 7)).ToArray());
                    areas = enc.Device.Allocate1D(Enumerable.Range(0, 1024).Select(i => (byte)(i / 30 % 6)).ToArray());
                    kinds = new Av1Segments[]
                    {
                        new() { Reference = new Av1SegmentReference?[] { null, last, golden, altRef, intra, null, golden }, Still = new[] { false, false, false, false, false, true, true }, Map = single.View },
                        new() { Quantizer = new[] { 0, -30, 20, 5 }, FilterLevel = new[] { 0, 5, 0, 0, 0, -63 }, Reference = new Av1SegmentReference?[] { null, golden, intra, last }, Still = new[] { false, false, false, false, false, true }, Map = areas!.View },
                        new() { Still = new[] { false, true }, Map = areas.View },
                        new() { Quantizer = new[] { -20, -10, 0, 0, 10 }, Reference = new Av1SegmentReference?[] { null, null, golden, intra }, Still = new[] { false, true } },
                    };
                }
                enc.Segments = on ? kinds[turn % kinds.Length] : null;
            }, async enc =>
            {
                var segments = enc.Segments!;
                int[] mi = await enc.ReadModeInfoAsync();
                int older = 0, given = 0, inside = 0, still = 0;
                for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
                {
                    int s = mi[m + Av1Mi.Segment], reference = mi[m + Av1Mi.RefFrame];
                    var wanted = s < segments.Reference.Length ? segments.Reference[s] : null;
                    bool stands = s < segments.Still.Length && segments.Still[s];
                    if (wanted == null & !stands) continue;
                    // (a frame without another older reference, or without one ahead, has the last frame for it)
                    bool right = wanted == null ? reference == 1 : reference == (int)wanted || (wanted is golden or altRef && reference == 1);
                    if (!right || mi[m + Av1Mi.RefFrame1] > 0) throw new Exception($"cell {m / Av1Mi.Stride} of segment {s} predicts from {reference} and {mi[m + Av1Mi.RefFrame1]}, not from {wanted?.ToString() ?? "Last"}");
                    if (stands && (mi[m + Av1Mi.Mv0] != 0 || mi[m + Av1Mi.Skip] == 0)) throw new Exception($"cell {m / Av1Mi.Stride} of segment {s} does not stand still");
                    if (stands) still++; else if (wanted == intra) inside++; else if (reference != 1) older++; else given++;
                }
                enc.Segments = kinds[++turn % kinds.Length];
                return new[] { older, given, inside, still };
            }, double.PositiveInfinity);   // (references without a reason: what they cost says nothing)
        }
        finally { single?.Dispose(); areas?.Dispose(); }
    }

    /// <summary>
    /// Superblocks with values of their own, in turn from frame to frame: quantizers from the finest to the coarsest; filter levels too, one a superblock and four; filter levels that follow the
    /// quantizer, with segments besides. Skipped superblocks keep those of the one before them.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_Superblocks_DecodeToTheReconstruction()
    {
        MemoryBuffer1D<int, Stride1D.Dense>? quantizers = null, levels = null;
        MemoryBuffer1D<byte, Stride1D.Dense>? map = null;
        (Av1SuperblockOptions Superblocks, Av1Segments? Segments)[] kinds = System.Array.Empty<(Av1SuperblockOptions, Av1Segments?)>();
        int turn = 0;
        try
        {
            await Av1ChoiceAsync("superblocks", Av1AreasSample, (enc, on) =>
            {
                if (quantizers == null)
                {
                    // for every size of picture: the harness's have 12 to 30 superblocks
                    quantizers = enc.Device.Allocate1D(new[] { -20, 0, 35, -300, 3, 300, -7, 60, -60, 0, 0, 90, -90, 1, 17, -33 }.Concat(Enumerable.Range(0, 48).Select(i => i * 37 % 121 - 60)).ToArray());
                    levels = enc.Device.Allocate1D(Enumerable.Range(0, 256).Select(i => i * 29 % 150 - 75).ToArray());
                    map = enc.Device.Allocate1D(Enumerable.Range(0, 1024).Select(i => (byte)(i / 5 % 3)).ToArray());
                    kinds = new (Av1SuperblockOptions, Av1Segments?)[]
                    {
                        (new() { Quantizer = quantizers.View }, null),
                        (new() { Quantizer = quantizers.View, FilterLevel = levels.View, QuantizerStep = 1, FilterStep = 1 }, null),
                        (new() { FilterLevel = levels.View, FilterLevelsApart = true, QuantizerStep = 8, FilterStep = 4 }, null),
                        (new() { Quantizer = quantizers.View, FilterFollowsQuantizer = true, QuantizerStep = 2 },
                            new() { Quantizer = new[] { 0, -30, 25 }, FilterLevel = new[] { 0, 9 }, Map = map.View }),
                    };
                }
                (enc.Superblocks, enc.Segments) = on ? kinds[turn % kinds.Length] : (null, null);
            }, async enc =>
            {
                int[] mi = await enc.ReadModeInfoAsync();
                int own = 0, skipped = 0;
                for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
                    if (mi[m + Av1Mi.Skip] != 0) skipped++; else if (mi[m + Av1Mi.QIndex] != mi[Av1Mi.QIndex] | mi[m + Av1Mi.DeltaLf] != mi[Av1Mi.DeltaLf]) own++;
                bool has = enc.LastSuperblocks.QuantizerStep != 0;
                turn++;
                (enc.Superblocks, enc.Segments) = kinds[turn % kinds.Length];
                return new[] { has ? 1 : 0, own, skipped };
            }, double.PositiveInfinity);   // (quantizers scattered over the picture without a reason: what they cost says nothing)
        }
        finally { quantizers?.Dispose(); levels?.Dispose(); map?.Dispose(); }
    }

    /// <summary>
    /// An intra-only frame and a switch frame in the middle of a stream, each taken back and coded again, in several formats and with several sets of tools, also with resilient frames and without
    /// kept probabilities. Here and in ffmpeg: every frame decodes to the encoder's reconstruction; after the frames before the intra-only one were lost, those from it on are as before; and from
    /// the switch frame on the stream can be another encoding of the same pictures.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_IntraOnlyAndSwitchFrames_DecodeToTheReconstruction()
    {
        const int frames = 9, intraAt = 3, switchAt = 6;
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Pairs() { var e = Files(); e.OlderReference = e.CompoundPrediction = true; e.OlderInterval = 2; return e; }
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), grey = new(Monochrome: true);
            foreach (var (name, q, make, format, resilient, parallel) in new (string, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat, bool, bool)[]
            {
                ("files' tools", 100, Files, default, false, false),
                ("two references, resilient", 90, Pairs, default, true, false),
                ("two references, no frame needs another's end", 90, Pairs, default, false, true),
                ("one reference, fixed probabilities", 60, () => new(acc), default, false, false),
                ("4:4:4, 10 bits, resilient, no frame needs another's end", 80, Files, deep, true, true),
                ("grey only", 80, Files, grey, false, false),
            })
            {
                try
                {
                    const int w = 208, h = 146;
                    var tiles = layouts.GetTileLayout(w, h);
                    async Task<(List<byte[]> Units, List<byte[]> Recons)> EncodeAsync(int at)
                    {
                        using var enc = make();
                        (enc.Format, enc.ErrorResilient, enc.FrameParallel, enc.RenderSize) = (format, resilient, parallel, (300, 200));
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        for (int f = 0; f < frames; f++)
                        {
                            var (y, u, v) = Av1ReferencePicture(Av1AreasSample, w, h, f, format);
                            enc.SwitchFrame = f == switchAt;
                            Task<byte[]> FrameAsync() => f == 0 ? enc.EncodeKeyFrameAsync(y, u, v, w, h, at, tiles)
                                : f == intraAt ? enc.EncodeIntraOnlyFrameAsync(y, u, v, w, h, at, tiles) : enc.EncodeFrameAsync(y, u, v, w, h, at, tiles);
                            byte[] unit = await FrameAsync();
                            if (f is intraAt or switchAt or switchAt + 1)
                            {
                                enc.UndoFrame();
                                if (!(await FrameAsync()).AsSpan().SequenceEqual(unit)) failures.Add($"{name}: frame {f}, taken back, is coded another way");
                            }
                            units.Add(unit);
                            recons.Add(await enc.ReadReconAsync());
                        }
                        return (units, recons);
                    }
                    var (units, recons) = await EncodeAsync(q);
                    var (others, otherRecons) = await EncodeAsync(q + 40);
                    var parser = new SpawnDev.Codecs.Video.Av1.Decoder.Av1ObuParser();
                    for (int f = 0; f < frames; f++)
                        foreach (var frame in parser.ParseTemporalUnit(units[f]))
                        {
                            var head = frame.Header;
                            var kind = f == 0 ? Av1DecodedType.Key : f == intraAt ? Av1DecodedType.IntraOnly : f == switchAt ? Av1DecodedType.Switch : Av1DecodedType.Inter;
                            if (head.FrameType != kind) failures.Add($"{name}: frame {f} is one of type {head.FrameType}");
                            if ((head.RenderWidth, head.RenderHeight) != (300, 200)) failures.Add($"{name}: frame {f} is to be shown at {head.RenderWidth}x{head.RenderHeight}");
                            bool independent = head.ErrorResilientMode;
                            if (independent != (f == 0 || f == switchAt || resilient || name.Contains("fixed"))) failures.Add($"{name}: frame {f} {(independent ? "is" : "is not")} resilient");
                            if (parallel && !head.DisableFrameEndUpdateCdf) failures.Add($"{name}: frame {f} keeps its probabilities");
                            Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, head);
                        }

                    async Task ShowsAsync(string what, IReadOnlyList<byte[]> packets, Action<int, byte[], string> check)
                    {
                        using var dec = new Av1DecoderGpu(acc);
                        for (int f = 0; f < packets.Count; f++)
                        {
                            var picture = await dec.DecodePacketAsync(packets[f]);
                            if (picture == null) failures.Add($"{name}, {what}: no picture {f}");
                            else check(f, picture.Planes, "");
                        }
                        if (!FfmpegOracle.IsAvailable()) return;
                        var shown = FfmpegOracle.DecodeVideo(packets.SelectMany(x => x).ToArray(), ".obu", format.Monochrome ? "gray" : format.BitDepth > 8 ? "yuv444p10le" : "yuv420p", format.Monochrome ? w * h : recons[0].Length);
                        if (shown.Count != packets.Count) failures.Add($"{name}, {what}: ffmpeg decodes {shown.Count} of {packets.Count} frames");
                        for (int f = 0; f < Math.Min(shown.Count, packets.Count); f++) check(f, shown[f], " in ffmpeg");
                    }
                    void Same(string what, byte[] want, byte[] picture, int f, string where)
                    {
                        if (!want.AsSpan(0, Math.Min(want.Length, picture.Length)).SequenceEqual(picture)) failures.Add($"{name}, {what}: frame {f} is another picture than the encoder's reconstruction{where}");
                    }
                    await ShowsAsync("whole", units, (f, picture, where) => Same("whole", recons[f], picture, f, where));
                    // the key frame, then nothing until the intra-only one
                    await ShowsAsync("two frames lost", units.Take(1).Concat(units.Skip(intraAt)).ToList(), (f, picture, where) => Same("two frames lost", recons[f == 0 ? 0 : f + intraAt - 1], picture, f, where));
                    // a coarser encoding from the switch frame on: not its own pictures, as the references are the finer ones, but close to them
                    double worst = double.MaxValue;
                    await ShowsAsync("switched", units.Take(switchAt).Concat(others.Skip(switchAt)).ToList(), (f, picture, where) =>
                    {
                        if (f < switchAt) { Same("switched", recons[f], picture, f, where); return; }
                        double error = 0;
                        for (int i = 0; i < w * h; i++)
                        {
                            double d = format.BitDepth > 8 ? (BitConverter.ToUInt16(picture, 2 * i) - BitConverter.ToUInt16(otherRecons[f], 2 * i)) / 4.0 : picture[i] - otherRecons[f][i];
                            error += d * d / (w * h);
                        }
                        double psnr = 10 * Math.Log10(255 * 255 / Math.Max(error, 1e-6));
                        worst = Math.Min(worst, psnr);
                        if (psnr < 25) failures.Add($"{name}, switched: frame {f} is {psnr:F1} dB from the other encoding's{where}");
                    });
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {string.Join(' ', units.Select(x => x.Length))} B, coarser {string.Join(' ', others.Select(x => x.Length))} B; switched, {worst:F1} dB from the coarser one's pictures");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Temporal layers: the whole stream decodes to the encoder's reconstruction, here and in ffmpeg, and each lower operating point, by the decoder's choice or with the other packets left out, to
    /// the pictures of its layers. A switch frame starts the pattern anew.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_TemporalLayers_EachDecodesWithoutThoseAbove()
    {
        const int frames = 11, switchAt = 6;
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Pairs() { var e = Files(); e.OlderReference = e.CompoundPrediction = true; return e; }
            foreach (var (name, layers, make) in new (string, int, Func<Av1InterFrameEncoderGpu>)[]
            {
                ("two layers", 2, Files), ("three layers, two references", 3, Pairs), ("four layers, fixed probabilities", 4, () => new(acc)),
            })
            {
                try
                {
                    const int w = 208, h = 146, q = 100;
                    var tiles = layouts.GetTileLayout(w, h);
                    using var enc = make();
                    enc.Format = new(TemporalLayers: layers);
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    var of = new List<int>();
                    for (int f = 0; f < frames; f++)
                    {
                        var (y, u, v) = Av1ReferencePicture(Av1AreasSample, w, h, f, enc.Format);
                        enc.SwitchFrame = f == switchAt;
                        enc.TemporalLayer = Av1FramesAhead.TemporalLayer(f < switchAt ? f : f - switchAt, layers);
                        of.Add(enc.TemporalLayer);
                        byte[] unit = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                        if (f is > 0 and < 5)
                        {
                            enc.UndoFrame();
                            if (!(await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).AsSpan().SequenceEqual(unit)) failures.Add($"{name}: frame {f}, taken back, is coded another way");
                        }
                        units.Add(unit);
                        recons.Add(await enc.ReadReconAsync());
                    }
                    for (int point = 0; point < layers; point++)
                    {
                        var wanted = Enumerable.Range(0, frames).Where(f => of[f] < layers - point).ToArray();
                        using (var dec = new Av1DecoderGpu(acc) { OperatingPoint = point })
                            for (int f = 0; f < frames; f++)
                            {
                                var picture = await dec.DecodePacketAsync(units[f]);
                                if (picture != null != wanted.Contains(f)) failures.Add($"{name}, operating point {point}: {(picture == null ? "no" : "a")} picture for frame {f} of layer {of[f]}");
                                else if (picture != null && !picture.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, operating point {point}: frame {f} is another picture than the encoder's reconstruction");
                            }
                        if (!FfmpegOracle.IsAvailable()) continue;
                        var shown = FfmpegOracle.DecodeVideo(wanted.SelectMany(f => units[f]).ToArray(), ".obu", "yuv420p", recons[0].Length);
                        if (shown.Count != wanted.Length) failures.Add($"{name}, {layers - point} layers alone: ffmpeg decodes {shown.Count} of {wanted.Length} frames");
                        for (int i = 0; i < Math.Min(shown.Count, wanted.Length); i++)
                            if (!shown[i].AsSpan().SequenceEqual(recons[wanted[i]])) failures.Add($"{name}, {layers - point} layers alone, frame {wanted[i]}: ffmpeg differs from the encoder's reconstruction");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {string.Join(' ', units.Select((x, f) => $"{x.Length} ({of[f]})"))} B");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A region of interest: with a map its part of the picture is closer to the source than without, the rest farther from it.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_SegmentMap_MakesItsRegionBetter()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 208, h = 144, q = 90, frames = 3;
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };
            var tiles = layouts.GetTileLayout(w, h);
            using var map = acc.Allocate1D(Enumerable.Range(0, 13 * 9).Select(i => (byte)(i % 13 < 6 ? 1 : 0)).ToArray());   // the left 96 pixels
            var found = new List<(int Bytes, double Region, double Elsewhere)>();
            foreach (var segments in new Av1Segments?[] { null, new() { Quantizer = new[] { 30, -50 }, Map = map.View } })
            {
                using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
                enc.Segments = segments;
                int bytes = 0;
                double region = 0, rest = 0;
                for (int f = 0; f < frames; f++)
                {
                    var (y, u, v) = Av1ReferencePicture(Av1NoisySample, w, h, f, default);
                    bytes += (f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).Length;
                    byte[] shown = await enc.ReadReconAsync();
                    for (int i = 0; i < w * h; i++)
                    {
                        double d = shown[i] - y[i];
                        if (i % w < 96) region += d * d / (96 * h * frames); else rest += d * d / ((w - 96) * h * frames);
                    }
                }
                found.Add((bytes, region, rest));
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: without and with a finer left part: {string.Join("; ", found.Select(x => $"{x.Bytes} B, mean squared error there {x.Region:F2}, elsewhere {x.Elsewhere:F2}"))}");
            True(found[1].Region < 0.7 * found[0].Region, "the region is not better");
            True(found[1].Elsewhere > found[0].Elsewhere, "the rest has not paid for it");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A finer chroma quantizer gives better chroma for more bytes, a coarser one the contrary, and luma stays as it is.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_ChromaQuantizer_ChangesChroma()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 208, h = 144, q = 60, frames = 3;   // fine enough that the step, not the sample's noise, decides the error
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };
            var tiles = layouts.GetTileLayout(w, h);
            var found = new List<(int Bytes, double Luma, double Chroma)>();
            foreach (int delta in new[] { -40, 0, 40 })
            {
                using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
                enc.QuantizerDeltas = new(UDc: delta, UAc: delta);
                int bytes = 0;
                double luma = 0, chroma = 0;
                for (int f = 0; f < frames; f++)
                {
                    var (y, u, v) = Av1ReferencePicture(Av1NoisySample, w, h, f, default);
                    bytes += (f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).Length;
                    byte[] shown = await enc.ReadReconAsync(), source = y.Concat(u).Concat(v).ToArray();
                    for (int i = 0; i < shown.Length; i++)
                    {
                        double d = shown[i] - source[i];
                        if (i < w * h) luma += d * d; else chroma += d * d;
                    }
                }
                found.Add((bytes, luma, chroma));
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: chroma's quantizer 40 finer, as luma's, 40 coarser: {string.Join("; ", found.Select(x => $"{x.Bytes} B, squared error of luma {x.Luma:F0}, of chroma {x.Chroma:F0}"))}");
            // finer: a seventh of the error (a tenth less where a block's cost counted chroma's error as luma's); coarser: hardly any levels are left, and the error is at most the sample's noise
            True(found[0].Chroma < 0.3 * found[1].Chroma && found[1].Chroma < 0.9 * found[2].Chroma, "chroma does not follow its quantizer");
            True(found[0].Bytes > found[1].Bytes && found[1].Bytes > found[2].Bytes, "the bytes do not follow chroma's quantizer");
            True(Math.Abs(found[0].Luma / found[1].Luma - 1) < 0.05 && Math.Abs(found[2].Luma / found[1].Luma - 1) < 0.05, "luma changes with chroma's quantizer");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The AV1 options of a video file that change what its frame headers say: every file decodes to the same pictures here and in ffmpeg, and to others than the file without them.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_Av1FrameOptions_DecodeAsFfmpegDoes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 144, h = 96, frames = 4;
            // in colour, or a quantizer of chroma's had nothing to change: G is what R shows, seen in a mirror, B the opposite of R
            var clip = Enumerable.Range(0, frames).Select(n =>
            {
                byte[] patches = Vp9AppearingPatchesFrame(w, h, n).Y;
                return Enumerable.Range(0, w * h * 3).Select(i => i / 3).Select((at, i) => (i % 3 == 0 ? patches[at] : i % 3 == 1 ? patches[at / w * w + w - 1 - at % w] : 255 - patches[at]) / 255f).ToArray();
            }).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            async Task<List<byte[]>> PicturesAsync(string name, VideoFileEncodeOptions options)
            {
                byte[] file = await encoder.EncodeAsync(clip, w, h, 24, 1, null, options);
                var pictures = new List<byte[]>();
                using (var dec = new Av1DecoderGpu(acc))
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {file.Length} B");
                return pictures;
            }
            // one map for the clip, and one for each picture
            const int positions = 9 * 6, superblocks = 3 * 2;
            using var quantizers = acc.Allocate1D(Enumerable.Range(0, superblocks * frames).Select(i => i % 3 == i / superblocks % 3 ? -48 : 12).ToArray());
            using var levels = acc.Allocate1D(Enumerable.Range(0, superblocks * frames).Select(i => i % 5 * 4 - 8).ToArray());
            using var maps = acc.Allocate1D(Enumerable.Range(0, positions * frames).Select(i => (byte)(i % 9 < 3 + i / positions ? 2 : 0)).ToArray());
            VideoFileEncodeOptions With(Av1FilterOptions? filter = null, Av1QuantizerDeltas quantizer = default, Av1QuantizerMatrices? matrices = null, Av1Segments? segments = null, Av1SuperblockOptions? superblocks = null)
                => new() { Codec = VideoCodec.Av1, Container = VideoContainer.WebM, QIndex = 120, FrameChannels = 3, Av1Filter = filter, Av1QuantizerDeltas = quantizer, Av1QuantizerMatrices = matrices, Av1Segments = segments, Av1Superblocks = superblocks };
            var plain = await PicturesAsync("default", With());
            foreach (var (name, options) in new[]
            {
                ("a sharpness", With(new() { Sharpness = 6 })),
                ("a finer DC", With(quantizer: new(YDc: -30, UDc: -30))),
                ("V apart from U", With(quantizer: new(0, -20, -20, 30, 30))),
                ("quantizer matrices", With(matrices: new())),
                ("steep quantizer matrices", With(quantizer: new(0, 0, 0, -20, -20), matrices: new(0, 1))),
                ("a region by a map", With(segments: new() { Quantizer = new[] { 20, 0, -40 }, Map = maps.View.SubView(0, positions) })),
                ("a region by a map for each picture", With(segments: new() { Quantizer = new[] { 20, 0, -40 }, FilterLevel = new[] { 10 }, Map = maps.View })),
                ("adaptive quantization", With(segments: Av1Segments.AdaptiveQuantization())),
                ("a region by a map for each picture, with hidden frames", With(segments: new() { Quantizer = new[] { 20, 0, -40 }, Map = maps.View }) with { AltRefInterval = 3, AltRefLevels = 2 }),
                ("references by a map, a region that stands still, with hidden frames", With(segments: new() { Reference = new Av1SegmentReference?[] { Av1SegmentReference.AltRef }, Still = new[] { false, false, true }, Map = maps.View }) with { AltRefInterval = 3 }),
                ("a quantizer for each superblock", With(superblocks: new() { Quantizer = quantizers.View.SubView(0, superblocks), FilterFollowsQuantizer = true })),
                ("a quantizer and a filter level for each superblock of each picture", With(superblocks: new() { Quantizer = quantizers.View, FilterLevel = levels.View })),
                ("a quantizer for each superblock of each picture, with hidden frames and adaptive quantization", With(segments: Av1Segments.AdaptiveQuantization(), superblocks: new() { Quantizer = quantizers.View }) with { AltRefInterval = 3 }),
                ("resilient frames", With() with { Av1ErrorResilient = true }),
                ("frames that can be read at once, with hidden frames", With() with { Av1FrameParallel = true, AltRefInterval = 3 }),
                ("an intra-only frame", With() with { Av1IntraOnlyInterval = 2 }),
                ("an intra-only frame after a hidden one, for a bitrate", With() with { Av1IntraOnlyInterval = 3, AltRefInterval = 3, VideoBitrate = 400_000 }),
                ("switch frames", With() with { Av1SwitchFrameInterval = 1 }),
                ("a switch frame after a hidden one, an intra-only one, shown wider", With() with { Av1SwitchFrameInterval = 3, Av1IntraOnlyInterval = 2, AltRefInterval = 3, DisplaySize = (192, 96) }),
                ("three temporal layers", With() with { Av1TemporalLayers = 3 }),
                ("two temporal layers and an intra-only frame", With() with { Av1TemporalLayers = 2, Av1IntraOnlyInterval = 3 }),
                ("three quarters of the width", With() with { Av1SuperResolution = 11 }),
                ("half the width, hidden frames, an intra-only and a switch frame, for a bitrate", With() with { Av1SuperResolution = 16, AltRefInterval = 3, Av1IntraOnlyInterval = 2, Av1SwitchFrameInterval = 3, VideoBitrate = 400_000 }),
                ("filter deltas", With(new() { ReferenceDeltas = new[] { 12, -10, 0, 0, -10, 0, 0, -10 }, ModeDeltas = new[] { -12, 12 } })),
            })
                if (plain.Zip(await PicturesAsync(name, options)).All(p => p.First.AsSpan().SequenceEqual(p.Second))) failures.Add($"{name}: the option changes nothing");
            await PicturesAsync("default again", With());
            foreach (var wrong in new[] { With() with { Av1IntraOnlyInterval = 0 }, With() with { Av1SwitchFrameInterval = -1 }, With() with { Av1TemporalLayers = 0 }, With() with { Av1TemporalLayers = 7 }, With() with { Av1SuperResolution = 8 }, With() with { Av1SuperResolution = 17 } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, wrong)) == null) failures.Add("a wrong interval or number of layers is not refused");
            if (await CaughtAsync<NotSupportedException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With() with { Av1SuperResolution = 12, QIndex = 0 })) == null) failures.Add("a lossless film with super-resolution is not refused");
            if (await CaughtAsync<NotSupportedException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With() with { Av1TemporalLayers = 2, AltRefInterval = 4 })) == null) failures.Add("temporal layers with hidden frames are not refused");
            foreach (var wrong in new Av1FilterOptions[] { new() { Sharpness = 8 }, new() { ReferenceDeltas = new[] { 1, 2, 3, 4 } }, new() { ModeDeltas = new[] { 64, 0 } } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(wrong))) == null) failures.Add("a wrong filter option is not refused");
            if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(matrices: new(9, 5)))) == null) failures.Add("wrong matrix levels are not refused");
            if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(quantizer: new(UAc: 64)))) == null) failures.Add("a wrong quantizer delta is not refused");
            foreach (var wrong in new Av1Segments[] { new() { Quantizer = new int[9] }, new() { Quantizer = new[] { 256 } }, new() { FilterLevel = new[] { -64 } }, new() { Reference = new Av1SegmentReference?[] { (Av1SegmentReference)2 } }, new() { Reference = new Av1SegmentReference?[] { Av1SegmentReference.Intra }, Still = new[] { true } }, new() { Still = new bool[9] }, new() { Map = maps.View.SubView(0, 50) } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(segments: wrong))) == null) failures.Add("wrong segments are not refused");
            foreach (var wrong in new Av1SuperblockOptions[] { new() { QuantizerStep = 3 }, new() { FilterStep = 16 }, new() { FilterLevelsApart = true }, new() { Quantizer = quantizers.View.SubView(0, 5) }, new() { Quantizer = quantizers.View, FilterLevel = levels.View.SubView(0, superblocks) } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(superblocks: wrong))) == null) failures.Add("wrong superblock values are not refused");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Films and AVIF pictures with tiles of 1, 2, 4 (the default) and 64 superblocks: the headers have those tiles, ffmpeg decodes what we do, and larger tiles make smaller files.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_Av1TileSize_LargerTilesSmallerFiles()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 400, h = 272, frames = 3;   // 7 x 5 superblocks
            var clip = Enumerable.Range(0, frames).Select(n =>
            {
                byte[] patches = Vp9AppearingPatchesFrame(w, h, n).Y;
                return Enumerable.Range(0, w * h * 3).Select(i => patches[i / 3] / 255f).ToArray();
            }).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            using var stills = new AvifEncoderGpu(acc);
            byte[] still = Enumerable.Range(0, w * h * 4).Select(i => i % 4 == 3 ? (byte)255 : (byte)(clip[0][i / 4 * 3] * 255)).ToArray();
            var failures = new List<string>();
            var films = new List<int>();
            var pictures = new List<int>();
            foreach (var (size, tiles) in new (int?, int)[] { (1, 7 * 5), (2, 4 * 3), (null, 2 * 2), (4, 2 * 2), (64, 1) })
            {
                byte[] file = await encoder.EncodeAsync(clip, w, h, 24, 1, null, new() { Codec = VideoCodec.Av1, Container = VideoContainer.WebM, QIndex = 100, FrameChannels = 3, Av1TileSize = size });
                films.Add(file.Length);
                var ours = new List<byte[]>();
                using (var dec = new Av1DecoderGpu(acc))
                    await foreach (var f in dec.DecodeFileAsync(file)) ours.Add(f.Planes);
                Equal(frames, ours.Count, $"tiles of {size}: frames");
                var parser = new SpawnDev.Codecs.Video.Av1.Decoder.Av1ObuParser();
                foreach (byte[] packet in new SpawnDev.Codecs.Container.Matroska.MatroskaContainer(new MemoryStream(file)).Frames.Select(p => p.Data.ToArray()).ToList())
                    foreach (var frame in parser.ParseTemporalUnit(packet))
                        if (frame.Header.TileCols * frame.Header.TileRows != tiles) failures.Add($"tiles of {size}: {frame.Header.TileCols} x {frame.Header.TileRows} of them, not {tiles}");
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (theirs.Count != frames) failures.Add($"tiles of {size}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, frames); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(ours[f])) failures.Add($"tiles of {size}, frame {f}: ffmpeg's picture differs from ours");
                }
                byte[] avif = await stills.EncodeAsync(still, w, h, new AvifEncodeOptions { Quality = 60, TileSize = size });
                pictures.Add(avif.Length);
                using var reader = new AvifDecoderGpu(acc);
                var shown = await reader.DecodeAsync(avif);
                double off = shown.Pixels.Zip(still, (x, y) => Math.Abs(x - y)).Average();
                if (off > 6) failures.Add($"an AVIF with tiles of {size} is {off:F2} off");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: tiles of 1, 2, 4 and 64 superblocks: films of {films[0]}, {films[1]}, {films[2]} and {films[4]} B, AVIF of {pictures[0]}, {pictures[1]}, {pictures[2]} and {pictures[4]} B");
            foreach (var bytes in new[] { films, pictures })
            {
                Equal(bytes[2], bytes[3], "4 is the default");
                True(bytes[0] > bytes[1] && bytes[1] > bytes[2] && bytes[2] > bytes[4], "larger tiles do not make smaller files");
            }
            foreach (int wrong in new[] { 0, 65 })
            {
                await ThrowsAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, new() { Codec = VideoCodec.Av1, FrameChannels = 3, Av1TileSize = wrong }), $"tiles of {wrong}");
                await ThrowsAsync<ArgumentException>(() => stills.EncodeAsync(still, w, h, new AvifEncodeOptions { TileSize = wrong }), $"an AVIF with tiles of {wrong}");
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

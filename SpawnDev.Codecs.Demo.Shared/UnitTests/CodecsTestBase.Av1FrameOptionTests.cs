// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What an AV1 frame header can say besides the picture's quantizer, as options of the encoder: every frame must decode to the encoder's reconstruction, in our decoder and in ffmpeg's.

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
            enc => Task.FromResult(new[] { enc.LastFilterLevels.Vertical != enc.LastFilterLevels.Horizontal ? 1 : 0, enc.LastFilterLevels.U != enc.LastFilterLevels.V ? 1 : 0 }), 1.002);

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
                ("a quantizer for each superblock", With(superblocks: new() { Quantizer = quantizers.View.SubView(0, superblocks), FilterFollowsQuantizer = true })),
                ("a quantizer and a filter level for each superblock of each picture", With(superblocks: new() { Quantizer = quantizers.View, FilterLevel = levels.View })),
                ("a quantizer for each superblock of each picture, with hidden frames and adaptive quantization", With(segments: Av1Segments.AdaptiveQuantization(), superblocks: new() { Quantizer = quantizers.View }) with { AltRefInterval = 3 }),
                ("filter deltas", With(new() { ReferenceDeltas = new[] { 12, -10, 0, 0, -10, 0, 0, -10 }, ModeDeltas = new[] { -12, 12 } })),
            })
                if (plain.Zip(await PicturesAsync(name, options)).All(p => p.First.AsSpan().SequenceEqual(p.Second))) failures.Add($"{name}: the option changes nothing");
            await PicturesAsync("default again", With());
            foreach (var wrong in new Av1FilterOptions[] { new() { Sharpness = 8 }, new() { ReferenceDeltas = new[] { 1, 2, 3, 4 } }, new() { ModeDeltas = new[] { 64, 0 } } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(wrong))) == null) failures.Add("a wrong filter option is not refused");
            if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(matrices: new(9, 5)))) == null) failures.Add("wrong matrix levels are not refused");
            if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(quantizer: new(UAc: 64)))) == null) failures.Add("a wrong quantizer delta is not refused");
            foreach (var wrong in new Av1Segments[] { new() { Quantizer = new int[9] }, new() { Quantizer = new[] { 256 } }, new() { FilterLevel = new[] { -64 } }, new() { Map = maps.View.SubView(0, 50) } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(segments: wrong))) == null) failures.Add("wrong segments are not refused");
            foreach (var wrong in new Av1SuperblockOptions[] { new() { QuantizerStep = 3 }, new() { FilterStep = 16 }, new() { FilterLevelsApart = true }, new() { Quantizer = quantizers.View.SubView(0, 5) }, new() { Quantizer = quantizers.View, FilterLevel = levels.View.SubView(0, superblocks) } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(superblocks: wrong))) == null) failures.Add("wrong superblock values are not refused");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

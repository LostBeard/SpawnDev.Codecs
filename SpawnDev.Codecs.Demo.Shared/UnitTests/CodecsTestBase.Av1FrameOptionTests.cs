// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What an AV1 frame header can say besides the picture's quantizer, as options of the encoder: every frame must decode to the encoder's reconstruction, in our decoder and in ffmpeg's.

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
        int frame = 0;
        return Av1ChoiceAsync("levels of their own", Av1AreasSample, (enc, on) =>
        {
            frame = 0;
            enc.LoopFilterLevels = on ? _ => levels[frame++ % levels.Length] : null;
        }, enc => Task.FromResult(new[] { 1 }), 2);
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
            VideoFileEncodeOptions With(Av1FilterOptions? filter = null, Av1QuantizerDeltas quantizer = default, Av1QuantizerMatrices? matrices = null)
                => new() { Codec = VideoCodec.Av1, Container = VideoContainer.WebM, QIndex = 120, FrameChannels = 3, Av1Filter = filter, Av1QuantizerDeltas = quantizer, Av1QuantizerMatrices = matrices };
            var plain = await PicturesAsync("default", With());
            foreach (var (name, options) in new[]
            {
                ("a sharpness", With(new() { Sharpness = 6 })),
                ("a finer DC", With(quantizer: new(YDc: -30, UDc: -30))),
                ("V apart from U", With(quantizer: new(0, -20, -20, 30, 30))),
                ("quantizer matrices", With(matrices: new())),
                ("steep quantizer matrices", With(quantizer: new(0, 0, 0, -20, -20), matrices: new(0, 1))),
                ("filter deltas", With(new() { ReferenceDeltas = new[] { 12, -10, 0, 0, -10, 0, 0, -10 }, ModeDeltas = new[] { -12, 12 } })),
            })
                if (plain.Zip(await PicturesAsync(name, options)).All(p => p.First.AsSpan().SequenceEqual(p.Second))) failures.Add($"{name}: the option changes nothing");
            await PicturesAsync("default again", With());
            foreach (var wrong in new Av1FilterOptions[] { new() { Sharpness = 8 }, new() { ReferenceDeltas = new[] { 1, 2, 3, 4 } }, new() { ModeDeltas = new[] { 64, 0 } } })
                if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(wrong))) == null) failures.Add("a wrong filter option is not refused");
            if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(matrices: new(9, 5)))) == null) failures.Add("wrong matrix levels are not refused");
            if (await CaughtAsync<ArgumentException>(() => encoder.EncodeAsync(clip, w, h, 24, 1, null, With(quantizer: new(UAc: 64)))) == null) failures.Add("a wrong quantizer delta is not refused");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

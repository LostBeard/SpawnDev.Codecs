// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What the AV1 encoder's inter blocks say of their vectors (Plans/PLAN-Encoders-Full-Coverage.md, M10 a and b), each option off and on as in
// CodecsTestBase.Av1PartitionTests.cs: vectors with eighths of a pixel, and the interpolation filter: one for each block, or one in the frame's header.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A smooth picture with a fine texture that moves by (2.125, -1.375) pixels a frame: 17 and -11 eighths.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Av1EighthPan(int w, int h, int f)
    {
        var y = new byte[w * h];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double px = c + f * 2.125, py = r - f * 1.375;
                double v = 128 + 30 * Math.Sin(px * 0.31 + 0.7 * Math.Sin(py * 0.05)) + 24 * Math.Cos(py * 0.27 + 0.9 * Math.Sin(px * 0.043))
                    + 26 * Math.Sin(px * 1.1 + 1.7 * Math.Sin(py * 0.09)) + 22 * Math.Cos(py * 1.2 + 1.9 * Math.Sin(px * 0.07));
                y[r * w + c] = (byte)Math.Clamp((int)Math.Round(v), 0, 255);
            }
        return Av1FlatChroma(y, w, h);
    }

    /// <summary>
    /// A picture that moves by half pixels, (2.5, -1.5) a frame. On the left it has a texture near the finest a picture can have, which only the sharp filter keeps between two
    /// pixels; in the middle a smooth one; on the right the fine texture fades from frame to frame, as a picture that goes out of focus: there the smooth filter is closest.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Av1FilterScene(int w, int h, int f)
    {
        var y = new byte[w * h];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double px = c + f * 2.5, py = r - f * 1.5;
                double v = 128 + 24 * Math.Sin(px * 0.31 + 0.7 * Math.Sin(py * 0.05)) + 20 * Math.Cos(py * 0.27 + 0.9 * Math.Sin(px * 0.043));
                double strength = c < w / 3 ? 32 : c < w * 2 / 3 ? 0 : 32 * Math.Pow(0.65, f);
                v += strength * (Math.Sin(px * 1.9 + 1.7 * Math.Sin(py * 0.09)) + 0.7 * Math.Cos(py * 1.7 + 1.9 * Math.Sin(px * 0.07)));
                y[r * w + c] = (byte)Math.Clamp((int)Math.Round(v), 0, 255);
            }
        return Av1FlatChroma(y, w, h);
    }

    private static readonly string[] Av1FilterKinds = { "usual filter", "smooth", "sharp", "bilinear", "eighths of a pixel", "with a filter of their own" };

    // A quantizer index of 140 is above the encoder's own limit for eighths (128, HighPrecisionLimit; the tests set 256): there they
    // cost 3.6 to 4.1 % for a luma error 0.5 to 0.8 % smaller. Below it they cost at most 1.3 %, and save 17 to 21 % where the picture needs them.
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_HighPrecisionVectors_CodeLess()
        => Av1BlockSizesAsync("eighths of a pixel", every: 56, still: false,
            (acc, on) => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.InterpolationFilters = false; e.HighPrecisionVectors = on; e.HighPrecisionLimit = 256; return e; },
            async enc => { int[] n = await enc.CountFiltersAsync(); return new[] { n[0], n[4] }; }, new[] { Av1FilterKinds[0], Av1FilterKinds[4] }, new[] { 1 }, keyBytes: 1, interBytes: 1.045,
            more: new (int, int, int, string, Func<int, int, int, (byte[], byte[], byte[])>)[] { (352, 288, 40, "a pan of eighths", Av1EighthPan), (352, 288, 100, "a pan of eighths", Av1EighthPan) }, moreBytes: 0.95);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_InterpolationFilters_CodeLess()
        => Av1BlockSizesAsync("block filters", every: 56, still: false,
            (acc, on) => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.HighPrecisionVectors = false; e.InterpolationFilters = on; return e; },
            async enc => { int[] n = await enc.CountFiltersAsync(); return new[] { n[0], n[1], n[2], n[5] }; },
            new[] { Av1FilterKinds[0], Av1FilterKinds[1], Av1FilterKinds[2], Av1FilterKinds[5] }, new[] { 1, 2, 3 }, keyBytes: 1, interBytes: 1.03,
            more: new (int, int, int, string, Func<int, int, int, (byte[], byte[], byte[])>)[] { (352, 288, 40, "sharp, smooth and fading", Av1FilterScene), (352, 288, 100, "sharp, smooth and fading", Av1FilterScene) },
            moreBytes: 0.98);

    /// <summary>Both options with fixed probabilities, whose prices the choice then has from the first frame to the last, and the vectors' eighths behind every filter.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FiltersAndHighPrecision_FixedProbabilities()
        => Av1BlockSizesAsync("block filters and eighths of a pixel", every: 56, still: false,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, SmallBlocks = true, LargeBlocks = true, LargeTransforms = true, DropLambdaDivisor = 16, HighPrecisionVectors = on, HighPrecisionLimit = 256, InterpolationFilters = on },
            async enc => { int[] n = await enc.CountFiltersAsync(); return new[] { n[0], n[1], n[2], n[4], n[5] }; },
            new[] { Av1FilterKinds[0], Av1FilterKinds[1], Av1FilterKinds[2], Av1FilterKinds[4], Av1FilterKinds[5] }, new[] { 1, 2, 3, 4 }, keyBytes: 1, interBytes: 1.05,
            more: new (int, int, int, string, Func<int, int, int, (byte[], byte[], byte[])>)[] { (352, 288, 60, "sharp, smooth and fading", Av1FilterScene), (352, 288, 60, "a pan of eighths", Av1EighthPan) },
            moreBytes: 1);

    /// <summary>One interpolation filter in the frame's header, each of the four, bilinear among them, which no block can choose: the decoders show the encoder's reconstruction.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_FilterOfTheFrame_DecodesToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            const int w = 208, h = 146, q = 60, frames = 3;
            var tiles = layouts.GetTileLayout(w, h);
            var failures = new List<string>();
            var sizes = new HashSet<int>();
            for (int filter = 0; filter < 4; filter++)
            {
                using var enc = new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, FrameFilter = filter };
                using var dec = new Av1DecoderGpu(acc);
                var units = new List<byte[]>();
                var recons = new List<byte[]>();
                double error = 0;
                for (int f = 0; f < frames; f++)
                {
                    var (y, u, v) = Av1FilterScene(w, h, f);
                    units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                    recons.Add(await enc.ReadReconAsync());
                    if (f == 0) continue;
                    error += LumaMae(recons[f], y, w, h) / (frames - 1);
                    int[] n = await enc.CountFiltersAsync();
                    if (n[filter] == 0 || n[..4].Sum() != n[filter] || n[5] != 0) failures.Add($"filter {filter}, frame {f}: {string.Join(", ", n.Select((c, i) => $"{Av1FilterKinds[i]} {c}"))}");
                    if (enc.LastSyntax != new Av1InterSyntax(false, filter, new Av1FrameSlots(Kept: true))) failures.Add($"filter {filter}, frame {f}: the header has {enc.LastSyntax}");
                }
                int bytes = units.Skip(1).Sum(x => x.Length);
                sizes.Add(bytes);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h} q{q}, {Av1FilterKinds[filter]} in the header: {frames - 1} inter frames of {bytes} B, luma MAE {error:F3}");
                for (int f = 0; f < frames; f++)
                {
                    var decoded = await dec.DecodePacketAsync(units[f]);
                    if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"filter {filter}, frame {f}: decodes to another picture than the encoder's reconstruction");
                }
                if (!FfmpegOracle.IsAvailable()) continue;
                var shown = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                if (shown.Count != frames) failures.Add($"filter {filter}: ffmpeg decodes {shown.Count} of {frames} frames");
                for (int f = 0; f < shown.Count; f++)
                    if (!shown[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"filter {filter}, frame {f}: ffmpeg differs from the encoder's reconstruction");
            }
            if (sizes.Count < 4) failures.Add($"only {sizes.Count} different sizes: the filters are not all used");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

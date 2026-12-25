// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Where the AV1 inter encoder's bytes go, frame by frame, beside libaom's: a measurement (CODECS_BENCH=1), desktop only. Both start from the same picture, libaom's own key frame
// (far finer than the frames after it, see AV1_BENCH_KEYSTEPS in CodecsTestBase.Av1EncoderBench.cs), and code the frames after it at one quantizer index. The first of them has
// nothing but that key frame to predict from on either side: its bytes and its PSNR compare the encoders themselves. (Ours starts with the default probabilities there, libaom with
// what its key frame left.) AV1_BENCH_FLAT=1: libaom's key frame has the same quantizer as the frames after it.
//
// Reported for each frame: bytes and luma PSNR, ours the levels of its filters, the 16x16 positions that are one block and that are smaller ones, inter and intra, and the blocks with
// coefficients, and what its bytes are spent on. First of all our own key frame at the same quantizer index as libaom's, with the same account (AV1_BENCH_FLAT=1 makes the two comparable).
// AV1_BENCH_CLIP: a video of one's own, its sides multiples of 8 (a reference has the picture's own layout then); AV1_BENCH_FRAMES (default 4, with the key frame);
// AV1_BENCH_Q: the quantizer index (default 140, libaom's crf 35); AV1_BENCH_CONFIGS: parts of the configurations' names;
// AV1_BENCH_SET: more of them, as in CodecsTestBase.Av1EncoderBench.cs.

using System.Globalization;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Bench_Av1InterFrameEncoder_FrameByFrameFromLibaomsKeyFrame()
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            int count = int.Parse(Environment.GetEnvironmentVariable("AV1_BENCH_FRAMES") ?? "4", CultureInfo.InvariantCulture);
            int q = int.Parse(Environment.GetEnvironmentVariable("AV1_BENCH_Q") ?? "140", CultureInfo.InvariantCulture);
            bool flat = Environment.GetEnvironmentVariable("AV1_BENCH_FLAT") == "1";
            var only = (Environment.GetEnvironmentVariable("AV1_BENCH_CONFIGS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries);
            Av1InterFrameEncoderGpu Files(Action<Av1InterFrameEncoderGpu>? set = null)
            {
                var e = VideoFileEncoderGpu.NewAv1Encoder(acc);
                set?.Invoke(e);
                return e;
            }
            // as files have it, but for what only a new encoder can be told: no filter after the loop filter, or no blocks smaller or larger than 16x16
            Av1InterFrameEncoderGpu Less(bool restoration, bool sizes) => new(acc)
            {
                FilterIntra = true, IntraEdgeFilter = true, AdaptProbabilities = true, Palette = true, IntraPrices = true, HighPrecisionVectors = true, InterpolationFilters = true,
                InterDeadZone = Av1ForwardQuantizerGpu.DeadZone(80, 48), DropLambdaDivisor = 16, Cdef = restoration, Restoration = restoration,
                SmallBlocks = sizes, LargeBlocks = sizes, LargeTransforms = sizes, Intra4x4 = sizes,
            };
            var configs = new List<(string Name, Func<Av1InterFrameEncoderGpu> Make)>
            {
                ("as files have it", () => Files()),
                ("no filters", () => { var e = Less(restoration: false, sizes: true); e.LoopFilterLevel = 0; return e; }),
                ("no CDEF, no restoration", () => Less(restoration: false, sizes: true)),
                ("drop divisor 8", () => Files(e => e.DropLambdaDivisor = 8)),
                ("drop divisor 4", () => Files(e => e.DropLambdaDivisor = 4)),
                ("16x16 blocks alone", () => Less(restoration: true, sizes: false)),
                ("newer tools for one reference", () => Files(e => e.TransformTypes = e.RectangularBlocks = e.OverlappedBlocks = e.IntraTypes = e.DualFilters = true)),
            };
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_SET") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
                configs.Add(($"files, {part}", () => Files(e => { foreach (string option in part.Split('+')) SetAv1Option(e, option); })));
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            foreach (var (name, w, h, clip) in Vp8BenchClips(count, "AV1_BENCH_CLIP"))
            {
                if (w % 8 != 0 || h % 8 != 0) throw new ArgumentException($"{name} is {w}x{h}: this measurement needs multiples of 8.");
                var tiles = layouts.GetTileLayout(w, h);
                byte[] obu = FfmpegOracle.EncodeVideoI420(clip, w, h, ".obu", new[] { "-c:v", "libaom-av1", "-crf", $"{q / 4}", "-b:v", "0", "-usage", "good", "-cpu-used", "4",
                    "-lag-in-frames", "0", "-aq-mode", "0", "-aom-params", "deltaq-mode=0", "-g", "9999" }
                    .Concat(flat ? new[] { "-qmin", $"{q / 4}", "-qmax", $"{q / 4}" } : System.Array.Empty<string>()).ToArray());
                var shown = FfmpegOracle.DecodeVideoI420(obu, ".obu", w, h);
                var sizes = FfmpegOracle.Probe(obu, ".obu", "-show_entries", "packet=size", "-of", "csv=p=0")
                    .Split(new[] { '\n', '\r', ',' }, StringSplitOptions.RemoveEmptyEntries).Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToList();
                if (shown.Count != clip.Count || sizes.Count != clip.Count) throw new Exception($"libaom: {sizes.Count} packets and {shown.Count} pictures for {clip.Count} frames");
                double Psnr(int f, byte[] picture) => LumaPsnr(new List<byte[]> { clip[f] }, new List<byte[]> { picture }, w, h);
                Console.WriteLine(FormattableString.Invariant($"[report] {acc.AcceleratorType}: {name}, {w}x{h}, quantizer index {q}; libaom's key frame: {sizes[0]} B, {Psnr(0, shown[0]):F2} dB; then ")
                    + string.Join(", ", Enumerable.Range(1, clip.Count - 1).Select(f => FormattableString.Invariant($"{sizes[f]} B {Psnr(f, shown[f]):F2} dB"))));

                using var start = acc.Allocate1D(shown[0]);
                foreach (var (config, make) in configs)
                {
                    if (only.Length > 0 && !only.Any(config.Contains)) continue;
                    using var enc = make();
                    await enc.WarmUpAsync();
                    enc.TileSymbols = new();
                    var (keyY, keyU, keyV) = Vp8BenchPlanes(clip[0], w, h);
                    int keyBytes = (await enc.EncodeKeyFrameAsync(keyY, keyU, keyV, w, h, q, tiles)).Length;
                    Console.WriteLine(FormattableString.Invariant($"[report] {config}, a key frame of its own: {keyBytes} B, {Psnr(0, await enc.ReadReconAsync()):F2} dB; {Av1BytesByGroup(enc.TileSymbols)}"));
                    enc.SetReference(start.View, w, h, q, tiles);
                    for (int f = 1; f < clip.Count; f++)
                    {
                        var (y, u, v) = Vp8BenchPlanes(clip[f], w, h);
                        enc.TileSymbols = new();
                        int bytes = (await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).Length;
                        double psnr = Psnr(f, await enc.ReadReconAsync());
                        int[] at = await enc.CountPositionsAsync(), blocks = await enc.CountBlocksAsync(), coded = await enc.CountCodedBlocksAsync();
                        Console.WriteLine(FormattableString.Invariant($"[report] {config}, frame {f}: {bytes} B ({100.0 * bytes / sizes[f] - 100:+0;-0;0} %), {psnr:F2} dB ({psnr - Psnr(f, shown[f]):+0.00;-0.00;0.00}); ")
                            + $"levels {enc.LastFilterLevels.Luma}/{enc.LastFilterLevels.Chroma}, CDEF {(enc.LastCdef is { } c ? string.Join(" ", c.Sets.Select(s => $"{s.YPri}/{s.YSec}")) : "none")}; "
                            + $"positions inter {at[0]} + {at[1]} split, intra {at[2]} + {at[3]} split; blocks 8 to 64: {string.Join(" ", blocks)}, coded {string.Join(" ", coded)}; {Av1BytesByGroup(enc.TileSymbols)}");
                    }
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What a frame's symbols (<see cref="Av1InterFrameEncoderGpu.TileSymbols"/>) cost, in bytes, by what they say; frame headers and tile sizes are not in it.</summary>
    private static string Av1BytesByGroup(List<List<int>> symbols)
    {
        static string Group(string cdf) => cdf switch
        {
            "raw" => "raw bits (signs, large levels, vectors' and palettes' digits)",
            _ when cdf.StartsWith("Coeff") => "levels",
            _ when cdf.StartsWith("Eob") || cdf.StartsWith("TxbSkip") => "ends and empty blocks",
            _ when cdf.StartsWith("DcSign") => "DC signs",
            _ when cdf.Contains("ExtTx") => "transform types",
            _ when cdf.StartsWith("TxSize") || cdf.StartsWith("TxfmPartition") => "transform sizes",
            _ when cdf.StartsWith("Partition") => "partitions",
            _ when cdf.StartsWith("SkipTxfm") => "skip flags",
            _ when cdf.StartsWith("IntraInter") || cdf.Contains("Ref") && !cdf.StartsWith("Refmv") => "references",
            _ when cdf.StartsWith("KfY") || cdf.StartsWith("YMode") || cdf.StartsWith("UvMode") || cdf.StartsWith("Angle") || cdf.StartsWith("FilterIntra") || cdf.StartsWith("Cfl") => "intra modes",
            _ when cdf.StartsWith("Palette") => "palettes",
            _ when cdf.StartsWith("Newmv") || cdf.StartsWith("Zeromv") || cdf.StartsWith("Refmv") || cdf.StartsWith("Drl") || cdf.StartsWith("InterCompoundMode") => "inter modes",
            _ when cdf.StartsWith("Nmvc") => "vectors",
            _ when cdf.StartsWith("SwitchableInterp") => "interpolation filters",
            _ when cdf.EndsWith("RestoreCdf") => "restoration",
            _ => cdf,
        };
        var groups = Av1BitsByKind(symbols).GroupBy(k => Group(k.Key), k => k.Value).Select(g => (Name: g.Key, Bytes: g.Sum() / 8)).OrderByDescending(g => g.Bytes);
        return "bytes for " + string.Join(", ", groups.Select(g => FormattableString.Invariant($"{g.Name} {g.Bytes:F0}")));
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Where the AV1 inter encoder's bytes go, frame by frame, beside libaom's: a measurement (CODECS_BENCH=1), desktop only. Both start from the same picture, libaom's own key frame
// (far finer than the frames after it, see AV1_BENCH_KEYSTEPS in CodecsTestBase.Av1EncoderBench.cs), and code the frames after it at one quantizer index. The first of them has
// nothing but that key frame to predict from on either side: its bytes and its PSNR compare the encoders themselves. (Ours starts with the default probabilities there, libaom with
// what its key frame left.) AV1_BENCH_FLAT=1: libaom's key frame has the same quantizer as the frames after it.
//
// Reported for each frame: bytes and luma PSNR, ours the levels of its filters, the 16x16 positions that are one block and that are smaller ones, inter and intra, and the blocks with
// coefficients, and what its bytes are spent on. First of all our own key frame at the same quantizer index as libaom's, with the same account (AV1_BENCH_FLAT=1 makes the two comparable).
// And what both encoders' frames are made of, counted alike: blocks by size and mode, those without coefficients, the luma PSNR of either kind.
// AV1_BENCH_CLIP: a video of one's own, its sides multiples of 8 (a reference has the picture's own layout then); AV1_BENCH_FRAMES (default 4, with the key frame);
// AV1_BENCH_Q: the quantizer index (default 140, libaom's crf 35); AV1_BENCH_CONFIGS: parts of the configurations' names;
// AV1_BENCH_SET: more of them, as in CodecsTestBase.Av1EncoderBench.cs.

using System.Globalization;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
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

                using (var dec = new Av1DecoderGpu(acc))
                    for (int f = 0, at = 0; f < clip.Count; at += sizes[f++])
                    {
                        if (await dec.DecodePacketAsync(obu.AsMemory(at, sizes[f]).ToArray()) == null) throw new Exception($"libaom's frame {f} shows no picture");
                        Console.WriteLine($"[report] libaom, frame {f}: {await Av1FrameContentAsync(dec, clip[f], shown[f])}");
                    }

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
                    Console.WriteLine($"[report] {config}, that key frame: {Av1Blocks(await enc.ReadModeInfoAsync(), (w + 3) >> 2, clip[0], await enc.ReadReconAsync())}; {Av1LevelsOf(enc.TileSymbols)}");
                    enc.SetReference(start.View, w, h, q, tiles);
                    for (int f = 1; f < clip.Count; f++)
                    {
                        var (y, u, v) = Vp8BenchPlanes(clip[f], w, h);
                        enc.TileSymbols = new();
                        enc.LumaSteps = new();
                        int bytes = (await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).Length;
                        double psnr = Psnr(f, await enc.ReadReconAsync());
                        int[] at = await enc.CountPositionsAsync(), blocks = await enc.CountBlocksAsync(), coded = await enc.CountCodedBlocksAsync();
                        Console.WriteLine(FormattableString.Invariant($"[report] {config}, frame {f}: {bytes} B ({100.0 * bytes / sizes[f] - 100:+0;-0;0} %), {psnr:F2} dB ({psnr - Psnr(f, shown[f]):+0.00;-0.00;0.00}); ")
                            + $"levels {enc.LastFilterLevels.Vertical}/{enc.LastFilterLevels.Horizontal}/{enc.LastFilterLevels.U}/{enc.LastFilterLevels.V}, CDEF {(enc.LastCdef is { } c ? string.Join(" ", c.Sets.Select(s => $"{s.YPri}/{s.YSec}")) : "none")}; "
                            + $"positions inter {at[0]} + {at[1]} split, intra {at[2]} + {at[3]} split; blocks 8 to 64: {string.Join(" ", blocks)}, coded {string.Join(" ", coded)}; {Av1BytesByGroup(enc.TileSymbols)}");
                        Console.WriteLine($"[report] {config}, frame {f}, luma: {string.Join(", ", enc.LumaSteps.Select(s => FormattableString.Invariant($"{s.Step} {Psnr(f, s.Luma):F2} dB")))}, after them {psnr:F2} dB");
                        Console.WriteLine($"[report] {config}, frame {f}: {Av1Blocks(await enc.ReadModeInfoAsync(), (w + 3) >> 2, clip[f], await enc.ReadReconAsync())}; {Av1LevelsOf(enc.TileSymbols)}");
                    }
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What the last frame that <paramref name="dec"/> decoded is made of (<see cref="Av1Blocks"/>), its transform blocks with coefficients by size, and what its header says of the quantizer and the filters.</summary>
    private static async Task<string> Av1FrameContentAsync(Av1DecoderGpu dec, byte[] source, byte[] picture)
    {
        var pipe = dec.Pipeline;
        int[] state = await pipe.State.CopyToHostAsync();
        int cols = state[Av1FrameMeta.MiCols], rows = state[Av1FrameMeta.MiRows], tiles = state[Av1FrameMeta.TileCols] * state[Av1FrameMeta.TileRows];
        int[] mi = await pipe.ModeInfo.SubView(0, (long)rows * cols * Av1Mi.Stride).CopyToHostAsync(), records = await pipe.TransformRecords.CopyToHostAsync();
        string[] sizes = { "4x4", "8x8", "16x16", "32x32", "64x64", "4x8", "8x4", "8x16", "16x8", "16x32", "32x16", "32x64", "64x32", "4x16", "16x4", "8x32", "32x8", "16x64", "64x16" };
        var coded = new Dictionary<string, int>();
        int other = 0;   // luma transform blocks with another type than DCT_DCT
        for (int t = 0; t < tiles; t++)
        {
            int tile = state[Av1FrameMeta.TileStateAt] + t * Av1TileState.Stride, first = state[tile + Av1TileState.TxBase];
            for (int i = 0; i < state[tile + Av1TileState.TxCount]; i++)
            {
                int record = (first + i) * Av1TxRec.Stride;
                int type = records[record + Av1TxRec.SizeType], plane = records[record + Av1TxRec.PlaneRowCol] & 3;
                if ((type & Av1TxRec.NonZero) == 0) continue;
                string size = (plane == 0 ? "" : "chroma ") + sizes[type & 255];
                coded[size] = coded.GetValueOrDefault(size) + 1;
                if (plane == 0 && ((type >> 8) & 255) != 0) other++;
            }
        }
        string Some(int at, int count) => string.Join("/", Enumerable.Range(at, count).Select(k => state[k]));
        return $"{Av1Blocks(mi, cols, source, picture)}; transform blocks with coefficients: {string.Join(", ", coded.OrderByDescending(c => c.Value).Select(c => $"{c.Key} {c.Value}"))}, {other} of luma not DCT; "
            + $"quantizer index {state[Av1FrameMeta.BaseQIdx]}, filter levels {Some(Av1FrameMeta.LfLevel, 4)}, sharpness {state[Av1FrameMeta.LfSharpness]}, CDEF of {1 << state[Av1FrameMeta.CdefBits]}: "
            + $"{Some(Av1FrameMeta.CdefYPri, 1 << state[Av1FrameMeta.CdefBits])} and {Some(Av1FrameMeta.CdefYSec, 1 << state[Av1FrameMeta.CdefBits])}, damping {state[Av1FrameMeta.CdefDamping]}, "
            + $"restoration {Some(Av1FrameMeta.LrType, 3)}, frame filter {state[Av1FrameMeta.InterpFilterFrame]}, transform mode {state[Av1FrameMeta.TxMode]}, eighths {state[Av1FrameMeta.AllowHp]}";
    }

    /// <summary>The levels a frame's symbols say: each place up to a transform block's last level has one base symbol.</summary>
    private static string Av1LevelsOf(List<List<int>> symbols)
    {
        long levels = 0, places = 0, units = 0;
        foreach (int entry in symbols.Skip(1).SelectMany(t => t))
        {
            int cdf = entry & 0x3FFF, s = (entry >> 14) & 15;
            if (entry < 0 || cdf < Av1ContextLayout.CoeffBaseEobCdf || cdf >= Av1ContextLayout.CoeffBaseCdf + Av1ContextLayout.CoeffBaseCdfLen) continue;
            bool last = cdf < Av1ContextLayout.CoeffBaseCdf;   // the last level, which is not 0
            places++;
            if (last) units++;
            if (last || s != 0) levels++;
        }
        return $"{levels} levels among {places} coded places of {units} transform blocks";
    }

    /// <summary>A frame's blocks from its mode info (<see cref="Av1Mi"/>, the decoder's and the encoder's alike): in shares of its area by size, by what they are predicted with, and without coefficients, with the luma PSNR of each kind (8-bit I420, <paramref name="cols"/> * 4 pixels wide).</summary>
    private static string Av1Blocks(int[] mi, int cols, byte[] source, byte[] picture)
    {
        string[] sizes = { "4x4", "4x8", "8x4", "8x8", "8x16", "16x8", "16x16", "16x32", "32x16", "32x32", "32x64", "64x32", "64x64", "64x128", "128x64", "128x128", "4x16", "16x4", "8x32", "32x8", "16x64", "64x16" };
        string[] modes = { "DC", "V", "H", "D45", "D135", "D113", "D157", "D203", "D67", "SMOOTH", "SMOOTH_V", "SMOOTH_H", "PAETH", "NEAREST", "NEAR", "GLOBAL", "NEW" };
        int cells = mi.Length / Av1Mi.Stride, blocks = 0, turned = 0, filters = 0, moving = 0, pairs = 0;
        var bySize = new Dictionary<string, int>();
        var byMode = new Dictionary<string, int>();
        var bySkip = new int[2];
        var error = new double[4];   // intra, inter; + 2: without coefficients
        var area = new int[4];
        for (int cell = 0; cell < cells; cell++)
        {
            int m = cell * Av1Mi.Stride, mode = mi[m + Av1Mi.YMode], angle = (mi[m + Av1Mi.AngleDelta] & 15) - 3;
            bool intra = mi[m + Av1Mi.RefFrame] == 0;
            string size = sizes[mi[m + Av1Mi.BSize] - 1], kind = mode < modes.Length ? modes[mode] : "pairs";
            if (intra && (mi[m + Av1Mi.PaletteSize] & 255) != 0) kind = "palette";
            else if (intra && (mi[m + Av1Mi.FilterIntra] & 1) != 0) kind = "filter intra";
            bySize[size] = bySize.GetValueOrDefault(size) + 1;
            byMode[kind] = byMode.GetValueOrDefault(kind) + 1;
            if (mi[m + Av1Mi.Skip] != 0) bySkip[intra ? 0 : 1]++;
            int sort = (intra ? 0 : 1) + (mi[m + Av1Mi.Skip] != 0 ? 2 : 0), pixel = cell / cols * 4 * cols * 4 + cell % cols * 4;
            area[sort] += 16;
            for (int k = 0; k < 16; k++)
            {
                int at = pixel + (k >> 2) * cols * 4 + (k & 3), d = source[at] - picture[at];
                error[sort] += d * d;
            }
            if (intra && mode is >= 1 and <= 8 && angle != 0) turned++;
            if (!intra && mi[m + Av1Mi.InterpFilter] != 0) filters++;
            if (!intra && mi[m + Av1Mi.MotionMode] != 0) moving++;
            if (!intra && mi[m + Av1Mi.RefFrame1] > 0) pairs++;
            if (mi[m + Av1Mi.Origin] == ((cell / cols << 16) | cell % cols)) blocks++;
        }
        string Share(Dictionary<string, int> by) => string.Join(" ", by.OrderByDescending(x => x.Value).Select(x => FormattableString.Invariant($"{x.Key} {100.0 * x.Value / cells:F1}")));
        double Of(int n) => 100.0 * n / cells;
        string Db(int sort) => area[sort] == 0 ? "-" : FormattableString.Invariant($"{10 * Math.Log10(255.0 * 255 * area[sort] / Math.Max(error[sort], 1)):F2}");
        return FormattableString.Invariant($"{blocks} blocks, % of the area: {Share(bySize)}; {Share(byMode)}; turned directions {Of(turned):F1}, other filters {Of(filters):F1}, overlapped or warped {Of(moving):F1}, pairs {Of(pairs):F1}; ")
            + FormattableString.Invariant($"without coefficients: intra {Of(bySkip[0]):F1}, inter {Of(bySkip[1]):F1}; luma dB: intra {Db(0)}, without {Db(2)}; inter {Db(1)}, without {Db(3)}");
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

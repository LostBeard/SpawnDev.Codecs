// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// How far the AV1 inter encoder is from libaom on real video, and what each of its tools is worth there: a measurement (CODECS_BENCH=1), desktop only
// (ffmpeg's libaom encoder is the yardstick). As the VP8 bench (CodecsTestBase.Vp8EncoderBench.cs, whose clips and BD-rate it uses): a clip at four fixed
// quantizers by each configuration, curves of bytes against luma PSNR, compared by BD-rate, against libaom and against this encoder with every tool.
//
// AV1_BENCH_CLIP: a video instead of the two clips (anything ffmpeg reads); AV1_BENCH_FRAMES: how many frames of it (default 12); AV1_BENCH_CONFIGS: only
// configurations whose name contains one of these (separated by commas; "everything" always runs, unless AV1_BENCH_EVERYTHING=0: then the first one that runs is what the others are compared with); AV1_BENCH_LAMBDAS, AV1_BENCH_SPLITS,
// AV1_BENCH_SPLITBITS, AV1_BENCH_DROPS: values of IntraLambdaDivisor, SplitSteps, IntraSplitBits (these two with 8x8 blocks), DropLambdaDivisor (with 8x8 and
// large blocks) to add, each a configuration; AV1_BENCH_PRICEDLAMBDAS: IntraLambdaDivisor with the intra modes at their real prices and 8x8 blocks (compare
// "with 8x8 blocks"); AV1_BENCH_DEADZONES, AV1_BENCH_INTRADEADZONES: dead zones in 1/128 of a step to add,
// such as 100/48, of inter and of intra blocks (with 8x8 and large blocks); AV1_BENCH_FILES: what files have, with this inter dead zone and
// DropLambdaDivisor, such as 100/48/16 (64/64/0 rounds to nearest and drops nothing); AV1_BENCH_TILE: superblocks a tile is wide and high (default: what files have; the runs of 2026-12-23 had 1 where
// they name no other); AV1_BENCH_EIGHTHS, AV1_BENCH_FILTERCOSTS: what files have, with vectors of eighths of a pixel below these quantizer indexes (HighPrecisionLimit), and
// with a filter for each block at these values of FilterCostDivisor; AV1_BENCH_OLDER: what files have, with an older reference every so many frames that has to be so many steps closer
// (OlderInterval/OlderSteps, such as 8/0.5), with a third number also blocks of both that have to be so many steps closer (CompoundSteps, 8/0.5/0.5); AV1_BENCH_TYPES=1:
// what files have, with every transform type for inter blocks, and that with each of AV1_BENCH_OLDER too; AV1_BENCH_HALVES: what files have, with blocks of 16x8 and 8x16 that
// have to be so many steps closer (HalvesSteps, such as 0.75); AV1_BENCH_OVERLAP: the same with overlapped block motion (OverlapSteps, such as 0.25).
// AV1_BENCH_CDEFSETS: what files have, with up to so many CDEF strength sets a frame (2, 4, 8).
// AV1_BENCH_AHEAD: what files have, with hidden frames: pictures a group / how many wait at once / the quantizer steps of each of these against the frames without any, and those of the
// frames between them (such as 8/3/0.7/0.85/1/1.1); AV1_BENCH_AHEADTOOLS=1: these with every tool that came after files' (the four above),
// AV1_BENCH_AHEADSET: the configurations of AV1_BENCH_AHEAD also with other values of the encoder's own options, as AV1_BENCH_SET has them; AV1_BENCH_QUANTIZERS: others than 60,100,140,192 (two at least).
// AV1_BENCH_EACH=1: a line for every quantizer with each frame's bytes and luma PSNR, in the order they are shown: key, a (coded ahead; its number is how many waited before it), b (between those), p.
// AV1_BENCH_AHEADTOOLS=2: also with more transform types for intra blocks and a filter for each direction; AV1_BENCH_NEWER=1: all of those without hidden frames,
// AV1_BENCH_INTRATYPES=1: what files have, with every transform type for intra blocks, and with every one for all blocks; AV1_BENCH_TRANSFORMED: what files have, chosen by transformed differences, with what a bit is worth times this (TransformedSteps, such as 1); AV1_BENCH_ORDERHINTS=0: without order hints; AV1_BENCH_SMOOTH: the farthest hidden picture averaged with so many on either side / SmoothingStrength (such as 3/1);
// AV1_BENCH_WEIGHTS: the configurations of AV1_BENCH_AHEAD, also with references weighted by their distance, that have to be so many steps closer than the mean (such as 0.25,0.5);
// AV1_BENCH_DUAL=1: what files have, with an interpolation filter for each direction; AV1_BENCH_LAG: how many frames libaom looks ahead.
// AV1_BENCH_KEYSTEPS: every configuration once for each of these ratios of the key frame's quantizer step to the other frames' (1 where it is not given: one quantizer for all). libaom
// takes 0.25, 0.23, 0.21 and 0.16 at its crf of 15, 25, 35 and 48 (foreman_cif, 17 frames, no frames ahead; read from its headers with ffmpeg's trace_headers, 2026-12-25), so with a
// ratio of 1 its BD-rate counts what the frames after a finer key frame save, too.
// AV1_BENCH_SET: files with other values of the encoder's own options, by their names: configurations with a comma between them, options with a + (IntraDeadZone=80/48+IntraLambdaDivisor=16;
// a/b is a dead zone, 1 and 0 are true and false).
// libaom has one quantizer for all frames, too (-qmin and -qmax); AV1_BENCH_LADDER=1: its own, with a far finer key frame. Over 17 frames of foreman_cif that is worth 2 % LESS to libaom.
// Two more in AV1_BENCH_SET and AV1_BENCH_AHEADSET, of the film and not of the encoder: Depend (see there), and KeySmooth=12/1: the key frame averaged with so many pictures after it / SmoothingWidth;
// Smooth=6/1: the same for the farthest hidden frames, with so many on either side.
// The two clips there are without AV1_BENCH_CLIP were coded by VP8 before: what quantizes them best is not what quantizes a camera's pictures best.
// A desktop test stops at 300 s: name fewer configurations for more frames.

using ILGPU.Runtime;
using System.Globalization;
using System.Reflection;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Bench_Av1InterFrameEncoder_RateDistortionAgainstLibaom()
    {
        RequireBenchmarks();
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            int count = int.Parse(Environment.GetEnvironmentVariable("AV1_BENCH_FRAMES") ?? "12", CultureInfo.InvariantCulture);
            int[] quantizers = (Environment.GetEnvironmentVariable("AV1_BENCH_QUANTIZERS") ?? "60,100,140,192").Split(',').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
            var only = (Environment.GetEnvironmentVariable("AV1_BENCH_CONFIGS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries);
            bool withEverything = Environment.GetEnvironmentVariable("AV1_BENCH_EVERYTHING") != "0";
            // the tools: probabilities, restoration, filter intra, edge filter, CDEF
            Av1InterFrameEncoderGpu Make(bool adapt = true, bool restore = true, bool filterIntra = true, bool edge = true, bool cdef = true, int unit = 0)
                => new(acc) { AdaptProbabilities = adapt, Restoration = restore, RestorationUnitSize = unit, FilterIntra = filterIntra, IntraEdgeFilter = edge, Cdef = cdef };
            var configs = new List<(string Name, Func<Av1InterFrameEncoderGpu> Make)>
            {
                ("everything", () => Make()),
                ("as files have it", () => VideoFileEncoderGpu.NewAv1Encoder(acc)),
                ("files with eighths of a pixel", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.HighPrecisionVectors = true; e.InterpolationFilters = false; return e; }),
                ("files with block filters", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.InterpolationFilters = true; e.HighPrecisionVectors = false; return e; }),
                ("files without block filters and eighths", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.InterpolationFilters = e.HighPrecisionVectors = false; return e; }),
                ("fixed probabilities", () => Make(adapt: false)),
                ("no restoration", () => Make(restore: false)),
                ("restoration units of 64", () => Make(unit: 64)),
                ("restoration units of 128", () => Make(unit: 128)),
                ("every restoration set", () => { var e = Make(); e.EveryRestorationSet = true; return e; }),
                ("no filter intra", () => Make(filterIntra: false)),
                ("with real mode prices", () => new(acc) { AdaptProbabilities = true, Restoration = true, FilterIntra = true, IntraEdgeFilter = true, Cdef = true, IntraPrices = true }),
                ("with real mode prices and palettes", () => new(acc) { AdaptProbabilities = true, Restoration = true, FilterIntra = true, IntraEdgeFilter = true, Cdef = true, IntraPrices = true, Palette = true }),
                ("no edge filter", () => Make(edge: false)),
                ("no CDEF", () => Make(cdef: false)),
                ("none of the five", () => Make(false, false, false, false, false)),
                ("with 8x8 blocks", () => Blocks(true, false)),
                ("with large blocks", () => Blocks(false, true)),
                ("with 8x8 and large blocks", () => Blocks(true, true)),
                ("with 8x8 and large blocks and transforms", () => { var e = Blocks(true, true); e.LargeTransforms = true; return e; }),
            };
            // block sizes: off in "everything" until this bench says what they are worth
            Av1InterFrameEncoderGpu Blocks(bool small, bool large) { var e = Make(); e.SmallBlocks = small; e.LargeBlocks = large; return e; }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_SPLITS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                double steps = double.Parse(part, CultureInfo.InvariantCulture);
                configs.Add((FormattableString.Invariant($"8x8 blocks, split steps {steps}"), () => { var e = Blocks(true, false); e.SplitSteps = steps; return e; }));
            }
            foreach (bool intra in new[] { false, true })
                foreach (var part in (Environment.GetEnvironmentVariable(intra ? "AV1_BENCH_INTRADEADZONES" : "AV1_BENCH_DEADZONES") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
                {
                    int[] z = part.Split('/').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                    int zone = Av1ForwardQuantizerGpu.DeadZone(z[0], z[1]);
                    configs.Add(($"8x8 and large blocks, {(intra ? "intra" : "inter")} dead zone {part}", () =>
                    {
                        var e = Blocks(true, true);
                        if (intra) e.IntraDeadZone = zone; else e.InterDeadZone = zone;
                        return e;
                    }));
                }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_DROPS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int divisor = int.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"8x8 and large blocks, drop divisor {divisor}", () => { var e = Blocks(true, true); e.DropLambdaDivisor = divisor; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_FILES") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int[] z = part.Split('/').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                configs.Add(($"files, dead zone {z[0]}/{z[1]}, drop divisor {z[2]}", () =>
                {
                    var e = VideoFileEncoderGpu.NewAv1Encoder(acc);
                    e.InterDeadZone = Av1ForwardQuantizerGpu.DeadZone(z[0], z[1]);
                    e.DropLambdaDivisor = z[2];
                    return e;
                }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_EIGHTHS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int limit = int.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"files, eighths of a pixel below {limit}", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.HighPrecisionVectors = true; e.HighPrecisionLimit = limit; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_FILTERCOSTS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                double divisor = double.Parse(part, CultureInfo.InvariantCulture);
                configs.Add((FormattableString.Invariant($"files, filter cost divisor {divisor}"), () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.InterpolationFilters = true; e.FilterCostDivisor = divisor; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_HALVES") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                double steps = double.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"files, 16x8 and 8x16 {part}", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.RectangularBlocks = true; e.HalvesSteps = steps; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_TRANSFORMED") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                double steps = double.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"files, chosen by transformed differences {part}", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.TransformedCosts = true; e.TransformedSteps = steps; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_OVERLAP") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                double steps = double.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"files, overlapped blocks {part}", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.OverlappedBlocks = true; e.OverlapSteps = steps; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_CDEFSETS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int sets = int.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"files, up to {sets} CDEF strength sets", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.CdefSets = sets; return e; }));
            }
            double[] smoothing = (Environment.GetEnvironmentVariable("AV1_BENCH_SMOOTH") ?? "0/1").Split('/').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
            var plans = new Dictionary<string, (int Group, double[] Steps, double Between)>();   // of the configurations with hidden frames
            // Depend=<pictures ahead>/<strength>/<reach>/<1: the loop filter follows>: quantizers by what later pictures need (VideoDependencyGpu), for all frames; none of the plan's or the key frame's steps then
            var depends = new Dictionary<string, double[]>();
            var averaged = new Dictionary<(string Config, bool Key), double[]>();
            void SetOptions(Av1InterFrameEncoderGpu e, IEnumerable<string> options)
            {
                foreach (string option in options)
                    if (!option.StartsWith("Depend=") && !option.StartsWith("KeySmooth=") && !option.StartsWith("Smooth=")) SetAv1Option(e, option);
            }
            void NoteDependency(string config, IEnumerable<string> options)
            {
                foreach (bool ofKey in new[] { false, true })
                    if (options.FirstOrDefault(o => o.StartsWith(ofKey ? "KeySmooth=" : "Smooth=")) is { } filter)
                        averaged[(config, ofKey)] = filter[(filter.IndexOf('=') + 1)..].Split('/').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                if (options.FirstOrDefault(o => o.StartsWith("Depend=")) is not { } text) return;
                var values = text[7..].Split('/').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToList();
                depends[config] = values.Concat(new double[] { 16, 1, 1, 0 }.Skip(values.Count)).ToArray();
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_AHEAD") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            foreach (string weights in new[] { "" }.Concat((Environment.GetEnvironmentVariable("AV1_BENCH_WEIGHTS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries)))
            foreach (string set in new[] { "" }.Concat((Environment.GetEnvironmentVariable("AV1_BENCH_AHEADSET") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries)))
            {
                double[] z = part.Split('/').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                int levels = (int)z[1];
                if (z.Length != levels + 3) throw new FormatException($"AV1_BENCH_AHEAD: {part} has {z.Length} numbers, {levels} levels need {levels + 3}.");
                string which = Environment.GetEnvironmentVariable("AV1_BENCH_AHEADTOOLS") ?? "0";
                bool tools = which is "1" or "2", all = which == "2";
                string name = $"files, hidden frames {part}{(all ? ", all newer tools" : tools ? ", every newer tool" : "")}{(weights == "" ? "" : $", weighted by distance from {weights}")}{(set == "" ? "" : $", {set}")}";
                plans[name] = ((int)z[0], z[2..^1], z[^1]);
                NoteDependency(name, set.Split('+'));
                configs.Add((name, () =>
                {
                    var e = VideoFileEncoderGpu.NewAv1Encoder(acc);
                    e.FramesAhead = levels;
                    e.CompoundPrediction = true;
                    if (tools) e.TransformTypes = e.RectangularBlocks = e.OverlappedBlocks = e.OlderReference = true;   // (what files have stays on)
                    if (all) e.IntraTypes = e.DualFilters = true;
                    e.OrderHints = Environment.GetEnvironmentVariable("AV1_BENCH_ORDERHINTS") != "0";
                    e.SmoothingStrength = smoothing[1];
                    e.DistanceWeights = weights != "";
                    if (weights != "") e.WeightSteps = double.Parse(weights, CultureInfo.InvariantCulture);
                    SetOptions(e, set.Split('+', StringSplitOptions.RemoveEmptyEntries));
                    return e;
                }));
            }
            double[] quantizerSteps = Enumerable.Range(0, 256).Select(q => (double)Av1DequantTables.AcQuantQtx(q, 0, 8)).ToArray();
            string lag = Environment.GetEnvironmentVariable("AV1_BENCH_LAG") ?? "0";
            bool ladder = Environment.GetEnvironmentVariable("AV1_BENCH_LADDER") == "1";
            if (Environment.GetEnvironmentVariable("AV1_BENCH_NEWER") == "1")
                configs.Add(("files, all newer tools", () =>
                {
                    var e = VideoFileEncoderGpu.NewAv1Encoder(acc);
                    e.OlderReference = e.CompoundPrediction = e.TransformTypes = e.RectangularBlocks = e.OverlappedBlocks = e.IntraTypes = e.DualFilters = true;
                    return e;
                }));
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_SET") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                NoteDependency($"files, {part}", part.Split('+'));
                configs.Add(($"files, {part}", () =>
                {
                    var e = VideoFileEncoderGpu.NewAv1Encoder(acc);
                    SetOptions(e, part.Split('+'));
                    return e;
                }));
            }
            bool everyType = Environment.GetEnvironmentVariable("AV1_BENCH_TYPES") == "1";
            if (everyType) configs.Add(("files, every transform type", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.TransformTypes = true; return e; }));
            if (Environment.GetEnvironmentVariable("AV1_BENCH_DUAL") == "1")
                configs.Add(("files, a filter for each direction", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.DualFilters = true; return e; }));
            if (Environment.GetEnvironmentVariable("AV1_BENCH_INTRATYPES") == "1")
                foreach (bool all in new[] { false, true })
                    configs.Add(($"files, more transform types for {(all ? "every block" : "intra blocks")}", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.IntraTypes = true; e.TransformTypes = all; return e; }));
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_OLDER") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            foreach (bool types in everyType ? new[] { false, true } : new[] { false })
            {
                double[] z = part.Split('/').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                configs.Add(($"files, older reference {part}{(types ? ", every transform type" : "")}", () => { var e = VideoFileEncoderGpu.NewAv1Encoder(acc); e.TransformTypes = types; e.OlderReference = true; e.OlderInterval = (int)z[0]; e.OlderSteps = z[1]; if (z.Length > 2) { e.CompoundPrediction = true; e.CompoundSteps = z[2]; } return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_SPLITBITS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int bits = int.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"8x8 blocks, intra split bits {bits}", () => { var e = Blocks(true, false); e.IntraSplitBits = bits; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_LAMBDAS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int divisor = int.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"lambda divisor {divisor}", () => { var e = Make(); e.IntraLambdaDivisor = divisor; return e; }));
            }
            foreach (var part in (Environment.GetEnvironmentVariable("AV1_BENCH_PRICEDLAMBDAS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int divisor = int.Parse(part, CultureInfo.InvariantCulture);
                configs.Add(($"real prices, 8x8 blocks, lambda divisor {divisor}", () => new(acc)
                {
                    AdaptProbabilities = true, Restoration = true, FilterIntra = true, IntraEdgeFilter = true, Cdef = true, SmallBlocks = true, IntraPrices = true, IntraLambdaDivisor = divisor,
                }));
            }
            using var layouts = new Av1KeyframeEncoderGpu(acc)   // its tile layout only
            {
                TileSizeSuperblocks = int.Parse(Environment.GetEnvironmentVariable("AV1_BENCH_TILE") ?? $"{VideoFileEncoderGpu.Av1TileSuperblocks}", CultureInfo.InvariantCulture),
            };
            foreach (var (name, w, h, clip) in Vp8BenchClips(count, "AV1_BENCH_CLIP"))
            {
                var tiles = layouts.GetTileLayout(w, h);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {w}x{h}, {clip.Count} frames, one key frame, fixed quantizers, {tiles.TileCount} tiles");

                // the yardstick: libaom, one pass, no frames ahead (unless AV1_BENCH_LAG says so), one quantizer for every block; its 0 .. 63 scale is a quarter of the quantizer index
                var reference = new List<(double Bytes, double Psnr)>();
                foreach (int q in quantizers)
                {
                    var obu = FfmpegOracle.EncodeVideoI420(clip, w, h, ".obu", new[] { "-c:v", "libaom-av1", "-crf", $"{q / 4}", "-b:v", "0", "-usage", "good", "-cpu-used", "4",
                        "-lag-in-frames", lag, "-aq-mode", "0", "-aom-params", "deltaq-mode=0", "-g", "9999" }
                        .Concat(ladder ? System.Array.Empty<string>() : new[] { "-qmin", $"{q / 4}", "-qmax", $"{q / 4}" }).ToArray());
                    var shown = FfmpegOracle.DecodeVideoI420(obu, ".obu", w, h);
                    if (shown.Count != clip.Count) throw new Exception($"libaom coded {shown.Count} of {clip.Count} frames");
                    reference.Add((obu.Length, LumaPsnr(clip, shown, w, h)));
                    Console.WriteLine($"[report] libaom crf {q / 4}: {obu.Length} B, luma PSNR {reference[^1].Psnr:F2} dB");
                }

                List<(double Bytes, double Psnr)>? everything = null, everythingKey = null;   // or the first configuration, where that one is left out
                string first = "";
                foreach (double keyStep in (Environment.GetEnvironmentVariable("AV1_BENCH_KEYSTEPS") ?? "1").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(s => double.Parse(s, CultureInfo.InvariantCulture)))
                foreach (var (config, make) in configs)
                {
                    if (config == "everything" ? !withEverything : only.Length > 0 && !only.Any(config.Contains)) continue;
                    var curve = new List<(double Bytes, double Psnr)>();
                    var keyCurve = new List<(double Bytes, double Psnr)>();   // the key frame by itself: what it saves the frames after it may pay for
                    string detail = "";
                    foreach (int q in quantizers)
                    {
                        using var enc = make();
                        bool hides = plans.TryGetValue(config, out var plan);
                        using var dependency = new VideoDependencyGpu(acc);
                        using var smoother = new Av1InterFrameEncoderGpu(acc) { FramesAhead = 1 };
                        using var luma = acc.Allocate1D<byte>(w * h);
                        var order = CodingOrder(clip.Count, hides ? plan.Group : 0, hides ? plan.Steps.Length : 0);
                        int turn = 0;
                        if (depends.TryGetValue(config, out var depend))
                        {
                            (dependency.Strength, dependency.Reach) = (depend[1], depend[2]);
                            await dependency.StartAsync(w, h, 8, (int)depend[0] + 2 * Math.Max(1, hides ? plan.Group : 0) + 2);
                            enc.Superblocks = new Av1SuperblockOptions { Quantizer = dependency.Quantizers, FilterFollowsQuantizer = depend[3] == 1 };
                        }
                        await enc.WarmUpAsync();
                        long bytes = 0, key = 0;
                        var packets = new List<byte[]>();
                        var recon = new byte[clip.Count][];
                        var each = new (int Bytes, string Kind)[clip.Count];
                        var clock = new System.Diagnostics.Stopwatch();
                        async Task CodeAsync(int f, int at, bool smooth = false)
                        {
                            var (y, u, v) = Vp8BenchPlanes(clip[f], w, h);
                            if (depend != null)
                            {
                                var coming = order.Skip(turn++).TakeWhile(c => c.Picture <= f + depend[0]).ToList();
                                if (coming[0].Picture != f) throw new Exception($"The plan has picture {coming[0].Picture} where {f} is coded.");
                                foreach (int n in coming.SelectMany(c => new[] { c.Picture, c.First, c.Second }).Where(n => n >= 0).Distinct())
                                    if (!dependency.Holds(n))
                                    {
                                        await acc.SynchronizeAsync();
                                        luma.View.CopyFromCPU(Vp8BenchPlanes(clip[n], w, h).Y);
                                        dependency.Load(n, luma.View);
                                    }
                                clock.Start();
                                at = await dependency.QuantizersAsync(coming, q, quantizerSteps);
                                each[f].Kind += $" at {at}";
                            }
                            clock.Start();
                            if (averaged.TryGetValue((config, f == 0), out var filter) && (f == 0 | each[f].Kind.StartsWith("a0")))
                            {
                                smoother.SmoothingWidth = filter[1];
                                (y, u, v) = await smoother.SmoothAsync(n => Vp8BenchPlanes(clip[n], w, h), f,
                                    Enumerable.Range(1, (int)filter[0]).SelectMany(d => new[] { f - d, f + d }).Where(n => n >= 0 && n < clip.Count).ToList(), w, h, q, tiles);
                            }
                            else if (smooth) (y, u, v) = await enc.SmoothAsync(n => Vp8BenchPlanes(clip[n], w, h), f,
                                Enumerable.Range(1, (int)smoothing[0]).SelectMany(d => new[] { f - d, f + d }).Where(n => n >= 0 && n < clip.Count).ToList(), w, h, at, tiles);
                            var packet = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, keyStep == 1 | depend != null ? at : Av1FramesAhead.AtRatio(quantizerSteps, at, keyStep), tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, at, tiles);
                            clock.Stop();
                            if (f == 0) key = packet.Length;
                            packets.Add(packet);
                            if (Environment.GetEnvironmentVariable("AV1_BENCH_DUMP") is { Length: > 0 } folder)   // the film so far, for libaom's inspect
                            {
                                using var ivf = new MemoryStream();
                                var writer = new SpawnDev.Codecs.Container.Ivf.IvfWriter(ivf, "AV01", w, h);
                                for (int n = 0; n < packets.Count; n++) writer.WriteFrame(packets[n], n);
                                writer.Finish();
                                File.WriteAllBytes(Path.Combine(folder, $"{Path.GetFileNameWithoutExtension(Environment.GetEnvironmentVariable("AV1_BENCH_CLIP") ?? "clip")}_{string.Concat(config.Where(char.IsLetterOrDigit))}_{q}.ivf"), ivf.ToArray());
                            }
                            bytes += packet.Length;
                            each[f].Bytes += packet.Length;
                            recon[f] = await enc.ReadReconAsync();
                        }
                        var waiting = new List<int>();   // pictures that were coded ahead, the nearest last
                        for (int f = 0; f < clip.Count; f++)
                        {
                            for (int next; hides && f > 0 && (next = Av1FramesAhead.Next(waiting, f, plan.Steps.Length, Math.Min(f - 1 + plan.Group, clip.Count - 1))) >= 0; waiting.Add(next))
                            {
                                enc.CodeAhead = next - f;
                                each[next].Kind = $"a{waiting.Count}";
                                await CodeAsync(next, Av1FramesAhead.AtRatio(quantizerSteps, q, plan.Steps[waiting.Count]), smooth: smoothing[0] > 0 && waiting.Count == 0);
                                enc.CodeAhead = null;
                            }
                            if (waiting.Count > 0 && waiting[^1] == f)
                            {
                                int says = enc.ShowAhead().Length;
                                bytes += says;
                                each[f].Bytes += says;
                                waiting.RemoveAt(waiting.Count - 1);
                            }
                            else
                            {
                                each[f].Kind = f == 0 ? "key" : waiting.Count > 0 ? "b" : "p";
                                await CodeAsync(f, waiting.Count > 0 ? Av1FramesAhead.AtRatio(quantizerSteps, q, plan.Between) : q);
                            }
                        }
                        curve.Add((bytes, LumaPsnr(clip, recon.ToList(), w, h)));
                        if (Environment.GetEnvironmentVariable("AV1_BENCH_EACH") == "1")
                            Console.WriteLine($"[report] each frame, {config}, q {q}: " + string.Join(" | ", each.Select((e, f) => FormattableString.Invariant($"{f} {e.Kind} {e.Bytes} B {LumaPsnr(clip.Skip(f).Take(1).ToList(), recon.Skip(f).Take(1).ToList(), w, h):F2}"))));
                        keyCurve.Add((key, LumaPsnr(clip.Take(1).ToList(), recon.Take(1).ToList(), w, h)));
                        detail += $"; q {q}: {bytes} B (key {key}), {curve[^1].Psnr:F3} dB, {clock.Elapsed.TotalMilliseconds / clip.Count:F0} ms a frame";
                    }
                    string shownAs = keyStep == 1 ? config : FormattableString.Invariant($"{config}, key frame's step {keyStep}");
                    if (everything == null) first = shownAs == "everything" ? "every tool" : shownAs;
                    everything ??= curve;
                    everythingKey ??= keyCurve;
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {shownAs}: BD-rate {BdRate(everything, curve):+0.0;-0.0;0.0} % against {first} (the key frame alone {BdRate(everythingKey, keyCurve):+0.0;-0.0;0.0} %), " +
                        $"{BdRate(reference, curve):+0.0;-0.0;0.0} % against libaom{detail}");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The pictures of a film in the order they are coded, with those each is predicted from (-1: none): the picture before, and with <paramref name="levels"/> of hidden frames in groups of <paramref name="group"/> the next one that waits.</summary>
    private static List<(int Picture, int First, int Second)> CodingOrder(int count, int group, int levels)
    {
        var order = new List<(int, int, int)>();
        var waiting = new List<int>();
        for (int f = 0; f < count; f++)
        {
            for (int next; levels > 0 && f > 0 && (next = Av1FramesAhead.Next(waiting, f, levels, Math.Min(f - 1 + group, count - 1))) >= 0; waiting.Add(next)) order.Add((next, f - 1, waiting.Count > 0 ? waiting[^1] : -1));
            if (waiting.Count > 0 && waiting[^1] == f) waiting.RemoveAt(waiting.Count - 1);
            else order.Add((f, f - 1, waiting.Count > 0 ? waiting[^1] : -1));
        }
        return order;
    }

    /// <summary>Sets one of the encoder's options by its name: <c>IntraLambdaDivisor=16</c>, <c>IntraDeadZone=80/48</c>, <c>Cdef=0</c>.</summary>
    private static void SetAv1Option(Av1InterFrameEncoderGpu encoder, string option)
    {
        const BindingFlags any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        string[] parts = option.Split('=');
        if (parts.Length != 2) throw new FormatException($"AV1_BENCH_SET: {option} is not name=value.");
        string name = parts[0].Trim(), text = parts[1].Trim();
        FieldInfo? field = typeof(Av1InterFrameEncoderGpu).GetField(name, any);
        PropertyInfo? property = field == null ? typeof(Av1InterFrameEncoderGpu).GetProperty(name, any) : null;
        Type type = field?.FieldType ?? property?.PropertyType ?? throw new ArgumentException($"AV1_BENCH_SET: the encoder has no option {name}.");
        type = Nullable.GetUnderlyingType(type) ?? type;
        int[]? zone = text.Contains('/') ? text.Split('/').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray() : null;
        object value = type == typeof(bool) ? text == "1" : zone != null ? Av1ForwardQuantizerGpu.DeadZone(zone[0], zone[1]) : Convert.ChangeType(text, type, CultureInfo.InvariantCulture);
        field?.SetValue(encoder, value);
        property?.SetValue(encoder, value);
    }
}

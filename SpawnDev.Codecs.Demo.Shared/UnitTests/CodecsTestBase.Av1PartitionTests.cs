// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Block sizes in the AV1 encoder (Plans/PLAN-Encoders-Full-Coverage.md, M7e-3), each option off and on: 16x16 positions as four 8x8 blocks, with motion
// vectors or intra modes of their own; blocks of one vector without coefficients as one block of up to 64x64, and with coefficients, of transforms as
// large. Every decoder must get the encoder's
// reconstruction, every size must occur, and at the same quantizer the frames must take fewer bytes at no more error.

using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Squares of 21 pixels with a texture of their own, one every <paramref name="every"/> pixels, moving by (-3, 2) pixels a frame over a background that
    /// is a smooth picture: panning by (2.25, -1.5), or still.
    /// </summary>
    private static byte[] Av1MovingSquares(int w, int h, double scale, int f, int every, bool still)
    {
        byte[] plane = Av1SmoothPan(w, h, scale, still ? 0 : f);
        double size = 21 / scale, step = every / scale;
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double inX = (c + 3 * f / scale + 1000 * step) % step, inY = (r - 2 * f / scale + 1000 * step) % step;
                if (inX < size && inY < size)
                    plane[r * w + c] = (byte)Math.Clamp(128 + 60 * Math.Sin(inX * scale * 0.9) + 50 * Math.Cos(inY * scale * 0.7 + inX * scale * 0.4), 0, 255);
            }
        return plane;
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_SmallBlocks_CodeLess()
        => Av1BlockSizesAsync("8x8 blocks", every: 56, still: false, (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = on },
            enc => enc.CountPositionsAsync(), new[] { "inter positions whole", "inter split", "intra whole", "intra split" }, new[] { 1, 3 }, keyBytes: 1, interBytes: 0.98);   // a key frame at q140 gains mostly in error: 1.7 % fewer bytes, 14 % less

    /// <summary>
    /// A cell of 8x8 pixels that asks for four 4x4 blocks: lines across, lines down, a slope, and lower right the lines down again, which the block above predicts
    /// exactly: that last block has no coefficients (chroma is flat). The strengths differ from cell to cell.
    /// </summary>
    private static int Av1QuarteredCell(int r, int c)
    {
        int cell = (r >> 3) * 31 + (c >> 3) * 17, x = c & 3, line = (cell % 7 + 5) * 6;
        if ((r & 4) == 0) return 128 + ((c & 4) == 0 ? (r & 1) == 0 ? line : -line : (x & 1) == 0 ? -line : line);
        return (c & 4) != 0 ? 128 + ((x & 1) == 0 ? -line : line) : 90 + (x + (r & 3)) * (8 + cell % 5);
    }

    /// <summary>Such cells all over: in key frames the last of four 4x4 blocks without coefficients.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Av1QuarteredCells(int w, int h, int f)
    {
        var y = new byte[w * h];
        for (int r = 0; r < h; r++) for (int c = 0; c < w; c++) y[r * w + c] = (byte)Av1QuarteredCell(r + f * 8, c);
        return Av1FlatChroma(y, w, h);
    }

    /// <summary>A still, smooth ground on which such cells appear, four together, more in every frame: four 4x4 blocks beside inter blocks.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Av1CellsAppear(int w, int h, int f)
    {
        var y = Av1SmoothPan(w, h, 0.2, 0);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
                if ((r & 63) is >= 16 and < 32 && (c & 63) is >= 32 and < 48 && ((r >> 6) * 2 + (c >> 6)) % 3 < f) y[r * w + c] = (byte)Av1QuarteredCell(r, c);
        return Av1FlatChroma(y, w, h);
    }

    private static (byte[] Y, byte[] U, byte[] V) Av1FlatChroma(byte[] y, int w, int h)
    {
        int size = ((w + 1) / 2) * ((h + 1) / 2);
        return (y, Enumerable.Repeat((byte)120, size).ToArray(), Enumerable.Repeat((byte)134, size).ToArray());
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_Intra4x4_CodesLess()
        => Av1BlockSizesAsync("4x4 intra blocks", every: 56, still: false,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, FilterIntra = true, IntraEdgeFilter = true, IntraPrices = true, Intra4x4 = on },
            enc => enc.CountIntra4x4Async(), new[] { "intra 8x8", "four 4x4", "with chroma from luma", "with filter intra", "last skipped", "last coded", "beside inter", "beside a larger one", "at the edge" },
            new[] { 1, 2, 3, 4, 5, 6, 7, 8 }, keyBytes: 1, interBytes: 1, lambdaDivisor: Av1InterFrameEncoderGpu.DefaultIntraLambdaDivisor,
            more: new (int, int, int, string, Func<int, int, int, (byte[], byte[], byte[])>)[] { (352, 288, 60, "quartered cells", Av1QuarteredCells), (352, 288, 100, "cells that appear", Av1CellsAppear) });

    /// <summary>An intra wave as several launches (<see cref="Av1InterFrameEncoderGpu.IntraStepByStep"/>) makes the choices of one launch: the same file.</summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_Intra4x4_StepByStep_GivesTheSameFile()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            const int w = 354, h = 290, q = 80;               // 8x8 blocks at the right and lower edge
            var tiles = key.GetTileLayout(w, h);
            foreach (var (below8, halves, strips) in new[] { (true, false, false), (true, true, false), (false, false, false), (true, true, true), (false, false, true) })
            {
                var files = new List<byte[]>[2];
                for (int steps = 0; steps < 2; steps++)
                {
                    using var enc = new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, FilterIntra = true, IntraPrices = true, Intra4x4 = below8, IntraRectangles = halves, IntraStrips = strips, IntraThrees = strips, IntraStepByStep = steps != 0 };
                    files[steps] = new List<byte[]>();
                    for (int f = 0; f < 2; f++)
                    {
                        byte[] y = Av1MovingSquares(w, h, 1, f, 56, false), u = Av1MovingSquares(w / 2, h / 2, 2, f, 56, false), v = Av1SmoothPan(w / 2, h / 2, 2, f + 40);
                        files[steps].Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                    }
                }
                for (int f = 0; f < 2; f++) True(files[0][f].AsSpan().SequenceEqual(files[1][f]), $"4x4 blocks {below8}, 16x8 and 8x16 {halves}, narrower {strips}, frame {f}: {files[1][f].Length} bytes step by step, {files[0][f].Length} in one launch, or others");
                Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 {w}x{h} q{q}, 4x4 intra blocks {below8}, 16x8 and 8x16 {halves}, narrower {strips}: {files[0][0].Length} / {files[0][1].Length} B, the same step by step");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeBlocks_CodeLess()
        => Av1BlockSizesAsync("32x32 and 64x64 blocks", every: 200, still: true,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, DropLambdaDivisor = 16, LargeBlocks = on },
            enc => enc.CountBlocksAsync(), new[] { "8x8", "16x16", "32x32", "64x64" }, new[] { 2, 3 }, keyBytes: 1, interBytes: 0.99);   // the squares take most of the bytes: 2 to 3 % fewer in all

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LargeTransforms_CodeLess()
        => Av1BlockSizesAsync("32x32 and 64x64 transforms", every: 200, still: false,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, DropLambdaDivisor = 16, LargeBlocks = true, LargeTransforms = on },
            enc => enc.CountCodedBlocksAsync(), new[] { "coded 8x8", "16x16", "32x32", "64x64" }, new[] { 2, 3 }, keyBytes: 1, interBytes: 1, lambdaDivisor: 16);

    /// <summary>
    /// What the choice of large transforms promises, against what the frame then has: the first inter frame is coded from the same reference with them and without, so
    /// its bits and its squared error differ only by them. The choice lowers squared error + lambda * bits, so that sum has to fall (without the filters, which
    /// change the error after the choice; with them it is reported). The error it promises without filters is the frame's own, where no intra block predicts from
    /// these and the blocks lie in the picture. The bits by kind of symbol show what it does not see.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_LargeTransforms_CostWhatTheChoiceSays()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 60), (352, 288, 140), (834, 470, 100) })
                foreach (bool filters in new[] { false, true })
                {
                    int cw = (w + 1) / 2, ch = (h + 1) / 2;
                    var tiles = key.GetTileLayout(w, h);
                    var bits = new long[2];
                    var error = new long[2];
                    var choices = new List<int[]>();
                    var kinds = new Dictionary<string, double>[2];
                    int intra = 0;
                    for (int on = 0; on < 2; on++)
                    {
                        using var enc = new Av1InterFrameEncoderGpu(acc)
                        {
                            Cdef = filters, LoopFilterLevel = filters ? null : 0, AdaptProbabilities = true, SmallBlocks = true, DropLambdaDivisor = 16, LargeBlocks = true,
                            LargeTransforms = on != 0,
                        };
                        for (int f = 0; f < 2; f++)
                        {
                            byte[] y = Av1MovingSquares(w, h, 1, f, 200, false), u = Av1MovingSquares(cw, ch, 2, f, 200, false), v = Av1SmoothPan(cw, ch, 2, f + 40);
                            if (f == 0)
                            {
                                await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles);
                                continue;
                            }
                            if (on != 0) enc.LargeChoices = choices;
                            enc.TileSymbols = new();
                            bits[on] = 8L * (await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).Length;
                            kinds[on] = Av1BitsByKind(enc.TileSymbols);
                            intra = enc.LastIntraPositions;
                            byte[] recon = await enc.ReadReconAsync(), source = y.Concat(u).Concat(v).ToArray();
                            for (int i = 0; i < source.Length; i++) error[on] += (source[i] - recon[i]) * (source[i] - recon[i]);
                        }
                    }
                    int step = Av1DequantTables.AcLookup8[q];
                    double lambda = Math.Max(1, step * step / 16) / 64.0;   // a sample's squared error a bit
                    double saidBits = choices.Sum(c => (c[0] - c[1]) / 512.0), saidError = choices.Sum(c => (double)(c[3] - c[2]));
                    double realBits = bits[1] - bits[0], realError = error[1] - error[0];
                    double said = saidError + lambda * saidBits, real = realError + lambda * realBits, saidSide = choices.Sum(c => (c[4] - c[5]) / 512.0);
                    var differences = kinds[0].Keys.Union(kinds[1].Keys).Select(k => (Kind: k, Bits: kinds[1].GetValueOrDefault(k) - kinds[0].GetValueOrDefault(k)))
                        .Where(d => Math.Abs(d.Bits) >= 0.5).OrderByDescending(d => Math.Abs(d.Bits));
                    string name = $"{w}x{h} q{q}, filters {filters}";
                    Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 large transforms, {name}, first inter frame, {choices.Count} blocks chosen, lambda {lambda:F1}: "
                        + $"off {bits[0]} bits, squared error {error[0]}; with them, said {saidBits:+0;-0;0} bits, error {saidError:+0;-0;0}, cost {said:+0;-0;0}; "
                        + $"real {realBits:+0;-0;0} bits, error {realError:+0;-0;0}, cost {real:+0;-0;0}; {intra} intra positions; "
                        + $"said besides coefficients {saidSide:+0.0;-0.0;0}; symbols {kinds[1].Values.Sum() - kinds[0].Values.Sum():+0.0;-0.0;0}: "
                        + string.Join(", ", differences.Select(d => $"{d.Kind} {d.Bits:+0.0;-0.0}")));
                    if (!filters && w == 352 && intra == 0 && saidError != realError) failures.Add($"{name}: the choice said an error of {saidError:+0;-0;0}, the frame has {realError:+0;-0;0}");
                    if (choices.Count == 0) failures.Add($"{name}: no block was chosen, the test needs some");
                    if (!filters && real > 0) failures.Add($"{name}: squared error + {lambda:F1} a bit rises by {real:F0} with large transforms, the choice said {said:F0}");
                }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The bits of a frame's symbols (<see cref="Av1InterFrameEncoderGpu.TileSymbols"/>) by the CDFs they are coded with, which adapt as the range coder's do.</summary>
    private static Dictionary<string, double> Av1BitsByKind(List<List<int>> symbols)
    {
        var names = typeof(Av1ContextLayout).GetFields(System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic)
            .Where(f => f.IsLiteral && f.Name != "Size" && !f.Name.EndsWith("Len")).Select(f => (At: (int)f.GetRawConstantValue()!, f.Name)).OrderBy(f => f.At).ToArray();
        var bits = new Dictionary<string, double>();
        foreach (var tile in symbols.Skip(1))
        {
            int[] cdfs = symbols[0].ToArray();
            int Part(int at, int s) => (s > 0 ? cdfs[at + s - 1] : 32768) - cdfs[at + s];
            foreach (int entry in tile)
            {
                string kind = "raw";
                double cost = (entry >> 24) & 31;
                if (entry >= 0)
                {
                    int cdf = entry & 0x3FFF, s = (entry >> 14) & 15, count = (entry >> 18) & 31, edge = (entry >> 23) & 3, own = edge == 1 ? 1 : 0;
                    kind = names.Last(f => f.At <= cdf).Name;
                    int part = edge == 0 ? Part(cdf, s) : Part(cdf, 3) + Part(cdf, 4) + Part(cdf, 6) + Part(cdf, 1 + own) + Part(cdf, 5 + own * 2) + Part(cdf, 8 + own);
                    cost = -Math.Log2(Math.Max(part, 1) / 32768.0);
                    if (edge == 0)
                    {
                        int seen = cdfs[cdf + count], rate = 4 + (seen >> 4) + (count > 3 ? 1 : 0);
                        for (int i = 0; i < count - 1; i++) cdfs[cdf + i] += i < s ? (32768 - cdfs[cdf + i]) >> rate : -(cdfs[cdf + i] >> rate);
                        if (seen < 32) cdfs[cdf + count]++;
                    }
                }
                bits[kind] = bits.GetValueOrDefault(kind) + cost;
            }
        }
        return bits;
    }

    /// <summary>One block or four by their real prices.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_ShapePrices_DecodesToTheReconstruction()
        => Av1ChoiceAsync("one block or four by their real prices", Av1AreasSample, (enc, on) => { enc.SmallBlocks = true; enc.ShapePrices = on; }, async enc => (await enc.CountShapesAsync()).Take(2).ToArray(), 1);

    /// <summary>The same with blocks of 16x8 and 8x16, of which 4:2:2 has only the first, where no two blocks move alike.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_ShapePrices_WithRectangularBlocks()
        => Av1ChoiceAsync("every shape by its real price", Av1TurningSample, (enc, on) => { enc.SmallBlocks = enc.RectangularBlocks = true; enc.ShapePrices = on; },
            async enc => { int[] n = await enc.CountShapesAsync(); return new[] { n[0], n[1], n[2] + n[3] }; }, 1);

    /// <summary>Vectors by their real prices, where all blocks move alike but for noise: many take a neighbour's vector, whose residual is no worse.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_VectorPrices_DecodesToTheReconstruction()
        => Av1ChoiceAsync("vectors by their real prices", Av1NoisySample, (enc, on) => enc.VectorPrices = on, async enc => new[] { await enc.CountVectorChoicesAsync() }, 1.01);

    /// <summary>The same where no two blocks move alike.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_VectorPrices_TurningPicture()
        => Av1ChoiceAsync("vectors by their real prices, a turning picture", Av1TurningSample, (enc, on) => enc.VectorPrices = on, async enc => new[] { await enc.CountVectorChoicesAsync() }, 1.01);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_EveryPredictor_CodesLess()
        => Av1BlockSizesAsync("every vector predictor", every: 56, still: false,   // as many vectors as the small blocks' clip has
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, DropLambdaDivisor = 16, EveryPredictor = on },
            enc => enc.CountPredictorsAsync(), new[] { "first", "second", "third" }, new[] { 1, 2 }, keyBytes: 1, interBytes: 1);

    /// <summary>
    /// Encodes a key frame, three inter frames and a repeated one with an option off and on. <paramref name="count"/>: the last frame's blocks by
    /// <paramref name="kinds"/>, all of which must occur with it in one of the clips, and those of <paramref name="optional"/> not without it. <paramref name="keyBytes"/>,
    /// <paramref name="interBytes"/>: the most the frames may take of what they take without it. <paramref name="lambdaDivisor"/>: for an option that weighs squared
    /// error against bits (lambda the squared AC step over this, as DropLambdaDivisor): inter frames may take more where that sum still falls. 0: never.
    /// <paramref name="moreBytes"/>: <paramref name="interBytes"/> of the clips <paramref name="more"/>, if it is not 0.
    /// </summary>
    private async Task Av1BlockSizesAsync(string option, int every, bool still, Func<Accelerator, bool, Av1InterFrameEncoderGpu> make,
        Func<Av1InterFrameEncoderGpu, Task<int[]>> count, string[] kinds, int[] optional, double keyBytes, double interBytes, int lambdaDivisor = 0,
        (int W, int H, int Q, string Name, Func<int, int, int, (byte[] Y, byte[] U, byte[] V)> Picture)[]? more = null, double moreBytes = 0)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            var failures = new List<string>();
            var ever = new int[kinds.Length];   // over all clips: which of them a clip has is the encoder's choice
            const int frames = 4;
            // whole positions and 8x8 blocks at the edges, several tiles, a picture smaller than a superblock, a single pixel
            (byte[] Y, byte[] U, byte[] V) Squares(int w, int h, int f)
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                return (Av1MovingSquares(w, h, 1, f, every, still), Av1MovingSquares(cw, ch, 2, f, every, still), Av1SmoothPan(cw, ch, 2, still ? 40 : f + 40));
            }
            var clips = new[] { (352, 288, 60), (352, 288, 140), (834, 470, 100), (17, 33, 48), (1, 1, 48) }
                .Select(x => (x.Item1, x.Item2, x.Item3, "", (Func<int, int, int, (byte[] Y, byte[] U, byte[] V)>)Squares)).Concat(more ?? []);
            foreach (var (w, h, q, picture, frame) in clips)
            {
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q}, {tiles.TileCount} tiles" + (picture == "" ? "" : $", {picture}");
                // [option, key frame / inter frames / repeated frame]
                var bytes = new int[2, 3];
                var error = new double[2, 2];
                var cost = new double[2, 2];   // of the key frame and of the inter frames: squared error of all planes + lambda * bits
                int step = Av1DequantTables.AcLookup8[q];
                double lambda = lambdaDivisor == 0 ? 0 : Math.Max(1, step * step / lambdaDivisor) / 64.0;
                var found = new int[kinds.Length];
                for (int on = 0; on < 2; on++)
                {
                    using var enc = make(acc, on != 0);
                    using var dec = new Av1DecoderGpu(acc);
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    for (int f = 0; f < frames; f++)
                    {
                        var (y, u, v) = frame(w, h, f);
                        units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                        recons.Add(await enc.ReadReconAsync());
                        int kind = f == 0 ? 0 : 1;
                        bytes[on, kind] += units[f].Length;
                        error[on, kind] += LumaMae(recons[f], y, w, h) / (f == 0 ? 1 : frames - 1);
                        byte[] source = y.Concat(u).Concat(v).ToArray();
                        long squares = 0;
                        for (int i = 0; i < source.Length; i++) squares += (source[i] - recons[f][i]) * (source[i] - recons[f][i]);
                        cost[on, kind] += squares + lambda * 8 * units[f].Length;
                        int[] n = await count(enc);
                        if (on == 0) foreach (int k in optional) if (n[k] != 0) failures.Add($"{name}, frame {f}: {n[k]} {kinds[k]} with the option off");
                        if (on != 0) for (int k = 0; k < kinds.Length; k++) found[k] += n[k];
                    }
                    units.Add(await enc.EncodeRepeatFrameAsync(w, h, q, tiles));
                    recons.Add(recons[^1]);
                    bytes[on, 2] = units[^1].Length;
                    for (int f = 0; f < units.Count; f++)
                    {
                        var decoded = await dec.DecodePacketAsync(units[f]);
                        if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f]))
                            failures.Add($"{name}, {option} {on != 0}, frame {f}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != units.Count) failures.Add($"{name}, {option} {on != 0}: ffmpeg decodes {decoded.Count} of {units.Count} frames");
                        for (int f = 0; f < decoded.Count; f++)
                            if (!decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{name}, {option} {on != 0}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 {name}, {option}, key frame / {frames - 1} inter frames / repeated frame: "
                    + $"off {bytes[0, 0]} / {bytes[0, 1]} / {bytes[0, 2]} B, luma MAE {error[0, 0]:F3} / {error[0, 1]:F3}; "
                    + $"on {bytes[1, 0]} / {bytes[1, 1]} / {bytes[1, 2]} B, {error[1, 0]:F3} / {error[1, 1]:F3}; "
                    + string.Join(", ", kinds.Select((k, i) => $"{k} {found[i]}")) + $"; ffmpeg {FfmpegOracle.IsAvailable()}"
                    + (lambdaDivisor == 0 ? "" : $"; squared error + {lambda:F1} a bit {cost[0, 0]:F0} -> {cost[1, 0]:F0} / {cost[0, 1]:F0} -> {cost[1, 1]:F0}"));
                if (w < 100) continue;
                for (int k = 0; k < kinds.Length; k++) ever[k] += found[k];
                foreach (int kind in new[] { 0, 1 })
                {
                    string what = kind == 0 ? "key frame" : "inter frames";
                    // each frame's choice is its own, and prices coefficients about 8 bits a block too low (2026-12-23): the sum over the frames may rise by 0.1 %
                    if (lambdaDivisor != 0 ? cost[1, kind] > cost[0, kind] * 1.001 : bytes[1, kind] > bytes[0, kind] * (kind == 0 ? keyBytes : picture != "" & moreBytes != 0 ? moreBytes : interBytes))
                        failures.Add($"{name}, {what}: {bytes[1, kind]} bytes with {option}, {bytes[0, kind]} without" + (lambdaDivisor == 0 ? "" : $", error and bits cost {cost[1, kind]:F0} / {cost[0, kind]:F0}"));
                    // more error only for bytes that a coarser quantizer would not save as cheaply: from q60 to q140 the 352x288 clip's error grows as its bytes fall
                    // (bytes ^ -1.06), so an option that is worth it lowers their product
                    if (error[1, kind] > error[0, kind] * 1.02 && error[1, kind] * bytes[1, kind] > error[0, kind] * bytes[0, kind])
                        failures.Add($"{name}, {what}: a luma error of {error[1, kind]:F3} with {option}, {error[0, kind]:F3} without");
                }
            }
            for (int k = 0; k < kinds.Length; k++) if (ever[k] == 0) failures.Add($"no {kinds[k]} in any clip, the test needs some");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

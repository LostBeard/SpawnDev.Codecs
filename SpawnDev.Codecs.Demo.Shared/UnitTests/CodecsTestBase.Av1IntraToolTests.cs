// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Filter intra, the intra edge filter, palettes, loop restoration and adapting probabilities in the AV1 encoder (Plans/PLAN-Encoders-Full-Coverage.md), each off and on. Filter intra: rings,
// whose edges bend inside a block, so no straight direction predicts them. The edge filter: stripes in many directions with noise on them, which
// the directional modes otherwise carry into the block. The whole picture is like that on the first key frame; on the inter frame an object like
// that appears on a panning background, so intra blocks of inter frames use the tool as well. Loop restoration: squares of both kinds, in colour too;
// it is there to lower the error, so it may cost a few bytes but not one bit of quality. Adapting probabilities: the same pictures in fewer bytes. The other tools are measured with
// probabilities that adapt, as in files: with fixed ones filter intra cost up to 1.3 % more bytes in inter frames (every DC block codes the flag). Every decoder must get the encoder's
// reconstruction, the tool must really be used, and at the same quantizer the frames must not cost more than without it.

using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Rings around several centres, 11 to 23 pixels from one to the next, over a slow change of brightness.</summary>
    private static byte FilterIntraPicture(int x, int y)
    {
        int cx = x / 96 * 96 + 40, cy = y / 96 * 96 + 52;
        double r = Math.Sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)), period = 11 + (x / 96 + y / 96 * 3) % 4 * 4;
        return (byte)Math.Clamp(128 + 70 * Math.Sin(r * 2 * Math.PI / period) + 30 * Math.Sin(x / 41.0) * Math.Cos(y / 29.0), 0, 255);
    }

    /// <summary>Stripes of a direction and period of its own in every 64x64 square, with noise of up to 12 either way.</summary>
    private static byte EdgeFilterPicture(int x, int y)
    {
        int k = x / 64 + y / 64 * 5;
        double angle = k * 0.37 + 0.2, across = x * Math.Cos(angle) + y * Math.Sin(angle);
        uint h = (uint)x * 374761393u + (uint)y * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        return (byte)Math.Clamp(128 + 80 * Math.Sin(across * 2 * Math.PI / (14 + k % 3 * 9)) + (int)((h ^ (h >> 16)) % 25) - 12, 0, 255);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FilterIntra_CodesNoMore()
        => Av1IntraToolAsync("filter intra", FilterIntraPicture, (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, FilterIntra = on },
            enc => enc.CountFilterIntraCellsAsync(), new[] { "DC", "V", "H", "D157", "PAETH" }, countsTheTool: true);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraEdgeFilter_CodesNoMore()
        => Av1IntraToolAsync("intra edge filter", EdgeFilterPicture, (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, IntraEdgeFilter = on },
            enc => enc.CountDirectionalCellsAsync(), new[] { "from above", "from both sides", "straight", "from below left" }, countsTheTool: false);

    /// <summary>The modes at their real prices: fewer bytes at the same quality. (Bytes times error: at a coarser quantizer one falls about as fast as the other grows.)</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_IntraPrices_CodesFewerBytes()
        => Av1IntraToolAsync("real prices of the intra modes", RestorationPicture,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, FilterIntra = true, IntraEdgeFilter = true, IntraPrices = on },
            enc => enc.CountDirectionalCellsAsync(), new[] { "from above", "from both sides", "straight", "from below left" }, countsTheTool: false,
            chroma: (x, y) => RestorationPicture(x * 2, y * 2), moreOfBoth: 1.01);

    /// <summary>Stripes that fall by 5 to 29 degrees towards the left, a direction, period and phase of its own in every 64x64 square of every frame, with a little noise.</summary>
    private static int Av1BelowLeftSample(int w, int x, int y, int f, int most)
    {
        int k = x / 64 + y / 64 * 5 + 7 * f;
        double down = (5 + k % 5 * 6) * Math.PI / 180, across = y * Math.Cos(down) + x * Math.Sin(down);
        uint hash = ((uint)x * 374761393u + (uint)y * 668265263u + (uint)f * 2246822519u) * 1274126177u;
        return Math.Clamp((int)Math.Round((128 + 90 * Math.Sin(across * 2 * Math.PI / (9 + k % 3 * 5) + k) + (int)((hash ^ (hash >> 15)) % 9) - 4) * most / 255), 0, most);
    }

    /// <summary>The directions past 180 degrees, whose pixels lie below left of the block: every frame is a new picture, so inter frames have intra blocks, too.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_DirectionsFromBelowLeft_DecodeToTheReconstruction()
        => Av1ChoiceAsync("directions from below left", Av1BelowLeftSample, (enc, on) => enc.BelowLeft = on, async enc => new[] { (await enc.CountDirectionalCellsAsync())[3] }, 1);

    /// <summary>Levels that are not worth their bits are left out: key frames get cheaper by it at the same quality (bytes times error, as above).</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_TrimmedLevels_KeyFramesCodeLess()
        => Av1IntraToolAsync("trimmed levels", RestorationPicture,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, Intra4x4 = true, FilterIntra = true, IntraEdgeFilter = true, IntraPrices = true,
                Palette = true, IntraTrim = on, InterTrim = on },
            enc => enc.CountDirectionalCellsAsync(), new[] { "from above", "from both sides", "straight", "from below left" }, countsTheTool: false,
            chroma: (x, y) => RestorationPicture(x * 2, y * 2), moreOfBoth: 1);

    /// <summary>The same in inter frames, every format, both decoders.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_TrimmedLevels_DecodeToTheReconstruction()
        => Av1ChoiceAsync("trimmed levels", Av1NoisySample, (enc, on) => enc.IntraTrim = enc.InterTrim = on, async enc => new[] { (await enc.CountCodedBlocksAsync()).Sum() }, 1);

    /// <summary>
    /// A screen: windows of 64x64 pixels with text-like dots, in two to eight colours of their own; every fourth window has a dithered slope of more colours.
    /// </summary>
    private static byte PalettePicture(int x, int y)
    {
        int k = x / 64 + y / 64 * 5, colors = 2 + k % 7;
        uint h = (uint)(x / 2) * 374761393u + (uint)y * 668265263u + (uint)k * 2246822519u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h ^= h >> 16;
        if (k % 4 == 3) return (byte)(40 + x % 64 * 2 + h % 2 * 30);
        // most of a window is its first colour, as paper is
        int color = h % 5 < 3 ? 0 : (int)(h / 5 % (uint)colors);
        return (byte)(16 + (k * 37 + color * 29) % 224);
    }

    /// <summary>Three colours in dots of 2x2 pixels that do not follow the luma; the same dots in U and V, whose pictures are 64 pixels apart.</summary>
    private static byte PaletteColors(int x, int y)
    {
        uint h = (uint)(x % 64 / 2) * 2654435761u + (uint)(y / 2) * 3266489917u;
        h = (h ^ (h >> 15)) * 2246822519u;
        return (byte)(70 + (h ^ (h >> 13)) % 3 * 55);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_Palette_CodesNoMore()
        => Av1IntraToolAsync("palettes", PalettePicture,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, SmallBlocks = true, FilterIntra = true, IntraPrices = true, Palette = on },
            enc => enc.CountPalettesAsync(),
            new[] { "2 colours", "3", "4", "5", "6", "7", "8", "chroma", "16x16 blocks", "8x8 blocks", "with a neighbour's colour" }, countsTheTool: true, chroma: PaletteColors);

    /// <summary>Noisy stripes and rings, in squares of the largest restoration unit's size: noise suits the self-guided filters, sharp structure the Wiener ones.</summary>
    private static byte RestorationPicture(int x, int y) => ((x / 128 + y / 128) & 1) == 0 ? EdgeFilterPicture(x, y) : FilterIntraPicture(x, y);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LoopRestoration_LowersTheError()
        => Av1IntraToolAsync("loop restoration", RestorationPicture, (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, Restoration = on },
            enc => enc.CountRestorationUnitsAsync(), new[] { "luma Wiener", "luma self-guided", "chroma Wiener", "chroma self-guided" }, countsTheTool: true,
            chroma: (x, y) => RestorationPicture(x * 2, y * 2), moreBytes: 1.02, moreError: 1.0);

    /// <summary>The smallest units and all parameter sets against no restoration. Its lines and those of the test above tell what they add to the defaults.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_LoopRestoration_SmallUnitsAndEverySet()
        => Av1IntraToolAsync("loop restoration, units of 64, every parameter set", RestorationPicture,
            (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = true, Restoration = on, RestorationUnitSize = 64, EveryRestorationSet = on },
            async enc =>
            {
                int[] sets = await enc.CountRestorationSetsAsync();
                int usual = Av1RestorationGpu.ParameterSets.Sum(s => sets[s]);
                return new[] { usual, sets.Sum() - usual, (await enc.CountRestorationUnitsAsync()).Where((_, i) => i % 2 == 0).Sum() };
            },
            new[] { "self-guided with a usual set", "with another set", "Wiener" }, countsTheTool: true, chroma: (x, y) => RestorationPicture(x * 2, y * 2), moreBytes: 1.04, moreError: 1.0);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_AdaptProbabilities_CodesFewerBytes()
        => Av1IntraToolAsync("adapting probabilities", RestorationPicture, (acc, on) => new Av1InterFrameEncoderGpu(acc) { Cdef = true, AdaptProbabilities = on },
            enc => Task.FromResult(new[] { enc.LastProbabilities == Av1Probabilities.Adapted ? 1 : 0, enc.LastProbabilities == Av1Probabilities.Continued ? 1 : 0 }),
            new[] { "from the defaults", "from the reference's" }, countsTheTool: true,
            chroma: (x, y) => RestorationPicture(x * 2, y * 2), moreBytes: 0.98, moreError: 1.0);

    /// <summary>
    /// Encodes three frames of <paramref name="picture"/> with a tool off and on (<paramref name="make"/>). <paramref name="count"/>: the last frame's 4x4
    /// cells by <paramref name="kinds"/>, each of which must occur; <paramref name="countsTheTool"/>: with the tool off there must be none.
    /// <paramref name="chroma"/>: the picture's colour (null: only a smooth one); <paramref name="moreBytes"/>, <paramref name="moreError"/>: what the tool may cost;
    /// <paramref name="moreOfBoth"/>: instead of these two, what the bytes times the error may grow by.
    /// </summary>
    private async Task Av1IntraToolAsync(string tool, Func<int, int, byte> picture, Func<Accelerator, bool, Av1InterFrameEncoderGpu> make,
        Func<Av1InterFrameEncoderGpu, Task<int[]>> count, string[] kinds, bool countsTheTool, Func<int, int, byte>? chroma = null,
        double moreBytes = 1.005, double moreError = 1.02, double? moreOfBoth = null)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            using var dec = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            var chosen = new int[kinds.Length];
            // whole blocks, 8x8 edge blocks and several tiles, a picture smaller than a block row, a single pixel
            foreach (var (w, h, q) in new[] { (352, 288, 60), (352, 288, 140), (834, 470, 100), (17, 33, 48), (1, 1, 48) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                string name = $"{w}x{h} q{q}, {tiles.TileCount} tiles";
                // frame 0: the picture; frame 1: a smooth one (a key frame); frame 2: that one panned, with a square of the picture on it
                var frames = new List<(byte[] Y, byte[] U, byte[] V, bool Key)>();
                for (int f = 0; f < 3; f++)
                {
                    byte[] y = Av1SmoothPan(w, h, 1, f), u = Av1SmoothPan(cw, ch, 2, f), v = Av1SmoothPan(cw, ch, 2, f + 40);
                    int from = f == 0 ? 0 : 64, to = f == 0 ? int.MaxValue : 192;
                    if (f != 1)
                        for (int r = from; r < Math.Min(h, to); r++)
                            for (int c = from; c < Math.Min(w, to); c++) y[r * w + c] = picture(c, r);
                    if (f != 1 && chroma != null)
                        for (int r = from / 2; r < Math.Min(ch, to); r++)
                            for (int c = from / 2; c < Math.Min(cw, to); c++) { u[r * cw + c] = chroma(c, r); v[r * cw + c] = chroma(c + 64, r); }
                    frames.Add((y, u, v, f < 2));
                }
                var bytes = new int[2, 3];
                var luma = new double[2, 3];
                var cells = new int[2, 3];
                for (int on = 0; on < 2; on++)
                {
                    using var enc = make(acc, on != 0);
                    var units = new List<byte[]>();
                    var recons = new List<byte[]>();
                    for (int f = 0; f < 3; f++)
                    {
                        var (y, u, v, isKey) = frames[f];
                        units.Add(isKey ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles));
                        int[] byKind = await count(enc);
                        cells[on, f] = byKind.Sum();
                        if (on != 0) for (int k = 0; k < kinds.Length; k++) chosen[k] += byKind[k];
                        recons.Add(await enc.ReadReconAsync());
                        bytes[on, f] = units[f].Length;
                        luma[on, f] = LumaMae(recons[f], y, w, h);
                    }
                    string which = $"{name}, {tool} {(on != 0 ? "on" : "off")}";
                    for (int i = 0; i < units.Count; i++)
                    {
                        var f = await dec.DecodePacketAsync(units[i]);
                        if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"{which}, frame {i}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != units.Count) failures.Add($"{which}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                        for (int i = 0; i < Math.Min(decoded.Count, recons.Count); i++)
                            if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{which}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                string Part(int f) => $"{bytes[0, f]} -> {bytes[1, f]} B (luma MAE {luma[0, f]:F3} -> {luma[1, f]:F3}, {cells[1, f]} times)";
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {tool} off -> on: key frame {Part(0)}; smooth key frame {Part(1)}; " +
                    $"inter frame with an object {Part(2)}; ffmpeg {FfmpegVerdict(failures, name)}");
                for (int f = 0; f < 3; f++)
                    if (countsTheTool && cells[0, f] != 0) failures.Add($"{name}, frame {f}: {tool} {cells[0, f]} times although it is off");
                if (w * h < 1000) continue;   // tiny pictures: only that every decoder agrees
                foreach (int f in new[] { 0, 2 })
                    if (cells[1, f] == 0) failures.Add($"{name}, frame {f}: the {tool} was never used");
                for (int f = 0; f < 3; f++)
                {
                    bool worse = moreOfBoth is { } both ? (bytes[1, f] - 8) * (luma[1, f] - 0.01) > bytes[0, f] * luma[0, f] * both
                        : bytes[1, f] > bytes[0, f] * moreBytes + 8 || luma[1, f] > luma[0, f] * moreError + 0.01;
                    if (worse) failures.Add($"{name}, frame {f}: the {tool} makes it worse: {Part(f)}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {tool}, how often: {string.Join(", ", kinds.Select((k, i) => $"{k} {chosen[i]}"))}");
            for (int k = 0; k < kinds.Length; k++)
                if (chosen[k] == 0) failures.Add($"{tool}: {kinds[k]} never occurred, so it is untested");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A quantizer of its own for every frame, as a rate control picks them, through the four ranges of default coefficient probabilities: the reference
    /// stays, so inter frames stay small, and the decoders follow.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_QuantizerOfEachFrame_KeepsTheReference()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 354, h = 290;
            using var key = new Av1KeyframeEncoderGpu(acc);   // its tile layout only
            using var dec = new Av1DecoderGpu(acc);
            var tiles = key.GetTileLayout(w, h);
            int cw = (w + 1) / 2, ch = (h + 1) / 2;
            var failures = new List<string>();
            foreach (bool adapt in new[] { false, true })
            {
                using var enc = new Av1InterFrameEncoderGpu(acc) { Cdef = true, Restoration = true, FilterIntra = true, IntraEdgeFilter = true, AdaptProbabilities = adapt };
                var units = new List<byte[]>();
                var recons = new List<byte[]>();
                var q = new[] { 80, 60, 20, 90, 130, 220, 121, 40 };
                string line = "";
                for (int f = 0; f < q.Length; f++)
                {
                    byte[] y = Av1SmoothPan(w, h, 1, f), u = Av1SmoothPan(cw, ch, 2, f), v = Av1SmoothPan(cw, ch, 2, f + 40);
                    units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q[f], tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q[f], tiles));
                    recons.Add(await enc.ReadReconAsync());
                    line += $"; q {q[f]}: {units[f].Length} B, luma MAE {LumaMae(recons[f], y, w, h):F3}";
                    if (f > 0 && q[f] >= q[0] && units[f].Length * 2 > units[0].Length) failures.Add($"adapting {adapt}, frame {f}: {units[f].Length} B, the key frame has {units[0].Length} B at a finer quantizer");
                }
                for (int f = 0; f < units.Count; f++)
                {
                    var shown = await dec.DecodePacketAsync(units[f]);
                    if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"adapting {adapt}, frame {f}: decodes to another picture than the encoder's reconstruction");
                }
                if (FfmpegOracle.IsAvailable())
                {
                    var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(b => b).ToArray(), ".obu", w, h);
                    if (decoded.Count != units.Count) failures.Add($"adapting {adapt}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                    for (int f = 0; f < Math.Min(decoded.Count, recons.Count); f++)
                        if (!decoded[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"adapting {adapt}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: a quantizer of each frame's own, {w}x{h}, adapting probabilities {adapt}{line}; ffmpeg {FfmpegVerdict(failures, $"adapting {adapt}")}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AV1 encoder's references besides the last frame (Plans/PLAN-Encoders-Full-Coverage.md, M10 c and M11): an older frame, for what comes back into the picture; a frame that is shown
// later, for what comes into it; and the mean of the last frame and one of them. The scenes are made
// for them: a bar goes over a picture of fine, irregular texture, and what it uncovers was last to be seen in the older frame; and a slow pan with new noise in every frame, half of
// which the mean of two frames does without. Our decoder and ffmpeg's are the judges of the reconstruction.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A still picture of irregular texture with some noise of its own, over which a bar of 72 pixels moves by 44 a frame, and round again.</summary>
    private static int Av1ReturningSample(int w, int x, int y, int f, int most)
    {
        int at = f * 44 % (w + 72) - 72;
        bool bar = x >= at && x < at + 72;
        uint hash = (uint)(x * 73856093 ^ y * 19349663) * 2654435761u;
        double v = bar ? 60 + 40 * Math.Sin((x - at) * 0.13 + y * 0.05)
            : 128 + 34 * Math.Sin(x * 0.61 + 2.1 * Math.Sin(y * 0.093)) + 30 * Math.Cos(y * 0.57 + 1.9 * Math.Sin(x * 0.071)) + (hash >> 27) - 16;
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>A still texture that gets brighter by the same step in every frame: each is the mean of any two that are as far before it as after it. So fine that no vector makes up for the light.</summary>
    private static int Av1FadingSample(int w, int x, int y, int f, int most)
    {
        double v = 100 + 34 * Math.Sin(x * 0.79 + 1.7 * Math.Sin(y * 0.083)) + 28 * Math.Cos(y * 0.71 + 1.3 * Math.Sin(x * 0.061)) + 4 * f;
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>A smooth picture that moves by (0.75, 0.25) pixels a frame, with noise that is another in every frame.</summary>
    private static int Av1NoisySample(int w, int x, int y, int f, int most)
    {
        uint hash = (uint)(x * 73856093 ^ y * 19349663 ^ f * 83492791) * 2654435761u;
        hash = (hash ^ (hash >> 15)) * 2246822519u;
        double px = x + f * 0.75, py = y + f * 0.25, v = 128 + 50 * Math.Sin(px * 0.071 + 1.3 * Math.Sin(py * 0.033)) + 40 * Math.Cos(py * 0.083 + Math.Sin(px * 0.041)) + (hash >> 27) - 16;
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>
    /// The same noise on a picture that stands still, before which a pattern moves by (3, 1) pixels a frame. The mean of two references has half of their noise. So does one reference alone, or
    /// less, at a vector that points between pixels (the picture is smooth, half a pixel costs little): the regular filter leaves 53 % of the noise at half a pixel both ways, the smooth one 13 %.
    /// So the mean saves up to 0.14 bits a value where there is the regular filter only, and 0.04 where a block can have the smooth one, which its vectors and modes cost again.
    /// </summary>
    private static int Av1StillNoisySample(int w, int x, int y, int f, int most)
    {
        uint hash = (uint)(x * 73856093 ^ y * 19349663 ^ f * 83492791) * 2654435761u;
        hash = (hash ^ (hash >> 15)) * 2246822519u;
        double v = 128 + 50 * Math.Sin(x * 0.071 + 1.3 * Math.Sin(y * 0.033)) + 40 * Math.Cos(y * 0.083 + Math.Sin(x * 0.041));
        int px = x - w / 3 - 3 * f, py = y - w / 4 - f, radius = w / 7;
        if (px * px + py * py < radius * radius) v = 128 + 45 * Math.Sin(px * 0.35) * Math.Cos(py * 0.27) + 0.8 * px;
        return Math.Clamp((int)Math.Round((v + (hash >> 27) - 16) * most / 255), 0, most);
    }

    private static (byte[] Y, byte[] U, byte[] V) Av1ReferencePicture(Func<int, int, int, int, int, int> sample, int w, int h, int f, Av1StreamFormat format)
    {
        int bytes = format.BitDepth > 8 ? 2 : 1, most = (1 << format.BitDepth) - 1, ssx = format.Chroma == ChromaSampling.Yuv444 ? 0 : 1, ssy = format.Chroma == ChromaSampling.Yuv420 ? 1 : 0;
        byte[] Plane(int cw, int ch, Func<int, int, int> value)
        {
            var plane = new byte[cw * ch * bytes];
            for (int y = 0; y < ch; y++)
                for (int x = 0; x < cw; x++)
                {
                    int v = value(x, y), at = (y * cw + x) * bytes;
                    plane[at] = (byte)v;
                    if (bytes == 2) plane[at + 1] = (byte)(v >> 8);
                }
            return plane;
        }
        if (format.Monochrome) return (Plane(w, h, (x, y) => sample(w, x, y, f, most)), System.Array.Empty<byte>(), System.Array.Empty<byte>());
        int chromaW = (w + ssx) >> ssx, chromaH = (h + ssy) >> ssy;
        return (Plane(w, h, (x, y) => sample(w, x, y, f, most)),
            Plane(chromaW, chromaH, (x, y) => (sample(w, x << ssx, y << ssy, f, most) + most) / 3),
            Plane(chromaW, chromaH, (x, y) => (2 * most - sample(w, x << ssx, y << ssy, f, most)) / 3));
    }

    /// <summary>An older reference, against the last frame alone: blocks of both sizes take it as soon as it is another frame than the last, and the frames get smaller by it.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_OlderReference_DecodesToTheReconstruction()
        => Av1ReferencesAsync("an older reference", Av1ReturningSample, (enc, on) => enc.OlderReference = on, 1, 0.95, 0.95);

    /// <summary>
    /// The key frame with a slot of its own (KeyReference), beside the last frame and the older one, and every block asked for each of them (AskEveryReference): up to the frame that becomes the older
    /// reference the pictures are those without it; from then on the headers name the key frame where nothing is ahead, and blocks have it, alone and in pairs, until the next key frame.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_KeyReference_DecodesToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Every()
            {
                var e = Files();
                e.TransformTypes = e.RectangularBlocks = e.OverlappedBlocks = e.WarpedMotion = e.MaskedCompound = e.DistanceWeights = e.EarlierVectors = true;
                e.ToolPrices = e.PairVectors = e.VectorsAgain = e.JointVectors = e.AskEveryStart = true;
                return e;
            }
            Av1InterFrameEncoderGpu Plain() => new(acc);   // 16x16 blocks, fixed probabilities, one filter
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444);
            const int interval = 3;
            foreach (var (name, w, h, q, frames, second, ahead, pairs, make, format) in new (string, int, int, int, int, int, int, bool, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat)[]
            {
                ("files' tools, a second key frame", 352, 288, 60, 13, 7, 0, false, Files, default),   // (that one takes the key frame's place)
                ("every tool, pairs", 208, 146, 100, 9, 0, 0, true, Every, default),
                ("files' tools, pairs, one ahead", 208, 146, 100, 13, 0, 4, true, Files, default),
                ("16x16 blocks, fixed probabilities", 208, 146, 90, 7, 0, 0, false, Plain, default),
                ("lossless, pairs", 176, 144, 0, 6, 0, 0, true, Files, default),   // (no block's cost is asked there, so no pair has the key frame)
                ("4:4:4, 10 bits, every tool, pairs", 208, 146, 80, 7, 0, 0, true, Every, deep),
            })
            {
                string what = $"{w}x{h} q{q}, {name}";
                try
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    var without = new List<byte[]>();
                    foreach (bool on in new[] { false, true })
                    {
                        using var enc = make();
                        enc.Format = format;
                        enc.OlderReference = true;
                        enc.OlderInterval = interval;
                        enc.CompoundPrediction = pairs;
                        enc.FramesAhead = ahead > 0 ? 1 : 0;
                        enc.KeyReference = enc.AskEveryReference = on;
                        var units = new List<byte[]>();
                        var recons = new byte[frames][];
                        var open = new List<byte>();   // a hidden frame of the next temporal unit
                        int alone = 0, both = 0;
                        long bytes = 0;

                        async Task CodeAsync(int f, bool isAhead, bool waiting)
                        {
                            var (y, u, v) = Av1ReferencePicture(Av1ReturningSample, w, h, f, format);
                            bool key = f == 0 || f == second;
                            enc.CodeAhead = isAhead ? f - units.Count : null;
                            async Task<byte[]> Once() => key ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            byte[] part = await Once();
                            if (on && !key && f is interval or interval + 1 or interval + 2)
                            {
                                enc.UndoFrame();
                                byte[] again = await Once();
                                if (!again.AsSpan().SequenceEqual(part)) failures.Add($"{what}: frame {f}, taken back, is coded another way");
                                part = again;
                            }
                            recons[f] = await enc.ReadReconAsync();
                            open.AddRange(part);
                            if (!isAhead) { units.Add(open.ToArray()); open.Clear(); }
                            if (key) return;
                            bytes += part.Length;
                            var slots = enc.LastSyntax.Slots;
                            int after = f - (second > 0 && f > second ? second : 0);   // frames since the key frame
                            bool own = slots.Ahead != slots.Last && slots.Ahead != slots.Older;
                            int[] mi = await enc.ReadModeInfoAsync();
                            int single = 0, paired = 0;
                            for (int m = 0; m + Av1Mi.Stride <= mi.Length; m += Av1Mi.Stride)
                                if (mi[m + Av1Mi.RefFrame1] == Av1InterEncodeKernels.AheadFrame) paired++;
                                else if (mi[m + Av1Mi.RefFrame] == Av1InterEncodeKernels.AheadFrame) single++;
                            if (waiting) return;   // the frame ahead has the name
                            // (with frames ahead the older reference becomes another one in the order they are shown in: which frame has the key frame beside it is not counted here)
                            if (ahead == 0 && own != (on && after > interval)) failures.Add($"{what}: frame {f} {(on ? "with" : "without")} it says {enc.LastSyntax}");
                            if (!own && single + paired > 0) failures.Add($"{what}: frame {f} has {single} cells from a key frame that is no reference of its own, {paired} in pairs");
                            if (own) { alone += single; both += paired; }
                        }

                        for (int at = 0; at < frames;)
                        {
                            if (ahead == 0 || at == 0 || at + ahead > frames) { await CodeAsync(at++, false, false); continue; }
                            int last = at + ahead - 1;
                            await CodeAsync(last, true, false);
                            for (; at < last; at++) await CodeAsync(at, false, true);
                            open.AddRange(enc.ShowAhead());
                            units.Add(open.ToArray());
                            open.Clear();
                            at++;
                        }

                        if (!on) without.AddRange(recons);
                        else
                        {
                            for (int f = 0; f <= interval && ahead == 0; f++)
                                if (!recons[f].AsSpan().SequenceEqual(without[f])) failures.Add($"{what}: frame {f} is another picture with the key frame kept, which is the older reference still");
                            if (alone == 0) failures.Add($"{what}: no block predicts from the key frame alone");
                            if (both == 0 == (pairs & q > 0)) failures.Add($"{what}: {both} cells have the last frame and the key frame");
                        }
                        Console.WriteLine($"[report] {acc.AcceleratorType}: {what}, {(on ? "with" : "without")} the key frame kept: inter frames of {bytes} B; {alone} cells from it alone, {both} in pairs");
                        using var dec = new Av1DecoderGpu(acc);
                        for (int f = 0; f < units.Count; f++)
                        {
                            var decoded = await dec.DecodePacketAsync(units[f]);
                            if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{what}, {(on ? "with" : "without")} it, frame {f}: decodes to another picture than the encoder's reconstruction");
                        }
                        if (!FfmpegOracle.IsAvailable()) continue;
                        var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : "yuv420p", recons[0].Length);
                        if (shown.Count != frames) failures.Add($"{what}: ffmpeg decodes {shown.Count} of {frames} frames");
                        for (int f = 0; f < Math.Min(shown.Count, frames); f++)
                            if (!shown[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"{what}, {(on ? "with" : "without")} it, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The mean of both references, against either alone. With one filter it must save bytes, with the files' tools it must not cost any to speak of (<see cref="Av1StillNoisySample"/>).</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_CompoundPrediction_DecodesToTheReconstruction()
        => Av1ReferencesAsync("the mean of two", Av1StillNoisySample, (enc, on) => { enc.OlderReference = true; enc.CompoundPrediction = on; }, 3, 1.003, 0.97);

    /// <summary>
    /// Frames coded ahead of their turn, hidden until it comes: one after so many frames, and with two or three places one in the middle of what is left, and so on. In several formats
    /// and with several sets of tools every shown frame is the encoder's reconstruction, in its own place, in our decoder and in ffmpeg's; the frames shown before a hidden one predict from
    /// it, alone and with the last frame, and no others do; a hidden and a shown frame taken back are coded again as they were; a hidden one is shown with a few bytes.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_FramesAhead_DecodeToTheReconstruction() => Av1FramesAheadAsync("");

    /// <summary>The same of a fade, whose frames are the mean of those on both sides of them: most blocks say so with one flag (skip_mode).</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_SkipMode_DecodesToTheReconstruction() => Av1FramesAheadAsync("a fade");

    /// <summary>The same with blocks that have more of the nearer reference than of the other (DistanceWeights): of a fade's frames that are not in the middle, most.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_DistanceWeights_DecodesToTheReconstruction() => Av1FramesAheadAsync("weights");

    /// <summary>
    /// The frames of <see cref="Av1InterFrameEncoder_FramesAhead_DecodeToTheReconstruction"/> with both vectors of a block of two references by their real price (PairVectors), searched
    /// together (JointVectors), with every block asked for the other reference and both (AskEveryStart), and all
    /// vectors chosen again behind the other choices (VectorsAgain): blocks do take other vectors than the search's.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_PairVectors_DecodeToTheReconstruction() => Av1FramesAheadAsync("", byPrice: true, half: 1);

    /// <summary>The second half of its cases: 4:4:4 with 10 bits, grey, lossless, and no order hints.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_PairVectors_InOtherFormats_DecodeToTheReconstruction() => Av1FramesAheadAsync("", byPrice: true, half: 2);

    /// <summary>The same of a fade, where skip_mode says most of what is between two frames.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_PairVectors_InAFade_DecodeToTheReconstruction() => Av1FramesAheadAsync("a fade", byPrice: true);

    private async Task Av1FramesAheadAsync(string kind, bool byPrice = false, int half = 0)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Every()
            {
                var e = Files();
                e.TransformTypes = e.RectangularBlocks = e.OverlappedBlocks = e.WarpedMotion = e.MaskedCompound = e.EarlierVectors = true;
                return e;
            }
            Av1InterFrameEncoderGpu Plain() => new(acc);   // 16x16 blocks, fixed probabilities, one filter
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), grey = new(Monochrome: true);
            foreach (var (name, w, h, q, span, ahead, older, pairs, frames, sample, make, format) in
                new (string, int, int, int, int, int, bool, bool, int, Func<int, int, int, int, int, int>, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat)[]
            {
                ("files' tools, one ahead", 352, 288, 60, 4, 1, false, true, 9, Av1NoisySample, Files, default),
                ("files' tools, three ahead, older reference", 330, 190, 100, 8, 3, true, true, 13, Av1NoisySample, Files, default),
                ("every tool, two ahead, no pairs", 208, 146, 140, 5, 2, true, false, 8, Av1ReturningSample, Every, default),
                ("16x16 blocks, fixed probabilities, two ahead", 208, 146, 90, 4, 2, false, true, 7, Av1NoisySample, Plain, default),
                ("lossless, one ahead", 176, 144, 0, 3, 1, false, true, 5, Av1NoisySample, Files, default),
                ("4:4:4, 10 bits, every tool, two ahead", 208, 146, 80, 4, 2, true, true, 6, Av1NoisySample, Every, deep),
                ("grey only, two ahead", 208, 146, 80, 4, 2, true, true, 6, Av1NoisySample, Files, grey),
                ("files' tools, three ahead, no order hints", 330, 190, 100, 8, 3, false, true, 10, Av1NoisySample, Files, default),
                ("files' tools, three ahead, a fade", 208, 146, 100, 8, 3, false, true, 9, Av1FadingSample, Files, default),
                ("files' tools, one ahead, a fade, weights", 208, 146, 100, 4, 1, false, true, 9, Av1FadingSample, Files, default),
                ("4:4:4, 10 bits, every tool, transformed costs, two ahead, weights", 208, 146, 80, 6, 2, true, true, 7, Av1NoisySample, Every, deep),
                ("lossless, one ahead, a fade, weights", 176, 144, 0, 3, 1, false, true, 4, Av1FadingSample, Files, default),
            })
            {
                if ((name.EndsWith("a fade") ? "a fade" : name.EndsWith("weights") ? "weights" : "") != kind) continue;
                if (half != 0 && half != (name.StartsWith("lossless") || name.StartsWith("4:4:4") || name.StartsWith("grey") || name.Contains("no order hints") ? 2 : 1)) continue;
                bool fade = name.Contains("a fade");   // both sides together are all that its frames need, and nothing is left to code: skip_mode says it
                string what = $"{w}x{h} q{q}, {name}";
                try
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    using var enc = make();
                    enc.FramesAhead = ahead;
                    enc.OrderHints = !name.Contains("no order hints");
                    enc.OlderReference = older;
                    enc.OlderInterval = 3;
                    enc.CompoundPrediction = pairs;
                    enc.DistanceWeights = kind == "weights";
                    enc.TransformedCosts = name.Contains("transformed costs");
                    if (byPrice) enc.ToolPrices = enc.PairVectors = enc.VectorsAgain = enc.JointVectors = enc.AskEveryStart = true;
                    int others = 0;   // blocks with other two vectors than the search found
                    enc.Format = format;
                    var units = new List<byte[]>();
                    var recons = new byte[frames][];
                    var open = new List<byte>();   // the hidden frames of the next temporal unit
                    int alone = 0, both = 0, small = 0, hidden = 0, flags = 0, flagged = 0, weighted = 0;

                    async Task CodeAsync(int f, bool isAhead, int waiting)
                    {
                        var (y, u, v) = Av1ReferencePicture(sample, w, h, f, format);
                        enc.CodeAhead = isAhead ? f - units.Count : null;   // as many as are not shown yet before it
                        byte[] part = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                        if (f > 0 && f <= span)
                        {
                            enc.UndoFrame();
                            byte[] again = await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            if (!again.AsSpan().SequenceEqual(part)) failures.Add($"{what}: frame {f}{(isAhead ? " (hidden)" : "")}, taken back, is coded another way");
                            part = again;   // whose reconstruction is there
                        }
                        recons[f] = await enc.ReadReconAsync();
                        if (f > 0)
                        {
                            int[] n = await enc.CountReferencesAsync();
                            alone += n[5];
                            var (skipBlocks, skipUnits) = await enc.CountSkipModesAsync();
                            flags += skipBlocks;
                            flagged += skipUnits;
                            weighted += await enc.CountWeightedAsync();
                            if (byPrice) others += await enc.CountPairVectorChoicesAsync();
                            if (enc.LastSyntax.SkipModes != skipBlocks > 0) failures.Add($"{what}: frame {f} has {skipBlocks} blocks with skip_mode and says {enc.LastSyntax}");
                            small += n[4] + n[6];
                            if (waiting > 0) both += n[3];
                            // (a single frame need not predict from the one ahead: that some do is checked at the end)
                            if (waiting == 0 && n[5] > 0) failures.Add($"{what}: frame {f} with none ahead has {n[5]} blocks from one, {n[3]} of two references");
                            if (enc.LastSyntax.Slots.Hidden != isAhead || enc.LastSyntax.Slots.Follows != open.Count > 0) failures.Add($"{what}: frame {f} says {enc.LastSyntax}");
                        }
                        open.AddRange(part);
                        if (isAhead) hidden++;
                        else Shown();
                    }

                    void Shown()
                    {
                        units.Add(open.ToArray());
                        open.Clear();
                    }

                    // the frames between two that are there already, and the second one's turn
                    async Task BetweenAsync(int before, int last, int waiting)
                    {
                        if (waiting < ahead && last - before > 2)
                        {
                            int middle = (before + last) / 2;
                            await CodeAsync(middle, true, waiting);
                            await BetweenAsync(before, middle, waiting + 1);
                            await BetweenAsync(middle, last, waiting);
                            return;
                        }
                        for (int f = before + 1; f < last; f++) await CodeAsync(f, false, waiting);
                        byte[] shown = enc.ShowAhead();
                        if (shown.Length > 5) failures.Add($"{what}: frame {last} is shown with {shown.Length} bytes");
                        open.AddRange(shown);
                        Shown();
                        if (!(await enc.ReadReconAsync()).AsSpan().SequenceEqual(recons[last])) failures.Add($"{what}: the slot of frame {last} has another picture when it is shown");
                    }

                    await CodeAsync(0, false, 0);
                    int at = 0;
                    for (; at + span < frames; at += span)
                    {
                        await CodeAsync(at + span, true, 0);
                        await BetweenAsync(at, at + span, 1);
                    }
                    for (int f = at + 1; f < frames; f++) await CodeAsync(f, false, 0);   // the rest in its order

                    if (alone == 0 && !fade) failures.Add($"{what}: no block predicts from a frame ahead alone");
                    if ((both == 0) == pairs) failures.Add($"{what}: {both} blocks predict from both sides");
                    if (small == 0 && !fade && !name.StartsWith("16x16")) failures.Add($"{what}: no 8x8 block predicts from a frame ahead");
                    if (kind != "weights" ? weighted > 0 : weighted <= (fade ? both / 4 : 0)) failures.Add($"{what}: {weighted} blocks weight their two references");
                    if (!enc.OrderHints & flags > 0 | kind == "a fade" & flags == 0) failures.Add($"{what}: {flags} blocks with skip_mode");
                    if (byPrice) Console.WriteLine($"[report] {acc.AcceleratorType}: {what}: {others} times a block of two references took other vectors, {flags} blocks with skip_mode");
                    if (byPrice & pairs & q > 0 && others == 0) failures.Add($"{what}: no block of two references took other vectors than the search's");
                    if (units.Count != frames) failures.Add($"{what}: {units.Count} temporal units, {frames} frames");
                    using var dec = new Av1DecoderGpu(acc);
                    for (int f = 0; f < units.Count; f++)
                    {
                        var decoded = await dec.DecodePacketAsync(units[f]);
                        if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{what}, frame {f}: decodes to {(decoded == null ? "nothing" : "another picture than the encoder's reconstruction")}");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {what}: {frames} frames, {hidden} of them ahead, of {string.Join(" ", units.Select(x => x.Length))} B; {alone} blocks from the frame ahead, {both} from both sides, {small} of these 8x8, {flags} with skip_mode ({flagged} units of 8x8){(kind == "weights" ? $", {weighted} weighted by distance" : "")}");
                    if (!FfmpegOracle.IsAvailable()) continue;
                    string pixels = format.Monochrome ? "gray" : format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : "yuv420p";
                    var pictures = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, format.Monochrome ? w * h : recons[0].Length);
                    if (pictures.Count != frames) failures.Add($"{what}: ffmpeg decodes {pictures.Count} of {frames} frames");
                    for (int f = 0; f < Math.Min(pictures.Count, frames); f++)
                        if (!recons[f].AsSpan(0, pictures[f].Length).SequenceEqual(pictures[f])) failures.Add($"{what}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Hidden frames in AV1 files (AltRefInterval, AltRefLevels): the pictures that are coded ahead are the expected ones, over a scene cut, before which none is taken from the new scene; the
    /// new scene starts with a key frame. Every packet shows one picture, in WebM, MKV and MP4, in our decoder and in ffmpeg, from the host's packets and the accelerator's; and with a bitrate
    /// both passes hide the same pictures.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_Av1_HiddenFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 208, h = 144, frames = 26, cut = 13;
            float[] Grey(int t)
            {
                var f = new float[w * h];
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        // little noise: much of it costs more than a new picture, and every frame would rightly be a key frame. The new scene is of another kind: blocks of the old one
                        // would find much of its like in another phase
                        uint hash = (uint)(x * 73856093 ^ y * 19349663 ^ t * 83492791) * 2654435761u;
                        double px = x + t * 1.25, py = y + t * 0.5;
                        double v = t >= cut ? (((x + 2 * t) / 24 + (y + t) / 20) & 1) != 0 ? 60 : 200 : 128 + 45 * Math.Sin(px * 0.31 + 1.3 * Math.Sin(py * 0.073)) + 40 * Math.Cos(py * 0.23 + Math.Sin(px * 0.061));
                        f[y * w + x] = (float)((v + (hash >> 30)) / 255);
                    }
                return f;
            }
            var clip = Enumerable.Range(0, frames).Select(Grey).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            string sizes = "";
            foreach (var (name, options, expected) in new (string, VideoFileEncodeOptions, int[]?)[]
            {
                ("no hidden frames", new() { }, System.Array.Empty<int>()),
                ("every 6", new() { AltRefInterval = 6, Container = VideoContainer.WebM }, new[] { 6, 12, 19, 25 }),
                ("every 8, two levels", new() { AltRefInterval = 8, AltRefLevels = 2, Container = VideoContainer.Mkv }, new[] { 8, 4, 6, 21, 17, 19, 25, 23 }),
                ("every 8, three levels", new() { AltRefInterval = 8, AltRefLevels = 3, Container = VideoContainer.Mp4 }, new[] { 8, 4, 2, 6, 21, 17, 15, 19, 25, 23 }),
                ("every 8, three levels, two passes", new() { AltRefInterval = 8, AltRefLevels = 3, VideoBitrate = 400000, VideoTwoPass = true }, null),
            })
            {
                var all = options with { Codec = VideoCodec.Av1, FrameChannels = 1, QIndex = options.VideoBitrate == null ? 90 : null };
                byte[] file = await encoder.EncodeAsync(clip, w, h, 25, 1, null, all);
                var ahead = encoder.LastFramesAhead.ToList();
                if (options.AltRefLevels == 3 && options.VideoBitrate == null && !(await encoder.EncodeWithHostPacketsAsync(clip, w, h, 25, 1, null, all)).AsSpan().SequenceEqual(file)) failures.Add($"{name}: the host's packets make another file");
                if (expected != null && !ahead.SequenceEqual(expected)) failures.Add($"{name}: pictures {string.Join(" ", ahead)} were coded ahead, expected {string.Join(" ", expected)}");
                if (expected == null && (ahead.Count == 0 || encoder.LastVideoPasses.Any(p => p.Count(c => !c.Shown) != ahead.Count))) failures.Add($"{name}: {ahead.Count} pictures ahead in the last pass, {string.Join(" ", encoder.LastVideoPasses.Select(p => p.Count(c => !c.Shown)))} in all");
                if (encoder.LastVideoPackets.Length != frames) failures.Add($"{name}: {encoder.LastVideoPackets.Length} packets for {frames} pictures");
                using var dec = new Av1DecoderGpu(acc);
                var pictures = new List<byte[]>();
                await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                double error = 0;
                for (int f = 0; f < pictures.Count; f++)
                {
                    double off = 0;
                    for (int k = 0; k < w * h; k++) off += Math.Abs(pictures[f][k] - (16 + 219 * (double)clip[f][k])) / (w * h);
                    error += off / pictures.Count;
                    if (off > 12) failures.Add($"{name}: picture {f} is another one (luma off by {off:F1})");
                }
                sizes += $"; {name}: {file.Length} B, luma MAE {error:F2}, ahead {string.Join(" ", ahead)}";
                if (!FfmpegOracle.IsAvailable()) continue;
                var theirs = FfmpegOracle.DecodeVideoI420(file, options.Container == VideoContainer.Mp4 ? ".mp4" : options.Container == VideoContainer.Mkv ? ".mkv" : ".webm", w, h);
                if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                    if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name}, picture {f}: ffmpeg's differs from ours");
            }
            var usual = new VideoFileEncodeOptions { Codec = VideoCodec.Av1, FrameChannels = 1, QIndex = 90, AltRefInterval = 4 };
            await ThrowsAsync<ArgumentOutOfRangeException>(() => encoder.EncodeAsync(clip, w, h, 25, 1, null, usual with { AltRefInterval = 1 }), "a hidden frame for each frame");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => encoder.EncodeAsync(clip, w, h, 25, 1, null, usual with { AltRefLevels = 6 }), "six levels");
            await ThrowsAsync<NotSupportedException>(() => encoder.EncodeAsync(clip, w, h, 25, 1, null, usual with { Codec = VideoCodec.Vp9, AltRefLevels = 2 }), "two levels in VP9");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 files with hidden frames, {frames} frames {w}x{h}, a cut at {cut}{sizes}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Order hints count less than 64 frames either way. Files whose hidden frames are 63 and 70 pictures ahead both play, the second without order hints; and 70 repeated frames, which leave the
    /// older reference farther back than that, are followed by frames that decode to the encoder's reconstruction.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1OrderHints_FarReferences_Decode()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 96, h = 80, frames = 72, repeats = 70;
            var failures = new List<string>();
            float[] Grey(int t)
            {
                var f = new float[w * h];
                for (int k = 0; k < f.Length; k++) f[k] = (float)((128 + 60 * Math.Sin((k % w + t * 0.5) * 0.21) + 40 * Math.Cos((k / w + t * 0.25) * 0.17)) / 255);
                return f;
            }
            var clip = Enumerable.Range(0, frames).Select(Grey).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            foreach (var (interval, expected) in new[] { (63, new[] { 63, 71 }), (70, new[] { 70 }) })
            {
                byte[] file = await encoder.EncodeAsync(clip, w, h, 25, 1, null, new() { Codec = VideoCodec.Av1, FrameChannels = 1, QIndex = 90, AltRefInterval = interval });
                if (!encoder.LastFramesAhead.SequenceEqual(expected)) failures.Add($"every {interval}: pictures {string.Join(" ", encoder.LastFramesAhead)} were coded ahead, expected {string.Join(" ", expected)}");
                using var dec = new Av1DecoderGpu(acc);
                var pictures = new List<byte[]>();
                await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"every {interval}: {pictures.Count} pictures decoded, {frames} encoded");
                for (int f = 0; f < Math.Min(pictures.Count, frames); f++)
                {
                    double off = 0;
                    for (int k = 0; k < w * h; k++) off += Math.Abs(pictures[f][k] - (16 + 219 * (double)clip[f][k])) / (w * h);
                    if (off > 12) failures.Add($"every {interval}: picture {f} is another one (luma off by {off:F1})");
                }
                if (!FfmpegOracle.IsAvailable()) continue;
                var theirs = FfmpegOracle.DecodeVideoI420(file, ".mp4", w, h);
                if (theirs.Count != pictures.Count) failures.Add($"every {interval}: ffmpeg decoded {theirs.Count} pictures");
                for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                    if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"every {interval}, picture {f}: ffmpeg's differs from ours");
            }

            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var tiles = layouts.GetTileLayout(w, h);
            using var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
            enc.FramesAhead = 1;
            enc.OlderReference = enc.CompoundPrediction = true;
            var units = new List<byte[]>();
            var recons = new List<byte[]>();
            async Task CodeAsync(int f)
            {
                var (y, u, v) = Av1ReferencePicture(Av1NoisySample, w, h, f, default);
                units.Add(f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, 90, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, 90, tiles));
                recons.Add(await enc.ReadReconAsync());
            }
            for (int f = 0; f < 3; f++) await CodeAsync(f);
            for (int f = 0; f < repeats; f++) { units.Add(await enc.EncodeRepeatFrameAsync(w, h, 90, tiles)); recons.Add(recons[^1]); }
            for (int f = 3; f < 6; f++) await CodeAsync(f);
            using var ours = new Av1DecoderGpu(acc);
            for (int f = 0; f < units.Count; f++)
            {
                var decoded = await ours.DecodePacketAsync(units[f]);
                if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"repeated frames, frame {f}: decodes to {(decoded == null ? "nothing" : "another picture than the encoder's reconstruction")}");
            }
            if (FfmpegOracle.IsAvailable())
            {
                var theirs = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", "yuv420p", recons[0].Length);
                if (theirs.Count != recons.Count) failures.Add($"repeated frames: ffmpeg decoded {theirs.Count} pictures of {recons.Count}");
                for (int f = 0; f < Math.Min(theirs.Count, recons.Count); f++)
                    if (!theirs[f].AsSpan().SequenceEqual(recons[f])) failures.Add($"repeated frames, frame {f}: ffmpeg's differs from the reconstruction");
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// With and without an option (<paramref name="set"/>), in several formats and with several sets of tools: every frame decodes to the encoder's reconstruction, in our decoder and in
    /// ffmpeg's; blocks use it (<paramref name="kind"/>: where CountReferencesAsync has them) in the frames that can, and only there; the inter frames have less than
    /// <paramref name="limit"/> of the bytes (<paramref name="plainLimit"/> with 16x16 blocks and one filter); and a frame that is taken back is coded again as it was.
    /// </summary>
    private async Task Av1ReferencesAsync(string option, Func<int, int, int, int, int, int> picture, Action<Av1InterFrameEncoderGpu, bool> set, int kind, double limit, double plainLimit)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Plain() => new(acc);   // 16x16 blocks, fixed probabilities, one filter
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), grey = new(Monochrome: true);
            foreach (var (name, w, h, q, interval, frames, make, format) in new (string, int, int, int, int, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat)[]
            {
                ("files' tools", 352, 288, 60, 4, 8, Files, default),
                ("files' tools", 330, 190, 140, 3, 6, Files, default),
                ("16x16 blocks, fixed probabilities", 208, 146, 90, 4, 6, Plain, default),
                ("lossless", 176, 144, 0, 3, 5, Files, default),
                ("4:4:4, 10 bits", 208, 146, 80, 3, 5, Files, deep),
                ("grey only", 208, 146, 80, 3, 5, Files, grey),
            })
            {
                string what = $"{w}x{h} q{q}, {name}";
                try
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    var bytes = new long[2];
                    var used = new List<string>();
                    foreach (bool on in new[] { false, true })
                    {
                        using var enc = make();
                        set(enc, on);
                        enc.Format = format;
                        enc.OlderInterval = interval;
                        using var dec = new Av1DecoderGpu(acc);
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        int small = 0;
                        for (int f = 0; f < frames; f++)
                        {
                            var (y, u, v) = Av1ReferencePicture(picture, w, h, f, format);
                            byte[] unit = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            if (on && f == interval)
                            {
                                // the frame that becomes the next older reference
                                enc.UndoFrame();
                                byte[] again = await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                                if (!again.AsSpan().SequenceEqual(unit)) failures.Add($"{what}: frame {f}, taken back, is coded another way");
                            }
                            units.Add(unit);
                            recons.Add(await enc.ReadReconAsync());
                            if (f == 0) continue;
                            bytes[on ? 1 : 0] += unit.Length;
                            int[] n = await enc.CountReferencesAsync();
                            // the older reference is a frame of its own from the second frame after a key frame or after the frame that became it
                            bool can = on && (f - 1) % interval != 0;
                            if (on) used.Add($"{n[kind]} of {n[0] + n[1] + n[3]}");
                            small += n[kind + 1];
                            if (can != (n[kind] != 0)) failures.Add($"{what}: frame {f} has {n[kind]} blocks with {option}");
                            if ((enc.LastSyntax.Slots.Older != enc.LastSyntax.Slots.Last) != (enc.OlderReference && (f - 1) % interval != 0) || enc.LastSyntax.Pairs != (n[3] != 0)) failures.Add($"{what}: frame {f}'s header has {enc.LastSyntax}");
                        }
                        // (at a coarse step a small block's second vector costs more than the mean saves)
                        if (on && small == 0 && !name.StartsWith("16x16") && (kind != 3 || q <= 100)) failures.Add($"{what}: no 8x8 block has {option}");
                        string form = $"{what}, {(on ? "with" : "without")} {option}";
                        for (int f = 0; f < frames; f++)
                        {
                            var decoded = await dec.DecodePacketAsync(units[f]);
                            if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{form}, frame {f}: decodes to another picture than the encoder's reconstruction");
                        }
                        if (!FfmpegOracle.IsAvailable()) continue;
                        string pixels = format.Monochrome ? "gray" : format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : "yuv420p";
                        var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, format.Monochrome ? w * h : recons[0].Length);
                        if (shown.Count != frames) failures.Add($"{form}: ffmpeg decodes {shown.Count} of {frames} frames");
                        for (int f = 0; f < Math.Min(shown.Count, frames); f++)
                            if (!recons[f].AsSpan(0, shown[f].Length).SequenceEqual(shown[f])) failures.Add($"{form}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {what}: {frames - 1} inter frames of {bytes[0]} B, with {option} (a new older frame every {interval}) of {bytes[1]} B; blocks with it: {string.Join(", ", used)}");
                    if (bytes[1] >= bytes[0] * (name.StartsWith("16x16") ? plainLimit : limit)) failures.Add($"{what}: {bytes[1]} B with {option}, {bytes[0]} B without");
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AV1 encoder's second reference (Plans/PLAN-Encoders-Full-Coverage.md, M10 c): an older frame, for what comes back into the picture, and the mean of both. The scenes are made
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

    /// <summary>A smooth picture that moves by (0.75, 0.25) pixels a frame, with noise that is another in every frame.</summary>
    private static int Av1NoisySample(int w, int x, int y, int f, int most)
    {
        uint hash = (uint)(x * 73856093 ^ y * 19349663 ^ f * 83492791) * 2654435761u;
        hash = (hash ^ (hash >> 15)) * 2246822519u;
        double px = x + f * 0.75, py = y + f * 0.25, v = 128 + 50 * Math.Sin(px * 0.071 + 1.3 * Math.Sin(py * 0.033)) + 40 * Math.Cos(py * 0.083 + Math.Sin(px * 0.041)) + (hash >> 27) - 16;
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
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
        => Av1ReferencesAsync("an older reference", Av1ReturningSample, (enc, on) => enc.OlderReference = on, 1, 0.95);

    /// <summary>The mean of both references, against either alone.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task Av1InterFrameEncoder_CompoundPrediction_DecodesToTheReconstruction()
        => Av1ReferencesAsync("the mean of two", Av1NoisySample, (enc, on) => { enc.OlderReference = true; enc.CompoundPrediction = on; }, 3, 0.99);

    /// <summary>
    /// With and without an option (<paramref name="set"/>), in several formats and with several sets of tools: every frame decodes to the encoder's reconstruction, in our decoder and in
    /// ffmpeg's; blocks use it (<paramref name="kind"/>: where CountReferencesAsync has them) in the frames that can, and only there; the inter frames have less than
    /// <paramref name="limit"/> of the bytes; and a frame that is taken back is coded again as it was.
    /// </summary>
    private async Task Av1ReferencesAsync(string option, Func<int, int, int, int, int, int> picture, Action<Av1InterFrameEncoderGpu, bool> set, int kind, double limit)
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
                            if (enc.LastSyntax.Older != enc.OlderReference || enc.LastSyntax.RefreshOlder != (enc.OlderReference && f % interval == 0) || enc.LastSyntax.Pairs != (n[3] != 0)) failures.Add($"{what}: frame {f}'s header has {enc.LastSyntax}");
                        }
                        if (on && small == 0 && !name.StartsWith("16x16")) failures.Add($"{what}: no 8x8 block has {option}");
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
                    if (bytes[1] >= bytes[0] * limit) failures.Add($"{what}: {bytes[1]} B with {option}, {bytes[0]} B without");
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

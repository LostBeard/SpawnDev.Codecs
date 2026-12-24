// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AV1 encoder's transform types for inter blocks (Plans/PLAN-Encoders-Full-Coverage.md, M10 c). The scene is made for them: in every frame each cell of 8x8 pixels of a still picture
// changes by a pattern of its own, which one of the sixteen types codes with few levels: even, rising, falling or a single line, each way. Our decoder and ffmpeg's are the judges of
// the reconstruction.

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A smooth still picture; each 8x8 cell of frame f changes by one of sixteen patterns, by hash.</summary>
    private static int Av1PatternSample(int w, int x, int y, int f, int most)
    {
        double v = 128 + 40 * Math.Sin(x * 0.031 + 1.1 * Math.Sin(y * 0.023)) + 30 * Math.Cos(y * 0.037);
        if (f > 0)
        {
            uint hash = (uint)((x >> 3) * 73856093 ^ (y >> 3) * 19349663 ^ f * 83492791) * 2654435761u;
            hash = (hash ^ (hash >> 15)) * 2246822519u;
            hash ^= hash >> 13;
            double Along(int kind, int at, int line) => kind switch { 0 => 0.6, 1 => (at + 1) / 8.0, 2 => (8 - at) / 8.0, _ => at == line ? 1 : 0 };
            v += ((hash & 256) != 0 ? 60 : -60) * Along((int)(hash & 3), y & 7, (int)(hash >> 9 & 7)) * Along((int)(hash >> 2 & 3), x & 7, (int)(hash >> 12 & 7));
        }
        return Math.Clamp((int)Math.Round(v * most / 255), 0, most);
    }

    /// <summary>
    /// With and without the choice of transform types, in several formats and with several sets of tools: every frame decodes to the encoder's reconstruction, in our decoder and in
    /// ffmpeg's, the frames get smaller by the choice, a frame that is taken back is coded again as it was, and every type is in use.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_TransformTypes_DecodesToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var layouts = new Av1KeyframeEncoderGpu(acc) { TileSizeSuperblocks = VideoFileEncoderGpu.Av1TileSuperblocks };   // its tile layout only
            var failures = new List<string>();
            var every = new long[16];
            Av1InterFrameEncoderGpu Files() => VideoFileEncoderGpu.NewAv1Encoder(acc);
            Av1InterFrameEncoderGpu Plain() => new(acc);   // 16x16 blocks, fixed probabilities, one filter
            Av1InterFrameEncoderGpu Pairs() { var e = Files(); e.OlderReference = e.CompoundPrediction = true; e.OlderInterval = 3; return e; }
            Av1StreamFormat deep = new(ExtraBits: 2, Chroma: ChromaSampling.Yuv444), tall = new(Chroma: ChromaSampling.Yuv422), grey = new(Monochrome: true);
            foreach (var (name, w, h, q, frames, make, format, limit) in new (string, int, int, int, int, Func<Av1InterFrameEncoderGpu>, Av1StreamFormat, double)[]
            {
                ("files' tools", 352, 288, 60, 4, Files, default, 0.95),
                ("files' tools", 330, 190, 140, 4, Files, default, 0.97),
                ("two references", 208, 146, 90, 5, Pairs, default, 0.97),
                ("16x16 blocks, fixed probabilities", 208, 146, 40, 3, Plain, default, 1),
                ("4:4:4, 10 bits", 208, 146, 80, 3, Files, deep, 0.97),
                ("4:2:2", 208, 146, 80, 3, Files, tall, 0.97),
                ("grey only", 208, 146, 80, 3, Files, grey, 0.95),
            })
            {
                string what = $"{w}x{h} q{q}, {name}";
                try
                {
                    var tiles = layouts.GetTileLayout(w, h);
                    var bytes = new long[2];
                    var used = new long[16];
                    foreach (bool on in new[] { false, true })
                    {
                        using var enc = make();
                        enc.TransformTypes = on;
                        enc.Format = format;
                        using var dec = new Av1DecoderGpu(acc);
                        var units = new List<byte[]>();
                        var recons = new List<byte[]>();
                        for (int f = 0; f < frames; f++)
                        {
                            var (y, u, v) = Av1ReferencePicture(Av1PatternSample, w, h, f, format);
                            byte[] unit = f == 0 ? await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles) : await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                            if (on && f == 1)
                            {
                                enc.UndoFrame();
                                byte[] again = await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                                if (!again.AsSpan().SequenceEqual(unit)) failures.Add($"{what}: frame {f}, taken back, is coded another way");
                            }
                            units.Add(unit);
                            recons.Add(await enc.ReadReconAsync());
                            if (f == 0) continue;
                            bytes[on ? 1 : 0] += unit.Length;
                            if (enc.LastSyntax.AllTypes != on) failures.Add($"{what}: frame {f}'s header has every type: {enc.LastSyntax.AllTypes}");
                            if (!on) continue;
                            int[] n = await enc.CountTransformTypesAsync();
                            for (int t = 0; t < 16; t++) used[t] += n[t];
                        }
                        string form = $"{what}, {(on ? "with" : "without")} the choice of types";
                        for (int f = 0; f < frames; f++)
                        {
                            var decoded = await dec.DecodePacketAsync(units[f]);
                            if (decoded == null || !decoded.Planes.AsSpan().SequenceEqual(recons[f])) failures.Add($"{form}, frame {f}: decodes to another picture than the encoder's reconstruction");
                        }
                        if (!FfmpegOracle.IsAvailable()) continue;
                        string pixels = format.Monochrome ? "gray" : format.Chroma == ChromaSampling.Yuv444 ? "yuv444p10le" : format.Chroma == ChromaSampling.Yuv422 ? "yuv422p" : "yuv420p";
                        var shown = FfmpegOracle.DecodeVideo(units.SelectMany(x => x).ToArray(), ".obu", pixels, format.Monochrome ? w * h : recons[0].Length);
                        if (shown.Count != frames) failures.Add($"{form}: ffmpeg decodes {shown.Count} of {frames} frames");
                        for (int f = 0; f < Math.Min(shown.Count, frames); f++)
                            if (!recons[f].AsSpan(0, shown[f].Length).SequenceEqual(shown[f])) failures.Add($"{form}, frame {f}: ffmpeg differs from the encoder's reconstruction");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {what}: {frames - 1} inter frames of {bytes[0]} B, with the choice of transform types of {bytes[1]} B; blocks by type: {string.Join(" ", used)}");
                    if (bytes[1] >= bytes[0] * limit) failures.Add($"{what}: {bytes[1]} B with the choice of types, {bytes[0]} B without");
                    for (int t = 0; t < 16; t++) every[t] += used[t];
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            for (int t = 0; t < 16; t++)
                if (every[t] == 0) failures.Add($"transform type {t} is in no block");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

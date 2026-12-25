// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP9 films whose frames are coded in several sizes (Vp9EncoderGpu.Resize, Vp9PlaneScalerGpu).

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Frames of several sizes, each predicted from frames of other sizes: every chroma format, 8, 10 and 12 bits, several sets of tools, odd sizes, frames taken back and coded again (one with another
    /// size in between), hidden and intra-only ones, segments. Every frame decodes to the encoder's reconstruction, here and in ffmpeg, has the size that was asked for, is to be shown as large as the
    /// picture, and is close to it.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Vp9InterFrameEncoder_Resize_DecodesToTheReconstruction()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int[] some = { 0, 12, 16, 16, 0, 0, 9, 0 }, first = { 16, 0, 11, 0, 13, 13, 16, 14 };
            Vp9FrameOptions? None(int f) => null;
            // a hidden frame before the fourth and the seventh picture; pictures between two references are predicted from both
            Vp9FrameOptions? Hidden(int f) => f is 3 or 6 ? new() { Show = false, RefreshLast = false, RefreshAltRef = true, IntraOnly = f == 6 } : new() { AltRefSignBias = f is 4 or 5, RefreshGolden = f == 2 };
            foreach (var (name, w, h, q, chroma, depth, plan, options, setup) in new (string, int, int, int, ChromaSampling, int, int[], Func<int, Vp9FrameOptions?>, Action<Vp9EncoderGpu>)[]
            {
                ("every tool", 208, 146, 70, ChromaSampling.Yuv420, 8, some, None, _ => { }),
                ("the first frame smaller, golden every other", 331, 147, 90, ChromaSampling.Yuv420, 8, first, None, e => e.GoldenInterval = 2),
                ("16x16 blocks from the last frame", 175, 131, 60, ChromaSampling.Yuv420, 8, some, None, e =>
                    { e.SmallBlocks = e.TinyBlocks = e.RectangularBlocks = e.LargeBlocks = e.LargeIntraBlocks = e.SwitchableFilters = e.GoldenReferences = e.CompoundPrediction = e.HighPrecisionVectors = e.IntraBlocks = false; }),
                ("hidden and intra-only frames", 208, 146, 60, ChromaSampling.Yuv420, 8, first, Hidden, _ => { }),
                ("segments, error resilient", 208, 146, 80, ChromaSampling.Yuv420, 8, some, None, e => { e.Segments = Vp9Segments.AdaptiveQuantization(); e.ErrorResilient = true; }),
                ("segments", 207, 145, 80, ChromaSampling.Yuv420, 8, first, None, e => e.Segments = Vp9Segments.AdaptiveQuantization()),
                ("4:4:4, 10 bits", 209, 99, 60, ChromaSampling.Yuv444, 10, some, None, _ => { }),
                ("4:2:2", 207, 98, 70, ChromaSampling.Yuv422, 8, first, None, _ => { }),
                ("4:4:0, 12 bits", 208, 97, 70, ChromaSampling.Yuv440, 12, first, None, _ => { }),
            })
            {
                try
                {
                    using var enc = new Vp9EncoderGpu(acc) { KeepUndo = true, Chroma = chroma, BitDepth = depth, RenderSize = (w, h) };
                    setup(enc);
                    using var dec = new Vp9DecoderGpu(acc);
                    var reader = new Vp9HeaderReader();
                    var packets = new List<(byte[] Bytes, bool Key)>();
                    var shown = new List<byte[]>();
                    byte[]? hidden = null;
                    int bytes = depth > 8 ? 2 : 1, most = (1 << depth) - 1, ssX = chroma is ChromaSampling.Yuv420 or ChromaSampling.Yuv422 ? 1 : 0, ssY = chroma is ChromaSampling.Yuv420 or ChromaSampling.Yuv440 ? 1 : 0;
                    double worst = double.MaxValue;
                    byte[] Plane(int f, int kind)
                    {
                        int sx = kind == 0 ? 0 : ssX, sy = kind == 0 ? 0 : ssY, pw = (w + sx) >> sx, ph = (h + sy) >> sy;
                        var plane = new byte[pw * ph * bytes];
                        for (int i = 0; i < pw * ph; i++)
                        {
                            int s = Av1AreasSample(w, i % pw << sx, i / pw << sy, f, most), v = kind == 0 ? s : kind == 1 ? (s + most) / 3 : (2 * most - s) / 3;
                            plane[i * bytes] = (byte)v;
                            if (bytes == 2) plane[2 * i + 1] = (byte)(v >> 8);
                        }
                        return plane;
                    }
                    for (int f = 0; f < plan.Length; f++)
                    {
                        var how = f == 0 ? null : options(f);
                        bool isHidden = how is { Show: false };
                        int picture = isHidden ? f + 2 : f;   // a later one, whose own frame is predicted from it
                        byte[] y = Plane(picture, 0), u = Plane(picture, 1), v = Plane(picture, 2);
                        enc.Frame = how;
                        async Task<byte[]> FrameAsync(int resize)
                        {
                            enc.Resize = resize;
                            return (await enc.EncodeFrameAsync(y, u, v, w, h, q)).Bytes;
                        }
                        byte[] frame = await FrameAsync(plan[f]);
                        if (f is 1 or 3)
                        {
                            enc.UndoFrame();
                            if (f == 1)
                            {
                                await FrameAsync(14);
                                enc.UndoFrame();
                            }
                            byte[] again = await FrameAsync(plan[f]);
                            // the features of segments are sent anew after another size, and so the bytes differ
                            if (!again.AsSpan().SequenceEqual(frame) && enc.Segments == null) failures.Add($"{name}: frame {f}, taken back, is coded another way");
                            frame = again;
                        }
                        byte[] recon = await enc.ReadReconAsync();
                        int cw = Av1SuperResolutionGpu.CodedWidth(w, plan[f]), ch = Av1SuperResolutionGpu.CodedWidth(h, plan[f]);
                        var head = reader.ReadFrame(frame);
                        if ((head.Width, head.Height) != (cw, ch)) failures.Add($"{name}: frame {f} is {head.Width}x{head.Height} instead of {cw}x{ch}");
                        if ((head.RenderWidth, head.RenderHeight) != (w, h)) failures.Add($"{name}: frame {f} is to be shown as {head.RenderWidth}x{head.RenderHeight}");
                        reader.FinishFrame();
                        double error = 0;
                        double Sample(byte[] planes, int width, int px, int py) => bytes == 2 ? BitConverter.ToUInt16(planes, 2 * (py * width + px)) * 255.0 / most : planes[py * width + px];
                        for (int i = 0; i < w * h; i++)
                        {
                            // enlarged again, between the four pixels around each place
                            double sx = Math.Clamp((i % w + 0.5) * cw / w - 0.5, 0, cw - 1), sy = Math.Clamp((i / w + 0.5) * ch / h - 0.5, 0, ch - 1);
                            int x0 = (int)sx, y0 = (int)sy, x1 = Math.Min(x0 + 1, cw - 1), y1 = Math.Min(y0 + 1, ch - 1);
                            double d = (1 - (sy - y0)) * ((1 - (sx - x0)) * Sample(recon, cw, x0, y0) + (sx - x0) * Sample(recon, cw, x1, y0))
                                + (sy - y0) * ((1 - (sx - x0)) * Sample(recon, cw, x0, y1) + (sx - x0) * Sample(recon, cw, x1, y1)) - Sample(y, w, i % w, i / w);
                            error += d * d / (w * h);
                        }
                        worst = Math.Min(worst, 10 * Math.Log10(255 * 255 / Math.Max(error, 1e-6)));
                        if (isHidden)
                        {
                            hidden = frame;
                            continue;
                        }
                        byte[] packet = hidden == null ? frame : hidden.Concat(frame).Concat(Vp9Packets.SuperframeIndex(hidden.Length, frame.Length)).ToArray();
                        hidden = null;
                        packets.Add((packet, f == 0));
                        shown.Add(recon);
                        var decoded = await dec.DecodePacketAsync(packet);
                        if (decoded == null) failures.Add($"{name}: no picture {f}");
                        else if ((decoded.Format.Width, decoded.Format.Height) != (cw, ch)) failures.Add($"{name}: picture {f} is {decoded.Format.Width}x{decoded.Format.Height}");
                        else if (!decoded.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"{name}: frame {f} is another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        string pixels = (chroma switch { ChromaSampling.Yuv422 => "yuv422p", ChromaSampling.Yuv440 => "yuv440p", ChromaSampling.Yuv444 => "yuv444p", _ => "yuv420p" }) + (depth == 8 ? "" : $"{depth}le");
                        var theirs = FfmpegOracle.DecodeVideo(Vp9WebM(packets, w, h), ".webm", pixels, shown.Select(s => s.Length).ToArray());
                        for (int f = 0; f < shown.Count; f++)
                            if (!theirs[f].AsSpan().SequenceEqual(shown[f])) failures.Add($"{name}: picture {f} is another one in ffmpeg");
                    }
                    if (worst < 20) failures.Add($"{name}: a picture is only {worst:F1} dB from its source");
                    Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 frames of several sizes, {name}: {string.Join(' ', packets.Select(p => p.Bytes.Length))} B, {worst:F1} dB at least");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The VP8 inter frame encoder (Vp8InterFrameEncoderGpu, Plans/PLAN-Encoders-Full-Coverage.md Step 3). V1a: a frame that
// repeats its reference (every macroblock ZEROMV on LAST, skipped). After a key frame of Vp8KeyframeEncoderGpu, two such
// frames must decode, in our decoder and in ffmpeg (libvpx), to exactly the key frame's picture, at sizes with partial
// macroblocks and a single pixel.

using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 600000)]
    public async Task Vp8InterFrameEncoder_RepeatFrames_DecodeToTheKeyFrame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var key = new Vp8KeyframeEncoderGpu(acc);
            using var inter = new Vp8InterFrameEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (w, h, q) in new[] { (352, 288, 40), (17, 33, 10), (1, 1, 60), (834, 470, 100) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
                for (int i = 0; i < y.Length; i++) y[i] = (byte)(((i % w) * 7 + (i / w) * 3) & 255);
                for (int i = 0; i < u.Length; i++) { u[i] = (byte)(90 + (i % cw)); v[i] = (byte)(160 - (i / cw) % 64); }
                var frames = new List<byte[]> { await key.EncodeKeyFrameAsync(y, w, u, cw, v, w, h, q) };
                for (int f = 0; f < 2; f++) frames.Add(await inter.EncodeRepeatFrameAsync(w, h, q));
                string name = $"{w}x{h} q{q}";

                using var dec = new Vp8DecoderGpu(acc);
                var pictures = new List<byte[]>();
                foreach (var packet in frames)
                {
                    var picture = await dec.DecodePacketAsync(packet);
                    if (picture == null) { failures.Add($"{name}: a frame did not decode to a picture"); break; }
                    pictures.Add(picture.Planes);
                }
                for (int f = 1; f < pictures.Count; f++)
                    if (!pictures[f].AsSpan().SequenceEqual(pictures[0])) failures.Add($"{name}, frame {f}: our decoder shows another picture than the key frame");
                if (FfmpegOracle.IsAvailable())
                {
                    using var ms = new MemoryStream();
                    var ivf = new IvfWriter(ms, "VP80", w, h);
                    for (int f = 0; f < frames.Count; f++) ivf.WriteFrame(frames[f], f);
                    ivf.Finish();
                    var decoded = FfmpegOracle.DecodeVideoI420(ms.ToArray(), ".ivf", w, h);
                    if (decoded.Count != frames.Count) failures.Add($"{name}: ffmpeg decoded {decoded.Count} of {frames.Count} frames");
                    for (int f = 0; f < decoded.Count && pictures.Count > 0; f++)
                        if (!decoded[f].AsSpan().SequenceEqual(pictures[0])) failures.Add($"{name}, frame {f}: ffmpeg shows another picture than our decoder's key frame");
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: key frame {frames[0].Length} B, repeat frames {frames[1].Length} / {frames[2].Length} B; " +
                    $"ffmpeg {(FfmpegOracle.IsAvailable() ? "decoded them" : "not here")}");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

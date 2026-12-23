// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Vp9EncoderGpu beyond 4:2:0 planes: VP9 profile 1.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Picture <paramref name="n"/> of <see cref="Vp9AppearingPatchesFrame"/> with chroma that follows its luma pixel by pixel, averaged over the luma pixels each chroma sample
    /// has: with 4:4:4 it has every edge luma has.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9SampledFrame(int w, int h, int n, int ssX, int ssY)
    {
        byte[] y = Vp9AppearingPatchesFrame(w, h, n).Y;
        int cw = (w + ssX) >> ssX, ch = (h + ssY) >> ssY;
        byte[] u = new byte[cw * ch], v = new byte[cw * ch];
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                int sum = 0, count = 0;
                for (int dy = 0; dy <= ssY; dy++)
                    for (int dx = 0; dx <= ssX; dx++, count++) sum += y[Math.Min(h - 1, (r << ssY) + dy) * w + Math.Min(w - 1, (c << ssX) + dx)] - 128;
                u[r * cw + c] = (byte)(128 + sum * 3 / (4 * count));
                v[r * cw + c] = (byte)(128 - sum / (2 * count));
            }
        return (y, u, v);
    }

    /// <summary>
    /// 4:2:2, 4:4:0 and 4:4:4 planes, key frames, inter frames, a hidden intra-only frame and one that is shown again: both bool coders write the same bytes, our decoder and ffmpeg
    /// show the encoder's reconstruction in the planes' own format, lossless frames are the source, and chroma is as close to its source as luma is.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_ChromaFormats_DecodersShowWhatTheEncoderKeeps()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const ChromaSampling yuv420 = ChromaSampling.Yuv420, yuv422 = ChromaSampling.Yuv422, yuv440 = ChromaSampling.Yuv440, yuv444 = ChromaSampling.Yuv444;
            const int frames = 7, later = 4, shows = 6;   // before picture 4 a hidden intra-only frame; in place of picture 6 that one is shown
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (chroma, w, h, q, tiles, rgb) in new[]
            {
                (yuv420, 175, 143, 60, 0, false), (yuv422, 175, 143, 60, 0, false), (yuv440, 175, 143, 60, 0, false), (yuv444, 175, 143, 60, 0, false),
                (yuv422, 288, 288, 110, 0, false), (yuv440, 288, 288, 110, 0, false), (yuv444, 288, 288, 110, 0, false), (yuv444, 288, 288, 20, 0, true),
                (yuv422, 70, 50, 0, 0, false), (yuv440, 70, 50, 0, 0, false), (yuv444, 144, 72, 0, 0, true), (yuv444, 528, 136, 90, 1, false), (yuv422, 528, 136, 90, 1, false),
            })
            {
                int ssX = chroma.SubsamplingX(), ssY = chroma.SubsamplingY(), cw = (w + ssX) >> ssX, ch = (h + ssY) >> ssY;
                string tag = $"{chroma} {w}x{h} q{q}{(rgb ? " RGB" : "")}{(tiles != 0 ? " tiles" : "")}";
                Vp9EncoderGpu Encoder(bool serialCoder) => new(acc)
                    { SerialEntropy = serialCoder, Chroma = chroma, ColorSpace = rgb ? Vp9ColorSpace.Srgb : Vp9ColorSpace.Bt709, GoldenInterval = 3, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                using var serial = Encoder(true);
                using var parallel = Encoder(false);
                using var dec = new Vp9DecoderGpu(acc);
                using var twoBytes = acc.Allocate1D<byte>(16);
                var expected = new List<byte[]>();
                var packets = new List<(byte[] Bytes, bool Key)>();
                var sizes = new List<int>();
                double[] error = new double[2];
                byte[]? hidden = null, kept = null;
                bool whole = true;
                for (int n = 0; n < frames && whole; n++)
                    for (int pass = n == later ? 0 : 1; pass < 2 && whole; pass++)
                    {
                        string f = $"{tag} frame {n}{(pass == 0 ? " (hidden)" : "")}";
                        byte[] bytes, recon;
                        bool key = false;
                        if (n == shows)
                        {
                            serial.ShowReference(Vp9Reference.AltRef, twoBytes.View);
                            int length = parallel.ShowReference(Vp9Reference.AltRef, twoBytes.View).Length;
                            bytes = await twoBytes.View.SubView(0, length).CopyToHostAsync();
                            recon = await parallel.ReadReconAsync();
                            if (!recon.AsSpan().SequenceEqual(kept!)) failures.Add($"{f}: not the hidden frame's picture");
                        }
                        else
                        {
                            var (y, u, v) = Vp9SampledFrame(w, h, pass == 0 ? shows : n, ssX, ssY);
                            serial.Frame = parallel.Frame = pass == 0 ? new() { Show = false, IntraOnly = true, RefreshLast = false, RefreshAltRef = true } : n >= later ? new() { AltRefSignBias = true } : null;
                            var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q);
                            (bytes, key) = await parallel.EncodeFrameAsync(y, u, v, w, h, q);
                            if (key != (n == 0)) failures.Add($"{f}: {(key ? "a" : "no")} key frame");
                            if (!a.AsSpan().SequenceEqual(bytes)) { failures.Add($"{f}: {bytes.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); whole = false; }
                            recon = await parallel.ReadReconAsync();
                            byte[] source = y.Concat(u).Concat(v).ToArray();
                            if (recon.Length != source.Length) { failures.Add($"{f}: a reconstruction of {recon.Length} samples for {source.Length}"); whole = false; break; }
                            if (q == 0 && !recon.AsSpan().SequenceEqual(source)) failures.Add($"{f}: lossless, but not the source");
                            for (int k = 0; k < source.Length; k++) error[k < w * h ? 0 : 1] += Math.Abs(recon[k] - source[k]);
                        }
                        sizes.Add(bytes.Length);
                        if (pass == 0)
                        {
                            hidden = bytes;
                            kept = recon;
                            continue;
                        }
                        byte[] packet = hidden == null ? bytes : hidden.Concat(bytes).Concat(Vp9Packets.SuperframeIndex(hidden.Length, bytes.Length)).ToArray();
                        hidden = null;
                        Vp9VideoFrame? shown = null;
                        try { shown = await dec.DecodePacketAsync(packet); }
                        catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); whole = false; }
                        if (whole && (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon))) { failures.Add($"{f}: decoder != encoder reconstruction"); whole = false; }
                        if (shown != null && (shown.Format.SubsamplingX, shown.Format.SubsamplingY) != (ssX, ssY)) failures.Add($"{f}: the decoder says {shown.Format}");
                        expected.Add(recon);
                        packets.Add((packet, key));
                    }
                double luma = error[0] / (frames * w * h), colour = error[1] / (frames * 2 * cw * ch);
                if (whole && colour > 1.5 * luma + 0.5) failures.Add($"{tag}: luma error {luma:F2}, chroma error {colour:F2}");
                string ffmpeg = "not run";
                if (whole && FfmpegOracle.IsAvailable())
                {
                    var file = new MemoryStream();
                    using (var mux = new WebMWriter(file, leaveOpen: true))
                    {
                        int track = mux.AddVideoTrack(new WebMVideoTrack { CodecId = "V_VP9", Width = w, Height = h, DefaultDurationNs = 62_500_000 });
                        for (int n = 0; n < packets.Count; n++) mux.WriteFrame(track, packets[n].Bytes, (1000L * n + 8) / 16, packets[n].Key, 63);   // 16 fps
                        mux.Finish();
                    }
                    string format = rgb ? "gbrp" : chroma switch { yuv422 => "yuv422p", yuv440 => "yuv440p", yuv444 => "yuv444p", _ => "yuv420p" };
                    var theirs = FfmpegOracle.DecodeVideo(file.ToArray(), ".webm", format, w * h + 2 * cw * ch);
                    ffmpeg = $"{theirs.Count} pictures";
                    if (theirs.Count != expected.Count) failures.Add($"{tag}: ffmpeg shows {theirs.Count} pictures of {expected.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, expected.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(expected[n])) failures.Add($"{tag}: ffmpeg's picture {n} is not the encoder's reconstruction");
                }
                report.Add($"{tag}: {string.Join(", ", sizes)} B, luma error {luma:F2}, chroma {colour:F2}; ffmpeg {ffmpeg}");
            }
            using (var enc = new Vp9EncoderGpu(acc))
            {
                // a change of the format in mid stream is a new sequence; the planes have to have the format's size
                var (y, u, v) = Vp9SampledFrame(64, 48, 0, 1, 1);
                var full = Vp9SampledFrame(64, 48, 0, 0, 0);
                await enc.EncodeFrameAsync(y, u, v, 64, 48, 60);
                enc.Chroma = yuv444;
                await ThrowsAsync<ArgumentException>(() => enc.EncodeFrameAsync(y, u, v, 64, 48, 60), "4:2:0 planes for 4:4:4");
                if (!(await enc.EncodeFrameAsync(full.Y, full.U, full.V, 64, 48, 60)).IsKeyFrame) failures.Add("no key frame after a change of the chroma format");
                enc.Chroma = yuv420;
                enc.ColorSpace = Vp9ColorSpace.Srgb;
                await ThrowsAsync<InvalidOperationException>(() => enc.EncodeFrameAsync(y, u, v, 64, 48, 60), "sRGB with 4:2:0 planes");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 chroma formats, {frames} pictures and a hidden frame: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(16)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A lossless 4:4:4 key frame of noise: most coefficients take all the symbols one can take, more in a superblock than any 4:2:0 picture has. The parallel coder, which plans
    /// its launches by the most symbols a tile can have, writes the serial one's bytes, and they decode to the source.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_NoiseInThreeFullPlanes_IsCodedToItsEnd()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int w = 448, h = 256;   // 28 superblocks: by 4:2:0's limit one launch of the parallel coder's window would do
            var random = new Random(5);
            byte[] y = new byte[w * h], u = new byte[w * h], v = new byte[w * h];
            foreach (byte[] plane in new[] { y, u, v }) random.NextBytes(plane);
            using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true, Chroma = ChromaSampling.Yuv444 };
            using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false, Chroma = ChromaSampling.Yuv444 };
            using var dec = new Vp9DecoderGpu(acc);
            var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, 0);
            var (b, _) = await parallel.EncodeFrameAsync(y, u, v, w, h, 0);
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 lossless 4:4:4 noise {w}x{h}: {b.Length} B, {8.0 * b.Length / (3 * w * h):F2} bits a sample (serial {a.Length} B)");
            True(a.AsSpan().SequenceEqual(b), $"{b.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same");
            var shown = await dec.DecodePacketAsync(b);
            True(shown != null && shown.Planes.AsSpan().SequenceEqual(y.Concat(u).Concat(v).ToArray()), "the decoded planes are not the source");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

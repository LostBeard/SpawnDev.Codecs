// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Vp9EncoderGpu beyond 4:2:0 planes of 8 bits: VP9 profiles 1 to 3.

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
    /// has: with 4:4:4 it has every edge luma has. Above 8 bits its samples have two bytes, their low bits (<paramref name="fine"/>) a pattern of their own or 0.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9SampledFrame(int w, int h, int n, int ssX, int ssY, int depth = 8, bool fine = true)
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
        return (Vp9DeepPlane(y, depth, fine), Vp9DeepPlane(u, depth, fine), Vp9DeepPlane(v, depth, fine));
    }

    /// <summary>An 8-bit plane with samples of <paramref name="depth"/> bits.</summary>
    private static byte[] Vp9DeepPlane(byte[] plane, int depth, bool fine)
    {
        if (depth == 8) return plane;
        var samples = new int[plane.Length];
        for (int i = 0; i < plane.Length; i++) samples[i] = plane[i] << (depth - 8) | (fine ? (int)(unchecked((uint)i * 2654435761u) >> (40 - depth)) : 0);
        return Vp9TwoByteSamples(samples);
    }

    private static byte[] Vp9TwoByteSamples(int[] samples)
    {
        var bytes = new byte[2 * samples.Length];
        for (int i = 0; i < samples.Length; i++) (bytes[2 * i], bytes[2 * i + 1]) = ((byte)samples[i], (byte)(samples[i] >> 8));
        return bytes;
    }

    /// <summary>Sample <paramref name="k"/> of planes with samples of <paramref name="depth"/> bits.</summary>
    private static int Vp9SampleAt(byte[] planes, int k, int depth) => depth == 8 ? planes[k] : planes[2 * k] | planes[2 * k + 1] << 8;

    /// <summary>A stream's packets in a WebM file, 16 pictures a second.</summary>
    private static byte[] Vp9WebM(List<(byte[] Bytes, bool Key)> packets, int w, int h)
    {
        var file = new MemoryStream();
        using (var mux = new WebMWriter(file, leaveOpen: true))
        {
            int track = mux.AddVideoTrack(new WebMVideoTrack { CodecId = "V_VP9", Width = w, Height = h, DefaultDurationNs = 62_500_000 });
            for (int n = 0; n < packets.Count; n++) mux.WriteFrame(track, packets[n].Bytes, (1000L * n + 8) / 16, packets[n].Key, 63);
            mux.Finish();
        }
        return file.ToArray();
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
            var failures = await Vp9FormatFailuresAsync(acc, new[]
            {
                (yuv420, 8, 175, 143, 60, 0, false), (yuv422, 8, 175, 143, 60, 0, false), (yuv440, 8, 175, 143, 60, 0, false), (yuv444, 8, 175, 143, 60, 0, false),
                (yuv422, 8, 288, 288, 110, 0, false), (yuv440, 8, 288, 288, 110, 0, false), (yuv444, 8, 288, 288, 110, 0, false), (yuv444, 8, 288, 288, 20, 0, true),
                (yuv422, 8, 70, 50, 0, 0, false), (yuv440, 8, 70, 50, 0, 0, false), (yuv444, 8, 144, 72, 0, 0, true), (yuv444, 8, 528, 136, 90, 1, false), (yuv422, 8, 528, 136, 90, 1, false),
            });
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
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(16)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Lossless 4:4:4 key frames of noise, 8 and 12 bits: most coefficients take all the symbols one can take, more in a superblock than any 4:2:0 picture has. The parallel coder, which plans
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
            using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true, Chroma = ChromaSampling.Yuv444 };
            using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false, Chroma = ChromaSampling.Yuv444 };
            using var dec = new Vp9DecoderGpu(acc);
            foreach (int depth in new[] { 8, 12 })
            {
                byte[] Noise()
                {
                    var plane = new byte[depth == 8 ? w * h : 2 * w * h];
                    random.NextBytes(plane);
                    for (int k = 1; k < plane.Length && depth == 12; k += 2) plane[k] &= 15;
                    return plane;
                }
                byte[] y = Noise(), u = Noise(), v = Noise();
                serial.BitDepth = parallel.BitDepth = depth;
                var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, 0);
                var (b, _) = await parallel.EncodeFrameAsync(y, u, v, w, h, 0);
                Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 lossless 4:4:4 noise {w}x{h}, {depth} bits: {b.Length} B, {8.0 * b.Length / (3 * w * h):F2} bits a sample (serial {a.Length} B)");
                True(a.AsSpan().SequenceEqual(b), $"{depth} bits: {b.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same");
                var shown = await dec.DecodePacketAsync(b);
                True(shown != null && shown.Planes.AsSpan().SequenceEqual(y.Concat(u).Concat(v).ToArray()), $"{depth} bits: the decoded planes are not the source");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>As <see cref="Vp9EncoderGpu_ChromaFormats_DecodersShowWhatTheEncoderKeeps"/> with samples of 10 and 12 bits (profiles 2 and 3).</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_HighBitDepth_DecodersShowWhatTheEncoderKeeps()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const ChromaSampling yuv420 = ChromaSampling.Yuv420, yuv422 = ChromaSampling.Yuv422, yuv440 = ChromaSampling.Yuv440, yuv444 = ChromaSampling.Yuv444;
            var failures = await Vp9FormatFailuresAsync(acc, new[]
            {
                (yuv420, 10, 175, 143, 60, 0, false), (yuv420, 12, 175, 143, 60, 0, false), (yuv422, 10, 175, 143, 60, 0, false), (yuv444, 12, 175, 143, 60, 0, false),
                (yuv420, 10, 288, 288, 110, 0, false), (yuv440, 12, 288, 288, 110, 0, false), (yuv444, 10, 288, 288, 20, 0, true), (yuv420, 12, 288, 288, 5, 0, false),
                (yuv420, 10, 70, 50, 0, 0, false), (yuv422, 12, 70, 50, 0, 0, false), (yuv444, 12, 144, 72, 0, 0, true), (yuv420, 10, 528, 136, 90, 1, false),
            });
            using (var enc = new Vp9EncoderGpu(acc))
            using (var fresh = new Vp9EncoderGpu(acc))
            {
                // the encoder goes from one sample format to the other and back, each time with a key frame
                var (y, u, v) = Vp9SampledFrame(64, 48, 0, 1, 1);
                var deep = Vp9SampledFrame(64, 48, 0, 1, 1, 10);
                var first = await enc.EncodeFrameAsync(y, u, v, 64, 48, 60);
                enc.BitDepth = 10;
                await ThrowsAsync<ArgumentException>(() => enc.EncodeFrameAsync(y, u, v, 64, 48, 60), "a byte a sample for 10 bits");
                if (!(await enc.EncodeFrameAsync(deep.Y, deep.U, deep.V, 64, 48, 60)).IsKeyFrame) failures.Add("no key frame after a change of the bit depth");
                enc.BitDepth = 8;
                var (back, key) = await enc.EncodeFrameAsync(y, u, v, 64, 48, 60);
                if (!key || !back.AsSpan().SequenceEqual(first.Bytes)) failures.Add("back at 8 bits: not the first frame's bytes");
                await ThrowsAsync<ArgumentOutOfRangeException>(() => { enc.BitDepth = 9; return Task.CompletedTask; }, "9 bits");
                // samples above the largest count as the largest
                int[] tooLarge = Enumerable.Range(0, 64 * 48).Select(k => k % 3 == 0 ? 65535 : k % 1024).ToArray(), chroma = Enumerable.Repeat(512, 32 * 24).ToArray();
                fresh.BitDepth = 10;
                await fresh.EncodeFrameAsync(Vp9TwoByteSamples(tooLarge), Vp9TwoByteSamples(chroma), Vp9TwoByteSamples(chroma), 64, 48, 0);
                var kept = await fresh.ReadReconAsync();
                if (!kept.AsSpan(0, 2 * 64 * 48).SequenceEqual(Vp9TwoByteSamples(tooLarge.Select(k => Math.Min(k, 1023)).ToArray()))) failures.Add("samples above 1023 are not kept as 1023");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(16)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The same pictures with 8, 10 and 12 bits (the low bits 0), at the quantizer indices whose steps are 1, 4 and 16 times as large as nearly as VP9's tables have them (within 1
    /// percent), without and with adaptive quantization: sizes and errors stay as they are. A price, a lambda, a dead zone or a measure of the picture's activity that does not
    /// grow with the samples shows here.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_SamePictureAtEveryBitDepth_CostsTheSame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int w = 288, h = 288, frames = 5;
            var failures = new List<string>();
            var report = new List<string>();
            foreach (var (q8, adaptive) in new[] { (60, false), (150, false), (100, true) })
            {
                int bytes8 = 0;
                double error8 = 0;
                foreach (int depth in new[] { 8, 10, 12 })
                {
                    using var enc = new Vp9EncoderGpu(acc) { BitDepth = depth, Segments = adaptive ? Vp9Segments.AdaptiveQuantization() : null };
                    using var dec = new Vp9DecoderGpu(acc);
                    int step = Vp9Dequantizer.AcQuant(q8, 0) << (depth - 8), q = Enumerable.Range(1, 255).MinBy(i => Math.Abs(Vp9Dequantizer.AcQuant(i, 0, depth) - step)), bytes = 0;
                    double error = 0;
                    for (int n = 0; n < frames; n++)
                    {
                        var (y, u, v) = Vp9SampledFrame(w, h, n, 1, 1, depth, fine: false);
                        var (packet, _) = await enc.EncodeFrameAsync(y, u, v, w, h, q);
                        bytes += packet.Length;
                        byte[] recon = await enc.ReadReconAsync(), source = y.Concat(u).Concat(v).ToArray();
                        var shown = await dec.DecodePacketAsync(packet);
                        if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"q {q}, {depth} bits, picture {n}: decoder != encoder reconstruction");
                        for (int k = 0; k < w * h * 3 / 2; k++) error += Math.Pow((Vp9SampleAt(recon, k, depth) - Vp9SampleAt(source, k, depth)) / (double)(1 << (depth - 8)), 2);
                    }
                    error /= frames * w * h * 3 / 2;
                    if (depth == 8) (bytes8, error8) = (bytes, error);
                    else if (Math.Abs(bytes - bytes8) > 0.05 * bytes8 || error > 1.1 * error8) failures.Add($"q {q}{(adaptive ? " adaptive" : "")}, {depth} bits: {bytes} B, squared error {error:F2}; with 8 bits {bytes8} B, {error8:F2}");
                    report.Add($"q {q}{(adaptive ? " adaptive" : "")}, {depth} bits: {bytes} B, squared error {error:F3}");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 the same {frames} pictures at every bit depth: " + string.Join("; ", report));
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// 12-bit pictures that are black, white and black and white squares, nearly without loss: one coefficient of a large transform would be more than a level and a decoder's
    /// coefficient can hold. The encoder has to see that and take smaller ones.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_FullScaleStepsAt12Bits_StayInRange()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int w = 192, h = 128, white = 4095;
            var failures = new List<string>();
            var report = new List<string>();
            foreach (bool intraBlocks in new[] { false, true })
            {
                using var enc = new Vp9EncoderGpu(acc) { BitDepth = 12, IntraBlocks = intraBlocks };
                using var dec = new Vp9DecoderGpu(acc);
                var packets = new List<(byte[] Bytes, bool Key)>();
                var expected = new List<byte[]>();
                for (int n = 0; n < 4; n++)
                {
                    int Sample(int col, int row) => n == 0 ? 0 : n == 1 ? white : ((col >> 5) + (row >> 5) + n) % 2 * white;   // in luma pixels
                    byte[] Plane(int ss) => Vp9TwoByteSamples(Enumerable.Range(0, (w >> ss) * (h >> ss)).Select(k => Sample(k % (w >> ss) << ss, k / (w >> ss) << ss)).ToArray());
                    byte[] y = Plane(0), c = Plane(1), source = y.Concat(c).Concat(c).ToArray();
                    var (bytes, key) = await enc.EncodeFrameAsync(y, c, c, w, h, 1);
                    byte[] recon = await enc.ReadReconAsync();
                    int worst = 0;
                    for (int k = 0; k < source.Length / 2; k++) worst = Math.Max(worst, Math.Abs(Vp9SampleAt(recon, k, 12) - Vp9SampleAt(source, k, 12)));
                    if (worst > 8) failures.Add($"picture {n}{(intraBlocks ? "" : ", no intra blocks")}: a sample is {worst} of {white} off");
                    var shown = await dec.DecodePacketAsync(bytes);
                    if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"picture {n}{(intraBlocks ? "" : ", no intra blocks")}: decoder != encoder reconstruction");
                    report.Add($"{bytes.Length} B, at most {worst} off");
                    packets.Add((bytes, key));
                    expected.Add(recon);
                }
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideo(Vp9WebM(packets, w, h), ".webm", "yuv420p12le", w * h * 3);
                    for (int n = 0; n < expected.Count; n++)
                        if (n >= theirs.Count || !theirs[n].AsSpan().SequenceEqual(expected[n])) failures.Add($"picture {n}{(intraBlocks ? "" : ", no intra blocks")}: ffmpeg's is another");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 12 bits black, white, squares, squares at q 1, without and with intra blocks: " + string.Join("; ", report));
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// For each format (chroma, bits, size, quantizer, log2 of the tiles, RGB): key frame, inter frames, a hidden intra-only frame and one that is shown again; both bool coders,
    /// our decoder and ffmpeg against the encoder's reconstruction. Prints the sizes and errors (in 8-bit steps), returns what is wrong.
    /// </summary>
    private static async Task<List<string>> Vp9FormatFailuresAsync(Accelerator acc, (ChromaSampling Chroma, int Depth, int W, int H, int Q, int Tiles, bool Rgb)[] formats)
    {
        const int frames = 7, later = 4, shows = 6;   // before picture 4 a hidden intra-only frame; in place of picture 6 that one is shown
        var failures = new List<string>();
        var report = new List<string>();
        foreach (var (chroma, depth, w, h, q, tiles, rgb) in formats)
        {
            int ssX = chroma.SubsamplingX(), ssY = chroma.SubsamplingY(), cw = (w + ssX) >> ssX, ch = (h + ssY) >> ssY;
            string tag = $"{chroma} {depth} bits {w}x{h} q{q}{(rgb ? " RGB" : "")}{(tiles != 0 ? " tiles" : "")}";
            Vp9EncoderGpu Encoder(bool serialCoder) => new(acc)
                { SerialEntropy = serialCoder, Chroma = chroma, BitDepth = depth, ColorSpace = rgb ? Vp9ColorSpace.Srgb : chroma == ChromaSampling.Yuv420 && depth == 8 ? Vp9ColorSpace.Bt601 : Vp9ColorSpace.Bt709, GoldenInterval = 3, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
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
                        var (y, u, v) = Vp9SampledFrame(w, h, pass == 0 ? shows : n, ssX, ssY, depth);
                        serial.Frame = parallel.Frame = pass == 0 ? new() { Show = false, IntraOnly = true, RefreshLast = false, RefreshAltRef = true } : n >= later ? new() { AltRefSignBias = true } : null;
                        var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q);
                        (bytes, key) = await parallel.EncodeFrameAsync(y, u, v, w, h, q);
                        if (key != (n == 0)) failures.Add($"{f}: {(key ? "a" : "no")} key frame");
                        if (!a.AsSpan().SequenceEqual(bytes)) { failures.Add($"{f}: {bytes.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); whole = false; }
                        recon = await parallel.ReadReconAsync();
                        byte[] source = y.Concat(u).Concat(v).ToArray();
                        if (recon.Length != source.Length) { failures.Add($"{f}: a reconstruction of {recon.Length} bytes for {source.Length}"); whole = false; break; }
                        if (q == 0 && !recon.AsSpan().SequenceEqual(source)) failures.Add($"{f}: lossless, but not the source");
                        for (int k = 0; k < w * h + 2 * cw * ch; k++) error[k < w * h ? 0 : 1] += Math.Abs(Vp9SampleAt(recon, k, depth) - Vp9SampleAt(source, k, depth)) / (double)(1 << (depth - 8));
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
                    if (shown != null && (shown.Format.SubsamplingX, shown.Format.SubsamplingY, shown.Format.BitDepth) != (ssX, ssY, depth)) failures.Add($"{f}: the decoder says {shown.Format}");
                    expected.Add(recon);
                    packets.Add((packet, key));
                }
            double luma = error[0] / (frames * w * h), colour = error[1] / (frames * 2 * cw * ch);
            if (whole && colour > 1.5 * luma + 0.5) failures.Add($"{tag}: luma error {luma:F2}, chroma error {colour:F2}");
            string ffmpeg = "not run";
            if (whole && FfmpegOracle.IsAvailable())
            {
                string format = (rgb ? "gbrp" : chroma switch { ChromaSampling.Yuv422 => "yuv422p", ChromaSampling.Yuv440 => "yuv440p", ChromaSampling.Yuv444 => "yuv444p", _ => "yuv420p" })
                    + (depth == 8 ? "" : $"{depth}le");
                var theirs = FfmpegOracle.DecodeVideo(Vp9WebM(packets, w, h), ".webm", format, (w * h + 2 * cw * ch) * (depth == 8 ? 1 : 2));
                ffmpeg = $"{theirs.Count} pictures";
                if (theirs.Count != expected.Count) failures.Add($"{tag}: ffmpeg shows {theirs.Count} pictures of {expected.Count}");
                for (int n = 0; n < Math.Min(theirs.Count, expected.Count); n++)
                    if (!theirs[n].AsSpan().SequenceEqual(expected[n])) failures.Add($"{tag}: ffmpeg's picture {n} is not the encoder's reconstruction");
            }
            report.Add($"{tag}: {string.Join(", ", sizes)} B, luma error {luma:F2}, chroma {colour:F2}; ffmpeg {ffmpeg}");
        }
        Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 formats, {frames} pictures and a hidden frame: " + string.Join(" | ", report));
        return failures;
    }
}

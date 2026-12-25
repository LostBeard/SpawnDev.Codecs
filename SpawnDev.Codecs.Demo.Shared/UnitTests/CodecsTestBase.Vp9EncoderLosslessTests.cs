// Lossless VP9 (quantizer 0): what a decoder shows is the source, every byte. By our own decoder, by FFmpeg (run as a black-box
// executable), and in files: two files of the same frames, coded in different ways, can only show the same pictures if both are exact.

using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Every pixel 0 or 255 by chance: the largest residuals and levels there are, and nothing to predict them from.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9ExtremeNoiseFrame(int w, int h, int n)
    {
        var random = new Random(31 + n);
        byte[] Plane(int size)
        {
            var p = new byte[size];
            for (int i = 0; i < size; i++) p[i] = (byte)(random.Next(2) * 255);
            return p;
        }
        int chroma = (w + 1) / 2 * ((h + 1) / 2);
        return (Plane(w * h), Plane(chroma), Plane(chroma));
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_Lossless_EveryPixelComesBack()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            var failures = new List<string>();
            var report = new List<string>();
            // the last frame is the one before it again; the lossy frame between lossless ones: nothing of either kind may stay behind
            int[] quantizers = { 0, 0, 90, 0, 0 };
            foreach (var (name, picture) in new (string, Func<int, int, int, (byte[] Y, byte[] U, byte[] V)>)[] { ("shapes", Vp9NewPatchesFrame), ("noise", Vp9ExtremeNoiseFrame) })
                foreach (var (w, h, tiles) in new[] { (288, 288, 0), (70, 50, 0), (200, 9, 0), (9, 200, 0), (520, 136, 1) })
                {
                    string tag = $"{name} {w}x{h}";
                    using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    // without the choices, and without a lambda: the other way through the same kernels
                    using var plain = new Vp9EncoderGpu(acc) { TileColumnsLog2 = tiles, TileRowsLog2 = tiles, SmallBlocks = false, LargeBlocks = false, LargeIntraBlocks = false, IntraBlocks = false,
                        SwitchableFilters = false, GoldenReferences = false, InterLambdaDivisor = 0 };
                    using var dec = new Vp9DecoderGpu(acc);
                    long bytes = 0, plainBytes = 0, raw = 0;
                    var sizes = new List<int>();
                    for (int n = 0; n < quantizers.Length; n++)
                    {
                        string f = $"{tag} frame {n}";
                        int q = quantizers[n];
                        var (y, u, v) = picture(w, h, Math.Min(n, quantizers.Length - 2));
                        byte[] source = y.Concat(u).Concat(v).ToArray();
                        var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q);
                        var (b, _) = await parallel.EncodeFrameAsync(y, u, v, w, h, q);
                        if (!a.AsSpan().SequenceEqual(b)) { failures.Add($"{f}: {b.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); break; }
                        var recon = await parallel.ReadReconAsync();
                        Vp9VideoFrame? shown;
                        try { shown = await dec.DecodePacketAsync(b); }
                        catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); break; }
                        if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) { failures.Add($"{f}: decoder != encoder reconstruction"); break; }
                        var (c, _) = await plain.EncodeFrameAsync(y, u, v, w, h, q);
                        sizes.Add(b.Length);
                        if (q != 0) continue;
                        if (!recon.AsSpan().SequenceEqual(source)) failures.Add($"{f}: not the source, squared error {SquaredError(source, recon)}");
                        long plainError = SquaredError(source, await plain.ReadReconAsync());
                        if (plainError != 0) failures.Add($"{f} without choices: not the source, squared error {plainError}");
                        if (parallel.LastFilterLevel != 0) failures.Add($"{f}: loop filter level {parallel.LastFilterLevel}");
                        var transforms = await parallel.ReadTransformSizesAsync();
                        if (transforms.Where((_, k) => k % 4 != 0).Any(k => k != 0)) failures.Add($"{f}: transforms larger than 4x4: {string.Join(" / ", transforms)}");
                        bytes += b.Length;
                        plainBytes += c.Length;
                        raw += source.Length;
                    }
                    report.Add($"{tag}: {string.Join(" ", sizes)} B, {8.0 * bytes / Math.Max(raw, 1):0.00} bits a sample, without choices {plainBytes} B for {bytes}");
                    if (w != 288 || sizes.Count != quantizers.Length) continue;
                    if (bytes > plainBytes) failures.Add($"{tag}: {bytes} bytes, without choices {plainBytes}");
                    if (name == "shapes" && bytes >= raw) failures.Add($"{tag}: {bytes} bytes for {raw} bytes of pictures");
                    if (sizes[^1] > 200) failures.Add($"{tag}: {sizes[^1]} bytes for a picture that is there already");   // an expectation: every block skipped
                }
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossless, quantizers {string.Join(" ", quantizers)}: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader,DesktopOnly")]
    public async Task Vp9EncoderGpu_Lossless_FfmpegShowsTheSource()
    {
        FfmpegOracle.RequireAvailable();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int frames = 6;
            var failures = new List<string>();
            foreach (var (name, picture) in new (string, Func<int, int, int, (byte[] Y, byte[] U, byte[] V)>)[] { ("shapes", Vp9NewPatchesFrame), ("noise", Vp9ExtremeNoiseFrame) })
                foreach (var (w, h) in new[] { (176, 144), (70, 50) })
                {
                    var file = new MemoryStream();
                    var sources = new List<byte[]>();
                    using (var enc = new Vp9EncoderGpu(acc))
                    using (var mux = new WebMWriter(file, leaveOpen: true))
                    {
                        int track = mux.AddVideoTrack(new WebMVideoTrack { CodecId = "V_VP9", Width = w, Height = h, DefaultDurationNs = 62_500_000 });
                        for (int n = 0; n < frames; n++)
                        {
                            var (y, u, v) = picture(w, h, n);
                            sources.Add(y.Concat(u).Concat(v).ToArray());
                            var (bytes, key) = await enc.EncodeFrameAsync(y, u, v, w, h, baseQIndex: 0);
                            mux.WriteFrame(track, bytes, (1000L * n + 8) / 16, key, 63);   // 16 fps
                        }
                        mux.Finish();
                    }
                    var shown = FfmpegOracle.DecodeVideoI420(file.ToArray(), ".webm", w, h);
                    if (shown.Count != frames) { failures.Add($"{name} {w}x{h}: ffmpeg decoded {shown.Count} frames, expected {frames}"); continue; }
                    for (int n = 0; n < frames; n++)
                        if (!shown[n].AsSpan().SequenceEqual(sources[n])) failures.Add($"{name} {w}x{h} frame {n}: ffmpeg does not show the source");
                }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Vp9_Lossless_KeyAndInterFramesShowTheSamePictures()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 80, h = 50, n = 4;
            var frames = Enumerable.Range(0, n).Select(k => Vp9AppearingPatchesFrame(w, h, k).Y.Select(p => p / 255f).ToArray()).ToList();   // most of a picture is in the one before
            using var enc = new VideoFileEncoderGpu(acc);
            async Task<(List<byte[]> Pictures, int Bytes, int Inter)> ShownAsync(int q, int keyInterval)
            {
                var file = await enc.EncodeAsync(frames, w, h, 24, 1, null, new VideoFileEncodeOptions { Container = VideoContainer.WebM, QIndex = q, KeyFrameInterval = keyInterval, FrameChannels = 1 });
                var packets = Vp9Packets.ReadFile(file).ToList();
                Equal(n, packets.Count);
                Equal(q == 0, new Vp9HeaderReader().ReadFrame(packets[0]).Lossless);
                using var dec = new Vp9DecoderGpu(acc);
                var pictures = new List<byte[]>();
                foreach (var packet in packets) pictures.Add((await dec.DecodePacketAsync(packet))!.Planes.ToArray());
                return (pictures, packets.Sum(p => p.Length), packets.Count(p => (p[0] & 0b1100) == 0b0100));   // profile 0: show_existing_frame 0, frame_type 1
            }
            var inter = await ShownAsync(0, 128);
            var keys = await ShownAsync(0, 1);
            var lossy = await ShownAsync(1, 128);
            True(inter.Inter > 0 && keys.Inter == 0, $"{inter.Inter} inter frames in the file with one key frame at least every 128, {keys.Inter} in the one with key frames only: nothing is compared");
            True(inter.Bytes < keys.Bytes, $"{inter.Bytes} B with {inter.Inter} inter frames, {keys.Bytes} B with key frames only");
            for (int k = 0; k < n; k++)
                True(inter.Pictures[k].AsSpan().SequenceEqual(keys.Pictures[k]), $"frame {k}: a key frame and an inter frame show different pictures");
            Console.WriteLine($"[report] {acc.AcceleratorType}: lossless file {inter.Bytes} B of video ({inter.Inter} of {n} frames are inter frames), key frames only {keys.Bytes} B, quantizer 1 {lossy.Bytes} B, " +
                $"its squared error {Enumerable.Range(0, n).Sum(k => SquaredError(keys.Pictures[k], lossy.Pictures[k]))}");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(frames, w, h, 24, 1, null, new VideoFileEncodeOptions { FrameChannels = 1, QIndex = 0, VideoBitrate = 500_000 }));
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(frames, w, h, 24, 1, null, new VideoFileEncodeOptions { FrameChannels = 1, QIndex = 256 }));
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(frames, w, h, 24, 1, null, new VideoFileEncodeOptions { FrameChannels = 1, Codec = VideoCodec.Av1, QIndex = -1 }));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

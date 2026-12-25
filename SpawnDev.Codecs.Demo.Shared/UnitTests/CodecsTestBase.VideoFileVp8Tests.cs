// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoFileEncoderGpu with VideoCodec.Vp8 (Vp8InterFrameEncoderGpu: key frames with every intra mode, inter frames, the loop
// filter): a smooth picture that pans, with a scene cut half way. Against the same clip coded with key frames only, the file must
// be much smaller at about the same quality, with a key frame at the start, at the cut and nowhere else; with KeyFrameInterval
// also at its frames. WebM and Matroska: our decoder (Vp8DecoderGpu) and ffmpeg (libvpx) decode the same pictures; MP4 (vp08):
// ffmpeg decodes the WebM's pictures.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 900000)]
    public async Task VideoFileEncoder_Vp8_KeyAndInterFrames_AllContainers()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 352, h = 288, frames = 12, cut = 6;
            var luma = Enumerable.Range(0, frames).Select(f => Av1SmoothPan(w, h, f < cut ? 1 : 1.7, f < cut ? f : f + 100)).ToList();
            var rgb = luma.Select((y, f) => y.Select(v => (f < cut ? v : 255 - v) / 255f).ToArray()).ToList();
            var expected = luma.Select((y, f) => y.Select(v => (byte)Math.Round(16 + 219 * (f < cut ? v : 255 - v) / 255.0)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            List<byte[]>? webmPictures = null;

            async Task<(byte[] File, double Error, int[] Keys)> EncodeAsync(string name, VideoContainer container, int? interval)
            {
                var options = new VideoFileEncodeOptions { Codec = VideoCodec.Vp8, Container = container, QIndex = 30, KeyFrameInterval = interval, FrameChannels = 1 };
                byte[] file = await encoder.EncodeAsync(rgb, w, h, 24, 1, null, options);
                byte[] host = await encoder.EncodeWithHostPacketsAsync(rgb, w, h, 24, 1, null, options);
                if (!file.AsSpan().SequenceEqual(host)) failures.Add($"{name}: the file built on the accelerator differs from the one built from host packets");
                string ext = container == VideoContainer.Mp4 ? ".mp4" : container == VideoContainer.Mkv ? ".mkv" : ".webm";
                var pictures = new List<byte[]>();
                int[] keys = Array.Empty<int>();
                if (container != VideoContainer.Mp4)
                {
                    using var dec = new Vp8DecoderGpu(acc);
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                    keys = Vp8Packets.ReadFile(file).Select((p, i) => (p.Length > 0 && (p[0] & 1) == 0) ? i : -1).Where(i => i >= 0).ToArray();   // tag bit 0: 0 = key frame
                    if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                }
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, ext, w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    var ours = container == VideoContainer.Mp4 ? webmPictures : pictures;
                    for (int f = 0; ours != null && f < Math.Min(theirs.Count, ours.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(ours[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                    if (pictures.Count == 0) pictures = theirs;
                }
                double error = 0;
                for (int f = 0; f < Math.Min(frames, pictures.Count); f++) error += LumaMae(pictures[f], expected[f], w, h) / frames;
                return (file, error, keys);
            }

            var keyOnly = await EncodeAsync("WebM, key frames only", VideoContainer.WebM, 1);
            var inter = await EncodeAsync("WebM, default", VideoContainer.WebM, null);
            using (var dec = new Vp8DecoderGpu(acc))
            {
                webmPictures = new List<byte[]>();
                await foreach (var f in dec.DecodeFileAsync(inter.File)) webmPictures.Add(f.Planes);
            }
            var mkv = await EncodeAsync("Matroska, interval 4", VideoContainer.Mkv, 4);
            var mp4 = await EncodeAsync("MP4 (vp08), default", VideoContainer.Mp4, null);
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP8 {frames} frames {w}x{h} q30: key frames only {keyOnly.File.Length} B (luma MAE {keyOnly.Error:F2}), " +
                $"inter frames {inter.File.Length} B ({inter.Error:F2}), key frames at {string.Join(",", inter.Keys)}; Matroska with interval 4 {mkv.File.Length} B, " +
                $"key frames at {string.Join(",", mkv.Keys)}; MP4 {mp4.File.Length} B; ffmpeg {FfmpegVerdict(failures, "")}");
            if (!keyOnly.Keys.SequenceEqual(Enumerable.Range(0, frames))) failures.Add($"key frames only: key frames at {string.Join(",", keyOnly.Keys)}");
            if (!inter.Keys.SequenceEqual(new[] { 0, cut })) failures.Add($"default: key frames at {string.Join(",", inter.Keys)}, expected 0,{cut}");
            if (!mkv.Keys.SequenceEqual(new[] { 0, 4, cut, 10 })) failures.Add($"interval 4: key frames at {string.Join(",", mkv.Keys)}, expected 0,4,{cut},10");
            // VP8's inter frames (V1 - V3: 16x16 vectors, default probabilities) save less than AV1's (under half): 2026-12-21 64 % of the
            // key-frames-only file at a LOWER error. The bound is what they do now; V4 (probability updates, SPLITMV, golden) tightens it
            if (inter.File.Length * 4 > keyOnly.File.Length * 3) failures.Add($"inter frames: {inter.File.Length} bytes, more than 75 % of the {keyOnly.File.Length} with key frames only");
            if (inter.Error > keyOnly.Error + 0.05) failures.Add($"inter frames: luma error {inter.Error:F2}, key frames only {keyOnly.Error:F2}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Hidden alt-ref frames in a file (AltRefInterval): a picture some frames ahead is coded first and shown by nobody. Our decoder and ffmpeg show as many
    /// pictures as were encoded, the same ones, over a scene cut and in WebM and MKV; every shown frame has one packet, every hidden one another. The report
    /// compares sizes and errors with a file without them, for three quantizers of the hidden frames. MP4 and an interval of 1 are refused.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public Task VideoFileEncoder_Vp8_HiddenAltRefFrames() => HiddenAltRefFramesAsync(VideoCodec.Vp8, cut: 15);

    /// <summary>
    /// As VP8's, but a hidden frame shares the packet of the next shown one, so MP4 can have them too, and one byte shows it when its time comes. The scene cut comes where
    /// the next hidden frame would be coded, which would be a picture of the new scene: there must be none, and the new scene starts with a key frame.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task VideoFileEncoder_Vp9_HiddenAltRefFrames() => HiddenAltRefFramesAsync(VideoCodec.Vp9, cut: 13);

    private async Task HiddenAltRefFramesAsync(VideoCodec codec, int cut)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 352, h = 288, frames = 26, interval = 6;
            bool vp9 = codec == VideoCodec.Vp9;
            // A pan with noise of its own in each frame (as a camera's), another picture from the cut on. VP9 has less noise: at its lower quantizer all of the noise would be coded, and a noisy
            // picture predicted from another noisy one costs more than the picture alone, so that every frame would rightly be a key frame. And its other picture is of another kind (squares):
            // blocks of the same waves in another phase can be found again, and then there is no cut.
            float noise = vp9 ? 0.3f : 1f;
            float[] Grey(int t)
            {
                var plane = Vp8PanPlane(w, h, 1, 1.25, 0.5, t < cut ? t : t + 100, t < cut ? 0 : 3);
                if (vp9 && t >= cut)
                    for (int k = 0; k < w * h; k++) plane[k] = (byte)((((k % w + 2 * t) / 24 + (k / w + t) / 20) & 1) != 0 ? 60 : 200);
                var f = new float[w * h];
                for (int k = 0; k < w * h; k++)
                {
                    uint r = (uint)(k * 7919 + t * 104729 + 12345) * 2654435761u;
                    r ^= r >> 15; r *= 2246822519u; r ^= r >> 13;
                    f[k] = Math.Clamp((plane[k] * 0.8f + 25 + ((r & 15) - 7.5f) * noise) / 255, 0, 1);
                }
                return f;
            }
            var clip = Enumerable.Range(0, frames).Select(Grey).ToList();
            var expected = clip.Select(f => f.Select(v => 16 + 219 * (double)v).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();

            async Task<(int Bytes, double Mae, int Hidden, int Keys, int Again, List<byte[]> Pictures)> EncodeAsync(string name, int? altInterval, int quantizerOffset, int q, VideoContainer container = VideoContainer.WebM)
            {
                encoder.AltRefQuantizerOffset = quantizerOffset;
                byte[] file = await encoder.EncodeAsync(clip, w, h, 25, 1, null, new VideoFileEncodeOptions
                    { Codec = codec, Container = container, QIndex = q, FrameChannels = 1, AltRefInterval = altInterval });
                var pictures = new List<byte[]>();
                if (container == VideoContainer.Mp4)   // our file decoders read WebM and MKV
                {
                    if (FfmpegOracle.IsAvailable()) pictures = FfmpegOracle.DecodeVideoI420(file, ".mp4", w, h);
                    return (file.Length, 0, 0, 0, 0, pictures);
                }
                if (vp9)
                {
                    using var dec = new Vp9DecoderGpu(acc);
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                }
                else
                {
                    using var dec = new Vp8DecoderGpu(acc);
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                }
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, container == VideoContainer.Mkv ? ".mkv" : ".webm", w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                }
                double mae = 0;
                for (int f = 0; f < pictures.Count; f++)
                    for (int k = 0; k < w * h; k++) mae += Math.Abs(pictures[f][k] - expected[f][k]) / ((double)w * h * frames);
                if (vp9)
                {
                    // the first byte: frame marker and profile (4 bits), show_existing_frame, then 0 for a key frame, show_frame
                    var all = Vp9Packets.ReadFile(file).ToList();
                    var coded = all.SelectMany(p => Vp9Packets.Split(p).Select(f => p[f.Offset])).ToList();
                    int unseen = coded.Count(b => (b & 8) == 0 && (b & 2) == 0), starts = all.Count(p => (p[0] & 12) == 0);
                    if (all.Count != frames || coded.Count != frames + unseen) failures.Add($"{name}: {all.Count} packets with {coded.Count} frames, {unseen} of them hidden, for {frames} pictures");
                    if (starts != 2) failures.Add($"{name}: {starts} key frames, expected the first picture and the cut");
                    if ((all[cut][0] & 12) != 0) failures.Add($"{name}: the packet of picture {cut}, another scene, does not start with a key frame");
                    return (file.Length, mae, unseen, starts, coded.Count(b => (b & 8) != 0), pictures);
                }
                var packets = Vp8Packets.ReadFile(file).ToList();
                int hidden = packets.Count(p => p.Length > 0 && (p[0] >> 4 & 1) == 0), keys = packets.Count(p => p.Length > 0 && (p[0] & 1) == 0);
                if (packets.Count != frames + hidden) failures.Add($"{name}: {packets.Count} packets, {hidden} of them hidden, {frames} frames");
                return (file.Length, mae, hidden, keys, 0, pictures);
            }
            string lines = "";
            List<byte[]>? first = null;   // the pictures of the first file with hidden frames
            foreach (int q in vp9 ? new[] { 60, 120 } : new[] { 30, 70 })
            {
                var none = await EncodeAsync($"q{q}, no hidden frames", null, 0, q);
                if (none.Hidden != 0) failures.Add($"q{q}: {none.Hidden} hidden frames without asking");
                lines += $"; q{q}: none {none.Bytes} B (luma MAE {none.Mae:F3}, {none.Keys} key frames)";
                foreach (int offset in new[] { 0, -10, -20 })
                {
                    var with = await EncodeAsync($"q{q}, hidden frames {offset}", interval, offset, q);
                    lines += $", every {interval} at q{offset:+0;-0;+0} {with.Bytes} B ({with.Mae:F3}, {with.Hidden} hidden{(vp9 ? $", {with.Again} shown by a byte" : "")}, {with.Keys} key frames)";
                    first ??= with.Pictures;
                    if (vp9 && with.Again != with.Hidden) failures.Add($"q{q}: {with.Hidden} hidden frames, {with.Again} of them shown later");
                    if (with.Hidden < 3) failures.Add($"q{q}: {with.Hidden} hidden frames, expected one every {interval} frames");
                }
            }
            var mkv = await EncodeAsync("MKV", interval, 0, vp9 ? 60 : 30, VideoContainer.Mkv);
            if (mkv.Hidden < 3) failures.Add($"MKV: {mkv.Hidden} hidden frames");
            encoder.AltRefQuantizerOffset = 0;
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("interval 1", 1, 0, 30), "a hidden frame for each frame");
            if (vp9)
            {
                var mp4 = await EncodeAsync("MP4", interval, 0, 60, VideoContainer.Mp4);
                if (FfmpegOracle.IsAvailable() && (mp4.Pictures.Count != frames || !mp4.Pictures.Zip(first!).All(p => p.First.AsSpan().SequenceEqual(p.Second))))
                    failures.Add($"MP4: ffmpeg shows {mp4.Pictures.Count} pictures of {frames}, or others than the WebM file has");
            }
            else await ThrowsAsync<NotSupportedException>(() => EncodeAsync("MP4", interval, 0, 30, VideoContainer.Mp4), "hidden frames in MP4");
            Console.WriteLine($"[report] {acc.AcceleratorType}: {codec} files with hidden alt-ref frames, {frames} frames {w}x{h}, a cut at {cut}{lines}; ffmpeg {FfmpegVerdict(failures, "")}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The VP8 options of a file: token partitions (the same pictures, each frame a few bytes longer), a region of interest that changes sides
    /// during the clip (a segment map for each frame: the finer side's error must follow it), one map for the clip, adaptive quantization over a
    /// scene cut, and options that make no sense. Our decoder and ffmpeg show the same pictures; the encoder keeps nothing for the next file.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task VideoFileEncoder_Vp8_SegmentsAndTokenPartitions()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 352, h = 288, frames = 8, cut = 4, swap = 2, mbCols = 22, mbs = 22 * 18;
            // fine detail everywhere (every block has a residual), panning; another picture from the cut on
            float[] Grey(int t)
            {
                var plane = Vp8PanPlane(w, h, 1, 0.75, 0.25, t < cut ? t : t + 100, 0);
                var f = new float[w * h];
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        double v = plane[y * w + x] * 0.7 + 38 + 24 * Math.Sin((x - 0.75 * t) * 1.9 + y * 0.7) * Math.Cos((y - 0.25 * t) * 1.6);
                        f[y * w + x] = (float)Math.Clamp((t < cut ? v : 255 - v) / 255, 0, 1);
                    }
                return f;
            }
            var clip = Enumerable.Range(0, frames).Select(Grey).ToList();
            var expected = clip.Select(f => f.Select(v => (byte)Math.Round(16 + 219 * v)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();

            async Task<(byte[] File, List<byte[]> Pictures, int[] Lengths, int[] Keys)> EncodeAsync(string name, int? partitions, Vp8Segments? segments,
                Vp8FilterOptions? filter = null, Vp8QuantizerDeltas quantizer = default, Vp8Version version = 0)
            {
                byte[] file = await encoder.EncodeAsync(clip, w, h, 24, 1, null, new VideoFileEncodeOptions
                {
                    Codec = VideoCodec.Vp8, Container = VideoContainer.WebM, QIndex = 45, FrameChannels = 1, Vp8TokenPartitions = partitions, Vp8Segments = segments,
                    Vp8Filter = filter, Vp8QuantizerDeltas = quantizer, Vp8Version = version,
                });
                var pictures = new List<byte[]>();
                using (var dec = new Vp8DecoderGpu(acc))
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                }
                var packets = Vp8Packets.ReadFile(file).ToList();
                return (file, pictures, packets.Select(p => p.Length).ToArray(), packets.Select((p, i) => p.Length > 0 && (p[0] & 1) == 0 ? i : -1).Where(i => i >= 0).ToArray());
            }
            // the luma error of the left (0) or right (1) half of frame f
            double Half(List<byte[]> pictures, int f, int side)
            {
                if (f >= pictures.Count) return double.NaN;
                long sum = 0;
                for (int y = 0; y < h; y++)
                    for (int x = side * w / 2; x < (side + 1) * w / 2; x++) sum += Math.Abs(pictures[f][y * w + x] - expected[f][y * w + x]);
                return sum / (w / 2.0 * h);
            }
            // segment 1 (finer) on one half, segment 0 (coarser) on the other
            byte[] Map(int fine) => Enumerable.Range(0, mbs).Select(k => (byte)((k % mbCols >= mbCols / 2 ? 1 : 0) == fine ? 1 : 0)).ToArray();
            Vp8Segments Region(ArrayView1D<byte, Stride1D.Dense> map) => new() { Quantizer = new[] { 40, -35, 0, 0 }, Map = map };

            var plain = await EncodeAsync("default", null, null);
            var eight = await EncodeAsync("8 partitions", 8, null);
            for (int f = 0; f < frames; f++)
            {
                int more = eight.Lengths[f] - plain.Lengths[f];
                if (more is < 21 or > 70) failures.Add($"8 partitions, frame {f}: {more} bytes more than with one, expected 21 .. 70");
                if (!eight.Pictures[f].AsSpan().SequenceEqual(plain.Pictures[f])) failures.Add($"8 partitions, frame {f}: another picture than with one");
            }

            // the finer half: left, from frame `swap` on right
            using var moving = acc.Allocate1D(Enumerable.Range(0, frames).SelectMany(f => Map(f < swap ? 0 : 1)).ToArray());
            var region = await EncodeAsync("a map for each frame", null, Region(moving.View));
            string errors = string.Join(", ", Enumerable.Range(0, frames).Select(f => $"{Half(region.Pictures, f, 0):F2}/{Half(region.Pictures, f, 1):F2}"));
            foreach (int f in new[] { 0, 1 })
                if (!(Half(region.Pictures, f, 0) * 1.3 < Half(region.Pictures, f, 1))) failures.Add($"a map for each frame: frame {f} is not finer on the left: {errors}");
            foreach (int f in new[] { cut, cut + 1 })
                if (!(Half(region.Pictures, f, 1) * 1.3 < Half(region.Pictures, f, 0))) failures.Add($"a map for each frame: frame {f} is not finer on the right: {errors}");
            if (!(Half(region.Pictures, swap, 1) * 1.3 < Half(region.Pictures, swap - 1, 1))) failures.Add($"a map for each frame: the right half does not get finer at frame {swap}: {errors}");

            // one map for the clip = the same map for every frame
            using var one = acc.Allocate1D(Map(0));
            using var repeated = acc.Allocate1D(Enumerable.Range(0, frames).SelectMany(_ => Map(0)).ToArray());
            var single = await EncodeAsync("one map", null, Region(one.View));
            var same = await EncodeAsync("the same map for each frame", null, Region(repeated.View));
            if (!single.File.AsSpan().SequenceEqual(same.File)) failures.Add("one map for the clip and the same map for each frame give different files");

            var adaptive = await EncodeAsync("adaptive quantization", null, Vp8Segments.AdaptiveQuantization());
            if (adaptive.File.AsSpan().SequenceEqual(plain.File)) failures.Add("adaptive quantization changed nothing");

            var settings = await EncodeAsync("filter, quantizer and version settings", null, null, new Vp8FilterOptions { Sharpness = 3, ModeDeltas = new[] { 4, -2, 2, 4 } }, new(UvDc: -8, UvAc: -8),
                Vp8Version.BilinearSimpleLoopFilter);
            if (settings.File.AsSpan().SequenceEqual(plain.File)) failures.Add("the filter and quantizer settings changed nothing");

            var again = await EncodeAsync("default again", null, null);
            if (!again.File.AsSpan().SequenceEqual(plain.File)) failures.Add("the file after those with settings differs from the first one: the encoder kept something");

            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("3 partitions", 3, null), "3 token partitions");
            await ThrowsAsync<ArgumentException>(() => EncodeAsync("short map", null, Region(moving.View.SubView(0, mbs + 1))), "a map of a picture and a byte");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("quantizer 200", null, new Vp8Segments { Quantizer = new[] { 200, 0, 0, 0 } }), "a quantizer of 200");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("sharpness 8", null, null, new Vp8FilterOptions { Sharpness = 8 }), "a sharpness of 8");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("delta 16", null, null, null, new(Y2Ac: 16)), "a quantizer delta of 16");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("version 4", null, null, null, default, (Vp8Version)4), "version 4");

            Console.WriteLine($"[report] {acc.AcceleratorType}: VP8 file options, {frames} frames {w}x{h} q45: default {plain.File.Length} B (key frames {string.Join(",", plain.Keys)}), 8 partitions {eight.File.Length} B, " +
                $"region of interest {region.File.Length} B (key frames {string.Join(",", region.Keys)}; luma error left/right by frame {errors}), one map {single.File.Length} B, " +
                $"adaptive quantization {adaptive.File.Length} B, filter and quantizer settings {settings.File.Length} B; ffmpeg {FfmpegVerdict(failures, "")}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A film in MP4 has the packets of the one in WebM, for VP8 and VP9: the decoders read both files, and show the same pictures.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task VideoDecoders_Mp4File_ShowsWhatTheWebMShows()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 80, h = 64, frames = 4;
            var clip = Enumerable.Range(0, frames).Select(n =>
            {
                byte[] patches = Vp9AppearingPatchesFrame(w, h, n).Y;
                return Enumerable.Range(0, w * h * 3).Select(i => patches[i / 3] / 255f).ToArray();
            }).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            using var vp8 = new Vp8DecoderGpu(acc);
            using var vp9 = new Vp9DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var codec in new[] { VideoCodec.Vp8, VideoCodec.Vp9 })
            {
                async Task<List<byte[]>> PicturesAsync(VideoContainer container)
                {
                    byte[] file = await encoder.EncodeAsync(clip, w, h, 24, 1, null, new() { Codec = codec, Container = container, FrameChannels = 3 });
                    var pictures = new List<byte[]>();
                    if (codec == VideoCodec.Vp8) await foreach (var f in vp8.DecodeFileAsync(file)) pictures.Add(f.Planes);
                    else await foreach (var f in vp9.DecodeFileAsync(file)) pictures.Add(f.Planes);
                    return pictures;
                }
                var webm = await PicturesAsync(VideoContainer.WebM);
                var mp4 = await PicturesAsync(VideoContainer.Mp4);
                if (webm.Count != frames || mp4.Count != frames) failures.Add($"{codec}: {webm.Count} pictures from WebM, {mp4.Count} from MP4, {frames} encoded");
                for (int f = 0; f < Math.Min(webm.Count, mp4.Count); f++)
                    if (!webm[f].AsSpan().SequenceEqual(mp4[f])) failures.Add($"{codec}: picture {f} from MP4 is another one");
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

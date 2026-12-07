// VideoFileEncoderGpu with the file built on the accelerator (requested by Lore for SpawnGen, 2026-12-07: long LTX
// clips come out of SpawnDev.ILGPU.ML in several buffers, and the file must not pass through the .NET heap).
//
//  - The device-built file (packets kept on the accelerator, the muxers' framing gathered with them by one kernel) is
//    byte for byte the file the muxers' byte path writes from the same packets read back whole
//    (EncodeWithHostPacketsAsync): VP9 and AV1, MP4 / WebM / MKV, with and without an Opus track, VP9 with inter
//    frames (KeyFrameInterval 3).
//  - A clip in parts (several views, one of them empty) gives the one-view clip's file; EncodeToDeviceAsync's view is
//    that file.
//  - FrameChannels: RGBA frames (any alpha) give the RGB frames' file; grey frames give the file of RGB frames with
//    R = G = B.
//  - DeviceFileLayout: back-patches land in framing, a write over a payload by reference throws.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.Codecs.Container;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoderGpu_DeviceFile_MatchesHostPacketMux()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 80, h = 50, n = 5, rate = 48000, channels = 2;
            var frames = TestFrames(w, h, n, smooth: true);
            int audioFrames = 9000;   // 0.1875 s: not a multiple of the 20 ms packet
            var pcm = new float[audioFrames * channels];
            for (int i = 0; i < audioFrames; i++) { pcm[2 * i] = 0.5f * MathF.Sin(i * 0.0576f); pcm[2 * i + 1] = 0.3f * MathF.Sin(i * 0.0864f); }
            var sound = new LoadedAudio(rate, channels, pcm);
            using var enc = new VideoFileEncoderGpu(acc);
            var report = new List<string>();
            byte[]? vp9WebMWithAudio = null;
            foreach (var codec in new[] { VideoCodec.Vp9, VideoCodec.Av1 })
                foreach (var container in new[] { VideoContainer.Mp4, VideoContainer.WebM, VideoContainer.Mkv })
                    foreach (var audio in new[] { null, sound })
                    {
                        var o = new VideoFileEncodeOptions { Codec = codec, Container = container, KeyFrameInterval = 3 };
                        string label = $"{codec} {container}{(audio != null ? " + Opus" : "")}";
                        var reference = await enc.EncodeWithHostPacketsAsync(frames, w, h, 24, 1, audio, o);
                        var file = await enc.EncodeAsync(frames, w, h, 24, 1, audio, o);
                        EqualBytes(reference, file, $"{label}: device-built file vs the muxer's byte path");
                        report.Add($"{label} {file.Length} B");
                        if (codec == VideoCodec.Vp9 && container == VideoContainer.WebM && audio != null) vp9WebMWithAudio = file;
                    }

            // a clip in parts: two frames, an empty view, three frames; and the device view is the file
            long values = (long)w * h * 3;
            using (var all = acc.Allocate1D<float>(n * values))
            {
                for (int k = 0; k < n; k++) all.View.SubView(k * values, values).CopyFromCPU(frames[k]);
                var parts = new[] { all.View.SubView(0, 2 * values), all.View.SubView(2 * values, 0), all.View.SubView(2 * values, 3 * values) };
                var o = new VideoFileEncodeOptions { Container = VideoContainer.WebM, KeyFrameInterval = 3 };
                var onDevice = await enc.EncodeToDeviceAsync(parts, w, h, 24, 1, sound, o);
                Equal((long)vp9WebMWithAudio!.Length, onDevice.Length, "device view length");
                EqualBytes(vp9WebMWithAudio, await onDevice.CopyToHostAsync(), "parts (EncodeToDeviceAsync) vs one clip");
                EqualBytes(vp9WebMWithAudio, await enc.EncodeAsync(parts, w, h, 24, 1, sound, o), "parts (EncodeAsync) vs one clip");
                EqualBytes(vp9WebMWithAudio, await enc.EncodeAsync(all.View, n, w, h, 24, 1, sound, o), "one view vs host frames");
                await ThrowsAsync<ArgumentException>(() => enc.EncodeToDeviceAsync(new[] { all.View.SubView(0, values + 1) }, w, h, 24, 1));
                await ThrowsAsync<ArgumentException>(() => enc.EncodeToDeviceAsync(new[] { all.View.SubView(0, 0) }, w, h, 24, 1));
            }

            // FrameChannels: RGBA (alpha not coded) and grey (R = G = B)
            var rgbaFrames = frames.Select(f =>
            {
                var r = new float[w * h * 4];
                for (int i = 0; i < w * h; i++) { r[i * 4] = f[i * 3]; r[i * 4 + 1] = f[i * 3 + 1]; r[i * 4 + 2] = f[i * 3 + 2]; r[i * 4 + 3] = (i % 7) * 0.15f; }
                return r;
            }).ToList();
            var rgbOptions = new VideoFileEncodeOptions { Container = VideoContainer.Mp4 };
            EqualBytes(await enc.EncodeAsync(frames, w, h, 24, 1, null, rgbOptions),
                await enc.EncodeAsync(rgbaFrames, w, h, 24, 1, null, rgbOptions with { FrameChannels = 4 }), "RGBA frames vs RGB frames");
            var greyFrames = frames.Select(f => Enumerable.Range(0, w * h).Select(i => f[i * 3 + 1]).ToArray()).ToList();
            var greyAsRgb = greyFrames.Select(g => g.SelectMany(x => new[] { x, x, x }).ToArray()).ToList();
            EqualBytes(await enc.EncodeAsync(greyAsRgb, w, h, 24, 1, null, rgbOptions),
                await enc.EncodeAsync(greyFrames, w, h, 24, 1, null, rgbOptions with { FrameChannels = 1 }), "grey frames vs R = G = B frames");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(frames, w, h, 24, 1, null, rgbOptions with { FrameChannels = 2 }));
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(frames, w, h, 24, 1, null, rgbOptions with { FrameChannels = 4 }));
            Console.WriteLine($"[report] {acc.AcceleratorType}: device-built files = byte path: {string.Join(", ", report)}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "CpuOnly")]
    public void DeviceFileLayout_PatchesFramingKeepsPayloadsByReference()
    {
        var l = new DeviceFileLayout();
        l.Write([1, 2, 3, 4]);
        l.WriteExternal(100, 5);
        l.Write([9, 8]);
        l.Write([7]);                 // joins the framing run before it
        l.Position = 1;
        l.Write([5, 6]);              // a back-patch
        Equal(12L, l.Length);
        Equal(3L, l.Position);
        Equal("1,5,6,4,9,8,7", string.Join(",", l.Framing.ToArray()));
        Equal(3, l.Segments.Count);
        Equal(new DeviceFileLayout.Segment(0, 4, false, 0), l.Segments[0]);
        Equal(new DeviceFileLayout.Segment(4, 5, true, 100), l.Segments[1]);
        Equal(new DeviceFileLayout.Segment(9, 3, false, 4), l.Segments[2]);
        l.Position = 10;
        l.Write([3]);                 // a back-patch in the second framing run
        Equal("1,5,6,4,9,3,7", string.Join(",", l.Framing.ToArray()));
        l.Position = 4;
        Throws<InvalidOperationException>(() => l.Write([0]), "a write over a payload held by reference");
        Throws<InvalidOperationException>(() => l.WriteExternal(0, 1), "a payload by reference not at the end");
        Throws<ArgumentOutOfRangeException>(() => l.Position = 13);
    }
}

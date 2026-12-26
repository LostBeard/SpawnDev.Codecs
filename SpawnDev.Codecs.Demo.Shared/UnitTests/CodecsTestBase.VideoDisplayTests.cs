// The size and the way a film is to be shown: VideoFileEncodeOptions.DisplaySize in files, LoadedVideo.DisplaySize and Rotation out of them.

using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string VideoDisplayPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.LoadVideoDisplay.";

    /// <summary>ffmpeg's files with pixels of 4:3, turned and mirrored (scripts/video/make_display_fixtures.py).</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task VideoLoaderGpu_DisplaySizeAndRotation()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            int files = 0;
            foreach (string line in ReadEmbeddedText(VideoDisplayPrefix + "expected.tsv").Split('\n', '\r').Where(l => l.Length > 0))
            {
                string[] c = line.Split('\t');
                var video = await loader.LoadAsync(ReadEmbedded(VideoDisplayPrefix + c[0]));
                files++;
                string got = $"{video.Width} {video.Height} {video.Frames.Count}: {video.DisplaySize.Width} {video.DisplaySize.Height} {video.Rotation}";
                string want = $"64 48 4: {c[1]} {c[2]} {c[3]}";
                if (got != want) failures.Add($"{c[0]}: {got}, not {want}");
            }
            True(files == 8 && failures.Count == 0, $"{files} files\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What the encoder is told reaches the container, VP8's key frames and VP9's headers; ffprobe agrees; the pictures' own size changes nothing in the file.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoder_DisplaySize_ReachesPlayers()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 64, h = 48;
            var clip = Enumerable.Range(0, 2).Select(t => Enumerable.Range(0, w * h * 3).Select(i => (float)((i / 3 % w + i / 3 / w + 3 * t) % 40 / 40.0)).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            foreach (var codec in new[] { VideoCodec.Vp8, VideoCodec.Vp9, VideoCodec.Av1 })
                foreach (var (container, ending) in new[] { (VideoContainer.Mp4, ".mp4"), (VideoContainer.WebM, ".webm"), (VideoContainer.Mkv, ".mkv") })
                {
                    async Task<byte[]> EncodeAsync((int, int)? shown) =>
                        await encoder.EncodeAsync(clip, w, h, 1, 10, null, new VideoFileEncodeOptions { Codec = codec, Container = container, DisplaySize = shown });
                    string what = $"{codec}{ending}";
                    byte[] plain = await EncodeAsync(null);
                    byte[] same = await EncodeAsync((w, h));
                    if (!plain.AsSpan().SequenceEqual(same)) failures.Add($"{what}: the pictures' own size changes the file");
                    foreach (var (dw, dh, across, down) in new[] { (80, 60, 1, 1), (106, 96, 2, 3), (128, 48, 3, 0), (97, 48, -1, -1) })
                    {
                        byte[] file = await EncodeAsync((dw, dh));
                        var video = await loader.LoadAsync(file);
                        if (video.DisplaySize != (dw, dh) || video.Rotation != 0 || (video.Width, video.Height) != (w, h))
                            failures.Add($"{what}: {video.Width}x{video.Height} shown at {video.DisplaySize}, turned {video.Rotation}; asked for {dw}x{dh}");
                        byte[] first = container == VideoContainer.Mp4 ? Mp4Demuxer.Read(file)[0].Samples[0].Data : new MatroskaContainer(new MemoryStream(file)).Frames.First().Data;
                        if (codec == VideoCodec.Vp8)
                        {
                            var tag = Vp8FrameTagParser.Parse(first);
                            if ((tag.HorizontalScale, tag.VerticalScale) != (Math.Max(0, across), Math.Max(0, down))) failures.Add($"{what} {dw}x{dh}: the key frame's scales are {tag.HorizontalScale} and {tag.VerticalScale}");
                            // without a container's word the hints count
                            if (across > 0 && down >= 0 && container == VideoContainer.Mp4)
                            {
                                var ivf = new MemoryStream();
                                new IvfWriter(ivf, "VP80", w, h, 10, 1, leaveOpen: true).WriteFrame(first, 0);
                                var bare = await loader.LoadAsync(ivf.ToArray());
                                if (bare.DisplaySize != (dw, dh)) failures.Add($"IVF: shown at {bare.DisplaySize}, not {dw}x{dh}");
                            }
                        }
                        if (codec == VideoCodec.Vp9)
                        {
                            var head = SpawnDev.Codecs.Video.Vp9.Vp9FrameHeaderParser.Parse(first);
                            if ((head.RenderWidth, head.RenderHeight) != (dw, dh)) failures.Add($"{what}: the frame's render size is {head.RenderWidth}x{head.RenderHeight}, not {dw}x{dh}");
                        }
                        if (codec == VideoCodec.Av1)
                        {
                            var head = new SpawnDev.Codecs.Video.Av1.Decoder.Av1ObuParser().ParseTemporalUnit(first).First().Header;
                            if ((head.RenderWidth, head.RenderHeight) != (dw, dh)) failures.Add($"{what}: the frame's render size is {head.RenderWidth}x{head.RenderHeight}, not {dw}x{dh}");
                        }
                        if (OperatingSystem.IsBrowser() || !FfmpegOracle.IsAvailable()) continue;
                        string[] aspect = FfmpegOracle.Probe(file, ending, "-show_entries", "stream=sample_aspect_ratio", "-of", "csv=p=0").Trim().Replace("N/A", "1:1").Split(':');
                        double ratio = double.Parse(aspect[0]) / double.Parse(aspect[1]), asked = (double)dw * h / ((double)dh * w);
                        if (Math.Abs(ratio - asked) > 1e-6 * asked) failures.Add($"{what} {dw}x{dh}: ffprobe has pixels of {ratio}, not {asked}");
                    }
                }
            True(failures.Count == 0, string.Join("\n", failures));
            var e = await CaughtAsync<ArgumentOutOfRangeException>(() => encoder.EncodeAsync(clip, w, h, 1, 10, null, new VideoFileEncodeOptions { DisplaySize = (0, 5) }));
            NotNull(e, "a display size of 0");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

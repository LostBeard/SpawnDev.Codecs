// Layers I and II of MPEG audio (MP1, MP2) in Mp3DecoderGpu.
//
// Fixtures (scripts/audio/make_mpeg_layer12_fixtures.py, TestData/MpegLayer12): files of FFmpeg's MP2 encoder for every table of bit allocations, and frames of random bits behind valid
// headers for what no encoder at hand writes (Layer I, joint stereo with each bound, free format, CRC, a bitrate for each frame), each with minimp3's decode. FFmpeg's float decoders
// give the same for them to within 3e-5, at peaks above 3 (manifest.tsv).

using ILGPU.Runtime;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string MpegLayer12Prefix = "SpawnDev.Codecs.Demo.Shared.TestData.MpegLayer12.";

    private static float[] MpegLayer12Reference(string name) =>
        System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(Gunzip(ReadEmbedded(MpegLayer12Prefix + name + ".f32.gz"))).ToArray();

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Mp3DecoderGpu_Layers1And2_MatchMinimp3()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            bool exact = acc.AcceleratorType == AcceleratorType.CPU;
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            double worst = 0;
            int files = 0;
            foreach (string line in ReadEmbeddedText(MpegLayer12Prefix + "manifest.tsv").Split('\n', '\r').Where(l => l.Length > 0))
            {
                string[] c = line.Split('\t');
                byte[] file = ReadEmbedded(MpegLayer12Prefix + c[0] + ".mpa");
                var want = MpegLayer12Reference(c[0]);
                Mp3DecodeResult r;
                try { r = await dec.DecodeAsync(file); }
                catch (Exception e) { failures.Add($"{c[0]}: {Cause(e)}"); continue; }
                files++;
                string facts = $"{r.Layer} {r.SampleRateHz} {r.Channels} {r.TotalSamplesPerChannel}", asked = string.Join(" ", c.Skip(1).Take(4));
                if (facts != asked || r.LostFrames != 0) failures.Add($"{c[0]}: layer, rate, channels, samples {facts}, not {asked}; {r.LostFrames} frames lost");
                var (max, diffs, first) = Mp3Diff(r.Interleaved, want);
                double peak = want.Max(MathF.Abs);
                worst = Math.Max(worst, max / peak);
                if (exact ? diffs != 0 : max > 2e-6 * Math.Max(1, peak)) failures.Add($"{c[0]}: {diffs} of {want.Length} values differ, by up to {max:G3} at a peak of {peak:G3}, the first at {first}");
                // planar holds the same
                var planar = (await dec.DecodeFloatAsync(file)).PlanarFloat!;
                long n = r.TotalSamplesPerChannel;
                for (long i = 0; i < want.Length; i++)
                    if (planar.Length != want.Length || planar[i % r.Channels * n + i / r.Channels] != r.Interleaved[i]) { failures.Add($"{c[0]}: planar value {i} differs"); break; }
            }
            Console.WriteLine($"[report] {files} files, the largest difference from minimp3 {worst:G3} of the peak{(exact ? " (none allowed)" : "")}");
            True(files == 28 && failures.Count == 0, $"{files} files\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The conformance streams of ISO/IEC 11172-4 (l1-fl1 to l2-test32 in minimp3's repository; not in this one), or any others: MPA_FOLDER names a folder of files (.bit), each with what
    /// minimp3_ref makes of it beside it (.f32). A stream with damaged frames is only reported: minimp3 leaves such a frame out, here it is silent and keeps its time.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "DesktopOnly,NotOnWebGL")]
    public async Task Mp3DecoderGpu_FolderOfStreams_MatchesMinimp3()
    {
        string folder = OperatingSystem.IsBrowser() ? "" : Environment.GetEnvironmentVariable("MPA_FOLDER") ?? "";
        if (folder == "") throw new UnsupportedTestException("Set MPA_FOLDER to a folder of streams (.bit) with minimp3's decodes (.f32).");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            var files = System.IO.Directory.GetFiles(folder, "*.bit").Order().ToList();
            foreach (string path in files)
            {
                string name = Path.GetFileNameWithoutExtension(path);
                var want = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(System.IO.File.ReadAllBytes(Path.ChangeExtension(path, ".f32"))).ToArray();
                try
                {
                    var r = await dec.DecodeAsync(System.IO.File.ReadAllBytes(path));
                    var (max, diffs, first) = Mp3Diff(r.Interleaved, want);
                    Console.WriteLine($"[report] {name}: layer {r.Layer}, {r.SampleRateHz} Hz, {r.Channels} channels, {r.Frames} frames, {r.LostFrames} lost, {diffs} values differ, by up to {max:G3}");
                    if (r.LostFrames > 0) continue;
                    if (acc.AcceleratorType == AcceleratorType.CPU ? diffs != 0 : max > 1e-5) failures.Add($"{name}: {r.Interleaved.Length} values of {want.Length}, {diffs} differ, the first at {first}");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }
            }
            True(files.Count > 0 && failures.Count == 0, $"{files.Count} files\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>More frames than a batch has join without a seam; a frame that is damaged, or whose samples would pass its end, is silent and keeps its time.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Mp3DecoderGpu_Layers1And2_LongAndDamagedStreams()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new Mp3DecoderGpu(acc);
            // sizes of all frames are equal in these files; samples per frame, repetitions (beyond 1024 frames)
            foreach (var (name, perFrame, reps) in new[] { ("rnd_l1_48_joint_crc", 384, 180), ("enc_24_mono_32", 1152, 230), ("rnd_l2_48_joint", 1152, 300) })
            {
                byte[] one = ReadEmbedded(MpegLayer12Prefix + name + ".mpa");
                var long1 = await dec.DecodeAsync(Enumerable.Repeat(one, reps).SelectMany(b => b).ToArray());
                var single = await dec.DecodeAsync(one);
                int frames = single.Frames, size = one.Length / frames, values = single.Interleaved.Length;
                Equal((frames * reps, 0, single.TotalSamplesPerChannel * reps), (long1.Frames, long1.LostFrames, long1.TotalSamplesPerChannel), $"{name}: frames, lost, samples");
                True(long1.Interleaved.AsSpan(0, values).SequenceEqual(single.Interleaved), $"{name}: the first repetition");
                for (int r = 2; r < reps; r++)
                    True(long1.Interleaved.AsSpan(r * values, values).SequenceEqual(long1.Interleaved.AsSpan(values, values)), $"{name}: repetition {r} differs from repetition 1");

                // in the middle (a stream begins where ten frames follow each other): a frame without its header, and one whose allocation asks for more bits than it has
                byte[] stream = Enumerable.Repeat(one, 8).SelectMany(b => b).ToArray();
                var clean = await dec.DecodeAsync(stream);
                int hit = 5 * frames + 1, step = perFrame * clean.Channels;
                foreach (bool header in new[] { true, false })
                {
                    var bad = (byte[])stream.Clone();
                    if (header) bad.AsSpan(hit * size, 4).Clear();
                    else bad.AsSpan(hit * size + 4, 40).Fill(0xEE);
                    var got = await dec.DecodeAsync(bad);
                    string what = $"{name} with a damaged {(header ? "header" : "allocation")}";
                    Equal((clean.Frames, 1, clean.TotalSamplesPerChannel), (got.Frames, got.LostFrames, got.TotalSamplesPerChannel), $"{what}: frames, lost, samples");
                    True(got.Interleaved.AsSpan(0, hit * step).SequenceEqual(clean.Interleaved.AsSpan(0, hit * step)), $"{what}: the frames before");
                    // the filter bank's memory is 15 slots of 32 samples
                    int again = (hit + 1) * step + 480 * clean.Channels, silent = hit * step + 480 * clean.Channels;
                    True(got.Interleaved.AsSpan(again).SequenceEqual(clean.Interleaved.AsSpan(again)), $"{what}: the frames behind");
                    if (perFrame > 480) True(got.Interleaved.AsSpan(silent, (hit + 1) * step - silent).IndexOfAnyExcept(0f) < 0, $"{what}: the frame is not silent");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AudioLoaderGpu_Mp2_InEveryContainer()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new Mp3DecoderGpu(acc);
            using var loader = new AudioLoaderGpu(acc);
            var want = await dec.DecodeAsync(ReadEmbedded(MpegLayer12Prefix + "sound.mpa"));
            Equal((2, 48000, 2), (want.Layer, want.SampleRateHz, want.Channels), "layer, rate, channels");
            foreach (string ending in new[] { "mpa", "wav", "w64", "mkv", "mp4", "caf" })
            {
                var audio = (await loader.LoadAsync(ReadEmbedded(MpegLayer12Prefix + "sound." + ending))).Audio ?? throw new Exception($"{ending}: no sound");
                Equal((want.SampleRateHz, want.Channels), (audio.SampleRate, audio.Channels), $"{ending}: rate, channels");
                var (max, diffs, first) = Mp3Diff(audio.Samples, want.Interleaved);
                True(diffs == 0, $"{ending}: {audio.Samples.Length} values of {want.Interleaved.Length}, {diffs} differ, the first at {first}, by up to {max:G3}");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

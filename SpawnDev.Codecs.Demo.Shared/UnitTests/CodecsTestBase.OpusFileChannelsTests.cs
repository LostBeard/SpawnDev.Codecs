// Tests for Opus files with more than two channels, with other packet durations and with the encoder's further options: OggOpusEncoder, and VideoFileEncoderGpu for MP4 and WebM.
//
// The table is printed by scripts/audio/make_opus_channel_file_cases.py: what libopus 1.5.2 (fixed point) makes of the same tones, one a channel, at ffmpeg's default bitrates. The
// packets in our files must be libopus's, byte for byte. The channels of surround sound come and go in the order of a WAVE file while Opus has them in Vorbis's; a channel in the wrong
// place has another tone, and so a signal to noise ratio around zero. The pages for each packet duration are those ffmpeg 8.1 writes (measured 2026-12-23).

using System.Security.Cryptography;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const int OpusToneSamples = 12000;

    // channels, mapping family, milliseconds a packet, packets, their bytes, the start of their SHA-256, the lowest signal to noise ratio of a channel in dB
    private static readonly (int Channels, int Family, double Ms, int Packets, int Bytes, string Sha, double Snr)[] OpusToneCases =
    [
        (3, 1, 20, 13, 5865, "8f7d686772b3809e", 29.1),
        (4, 1, 20, 13, 7245, "f986958bb1e593f4", 29.0),
        (5, 1, 20, 13, 9392, "d254745fbbc8bbfc", 29.7),
        (6, 1, 20, 13, 11684, "1dba149f573dfdd1", 27.4),
        (7, 1, 20, 13, 13023, "2fe57f897e2b3d5e", 27.4),
        (8, 1, 20, 13, 14600, "619c363aa643cd52", 27.4),
        (4, 2, 20, 13, 8190, "7a54577c1b596474", 28.5),
        (6, 2, 20, 13, 11876, "0e4102d6ed6417f1", 30.0),
        (4, 3, 20, 13, 7042, "3a907f0e29e98a7b", 27.7),
        (11, 3, 20, 13, 21198, "6c67e205bf869d7e", 10.9),
        (1, 255, 20, 13, 1967, "6046ac32de4aa9df", 28.5),
        (10, 255, 20, 13, 21248, "1be1cf9b9a28178f", 28.5),
        (1, 0, 2.5, 101, 1906, "cd40f30832eb4a55", 29.1),
        (2, 0, 5, 51, 3054, "a8d296035d823ae0", 29.0),
        (2, 0, 10, 26, 3246, "b5a1b4045427d934", 30.4),
        (1, 0, 40, 7, 1927, "270f6e566fbbe550", 27.8),
        (2, 0, 60, 5, 3595, "be9801b3dc0ec9fe", 28.7),
        (1, 0, 80, 4, 2201, "a2e08ece680be081", 27.8),
        (2, 0, 100, 3, 3591, "3862fcd08176f908", 28.7),
        (2, 0, 120, 3, 4308, "084ed4a21f471467", 28.7),
        (6, 1, 2.5, 101, 12236, "79c70eec2dd7a6d3", 18.1),
        (6, 1, 120, 3, 13400, "1ce680af63a89461", 27.4),
    ];

    // The rows of ffmpeg's OpusHead for family 1: streams, stereo streams, the coded channel for each of Vorbis's (ffmpeg -c:a libopus -mapping_family 1).
    private static readonly Dictionary<int, byte[]> OpusSurroundRows = new()
    {
        [3] = [2, 1, 0, 2, 1],
        [4] = [2, 2, 0, 1, 2, 3],
        [5] = [3, 2, 0, 4, 1, 2, 3],
        [6] = [4, 2, 0, 4, 1, 2, 3, 5],
        [7] = [4, 3, 0, 4, 1, 2, 3, 5, 6],
        [8] = [5, 3, 0, 6, 1, 2, 3, 4, 5, 7],
    };

    /// <summary>A tone a channel, interleaved: 200 Hz and 170 more for each further one, and 100 for the channel of low frequencies.</summary>
    private static short[] OpusTones(int channels, int family)
    {
        var pcm = new short[OpusToneSamples * channels];
        for (int c = 0; c < channels; c++)
        {
            int hertz = family == 1 && channels >= 6 && c == 3 ? 100 : 200 + 170 * c;
            for (int n = 0; n < OpusToneSamples; n++) pcm[n * channels + c] = (short)Math.Round(6000 * Math.Sin(2 * Math.PI * hertz * n / 48000));
        }
        return pcm;
    }

    /// <summary>The signal to noise ratio of each channel in dB; <paramref name="skip"/> samples of a channel come before the sound.</summary>
    private static double[] ChannelSnr(short[] source, IReadOnlyList<float> decoded, int channels, int skip)
    {
        var snr = new double[channels];
        for (int c = 0; c < channels; c++)
        {
            double signal = 0, noise = 0;
            for (int n = 0; n < source.Length / channels; n++)
            {
                double x = source[n * channels + c] / 32768.0, y = decoded[(skip + n) * channels + c];
                signal += x * x;
                noise += (x - y) * (x - y);
            }
            snr[c] = 10 * Math.Log10(signal / Math.Max(noise, 1e-30));
        }
        return snr;
    }

    private static string InDb(double[] snr) => string.Join(" ", snr.Select(s => s.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)));

    /// <summary>Surround sound of 3 to 8 channels, ambisonics with and without a matrix, separate channels.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task OggOpusEncoder_ManyChannels_MatchLibopus() => OggOpusTonesMatchAsync(12, c => c.Family != 0 && c.Ms == 20);

    /// <summary>Packets of 2.5 to 120 ms, of one, two and six channels.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task OggOpusEncoder_PacketDurations_MatchLibopus() => OggOpusTonesMatchAsync(10, c => c.Family == 0 || c.Ms != 20);

    private async Task OggOpusTonesMatchAsync(int expected, Func<(int Channels, int Family, double Ms, int Packets, int Bytes, string Sha, double Snr), bool> take)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            int cases = 0;
            var failures = new List<string>();
            foreach (var want in OpusToneCases.Where(take))
            {
                cases++;
                int channels = want.Channels;
                string name = $"{channels} channels, family {want.Family}, {want.Ms} ms";
                var pcm = OpusTones(channels, want.Family);
                // families 0 and 1 are what one gets without asking
                var options = new OggOpusEncodeOptions
                {
                    ChannelMappingFamily = want.Family is 0 or 1 ? null : want.Family, PacketDurationMs = want.Ms,
                    Application = want.Ms < 10 ? OpusEncoderApplication.RestrictedLowDelay : OpusEncoderApplication.Audio,
                };
                var file = await OggOpusEncoder.EncodeAsync(acc, pcm, 48000, channels, options);
                var packets = OggPackets(file);
                var head = packets[0];
                packets.RemoveRange(0, 2);

                int preSkip = want.Ms < 10 ? 120 : 312;
                var pages = OggPages(file);
                string layout = string.Join(" ", pages.Select(p => $"{p.Granule}/{p.Flags}")), theirs = $"0/2 0/0 {OpusToneSamples + preSkip}/4";
                if (layout != theirs) failures.Add($"{name}: pages {layout}, not {theirs}");
                if (head[9] != channels || BitConverter.ToUInt16(head, 10) != preSkip || BitConverter.ToInt32(head, 12) != 48000 || head[18] != want.Family)
                    failures.Add($"{name}: OpusHead {Convert.ToHexString(head)}");
                if (want.Family == 1 && !head.AsSpan(19).SequenceEqual(OpusSurroundRows[channels])) failures.Add($"{name}: mapping {string.Join(" ", head.Skip(19))}");

                int bytes = packets.Sum(p => p.Length);
                string sha = Convert.ToHexString(SHA256.HashData(packets.SelectMany(p => p).ToArray()))[..16].ToLowerInvariant();
                if (packets.Count != want.Packets || bytes != want.Bytes || sha != want.Sha)
                    failures.Add($"{name}: {packets.Count} packets of {bytes} bytes, {sha}; libopus {want.Packets} of {want.Bytes}, {want.Sha}");

                var opus = OpusLayout.Of(head) ?? throw new Exception($"{name}: no decoder takes this OpusHead: {Convert.ToHexString(head)}");
                using var dec = opus.Decoder(acc);
                // the gain after the matrix, as the loaders apply it (libopus's own, OutputGainQ8, clips every stream before the matrix: 0.7 dB less for 11 channels)
                dec.Scale *= MathF.Pow(10, opus.GainQ8 / 5120f);
                var decoded = new List<float>();
                foreach (var p in packets) decoded.AddRange(await dec.DecodePacketAsync(p));
                var snr = ChannelSnr(pcm, decoded, channels, preSkip);
                Console.WriteLine($"[report] {name}: {packets.Count} packets, {bytes} B, SNR {InDb(snr)} dB");
                if (snr.Min() < want.Snr - 0.5) failures.Add($"{name}: signal to noise ratios {InDb(snr)} dB, the lowest with libopus {want.Snr}");
            }
            Equal(expected, cases);
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>MP4 and WebM files with more than two channels: the loader returns each channel in the place where the encoder took it.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoderGpu_ManyChannels_RoundTrip()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var frames = TestFrames(64, 64, 2, smooth: true);
            using var enc = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            foreach (var (container, channels, family, ms) in new[]
            {
                (VideoContainer.Mp4, 6, 1, 20.0), (VideoContainer.WebM, 6, 1, 60.0), (VideoContainer.Mp4, 8, 1, 20.0), (VideoContainer.Mkv, 3, 1, 20.0), (VideoContainer.Mp4, 4, 2, 20.0),
                (VideoContainer.WebM, 4, 3, 20.0),
            })
            {
                string name = $"{container}, {channels} channels, family {family}, {ms} ms";
                var pcm = OpusTones(channels, family);
                var sound = new LoadedAudio(48000, channels, pcm.Select(v => v / 32768f).ToArray());
                var file = await enc.EncodeAsync(frames, 64, 64, 8, 1, sound, new VideoFileEncodeOptions
                {
                    Container = container, AudioOptions = new OggOpusEncodeOptions { ChannelMappingFamily = family == 1 ? null : family, PacketDurationMs = ms },
                });
                if (!OperatingSystem.IsBrowser() && Environment.GetEnvironmentVariable("CODECS_DUMP_DIR") is { Length: > 0 } dump)
                    File.WriteAllBytes(Path.Combine(dump, $"channels{channels}_family{family}.{container.ToString().ToLowerInvariant()}"), file);
                var audio = (await loader.LoadAsync(file)).Audio;
                if (audio == null) { failures.Add($"{name}: no sound"); continue; }
                if (audio.Channels != channels || audio.SampleRate != 48000 || audio.Samples.Length != pcm.Length)
                {
                    failures.Add($"{name}: {audio.Channels} channels at {audio.SampleRate} Hz, {audio.Samples.Length} samples, not {pcm.Length}");
                    continue;
                }
                var snr = ChannelSnr(pcm, audio.Samples, channels, 0);
                Console.WriteLine($"[report] {name}: SNR {InDb(snr)} dB");
                double least = OpusToneCases.First(c => c.Channels == channels && c.Family == family && c.Ms == 20).Snr - 1;
                if (snr.Min() < least) failures.Add($"{name}: signal to noise ratios {InDb(snr)} dB, at least {least:F1} expected");
            }
            True(failures.Count == 0, string.Join("\n", failures));

            // MP4's box for Opus has no matrix
            await ThrowsAsync<NotSupportedException>(() => enc.EncodeAsync(frames, 64, 64, 8, 1, new LoadedAudio(48000, 4, new float[4 * 960]),
                new VideoFileEncodeOptions { Container = VideoContainer.Mp4, AudioOptions = new OggOpusEncodeOptions { ChannelMappingFamily = 3 } }));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What the options change in the file without a change of the packets, and what is refused.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task OggOpusEncoder_OptionsAndLimits()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var pcm = OpusTones(3, 1);
            var plain = OggPackets(await OggOpusEncoder.EncodeAsync(acc, pcm, 48000, 3));
            var file = await OggOpusEncoder.EncodeAsync(acc, pcm, 48000, 3, new OggOpusEncodeOptions { OutputGainQ8 = -512, InputSampleRate = 44100, PageDurationUs = 100000 });
            var packets = OggPackets(file);
            Equal(plain.Count, packets.Count);
            for (int k = 2; k < plain.Count; k++) True(plain[k].AsSpan().SequenceEqual(packets[k]), $"packet {k - 2} differs");
            Equal(-512, (int)BitConverter.ToInt16(packets[0], 16));
            Equal(44100, BitConverter.ToInt32(packets[0], 12));
            Equal("0 0 4800 9600 12312", string.Join(" ", OggPages(file).Select(p => p.Granule)));

            Task Encode(int channels, OggOpusEncodeOptions? options = null) => OggOpusEncoder.EncodeAsync(acc, new short[960 * channels], 48000, channels, options);
            await ThrowsAsync<ArgumentOutOfRangeException>(() => Encode(9));
            await ThrowsAsync<ArgumentOutOfRangeException>(() => Encode(3, new OggOpusEncodeOptions { ChannelMappingFamily = 0 }));
            await ThrowsAsync<ArgumentOutOfRangeException>(() => Encode(2, new OggOpusEncodeOptions { PacketDurationMs = 30 }));

            var head = OggOpusWriter.BuildOpusHead(new OggOpusWriterOptions { Channels = 2, PreSkip = 312 });
            Throws<ArgumentException>(() => new OggOpusWriter(new MemoryStream(), new OggOpusWriterOptions { Channels = 1, PreSkip = 312, OpusHead = head }));
            Throws<ArgumentException>(() => new OggOpusWriter(new MemoryStream(), new OggOpusWriterOptions { Channels = 2, PreSkip = 120, OpusHead = head }));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The pages for each packet duration: 2.3 s of one channel at 64000 b/s, as ffmpeg 8.1 has them (libopus, -frame_duration).</summary>
    [TestMethod(Category = "CpuOnly")]
    public async Task OggOpusWriter_PacketDurations_PagesOfFfmpeg()
    {
        await Task.Yield();
        var failures = new List<string>();
        foreach (var (ms, preSkip, count, granules) in new[]
        {
            (2.5, 120, 921, "30600 61200 91800 110520"), (5.0, 120, 461, "48000 96000 110520"), (10.0, 312, 231, "48000 96000 110712"), (20.0, 312, 116, "48000 96000 110712"),
            (40.0, 312, 58, "48000 96000 110712"), (60.0, 312, 39, "48960 97920 110712"), (80.0, 312, 29, "49920 99840 110712"), (100.0, 312, 24, "48000 96000 110712"),
            (120.0, 312, 20, "51840 103680 110712"),
        })
        {
            const int samples = 110400;
            int frame = (int)(48 * ms), packets = (samples + preSkip + frame - 1) / frame;
            if (packets != count) failures.Add($"{ms} ms: {packets} packets, not {count}");
            var output = new MemoryStream();
            using (var w = new OggOpusWriter(output, new OggOpusWriterOptions { Channels = 1, PreSkip = preSkip }, leaveOpen: true))
                for (int k = 0; k < packets; k++) w.WritePacket(new byte[(int)(8 * ms)], (long)k * frame - preSkip, k < packets - 1 ? frame : samples + preSkip - k * frame);
            string ours = string.Join(" ", OggPages(output.ToArray()).Skip(2).Select(p => p.Granule));
            if (ours != granules) failures.Add($"{ms} ms: granules {ours}, ffmpeg's {granules}");
        }
        True(failures.Count == 0, string.Join("\n", failures));
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Tests for the codecs a video file's sound can have (VideoFileEncodeOptions.AudioCodec: Vorbis, FLAC, MP3; Opus has its own, CodecsTestBase.OpusFileChannelsTests.cs) and for FLAC in Ogg.
//
// Each channel has a tone of its own, from 2000 Hz on. A channel in the wrong place, or sound that starts one sample too early or too late, leaves a signal to noise ratio below 12 dB
// at 48000 Hz; so what plays is judged to the sample, by our loader and by ffmpeg (run as a black-box executable, on desktops). FLAC has to come back as it was, every sample.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>One tone a channel, a little under a fifth of full scale; the bass channel of 5.1 sound, which Vorbis codes up to 250 Hz only, has 100 Hz.</summary>
    private static short[] SoundCodecTones(int channels, int rate, int samples)
    {
        var pcm = new short[samples * channels];
        for (int c = 0; c < channels; c++)
        {
            int hertz = channels == 6 && c == 3 ? 100 : 2000 + 250 * c;
            for (int n = 0; n < samples; n++) pcm[n * channels + c] = (short)Math.Round(6000 * Math.Sin(2 * Math.PI * hertz * n / rate));
        }
        return pcm;
    }

    /// <summary>Vorbis into WebM and Matroska, FLAC and MP3 into Matroska and MP4: what plays is what was encoded, as long and in the same places.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoFileEncoderGpu_SoundCodecs_RoundTrip()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var frames = TestFrames(64, 64, 2, smooth: true);
            using var enc = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            // the least signal to noise ratio (dB); without one (FLAC) every sample has to be the same
            foreach (var (container, codec, channels, rate, samples, options, least) in new (VideoContainer, AudioCodec, int, int, int, VideoFileEncodeOptions, double)[]
            {
                (VideoContainer.WebM, AudioCodec.Vorbis, 2, 44100, 15000, new(), 15),
                (VideoContainer.Mkv, AudioCodec.Vorbis, 6, 48000, 24000, new() { VorbisOptions = new VorbisEncodeOptions { Quality = 0.5f } }, 15),
                (VideoContainer.WebM, AudioCodec.Vorbis, 1, 22050, 100, new(), 15),                                                // shorter than a block
                (VideoContainer.Mkv, AudioCodec.Vorbis, 2, 48000, 30000, new() { AudioBitrate = 128000 }, 15),
                (VideoContainer.Mkv, AudioCodec.Flac, 2, 44100, 15000, new(), 0),
                (VideoContainer.Mp4, AudioCodec.Flac, 6, 48000, 4608, new() { FlacBitsPerSample = 24 }, 0),                        // whole blocks
                (VideoContainer.Mp4, AudioCodec.Flac, 1, 96000, 9001, new() { FlacOptions = new FlacEncodeOptions { BlockSize = 1000, CompressionLevel = 8 } }, 0),
                (VideoContainer.Mkv, AudioCodec.Mp3, 2, 44100, 15000, new(), 15),
                (VideoContainer.Mp4, AudioCodec.Mp3, 1, 48000, 24000, new() { AudioBitrate = 100000 }, 15),                         // the nearest: 96 kb/s
                (VideoContainer.Mp4, AudioCodec.Mp3, 2, 22050, 9000, new() { Mp3Options = new Mp3EncodeOptions { VbrQuality = 2 } }, 15),
            })
            {
                string name = $"{container} {codec}, {channels} x {samples} at {rate} Hz";
                var pcm = SoundCodecTones(channels, rate, samples);
                var file = await enc.EncodeAsync(frames, 64, 64, 8, 1, new LoadedAudio(rate, channels, pcm.Select(v => v / 32768f).ToArray()),
                    options with { Container = container, AudioCodec = codec });
                string ext = "." + container.ToString().ToLowerInvariant();
                if (!OperatingSystem.IsBrowser() && Environment.GetEnvironmentVariable("CODECS_DUMP_DIR") is { Length: > 0 } dump)
                    File.WriteAllBytes(Path.Combine(dump, $"sound_{codec}_{channels}_{rate}{ext}"), file);
                string played = "nothing";
                void Judge(string who, float[] sound)
                {
                    // ffmpeg up to 8 does not cut the end of MP3 in MP4, not in the files it writes itself either: up to two frames more; ffmpeg 9 cuts where the edit list ends
                    if (who == "ffmpeg" && codec == AudioCodec.Mp3 && container == VideoContainer.Mp4 && sound.Length > pcm.Length && sound.Length <= pcm.Length + 2 * 1152 * channels)
                        sound = sound[..pcm.Length];
                    if (sound.Length != pcm.Length) { failures.Add($"{name}: {who} plays {sound.Length} samples, not {pcm.Length}"); return; }
                    var snr = ChannelSnr(pcm, sound, channels, 0);
                    if (who != "ffmpeg") played = InDb(snr) + " dB";
                    if (least == 0)
                    {
                        int first = Enumerable.Range(0, pcm.Length).FirstOrDefault(i => sound[i] != pcm[i] / 32768f, -1);
                        if (first >= 0) failures.Add($"{name}: {who} plays {sound[first] * 32768f} at {first}, not {pcm[first]}");
                    }
                    // Vorbis' bass channel (5.1) has a low pass and few bits: libvorbis' own files give 14 dB for a tone of 61 Hz and nothing for one of 458 Hz
                    else if (snr.Where((_, c) => channels != 6 || c != 3).Min() < least || (channels == 6 && snr[3] < 10)) failures.Add($"{name}: {who} plays with {InDb(snr)} dB, at least {least} expected");
                }
                if (container == VideoContainer.Mp4)
                {
                    var track = SpawnDev.Codecs.Container.Mp4.Mp4Demuxer.Read(file).Single(t => t.Handler == "soun");
                    if (track.Edits.Count != 1 || track.Edits[0].SegmentDuration * rate != (long)samples * track.MovieTimescale)
                        failures.Add($"{name}: the edit list ends after {track.Edits.FirstOrDefault().SegmentDuration} of {track.MovieTimescale} ticks a second, not after {samples} samples");
                }
                var audio = (await loader.LoadAsync(file)).Audio;
                if (audio == null) failures.Add($"{name}: no sound");
                else if (audio.Channels != channels || audio.SampleRate != rate) failures.Add($"{name}: {audio.Channels} channels at {audio.SampleRate} Hz");
                else Judge("the loader", audio.Samples);
                if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
                {
                    try { Judge("ffmpeg", FfmpegOracle.DecodeFloat(file, ext)); }
                    catch (Exception ex) { failures.Add($"{name}: ffmpeg: {ex.Message}"); }
                }
                Console.WriteLine($"[report] {name}: {file.Length} B, the loader {played}, ffmpeg {FfmpegVerdict(failures, name)}");
            }
            True(failures.Count == 0, string.Join("\n", failures));

            // what a container or a codec does not take is refused before anything is encoded
            Task Refused(VideoContainer container, AudioCodec codec, int channels, int rate, VideoFileEncodeOptions? options = null) =>
                enc.EncodeAsync(frames, 64, 64, 8, 1, new LoadedAudio(rate, channels, new float[channels * 4800]), (options ?? new()) with { Container = container, AudioCodec = codec });
            await ThrowsAsync<NotSupportedException>(() => Refused(VideoContainer.WebM, AudioCodec.Flac, 2, 48000), "FLAC in WebM");
            await ThrowsAsync<NotSupportedException>(() => Refused(VideoContainer.WebM, AudioCodec.Mp3, 2, 48000), "MP3 in WebM");
            await ThrowsAsync<NotSupportedException>(() => Refused(VideoContainer.Mp4, AudioCodec.Vorbis, 2, 48000), "Vorbis in MP4");
            await ThrowsAsync<NotSupportedException>(() => Refused(VideoContainer.Mkv, AudioCodec.Mp3, 3, 48000), "MP3 with three channels");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => Refused(VideoContainer.Mkv, AudioCodec.Mp3, 2, 96000), "MP3 at 96 kHz");
            await ThrowsAsync<NotSupportedException>(() => Refused(VideoContainer.Mkv, AudioCodec.Flac, 9, 48000), "FLAC with nine channels");
            await ThrowsAsync<ArgumentException>(() => Refused(VideoContainer.Mkv, AudioCodec.Flac, 2, 48000, new() { AudioBitrate = 128000 }), "FLAC with a bitrate");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => Refused(VideoContainer.Mkv, AudioCodec.Flac, 2, 48000, new() { FlacBitsPerSample = 32 }), "FLAC with 32 bits");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>FLAC in Ogg: the frames of the FLAC file, a packet each, on pages that end where their sound does; our loader and ffmpeg play every sample.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task FlacEncoderGpu_Ogg_HasTheFilesFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new FlacEncoderGpu(acc);
            using var loader = new AudioLoaderGpu(acc);
            var failures = new List<string>();
            foreach (var (channels, rate, bits, samples, block, pageUs) in new[]
            {
                (2, 44100, 16, 100000, 4096, 1_000_000L), (1, 8000, 8, 4096, 1024, 0L), (6, 48000, 24, 20001, 4608, 200_000L), (2, 48000, 16, 1, 4096, 1_000_000L), (2, 48000, 16, 0, 4096, 1_000_000L),
            })
            {
                string name = $"{channels} x {samples} at {rate} Hz, {bits} bits, blocks of {block}";
                var random = new Random(samples + bits);
                int full = 1 << (bits - 1);
                var pcm = new int[channels * samples];
                for (int i = 0; i < pcm.Length; i++) pcm[i] = (int)(0.3 * full * Math.Sin(i / channels * (0.03 + 0.01 * (i % channels)))) + random.Next(-full / 32, full / 32);
                var options = new FlacEncodeOptions { BlockSize = block, Padding = 0, Tags = new[] { KeyValuePair.Create("TITLE", "tones") } };
                byte[] flac = await enc.EncodeAsync(pcm, channels, rate, bits, options), ogg = await enc.EncodeOggAsync(pcm, channels, rate, bits, options, serial: 7, pageDurationUs: pageUs);
                var floats = pcm.Select(v => v / (float)full).ToArray();
                if (!(await enc.EncodeAsync(floats, channels, rate, bits, options)).AsSpan().SequenceEqual(flac)) failures.Add($"{name}: another file from the same samples as floats");
                if (!(await enc.EncodeOggAsync(floats, channels, rate, bits, options, serial: 7, pageDurationUs: pageUs)).AsSpan().SequenceEqual(ogg)) failures.Add($"{name}: another Ogg file from floats");
                var pages = OggPageReader.EnumeratePages(ogg).ToList();
                var packets = OggPacketReader.AssemblePackets(pages).ToList();
                // the first packet: 9 bytes, then the file's marker and STREAMINFO; then its comment block; then its frames
                var joined = packets[0].Data.Skip(9).Concat(packets.Skip(1).SelectMany(p => p.Data)).ToArray();
                if (!joined.AsSpan().SequenceEqual(flac)) failures.Add($"{name}: the packets are not the FLAC file ({joined.Length} and {flac.Length} bytes)");
                if (packets.Count != 2 + (samples + block - 1) / block) failures.Add($"{name}: {packets.Count} packets");
                if (pages[^1].GranulePosition != samples || !pages[^1].IsEndOfStream) failures.Add($"{name}: the last page is at {pages[^1].GranulePosition}, end of stream {pages[^1].IsEndOfStream}");
                if (samples > 0)
                {
                    var audio = (await loader.LoadAsync(ogg)).Audio;
                    if (audio == null || audio.Channels != channels || audio.SampleRate != rate || !audio.Samples.AsSpan().SequenceEqual(floats))
                        failures.Add($"{name}: the loader plays something else");
                    if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
                    {
                        try
                        {
                            if (!FfmpegOracle.DecodeFloat(ogg, ".oga").AsSpan().SequenceEqual(floats)) failures.Add($"{name}: ffmpeg plays something else");
                        }
                        catch (Exception ex) { failures.Add($"{name}: ffmpeg: {ex.Message}"); }
                    }
                }
                Console.WriteLine($"[report] {name}: {pages.Count} pages, {ogg.Length} B, the FLAC file {flac.Length} B, ffmpeg {FfmpegVerdict(failures, name)}");
            }
            True(failures.Count == 0, string.Join("\n", failures));

            // floats become the nearest integers, halves away from zero, cut at full scale
            const float step = 1f / 32768;
            float[] between = { 1, -1, 2, -2, 0.5f * step, -0.5f * step, 0.49f * step, -0.49f * step, 1.5f * step, -2.5f * step, 32766.5f * step, -32767.5f * step, 0, 100 * step, -100 * step, 7.51f * step };
            int[] nearest = { 32767, -32768, 32767, -32768, 1, -1, 0, 0, 2, -3, 32767, -32768, 0, 100, -100, 8 };
            var decoded = (await loader.LoadAsync(await enc.EncodeAsync(between, 1, 48000))).Audio!.Samples;
            Equal(string.Join(" ", nearest), string.Join(" ", decoded.Select(v => (int)(v * 32768))), "floats to 16 bits");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

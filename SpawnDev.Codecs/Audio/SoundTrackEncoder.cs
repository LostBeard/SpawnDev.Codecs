// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The sound of a video file: interleaved float samples -> the packets of an Opus, Vorbis, FLAC or MP3 track with their times, for WebM, Matroska and MP4 (VideoFileEncoderGpu).
// The encoders run on the accelerator; the host cuts their output into packets.
//
// The times are ffmpeg's, measured as a black box (2026-12-23, ffmpeg 8.1):
//   Delay     what a decoder gives before the sound begins: Opus its pre-skip; Vorbis half of the first block, which only ffmpeg's decoder plays; MP3 the encoder's and the
//             decoder's delay together; FLAC nothing. The first packet starts that long before 0.
//   Discard   what the last packet has past the end of the sound.
//   Config    Opus the OpusHead; Vorbis its three headers with Xiph lacing; FLAC the 34 bytes of its STREAMINFO; MP3 none, and no Xing or Info frame among the packets.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio;

/// <summary>A packet of a sound track, in samples of one channel: where it starts, how much of it plays and how much of it comes after the end of the sound.</summary>
internal readonly record struct SoundPacket(byte[] Data, long Pts, int Duration, int Discard);

/// <summary>A sound track for a container (see the file header).</summary>
internal sealed record SoundPacketStream(AudioCodec Codec, byte[]? Config, int SampleRate, int Channels, int Delay, IReadOnlyList<SoundPacket> Packets)
{
    /// <summary>The bits of a sample as Matroska names them, or null.</summary>
    public int? BitDepth { get; init; }
}

internal static class SoundTrackEncoder
{
    // samples of all channels that become integers in one launch
    private const int Chunk = 1 << 20;

    /// <summary>Refuses, before anything is encoded, what the codec or the container of <paramref name="options"/> does not take.</summary>
    public static void Check(VideoFileEncodeOptions options, LoadedAudio audio)
    {
        var (codec, container) = (options.AudioCodec, options.Container);
        if (audio.Channels < 1 || audio.Samples.Length % audio.Channels != 0) throw new ArgumentException("The sample count is not a multiple of the channel count.", nameof(audio));
        if (container == VideoContainer.WebM && codec is not (AudioCodec.Opus or AudioCodec.Vorbis)) throw new NotSupportedException($"WebM has Opus and Vorbis sound only: {codec} needs MKV or MP4.");
        if (container == VideoContainer.Mp4 && codec == AudioCodec.Vorbis) throw new NotSupportedException("MP4 has no code for Vorbis sound that players know: WebM and MKV take it.");
        switch (codec)
        {
            case AudioCodec.Opus:
            case AudioCodec.Vorbis:
                break;
            case AudioCodec.Flac:
                if (audio.Channels > 8) throw new NotSupportedException("FLAC has 1 to 8 channels.");
                if (options.FlacBitsPerSample is < 4 or > 24) throw new ArgumentOutOfRangeException(nameof(options), "FlacBitsPerSample is 4 to 24.");
                if (options.AudioBitrate != null) throw new ArgumentException("FLAC is lossless, its size follows from the sound: no AudioBitrate with it.", nameof(options));
                break;
            case AudioCodec.Mp3:
                if (audio.Channels > 2) throw new NotSupportedException("MP3 has one or two channels.");
                Mp3EncoderGpu.RateInfo(audio.SampleRate);   // throws for a rate that MP3 does not have
                break;
            default:
                throw new NotSupportedException($"{codec}: Opus, Vorbis, FLAC or MP3.");
        }
    }

    /// <summary>The track of <paramref name="audio"/> in the codec and with the settings of <paramref name="options"/>.</summary>
    public static Task<SoundPacketStream> EncodeAsync(Accelerator accelerator, LoadedAudio audio, VideoFileEncodeOptions options) => options.AudioCodec switch
    {
        AudioCodec.Vorbis => VorbisAsync(accelerator, audio, options),
        AudioCodec.Flac => FlacAsync(accelerator, audio, options),
        AudioCodec.Mp3 => Mp3Async(accelerator, audio, options),
        _ => OpusAsync(accelerator, audio, options),
    };

    private static async Task<SoundPacketStream> OpusAsync(Accelerator accelerator, LoadedAudio audio, VideoFileEncodeOptions options)
    {
        var opus = await OggOpusEncoder.EncodePacketsAsync(accelerator, audio.Samples, audio.SampleRate, audio.Channels,
            (options.AudioOptions ?? new OggOpusEncodeOptions()) with { Bitrate = options.AudioBitrate ?? options.AudioOptions?.Bitrate });
        return new SoundPacketStream(AudioCodec.Opus, opus.OpusHead, 48000, opus.Channels, opus.PreSkip,
            opus.Packets.Select(p => new SoundPacket(p.Data, p.Pts, p.Duration, opus.PacketSamples - p.Duration)).ToList());
    }

    private static async Task<SoundPacketStream> VorbisAsync(Accelerator accelerator, LoadedAudio audio, VideoFileEncodeOptions options)
    {
        var settings = options.VorbisOptions ?? new VorbisEncodeOptions();
        if (options.AudioBitrate is { } bitrate) settings = settings with { Bitrate = bitrate };
        using var pcm = accelerator.Allocate1D(audio.Samples);
        var vorbis = await OggVorbisEncoder.EncodePacketsAsync(accelerator, pcm.View, audio.SampleRate, audio.Channels, settings);
        int delay = 1 << (vorbis.IdentificationHeader[28] & 15) >> 1;   // half a short block, which the first one always is
        var packets = new List<SoundPacket>(vorbis.Packets.Count);
        long at = 0;
        foreach (var p in vorbis.Packets)
        {
            if (packets.Count == 0) packets.Add(new SoundPacket(p.Data, -delay, delay, 0));
            else packets.Add(new SoundPacket(p.Data, at, (int)(p.GranulePosition - at), (int)(p.Duration - (p.GranulePosition - at))));
            at = p.GranulePosition;
        }
        var config = new List<byte> { 2 };
        foreach (int length in new[] { vorbis.IdentificationHeader.Length, vorbis.CommentHeader.Length })
        {
            for (int left = length; ; left -= 255)
            {
                config.Add((byte)Math.Min(left, 255));
                if (left < 255) break;
            }
        }
        config.AddRange(vorbis.IdentificationHeader);
        config.AddRange(vorbis.CommentHeader);
        config.AddRange(vorbis.SetupHeader);
        return new SoundPacketStream(AudioCodec.Vorbis, config.ToArray(), audio.SampleRate, audio.Channels, delay, packets) { BitDepth = 32 };
    }

    private static async Task<SoundPacketStream> FlacAsync(Accelerator accelerator, LoadedAudio audio, VideoFileEncodeOptions options)
    {
        int bits = options.FlacBitsPerSample, count = audio.Samples.Length;
        using var floats = accelerator.Allocate1D(audio.Samples);
        using var samples = accelerator.Allocate1D<int>(count);
        var toIntegers = KernelLoadBatch.Keep(accelerator, "SoundTrackEncoder.ToIntegers", await KernelLoadBatch.RunAsync(accelerator,
            () => accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<int>, int>(ToIntegersKernel)));
        var pacer = new LaunchPacer(accelerator);
        for (int at = 0; at < count; at += Chunk)
        {
            int n = Math.Min(Chunk, count - at);
            toIntegers(n, floats.View.SubView(at, n), samples.View.SubView(at, n), bits);
            await pacer.LaunchedAsync();
        }
        using var encoder = new FlacEncoderGpu(accelerator);
        var flac = await encoder.EncodePacketsAsync(samples.View, audio.Channels, audio.SampleRate, bits, options.FlacOptions);
        long length = count / audio.Channels;
        var packets = flac.Frames.Select((data, k) => new SoundPacket(data, (long)k * flac.BlockSize, (int)Math.Min(flac.BlockSize, length - (long)k * flac.BlockSize), 0)).ToList();
        return new SoundPacketStream(AudioCodec.Flac, flac.StreamInfo, audio.SampleRate, audio.Channels, 0, packets) { BitDepth = bits };
    }

    /// <summary>One thread a sample: the nearest integer of <paramref name="bits"/> bits, halves away from zero, cut at full scale.</summary>
    private static void ToIntegersKernel(Index1D i, ArrayView<float> floats, ArrayView<int> integers, int bits)
    {
        int full = 1 << (bits - 1);
        float value = floats[i] * full;
        int whole;
        if (value >= full - 1) whole = full - 1;
        else if (value <= -full) whole = -full;
        else
        {
            whole = (int)value;
            float rest = value - whole;   // exact
            if (rest >= 0.5f) whole++;
            if (rest <= -0.5f) whole--;
        }
        integers[i] = whole;
    }

    private static async Task<SoundPacketStream> Mp3Async(Accelerator accelerator, LoadedAudio audio, VideoFileEncodeOptions options)
    {
        var settings = (options.Mp3Options ?? new Mp3EncodeOptions()) with { WriteId3 = false, WriteInfoFrame = false };
        var (_, _, lsf) = Mp3EncoderGpu.RateInfo(audio.SampleRate);
        if (options.AudioBitrate is { } bitrate)
            settings = settings with { VbrQuality = null, BitrateKbps = Mp3Tables.BitratesKbps.Skip(lsf ? 17 : 1).Take(14).MinBy(k => Math.Abs(1000L * k - bitrate)) };
        using var encoder = new Mp3EncoderGpu(accelerator);
        var frames = Mp3Frames(await encoder.EncodeAsync(audio.Samples, audio.Channels, audio.SampleRate, settings));
        int frame = lsf ? 576 : 1152;
        long end = audio.Samples.Length / audio.Channels;
        var packets = new List<SoundPacket>(frames.Count);
        foreach (var data in frames)
        {
            long at = (long)packets.Count * frame - Mp3EncoderGpu.CodecDelay;
            int plays = (int)Math.Clamp(end - at, 0, frame);
            packets.Add(new SoundPacket(data, at, plays, frame - plays));
        }
        return new SoundPacketStream(AudioCodec.Mp3, null, audio.SampleRate, audio.Channels, Mp3EncoderGpu.CodecDelay, packets) { BitDepth = 16 };
    }

    /// <summary>The frames of an MP3 stream that has nothing but frames.</summary>
    internal static List<byte[]> Mp3Frames(byte[] stream)
    {
        var frames = new List<byte[]>();
        for (int at = 0; at < stream.Length;)
        {
            if (at + 4 > stream.Length || stream[at] != 0xFF || (stream[at + 1] & 0xE6) != 0xE2) throw new InvalidDataException($"No MP3 frame at byte {at}.");
            int version = stream[at + 1] >> 3 & 3, index = stream[at + 2] >> 4, padding = stream[at + 2] >> 1 & 1;   // the version: 3 MPEG-1, 2 MPEG-2, 0 MPEG-2.5
            int rate = new[] { 44100, 48000, 32000 }[stream[at + 2] >> 2 & 3] >> (version == 3 ? 0 : version == 2 ? 1 : 2);
            int size = (version == 3 ? 144000 : 72000) * Mp3Tables.BitratesKbps[(version == 3 ? 0 : 16) + index] / rate + padding;
            if (size < 4 || at + size > stream.Length) throw new InvalidDataException($"The MP3 frame at byte {at} is cut off.");
            frames.Add(stream.AsSpan(at, size).ToArray());
            at += size;
        }
        return frames;
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Ogg Opus encoding: PCM -> Opus packets (OpusEncoderGpu, on the accelerator) -> an Ogg Opus file (OggOpusWriter, RFC 7845).
//
// The stream layout matches what the ffmpeg binary (8.1, libopus) writes for the same input, as measured by running it:
//   * application Audio, unconstrained VBR, 20 ms packets; the default bitrate is 64000 b/s mono, 96000 b/s stereo;
//   * pre-skip = the encoder's lookahead (OPUS_GET_LOOKAHEAD) in 48 kHz samples; OpusHead's input rate = the source rate;
//   * ceil((samples + lookahead) / frame) packets (samples, lookahead and frame at the source rate): the input is followed
//     by zeros so the decoder's output covers every input sample after the pre-skip; an empty input gives the two header
//     pages only;
//   * packet k starts at 48 kHz pts -preSkip + 960 k; the last packet ends at the final granule, preSkip + the input length
//     at 48 kHz (RFC 7845 section 4.4).
// The packets themselves are this library's libopus-compatible CELT-only encode, not FFmpeg's (a different libopus build).
//
// Host role (pure coordinator): it uploads the input once, launches the float -> int16 conversion (PcmConvertKernels) and
// the zero padding on the accelerator, dispatches one OpusEncoderGpu packet per 20 ms (each reads its PCM straight from
// the device input, the last one or two from a small zero-padded tail buffer), gathers the packets in a device arena and
// reads them back once per second of audio, then frames them into Ogg pages (a container writer, allowed on the host).
//
// More than two channels go through OpusMultistreamEncoderGpu instead: surround sound (channel mapping family 1, the input in the order of a WAVE file, as ffmpeg has it), ambisonics (2, or
// 3 with a matrix) or separate channels (255). The default bitrate is ffmpeg's there too: 64000 b/s a stream and 32000 more for a stereo one (measured with 3 to 8 channels). So are the
// number of packets and the granules for the other packet durations; only below 10 ms ffmpeg changes the application to restricted low delay by itself, and this does not.

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Audio.Opus;

/// <summary>Settings of <see cref="OggOpusEncoder"/>.</summary>
public sealed record OggOpusEncodeOptions
{
    /// <summary>Bits per second (OPUS_SET_BITRATE), all channels together; null = 64000 for mono, 96000 for stereo, and for more channels the sum over their streams, such as 320000 for 5.1
    /// (FFmpeg's libopus default).</summary>
    public int? Bitrate { get; init; }

    /// <summary>Complexity 0..10 (OPUS_SET_COMPLEXITY). At 10 the encoder hears 1.9 s ahead to decide what is speech and what is music.</summary>
    public int Complexity { get; init; } = 9;

    /// <summary>Variable bitrate (OPUS_SET_VBR).</summary>
    public bool Vbr { get; init; } = true;

    /// <summary>Constrained VBR (OPUS_SET_VBR_CONSTRAINT); off, as FFmpeg's libopus wrapper sets it by default.</summary>
    public bool VbrConstraint { get; init; }

    /// <summary>The encoder application (OPUS_SET_APPLICATION).</summary>
    public OpusEncoderApplication Application { get; init; } = OpusEncoderApplication.Audio;

    /// <summary>The coder: whichever libopus would take (the default), SILK, which is better for speech at low rates, or CELT (<see cref="OpusEncoderGpu.Mode"/>).</summary>
    public OpusEncoderMode Mode { get; init; }

    /// <summary>Redundant frames against packet loss, in SILK packets (OPUS_SET_INBAND_FEC); they take <see cref="PacketLossPercent"/> to be above zero.</summary>
    public OpusInbandFec InbandFec { get; init; }

    /// <summary>Packets of one or two bytes during silence, for SILK (OPUS_SET_DTX).</summary>
    public bool Dtx { get; init; }

    /// <summary>Expected packet loss in percent, 0..100 (OPUS_SET_PACKET_LOSS_PERC).</summary>
    public int PacketLossPercent { get; init; }

    /// <summary>OPUS_SET_PHASE_INVERSION_DISABLED.</summary>
    public bool PhaseInversionDisabled { get; init; }

    /// <summary>
    /// The channel mapping family (RFC 7845 section 5.1.1, RFC 8486): 0 mono or stereo, 1 surround sound of up to 8 channels, 2 ambisonics, 3 ambisonics with a matrix, 255 separate channels.
    /// Null: 0 for one or two channels, 1 for three to eight. The channels of family 1 come in the order of a WAVE file (5.1: left, right, centre, low frequencies, left and right behind).
    /// </summary>
    public int? ChannelMappingFamily { get; init; }

    /// <summary>Milliseconds of sound in a packet: 2.5, 5, 10, 20 (the default), 40, 60, 80, 100 or 120.</summary>
    public double PacketDurationMs { get; init; } = 20;

    /// <summary>The coded bandwidth, or null for automatic (OPUS_SET_BANDWIDTH). Surround sound has its own by the bitrate.</summary>
    public OpusBandwidth? Bandwidth { get; init; }

    /// <summary>The widest automatic bandwidth (OPUS_SET_MAX_BANDWIDTH).</summary>
    public OpusBandwidth MaxBandwidth { get; init; } = OpusBandwidth.Fullband;

    /// <summary>What the sound is (OPUS_SET_SIGNAL).</summary>
    public OpusEncoderSignal Signal { get; init; } = OpusEncoderSignal.Auto;

    /// <summary>1: stereo is coded in mono; 2: always in stereo (not if there is a mono stream); null: by the bitrate (OPUS_SET_FORCE_CHANNELS).</summary>
    public int? ForceChannels { get; init; }

    /// <summary>Frames that do not depend on those before them (OPUS_SET_PREDICTION_DISABLED).</summary>
    public bool PredictionDisabled { get; init; }

    /// <summary>The significant bits of the samples, 8..24 (OPUS_SET_LSB_DEPTH); the encoder takes 16 at most.</summary>
    public int LsbDepth { get; init; } = 24;

    /// <summary>What a decoder is to amplify the sound by, in 1/256 dB (the output gain of the OpusHead). The packets are the same.</summary>
    public short OutputGainQ8 { get; init; }

    /// <summary>The sound in an Ogg page in microseconds (FFmpeg's -page_duration, one second); 0: as much as fits.</summary>
    public long PageDurationUs { get; init; } = 1_000_000;

    /// <summary>The OpusTags vendor string.</summary>
    public string Vendor { get; init; } = "ffmpeg";

    /// <summary>User comments, written in order as "KEY=value"; null for none.</summary>
    public IReadOnlyList<KeyValuePair<string, string>>? Tags { get; init; }

    /// <summary>The Ogg logical bitstream serial number.</summary>
    public uint Serial { get; init; }

    /// <summary>The input sample rate written to OpusHead; null = the rate of the PCM being encoded.</summary>
    public int? InputSampleRate { get; init; }
}

/// <summary>One Opus packet: its bytes, 48 kHz decode time (the first is -PreSkip) and duration.</summary>
public sealed record EncodedOpusPacket(byte[] Data, long Pts, int Duration);

/// <summary>An encoded Opus stream for a container: the OpusHead (RFC 7845), the pre-skip and the packets.</summary>
public sealed record OpusPacketStream(byte[] OpusHead, int PreSkip, int Channels, IReadOnlyList<EncodedOpusPacket> Packets)
{
    /// <summary>What a whole packet covers in 48 kHz samples, 960 for 20 ms: the last one has that much too, and a container says what of it is past the end of the sound.</summary>
    public int PacketSamples { get; init; } = 960;
}

/// <summary>
/// Encodes PCM to an Ogg Opus file with <see cref="OpusEncoderGpu"/> or, for more than two channels,
/// <see cref="OpusMultistreamEncoderGpu"/> (on the accelerator) and <see cref="OggOpusWriter"/>.
/// Input is interleaved PCM at 8, 12, 16, 24 or 48 kHz, 1 to 255 channels (<see cref="OggOpusEncodeOptions.ChannelMappingFamily"/>):
/// int16, or float (full scale +-1.0, converted on the accelerator as <see cref="PcmConvertKernels.FloatToS16Kernel"/>
/// describes). Each input has a managed, a JS typed array (browser accelerators) and an
/// <see cref="ArrayView1D{T, TStride}"/> overload; each returns the file, or writes it to a caller's <see cref="Stream"/>.
/// </summary>
public static class OggOpusEncoder
{
    /// <summary>Bytes gathered on the accelerator per readback, unless one packet can be larger or a second of packets is smaller.</summary>
    private const int ArenaBytes = 1 << 20;
    /// <summary>Samples converted per float -> int16 launch (keeps each launch bounded).</summary>
    private const int ConvertChunk = 1 << 20;

    // ---- int16, managed ----

    /// <summary>Encode interleaved int16 PCM; returns the Ogg Opus file.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ReadOnlyMemory<short> pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        using var ms = new MemoryStream();
        await EncodeAsync(accelerator, pcm, sampleRate, channels, ms, options);
        return ms.ToArray();
    }

    /// <summary>Encode interleaved int16 PCM into <paramref name="output"/> (left open).</summary>
    public static async Task EncodeAsync(Accelerator accelerator, ReadOnlyMemory<short> pcm, int sampleRate, int channels, Stream output,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var d = accelerator.Allocate1D<short>(Math.Max(1, pcm.Length));
        Upload(d.View, pcm.Span);
        await EncodeAsync(accelerator, d.View.SubView(0, pcm.Length), sampleRate, channels, output, options);
    }

    // ---- float, managed ----

    /// <summary>Encode interleaved float PCM; returns the Ogg Opus file.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ReadOnlyMemory<float> pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        using var ms = new MemoryStream();
        await EncodeAsync(accelerator, pcm, sampleRate, channels, ms, options);
        return ms.ToArray();
    }

    /// <summary>Encode interleaved float PCM into <paramref name="output"/> (left open).</summary>
    public static async Task EncodeAsync(Accelerator accelerator, ReadOnlyMemory<float> pcm, int sampleRate, int channels, Stream output,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var d = accelerator.Allocate1D<float>(Math.Max(1, pcm.Length));
        Upload(d.View, pcm.Span);
        await EncodeAsync(accelerator, d.View.SubView(0, pcm.Length), sampleRate, channels, output, options);
    }

    // ---- JS typed arrays (browser accelerators) ----

    /// <summary>Encode interleaved int16 PCM held in a JS <see cref="Int16Array"/> (browser accelerators); the samples go
    /// JS -> GPU without entering the .NET heap. Returns the Ogg Opus file.</summary>
    [SupportedOSPlatform("browser")]
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, Int16Array pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        using var ms = new MemoryStream();
        await EncodeAsync(accelerator, pcm, sampleRate, channels, ms, options);
        return ms.ToArray();
    }

    /// <summary>Encode interleaved int16 PCM held in a JS <see cref="Int16Array"/> into <paramref name="output"/> (left open).</summary>
    [SupportedOSPlatform("browser")]
    public static async Task EncodeAsync(Accelerator accelerator, Int16Array pcm, int sampleRate, int channels, Stream output,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        ArgumentNullException.ThrowIfNull(pcm);
        long n = (long)pcm.ByteLength / sizeof(short);
        using var d = accelerator.Allocate1D<short>(Math.Max(1, n));
        if (n > 0) DeviceTransfer.Upload(d.View.SubView(0, n), (TypedArray)pcm);
        await EncodeAsync(accelerator, d.View.SubView(0, n), sampleRate, channels, output, options);
    }

    /// <summary>Encode interleaved float PCM held in a JS <see cref="Float32Array"/> (browser accelerators); the samples go
    /// JS -> GPU without entering the .NET heap. Returns the Ogg Opus file.</summary>
    [SupportedOSPlatform("browser")]
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, Float32Array pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        using var ms = new MemoryStream();
        await EncodeAsync(accelerator, pcm, sampleRate, channels, ms, options);
        return ms.ToArray();
    }

    /// <summary>Encode interleaved float PCM held in a JS <see cref="Float32Array"/> into <paramref name="output"/> (left open).</summary>
    [SupportedOSPlatform("browser")]
    public static async Task EncodeAsync(Accelerator accelerator, Float32Array pcm, int sampleRate, int channels, Stream output,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        ArgumentNullException.ThrowIfNull(pcm);
        long n = (long)pcm.ByteLength / sizeof(float);
        using var d = accelerator.Allocate1D<float>(Math.Max(1, n));
        if (n > 0) DeviceTransfer.Upload(d.View.SubView(0, n), (TypedArray)pcm);
        await EncodeAsync(accelerator, d.View.SubView(0, n), sampleRate, channels, output, options);
    }

    // ---- on the accelerator ----

    /// <summary>Encode interleaved float PCM already on the accelerator; returns the Ogg Opus file.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ArrayView1D<float, Stride1D.Dense> pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        using var ms = new MemoryStream();
        await EncodeAsync(accelerator, pcm, sampleRate, channels, ms, options);
        return ms.ToArray();
    }

    /// <summary>Encode interleaved float PCM already on the accelerator into <paramref name="output"/> (left open). The
    /// floats are converted to int16 on the accelerator.</summary>
    public static async Task EncodeAsync(Accelerator accelerator, ArrayView1D<float, Stride1D.Dense> pcm, int sampleRate, int channels, Stream output,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        long n = pcm.Length;
        using var s16 = accelerator.Allocate1D<short>(Math.Max(1, n));
        if (n > 0)
        {
            var convert = await OpusEncoderGpu.GetFloatToS16Async(accelerator);   // the accelerator's shared set (kept alive)
            var pacer = new LaunchPacer(accelerator);
            for (long at = 0; at < n; at += ConvertChunk)
            {
                int count = (int)Math.Min(ConvertChunk, n - at);
                convert(count, pcm.SubView(at, count), s16.View.SubView(at, count));
                await pacer.LaunchedAsync();
            }
        }
        await EncodeAsync(accelerator, s16.View.SubView(0, n), sampleRate, channels, output, options);
    }

    /// <summary>Encode interleaved int16 PCM already on the accelerator; returns the Ogg Opus file.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ArrayView1D<short, Stride1D.Dense> pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        using var ms = new MemoryStream();
        await EncodeAsync(accelerator, pcm, sampleRate, channels, ms, options);
        return ms.ToArray();
    }

    /// <summary>
    /// Encode interleaved int16 PCM already on the accelerator into <paramref name="output"/> (left open). Every other
    /// overload funnels into this one. Only the packets come back from the accelerator.
    /// </summary>
    public static async Task EncodeAsync(Accelerator accelerator, ArrayView1D<short, Stride1D.Dense> pcm, int sampleRate, int channels, Stream output,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        ArgumentNullException.ThrowIfNull(output);
        options ??= new OggOpusEncodeOptions();
        OggOpusWriter? writer = null;
        try
        {
            await EncodeCoreAsync(accelerator, pcm, sampleRate, channels, options,
                head => writer = new OggOpusWriter(output, new OggOpusWriterOptions
                {
                    Channels = channels,
                    PreSkip = PreSkipOf(head),
                    OpusHead = head,
                    Vendor = options.Vendor,
                    Tags = options.Tags,
                    Serial = options.Serial,
                    PageDurationUs = options.PageDurationUs,
                }, leaveOpen: true),
                (packet, pts, duration) => writer!.WritePacket(packet, pts, duration));
            writer?.Finish();
        }
        finally { writer?.Dispose(); }
    }

    /// <summary>
    /// Encode interleaved int16 PCM already on the accelerator into raw Opus packets plus the OpusHead and
    /// pre-skip a container needs (MP4 / WebM): the same packets <see cref="EncodeAsync(Accelerator, ArrayView1D{short, Stride1D.Dense}, int, int, Stream, OggOpusEncodeOptions?)"/>
    /// puts in its Ogg pages. Packet k of 20 ms decodes at 48 kHz time <c>-PreSkip + 960 k</c>.
    /// </summary>
    public static async Task<OpusPacketStream> EncodePacketsAsync(Accelerator accelerator, ArrayView1D<short, Stride1D.Dense> pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        options ??= new OggOpusEncodeOptions();
        var head = System.Array.Empty<byte>();
        var packets = new List<EncodedOpusPacket>();
        await EncodeCoreAsync(accelerator, pcm, sampleRate, channels, options, h => head = h,
            (packet, pts, duration) => packets.Add(new EncodedOpusPacket(packet.ToArray(), pts, duration)));
        return new OpusPacketStream(head, PreSkipOf(head), channels, packets) { PacketSamples = (int)(48 * options.PacketDurationMs) };
    }

    /// <summary>As <see cref="EncodePacketsAsync(Accelerator, ArrayView1D{short, Stride1D.Dense}, int, int, OggOpusEncodeOptions?)"/> for interleaved float PCM (managed).</summary>
    public static async Task<OpusPacketStream> EncodePacketsAsync(Accelerator accelerator, ReadOnlyMemory<float> pcm, int sampleRate, int channels,
        OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        long n = pcm.Length;
        using var f = accelerator.Allocate1D<float>(Math.Max(1, n));
        Upload(f.View, pcm.Span);
        using var s16 = accelerator.Allocate1D<short>(Math.Max(1, n));
        if (n > 0)
        {
            var convert = await OpusEncoderGpu.GetFloatToS16Async(accelerator);
            var pacer = new LaunchPacer(accelerator);
            for (long at = 0; at < n; at += ConvertChunk)
            {
                int count = (int)Math.Min(ConvertChunk, n - at);
                convert(count, f.View.SubView(at, count), s16.View.SubView(at, count));
                await pacer.LaunchedAsync();
            }
        }
        return await EncodePacketsAsync(accelerator, s16.View.SubView(0, n), sampleRate, channels, options);
    }

    /// <summary>
    /// The encode every overload shares: <paramref name="begin"/> gets the OpusHead before the first
    /// packet, then <paramref name="packet"/> gets each packet with its 48 kHz decode time and duration.
    /// </summary>
    private static async Task EncodeCoreAsync(Accelerator accelerator, ArrayView1D<short, Stride1D.Dense> pcm, int sampleRate, int channels,
        OggOpusEncodeOptions options, Action<byte[]> begin, PacketSink packet)
    {
        int family = options.ChannelMappingFamily ?? (channels <= 2 ? 0 : 1);
        if (channels is < 1 or > 255 || family == 0 && channels > 2 || family == 1 && channels > 8)
            throw new ArgumentOutOfRangeException(nameof(channels), options.ChannelMappingFamily == null
                ? "1 to 8 channels, or up to 255 with a ChannelMappingFamily of 2, 3 or 255." : $"Channel mapping family {family} does not have {channels} channels.");
        if (sampleRate is not (8000 or 12000 or 16000 or 24000 or 48000))
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Opus encodes 8, 12, 16, 24 or 48 kHz.");
        if (pcm.Length % channels != 0) throw new ArgumentException("The sample count is not a multiple of the channel count.", nameof(pcm));

        if (options.PacketDurationMs is not (2.5 or 5 or 10 or 20 or 40 or 60 or 80 or 100 or 120))
            throw new ArgumentOutOfRangeException(nameof(options), "PacketDurationMs is 2.5, 5, 10, 20, 40, 60, 80, 100 or 120.");

        using var single = family != 0 ? null : new OpusEncoderGpu(accelerator, sampleRate, channels, options.Application)
        {
            Bitrate = options.Bitrate ?? (channels == 1 ? 64000 : 96000),
            Complexity = options.Complexity,
            Vbr = options.Vbr,
            VbrConstraint = options.VbrConstraint,
            Mode = options.Mode,
            InbandFec = options.InbandFec,
            Dtx = options.Dtx,
            Bandwidth = options.Bandwidth,
            MaxBandwidth = options.MaxBandwidth,
            Signal = options.Signal,
            ForceChannels = options.ForceChannels,
            PacketLossPercent = options.PacketLossPercent,
            PredictionDisabled = options.PredictionDisabled,
            PhaseInversionDisabled = options.PhaseInversionDisabled,
            LsbDepth = options.LsbDepth,
            PacketDurationMs = options.PacketDurationMs,
        };
        using var multi = family == 0 ? null : family == 3 ? OpusMultistreamEncoderGpu.CreateProjection(accelerator, sampleRate, channels, options.Application)
            : OpusMultistreamEncoderGpu.CreateSurround(accelerator, sampleRate, channels, family, options.Application, waveOrder: true);
        if (multi != null)
        {
            multi.Bitrate = options.Bitrate ?? 64000 * multi.StreamCount + 32000 * multi.CoupledCount;
            multi.Complexity = options.Complexity;
            multi.Vbr = options.Vbr;
            multi.VbrConstraint = options.VbrConstraint;
            multi.Mode = options.Mode;
            multi.InbandFec = options.InbandFec;
            multi.Dtx = options.Dtx;
            multi.Bandwidth = options.Bandwidth;
            multi.MaxBandwidth = options.MaxBandwidth;
            multi.Signal = options.Signal;
            multi.ForceChannels = options.ForceChannels;
            multi.PacketLossPercent = options.PacketLossPercent;
            multi.PredictionDisabled = options.PredictionDisabled;
            multi.PhaseInversionDisabled = options.PhaseInversionDisabled;
            multi.LsbDepth = options.LsbDepth;
            multi.PacketDurationMs = options.PacketDurationMs;
        }
        int scale = 48000 / sampleRate;
        int frame = (int)(sampleRate * options.PacketDurationMs / 1000);        // of one channel, at the source rate
        int frameTicks = frame * scale;                                         // 960 for 20 ms
        int lookahead = single?.Lookahead ?? multi!.Lookahead;
        int preSkip = lookahead * scale;
        var head = multi?.GetOpusHead() ?? OggOpusWriter.BuildOpusHead(new OggOpusWriterOptions { Channels = channels, PreSkip = preSkip });
        BinaryPrimitives.WriteUInt32LittleEndian(head.AsSpan(12), (uint)(options.InputSampleRate ?? sampleRate));
        // a matrix has a gain of its own
        BinaryPrimitives.WriteInt16LittleEndian(head.AsSpan(16), (short)Math.Clamp((multi?.DemixingGainQ8 ?? 0) + options.OutputGainQ8, short.MinValue, short.MaxValue));
        long samples = pcm.Length / channels;
        long packets = samples == 0 ? 0 : (samples + lookahead + frame - 1) / frame;
        long finalGranule = samples * scale + preSkip;

        begin(head);
        if (packets == 0) return;

        // Packets whose sound, and what the encoder hears behind it, is wholly inside the input are encoded from it in place;
        // the rest from a zeroed tail buffer that starts with the input's leftover samples.
        int hears = options.Complexity == 10 ? Math.Max(frame, 95 * sampleRate / 50) : frame;
        long whole = samples < hears ? 0 : (samples - hears) / frame + 1;
        long frameValues = (long)frame * channels;
        long leftover = (samples - whole * frame) * channels;
        using var tail = accelerator.Allocate1D<short>((packets - whole) * frameValues);
        tail.MemSetToZero();
        if (leftover > 0) tail.View.SubView(0, leftover).CopyFrom(pcm.SubView(whole * frameValues, leftover));

        int coded = Math.Max(1, frame / (sampleRate / 50));                     // frames of up to 20 ms in a packet
        int slot = single != null && coded == 1 ? OpusEncoderGpu.MaxPacketBytes : (single != null ? 1 : multi!.StreamCount) * (coded * 1275 + 12);
        int perReadback = (int)Math.Ceiling(1000 / options.PacketDurationMs);   // a second of sound
        using var arena = accelerator.Allocate1D<byte>(Math.Min((long)perReadback * slot, Math.Max(ArenaBytes, slot)));
        var lengths = new int[perReadback];
        long first = 0;                                                         // the first packet in the arena
        int used = 0, bytes = 0;
        for (long k = 0; k < packets; k++)
        {
            int given = (int)Math.Min(hears, k < whole ? hears : (packets - k) * frame);
            var input = k < whole ? pcm.SubView(k * frameValues, (long)given * channels) : tail.View.SubView((k - whole) * frameValues, (long)given * channels);
            var room = arena.View.SubView(bytes, slot);
            lengths[used] = single != null ? await single.EncodePacketAsync(input, given, room, slot) : await multi!.EncodePacketAsync(input, given, room, slot);
            bytes += lengths[used++];
            if (used == perReadback || bytes + slot > arena.Length || k == packets - 1)
            {
                var data = await DeviceTransfer.DownloadAsync(arena.View, bytes);
                int at = 0;
                for (int i = 0; i < used; i++)
                {
                    long index = first + i;
                    long pts = -preSkip + index * frameTicks;
                    int duration = index < packets - 1 ? frameTicks : (int)(finalGranule - preSkip - pts);
                    packet(data.AsSpan(at, lengths[i]), pts, duration);
                    at += lengths[i];
                }
                first += used;
                used = 0;
                bytes = 0;
            }
        }
    }

    private static int PreSkipOf(byte[] opusHead) => BinaryPrimitives.ReadUInt16LittleEndian(opusHead.AsSpan(10));

    private delegate void PacketSink(ReadOnlySpan<byte> packet, long pts, int duration);

    /// <summary>
    /// Compile and load every kernel the encode uses (encodes 50 ms of stereo silence from int16 and from float), so the
    /// first real encode does not wait for them. On browser backends the first shader compile can take a long time; call
    /// this early.
    /// </summary>
    public static Task WarmUpAsync(Accelerator accelerator) => WarmUpAsync(accelerator, 2);

    /// <summary>As <see cref="WarmUpAsync(Accelerator)"/> for sound of <paramref name="channels"/> channels: more than two need some kernels more, and so do <paramref name="options"/> with which the
    /// encoder takes SILK. At complexity 10 the sound itself can make it do so: then this loads both coders.</summary>
    public static async Task WarmUpAsync(Accelerator accelerator, int channels, OggOpusEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);   // one release for both warm-up encodes
        await EncodeAsync(accelerator, new short[2400 * channels], 48000, channels, options);
        await EncodeAsync(accelerator, new float[2400 * channels], 48000, channels, options);
        if (options is { Mode: OpusEncoderMode.Auto, Complexity: 10 }) await EncodeAsync(accelerator, new short[2400 * channels], 48000, channels, options with { Mode = OpusEncoderMode.Silk });
    }

    private static void Upload<T>(ArrayView1D<T, Stride1D.Dense> dest, ReadOnlySpan<T> src) where T : unmanaged
    {
        if (src.Length == 0) return;
        dest.SubView(0, src.Length).CopyFromCPU(ref MemoryMarshal.GetReference(src), src.Length);
    }
}

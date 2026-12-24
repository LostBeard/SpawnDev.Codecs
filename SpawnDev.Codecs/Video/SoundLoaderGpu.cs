// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The sound of a video or sound file: a track's packets, as WebM / Matroska, MP4 or Ogg holds them, or the samples of a WAV, AIFF, AU or CAF file, to interleaved float samples,
// cut where the file says the sound begins and ends. Opus, Vorbis, MP3, FLAC, ADPCM and PCM decode here; any other codec (AAC, for example) is handed over undecoded, with what a decoder needs.
//
// The rules are ffmpeg's, which ComfyUI's LoadVideo uses, measured as a black box (scripts/video/make_video_sound_fixtures.py):
//   Matroska  CodecDelay is cut from the start (Opus: the pre-skip of its header, the same time) and DiscardPadding from the end. ffmpeg's Vorbis decoder also plays the half
//             block of the first packet, which CodecDelay then cuts; ours gives nothing for that packet, so only what goes past it is cut.
//   MP4       the first edit's media time is cut from the start; the sound ends with the last sample's duration.
//   Ogg       see OggSoundReader.
//   Samples   integers over 2^(bits - 1); the channels of Vorbis, and of Opus with its channel order (mapping family 1), in the order of a WAVE file (Vorbis has the centre
//             second), as ffmpeg gives them; the output gain of an OpusHead, without a limit at full scale.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.Codecs.Container;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video;

/// <summary>How a PCM track stores a sample.</summary>
public struct PcmSampleFormat
{
    /// <summary>Bytes a sample: 1 (unsigned, unless <see cref="SignedByte"/> or <see cref="Law"/> say otherwise), 2, 3, 4 or 8 (signed), or 4 or 8 of floating point.</summary>
    public int Bytes;
    /// <summary>1: floating point.</summary>
    public int IsFloat;
    /// <summary>1: the most significant byte comes first.</summary>
    public int BigEndian;
    /// <summary>1: a sample of one byte is signed, as in AIFF and AU files.</summary>
    public int SignedByte;
    /// <summary>1: A-law, 2: mu-law (ITU-T G.711), a byte a sample.</summary>
    public int Law;
    /// <summary>Floating point whose full scale is 2 to this power, not 1 (24.0 samples of Cool Edit: 23).</summary>
    public int Exponent;
}

/// <summary>The codecs of a sound that decode here.</summary>
internal enum SoundCodec { Opus, Vorbis, Mp3, Flac, Pcm, Adpcm, Telephone }

/// <summary>A sound track that decodes here. Start, End and Length count samples of a channel.</summary>
/// <param name="Codec">The codec.</param>
/// <param name="Config">Its headers: the OpusHead, the three Vorbis headers (Xiph lacing), FLAC's STREAMINFO.</param>
/// <param name="Packets">The packets in order.</param>
/// <param name="SampleRate">What the container says, samples a second (48000 for Opus).</param>
/// <param name="Channels">What the container says.</param>
internal sealed record SoundTrack(SoundCodec Codec, byte[]? Config, IReadOnlyList<byte[]> Packets, int SampleRate, int Channels)
{
    /// <summary>What the container cuts from the start and from the end.</summary>
    public long Start { get; init; }
    public long End { get; init; }
    /// <summary>The most that plays; -1: everything.</summary>
    public long Length { get; init; } = -1;
    public PcmSampleFormat Pcm { get; init; }
    public AdpcmLayout? Adpcm { get; init; }
    public TelephoneLayout? Telephone { get; init; }
    /// <summary>Ogg: packets of the pages before the last one, and how many samples those of the last one play at most.</summary>
    public (int Packets, long Samples)? Tail { get; init; }
    /// <summary>Ogg with Vorbis: packets of the first page, and the samples of them that play; those before that are left out.</summary>
    public (int Packets, long Samples)? Front { get; init; }

    /// <summary>What <see cref="Front"/> and <see cref="Tail"/> cut from the start and from the end, if the first k packets decode to <paramref name="after"/>[k] samples.</summary>
    public (long Start, long End) Edges(long[] after) =>
        (Front is { } f ? Math.Max(0, after[f.Packets] - f.Samples) : 0, Tail is { } t ? Math.Max(0, after[^1] - after[t.Packets] - t.Samples) : 0);

    private static long Samples(long ns, int rate) => (long)(((Int128)ns * rate + 500_000_000) / 1_000_000_000);

    /// <summary>A Matroska track with its blocks: one of the two is null.</summary>
    public static (SoundTrack? Sound, UndecodedAudio? Undecoded) FromMatroska(MatroskaTrack track, IReadOnlyList<MatroskaFrame> blocks, ulong scaleNs)
    {
        int channels = (int)(track.Channels ?? 1), bits = (int)(track.BitDepth ?? 0);
        SoundCodec? codec = track.CodecId switch
        {
            "A_OPUS" when OpusDecodes(track.CodecPrivate) => SoundCodec.Opus,
            "A_VORBIS" => SoundCodec.Vorbis,
            "A_MPEG/L3" or "A_MPEG/L2" or "A_MPEG/L1" => SoundCodec.Mp3,
            "A_FLAC" => SoundCodec.Flac,
            "A_PCM/INT/LIT" or "A_PCM/INT/BIG" when bits is 8 or 16 or 24 or 32 => SoundCodec.Pcm,
            "A_PCM/FLOAT/IEEE" when bits is 32 or 64 => SoundCodec.Pcm,
            _ => null,
        };
        int rate = codec == SoundCodec.Opus ? 48000 : (int)Math.Round(track.SamplingFrequency ?? 8000);   // 8000: Matroska's default
        long delay = Samples((long)(track.CodecDelayNs ?? 0), rate);
        // the format as a WAV file has it
        if (track.CodecId == "A_MS/ACM" && track.CodecPrivate is { } wave && PcmFileReader.WavSound(wave, false, blocks.Select(b => b.Data).ToList(), 0) is { } sound)
            return (sound with { Start = delay }, null);
        if (codec is { } known)
        {
            long end = 0;
            foreach (var b in blocks)
                if (b.DiscardPaddingNs is > 0 and var ns) end = Samples(ns, rate);
            return (new SoundTrack(known, known == SoundCodec.Flac ? FlacStreamInfo(track.CodecPrivate, 4) : track.CodecPrivate, blocks.Select(b => b.Data).ToList(), rate, channels)
            {
                Start = delay,
                End = end,
                Pcm = new PcmSampleFormat { Bytes = bits / 8, IsFloat = track.CodecId == "A_PCM/FLOAT/IEEE" ? 1 : 0, BigEndian = track.CodecId == "A_PCM/INT/BIG" ? 1 : 0 },
            }, null);
        }
        // the times are those of the blocks; the packets laced into one block follow each other by the track's duration of one
        long each = Samples((long)(track.DefaultDurationNs ?? 0), rate);
        var pts = blocks.Select(b => (long)((Int128)b.Timestamp * scaleNs * rate / 1_000_000_000) + b.LaceIndex * each - delay).ToList();
        var packets = new List<UndecodedAudioPacket>();
        for (int i = 0; i < blocks.Count; i++)
            packets.Add(new UndecodedAudioPacket(blocks[i].Data, pts[i], each > 0 ? each : i + 1 < pts.Count ? pts[i + 1] - pts[i] : i > 0 ? pts[i] - pts[i - 1] : 0));
        return (null, new UndecodedAudio(track.CodecId, track.CodecPrivate, rate, channels, rate, delay, packets));
    }

    /// <summary>An MP4 track: one of the two is null.</summary>
    public static (SoundTrack? Sound, UndecodedAudio? Undecoded) FromMp4(Mp4Track track)
    {
        long priming = track.Edits.FirstOrDefault(e => e.MediaTime >= 0).MediaTime;
        var boxes = track.SampleEntryBoxes;
        var packets = track.Samples.Select(s => s.Data).ToList();
        if (track.SampleEntry == "Opus" && boxes.TryGetValue("dOps", out var dOps) && OpusDecodes(VideoLoaderGpu.OpusHeadFromDOps(dOps)))
            return (new SoundTrack(SoundCodec.Opus, VideoLoaderGpu.OpusHeadFromDOps(dOps), packets, 48000, track.Channels) { Length = VideoLoaderGpu.Mp4OpusLength(track, dOps) }, null);

        int type = 0;
        byte[]? config = null;
        if (boxes.TryGetValue("esds", out var esds)) (type, config) = VideoLoaderGpu.DecoderConfig(esds);
        SoundCodec? codec = track.SampleEntry switch
        {
            "mp4a" when type is 0x6B or 0x69 => SoundCodec.Mp3,   // ISO/IEC 11172-3 and 13818-3 audio
            ".mp3" => SoundCodec.Mp3,
            "fLaC" when boxes.ContainsKey("dfLa") => SoundCodec.Flac,
            "ipcm" or "fpcm" when boxes.TryGetValue("pcmC", out var c) && c.Length >= 6 && (track.SampleEntry == "ipcm" ? c[5] is 16 or 24 or 32 : c[5] is 32 or 64) => SoundCodec.Pcm,
            _ => null,
        };
        if (codec is { } known)
        {
            int rate = track.SampleRate;
            byte[]? stream = known == SoundCodec.Flac ? FlacStreamInfo(boxes["dfLa"], 4) : null;
            if (stream != null) rate = stream[10] << 12 | stream[11] << 4 | stream[12] >> 4;   // the sample entry has no room for more than 65535 Hz
            long unit = Math.Max(1, track.Timescale), start = priming * rate / unit, end = track.Samples.Sum(s => s.Duration) * rate / unit;
            var pcm = known == SoundCodec.Pcm
                ? new PcmSampleFormat { Bytes = boxes["pcmC"][5] / 8, IsFloat = track.SampleEntry == "fpcm" ? 1 : 0, BigEndian = 1 - (boxes["pcmC"][4] & 1) } : default;
            return (new SoundTrack(known, stream, packets, rate, track.Channels)
            {
                Start = start,
                Length = end > start ? end - start : -1,
                Pcm = pcm,
            }, null);
        }
        // not a codec that decodes here (ComfyUI writes AAC into MP4): handed over undecoded, with the encoder delay (the first non-empty edit's media time) and each
        // packet's presentation time
        config ??= boxes.GetValueOrDefault("dOps");
        return (null, new UndecodedAudio(track.SampleEntry, config, track.SampleRate, track.Channels, track.Timescale, priming,
            track.Samples.Select(s => new UndecodedAudioPacket(s.Data, s.DecodeTime - priming, s.Duration)).ToList()));
    }

    /// <summary>Whether a decoder takes an OpusHead's channel layout. A head that is missing or broken is an error of the file, which the decoding reports.</summary>
    private static bool OpusDecodes(byte[]? head) => head == null || head.Length < 19 || OpusLayout.Of(head) != null;

    /// <summary>The 34 bytes of STREAMINFO among FLAC metadata blocks from <paramref name="at"/> on (behind "fLaC" in Matroska, behind version and flags in MP4), or null.</summary>
    private static byte[]? FlacStreamInfo(byte[]? blocks, int at)
    {
        while (blocks != null && at + 4 <= blocks.Length)
        {
            int size = blocks[at + 1] << 16 | blocks[at + 2] << 8 | blocks[at + 3];
            if ((blocks[at] & 0x7F) == 0 && size >= 34 && at + 38 <= blocks.Length) return blocks.AsSpan(at + 4, 34).ToArray();
            at += 4 + size;
        }
        return null;
    }
}

/// <summary>
/// One warmed decoder, kept for its kernels. ILGPU's kernel caches hold kernels WEAKLY: once a load's decoder is disposed, a collection drops its kernels and the next load builds
/// them again (measured on CUDA: 4.5 - 8 s a load after a 24 s warm-up; minutes in a browser). While this one lives, each load's own decoder (a fresh stream state) finds
/// every kernel in the cache. Held as the BUILD, not the finished decoder: a load that comes while a warm-up is still building joins it (Lore, 2026-12-16: a WebM load during a
/// warm-up built the Opus kernels a second time, 84 s in Chrome on an RTX 2060).
/// </summary>
internal sealed class HeldDecoder<T> : IDisposable where T : class, IDisposable
{
    /// <summary>The build, running or finished; null before the first <see cref="EnsureAsync"/>.</summary>
    public Task<T>? Build { get; private set; }

    /// <summary>Builds started.</summary>
    public int Builds { get; private set; }

    /// <summary>The running or finished build, or a new one when there is none or the last one failed.</summary>
    public Task<T> EnsureAsync(Func<T> create, Func<T, Task> warmUp)
    {
        if (Build == null || Build.IsFaulted || Build.IsCanceled)
        {
            Builds++;
            Build = BuildAsync(create, warmUp);
        }
        return Build;
    }

    private static async Task<T> BuildAsync(Func<T> create, Func<T, Task> warmUp)
    {
        var decoder = create();
        try { await warmUp(decoder); }
        catch { decoder.Dispose(); throw; }
        return decoder;
    }

    /// <summary>Disposes the decoder: a finished one before this returns, one whose build is running when that ends (a failed build disposed its own).</summary>
    public void Dispose()
    {
        _ = ReleaseAsync(Build);
        Build = null;
    }

    private static async Task ReleaseAsync(Task<T>? held)
    {
        if (held == null) return;
        T decoder;
        try { decoder = await held; }
        catch { return; }
        decoder.Dispose();
    }
}

/// <summary>What an OpusHead (RFC 7845 section 5.1) says of the streams: their number, the stereo ones among them, for each channel the decoded one it is or the matrix that makes it of them all, and the
/// first samples to leave out.</summary>
internal sealed record OpusLayout(int Channels, int Streams, int Coupled, byte[] Mapping, short[]? Matrix, int PreSkip, int GainQ8)
{
    /// <summary>
    /// The layout with the channels in the order of the output, or null for one that no decoder takes: family 0 is one stream of one or two channels, 1 has the channels in Vorbis's
    /// order, 2 (ambisonics) and 255 (no meaning) have a mapping too, 3 (ambisonics, RFC 8486) a matrix.
    /// </summary>
    public static OpusLayout? Of(byte[] head)
    {
        int channels = head[9], family = head[18], preSkip = head[10] | head[11] << 8, gain = (short)(head[16] | head[17] << 8);
        if (family == 0) return channels is 1 or 2 ? new OpusLayout(channels, 1, channels - 1, [0, 1], null, preSkip, gain) : null;
        if (family == 3)
        {
            if (channels == 0 || head.Length < 21 || !OpusMultistreamDecoderGpu.IsLayout(0, head[19], head[20], default)) return null;
            int factors = channels * (head[19] + head[20]);
            if (head.Length < 21 + 2 * factors) return null;
            return new OpusLayout(channels, head[19], head[20], [], Enumerable.Range(0, factors).Select(k => (short)(head[21 + 2 * k] | head[22 + 2 * k] << 8)).ToArray(), preSkip, gain);
        }
        if (family is not (1 or 2 or 255) || channels == 0 || family == 1 && channels > 8 || head.Length < 21 + channels) return null;
        var mapping = head.AsSpan(21, channels).ToArray();
        if (!OpusMultistreamDecoderGpu.IsLayout(channels, head[19], head[20], mapping)) return null;
        if (family == 1) mapping = Enumerable.Range(0, channels).Select(c => mapping[SoundLoaderGpu.VorbisOrder(channels) >> (c << 2) & 15]).ToArray();
        return new OpusLayout(channels, head[19], head[20], mapping, null, preSkip, gain);
    }

    /// <summary>A decoder of it to 48000 samples a second.</summary>
    public OpusMultistreamDecoderGpu Decoder(Accelerator accelerator) => Matrix == null
        ? new OpusMultistreamDecoderGpu(accelerator, 48000, Channels, Streams, Coupled, Mapping)
        : OpusMultistreamDecoderGpu.CreateProjection(accelerator, 48000, Channels, Streams, Coupled, Matrix);
}

/// <summary>Decodes sound tracks and holds the kernels of the codecs it has met.</summary>
internal sealed class SoundLoaderGpu : IDisposable
{
    /// <summary>PCM samples converted, and Vorbis samples gathered, between read backs.</summary>
    private const int Chunk = 1 << 20;

    private readonly Accelerator _acc;
    private readonly HeldDecoder<OpusMultistreamDecoderGpu> _opus = new();
    private readonly HeldDecoder<VorbisAudioDecoderGpu> _vorbis = new();
    private readonly HeldDecoder<Mp3DecoderGpu> _mp3 = new();
    private readonly HeldDecoder<FlacDecoderGpu> _flac = new();
    private Action<Index1D, ArrayView<byte>, ArrayView<float>, PcmSampleFormat>? _pcmToFloat;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, int, int, int>? _gather;
    private readonly AdpcmDecoderGpu _adpcm;
    private readonly TelephoneDecoderGpu _telephone;

    public SoundLoaderGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        _adpcm = new AdpcmDecoderGpu(accelerator);
        _telephone = new TelephoneDecoderGpu(accelerator);
    }

    /// <summary>The loader's: how much sound a load may give.</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>One more part of a sound, while all together are within the limit.</summary>
    private void Keep(List<float[]> parts, float[] more)
    {
        parts.Add(more);
        Limits.CheckOutput("the file's sound", 4 * parts.Sum(p => (long)p.Length), DecodeLimits.OneFloatArray);
    }

    /// <summary>Decoders started to build to hold their kernels.</summary>
    public int HeldBuilds => _opus.Builds + _vorbis.Builds + _mp3.Builds + _flac.Builds;

    public Task HoldOpusAsync() => _opus.EnsureAsync(() => new OpusMultistreamDecoderGpu(_acc, 48000, 2, 1, 1, [0, 1]), d => d.WarmUpAsync());

    /// <summary>Builds what <paramref name="track"/> needs, or joins the build that runs.</summary>
    public Task HoldAsync(SoundTrack? track) => track?.Codec switch
    {
        SoundCodec.Opus => HoldOpusAsync(),
        SoundCodec.Vorbis => HoldVorbisAsync(track),
        SoundCodec.Mp3 => _mp3.EnsureAsync(() => new Mp3DecoderGpu(_acc), d => d.WarmUpAsync()),
        SoundCodec.Flac => _flac.EnsureAsync(() => new FlacDecoderGpu(_acc), d => d.WarmUpAsync()),
        SoundCodec.Pcm => EnsurePcmAsync(),
        SoundCodec.Adpcm => _adpcm.EnsureAsync(track.Adpcm!.Kind),
        SoundCodec.Telephone => _telephone.EnsureAsync(track.Telephone!.Kind),
        _ => Task.CompletedTask,
    };

    private async Task HoldVorbisAsync(SoundTrack track)
    {
        await _vorbis.EnsureAsync(() => { var (ident, setup) = VorbisHeaders(track.Config); return new VorbisAudioDecoderGpu(_acc, ident, setup); }, d => d.WarmUpAsync());
        _gather ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, int, int, int>(GatherKernel));
    }

    private async Task EnsurePcmAsync()
        => _pcmToFloat ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<float>, PcmSampleFormat>(PcmToFloatKernel));

    /// <summary>The samples <paramref name="track"/> plays, and how long its kernels and its decoding took (milliseconds).</summary>
    public async Task<(LoadedAudio Sound, double KernelsMs, double DecodeMs)> DecodeAsync(SoundTrack track)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await HoldAsync(track);
        double kernels = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        var sound = track.Codec switch
        {
            SoundCodec.Opus => await OpusAsync(track),
            SoundCodec.Vorbis => await VorbisAsync(track),
            SoundCodec.Mp3 => await Mp3Async(track),
            SoundCodec.Flac => await FlacAsync(track),
            SoundCodec.Adpcm => new LoadedAudio(track.SampleRate, track.Channels,
                Cut(await _adpcm.DecodeAsync(Concat(track.Packets), track.Adpcm!, track.Channels), track.Channels, track.Start, track.End, track.Length)),
            SoundCodec.Telephone => new LoadedAudio(track.SampleRate, track.Channels,
                Cut(await _telephone.DecodeAsync(Concat(track.Packets), track.Telephone!, track.Channels), track.Channels, track.Start, track.End, track.Length)),
            _ => await PcmAsync(track),
        };
        return (sound, kernels, sw.Elapsed.TotalMilliseconds);
    }

    private async Task<LoadedAudio> OpusAsync(SoundTrack track)
    {
        var head = track.Config;
        if (head == null || head.Length < 19 || System.Text.Encoding.ASCII.GetString(head, 0, 8) != "OpusHead") throw new InvalidDataException("Opus track without an OpusHead.");
        var layout = OpusLayout.Of(head)!;
        int channels = layout.Channels;
        using var dec = layout.Decoder(_acc);
        if (layout.GainQ8 != 0) dec.Scale *= MathF.Pow(10, layout.GainQ8 / 5120f);   // 1/256 dB
        await dec.WarmUpAsync();
        // all packets at once, and the samples of many before they are read back: a packet of CELT alone needs nothing from the accelerator
        var data = Concat(track.Packets);
        using var stream = _acc.Allocate1D<byte>(Math.Max(1, data.Length));
        DeviceTransfer.Upload(stream.View, data);
        using var held = _acc.Allocate1D<float>(Math.Max(Chunk, dec.MaxSamplesPerPacket));
        var parts = new List<float[]>();
        var pacer = new LaunchPacer(_acc, 2, 8);   // a packet of a stream is about five launches
        var after = new long[track.Packets.Count + 1];
        int count = 0, at = 0, k = 0;
        try
        {
            foreach (var p in track.Packets)
            {
                after[k + 1] = after[k];
                k++;
                if (p.Length == 0) continue;
                if (count + dec.MaxSamplesPerPacket > held.Length)
                {
                    Keep(parts, await held.View.SubView(0, count).CopyToHostAsync());
                    count = 0;
                }
                int samples = await dec.DecodePacketAsync(data, at, p.Length, stream.View, held.View, count);
                after[k] += samples;
                count += channels * samples;
                at += p.Length;
                for (int s = 0; s < layout.Streams; s++) await pacer.LaunchedAsync();
            }
        }
        catch
        {
            await _acc.SynchronizeAsync();   // a broken packet: the launches before it still use the buffers that go now
            throw;
        }
        if (count > 0) Keep(parts, await held.View.SubView(0, count).CopyToHostAsync());
        return new LoadedAudio(48000, channels, Cut(parts, channels, layout.PreSkip, track.End + track.Edges(after).End, track.Length));
    }

    /// <summary>The identification and the setup header of the three that a track holds: packets less one, the sizes of all but the last in bytes of up to 255, the packets.</summary>
    private static (VorbisIdentificationHeader Ident, VorbisSetupHeader Setup) VorbisHeaders(byte[]? config)
    {
        var sizes = new int[2];
        int at = 1;
        bool whole = config is { Length: > 3 } && config[0] == 2;
        for (int k = 0; k < 2 && whole; k++)
        {
            int b = 255;
            while (b == 255 && at < config!.Length) sizes[k] += b = config[at++];
            whole = b != 255;
        }
        if (!whole || (long)at + sizes[0] + sizes[1] > config!.Length) throw new InvalidDataException("Vorbis track without its three headers.");
        var ident = VorbisIdentificationHeaderParser.Parse(config.AsSpan(at, sizes[0]));
        return (ident, VorbisSetupHeaderParser.Parse(config.AsSpan(at + sizes[0] + sizes[1]), ident.AudioChannels));
    }

    /// <summary>
    /// Which of Vorbis's channels each channel of the output is, four bits each from the lowest on: Vorbis (Vorbis I specification, 4.3.9) has left, centre, right, the sides or
    /// the back, and the low frequencies last; a WAVE file left, right, centre, low frequencies, the back, the sides.
    /// </summary>
    internal static int VorbisOrder(int channels) => channels switch
    {
        3 => 0x120,
        5 => 0x43120,
        6 => 0x435120,
        7 => 0x4356120,
        8 => 0x43657120,
        _ => 0x76543210,
    };

    private async Task<LoadedAudio> VorbisAsync(SoundTrack track)
    {
        var (ident, setup) = VorbisHeaders(track.Config);
        int channels = ident.AudioChannels;
        if (channels > 8) throw new NotSupportedException($"Vorbis with {channels} channels: up to 8 load.");
        using var dec = new VorbisAudioDecoderGpu(_acc, ident, setup);
        await dec.WarmUpAsync();
        using var packet = new StageBuffer<byte>(_acc);
        using var pcm = _acc.Allocate1D<float>(dec.MaxSamplesPerPacket);
        using var held = _acc.Allocate1D<float>(Math.Max(Chunk, dec.MaxSamplesPerPacket));
        var parts = new List<float[]>();
        var after = new long[track.Packets.Count + 1];
        int count = 0, k = 0;
        foreach (var p in track.Packets)
        {
            after[k + 1] = after[k];
            k++;
            if (p.Length == 0) continue;
            packet.Ensure(p.Length);
            DeviceTransfer.Upload(packet.View, p);
            int samples = channels * await dec.DecodePacketAsync(packet.View, p.Length, pcm.View);
            after[k] += samples / channels;
            if (samples == 0) continue;
            if (count + samples > held.Length)
            {
                Keep(parts, await held.View.SubView(0, count).CopyToHostAsync());
                count = 0;
            }
            _gather!(samples, pcm.View, held.View, channels, VorbisOrder(channels), count);
            count += samples;
        }
        if (count > 0) Keep(parts, await held.View.SubView(0, count).CopyToHostAsync());
        var (before, behind) = track.Edges(after);
        return new LoadedAudio(ident.SampleRateHz, channels, Cut(parts, channels, before + Math.Max(0, track.Start - ident.BlockSize0 / 2), track.End + behind, track.Length));
    }

    /// <summary>One thread a sample: a packet's samples behind those that <paramref name="gathered"/> has, each channel where <paramref name="order"/> wants it.</summary>
    private static void GatherKernel(Index1D i, ArrayView<float> pcm, ArrayView<float> gathered, int channels, int order, int first)
    {
        int n = i, frame = n / channels, channel = n - frame * channels;
        gathered[first + n] = pcm[frame * channels + (order >> (channel << 2) & 15)];
    }

    private async Task<LoadedAudio> Mp3Async(SoundTrack track)
    {
        var dec = await _mp3.EnsureAsync(() => new Mp3DecoderGpu(_acc), d => d.WarmUpAsync());
        dec.Limits = Limits;
        var r = await dec.DecodeAsync(Concat(track.Packets));
        // a track that still has the encoder's Info frame: the decoder has cut what that says
        bool cut = r.StartTrim > 0;
        return new LoadedAudio(r.SampleRateHz, r.Channels, Cut([r.Interleaved], r.Channels, cut ? 0 : track.Start, cut ? 0 : track.End, cut ? -1 : track.Length));
    }

    private async Task<LoadedAudio> FlacAsync(SoundTrack track)
    {
        bool file = track.Packets is [{ Length: > 4 } one] && one.AsSpan(0, 4).SequenceEqual("fLaC"u8);   // a FLAC file has its own headers
        if (track.Config == null && !file) throw new InvalidDataException("FLAC track without a STREAMINFO.");
        var dec = await _flac.EnsureAsync(() => new FlacDecoderGpu(_acc), d => d.WarmUpAsync());
        dec.Limits = Limits;
        var r = track.Config == null ? await dec.DecodeInterleavedAsync(track.Packets[0]) : await dec.DecodeTrackAsync(track.Config, track.Packets);
        return new LoadedAudio(r.SampleRateHz, r.Channels, Cut([r.InterleavedFloat!], r.Channels, track.Start, track.End, track.Length));
    }

    private async Task<LoadedAudio> PcmAsync(SoundTrack track)
    {
        int bytes = track.Pcm.Bytes;
        var data = Concat(track.Packets);
        int count = data.Length / (bytes * track.Channels) * track.Channels;
        using var raw = _acc.Allocate1D<byte>(Math.Max(1, (long)Math.Min(Chunk, count) * bytes));
        using var samples = _acc.Allocate1D<float>(Math.Max(1, Math.Min(Chunk, count)));
        var parts = new List<float[]>();
        for (int first = 0; first < count; first += Chunk)
        {
            int n = Math.Min(Chunk, count - first);
            DeviceTransfer.Upload(raw.View, data.AsSpan(first * bytes, n * bytes));
            _pcmToFloat!(n, raw.View, samples.View, track.Pcm);
            Keep(parts, await samples.View.SubView(0, n).CopyToHostAsync());
        }
        return new LoadedAudio(track.SampleRate, track.Channels, Cut(parts, track.Channels, track.Start, track.End, track.Length));
    }

    /// <summary>
    /// One thread a sample: an integer over 2^(bits - 1), a 32-bit float as it is, a 64-bit one rounded to the nearest (ties to even; below 2^-126, which nobody hears, 0), a byte of
    /// G.711 as the 16 bits it stands for. In 32-bit integers, which every backend has.
    /// </summary>
    private static void PcmToFloatKernel(Index1D i, ArrayView<byte> pcm, ArrayView<float> samples, PcmSampleFormat format)
    {
        // the sample's bytes from the most significant on, at the top of 64 bits
        int at = i * format.Bytes;
        uint high = 0, low = 0;
        for (int b = 0; b < format.Bytes; b++)
        {
            uint v = pcm[at + (format.BigEndian != 0 ? b : format.Bytes - 1 - b)];
            if (b < 4) high |= v << (24 - (b << 3));
            else low |= v << (56 - (b << 3));
        }
        if (format.Law != 0)
        {
            samples[i] = (format.Law == 1 ? ALaw((int)(high >> 24)) : MuLaw((int)(high >> 24))) * (1f / 32768f);
            return;
        }
        if (format.IsFloat == 0)
        {
            if (format.Bytes == 8) samples[i] = Int64ToFloat(high, low);
            else samples[i] = (int)(format.Bytes == 1 && format.SignedByte == 0 ? high ^ 0x80000000u : high) * (1f / 2147483648f);
            return;
        }
        uint bits = high;
        if (format.Bytes == 8)
        {
            int exponent = (int)(high >> 20 & 0x7FF) - 896;   // 1023 - 127
            uint mantissa = (high & 0xFFFFF) << 3 | low >> 29, rest = low & 0x1FFFFFFF;
            uint size = 0x7F800000;                           // past the largest float
            if (exponent <= 0) size = 0;
            else if (exponent < 255) size = ((uint)exponent << 23 | mantissa) + (rest > 0x10000000 || rest == 0x10000000 && (mantissa & 1) != 0 ? 1u : 0u);
            bits = high & 0x80000000u | size;
        }
        float value = Interop.IntAsFloat(bits);
        samples[i] = format.Exponent == 0 ? value : value * Interop.IntAsFloat((uint)(127 - format.Exponent) << 23);
    }

    /// <summary>ITU-T G.711, A-law to 16 bits.</summary>
    private static int ALaw(int code)
    {
        code ^= 0x55;
        int segment = code >> 4 & 7, value = (code & 15) << 4;
        value = segment == 0 ? value + 8 : (value + 0x108) << (segment - 1);
        return (code & 0x80) != 0 ? value : -value;
    }

    /// <summary>ITU-T G.711, mu-law to 16 bits.</summary>
    private static int MuLaw(int code)
    {
        code ^= 0xFF;
        int value = (((code & 15) << 3) + 0x84 << (code >> 4 & 7)) - 0x84;
        return (code & 0x80) != 0 ? -value : value;
    }

    /// <summary>A signed 64-bit integer over 2^63, rounded once.</summary>
    private static float Int64ToFloat(uint high, uint low)
    {
        bool negative = (high & 0x80000000u) != 0;
        if (negative)
        {
            low = ~low + 1;
            high = ~high + (low == 0 ? 1u : 0u);
        }
        if ((high | low) == 0) return 0;
        // the most significant 1 to the top of 64 bits
        int shift = 0;
        if (high == 0) { high = low; low = 0; shift = 32; }
        for (int step = 16; step > 0; step >>= 1)
        {
            if (high >> (32 - step) == 0)
            {
                high = high << step | low >> (32 - step);
                low <<= step;
                shift += step;
            }
        }
        // 24 bits stay: what is below the lowest of these 31 counts only for a tie
        int top = (int)(high >> 1 | high & 1 | (low != 0 ? 1u : 0u));
        float value = top * Interop.IntAsFloat((uint)(127 - 30 - shift) << 23);
        return negative ? -value : value;
    }

    private static byte[] Concat(IReadOnlyList<byte[]> packets)
    {
        if (packets.Count == 1) return packets[0];
        var all = new byte[checked((int)packets.Sum(p => (long)p.Length))];
        int at = 0;
        foreach (var p in packets) { p.CopyTo(all, at); at += p.Length; }
        return all;
    }

    /// <summary><paramref name="parts"/> in a row without the first <paramref name="start"/> and the last <paramref name="end"/> samples of each channel, at most <paramref name="length"/> (-1: all).</summary>
    internal static float[] Cut(IReadOnlyList<float[]> parts, int channels, long start, long end, long length)
    {
        long total = parts.Sum(p => (long)p.Length) / channels;
        start = Math.Min(start, total);
        long keep = Math.Max(0, total - start - end);
        if (length >= 0) keep = Math.Min(keep, length);
        if (parts.Count == 1 && start == 0 && keep * channels == parts[0].Length) return parts[0];
        var all = new float[checked((int)(keep * channels))];
        long from = start * channels, at = 0;
        foreach (var p in parts)
        {
            long a = Math.Max(from, at), b = Math.Min(from + all.Length, at + p.Length);
            if (a < b) Array.Copy(p, a - at, all, a - from, b - a);
            at += p.Length;
        }
        return all;
    }

    public void Dispose()
    {
        _opus.Dispose();
        _vorbis.Dispose();
        _mp3.Dispose();
        _flac.Dispose();
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Sound files to interleaved float samples, for what VideoLoaderGpu does with a video's sound: Ogg (Opus, Vorbis, FLAC, also chained), MP3, FLAC, WAV, Wave64, AIFF, AU, CAF, and the first sound
// track of a WebM / Matroska or MP4 (M4A) file. The reading of the files is in OggSoundReader, PcmFileReader, CafReader, AdtsReader and SoundTrack, the decoding in SoundLoaderGpu.

using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.Codecs.Container;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Audio;

/// <summary>A sound file's sound.</summary>
/// <param name="Audio">The samples; null if the codec does not decode here.</param>
public sealed record LoadedAudioFile(LoadedAudio? Audio)
{
    /// <summary>The track of a WebM, Matroska, MP4, CAF or ADTS file whose codec does not decode here (AAC: SpawnDev.MultiMedia's decoder takes it), with what a decoder needs.</summary>
    public UndecodedAudio? UndecodedAudio { get; init; }

    /// <summary>The file ends before the sound does (a stopped download or recording): these are the packets that are whole. WebM, Matroska and MP4 say it.</summary>
    public bool IsCutOff { get; init; }
}

/// <summary>
/// Loads sound files: Ogg (.opus, .ogg, .oga) with Opus, Vorbis or FLAC, MP3, FLAC, WAV (8 to 64 bits, floating point, A-law, mu-law, ADPCM, G.722, G.726, GSM, MP3), Wave64, AIFF, AU, CAF, and the sound of WebM,
/// Matroska and MP4 files. As many samples as the file says play, without a codec's padding, with the channels in the order of a WAVE file. Keep one per accelerator: it holds the kernels that it built.
/// </summary>
public sealed class AudioLoaderGpu : IDisposable
{
    private readonly SoundLoaderGpu _sounds;

    /// <summary>How much sound a load may give (<see cref="DecodeLimits.MaxOutputBytes"/>, 4 bytes a sample; 8 GB by default). More is refused with a <see cref="DecodeLimitException"/>.</summary>
    public DecodeLimits Limits { get => _sounds.Limits; set => _sounds.Limits = value; }

    /// <summary>Compiles nothing: the first load of a codec builds its kernels, or <see cref="WarmUpAsync"/>.</summary>
    public AudioLoaderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _sounds = new SoundLoaderGpu(accelerator);
    }

    /// <summary>Builds the kernels that loading <paramref name="file"/> needs, without decoding it. In a browser the first build of a codec can take long.</summary>
    public Task WarmUpAsync(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        return _sounds.HoldAsync(Open(file, out _).Tracks.FirstOrDefault());
    }

    /// <summary>
    /// Decodes <paramref name="file"/>. Throws a NotSupportedException for a codec or container that does not load, and for a chained Ogg file whose links differ in their rate or number of
    /// channels: there is one of each for the result.
    /// </summary>
    public async Task<LoadedAudioFile> LoadAsync(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var (tracks, undecoded) = Open(file, out bool cutOff);
        if (undecoded != null) return new LoadedAudioFile((LoadedAudio?)null) { UndecodedAudio = undecoded, IsCutOff = cutOff };
        var sounds = new List<LoadedAudio>();
        foreach (var track in tracks)
        {
            var sound = (await _sounds.DecodeAsync(track)).Sound;
            if (sounds.Count > 0 && (sound.SampleRate != sounds[0].SampleRate || sound.Channels != sounds[0].Channels))
                throw new NotSupportedException($"A chained Ogg file whose links differ: {sounds[0].Channels} channels at {sounds[0].SampleRate} Hz, then {sound.Channels} at {sound.SampleRate}.");
            sounds.Add(sound);
        }
        if (sounds.Count == 1) return new LoadedAudioFile(sounds[0]) { IsCutOff = cutOff };
        return new LoadedAudioFile(sounds[0] with { Samples = SoundLoaderGpu.Cut(sounds.Select(s => s.Samples).ToList(), sounds[0].Channels, 0, 0, -1) });
    }

    private (IReadOnlyList<SoundTrack> Tracks, UndecodedAudio? Undecoded) Open(byte[] file, out bool cutOff)
    {
        cutOff = false;
        if (VideoLoaderGpu.IsMatroska(file))
        {
            var mkv = new MatroskaContainer(new MemoryStream(file, writable: false)) { Limits = Limits };
            var track = mkv.Tracks.FirstOrDefault(t => t.IsAudio) ?? throw new InvalidDataException("No sound track.");
            var packets = mkv.Frames.Where(f => f.TrackNumber == track.TrackNumber).ToList();
            cutOff = mkv.IsCutOff;
            if (cutOff && packets.Count == 0) throw new InvalidDataException("The file ends before the sound's first whole packet.");
            return One(SoundTrack.FromMatroska(track, packets, mkv.SegmentInfo.TimestampScaleNs));
        }
        if (file.AsSpan(Math.Min(4, file.Length)).StartsWith("ftyp"u8))
        {
            var track = Mp4Demuxer.Read(file).FirstOrDefault(t => t.Handler == "soun") ?? throw new InvalidDataException("No sound track.");
            cutOff = track.IsCutOff;
            if (cutOff && track.Samples.Count == 0) throw new InvalidDataException("The file ends before the sound's first whole packet.");
            return One(SoundTrack.FromMp4(track));
        }
        if (PcmFileReader.Read(file) is { } pcm) return ([pcm], null);
        if (CafReader.Read(file) is { } caf) return One(caf);
        if (file.AsSpan().StartsWith("OggS"u8)) return (OggSoundReader.Read(file), null);

        int start = BehindId3(file);
        if (file.AsSpan(start).StartsWith("fLaC"u8)) return ([new SoundTrack(SoundCodec.Flac, null, [start == 0 ? file : file[start..]], 0, 0)], null);
        // the first header of MPEG audio: 11 bits of 1; the layer (3, 2, 1) as 1, 2, 3. 0 is ADTS.
        bool mpeg = file.Length > start + 1 && file[start] == 0xFF && (file[start + 1] & 0xE0) == 0xE0;
        if (AdtsReader.IsFrame(file, start)) return ([], AdtsReader.Read(file, start));
        if (!mpeg && file.AsSpan().IndexOf("OggS"u8) >= 0) return (OggSoundReader.Read(file), null);   // other data in front
        if (PcmFileReader.IsGsm(file)) return ([new SoundTrack(SoundCodec.Telephone, null, [file], 8000, 1) { Telephone = new(TelephoneKind.Gsm) }], null);
        // ID3v1, junk between frames and so on are the decoder's to find
        return ([new SoundTrack(SoundCodec.Mp3, null, [file], 0, 0)], null);
    }

    private static (IReadOnlyList<SoundTrack>, UndecodedAudio?) One((SoundTrack? Sound, UndecodedAudio? Undecoded) track)
    {
        var tracks = new List<SoundTrack>();
        if (track.Sound != null) tracks.Add(track.Sound);
        return (tracks, track.Undecoded);
    }

    /// <summary>Where the file goes on behind the ID3v2 tags in front.</summary>
    private static int BehindId3(byte[] file)
    {
        long at = 0;
        while (at + 10 <= file.Length && file.AsSpan((int)at).StartsWith("ID3"u8))
        {
            var h = file.AsSpan((int)at, 10);
            at += 10 + (h[6] << 21 | h[7] << 14 | h[8] << 7 | h[9]) + ((h[5] & 0x10) != 0 ? 10 : 0);   // sizes have 7 bits a byte; a footer is as long as the header
        }
        return (int)Math.Min(at, file.Length);
    }

    /// <summary>Releases the decoders that keep the kernels built.</summary>
    public void Dispose() => _sounds.Dispose();
}

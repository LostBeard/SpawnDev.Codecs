// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Audio;

/// <summary>
/// An audio codec: of an <see cref="IAudioDecoder"/>, or of the sound that <see cref="SpawnDev.Codecs.Video.VideoFileEncoderGpu"/> writes.
/// </summary>
public enum AudioCodec
{
    /// <summary>Opus (RFC 6716).</summary>
    Opus,

    /// <summary>FLAC (lossless).</summary>
    Flac,

    /// <summary>Vorbis.</summary>
    Vorbis,

    /// <summary>MP3 (MPEG audio layer III; the loaders also play layers II and I, MP2 and MP1).</summary>
    Mp3
}

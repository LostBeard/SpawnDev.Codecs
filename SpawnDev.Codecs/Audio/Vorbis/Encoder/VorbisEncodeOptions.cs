// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Audio.Vorbis;

/// <summary>
/// The settings of the Vorbis encoder: those of libvorbis (vorbis_encode_init_vbr, vorbis_encode_init and vorbis_encode_ctl), with its defaults. Without a bitrate the quality decides
/// (<see cref="Quality"/>); with one of the three bitrates the encoder holds it, unless <see cref="ManageBitrate"/> is off.
/// </summary>
public sealed record VorbisEncodeOptions
{
    /// <summary>The quality, -0.1 to 1.0: for 44.1 kHz stereo about 45 kb/s at -0.1, 112 at 0.3 (the default), 160 at 0.5, 500 at 1.0. Not used if there is a bitrate.</summary>
    public float Quality { get; init; } = 0.3f;

    /// <summary>The average bitrate of all channels together, in bits per second.</summary>
    public int? Bitrate { get; init; }

    /// <summary>The highest bitrate, held over the reservoir (<see cref="ReservoirBits"/>).</summary>
    public int? MaxBitrate { get; init; }

    /// <summary>The lowest bitrate: packets are filled with zeros to it.</summary>
    public int? MinBitrate { get; init; }

    /// <summary>Whether the bitrates are held (the default), which takes several times the work and costs quality, or only choose the quality that gives about that rate
    /// (libvorbis's OV_ECTL_RATEMANAGE2_SET with no argument).</summary>
    public bool ManageBitrate { get; init; } = true;

    /// <summary>The size of the bit reservoir (bitrate_limit_reservoir_bits); by default two seconds of the average bitrate.</summary>
    public int? ReservoirBits { get; init; }

    /// <summary>How full the encoder tries to keep the reservoir, 0 to 1 (bitrate_limit_reservoir_bias): near 0 it saves bits for transients, near 1 it follows the average closely.</summary>
    public double ReservoirBias { get; init; } = .1;

    /// <summary>How many seconds the encoder takes at least to go from one end of its quality range to the other (bitrate_average_damping).</summary>
    public double AverageDamping { get; init; } = 1.5;

    /// <summary>The lowpass in kHz, 2 to 99 (OV_ECTL_LOWPASS_SET), or null for that of the quality.</summary>
    public double? LowpassKHz { get; init; }

    /// <summary>Less noise in short blocks with an attack, 0 to -15 dB (OV_ECTL_IBLOCK_SET): more bits against pre-echo.</summary>
    public double ImpulseNoiseTune { get; init; }

    /// <summary>Stereo and 5.1 are coded in pairs of channels (OV_ECTL_COUPLING_SET). Off, every channel is coded for itself, which takes more bits.</summary>
    public bool Coupling { get; init; } = true;

    /// <summary>The comments of the file, as "NAME=value".</summary>
    public IReadOnlyList<string>? Comments { get; init; }

    /// <summary>The vendor string of the comment header, or null for this library's.</summary>
    public string? Vendor { get; init; }

    /// <summary>The serial number of the Ogg stream (<see cref="OggVorbisEncoder"/>).</summary>
    public uint Serial { get; init; }

    /// <summary>The sound in an Ogg page in microseconds (FFmpeg's -page_duration, one second); 0: as much as fits.</summary>
    public long PageDurationUs { get; init; } = 1_000_000;
}

// Floor type 0 of Vorbis (Vorbis I sec 6): the spectral envelope as line spectral frequencies on the Bark scale. Xiph's encoders
// wrote it until 2001 (up to 1.0 beta 4); a decoder has to play it still.

namespace SpawnDev.Codecs.Audio.Vorbis;

/// <summary>A floor of a Vorbis stream: a <see cref="VorbisFloor1Config"/> or a <see cref="VorbisFloor0Config"/>.</summary>
public abstract record VorbisFloorConfig;

/// <summary>Parsed configuration of a Vorbis floor type 0.</summary>
public sealed record VorbisFloor0Config : VorbisFloorConfig
{
    /// <summary>Number of line spectral frequencies (1 to 255).</summary>
    public required int Order { get; init; }

    /// <summary>The sample rate the Bark scale is made for.</summary>
    public required int Rate { get; init; }

    /// <summary>Number of steps of the Bark scale.</summary>
    public required int BarkMapSize { get; init; }

    /// <summary>Bits of the amplitude in a packet (0 to 63).</summary>
    public required int AmplitudeBits { get; init; }

    /// <summary>Range of the amplitude in decibels (0 to 255).</summary>
    public required int AmplitudeDecibels { get; init; }

    /// <summary>The codebooks (1 to 16) a packet chooses from for the frequencies.</summary>
    public required int[] Books { get; init; }

    /// <summary>
    /// Twice the cosine of the place on the Bark scale, 0 to pi, of each bin of a spectrum of <paramref name="bins"/> values.
    /// The mixture of float and double is libvorbis's, so that a bin at the edge of two steps falls on the same side.
    /// </summary>
    public float[] Places(int bins)
    {
        float half = Rate / 2f, step = (float)(Math.PI / BarkMapSize);
        float scale = (float)(BarkMapSize / Bark(half));
        var places = new float[bins];
        for (int i = 0; i < bins; i++)
        {
            int place = Math.Min(BarkMapSize - 1, (int)Math.Floor(Bark((float)((float)(half / bins) * i)) * scale));
            places[i] = (float)(2.0 * Math.Cos((float)(step * place)));
        }
        return places;
    }

    private static double Bark(float hertz)
        => 13.1f * Math.Atan((float)(0.00074f * hertz)) + 2.24f * Math.Atan((float)((float)(hertz * hertz) * 1.85e-8f)) + (float)(1e-4f * hertz);
}

/// <summary>Parses Vorbis floor 0 configuration from the setup header bitstream.</summary>
internal static class VorbisFloor0ConfigParser
{
    internal static VorbisFloor0Config Parse(ref VorbisBitReader reader, VorbisCodebook[] codebooks)
    {
        int order = (int)reader.ReadBits(8), rate = (int)reader.ReadBits(16), map = (int)reader.ReadBits(16);
        int bits = (int)reader.ReadBits(6), decibels = (int)reader.ReadBits(8);
        var books = new int[(int)reader.ReadBits(4) + 1];
        for (int i = 0; i < books.Length; i++) books[i] = (int)reader.ReadBits(8);
        if (order < 1 || rate < 1 || map < 1)
            throw new InvalidDataException($"Vorbis floor 0 of order {order}, rate {rate} and map size {map}: none of them may be 0.");
        foreach (int book in books)
            if (book >= codebooks.Length || codebooks[book].LookupType == 0 || codebooks[book].Dimensions < 1)
                throw new InvalidDataException($"Vorbis floor 0 uses codebook {book}, which does not exist or has no values.");
        return new VorbisFloor0Config
        {
            Order = order, Rate = rate, BarkMapSize = map, AmplitudeBits = bits, AmplitudeDecibels = decibels, Books = books,
        };
    }
}

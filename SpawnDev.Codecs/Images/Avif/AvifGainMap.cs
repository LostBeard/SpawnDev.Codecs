// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Gain maps (ISO 21496-1) in AVIF files: a derived item of type tmap says that the primary item's picture (its first input) becomes the one for a brighter or darker
// display with the map (its second input). Which items count, and what of their data is refused, follows libavif 1.4 (read.c; BSD 2-Clause, see NOTICE.md).
//
// Nothing here is read before somebody asks for the map: a file whose gain map is damaged still shows its base picture.

using System.Buffers.Binary;
using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>
/// The gain map of an AVIF file: how the base picture becomes the alternate one, for a display that shows brighter (or less bright) than the base is made for.
/// </summary>
/// <remarks>
/// For each colour, in linear light with 1 as the white of an SDR picture:
/// alternate = (base + <paramref name="BaseOffset"/>) * 2^(w * g) - <paramref name="AlternateOffset"/>, where g lies between <paramref name="Minimum"/> and
/// <paramref name="Maximum"/> as the map's value ^ (1 / <paramref name="Gamma"/>) says, and w is how far the display's headroom is from the base's to the alternate's.
/// </remarks>
/// <param name="Width">The map's own size: it is often smaller than the picture.</param>
/// <param name="Height">See <paramref name="Width"/>.</param>
/// <param name="BitDepth">Bits a sample of the map.</param>
/// <param name="Chroma">The map's chroma format; meaningless when <paramref name="Monochrome"/>.</param>
/// <param name="Monochrome">One value for all three colours.</param>
/// <param name="GridColumns">The map is put together of so many coded pictures across.</param>
/// <param name="GridRows">And down.</param>
/// <param name="BaseHeadroom">log2 of the brightest a display must show, over SDR white, for the base picture as it is (0: made for SDR displays).</param>
/// <param name="AlternateHeadroom">The same for the alternate picture, where the map counts in full.</param>
/// <param name="Minimum">The gain, as log2, that the map's 0 means: red, green, blue.</param>
/// <param name="Maximum">The gain, as log2, that the map's largest value means.</param>
/// <param name="Gamma">The curve the map's values were stored with.</param>
/// <param name="BaseOffset">Added to the base's linear light before the gain.</param>
/// <param name="AlternateOffset">Taken from the result.</param>
/// <param name="UsesBasePrimaries">The gain counts in the base picture's primaries; false: in the alternate's.</param>
/// <param name="AlternatePrimaries">H.273's code of the alternate picture's primaries (2: the file does not say).</param>
/// <param name="AlternateTransfer">H.273's code of the alternate picture's transfer curve (16 PQ, 18 HLG, 13 sRGB, 2: the file does not say).</param>
/// <param name="AlternateIccProfile">The alternate picture's colour profile, or null.</param>
public sealed record AvifGainMapInfo(
    int Width, int Height, int BitDepth, ChromaSampling Chroma, bool Monochrome, int GridColumns, int GridRows, double BaseHeadroom, double AlternateHeadroom,
    (double Red, double Green, double Blue) Minimum, (double Red, double Green, double Blue) Maximum, (double Red, double Green, double Blue) Gamma,
    (double Red, double Green, double Blue) BaseOffset, (double Red, double Green, double Blue) AlternateOffset, bool UsesBasePrimaries,
    int AlternatePrimaries, int AlternateTransfer, byte[]? AlternateIccProfile);

/// <summary>The data of a tmap item.</summary>
internal readonly record struct AvifToneMap(double BaseHeadroom, double AlternateHeadroom, double[] Minimum, double[] Maximum, double[] Gamma, double[] BaseOffset, double[] AlternateOffset, bool UsesBasePrimaries)
{
    /// <summary>What changes nothing: for a picture without a gain map that is to have another curve.</summary>
    public static AvifToneMap None { get; } = new(0, 0, new double[3], new double[3], new double[] { 1, 1, 1 }, new double[3], new double[3], true);

    /// <summary>The versions this reader knows: ISO 21496-1's first one. A map that needs a newer reader is as good as none.</summary>
    public static bool IsKnown(ReadOnlySpan<byte> d) => d.Length >= 3 && d[0] == 0 && BinaryPrimitives.ReadUInt16BigEndian(d[1..]) == 0;

    /// <summary>Read the data of a tmap item that <see cref="IsKnown"/>; what cannot be right is an <see cref="ImageDecodeException"/>.</summary>
    public static AvifToneMap Read(ReadOnlySpan<byte> d)
    {
        // version (8 bits), minimum_version, writer_version (16 each), flags, two headrooms, and for one or three colours: minimum, maximum, gamma, two offsets
        const int Head = 6, Headrooms = 16, Channel = 40;
        if (d.Length < Head + Headrooms + Channel) throw AvifFile.Damaged("a gain map without its numbers");
        int writer = BinaryPrimitives.ReadUInt16BigEndian(d[3..]);
        bool each = (d[5] & 0x80) != 0, basePrimaries = (d[5] & 0x40) != 0;
        int channels = each ? 3 : 1, length = Head + Headrooms + channels * Channel;
        if (d.Length < length) throw AvifFile.Damaged("a gain map without its numbers");
        if (writer == 0 && d.Length != length) throw AvifFile.Damaged($"a gain map with {d.Length - length} bytes too many");   // (a newer writer may add some)

        double lowest = Fraction(d, Head, false), highest = Fraction(d, Head + 8, false);
        var numbers = new double[5][];
        for (int k = 0; k < 5; k++)
        {
            numbers[k] = new double[3];
            for (int c = 0; c < 3; c++) numbers[k][c] = Fraction(d, Head + Headrooms + (each ? c : 0) * Channel + 8 * k, k != 2);
        }
        for (int c = 0; c < 3; c++)
        {
            if (numbers[1][c] < numbers[0][c]) throw AvifFile.Damaged("a gain map whose largest gain is below its smallest");
            if (numbers[2][c] == 0) throw AvifFile.Damaged("a gain map with a gamma of 0");
        }
        return new AvifToneMap(lowest, highest, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], basePrimaries);
    }

    private static double Fraction(ReadOnlySpan<byte> d, int at, bool signed)
    {
        uint n = BinaryPrimitives.ReadUInt32BigEndian(d[at..]), divisor = BinaryPrimitives.ReadUInt32BigEndian(d[(at + 4)..]);
        if (divisor == 0) throw AvifFile.Damaged("a gain map with a fraction over 0");
        return (signed ? (int)n : n) / (double)divisor;
    }
}

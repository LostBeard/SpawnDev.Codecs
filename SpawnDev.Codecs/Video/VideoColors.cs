namespace SpawnDev.Codecs.Video;

/// <summary>
/// What the samples of a film mean, in the codes of ITU-T H.273 (ISO/IEC 23091-2): which red, green and blue, by which curve they become light, and by which matrix Y, U and V
/// were made of them.
/// </summary>
/// <param name="Primaries">The colour primaries: 1 BT.709 and sRGB, 6 SMPTE 170M, 9 BT.2020, 12 Display P3; 2: not known.</param>
/// <param name="Transfer">The transfer characteristics: 1, 6, 14, 15 (one curve: BT.709, 601 and 2020), 13 sRGB, 16 PQ, 18 HLG; 2: not known.</param>
/// <param name="Matrix">The matrix coefficients: 1 BT.709, 5 or 6 BT.601, 7 SMPTE 240M, 9 BT.2020.</param>
public readonly record struct VideoColors(int Primaries, int Transfer, int Matrix)
{
    /// <summary>High definition television.</summary>
    public static VideoColors Bt709 => new(1, 1, 1);
    /// <summary>Standard definition television of 60 fields (SMPTE 170M).</summary>
    public static VideoColors Bt601 => new(6, 6, 6);
    /// <summary>Ultra high definition with the usual range of brightness, 10 bits a sample.</summary>
    public static VideoColors Bt2020 => new(9, 14, 9);
    /// <summary>High dynamic range: BT.2020's colours with the PQ curve (HDR10's), of which a value stands for a fixed brightness up to 10000 nits. Needs 10 bits or more.</summary>
    public static VideoColors Bt2020Pq => new(9, 16, 9);
    /// <summary>High dynamic range: BT.2020's colours with the HLG curve of television. Needs 10 bits or more.</summary>
    public static VideoColors Bt2020Hlg => new(9, 18, 9);

    /// <summary>Throws unless these are codes files can have and a matrix frames can be converted with.</summary>
    internal void Check(string name)
    {
        if (Primaries is < 1 or > 255 or 3 || Transfer is < 1 or > 255 or 3) throw new ArgumentOutOfRangeException(name, $"{this}: H.273 has no such primaries or transfer characteristics.");
        if (Matrix is not (1 or 5 or 6 or 7 or 9)) throw new ArgumentOutOfRangeException(name, $"{this}: the frames can be converted with the matrices 1 (BT.709), 5 or 6 (BT.601), 7 (SMPTE 240M) and 9 (BT.2020).");
    }
}

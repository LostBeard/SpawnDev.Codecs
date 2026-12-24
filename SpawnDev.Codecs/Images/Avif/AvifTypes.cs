// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>Options of <see cref="AvifDecoderGpu"/>.</summary>
public sealed record AvifDecodeOptions
{
    /// <summary>
    /// Give the picture as it is meant to be shown: cut to the clean aperture (clap), turned (irot) and mirrored (imir); <see cref="ImageInfo"/> then has the size of
    /// the result and orientation 1. Default false: the pixels as stored, <see cref="ImageInfo.Orientation"/> says how to turn them.
    /// </summary>
    public bool ApplyTransforms { get; init; }
}

/// <summary>Options of <see cref="AvifEncoderGpu"/>.</summary>
public sealed record AvifEncodeOptions
{
    /// <summary>0 (smallest file) to 100 (the finest quantizer, which is not lossless): the scale libavif has, a quantizer of 63 down to 0 in AV1 encoders' usual count.</summary>
    public int Quality { get; init; } = 75;

    /// <summary>The same for the alpha of pictures with transparency. Null: <see cref="Quality"/>.</summary>
    public int? AlphaQuality { get; init; }

    /// <summary>What the pixels' red, green and blue are, as ITU-T H.273 counts them: 1 BT.709 and sRGB, 9 BT.2020, 12 Display P3. It is written into the file, the pixels are not converted.</summary>
    public int ColorPrimaries { get; init; } = 1;

    /// <summary>The pixels' transfer curve in H.273's count: 13 sRGB, 1 BT.709, 16 PQ, 18 HLG. It is written into the file, the pixels are not converted.</summary>
    public int TransferCharacteristics { get; init; } = 13;

    /// <summary>
    /// How the picture has to be turned to be shown, as EXIF counts it (1: not at all, to 8). AVIF files say it with properties of their own and readers take no notice of
    /// what an EXIF block says. Null: what <see cref="Exif"/> says, else 1.
    /// </summary>
    public int? Orientation { get; init; }

    /// <summary>ICC profile (null: none). It is written into the file, the pixels are not converted.</summary>
    public byte[]? IccProfile { get; init; }

    /// <summary>EXIF block: a TIFF structure, with or without "Exif\0\0" in front of it (null: none).</summary>
    public byte[]? Exif { get; init; }

    /// <summary>XMP packet, UTF-8 (null: none).</summary>
    public byte[]? Xmp { get; init; }

    // ---- animations only (EncodeAnimationAsync) ----

    /// <summary>Animations: how often the frames play, 0 = forever.</summary>
    public int LoopCount { get; init; }

    /// <summary>Animations: how long each frame is shown, in milliseconds (1 .. 655350).</summary>
    public int FrameDelayMs { get; init; } = 100;

    /// <summary>Animations: a time for each frame instead of <see cref="FrameDelayMs"/>.</summary>
    public IReadOnlyList<int>? FrameDelaysMs { get; init; }
}

/// <summary>What an AVIF file says about itself, without decoding the picture.</summary>
/// <param name="Info">The facts every format has.</param>
/// <param name="Chroma">The chroma format; meaningless when <paramref name="Monochrome"/>.</param>
/// <param name="Monochrome">Only luma.</param>
/// <param name="Premultiplied">The stored colours are multiplied with alpha (the decoder gives straight ones).</param>
/// <param name="ColorPrimaries">ITU-T H.273's code of the primaries (1 BT.709 and sRGB, 9 BT.2020, 12 Display P3, 2 not said here).</param>
/// <param name="TransferCharacteristics">H.273's code of the transfer curve (13 sRGB, 16 PQ, 18 HLG, 2 not said here).</param>
/// <param name="MatrixCoefficients">H.273's code of the matrix (0 the planes are G, B, R; 1 BT.709, 5 and 6 BT.601, 9 BT.2020, 2 not said here).</param>
/// <param name="FullRange">Black is 0 and white the largest value (false as well when the container does not say it: the AV1 stream decides then).</param>
/// <param name="IsSequence">The file is an animation.</param>
/// <param name="GridColumns">The picture is put together of so many coded ones across (1: it is one).</param>
/// <param name="GridRows">And down.</param>
/// <param name="CleanAperture">The part to show (clap), or null for all of it.</param>
/// <param name="HasGainMap">There is a gain map for bright displays too; what is decoded is the base picture.</param>
public sealed record AvifFileInfo(
    ImageInfo Info, ChromaSampling Chroma, bool Monochrome, bool Premultiplied, int ColorPrimaries, int TransferCharacteristics, int MatrixCoefficients, bool FullRange,
    bool IsSequence, int GridColumns, int GridRows, (int X, int Y, int Width, int Height)? CleanAperture, bool HasGainMap);

/// <summary>The metadata blocks of an AVIF file, null where there is none.</summary>
/// <param name="IccProfile">The colour profile (it is not applied to the pixels).</param>
/// <param name="Exif">The EXIF block: a TIFF structure. Its orientation does not count in AVIF files: <see cref="ImageInfo.Orientation"/> does.</param>
/// <param name="Xmp">The XMP packet (UTF-8).</param>
public sealed record AvifMetadata(byte[]? IccProfile, byte[]? Exif, byte[]? Xmp);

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

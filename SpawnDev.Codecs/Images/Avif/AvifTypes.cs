// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>Options of <see cref="AvifDecoderGpu"/>.</summary>
public sealed record AvifDecodeOptions
{
    /// <summary>
    /// Give the picture as it is meant to be shown: cut to the clean aperture (clap), turned (irot) and mirrored (imir); <see cref="ImageInfo"/> then has the size of
    /// the result and orientation 1. Default false: the pixels as stored, <see cref="ImageInfo.Orientation"/> says how to turn them.
    /// </summary>
    public bool ApplyTransforms { get; init; }

    /// <summary>
    /// Decode the file's primary item, though the file prefers a picture that is computed from it and others (a 'sato' item: how AVIF files hold 16 bits a sample). That costs the decoding of one
    /// picture instead of two or more, and gives 8 to 12 bits. Files without such an item are not concerned.
    /// </summary>
    public bool PrimaryItemOnly { get; init; }

    /// <summary>
    /// Apply the file's gain map for a display that shows this much brighter than SDR white, as log2: 0 for an SDR display, 2 for one with four times SDR white. It is taken to the
    /// nearest the file has (<see cref="AvifFileInfo.AppliedHeadroom"/>). Null, the default: the base picture as it is. Files without a gain map give the base picture.
    /// </summary>
    public double? DisplayHeadroom { get; init; }

    /// <summary>With <see cref="DisplayHeadroom"/>: convert the result to these primaries (H.273's code). Null: the base picture's when the result is that, else those the file has for the other one.</summary>
    public int? OutputPrimaries { get; init; }

    /// <summary>With <see cref="DisplayHeadroom"/>: give the result this transfer curve (H.273's code: 13 sRGB, 16 PQ, 18 HLG). Null: as for <see cref="OutputPrimaries"/>. Light the curve cannot hold is cut off.</summary>
    public int? OutputTransfer { get; init; }

    /// <summary>
    /// Of a picture with layers, show this one: 0 is the roughest, each further one is better. The part of the file up to its end (<see cref="AvifFileInfo.LayerEnds"/>) is enough, so it can be
    /// shown while the rest is still on its way. Null, the default, or a number the file does not have: the best there is.
    /// </summary>
    public int? Layer { get; init; }

    internal void Validate()
    {
        if (Layer < 0) throw new ArgumentOutOfRangeException(nameof(Layer), Layer, "0 or more.");
        if (DisplayHeadroom is { } h && !(h >= 0 && double.IsFinite(h))) throw new ArgumentOutOfRangeException(nameof(DisplayHeadroom), h, "0 or more, and finite.");
        if (DisplayHeadroom == null && (OutputPrimaries ?? OutputTransfer) != null) throw new ArgumentException($"{nameof(OutputPrimaries)} and {nameof(OutputTransfer)} need a {nameof(DisplayHeadroom)}.");
    }
}

/// <summary>Options of <see cref="AvifEncoderGpu"/>.</summary>
public sealed record AvifEncodeOptions
{
    /// <summary>
    /// 0 (smallest file) to 100: the scale libavif has, a quantizer of 63 down to 0 in AV1 encoders' usual count. With 100 the YUV samples come back as they were, and only what the way from RGB to
    /// them and back rounds is lost; <see cref="Lossless"/> loses nothing.
    /// </summary>
    public int Quality { get; init; } = 75;

    /// <summary>
    /// Every pixel comes back exactly, also the colours of transparent ones: the file holds R, G and B themselves (<see cref="MatrixCoefficients"/> 0) in 4:4:4, or luma alone when the picture is
    /// grey. <see cref="Quality"/> does not count then; <see cref="AlphaQuality"/> does, if it is given. Pixels of 16 bits come back as far as <see cref="BitDepth"/> holds them.
    /// </summary>
    public bool Lossless { get; init; }

    /// <summary>What the pixels are: 8 or 16 bits a channel.</summary>
    public PixelFormat InputFormat { get; init; } = PixelFormat.Rgba8;

    /// <summary>
    /// Bits a sample in the file, alpha too: 8, 10 or 12. 10 also makes smooth gradients of 8-bit pixels come out smoother, and is what pictures of high dynamic range need. Not every reader
    /// takes 12. 16 is for <see cref="Lossless"/> with <see cref="PixelFormat.Rgba16"/>: the file holds a picture with the upper 12 bits, which every reader shows that takes 12, and one with the
    /// lower 4, and says how to put them together (a sample transform).
    /// </summary>
    public int BitDepth { get; init; } = 8;

    /// <summary>
    /// <see cref="ChromaSampling.Yuv420"/>: colours in half the resolution; <see cref="ChromaSampling.Yuv444"/>: in the whole, for screens, text and thin coloured lines;
    /// <see cref="ChromaSampling.Yuv422"/>: in half across alone, which none of AVIF's own profiles has (readers of AV1's Professional profile show it). Null: 4:2:0, and 4:4:4 where
    /// <see cref="MatrixCoefficients"/> needs it.
    /// </summary>
    public ChromaSampling? Chroma { get; init; }

    /// <summary>
    /// The matrix between RGB and YUV in H.273's count: 1 BT.709, 5 or 6 BT.601, 9 BT.2020, 12 what follows from <see cref="ColorPrimaries"/>, also 4, 7 and 8 (YCgCo); 0: no matrix, R, G and B
    /// themselves; 16: YCgCo-Re, which can be undone without a loss and needs a <see cref="BitDepth"/> two bits above that of the colours: smaller lossless files than with 0, which readers without
    /// libavif 1.1 or newer may show in wrong colours. Null: 6, as libavif, and 0 with <see cref="Lossless"/>.
    /// </summary>
    public int? MatrixCoefficients { get; init; }

    /// <summary>
    /// Readers add the noise that a camera at this ISO sensitivity would have (<see cref="Av1FilmGrainTable.PhotonNoise"/>): 100 to 400 is hardly seen, 1600 plainly, 6400 and more is strong. It
    /// hides what coding smooths out, for a few bytes. Not with <see cref="Lossless"/>. Null: none.
    /// </summary>
    public int? FilmGrainIso { get; init; }

    /// <summary>The film grain that readers add, as a table of libaom's tools or parameters of one's own have it, instead of <see cref="FilmGrainIso"/>. Null: none.</summary>
    public Av1FilmGrainTable? FilmGrain { get; init; }

    /// <summary>
    /// Takes the picture's own noise out before it is coded, measures it, and has readers add film grain that looks the same. 1 to 50, as libavif's encoders have it with
    /// <c>-a denoise-noise-level</c>: noise with a deviation of a fifth of it, in 8-bit samples, is taken out. Not with <see cref="FilmGrainIso"/>,
    /// <see cref="FilmGrain"/> or <see cref="Lossless"/>. Null: the noise is coded with the picture.
    /// </summary>
    public int? DenoiseLevel { get; init; }

    /// <summary>
    /// The most superblocks of 64x64 that a tile is wide and high, 1 .. 64 (avifenc's <c>--tilecolslog2</c> and <c>--tilerowslog2</c>): larger tiles make smaller files that take longer to encode and to
    /// decode. The picture's size, and the 256 tiles that players' chips decode at most, may ask for larger ones. Null: 4.
    /// </summary>
    public int? TileSize { get; init; }

    /// <summary>
    /// The picture as a grid of so many pictures across (1 to 256), each coded by itself and of the same size, 64x64 pixels or more: hardware decoders take pictures up to a level only. 0, here or in
    /// <see cref="GridRows"/>: as few as level 5.1 allows, which the AVIF Baseline Profile has as its limit (8192x4352 pixels each). Not for animations.
    /// </summary>
    public int GridColumns { get; init; } = 1;

    /// <summary>And down.</summary>
    public int GridRows { get; init; } = 1;

    /// <summary>
    /// Still pictures: the qualities of up to three rougher pictures that come first in the file, each coded as what it adds to the one before, so that a reader that shows them (a browser on a
    /// slow line) has something to show early; <see cref="Quality"/> is that of the whole one. The file is somewhat larger than without. Null: none.
    /// </summary>
    public IReadOnlyList<int>? LayerQualities { get; init; }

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

/// <summary>
/// Options of <see cref="AvifEncoderGpu"/> for a gain map (ISO 21496-1): the file shows its picture to every reader, and lets one that knows gain maps make a second one of it for brighter (or
/// darker) displays, or anything between the two.
/// </summary>
public sealed record AvifGainMapOptions
{
    /// <summary>What the second picture's pixels are: 8 or 16 bits a channel.</summary>
    public PixelFormat AlternateFormat { get; init; } = PixelFormat.Rgba16;

    /// <summary>The second picture's primaries in H.273's count: 1 BT.709 and sRGB, 9 BT.2020, 12 Display P3.</summary>
    public int AlternatePrimaries { get; init; } = 9;

    /// <summary>The second picture's transfer curve in H.273's count: 13 sRGB, 16 PQ, 18 HLG.</summary>
    public int AlternateTransfer { get; init; } = 16;

    /// <summary>The second picture's ICC profile (null: none). It is written into the file, the pixels are not converted.</summary>
    public byte[]? AlternateIccProfile { get; init; }

    /// <summary>
    /// How bright a display must be to show the picture itself as it is, in log2 of its peak over SDR white (203 nits): 0 for SDR pictures. Null: from the picture's brightest spot. Displays
    /// between the two get something between the two pictures.
    /// </summary>
    public double? BaseHeadroom { get; init; }

    /// <summary>The same for the second picture: 2 for one that needs four times SDR white.</summary>
    public double? AlternateHeadroom { get; init; }

    /// <summary>A sample of the map stands for so many pixels across and down, 1 to 8: a smaller map makes the file smaller and the second picture softer at its light edges.</summary>
    public int Scale { get; init; } = 1;

    /// <summary>One gain for all three colours, that of the luminance: a smaller file, in which the second picture's colours are the first one's.</summary>
    public bool Monochrome { get; init; }

    /// <summary>The map's quality, 0 to 100, as <see cref="AvifEncodeOptions.Quality"/>.</summary>
    public int Quality { get; init; } = 75;

    /// <summary>Bits a sample of the map: 8, 10 or 12.</summary>
    public int BitDepth { get; init; } = 8;

    /// <summary>The map's chroma: 4:2:0, 4:2:2 or 4:4:4.</summary>
    public ChromaSampling Chroma { get; init; } = ChromaSampling.Yuv420;

    internal void Validate()
    {
        if (AlternateFormat is not (PixelFormat.Rgba8 or PixelFormat.Rgba16)) throw new ArgumentOutOfRangeException(nameof(AlternateFormat), AlternateFormat, "Rgba8 or Rgba16.");
        if (Scale is < 1 or > AvifGainMapMaker.MostScale) throw new ArgumentOutOfRangeException(nameof(Scale), Scale, $"1..{AvifGainMapMaker.MostScale}.");
        foreach (double? headroom in new[] { BaseHeadroom, AlternateHeadroom })
            if (headroom is { } h && !(h is >= 0 and <= 32)) throw new ArgumentOutOfRangeException(nameof(AlternateHeadroom), h, "A headroom is 0..32.");
    }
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
/// <param name="HasGainMap">There is a gain map that can be used, for displays that are brighter (or less bright) than the base picture is made for. What is decoded is the base picture,
/// unless <see cref="AvifDecodeOptions.DisplayHeadroom"/> says for which display.</param>
/// <param name="IsComputed">The picture is computed from two or more coded ones (a 'sato' item), as those with 16 bits a sample are; <see cref="AvifDecodeOptions.PrimaryItemOnly"/> takes the
/// primary item instead.</param>
/// <param name="AppliedHeadroom">Of the facts for options with <see cref="AvifDecodeOptions.DisplayHeadroom"/>: the headroom the gain map is applied for, which lies in what the file has;
/// null when none is applied. <paramref name="ColorPrimaries"/> and <paramref name="TransferCharacteristics"/> are the result's then.</param>
/// <param name="LayerEnds">Of a picture with layers: how many bytes of the file, from its start, <see cref="AvifDecodeOptions.Layer"/> 0, 1, ... need. (Not with a gain map:
/// that lies behind them.) Null: there are none, or the file does not say where they lie.</param>
public sealed record AvifFileInfo(
    ImageInfo Info, ChromaSampling Chroma, bool Monochrome, bool Premultiplied, int ColorPrimaries, int TransferCharacteristics, int MatrixCoefficients, bool FullRange,
    bool IsSequence, int GridColumns, int GridRows, (int X, int Y, int Width, int Height)? CleanAperture, bool HasGainMap, double? AppliedHeadroom = null, bool IsComputed = false,
    IReadOnlyList<long>? LayerEnds = null);

/// <summary>The metadata blocks of an AVIF file, null where there is none.</summary>
/// <param name="IccProfile">The colour profile (it is not applied to the pixels).</param>
/// <param name="Exif">The EXIF block: a TIFF structure. Its orientation does not count in AVIF files: <see cref="ImageInfo.Orientation"/> does.</param>
/// <param name="Xmp">The XMP packet (UTF-8).</param>
public sealed record AvifMetadata(byte[]? IccProfile, byte[]? Exif, byte[]? Xmp);

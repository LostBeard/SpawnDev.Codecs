// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What PsdDecoderGpu tells about a Photoshop file (PSD, and PSB: the large document format).

namespace SpawnDev.Codecs.Images.Psd;

/// <summary>Colour mode of a Photoshop document.</summary>
public enum PsdColorMode
{
    /// <summary>One bit a pixel, black or white.</summary>
    Bitmap = 0,
    /// <summary>Gray.</summary>
    Grayscale = 1,
    /// <summary>A palette of 256 colours.</summary>
    Indexed = 2,
    /// <summary>Red, green, blue.</summary>
    Rgb = 3,
    /// <summary>Cyan, magenta, yellow, black.</summary>
    Cmyk = 4,
    /// <summary>Separate channels that are no colour model together (inks for special prints).</summary>
    Multichannel = 7,
    /// <summary>Gray, printed with one to four inks.</summary>
    Duotone = 8,
    /// <summary>CIE L*a*b*.</summary>
    Lab = 9,
}

/// <summary>How a channel of a Photoshop file is compressed.</summary>
public enum PsdCompression
{
    /// <summary>Not at all.</summary>
    Raw = 0,
    /// <summary>Run lengths, row by row (PackBits).</summary>
    Rle = 1,
    /// <summary>zlib.</summary>
    Zip = 2,
    /// <summary>zlib, over the differences between neighbours in a row.</summary>
    ZipPrediction = 3,
}

/// <summary>What a layer is in the list, in which groups are pairs of layers without pixels.</summary>
public enum PsdLayerKind
{
    /// <summary>A layer: pixels, text, a shape, an adjustment ...</summary>
    Layer = 0,
    /// <summary>The upper end of a group: its name, opacity and blend mode are the group's. The group is open in the layers panel.</summary>
    OpenGroup = 1,
    /// <summary>The same for a group that is closed in the layers panel.</summary>
    ClosedGroup = 2,
    /// <summary>The lower end of a group.</summary>
    GroupEnd = 3,
}

/// <summary>Where the mask of a layer lies and what it does outside of that.</summary>
/// <param name="Left">Canvas column of the left edge.</param>
/// <param name="Top">Canvas row of the top edge.</param>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="DefaultValue">The mask outside of the rectangle: 0 hides the layer there, 255 shows it.</param>
/// <param name="RelativeToLayer">The mask moves with the layer.</param>
/// <param name="Disabled">The mask is switched off.</param>
/// <param name="Inverted">The mask is inverted when it is applied (an obsolete flag).</param>
/// <param name="Rendered">The mask was made from something else, such as a vector mask.</param>
public sealed record PsdMaskInfo(int Left, int Top, int Width, int Height, byte DefaultValue, bool RelativeToLayer, bool Disabled, bool Inverted, bool Rendered)
{
    /// <summary>How strong the drawn mask is, 0 to 255; null if the file does not say (255).</summary>
    public int? Density { get; init; }
    /// <summary>Blur of the drawn mask's edge in pixels; null if the file does not say (0).</summary>
    public double? Feather { get; init; }
    /// <summary>How strong the vector mask is, 0 to 255; null if the file does not say (255).</summary>
    public int? VectorDensity { get; init; }
    /// <summary>Blur of the vector mask's edge in pixels; null if the file does not say (0).</summary>
    public double? VectorFeather { get; init; }
}

/// <summary>A channel of a layer.</summary>
/// <param name="Id">0 and more: the colour mode's channels in their order; -1 transparency; -2 the mask; -3 the mask that joins a drawn and a vector mask.</param>
/// <param name="Compression">Its compression; null if the file has no data for it.</param>
/// <param name="Length">Bytes in the file.</param>
public sealed record PsdChannelInfo(int Id, PsdCompression? Compression, long Length)
{
    /// <summary>Where the data begins, behind the compression word.</summary>
    internal int At { get; init; }
}

/// <summary>A layer of a Photoshop file. The first one of a file is the lowest.</summary>
public sealed record PsdLayerInfo
{
    /// <summary>Its place in the list.</summary>
    public required int Index { get; init; }
    /// <summary>The name.</summary>
    public required string Name { get; init; }
    /// <summary>Canvas column of the left edge (may be negative).</summary>
    public required int Left { get; init; }
    /// <summary>Canvas row of the top edge (may be negative).</summary>
    public required int Top { get; init; }
    /// <summary>Width of the layer's pixels; 0 for layers without any (groups, adjustments).</summary>
    public required int Width { get; init; }
    /// <summary>Height of the layer's pixels.</summary>
    public required int Height { get; init; }
    /// <summary>Blend mode; <see cref="PsdBlendMode.Normal"/> for a <see cref="BlendKey"/> that is not known here.</summary>
    public required PsdBlendMode Blend { get; init; }
    /// <summary>The four characters that stand for the blend mode in the file.</summary>
    public required string BlendKey { get; init; }
    /// <summary>Opacity, 0 to 255.</summary>
    public required byte Opacity { get; init; }
    /// <summary>Opacity of the pixels without the layer's effects, 0 to 255.</summary>
    public byte FillOpacity { get; init; } = 255;
    /// <summary>The layer shows (if the groups around it do).</summary>
    public required bool Visible { get; init; }
    /// <summary>The layer shows only where the next lower layer that is not clipped has pixels.</summary>
    public required bool Clipped { get; init; }
    /// <summary>Transparent pixels are locked.</summary>
    public required bool TransparencyProtected { get; init; }
    /// <summary>A layer, or one end of a group.</summary>
    public PsdLayerKind Kind { get; init; }
    /// <summary>Index of the layer that is the upper end of the group around this one; -1: none.</summary>
    public int Group { get; init; } = -1;
    /// <summary>Photoshop's number for the layer, which stays the same when layers move; -1 if the file has none.</summary>
    public int Id { get; init; } = -1;
    /// <summary>The mask (channel -2), or null.</summary>
    public PsdMaskInfo? Mask { get; init; }
    /// <summary>The mask that joins a drawn and a vector mask (channel -3), or null.</summary>
    public PsdMaskInfo? JoinedMask { get; init; }
    /// <summary>The channels in the file's order.</summary>
    public required IReadOnlyList<PsdChannelInfo> Channels { get; init; }
    /// <summary>The four characters of every further block of the layer: "TySh" is text, "SoLd" a smart object, "lfx2" effects, "levl" an adjustment of levels ...</summary>
    public required IReadOnlyList<string> Blocks { get; init; }
    /// <summary>The file has pixels for the layer.</summary>
    public bool HasPixels { get; init; }
    /// <summary>The layer has transparency; without it every pixel in its rectangle is opaque.</summary>
    public bool HasAlpha { get; init; }

    /// <summary>Bytes of the layer's picture: its own rectangle in <paramref name="format"/>.</summary>
    public long GetPixelBufferSize(PixelFormat format = PixelFormat.Rgba8) => (long)Width * Height * ImageInfo.BytesPerPixel(format);

    /// <summary>The rectangle of channel <paramref name="id"/>: the layer's, or that of a mask.</summary>
    internal (int Width, int Height) SizeOf(int id) => id switch
    {
        -2 => Mask is { } m ? (m.Width, m.Height) : (0, 0),
        -3 => JoinedMask is { } j ? (j.Width, j.Height) : (0, 0),
        _ => (Width, Height),
    };
}

/// <summary>What a Photoshop file is.</summary>
/// <param name="Info">The facts every image format has; the size is the canvas.</param>
/// <param name="ColorMode">Colour mode.</param>
/// <param name="ChannelCount">Channels of the merged picture: the colours, then transparency, saved selections and spot colours.</param>
/// <param name="TransparencyChannel">The merged picture's channel that is its transparency; -1: none.</param>
/// <param name="IsLargeDocument">A PSB: sides of up to 300,000 pixels.</param>
/// <param name="HasMergedPicture">False: the program that wrote the file left the merged picture out (Photoshop's "maximize compatibility"), what is in its place is blank.</param>
/// <param name="Layers">The layers, lowest first; empty for a picture without layers.</param>
public sealed record PsdFileInfo(ImageInfo Info, PsdColorMode ColorMode, int ChannelCount, int TransparencyChannel, bool IsLargeDocument, bool HasMergedPicture, IReadOnlyList<PsdLayerInfo> Layers)
{
    /// <summary>Bytes of the largest layer's picture: the size of a view that every layer fits in, one after the other.</summary>
    public long GetLargestLayerSize(PixelFormat format = PixelFormat.Rgba8) => Layers.Count == 0 ? 0 : Layers.Max(l => l.GetPixelBufferSize(format));

    /// <summary>Bytes a sample of <see cref="PsdDecoderGpu.DecodeChannelAsync(ReadOnlyMemory{byte}, int, int)"/> takes: 1, 2, or 4 (floats).</summary>
    public int BytesPerSample => Math.Max(1, Info.BitDepth / 8);
}

/// <summary>A resource of a Photoshop file: a setting or a piece of data about the whole document.</summary>
/// <param name="Id">Its number in Adobe's list.</param>
/// <param name="Name">Its name, mostly empty.</param>
/// <param name="Data">Its bytes.</param>
public sealed record PsdResource(int Id, string Name, byte[] Data);

/// <summary>Metadata of a Photoshop file; what the file does not have is null, or 0 for the resolution.</summary>
/// <param name="IccProfile">The colour profile. It describes the samples; the decoder does not apply it.</param>
/// <param name="Exif">EXIF data (a TIFF structure).</param>
/// <param name="Xmp">The XMP packet.</param>
/// <param name="DotsPerInchX">Horizontal resolution.</param>
/// <param name="DotsPerInchY">Vertical resolution.</param>
/// <param name="Resources">Every resource, those above included.</param>
public sealed record PsdMetadata(byte[]? IccProfile, byte[]? Exif, byte[]? Xmp, double DotsPerInchX, double DotsPerInchY, IReadOnlyList<PsdResource> Resources);

/// <summary>The samples of a channel.</summary>
/// <param name="Width">Width of the channel's rectangle.</param>
/// <param name="Height">Its height.</param>
/// <param name="BytesPerSample">1: 0 to 255 (a bitmap has 0 for black and 255); 2: 0 to 65535, little endian; 4: a float, little endian.</param>
/// <param name="Samples">The samples, row after row.</param>
public sealed record PsdChannel(int Width, int Height, int BytesPerSample, byte[] Samples);

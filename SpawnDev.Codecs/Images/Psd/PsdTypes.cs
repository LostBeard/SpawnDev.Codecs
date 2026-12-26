// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What the layered PSD writer takes (PsdEncoderGpu), and the blend modes, which the reader has too. Written from Adobe's published Photoshop File Formats Specification and from ComfyUI's
// compositor export measured as a black box (Lore, 2026-11-25: SpawnGen's Export PSD button): blend keys, flags, names, rectangles,
// channel order and compression. No GPL or LGPL PSD code was read.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Psd;

/// <summary>The blend modes of a layer or group. Each is one enum value; grain extract and grain merge have no key of their own in the format and are written as normal, as
/// ComfyUI writes them.</summary>
public enum PsdBlendMode
{
    /// <summary>Normal.</summary>
    Normal = 0,
    /// <summary>Multiply.</summary>
    Multiply,
    /// <summary>Screen.</summary>
    Screen,
    /// <summary>Overlay.</summary>
    Overlay,
    /// <summary>Darken.</summary>
    Darken,
    /// <summary>Lighten.</summary>
    Lighten,
    /// <summary>Color dodge.</summary>
    ColorDodge,
    /// <summary>Color burn.</summary>
    ColorBurn,
    /// <summary>Hard light.</summary>
    HardLight,
    /// <summary>Soft light.</summary>
    SoftLight,
    /// <summary>Difference.</summary>
    Difference,
    /// <summary>Exclusion.</summary>
    Exclusion,
    /// <summary>Linear dodge (add).</summary>
    LinearDodge,
    /// <summary>Linear burn.</summary>
    LinearBurn,
    /// <summary>Vivid light.</summary>
    VividLight,
    /// <summary>Pin light.</summary>
    PinLight,
    /// <summary>Linear light.</summary>
    LinearLight,
    /// <summary>Hard mix.</summary>
    HardMix,
    /// <summary>Subtract.</summary>
    Subtract,
    /// <summary>Divide.</summary>
    Divide,
    /// <summary>Grain extract (GIMP): the format has no key for it; written as normal.</summary>
    GrainExtract,
    /// <summary>Grain merge (GIMP): the format has no key for it; written as normal.</summary>
    GrainMerge,
    /// <summary>Hue.</summary>
    Hue,
    /// <summary>Saturation.</summary>
    Saturation,
    /// <summary>Color.</summary>
    Color,
    /// <summary>Luminosity.</summary>
    Luminosity,
    /// <summary>Dissolve: opacity as a pattern of whole pixels.</summary>
    Dissolve,
    /// <summary>Darker color: of the two colours the one with the smaller sum.</summary>
    DarkerColor,
    /// <summary>Lighter color: of the two colours the one with the larger sum.</summary>
    LighterColor,
    /// <summary>Pass through, a group's: its layers blend with what is below the group.</summary>
    PassThrough,
}

/// <summary>
/// One layer of a <see cref="PsdDocument"/>: where its pixels are, how it blends, and its name. Give the pixels (straight alpha, rows top to bottom,
/// tightly packed) once: as managed bytes (<see cref="Rgba"/>, <see cref="Samples"/>) or as an accelerator view (<see cref="RgbaView"/>,
/// <see cref="SamplesView"/>).
/// </summary>
/// <remarks>
/// A group is two entries of <see cref="PsdDocument.Layers"/> without pixels: its lower end (<see cref="PsdLayerKind.GroupEnd"/>), then the layers in
/// it, then its upper end (<see cref="PsdLayerKind.OpenGroup"/> or <see cref="PsdLayerKind.ClosedGroup"/>) with the group's name, blend mode, opacity
/// and mask. A layer of 0 x 0 pixels has none: an adjustment, say, that <see cref="Blocks"/> describe.
/// </remarks>
public sealed record PsdLayer
{
    /// <summary>The layer's name (Unicode; kept whole in the file).</summary>
    public string Name { get; init; } = "";

    /// <summary>Canvas column of the layer's left edge (may be negative).</summary>
    public int Left { get; init; }

    /// <summary>Canvas row of the layer's top edge (may be negative).</summary>
    public int Top { get; init; }

    /// <summary>Width of the layer's pixels (1..30000, in a PSB 1..300000). May run past the canvas.</summary>
    public int Width { get; init; }

    /// <summary>Height of the layer's pixels (1..30000, in a PSB 1..300000). May run past the canvas.</summary>
    public int Height { get; init; }

    /// <summary>The pixels of an RGB document of 8 bits as managed bytes: <see cref="Width"/> x <see cref="Height"/> x 4 RGBA8. Not used when <see cref="RgbaView"/> is set.</summary>
    public ReadOnlyMemory<byte> Rgba { get; init; }

    /// <summary>The same on the accelerator: at least <see cref="Width"/> x <see cref="Height"/> x 4 RGBA8 bytes.</summary>
    public ArrayView1D<byte, Stride1D.Dense>? RgbaView { get; init; }

    /// <summary>The pixels of any document as managed bytes: the samples of <see cref="PsdDocument.ColorMode"/> and transparency, pixel after pixel (see there).</summary>
    public ReadOnlyMemory<byte> Samples { get; init; }

    /// <summary>The same on the accelerator.</summary>
    public ArrayView1D<byte, Stride1D.Dense>? SamplesView { get; init; }

    /// <summary>True (default): the layer has transparency. False: its whole rectangle is opaque, the transparency in the pixels is not written.</summary>
    public bool HasAlpha { get; init; } = true;

    /// <summary>Blend mode. Default normal. <see cref="PsdBlendMode.PassThrough"/> is for groups only.</summary>
    public PsdBlendMode Blend { get; init; } = PsdBlendMode.Normal;

    /// <summary>Layer opacity, 0 (invisible) to 255 (opaque). Default 255.</summary>
    public byte Opacity { get; init; } = 255;

    /// <summary>True (default) when the layer shows; false hides it.</summary>
    public bool Visible { get; init; } = true;

    /// <summary>Opacity of the pixels without the layer's effects, 0 to 255 (default).</summary>
    public byte FillOpacity { get; init; } = 255;

    /// <summary>The layer shows only where the next lower layer that is not clipped has pixels.</summary>
    public bool Clipped { get; init; }

    /// <summary>Transparent pixels are locked.</summary>
    public bool TransparencyProtected { get; init; }

    /// <summary>A layer (default), or one end of a group.</summary>
    public PsdLayerKind Kind { get; init; } = PsdLayerKind.Layer;

    /// <summary>A number for the layer that stays the same when layers move; null: none is written.</summary>
    public int? Id { get; init; }

    /// <summary>The layer's mask, or null.</summary>
    public PsdMask? Mask { get; init; }

    /// <summary>With <see cref="Mask"/>: the mask that joins the drawn one and a vector mask (which <see cref="Blocks"/> hold), or null.</summary>
    public PsdMask? JoinedMask { get; init; }

    /// <summary>Further blocks of the layer as they are, such as text ("TySh") or an adjustment ("levl"). One with a key that the writer writes itself (luni, lsct, lyid, iOpa) takes its place.</summary>
    public IReadOnlyList<PsdBlock> Blocks { get; init; } = Array.Empty<PsdBlock>();
}

/// <summary>A mask to write: where it lies, what it does, and one sample a pixel, as wide as those of the document (<see cref="PsdDocument.BitDepth"/>): 0 hides the layer, the largest value shows it.</summary>
public sealed record PsdMask
{
    /// <summary>The rectangle and the settings. 0 x 0 pixels: <see cref="PsdMaskInfo.DefaultValue"/> holds everywhere.</summary>
    public required PsdMaskInfo Info { get; init; }

    /// <summary>The samples as managed bytes. Not used when <see cref="SamplesView"/> is set.</summary>
    public ReadOnlyMemory<byte> Samples { get; init; }

    /// <summary>The samples on the accelerator.</summary>
    public ArrayView1D<byte, Stride1D.Dense>? SamplesView { get; init; }
}

/// <summary>A block of a layer or of the document that is written as it is.</summary>
/// <param name="Key">Four characters.</param>
/// <param name="Data">Its bytes.</param>
public sealed record PsdBlock(string Key, byte[] Data);

/// <summary>What the colour of a further channel stands for on the screen.</summary>
public enum PsdChannelKind
{
    /// <summary>A saved selection: the colour shows what is selected.</summary>
    Selected = 0,
    /// <summary>A saved selection: the colour shows what is not selected.</summary>
    Masked = 1,
    /// <summary>A spot colour: an ink of its own; 0 is full ink, the largest value none.</summary>
    Spot = 2,
}

/// <summary>
/// A channel of the document behind the colours and the transparency: a saved selection or a spot colour; or, in a document of the mode
/// <see cref="PsdColorMode.Multichannel"/>, one of its channels. One sample a pixel of the canvas, as wide as those of the document.
/// </summary>
public sealed record PsdExtraChannel
{
    /// <summary>The name.</summary>
    public string Name { get; init; } = "";

    /// <summary>The samples as managed bytes. Not used when <see cref="SamplesView"/> is set.</summary>
    public ReadOnlyMemory<byte> Samples { get; init; }

    /// <summary>The samples on the accelerator.</summary>
    public ArrayView1D<byte, Stride1D.Dense>? SamplesView { get; init; }

    /// <summary>What <see cref="Color"/> shows.</summary>
    public PsdChannelKind Kind { get; init; } = PsdChannelKind.Masked;

    /// <summary>Colour space of <see cref="Color"/> by Adobe's numbers: 0 RGB (default), 1 HSB, 2 CMYK (0 is full ink), 7 Lab, 8 gray.</summary>
    public int ColorSpace { get; init; }

    /// <summary>The colour: four numbers, those that <see cref="ColorSpace"/> does not need are 0. Default red.</summary>
    public IReadOnlyList<ushort> Color { get; init; } = new ushort[] { 65535, 0, 0, 0 };

    /// <summary>Opacity of the colour in percent (for a spot colour: how solid the ink is).</summary>
    public int Opacity { get; init; } = 50;
}

/// <summary>The flattened picture of the document (what a viewer that ignores layers shows).</summary>
public sealed record PsdComposite
{
    /// <summary>The pixels of an RGB document of 8 bits: RGBA8 (managed bytes), canvas width x height x 4. The alpha is written as the merged transparency only when <see cref="HasAlpha"/>.</summary>
    public ReadOnlyMemory<byte> Rgba { get; init; }

    /// <summary>The pixels on the accelerator (same layout). Used instead of <see cref="Rgba"/> when set.</summary>
    public ArrayView1D<byte, Stride1D.Dense>? RgbaView { get; init; }

    /// <summary>The pixels of any document as managed bytes: the samples of <see cref="PsdDocument.ColorMode"/> and transparency, pixel after pixel (see there).</summary>
    public ReadOnlyMemory<byte> Samples { get; init; }

    /// <summary>The same on the accelerator.</summary>
    public ArrayView1D<byte, Stride1D.Dense>? SamplesView { get; init; }

    /// <summary>True: write the alpha channel of the composite as the document's merged transparency, a channel more. RGB and gray are then laid
    /// over white, as Photoshop does. False (default): write the colour channels only.</summary>
    public bool HasAlpha { get; init; }
}

/// <summary>A layered picture to write as a PSD file, or as a PSB (<see cref="LargeDocument"/>).</summary>
public sealed record PsdDocument
{
    /// <summary>Canvas width (1..30000, in a PSB 1..300000).</summary>
    public int Width { get; init; }

    /// <summary>Canvas height (1..30000, in a PSB 1..300000).</summary>
    public int Height { get; init; }

    /// <summary>
    /// Colour mode, RGB by default. It says what a pixel in <see cref="PsdLayer.Samples"/> and <see cref="PsdComposite.Samples"/> is, sample after sample:
    /// <list type="bullet">
    /// <item>RGB: red, green, blue, transparency.</item>
    /// <item>Grayscale and Duotone: gray, transparency.</item>
    /// <item>CMYK: cyan, magenta, yellow, black, transparency; 0 is full ink, the largest value none, as the file has it.</item>
    /// <item>Lab: L*, a*, b*, transparency; L* 0 to the largest value, a* and b* with 128 (32768) for 0.</item>
    /// <item>Indexed: an entry of <see cref="Palette"/>, one byte. No layers.</item>
    /// <item>Bitmap: one byte, below 128 is black, the rest white. No layers.</item>
    /// <item>Multichannel: there is no <see cref="Composite"/>, all channels are in <see cref="Channels"/>. No layers.</item>
    /// </list>
    /// </summary>
    public PsdColorMode ColorMode { get; init; } = PsdColorMode.Rgb;

    /// <summary>
    /// Bits a sample: 8 (default); 16 (samples of two bytes, little endian, 0 to 65535); or 32 (floats, little endian) in RGB and gray documents, whose
    /// numbers are linear light. A bitmap has 1 whatever this says.
    /// </summary>
    public int BitDepth { get; init; } = 8;

    /// <summary>True: write a PSB, the large document format, with sides of up to 300,000 pixels. (The writer's files end at 2 GB in both.)</summary>
    public bool LargeDocument { get; init; }

    /// <summary>How the channels of the layers are compressed. null (default): as Photoshop does, run lengths for 8 bits, zlib over differences for 16 and 32.</summary>
    public PsdCompression? LayerCompression { get; init; }

    /// <summary>How the flattened picture is compressed. null (default): as Photoshop does, run lengths up to 8 bits, nothing for 16 and 32. Not every program reads zlib here.</summary>
    public PsdCompression? CompositeCompression { get; init; }

    /// <summary>Effort of zlib: 0 stored, 1 fast, 2 default, 3 best, 4 Huffman codes only.</summary>
    public int CompressionLevel { get; init; } = 2;

    /// <summary>The layers, bottom first. May be empty (a flat PSD).</summary>
    public IReadOnlyList<PsdLayer> Layers { get; init; } = Array.Empty<PsdLayer>();

    /// <summary>The flattened picture (required, except in a multichannel document).</summary>
    public PsdComposite Composite { get; init; } = new();

    /// <summary>Saved selections and spot colours; in a multichannel document all its channels.</summary>
    public IReadOnlyList<PsdExtraChannel> Channels { get; init; } = Array.Empty<PsdExtraChannel>();

    /// <summary>The colours of an indexed picture: red, green, blue of up to 256 entries, 3 bytes each.</summary>
    public ReadOnlyMemory<byte> Palette { get; init; }

    /// <summary>The entry of <see cref="Palette"/> that is transparent, or null.</summary>
    public int? TransparentIndex { get; init; }

    /// <summary>The bytes of the colour mode section, for a duotone its inks. null: none; for 32 bits what Photoshop writes for a new document (it wants to find something there).</summary>
    public byte[]? ColorModeData { get; init; }

    /// <summary>Resolution in pixels an inch, 72 by default.</summary>
    public double DotsPerInch { get; init; } = 72;

    /// <summary>An ICC profile that describes the samples, or null.</summary>
    public byte[]? IccProfile { get; init; }

    /// <summary>EXIF data (a TIFF structure), or null.</summary>
    public byte[]? Exif { get; init; }

    /// <summary>An XMP packet, or null.</summary>
    public byte[]? Xmp { get; init; }

    /// <summary>Further resources as they are (<see cref="PsdMetadata.Resources"/> has those of a file). One with a number that the writer writes itself takes its place.</summary>
    public IReadOnlyList<PsdResource> Resources { get; init; } = Array.Empty<PsdResource>();

    /// <summary>Further blocks of the document as they are, such as patterns ("Patt").</summary>
    public IReadOnlyList<PsdBlock> Blocks { get; init; } = Array.Empty<PsdBlock>();
}

internal static class PsdFormat
{
    /// <summary>Largest side of a PSD: version 1 stores dimensions as 32-bit but the format caps pixel sides at 30,000 and its row
    /// byte counts are 16-bit.</summary>
    public const int MaxSide = 30000;

    /// <summary>Largest side of a PSB.</summary>
    public const int MaxLargeSide = 300000;

    /// <summary>Largest number of channels of the merged picture.</summary>
    public const int MaxChannels = 56;

    /// <summary>Largest number of layers.</summary>
    public const int MaxLayers = 8192;

    /// <summary>The 4-character blend key of <paramref name="mode"/> (measured on ComfyUI's export; Adobe's list).</summary>
    public static string BlendKey(PsdBlendMode mode) => mode switch
    {
        PsdBlendMode.Normal => "norm",
        PsdBlendMode.Multiply => "mul ",
        PsdBlendMode.Screen => "scrn",
        PsdBlendMode.Overlay => "over",
        PsdBlendMode.Darken => "dark",
        PsdBlendMode.Lighten => "lite",
        PsdBlendMode.ColorDodge => "div ",
        PsdBlendMode.ColorBurn => "idiv",
        PsdBlendMode.HardLight => "hLit",
        PsdBlendMode.SoftLight => "sLit",
        PsdBlendMode.Difference => "diff",
        PsdBlendMode.Exclusion => "smud",
        PsdBlendMode.LinearDodge => "lddg",
        PsdBlendMode.LinearBurn => "lbrn",
        PsdBlendMode.VividLight => "vLit",
        PsdBlendMode.PinLight => "pLit",
        PsdBlendMode.LinearLight => "lLit",
        PsdBlendMode.HardMix => "hMix",
        PsdBlendMode.Subtract => "fsub",
        PsdBlendMode.Divide => "fdiv",
        PsdBlendMode.GrainExtract => "norm",
        PsdBlendMode.GrainMerge => "norm",
        PsdBlendMode.Hue => "hue ",
        PsdBlendMode.Saturation => "sat ",
        PsdBlendMode.Color => "colr",
        PsdBlendMode.Luminosity => "lum ",
        PsdBlendMode.Dissolve => "diss",
        PsdBlendMode.DarkerColor => "dkCl",
        PsdBlendMode.LighterColor => "lgCl",
        PsdBlendMode.PassThrough => "pass",
        _ => throw new ArgumentOutOfRangeException(nameof(mode)),
    };

    private static readonly Dictionary<string, PsdBlendMode> Modes = Enum.GetValues<PsdBlendMode>().Where(m => m is not (PsdBlendMode.GrainExtract or PsdBlendMode.GrainMerge)).ToDictionary(m => BlendKey(m));

    /// <summary>The blend mode of a key; <see cref="PsdBlendMode.Normal"/> for one that is not known.</summary>
    public static PsdBlendMode BlendMode(string key) => Modes.GetValueOrDefault(key, PsdBlendMode.Normal);
}

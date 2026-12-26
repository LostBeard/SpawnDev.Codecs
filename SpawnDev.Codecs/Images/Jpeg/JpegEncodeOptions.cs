// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The options of JpegEncoderGpu: everything libjpeg-turbo's encoder can be told, and the parts of T.81 behind it.

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>Chroma subsampling of an encoded JPEG.</summary>
public enum JpegSubsampling
{
    /// <summary>YCbCr, no subsampling (each component at full resolution).</summary>
    Yuv444 = 0,
    /// <summary>YCbCr, chroma halved horizontally (2x1 luma blocks per chroma sample).</summary>
    Yuv422 = 1,
    /// <summary>YCbCr, chroma halved in both directions (the libjpeg default).</summary>
    Yuv420 = 2,
    /// <summary>Single component (luminance only).</summary>
    Gray = 3,
    /// <summary>YCbCr, chroma halved vertically.</summary>
    Yuv440 = 4,
    /// <summary>YCbCr, a quarter of the chroma horizontally.</summary>
    Yuv411 = 5,
    /// <summary>YCbCr, a quarter of the chroma vertically.</summary>
    Yuv441 = 6,
    /// <summary>YCbCr, a quarter of the chroma horizontally and half of it vertically.</summary>
    Yuv410 = 7,
}

/// <summary>What the four channels of the encoder's input are.</summary>
public enum JpegInputColors
{
    /// <summary>Red, green, blue; the fourth channel is ignored (JPEG has no alpha).</summary>
    Rgb = 0,
    /// <summary>Cyan, magenta, yellow, black. The values are taken as they are; Adobe's programs write and expect them inverted (0 = full ink).</summary>
    Cmyk = 1,
    /// <summary>Y, Cb, Cr as JFIF defines them (full range, BT.601); the fourth channel is ignored.</summary>
    YCbCr = 2,
    /// <summary>Y, Cb, Cr of the inverted CMY, and black.</summary>
    Ycck = 3,
}

/// <summary>The colours a JPEG file stores.</summary>
public enum JpegFileColors
{
    /// <summary>
    /// What fits the input: YCbCr for RGB, else what came in; RGB stays RGB in a lossless file, and <see cref="JpegSubsampling.Gray"/> makes the file gray.
    /// </summary>
    Auto = 0,
    /// <summary>Luminance only.</summary>
    Gray = 1,
    /// <summary>YCbCr with a JFIF header.</summary>
    YCbCr = 2,
    /// <summary>RGB with an Adobe marker, all components at full resolution.</summary>
    Rgb = 3,
    /// <summary>CMYK with an Adobe marker, all components at full resolution.</summary>
    Cmyk = 4,
    /// <summary>YCCK with an Adobe marker; <see cref="JpegEncodeOptions.Subsampling"/> applies to Cb and Cr.</summary>
    Ycck = 5,
}

/// <summary>Unit of the pixel density in the JFIF header.</summary>
public enum JpegDensityUnit
{
    /// <summary>None: the two numbers are the shape of a pixel.</summary>
    AspectRatio = 0,
    /// <summary>Pixels per inch.</summary>
    PerInch = 1,
    /// <summary>Pixels per centimetre.</summary>
    PerCentimetre = 2,
}

/// <summary>
/// One scan of a scan script (cjpeg's -scans). Sequential files: 0, 63, 0, 0. Progressive files: a band of coefficients (the DC values, 0 to 0, in a
/// scan of their own; AC bands for one component each) and the bits it brings. Lossless files: the predictor as <paramref name="SpectralStart"/>, 0, 0, and the
/// point transform as <paramref name="SuccessiveLow"/>.
/// </summary>
/// <param name="Components">The components, by their place in the file (0 = the first), ascending; at most 4.</param>
/// <param name="SpectralStart">First coefficient of the band, in zigzag order; in a lossless file the predictor, 1 to 7.</param>
/// <param name="SpectralEnd">Last coefficient of the band.</param>
/// <param name="SuccessiveHigh">The lowest bit the scan before brought, 0 for the first scan of a band.</param>
/// <param name="SuccessiveLow">The lowest bit this scan brings.</param>
public sealed record JpegScan(IReadOnlyList<int> Components, int SpectralStart = 0, int SpectralEnd = 63, int SuccessiveHigh = 0, int SuccessiveLow = 0);

/// <summary>
/// Conditioning of the arithmetic coder (T.81 F.1.4.4.1.4 and F.1.4.4.2.1), stored in the file.
/// </summary>
/// <param name="DcLower">Differences of DC values up to 2^(DcLower - 1) count as none (L, 0 to <paramref name="DcUpper"/>).</param>
/// <param name="DcUpper">Differences above 2^DcUpper count as large (U, up to 15).</param>
/// <param name="AcSplit">The last coefficient, in zigzag order, that shares its statistics with the low ones (Kx, 1 to 63).</param>
public readonly record struct JpegArithmeticConditioning(int DcLower, int DcUpper, int AcSplit)
{
    /// <summary>The values of the standard, which every encoder uses: 0, 1, 5.</summary>
    public static JpegArithmeticConditioning Default => new(0, 1, 5);
}

/// <summary>Quantization tables: 64 steps, row by row from the DC value.</summary>
public static class JpegQuantTables
{
    /// <summary>T.81 Annex K's table for luminance (quality 50).</summary>
    public static int[] Luminance => RowByRow(JpegTables.StdLuminanceQuant);

    /// <summary>T.81 Annex K's table for chrominance (quality 50).</summary>
    public static int[] Chrominance => RowByRow(JpegTables.StdChrominanceQuant);

    /// <summary>A table scaled like libjpeg's quality setting does it: 50 leaves it as it is, 100 makes every step 1.</summary>
    /// <param name="table">64 steps in any order.</param>
    /// <param name="quality">1 to 100.</param>
    /// <param name="maximum">The largest step: 255 for files every decoder reads.</param>
    public static int[] Scaled(IReadOnlyList<int> table, int quality, int maximum = 255)
    {
        ArgumentNullException.ThrowIfNull(table);
        if (quality is < 1 or > 100) throw new ArgumentOutOfRangeException(nameof(quality), "Quality must be 1..100.");
        long scale = quality < 50 ? 5000 / quality : 200 - quality * 2;
        return table.Select(v => (int)Math.Clamp((v * scale + 50) / 100, 1, maximum)).ToArray();
    }

    /// <summary>Row by row from zigzag order.</summary>
    internal static int[] RowByRow(IReadOnlyList<int> zigzag)
    {
        var t = new int[64];
        for (int k = 0; k < 64; k++) t[JpegTables.ZigZag[k]] = zigzag[k];
        return t;
    }

    /// <summary>Zigzag order from row by row.</summary>
    internal static int[] ZigZag(IReadOnlyList<int> rows)
    {
        var t = new int[64];
        for (int k = 0; k < 64; k++) t[k] = rows[JpegTables.ZigZag[k]];
        return t;
    }
}

/// <summary>Options of <see cref="JpegEncoderGpu"/>.</summary>
public sealed record JpegEncodeOptions
{
    /// <summary>libjpeg quality 1..100 (scales the Annex K quantization tables). Default 90. Not used by lossless files and with <see cref="QuantTables"/>.</summary>
    public int Quality { get; init; } = 90;

    /// <summary>Another quality for the chrominance table (cjpeg's second -quality number); null = <see cref="Quality"/>.</summary>
    public int? ChromaQuality { get; init; }

    /// <summary>
    /// Keep the steps of the quality's tables at 255 at most, as a baseline file needs. False lets qualities below 25 go further (extended sequential files, SOF1).
    /// </summary>
    public bool BaselineQuantTables { get; init; } = true;

    /// <summary>
    /// One to four quantization tables of your own: 64 steps each, row by row from the DC value, 1 to 32767, used as they are (<see cref="JpegQuantTables.Scaled"/>
    /// applies a quality). Steps above 255 make an extended file.
    /// </summary>
    public IReadOnlyList<IReadOnlyList<int>>? QuantTables { get; init; }

    /// <summary>The number of the quantization table of each component; null = table 0, and table 1 (when there is one) for Cb and Cr.</summary>
    public IReadOnlyList<int>? QuantSlots { get; init; }

    /// <summary>Chroma subsampling. Default <see cref="JpegSubsampling.Yuv420"/>. RGB, CMYK and lossless files keep every sample (<see cref="JpegSubsampling.Gray"/> still makes them gray).</summary>
    public JpegSubsampling Subsampling { get; init; } = JpegSubsampling.Yuv420;

    /// <summary>
    /// Sampling factors of each component, 1 to 4 across and down, in place of <see cref="Subsampling"/> (cjpeg's -sample). Each factor has to divide the largest
    /// one, and a scan of several components takes at most 10 blocks.
    /// </summary>
    public IReadOnlyList<(int Horizontal, int Vertical)>? SamplingFactors { get; init; }

    /// <summary>Smooth the picture before it is stored, 1 to 100 (cjpeg's -smooth, meant for dithered pictures); 0 = not at all.</summary>
    public int Smoothing { get; init; }

    /// <summary>Layout of the input: 8 or 16 bits a channel.</summary>
    public PixelFormat InputFormat { get; init; } = PixelFormat.Rgba8;

    /// <summary>What the four channels of the input are.</summary>
    public JpegInputColors InputColors { get; init; } = JpegInputColors.Rgb;

    /// <summary>
    /// The input holds samples of <see cref="Precision"/> bits as they go into the file (0 to 2^Precision - 1; greater ones are held there), as
    /// <see cref="JpegDecodeOptions.NativeSamples"/> returns them. False: the input's full range is scaled to that of the file.
    /// </summary>
    public bool NativeSamples { get; init; }

    /// <summary>The colours of the file.</summary>
    public JpegFileColors Colors { get; init; } = JpegFileColors.Auto;

    /// <summary>Bits of a sample in the file: 8 or 12, in lossless files 2 to 16. Few programs read anything but 8.</summary>
    public int Precision { get; init; } = 8;

    /// <summary>
    /// Lossless file (T.81's process 14, SOF3): every sample comes back as it went in, unless <see cref="PointTransform"/> drops bits. RGB stays RGB. Medical and
    /// raw-photo software reads it, browsers do not. Needs atomics on the accelerator (no WebGL).
    /// </summary>
    public bool Lossless { get; init; }

    /// <summary>The predictor of a lossless file, 1 to 7: the sample to the left (1), above (2), above left (3), or a mix of them (4 to 7).</summary>
    public int Predictor { get; init; } = 1;

    /// <summary>The bits a lossless file leaves out at the bottom of each sample, 0 to <see cref="Precision"/> - 1.</summary>
    public int PointTransform { get; init; }

    /// <summary>
    /// Write a progressive file (libjpeg's default scan script: spectral selection and successive approximation, with
    /// per-scan optimized Huffman tables). Needs atomics on the accelerator, so it does not run on the WebGL backend.
    /// </summary>
    public bool Progressive { get; init; }

    /// <summary>
    /// Sequential files only: compute optimal Huffman tables for the image (a statistics pass, like Pillow's optimize=True)
    /// instead of the standard Annex K tables. Implied by <see cref="Progressive"/>, <see cref="Lossless"/> and 12 bits. Needs atomics (no WebGL).
    /// </summary>
    public bool OptimizeHuffman { get; init; }

    /// <summary>
    /// Arithmetic coding in place of Huffman coding (SOF9, progressive SOF10): files are about a tenth smaller. libjpeg-turbo and what is built on it read
    /// them, browsers do not.
    /// </summary>
    public bool Arithmetic { get; init; }

    /// <summary>Conditioning of the arithmetic coder for luminance (and everything else that uses table 0).</summary>
    public JpegArithmeticConditioning LuminanceConditioning { get; init; } = JpegArithmeticConditioning.Default;

    /// <summary>Conditioning of the arithmetic coder for Cb and Cr.</summary>
    public JpegArithmeticConditioning ChrominanceConditioning { get; init; } = JpegArithmeticConditioning.Default;

    /// <summary>
    /// A scan script of your own (cjpeg's -scans), at most 100 scans. It decides whether the file is sequential (all scans 0 to 63), progressive or lossless
    /// (predictors), whatever <see cref="Progressive"/> and <see cref="Lossless"/> say.
    /// </summary>
    public IReadOnlyList<JpegScan>? Scans { get; init; }

    /// <summary>MCUs between restart markers (0 = no restart markers). Independent segments are encoded by parallel GPU threads. A lossless file needs whole rows.</summary>
    public int RestartInterval { get; init; }

    /// <summary>Rows of MCUs between restart markers (cjpeg's -restart), in place of <see cref="RestartInterval"/>; 0 = not used. At most 65535 MCUs are left between two.</summary>
    public int RestartRows { get; init; }

    /// <summary>EXIF orientation 1..8 to embed as an APP1 segment (1 = write no EXIF segment). Not together with <see cref="Exif"/>.</summary>
    public int ExifOrientation { get; init; } = 1;

    /// <summary>EXIF data, from its TIFF header on ("II" or "MM"), at most 65527 bytes.</summary>
    public byte[]? Exif { get; init; }

    /// <summary>An XMP packet (UTF-8), at most 65504 bytes.</summary>
    public byte[]? Xmp { get; init; }

    /// <summary>
    /// A second XMP packet of any size, for what does not fit into <see cref="Xmp"/>, which has to name it: xmpNote:HasExtendedXMP with the MD5 digest of this packet (32
    /// hexadecimal digits). It takes several segments.
    /// </summary>
    public byte[]? ExtendedXmp { get; init; }

    /// <summary>Photoshop's image resources (a list of "8BIM" blocks, IPTC data among them); long ones take several segments.</summary>
    public byte[]? Photoshop { get; init; }

    /// <summary>An ICC profile, up to 16 707 345 bytes; long ones take several segments.</summary>
    public byte[]? IccProfile { get; init; }

    /// <summary>Comments (COM segments, UTF-8).</summary>
    public IReadOnlyList<string>? Comments { get; init; }

    /// <summary>Further segments after the ones above: the marker (0xE0 to 0xEF for APP0 to APP15, 0xFE for a comment) and up to 65533 bytes.</summary>
    public IReadOnlyList<(byte Marker, byte[] Data)>? ExtraSegments { get; init; }

    /// <summary>Pixel density in the JFIF header, 1 to 65535.</summary>
    public (int X, int Y) Density { get; init; } = (1, 1);

    /// <summary>Unit of <see cref="Density"/>.</summary>
    public JpegDensityUnit DensityUnit { get; init; } = JpegDensityUnit.AspectRatio;

    /// <summary>Write the JFIF header; null = for gray and YCbCr files, as libjpeg does.</summary>
    public bool? JfifHeader { get; init; }

    /// <summary>Write the Adobe marker, which says how the colours are stored; null = for RGB, CMYK and YCCK files, as libjpeg does.</summary>
    public bool? AdobeMarker { get; init; }

    /// <summary>
    /// These options with what another JPEG says besides its picture (<see cref="JpegDecoderGpu.ReadMetadataAsync(ReadOnlyMemory{byte})"/>), in place of the same options here: EXIF, XMP, the
    /// colour profile, Photoshop's resources, the comments and the pixel density.
    /// </summary>
    /// <param name="metadata">The other file's metadata.</param>
    /// <param name="upright">The pixels were turned as its EXIF orientation says (<see cref="JpegDecodeOptions.ApplyOrientation"/>): the EXIF block then says 1, so that no viewer turns them again.</param>
    public JpegEncodeOptions WithMetadata(JpegMetadata metadata, bool upright = false)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        byte[]? exif = metadata.Exif is { Length: >= 8 } e && (e[0], e[1]) is (0x49, 0x49) or (0x4D, 0x4D) ? metadata.Exif : null;   // damaged blocks stay behind
        if (exif != null && upright) exif = JpegMetadata.ExifWithOrientation(exif, 1);
        bool density = metadata.Density is { X: > 0, Y: > 0 };
        return this with
        {
            ExifOrientation = 1, Exif = exif, Xmp = metadata.Xmp, ExtendedXmp = metadata.ExtendedXmp, Photoshop = metadata.Photoshop, IccProfile = metadata.IccProfile,
            Comments = metadata.Comments, Density = density ? metadata.Density!.Value : Density, DensityUnit = density ? metadata.DensityUnit : DensityUnit,
        };
    }
}

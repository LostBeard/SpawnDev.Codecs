// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// WebP-specific facts and options that do not fit the format-neutral ImageInfo.

namespace SpawnDev.Codecs.Images.WebP;

/// <summary>Everything the RIFF container says about a WebP file, without decoding any pixels.</summary>
/// <param name="Info">The format-neutral facts (size, alpha, frame count, EXIF orientation).</param>
/// <param name="IsLossless">True when every image in the file is VP8L (an animation: every frame).</param>
/// <param name="IsExtended">True when the file has a VP8X chunk.</param>
/// <param name="HasIccProfile">True when an ICCP chunk is present.</param>
/// <param name="HasExif">True when an EXIF chunk is present.</param>
/// <param name="HasXmp">True when an XMP chunk is present.</param>
/// <param name="LoopCount">ANIM loop count (0 = forever; 0 for a still).</param>
/// <param name="BackgroundColor">ANIM background colour, bytes B, G, R, A read as a little-endian uint (0 for a still).
/// libwebp's animation decoder ignores it (the canvas starts transparent) and so does <see cref="WebPDecoderGpu"/>.</param>
public sealed record WebPFileInfo(
    ImageInfo Info, bool IsLossless, bool IsExtended, bool HasIccProfile, bool HasExif, bool HasXmp,
    int LoopCount, uint BackgroundColor);

/// <summary>The alpha plane (ALPH chunk) of a lossy WebP in managed memory: one byte per pixel, rows top to bottom.</summary>
/// <param name="Width">Plane width (the image or frame width).</param>
/// <param name="Height">Plane height.</param>
/// <param name="Alpha">Width x Height bytes.</param>
public sealed record WebPAlphaPlane(int Width, int Height, byte[] Alpha);

/// <summary>An alpha plane as a JS <see cref="Uint8Array"/> (browser). The caller disposes it; the bytes never entered the .NET heap.</summary>
[System.Runtime.Versioning.SupportedOSPlatform("browser")]
public sealed class WebPAlphaPlaneJS : IDisposable
{
    /// <summary>Plane width.</summary>
    public int Width { get; }
    /// <summary>Plane height.</summary>
    public int Height { get; }
    /// <summary>Width x Height bytes.</summary>
    public SpawnDev.SpawnJS.JSObjects.Uint8Array Alpha { get; }

    internal WebPAlphaPlaneJS(int width, int height, SpawnDev.SpawnJS.JSObjects.Uint8Array alpha)
    {
        Width = width; Height = height; Alpha = alpha;
    }

    /// <summary>Dispose the plane.</summary>
    public void Dispose() => Alpha.Dispose();
}

/// <summary>The ICCP / EXIF / XMP chunk payloads of a WebP file (small host blobs; null when absent).</summary>
public sealed record WebPMetadata(byte[]? IccProfile, byte[]? Exif, byte[]? Xmp);

/// <summary>Options of <see cref="WebPLosslessEncoderGpu"/>.</summary>
public class WebPEncodeOptions
{
    /// <summary>
    /// Effort 0..100 (default 75), the same meaning as libwebp's lossless quality: higher spends more work for a smaller file.
    /// 0..24: palette when the image has at most 256 colours, otherwise subtract green + predictor (5 candidate modes),
    /// LZ77 against the previous pixel / the row above / one hash candidate. 25..49: a longer hash chain, and an image with at
    /// most 256 colours also tries the palette with a predictor. 50..74: the encoder tries several ways to transform the image
    /// (none, green + predictor, + cross colour, palette, palette + predictor) and keeps the one that entropy-codes smallest, and
    /// also tries a colour cache. 75..100: all 14 predictor modes, longer hash chains and
    /// more colour cache sizes. A float, as libwebp's quality is: the libwebp-exact encoder (<see cref="Method"/> set) uses the
    /// value as given (fractions move its thresholds, as in libwebp); this library's own coder uses the integer part.
    /// </summary>
    public float Quality { get; set; } = 75;

    /// <summary>
    /// Preserve the RGB values of fully transparent pixels (default true). When false the encoder is free to replace them
    /// (it zeroes RGB under alpha 0, which compresses better), like libwebp without <c>exact</c>.
    /// </summary>
    public bool Exact { get; set; } = true;

    /// <summary>
    /// libwebp's compression method 0..6 (cwebp -m), or null (default) for this library's own lossless coder. When set (or
    /// <see cref="NearLossless"/> is below 100) the image is encoded by the libwebp 1.6.0-exact encoder with every libwebp
    /// lossless option: Quality is libwebp's quality, Method its method, Exact its exact flag, NearLossless its
    /// near_lossless, and the VP8L stream is byte-identical with libwebp's (cwebp -lossless -q Quality -m Method [-exact]
    /// [-near_lossless NearLossless]). Method 0 is the fastest, 6 the smallest.
    /// </summary>
    public int? Method { get; set; }

    /// <summary>
    /// libwebp's near_lossless 0..100 (default 100 = off): below 100 the pixels are pre-adjusted for better compression,
    /// lower values more strongly (cwebp -near_lossless). Below 100 the libwebp-exact encoder is used (see <see cref="Method"/>,
    /// whose default there is 4).
    /// </summary>
    public int NearLossless { get; set; } = 100;

    /// <summary>ICC colour profile written as an ICCP chunk (null = none).</summary>
    public byte[]? IccProfile { get; set; }

    /// <summary>EXIF data (TIFF structure, with or without the "Exif\0\0" prefix) written as an EXIF chunk (null = none).</summary>
    public byte[]? Exif { get; set; }

    /// <summary>XMP packet written as an XMP chunk (null = none).</summary>
    public byte[]? Xmp { get; set; }
}

/// <summary>The ALPH chunk's prediction filter: what each alpha sample is predicted from before it is entropy coded.</summary>
public enum WebPAlphaFilter
{
    /// <summary>No prediction.</summary>
    None = 0,
    /// <summary>The sample to the left (the first column from the sample above).</summary>
    Horizontal = 1,
    /// <summary>The sample above (the first row from the sample to the left).</summary>
    Vertical = 2,
    /// <summary>clip(left + above - aboveLeft).</summary>
    Gradient = 3,
    /// <summary>
    /// The accelerator picks: at effort 50 and above it encodes the plane with each of the four filters and keeps the smallest
    /// stream; below, a fast estimate of the residual cost chooses.
    /// </summary>
    Auto = 4,
    /// <summary>
    /// libwebp's default choice (alpha_filtering = 1, WEBP_FILTER_FAST): a plane of at most 16 distinct values is not
    /// filtered; otherwise libwebp's sampled estimate (WebPEstimateBestFilter) picks one filter, and the plane is also
    /// encoded unfiltered (the smaller stream is kept) when the effort level is above 3 or the plane has more than 192
    /// distinct values. The effort level is <see cref="WebPAlphaEncodeOptions.FilterEffort"/> (libwebp: the lossy method),
    /// or <see cref="WebPAlphaEncodeOptions.Quality"/> / 8 when that is null. One encode, at most two (the exact trial of
    /// <see cref="Auto"/> encodes four times and was smaller on every measured animation: the speed choice).
    /// </summary>
    Fast = 5,
}

/// <summary>Options of <see cref="WebPLosslessEncoderGpu.EncodeAlphaAsync(ILGPU.ArrayView1D{byte, ILGPU.Stride1D.Dense}, int, int, ILGPU.ArrayView1D{byte, ILGPU.Stride1D.Dense}, WebPAlphaEncodeOptions?)"/>.</summary>
public sealed class WebPAlphaEncodeOptions
{
    /// <summary>Effort 0..100 of the VP8L coder (default 75); same meaning as <see cref="WebPEncodeOptions.Quality"/>.</summary>
    public int Quality { get; set; } = 75;

    /// <summary>The prediction filter (default <see cref="WebPAlphaFilter.Auto"/>).</summary>
    public WebPAlphaFilter Filter { get; set; } = WebPAlphaFilter.Auto;

    /// <summary>
    /// With <see cref="WebPAlphaFilter.Auto"/> at effort 50 and above: true (default) encodes the plane with each of the four
    /// filters and keeps the smallest stream (five lossless encodes in all); false picks the filter from the fast residual
    /// estimate at any effort and encodes once, as libwebp's default (alpha_filtering = 1) does.
    /// </summary>
    public bool ExactFilterChoice { get; set; } = true;

    /// <summary>
    /// The effort level 0..6 of <see cref="WebPAlphaFilter.Fast"/>'s choice (libwebp's effort_level, the lossy encoder's
    /// method): above 3 the plane is also encoded unfiltered. Null = <see cref="Quality"/> / 8.
    /// </summary>
    public int? FilterEffort { get; set; }

    /// <summary>
    /// Compress the filtered plane with the lossless coder (default true; the plane is stored raw instead when that is not
    /// larger). False always stores it raw (compression method 0).
    /// </summary>
    public bool Compress { get; set; } = true;

    /// <summary>
    /// libwebp's effort level 0..6 (the lossy encoder's method, cwebp -m), or null (default) for this library's own coding.
    /// When set (or <see cref="AlphaQuality"/> is below 100) the plane is encoded by the libwebp 1.6.0-exact encoder and the
    /// payload is byte-identical with libwebp's: <see cref="Filter"/> None, Fast or Auto is its alpha_filtering 0 (none),
    /// 1 (fast) or 2 (best), <see cref="Compress"/> its alpha_compression, AlphaQuality its alpha_quality
    /// (<see cref="Quality"/> and the filter options of this library's coding do not apply). libwebp's own lossy encode with
    /// its default alpha options is Method = the lossy method, Filter = <see cref="WebPAlphaFilter.Fast"/>, AlphaQuality 100,
    /// Compress true.
    /// </summary>
    public int? Method { get; set; }

    /// <summary>
    /// libwebp's alpha_quality 0..100 (default 100 = lossless; cwebp -alpha_q): below 100 the plane's levels are quantized
    /// first (fewer levels at lower values), as libwebp does. Below 100 the libwebp-exact encoder is used (see
    /// <see cref="Method"/>, whose default there is 4).
    /// </summary>
    public int AlphaQuality { get; set; } = 100;
}

/// <summary>Options of the animated <see cref="WebPLosslessEncoderGpu"/> encode: <see cref="WebPEncodeOptions"/> apply to every frame.</summary>
public sealed class WebPAnimationEncodeOptions : WebPEncodeOptions
{
    /// <summary>How many times the animation plays (0 = forever, the default).</summary>
    public int LoopCount { get; set; }

    /// <summary>
    /// ANIM background colour, bytes B, G, R, A read as a little-endian uint (0xAARRGGBB; default 0). Advisory:
    /// libwebp's animation decoder starts from a transparent canvas and ignores it.
    /// </summary>
    public uint BackgroundColor { get; set; }
}

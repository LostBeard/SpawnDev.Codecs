// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

using SpawnDev.Codecs.Images.WebP;

namespace SpawnDev.Codecs.Images.WebP.Lossy;

/// <summary>libwebp's presets (WebPPreset): settings for a kind of picture, see <see cref="WebPLossyEncodeOptions.ForPreset"/>.</summary>
public enum WebPPreset
{
    /// <summary>libwebp's defaults.</summary>
    Default = 0,
    /// <summary>Digital picture, like a portrait or an indoor shot.</summary>
    Picture = 1,
    /// <summary>Outdoor photograph with natural light.</summary>
    Photo = 2,
    /// <summary>Hand or line drawing with high-contrast details.</summary>
    Drawing = 3,
    /// <summary>Small, colourful pictures.</summary>
    Icon = 4,
    /// <summary>Text.</summary>
    Text = 5,
}

/// <summary>Settings of the lossy encoder: libwebp's WebPConfig, with its defaults and its limits.</summary>
public sealed record WebPLossyEncodeOptions
{
    /// <summary>0..100 (libwebp's default 75; Pillow passes 80 unless told otherwise). With a target size or PSNR: where the search starts.</summary>
    public float Quality { get; init; } = 75f;

    /// <summary>
    /// libwebp method 0..6: 0..2 distortion-only decisions (fastest: 0), 3 and 4 (the default) rate-distortion decisions, 5
    /// trellis quantization of the chosen modes, 6 trellis quantization in every mode decision (slowest). Byte-identical
    /// with libwebp 1.6.0 for every method.
    /// </summary>
    public int Method { get; init; } = 4;

    /// <summary>Segments, 1..4 (libwebp `segments`): groups of macroblocks with a quantizer and a filter strength of their own.</summary>
    public int Segments { get; init; } = 4;

    /// <summary>
    /// 0..100 (libwebp `sns_strength`): how far the quantizers of the segments move apart, more bits where errors show and fewer
    /// where the picture hides them.
    /// </summary>
    public int SnsStrength { get; init; } = 50;

    /// <summary>
    /// libwebp `filter_strength` 0..100 (default 60): strength of the in-loop deblocking filter the decoder applies. 0 turns
    /// the filter off and writes VP8 profile 2, as libwebp does (WebPAnimEncoder uses 0 for frames it blends onto the canvas).
    /// </summary>
    public int FilterStrength { get; init; } = 60;

    /// <summary>0 (default) .. 7 (libwebp `filter_sharpness`): the higher, the less the filter touches inner edges.</summary>
    public int FilterSharpness { get; init; }

    /// <summary>True (default): the normal filter, chroma included. False: the simple one, luma only, faster to decode (libwebp `filter_type`).</summary>
    public bool StrongFilter { get; init; } = true;

    /// <summary>
    /// libwebp `autofilter`: each segment gets the filter strength whose result is most like the source (SSIM over the inner
    /// edges), tried around the strength it would have had. Costs one more pass over the coded picture.
    /// </summary>
    public bool AutoFilter { get; init; }

    /// <summary>
    /// 1 (default) .. 10 (libwebp `pass`): passes over the picture. Without a target every pass has the same quality and the later ones
    /// start with better probabilities; with a target each pass moves closer to it, so give it several (cwebp: 6).
    /// </summary>
    public int Passes { get; init; } = 1;

    /// <summary>Wanted size of the file in bytes, without the alpha plane and the metadata (libwebp `target_size`); 0 = none. Needs several <see cref="Passes"/>.</summary>
    public int TargetSize { get; init; }

    /// <summary>Wanted PSNR in dB (libwebp `target_PSNR`); 0 = none. Needs several <see cref="Passes"/>; <see cref="TargetSize"/> goes first.</summary>
    public float TargetPsnr { get; init; }

    /// <summary>0..100: no pass goes below this quality (libwebp `qmin`).</summary>
    public int MinQuality { get; init; }

    /// <summary>0..100: no pass goes above this quality (libwebp `qmax`).</summary>
    public int MaxQuality { get; init; } = 100;

    /// <summary>
    /// 1 (default), 2, 4 or 8 token partitions (libwebp `partitions`, there as a power of two), which a decoder can read in
    /// parallel. As in libwebp, methods 3 to 6 write more than one only with <see cref="LowMemory"/>.
    /// </summary>
    public int Partitions { get; init; } = 1;

    /// <summary>
    /// 0 (default) .. 100 (libwebp `partition_limit`): how much quality to give up so that the prediction modes stay below the
    /// format's 512 KB, which only very large pictures reach. 100: no 4x4 prediction at all.
    /// </summary>
    public int PartitionLimit { get; init; }

    /// <summary>A macroblock takes the segment most of its neighbours have (libwebp `preprocessing` 1).</summary>
    public bool SmoothSegments { get; init; }

    /// <summary>Noise in place of rounding when the colours are converted, against bands in smooth areas (libwebp `preprocessing` 2).</summary>
    public bool Dithering { get; init; }

    /// <summary>
    /// The slower colour conversion that keeps thin coloured lines sharp (libwebp `use_sharp_yuv`). Pictures under 4 pixels in one
    /// direction are converted as usual. Goes before <see cref="Dithering"/>.
    /// </summary>
    public bool SharpYuv { get; init; }

    /// <summary>The quality counts as in a JPEG encoder: files about as large as JPEG's at the same number (libwebp `emulate_jpeg_size`).</summary>
    public bool EmulateJpegSize { get; init; }

    /// <summary>
    /// libwebp `low_memory`: methods 3 to 6 code like 0 to 2, statistics first and the picture after, instead of keeping all tokens. The
    /// files differ (often a little larger); here it is a way to the same files and to several <see cref="Partitions"/>.
    /// </summary>
    public bool LowMemory { get; init; }

    /// <summary>Keep the RGB under fully transparent pixels (libwebp `exact`); false runs libwebp's transparent-area cleanup.</summary>
    public bool Exact { get; init; }

    /// <summary>
    /// How the ALPH chunk of a picture with transparency is coded (filter, compression, effort of the lossless coder). The
    /// alpha is always kept exactly (libwebp's alpha_quality 100). Null = <see cref="WebPAlphaEncodeOptions"/> defaults: the
    /// exact four-filter trial at effort 75, the smallest ALPH measured (2026-12-08: the WebP animation fixtures and
    /// SpawnGen's LTX clip, against libwebp's filter choice at effort 8 x method and at 75). For speed over size, pass
    /// <c>new WebPAlphaEncodeOptions { Filter = WebPAlphaFilter.Fast, FilterEffort = Method }</c> (libwebp's choice: one
    /// encode, at most two; with <c>Quality = 8 * Method</c> libwebp's effort too).
    /// </summary>
    public WebPAlphaEncodeOptions? Alpha { get; init; }

    /// <summary>ICC profile written as an ICCP chunk (null = none). Still images only.</summary>
    public byte[]? IccProfile { get; init; }

    /// <summary>
    /// EXIF chunk payload, written verbatim (null = none). Still images only. Pillow's still save strips an "Exif\0\0"
    /// prefix before libwebp sees the bytes: pass the stripped bytes for Pillow's file.
    /// </summary>
    public byte[]? Exif { get; init; }

    /// <summary>XMP packet written as an XMP chunk (null = none). Still images only.</summary>
    public byte[]? Xmp { get; init; }

    /// <summary>The settings of a libwebp preset (WebPConfigPreset) at a quality; change more with <c>with { ... }</c>.</summary>
    public static WebPLossyEncodeOptions ForPreset(WebPPreset preset, float quality = 75f)
    {
        var o = new WebPLossyEncodeOptions { Quality = quality };
        return preset switch
        {
            WebPPreset.Default => o,
            WebPPreset.Picture => o with { SnsStrength = 80, FilterSharpness = 4, FilterStrength = 35 },
            WebPPreset.Photo => o with { SnsStrength = 80, FilterSharpness = 3, FilterStrength = 30, Dithering = true },
            WebPPreset.Drawing => o with { SnsStrength = 25, FilterSharpness = 6, FilterStrength = 10 },
            WebPPreset.Icon => o with { SnsStrength = 0, FilterStrength = 0 },
            WebPPreset.Text => o with { SnsStrength = 0, FilterStrength = 0, Segments = 2 },
            _ => throw new ArgumentOutOfRangeException(nameof(preset)),
        };
    }

    /// <summary>WebPValidateConfig.</summary>
    internal void Validate()
    {
        static void Range(string name, double value, double min, double max)
        {
            if (!(value >= min && value <= max)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be {min}..{max}.");
        }
        Range(nameof(Quality), Quality, 0, 100);
        Range(nameof(Method), Method, 0, 6);
        Range(nameof(Segments), Segments, 1, 4);
        Range(nameof(SnsStrength), SnsStrength, 0, 100);
        Range(nameof(FilterStrength), FilterStrength, 0, 100);
        Range(nameof(FilterSharpness), FilterSharpness, 0, 7);
        Range(nameof(Passes), Passes, 1, 10);
        Range(nameof(TargetSize), TargetSize, 0, int.MaxValue);
        Range(nameof(TargetPsnr), TargetPsnr, 0, float.MaxValue);
        Range(nameof(MinQuality), MinQuality, 0, 100);
        Range(nameof(MaxQuality), MaxQuality, MinQuality, 100);
        Range(nameof(PartitionLimit), PartitionLimit, 0, 100);
        if (Partitions is not (1 or 2 or 4 or 8)) throw new ArgumentOutOfRangeException(nameof(Partitions), Partitions, "Partitions must be 1, 2, 4 or 8.");
    }

    /// <summary>WebPEncode: full noise at quality 0, half of it at 100.</summary>
    internal float DitheringAmplitude
    {
        get
        {
            if (!Dithering) return 0f;
            float x = Quality / 100f;
            float x2 = x * x;
            return 1.0f + (0.5f - 1.0f) * x2 * x2;
        }
    }

    /// <summary>VP8EncTokenLoop (methods 3 to 6 unless <see cref="LowMemory"/>); VP8EncLoop otherwise.</summary>
    internal bool UsesTokenLoop => Method >= 3 && !LowMemory;

    /// <summary>The partitions the file gets (libwebp: "doesn't work with multi-partition").</summary>
    internal int WrittenPartitions => UsesTokenLoop ? 1 : Partitions;

    /// <summary>MapConfigToTools' max_i4_header_bits: the bits one macroblock's 4x4 modes may take, 0 = no 4x4 prediction.</summary>
    internal int MaxI4HeaderBits
    {
        get
        {
            int limit = 100 - PartitionLimit;
            return 256 * 16 * 16 * (limit * limit) / (100 * 100);
        }
    }
}

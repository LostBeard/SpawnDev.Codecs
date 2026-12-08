// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0's lossless still-image
// encode (WebPEncode with config->lossless = 1), BSD licence, see NOTICE.md: src/enc/picture_csp_enc.c (Import for RGBA
// into ARGB, WebPPictureHasTransparency), src/enc/picture_tools_enc.c (WebPReplaceTransparentPixels, run by WebPEncode when
// !config->exact), src/enc/config_enc.c (WebPConfigLosslessPreset), src/enc/vp8l_enc.c (VP8LEncodeImage, WriteImageSize,
// WriteRealAlphaAndVersion, WriteImage, WriteRiffHeader) on top of the VP8LEncodeStream port (Vp8lEncoderReference) with
// thread_level 0. No metadata (no VP8X). The goal is the BYTE-IDENTICAL .webp file libwebp writes (cwebp -lossless).

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

/// <summary>CPU reference of libwebp's lossless WebP still encoder (bit-exact port of WebPEncode, lossless path).</summary>
public static class WebPLosslessEncoderReference
{
    private const int VP8L_MAGIC_BYTE = 0x2f;
    private const int VP8L_IMAGE_SIZE_BITS = 14;
    private const int VP8L_VERSION_BITS = 3;
    private const int VP8L_VERSION = 0;
    private const int WEBP_MAX_DIMENSION = 16383;

    // kLosslessPresets (config_enc.c): { method, quality } per level 0..9.
    private static readonly (int Method, float Quality)[] kLosslessPresets =
    {
        (0, 0), (1, 20), (2, 25), (3, 30), (3, 50), (4, 50), (4, 75), (4, 90), (5, 90), (6, 100),
    };

    /// <summary>WebPConfigLosslessPreset: the (method, quality) pair of lossless preset 'level' (0..9; cwebp -z).</summary>
    public static (int Method, float Quality) LosslessPreset(int level)
    {
        if (level < 0 || level > 9) throw new ArgumentOutOfRangeException(nameof(level));
        return kLosslessPresets[level];
    }

    /// <summary>
    /// The .webp file libwebp 1.6.0 writes for an RGBA picture with config->lossless = 1 (cwebp -lossless -q quality
    /// -m method [-exact] [-near_lossless n]; WebPConfigInit defaults otherwise, thread_level 0).
    /// </summary>
    /// <param name="rgba">width * height * 4 bytes, R G B A, row-major (WebPPictureImportRGBA).</param>
    /// <param name="width">Picture width (1..16383).</param>
    /// <param name="height">Picture height (1..16383).</param>
    /// <param name="quality">config->quality, 0..100.</param>
    /// <param name="method">config->method, 0..6.</param>
    /// <param name="exact">config->exact: keep the RGB under alpha 0 (otherwise WebPReplaceTransparentPixels zeroes it and the
    /// predictor clears it).</param>
    /// <param name="nearLossless">config->near_lossless, 0..100 (100 = off, the default).</param>
    public static byte[] Encode(byte[] rgba, int width, int height, float quality, int method, bool exact = false,
                                int nearLossless = 100)
    {
        if (width <= 0 || height <= 0 || width > WEBP_MAX_DIMENSION || height > WEBP_MAX_DIMENSION)
            throw new ArgumentException("bad picture size");
        if (rgba.Length < width * height * 4) throw new ArgumentException("rgba too small");
        if (quality < 0 || quality > 100) throw new ArgumentOutOfRangeException(nameof(quality));
        if (method < 0 || method > 6) throw new ArgumentOutOfRangeException(nameof(method));
        if (nearLossless < 0 || nearLossless > 100) throw new ArgumentOutOfRangeException(nameof(nearLossless));

        uint[] argb = ImportRgba(rgba, width, height);
        if (!exact) ReplaceTransparentPixels(argb, 0x000000);
        return EncodeImage(argb, width, height, quality, method, exact, nearLossless);
    }

    /// <summary>Import (picture_csp_enc.c) with import_alpha, use_argb: argb = a &lt;&lt; 24 | r &lt;&lt; 16 | g &lt;&lt; 8 | b.</summary>
    private static uint[] ImportRgba(byte[] rgba, int width, int height)
    {
        uint[] argb = new uint[width * height];
        for (int i = 0; i < width * height; ++i)
        {
            argb[i] = ((uint)rgba[4 * i + 3] << 24) | ((uint)rgba[4 * i + 0] << 16) | ((uint)rgba[4 * i + 1] << 8) |
                      rgba[4 * i + 2];
        }
        return argb;
    }

    /// <summary>WebPReplaceTransparentPixels (WebPAlphaReplace_C per row): every pixel with alpha 0 becomes 'color' with
    /// alpha 0.</summary>
    private static void ReplaceTransparentPixels(uint[] argb, uint color)
    {
        color &= 0xffffffu; // force alpha=0
        for (int i = 0; i < argb.Length; ++i)
        {
            if ((argb[i] >> 24) == 0) argb[i] = color;
        }
    }

    /// <summary>WebPPictureHasTransparency (ARGB picture): any alpha below 0xff.</summary>
    private static bool HasTransparency(uint[] argb)
    {
        for (int i = 0; i < argb.Length; ++i)
        {
            if ((argb[i] >> 24) != 0xff) return true;
        }
        return false;
    }

    /// <summary>VP8LEncodeImage.</summary>
    private static byte[] EncodeImage(uint[] argb, int width, int height, float quality, int method, bool exact, int nearLossless)
    {
        var bw = new Vp8lBitWriter();
        // WriteImageSize.
        bw.PutBits((uint)(width - 1), VP8L_IMAGE_SIZE_BITS);
        bw.PutBits((uint)(height - 1), VP8L_IMAGE_SIZE_BITS);
        // WriteRealAlphaAndVersion.
        bool hasAlpha = HasTransparency(argb);
        bw.PutBits(hasAlpha ? 1u : 0u, 1);
        bw.PutBits(VP8L_VERSION, VP8L_VERSION_BITS);
        // Encode main image stream.
        Vp8lEncoderReference.EncodeStream(quality, method, nearLossless, exact, width, height, argb, bw);
        return WriteImage(bw);
    }

    /// <summary>WriteImage + WriteRiffHeader: RIFF size, WEBP, VP8L chunk (signature byte + stream), pad byte.</summary>
    private static byte[] WriteImage(Vp8lBitWriter bw)
    {
        byte[] webpllData = bw.Finish();
        int webpllSize = webpllData.Length;
        int vp8lSize = 1 + webpllSize; // VP8L_SIGNATURE_SIZE
        int pad = vp8lSize & 1;
        int riffSize = 4 + 8 + vp8lSize + pad; // TAG_SIZE + CHUNK_HEADER_SIZE
        byte[] file = new byte[8 + riffSize];
        file[0] = (byte)'R'; file[1] = (byte)'I'; file[2] = (byte)'F'; file[3] = (byte)'F';
        PutLE32(file, 4, (uint)riffSize);
        file[8] = (byte)'W'; file[9] = (byte)'E'; file[10] = (byte)'B'; file[11] = (byte)'P';
        file[12] = (byte)'V'; file[13] = (byte)'P'; file[14] = (byte)'8'; file[15] = (byte)'L';
        PutLE32(file, 16, (uint)vp8lSize);
        file[20] = VP8L_MAGIC_BYTE;
        Array.Copy(webpllData, 0, file, 21, webpllSize);
        // the pad byte (if any) is already 0
        return file;
    }

    private static void PutLE32(byte[] b, int off, uint v)
    {
        b[off] = (byte)v;
        b[off + 1] = (byte)(v >> 8);
        b[off + 2] = (byte)(v >> 16);
        b[off + 3] = (byte)(v >> 24);
    }
}

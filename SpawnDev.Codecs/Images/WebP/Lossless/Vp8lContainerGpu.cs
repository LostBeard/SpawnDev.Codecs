// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's lossless still container on the accelerator (BSD, see NOTICE.md: src/enc/picture_csp_enc.c Import for
// RGBA into ARGB, WebPPictureHasTransparency; src/enc/picture_tools_enc.c WebPReplaceTransparentPixels (run by WebPEncode
// when !config->exact); src/enc/vp8l_enc.c WriteImage, WriteRiffHeader): the picture in, the .webp file out, assembled on
// the device so the host reads back only its length and bytes.

using ILGPU;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>The VP8L still's import and RIFF container as accelerator kernels.</summary>
internal static class Vp8lContainerGpu
{
    /// <summary>The .webp bytes before the VP8L stream: RIFF header (12), VP8L chunk header (8), the signature byte.</summary>
    public const int HeaderBytes = 21;

    /// <summary>
    /// RGBA bytes to libwebp's ARGB (one thread a pixel); without exact, a fully transparent pixel becomes 0x00000000
    /// (WebPReplaceTransparentPixels with color 0). flags[0] = 1 when some alpha is not 255 (WebPPictureHasTransparency;
    /// every store writes 1). flags[0] = 0 before.
    /// </summary>
    public static void ImportRgbaKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> argb, int exact, ArrayView<int> flags)
    {
        uint r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2], a = rgba[4 * i + 3];
        uint v = (a << 24) | (r << 16) | (g << 8) | b;
        if ((exact == 0) & (a == 0)) v = 0;
        argb[i] = (int)v;
        if (a != 0xff) flags[0] = 1;
    }

    /// <summary>
    /// WriteImage + WriteRiffHeader (one thread a 4-byte word of the output): "RIFF", riff size, "WEBP", "VP8L", chunk
    /// size, 0x2f, the stream (the writer's bytes), the pad byte; outLen[0] = the file's length. Launch over the output's
    /// words.
    /// </summary>
    /// <summary>
    /// The VP8L chunk's payload (signature byte + the bit writer's stream) at meta[PayloadStart] of WebPLosslessEncoderGpu's
    /// file layout (one thread per output word, launched over the output's capacity), for its FinalizeKernel to wrap
    /// (RIFF / VP8X / ICCP / EXIF / XMP): sets meta's PayloadLength, HasAlpha (the header's alpha_is_used bit) and Error
    /// when the payload and its pad byte do not fit.
    /// </summary>
    public static void PayloadKernel(Index1D k, ArrayView<int> words, ArrayView<int> state, [ExclusiveWordWrites] ArrayView<byte> output,
        ArrayView<int> meta)
    {
        int start = meta[WebPEncMeta.PayloadStart];
        int streamBytes = (state[Vp8lStoreGpu.SBitPos] + 7) >> 3;
        int payload = 1 + streamBytes;
        bool fits = (long)start + payload + 1 <= meta[WebPEncMeta.OutputCapacity];
        if (k == 0)
        {
            meta[WebPEncMeta.PayloadLength] = payload;
            meta[WebPEncMeta.HasAlpha] = (words[0] >> 28) & 1;
            if (!fits) meta[WebPEncMeta.Error] = 1;
        }
        if (!fits) return;
        for (int j = 0; j < 4; j++)
        {
            int at = 4 * k + j;
            int s = at - start;
            bool inside = (s >= 0) & (s < payload) & (at < output.IntLength);
            if (!inside) continue;
            int v = s == 0 ? 0x2f : (words[(s - 1) >> 2] >> (8 * ((s - 1) & 3))) & 0xff;
            output[at] = (byte)v;
        }
    }

    public static void RiffKernel(Index1D k, ArrayView<int> words, ArrayView<int> state, [ExclusiveWordWrites] ArrayView<byte> output,
        ArrayView<int> outLen)
    {
        int streamBytes = (state[Vp8lStoreGpu.SBitPos] + 7) >> 3;
        int vp8lSize = 1 + streamBytes;
        int pad = vp8lSize & 1;
        int riffSize = 4 + 8 + vp8lSize + pad;
        int total = 8 + riffSize;
        if (k == 0) outLen[0] = total;
        for (int j = 0; j < 4; j++)
        {
            int at = 4 * k + j;
            bool inside = (at < total) & (at < output.IntLength);
            if (!inside) continue;
            int v;
            if (at < 4) v = at == 0 ? 'R' : at == 1 ? 'I' : 'F';
            else if (at < 8) v = (riffSize >> (8 * (at - 4))) & 0xff;
            else if (at < 12) v = at == 8 ? 'W' : at == 9 ? 'E' : at == 10 ? 'B' : 'P';
            else if (at < 16) v = at == 12 ? 'V' : at == 13 ? 'P' : at == 14 ? '8' : 'L';
            else if (at < 20) v = (vp8lSize >> (8 * (at - 16))) & 0xff;
            else if (at == 20) v = 0x2f;
            else if (at < HeaderBytes + streamBytes)
            {
                int s = at - HeaderBytes;
                v = (words[s >> 2] >> (8 * (s & 3))) & 0xff;
            }
            else v = 0;   // the pad byte
            output[at] = (byte)v;
        }
    }

    /// <summary>A writer's bytes into output (one thread a 4-byte word); outLen[0] = their count. Launch over the output's words.</summary>
    public static void WriterBytesKernel(Index1D k, ArrayView<int> words, ArrayView<int> state, [ExclusiveWordWrites] ArrayView<byte> output,
        ArrayView<int> outLen)
    {
        int total = (state[Vp8lStoreGpu.SBitPos] + 7) >> 3;
        if (k == 0) outLen[0] = total;
        for (int j = 0; j < 4; j++)
        {
            int at = 4 * k + j;
            bool inside = (at < total) & (at < output.IntLength);
            if (inside) output[at] = (byte)((words[at >> 2] >> (8 * (at & 3))) & 0xff);
        }
    }
}

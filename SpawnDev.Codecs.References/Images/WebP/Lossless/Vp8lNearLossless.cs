// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). CPU reference port of libwebp 1.6.0's near-lossless image
// preprocessing, BSD licence, see NOTICE.md: src/enc/near_lossless_enc.c (FindClosestDiscretized, ClosestDiscretizedArgb,
// IsNear, IsSmooth, NearLossless, VP8ApplyNearLossless). The lossless encoder applies it to the picture when
// config->near_lossless < 100 and the crunch configuration uses neither a palette nor the predictor (the predictor
// quantizes its residuals itself, Vp8lPredictor).

namespace SpawnDev.Codecs.References.Images.WebP.Lossless;

internal static class Vp8lNearLossless
{
    private const int MIN_DIM_FOR_NEAR_LOSSLESS = 64;
    private const int MAX_LIMIT_BITS = 5;

    /// <summary>FindClosestDiscretized: a quantized up or down to a multiple of 1 &lt;&lt; bits (or 255), ties to even.</summary>
    private static uint FindClosestDiscretized(uint a, int bits)
    {
        uint mask = (1u << bits) - 1;
        uint biased = a + (mask >> 1) + ((a >> bits) & 1);
        if (biased > 0xff) return 0xff;
        return biased & ~mask;
    }

    /// <summary>ClosestDiscretizedArgb.</summary>
    private static uint ClosestDiscretizedArgb(uint a, int bits) =>
        (FindClosestDiscretized(a >> 24, bits) << 24) |
        (FindClosestDiscretized((a >> 16) & 0xff, bits) << 16) |
        (FindClosestDiscretized((a >> 8) & 0xff, bits) << 8) |
        FindClosestDiscretized(a & 0xff, bits);

    /// <summary>IsNear.</summary>
    private static bool IsNear(uint a, uint b, int limit)
    {
        for (int k = 0; k < 4; ++k)
        {
            int delta = (int)((a >> (k * 8)) & 0xff) - (int)((b >> (k * 8)) & 0xff);
            if (delta >= limit || delta <= -limit) return false;
        }
        return true;
    }

    /// <summary>IsSmooth: rows are offsets into the copy buffer.</summary>
    private static bool IsSmooth(uint[] buf, int prevRow, int currRow, int nextRow, int ix, int limit) =>
        IsNear(buf[currRow + ix], buf[currRow + ix - 1], limit) &&
        IsNear(buf[currRow + ix], buf[currRow + ix + 1], limit) &&
        IsNear(buf[currRow + ix], buf[prevRow + ix], limit) &&
        IsNear(buf[currRow + ix], buf[nextRow + ix], limit);

    /// <summary>NearLossless (near_lossless_enc.c). src and dst may be the same array (the C runs it in place for the
    /// later passes): the three-row copy buffer holds the source rows.</summary>
    private static void NearLossless(int xsize, int ysize, uint[] src, int srcOff, int stride, int limitBits, uint[] copyBuffer,
                                     uint[] dst, int dstOff)
    {
        int limit = 1 << limitBits;
        int prevRow = 0;
        int currRow = prevRow + xsize;
        int nextRow = currRow + xsize;
        Array.Copy(src, srcOff, copyBuffer, currRow, xsize);
        Array.Copy(src, srcOff + stride, copyBuffer, nextRow, xsize);

        for (int y = 0; y < ysize; ++y, srcOff += stride, dstOff += xsize)
        {
            if (y == 0 || y == ysize - 1)
            {
                Array.Copy(src, srcOff, dst, dstOff, xsize);
            }
            else
            {
                Array.Copy(src, srcOff + stride, copyBuffer, nextRow, xsize);
                dst[dstOff + 0] = src[srcOff + 0];
                dst[dstOff + xsize - 1] = src[srcOff + xsize - 1];
                for (int x = 1; x < xsize - 1; ++x)
                {
                    if (IsSmooth(copyBuffer, prevRow, currRow, nextRow, x, limit))
                    {
                        dst[dstOff + x] = copyBuffer[currRow + x];
                    }
                    else
                    {
                        dst[dstOff + x] = ClosestDiscretizedArgb(copyBuffer[currRow + x], limitBits);
                    }
                }
            }
            {
                // Three-way swap.
                int temp = prevRow;
                prevRow = currRow;
                currRow = nextRow;
                nextRow = temp;
            }
        }
    }

    /// <summary>VP8ApplyNearLossless: picture (argb, stride = xsize) to argbDst (xsize x ysize).</summary>
    public static void ApplyNearLossless(uint[] pictureArgb, int xsize, int ysize, int quality, uint[] argbDst)
    {
        int stride = xsize;
        uint[] copyBuffer = new uint[xsize * 3];
        int limitBits = Vp8lDsp.NearLosslessBits(quality);
        if (limitBits <= 0 || limitBits > MAX_LIMIT_BITS) throw new ArgumentOutOfRangeException(nameof(quality));
        // For small icon images, don't attempt to apply near-lossless compression.
        if ((xsize < MIN_DIM_FOR_NEAR_LOSSLESS && ysize < MIN_DIM_FOR_NEAR_LOSSLESS) || ysize < 3)
        {
            for (int i = 0; i < ysize; ++i) Array.Copy(pictureArgb, i * stride, argbDst, i * xsize, xsize);
            return;
        }

        NearLossless(xsize, ysize, pictureArgb, 0, stride, limitBits, copyBuffer, argbDst, 0);
        for (int i = limitBits - 1; i != 0; --i)
        {
            NearLossless(xsize, ysize, argbDst, 0, xsize, i, copyBuffer, argbDst, 0);
        }
    }
}

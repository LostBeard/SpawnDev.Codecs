// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's near-lossless picture preprocessing on the accelerator (BSD, see NOTICE.md: src/enc/near_lossless_enc.c
// VP8ApplyNearLossless, NearLossless, IsSmooth, IsNear, ClosestDiscretizedArgb, FindClosestDiscretized), as the CPU
// reference has it. The C runs its later passes in place, but its three-row copy buffer always holds the rows as they
// were before the pass: each pass is a function of the previous pass's picture alone, one thread a pixel here, the passes
// ping-ponging between two buffers (limit bits limitBits, then limitBits - 1 .. 1).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's near-lossless preprocessing as an accelerator kernel.</summary>
internal static class Vp8lNearLosslessGpu
{
    public const int MinDimForNearLossless = 64;

    private static uint FindClosestDiscretized(uint a, int bits)
    {
        uint mask = (1u << bits) - 1;
        uint biased = a + (mask >> 1) + ((a >> bits) & 1);
        if (biased > 0xff) return 0xff;
        return biased & ~mask;
    }

    private static uint ClosestDiscretizedArgb(uint a, int bits) =>
        (FindClosestDiscretized(a >> 24, bits) << 24) |
        (FindClosestDiscretized((a >> 16) & 0xff, bits) << 16) |
        (FindClosestDiscretized((a >> 8) & 0xff, bits) << 8) |
        FindClosestDiscretized(a & 0xff, bits);

    private static bool IsNear(uint a, uint b, int limit)
    {
        for (int k = 0; k < 4; ++k)
        {
            int delta = (int)((a >> (k * 8)) & 0xff) - (int)((b >> (k * 8)) & 0xff);
            if (delta >= limit || delta <= -limit) return false;
        }
        return true;
    }

    /// <summary>
    /// One NearLossless pass at limitBits, one thread a pixel: the border rows and columns (and pictures under 64 x 64 or
    /// under 3 rows, which libwebp leaves alone) copied, an inner pixel kept when its four neighbours are near, else
    /// quantized to the closest multiple of 1 &lt;&lt; limitBits.
    /// </summary>
    public static void PassKernel(Index1D i, ArrayView<int> src, ArrayView<int> dst, int xsize, int ysize, int limitBits,
        ArrayView<int> gate, int gateAt)
    {
        if (gate[gateAt] == 0) return;   // the crunch config does not use this step
        int y = i / xsize, x = i - y * xsize;
        uint p = (uint)src[i];
        bool keep = (xsize < MinDimForNearLossless && ysize < MinDimForNearLossless) || ysize < 3 ||
                    y == 0 || y == ysize - 1 || x == 0 || x == xsize - 1;
        if (!keep)
        {
            int limit = 1 << limitBits;
            keep = IsNear(p, (uint)src[i - 1], limit) && IsNear(p, (uint)src[i + 1], limit) &&
                   IsNear(p, (uint)src[i - xsize], limit) && IsNear(p, (uint)src[i + xsize], limit);
        }
        dst[i] = keep ? (int)p : (int)ClosestDiscretizedArgb(p, limitBits);
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What a BC6H block means, for the decoder and the encoder. A block has one region of 16 pixels with 16 steps between two
// endpoints or two regions (one of 32 partitions, the first 32 of BC7's) with 8 steps each; 14 modes share the 128 bits out
// differently, most of them with the other endpoints as differences to the first. The channels are not floats but the
// bit patterns of 16-bit floats taken as integers (with a sign where the format is signed), so equal steps are nearly equal ratios:
// endpoint -> 16 bits (Unquantize) -> between them ((64 - w) a + w b + 32) >> 6 -> times 31/64 or 31/32 (Finish), which
// ends at the largest finite float. The bits' places come from DirectXTex (Bc6hTables.g.cs).

using ILGPU;

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>The tables and the arithmetic of BC6H blocks.</summary>
internal static class Bc6hFormat
{
    // One int table for the decoder and the encoder.
    internal const int TMode = 0;                                       // the 14 modes, as Bc6hTables.Modes
    internal const int TCode = TMode + 14;                              // code (5 bits) -> mode, -1: reserved
    internal const int TRun = TCode + 32;                               // [mode][channel][RunStride]
    internal const int TMask = TRun + 14 * 3 * Bc6hTables.RunStride;    // [partition]: the pixels of the second region
    internal const int TAnchor = TMask + 32;                            // [partition]: the second region's first pixel, whose index has a bit less
    internal const int TWeight3 = TAnchor + 32;
    internal const int TWeight4 = TWeight3 + 8;
    internal const int TableInts = TWeight4 + 16;

    /// <summary>The largest finite 16-bit float as an integer.</summary>
    internal const int Largest = 0x7BFF;

    internal static int[] BuildTable()
    {
        var t = new int[TableInts];
        Bc6hTables.Modes.CopyTo(t, TMode);
        for (int i = 0; i < 32; i++) t[TCode + i] = -1;
        for (int m = 0; m < 14; m++) t[TCode + (Bc6hTables.Modes[m] & 31)] = m;
        Bc6hTables.Runs.CopyTo(t, TRun);
        for (int s = 0; s < 32; s++)
        {
            for (int p = 0; p < 16; p++) t[TMask + s] |= Bc7Tables.Partition2[s * 16 + p] << p;
            t[TAnchor + s] = Bc7Tables.Anchor2[s];
        }
        new[] { 0, 9, 18, 27, 37, 46, 55, 64 }.CopyTo(t, TWeight3);
        new[] { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 }.CopyTo(t, TWeight4);
        return t;
    }

    internal static bool HasTwoRegions(int mode) => ((mode >> 5) & 1) != 0;
    /// <summary>All endpoints but the first are differences to it.</summary>
    internal static bool HasDifferences(int mode) => ((mode >> 6) & 1) != 0;
    /// <summary>Bits of the first endpoint, and of every endpoint once the differences are added.</summary>
    internal static int BaseBits(int mode) => (mode >> 7) & 31;
    /// <summary>Bits of the other endpoints in the block.</summary>
    internal static int OtherBits(int mode, int channel) => (mode >> (12 + 4 * channel)) & 15;

    /// <summary>An endpoint of <paramref name="bits"/> bits spread over 16 (15 and a sign).</summary>
    internal static int Unquantize(int q, int bits, bool signed)
    {
        int most = signed ? (1 << (bits - 1)) - 1 : (1 << bits) - 1;
        int v = q < 0 ? -q : q;
        int u;
        if (bits >= 16) u = v;
        else if (v == 0) u = 0;
        else if (v >= most) u = signed ? 0x7FFF : 0xFFFF;
        else u = signed ? ((v << 15) + 0x4000) >> (bits - 1) : ((v << 16) + 0x8000) >> bits;
        return q < 0 ? -u : u;
    }

    /// <summary>The value <paramref name="weight"/> 64ths of the way between two unquantized endpoints, as the integer of a 16-bit float.</summary>
    internal static int Between(int a, int b, int weight, bool signed)
    {
        int v = (a * (64 - weight) + b * weight + 32) >> 6;
        if (signed) return v < 0 ? -((-v * 31) >> 5) : (v * 31) >> 5;
        return (v * 31) >> 6;
    }
}

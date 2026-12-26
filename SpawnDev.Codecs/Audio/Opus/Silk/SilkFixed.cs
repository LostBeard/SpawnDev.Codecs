// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// SILK's fixed point operations for kernels (libopus silk/macros.h, SigProc_FIX.h, Inlines.h, BSD): the same results as the reference's 64-bit forms, by
// 32-bit arithmetic only. WebGPU has no 64-bit integers of its own (ILGPU puts them together from pairs), and the quantizer does several of these for
// every sample, coefficient and state.

using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

/// <summary>SILK's fixed point operations, named as in libopus without the silk_ in front.</summary>
internal static class SilkFixed
{
    private const MethodImplOptions Inline = MethodImplOptions.AggressiveInlining;

    [MethodImpl(Inline)] public static int SMULBB(int a, int b) => (short)a * (short)b;
    [MethodImpl(Inline)] public static int SMLABB(int a, int b, int c) => a + (short)b * (short)c;
    // a * (short)b >> 16 for any a: the upper half exactly, the lower half with its own shift (65535 * 32768 fits 32 bits)
    [MethodImpl(Inline)] public static int SMULWB(int a, int b) => (a >> 16) * (short)b + (((a & 0xFFFF) * (short)b) >> 16);
    [MethodImpl(Inline)] public static int SMLAWB(int a, int b, int c) => a + (b >> 16) * (short)c + (((b & 0xFFFF) * (short)c) >> 16);
    [MethodImpl(Inline)] public static int SMULWT(int a, int b) => (a >> 16) * (b >> 16) + (((a & 0xFFFF) * (b >> 16)) >> 16);
    [MethodImpl(Inline)] public static int SMLAWT(int a, int b, int c) => a + SMULWT(b, c);
    // b = round(b / 65536) * 65536 + (short)b, so that a * b >> 16 is a times the first plus SMULWB of the second
    [MethodImpl(Inline)] public static int SMULWW(int a, int b) => SMULWB(a, b) + a * RSHIFT_ROUND(b, 16);
    [MethodImpl(Inline)] public static int SMLAWW(int a, int b, int c) => a + SMULWW(b, c);

    /// <summary>The upper 32 bits of a * b.</summary>
    public static int SMMUL(int a, int b)
    {
        int al = a & 0xFFFF, ah = a >> 16, bl = b & 0xFFFF, bh = b >> 16;
        int low = (int)(((uint)al * (uint)bl) >> 16);
        int m1 = ah * bl + low;
        int m2 = al * bh + (m1 & 0xFFFF);
        return ah * bh + (m1 >> 16) + (m2 >> 16);
    }

    [MethodImpl(Inline)] public static int RSHIFT_ROUND(int a, int shift) => shift == 1 ? (a >> 1) + (a & 1) : ((a >> (shift - 1)) + 1) >> 1;
    [MethodImpl(Inline)] public static int SAT16(int a) => a > 32767 ? 32767 : a < -32768 ? -32768 : a;
    [MethodImpl(Inline)] public static int IMIN(int a, int b) => a < b ? a : b;
    [MethodImpl(Inline)] public static int IMAX(int a, int b) => a > b ? a : b;
    [MethodImpl(Inline)] public static int IABS(int a) => a < 0 ? -a : a;
    /// <summary>silk_LIMIT: the two limits in either order.</summary>
    [MethodImpl(Inline)] public static int LIMIT(int a, int l1, int l2) => l1 > l2 ? IMIN(IMAX(a, l2), l1) : IMIN(IMAX(a, l1), l2);

    /// <summary>silk_ADD_SAT32.</summary>
    public static int ADD_SAT32(int a, int b)
    {
        int r = a + b;
        return ((a ^ r) & (b ^ r)) < 0 ? (a < 0 ? int.MinValue : int.MaxValue) : r;
    }

    /// <summary>silk_SUB_SAT32.</summary>
    public static int SUB_SAT32(int a, int b)
    {
        int r = a - b;
        return ((a ^ b) & (a ^ r)) < 0 ? (a < 0 ? int.MinValue : int.MaxValue) : r;
    }

    /// <summary>silk_ADD_POS_SAT32: two numbers that are not negative.</summary>
    [MethodImpl(Inline)] public static int ADD_POS_SAT32(int a, int b) => a + b < 0 ? int.MaxValue : a + b;

    /// <summary>silk_LSHIFT_SAT32: the limits are what fits before the shift, so a limited value ends in zeros.</summary>
    public static int LSHIFT_SAT32(int a, int shift)
    {
        int hi = int.MaxValue >> shift, lo = int.MinValue >> shift;
        return (a > hi ? hi : a < lo ? lo : a) << shift;
    }

    [MethodImpl(Inline)] public static int CLZ32(int a) => a == 0 ? 32 : System.Numerics.BitOperations.LeadingZeroCount((uint)a);

    /// <summary>silk_SQRT_APPROX.</summary>
    public static int SQRT_APPROX(int x)
    {
        if (x <= 0) return 0;
        int lz = CLZ32(x);
        // the 7 bits after the leading one: silk_ROR32(x, 24 - lz) & 0x7F
        int frac = (int)(((uint)x << lz) >> 24) & 0x7F;
        int y = (lz & 1) != 0 ? 32768 : 46214;
        y >>= lz >> 1;
        return SMLAWB(y, y, 213 * frac);
    }

    /// <summary>silk_DIV32_varQ: about (a &lt;&lt; Qres) / b.</summary>
    public static int DIV32_varQ(int a, int b, int qres)
    {
        int aHead = CLZ32(IABS(a)) - 1, bHead = CLZ32(IABS(b)) - 1;
        int aNrm = a << aHead, bNrm = b << bHead;
        int bInv = (int.MaxValue >> 2) / (bNrm >> 16);
        int result = SMULWB(aNrm, bInv);
        aNrm -= SMMUL(bNrm, result) << 3;
        result = SMLAWB(result, aNrm, bInv);
        int shift = 29 + aHead - bHead - qres;
        return shift < 0 ? LSHIFT_SAT32(result, -shift) : shift < 32 ? result >> shift : 0;
    }

    /// <summary>silk_INVERSE32_varQ: about (1 &lt;&lt; Qres) / b.</summary>
    public static int INVERSE32_varQ(int b, int qres)
    {
        int bHead = CLZ32(IABS(b)) - 1;
        int bNrm = b << bHead;
        int bInv = (int.MaxValue >> 2) / (bNrm >> 16);
        int result = bInv << 16;
        int err = ((1 << 29) - SMULWB(bNrm, bInv)) << 3;
        result = SMLAWW(result, err, bInv);
        int shift = 61 - bHead - qres;
        return shift <= 0 ? LSHIFT_SAT32(result, -shift) : shift < 32 ? result >> shift : 0;
    }

    /// <summary>silk_lin2log: about 128 * log2(x).</summary>
    public static int LIN2LOG(int x)
    {
        int lz = CLZ32(x);
        int frac = lz == 32 ? 0 : (int)(((uint)x << lz) >> 24) & 0x7F;
        return SMLAWB(frac, frac * (128 - frac), 179) + ((31 - lz) << 7);
    }

    /// <summary>silk_log2lin: about 2 ^ (x / 128).</summary>
    public static int LOG2LIN(int x)
    {
        if (x < 0) return 0;
        if (x >= 3967) return int.MaxValue;
        int y = 1 << (x >> 7), frac = x & 0x7F;
        int f = SMLAWB(frac, frac * (128 - frac), -174);
        return x < 2048 ? y + ((y * f) >> 7) : y + (y >> 7) * f;
    }

    /// <summary>The pseudo random numbers of the quantizer's dither (silk_RAND).</summary>
    [MethodImpl(Inline)] public static int RAND(int seed) => 907633515 + seed * 196314165;

    /// <summary>SILK_FIX_CONST, for constants of the host and for the compiler to fold.</summary>
    [MethodImpl(Inline)] public static int FixConst(double c, int q) => (int)(c * (1L << q) + 0.5);
}

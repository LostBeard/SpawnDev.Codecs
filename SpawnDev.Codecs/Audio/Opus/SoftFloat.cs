// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// IEEE 754 binary32 in integer arithmetic. A codec that has to make the same choices on every backend cannot use the accelerators' own floats for them: WebGPU and WebGL leave the
// rounding of divisions and square roots open and may fuse a product with a sum, and CUDA fuses too. These operations round to nearest, ties to even, denormals included, as a CPU does.
// There are no infinities and no NaNs: whoever uses this keeps the values in range.
//
// Unpacked, a number is m * 2^(e - 150) with m in [2^23, 2^24); before it is rounded, m * 2^(e - 157) with m in [2^30, 2^31), whose lowest bit also says whether anything was cut off.

using ILGPU;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.Audio.Opus;

/// <summary>A binary32 number whose operations are the same on every backend, bit for bit (see the file header).</summary>
internal readonly struct SoftFloat
{
    /// <summary>The number's bits, as an int so that it lies in a view of ints.</summary>
    public readonly int Bits;

    /// <summary>The number with these bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public SoftFloat(int bits) => Bits = bits;

    /// <summary>A constant.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator SoftFloat(float value) => new((int)Interop.FloatAsInt(value));

    /// <summary>An integer, rounded.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat From(int value)
    {
        uint a = value < 0 ? 0u - (uint)value : (uint)value;
        int zeros = BitOperations.LeadingZeroCount(a);
        uint m = zeros == 0 ? (a >> 1) | (a & 1) : a << ((zeros - 1) & 31);
        return Pack(value & int.MinValue, 158 - zeros, value == 0 ? 0 : m);
    }

    /// <summary>A fixed-point number with <paramref name="fraction"/> bits behind the point, rounded.</summary>
    public static SoftFloat From(long value, int fraction)
    {
        ulong a = value < 0 ? 0ul - (ulong)value : (ulong)value;
        uint high = (uint)(a >> 32);
        int zeros = high != 0 ? BitOperations.LeadingZeroCount(high) : 32 + BitOperations.LeadingZeroCount((uint)a);
        ulong top = zeros >= 64 ? 0 : a << zeros;
        uint m = (uint)(top >> 33) | ((top & 0x1FFFFFFFFul) != 0 ? 1u : 0u);
        return Pack(value < 0 ? int.MinValue : 0, 158 - zeros + 32 - fraction, m);
    }

    /// <summary>The integer without the part behind the point (a C cast).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int Truncated()
    {
        Unpack(Bits, out int e, out uint m);
        int right = 150 - e;
        uint v = right <= 0 ? m << (-right & 31) : right > 24 ? 0 : m >> (right & 31);
        return Bits < 0 ? -(int)v : (int)v;
    }

    /// <summary>The nearest integer, the even one of two (lrintf).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int Rounded()
    {
        Unpack(Bits, out int e, out uint m);
        int right = 150 - e;
        uint half = 1u << ((right - 1) & 31), odd = (m >> (right & 31)) & 1;
        uint v = right <= 0 ? m << (-right & 31) : right > 24 ? 0 : (m + half - 1 + odd) >> (right & 31);
        return Bits < 0 ? -(int)v : (int)v;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat operator -(SoftFloat a) => new(a.Bits ^ int.MinValue);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat Abs(SoftFloat a) => new(a.Bits & int.MaxValue);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat operator +(SoftFloat a, SoftFloat b)
    {
        // x is the greater one
        bool swap = (b.Bits & int.MaxValue) > (a.Bits & int.MaxValue);
        int x = swap ? b.Bits : a.Bits, y = swap ? a.Bits : b.Bits;
        Unpack(x, out int ex, out uint mx);
        Unpack(y, out int ey, out uint my);
        mx <<= 6;
        my <<= 6;
        int d = ex - ey;
        uint cut = d > 31 ? (my != 0 ? 1u : 0u) : (my >> (d & 31)) | ((my & ((1u << (d & 31)) - 1)) != 0 ? 1u : 0u);
        uint sum = (x ^ y) < 0 ? mx - cut : mx + cut;
        int zeros = BitOperations.LeadingZeroCount(sum);
        return Pack(sum == 0 ? x & y & int.MinValue : x & int.MinValue, ex + 2 - zeros, sum == 0 ? 0 : sum << ((zeros - 1) & 31));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat operator -(SoftFloat a, SoftFloat b) => a + new SoftFloat(b.Bits ^ int.MinValue);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat operator *(SoftFloat a, SoftFloat b)
    {
        Unpack(a.Bits, out int ea, out uint ma);
        Unpack(b.Bits, out int eb, out uint mb);
        ulong p = (ulong)ma * mb;
        int more = (int)(uint)(p >> 47);
        uint m = (uint)(p >> (16 + more)) | (((uint)p & ((0x10000u << more) - 1)) != 0 ? 1u : 0u);
        return Pack((a.Bits ^ b.Bits) & int.MinValue, ea + eb - 127 + more, m);
    }

    public static SoftFloat operator /(SoftFloat a, SoftFloat b)
    {
        Unpack(a.Bits, out int ea, out uint ma);
        Unpack(b.Bits, out int eb, out uint mb);
        int less = ma < mb ? 1 : 0;
        uint rest = ma << less, q = 0;
        for (int k = 0; k < 31; k++)
        {
            uint bit = rest >= mb ? 1u : 0u;
            rest = (rest - mb * bit) << 1;
            q = (q << 1) | bit;
        }
        return Pack((a.Bits ^ b.Bits) & int.MinValue, ea - eb + 127 - less, ma == 0 ? 0 : q | (rest != 0 ? 1u : 0u));
    }

    /// <summary>The square root of a number that is not negative.</summary>
    public static SoftFloat Sqrt(SoftFloat a)
    {
        Unpack(a.Bits, out int e, out uint m);
        // m * 2^(e - 150) with an even exponent and 53 or 54 bits
        int odd = ~e & 1;
        return m == 0 ? new SoftFloat(0) : Root((ulong)m << (29 + odd), (e - 150 - 29 - odd) / 2, false);
    }

    /// <summary>sqrt(1e-15 + a) with the sum and the root in binary64, rounded to binary32 after that; a is not negative.</summary>
    public static SoftFloat SqrtPlus1Em15(SoftFloat a)
    {
        const ulong M = 0x1203AF9EE75616ul;                                                   // 1e-15 = M * 2^-102
        const int E = -102;
        Unpack(a.Bits, out int ea, out uint ma);
        // both with 62 bits: x * 2^ex + y * 2^ey, x the greater
        ulong x = (ulong)ma << 38, y = M << 9;
        int ex = ea - 150 - 38, ey = E - 9;
        if (ma == 0 || ex < ey)
        {
            (x, y) = (y, x);
            (ex, ey) = (ey, ex);
        }
        int d = ex - ey;
        if (y != 0) x += d > 63 ? 1 : (y >> d) | ((y & ((1ul << d) - 1)) != 0 ? 1ul : 0ul);
        // to 53 bits, ties to even
        int cut = x >> 62 != 0 ? 10 : 9;
        ulong half = 1ul << (cut - 1);
        x = (x + half - 1 + ((x >> cut) & 1)) >> cut;
        ex += cut;
        int odd = ex & 1;
        return Root(x << odd, (ex - odd) / 2, true);
    }

    // The root of n * 4^e; n has 53 or 54 bits. fromDouble: rounded to 53 bits first, which makes a tie of what is next to one
    private static SoftFloat Root(ulong n, int e, bool fromDouble)
    {
        ulong rest = 0;
        uint root = 0;
        for (int k = 26; k >= 0; k--)
        {
            rest = (rest << 2) | ((n >> (2 * k)) & 3);
            ulong next = ((ulong)root << 2) | 1;
            ulong bit = rest >= next ? 1ul : 0ul;
            rest -= next * bit;
            root = (root << 1) | (uint)bit;
        }
        // 27 bits; the last three are to go
        uint inexact = rest != 0 ? 1u : 0u;
        if (fromDouble)
        {
            if ((root & 7) == 4 && rest <= 1) inexact = 0;
            if ((root & 7) == 3 && rest == 2ul * root)
            {
                root++;
                inexact = 0;
            }
        }
        return Pack(0, e + 157 - 4, (root << 4) | inexact);
    }

    /// <summary>The natural logarithm of a number above 0, as the C library's log in binary64 gives it, rounded to binary32.</summary>
    public static SoftFloat Log(SoftFloat a)
    {
        long log = Log(a.Bits, out int fraction);
        return From(log, fraction);
    }

    /// <summary>The logarithm to base 10, likewise.</summary>
    public static SoftFloat Log10(SoftFloat a)
    {
        const ulong Inverse = 0x6F2DEC549B9438CAul;                                           // 2^64 / ln 10
        long log = Log(a.Bits, out int fraction);
        long high = (long)MulHigh(log < 0 ? 0ul - (ulong)log : (ulong)log, Inverse);
        return From(log < 0 ? -high : high, fraction);
    }

    // ln(m * 2^k) = k ln 2 + 2 atanh((m - 1) / (m + 1)), m from sqrt(1/2) to sqrt(2): with 56 bits behind the point, or if k is 0 with as many as fit
    private static long Log(int bits, out int fraction)
    {
        Unpack(bits, out int e, out uint m);
        int k = e - 127;
        // m has 23 bits behind the point, in a scale where 1 is `one`
        uint one = 1u << 23;
        if (m > 11863283)                                                                     // sqrt(2)
        {
            one = 1u << 24;
            k++;
        }
        bool negative = m < one;
        uint num = negative ? one - m : m - one, den = m + one;
        // z = num / den with 63 bits behind the point and num as large as it gets, in two steps of 39 and 24 bits
        int up = BitOperations.LeadingZeroCount(num | 1) - 8;
        ulong n = (ulong)num << (39 + up), q = n / den, z = (q << 24) | (((n - q * den) << 24) / den);
        ulong square = MulHigh(z << 1, z << 1) >> (2 * up + 1);                               // 63 bits
        ulong sum = 0;
        for (int i = 14; i >= 0; i--) sum = (1ul << 63) / (ulong)(2 * i + 1) + (MulHigh(sum, square) << 1);
        ulong atanh = MulHigh(sum, z) << 1;                                                   // 63 + up bits; twice that with 62 + up
        long log = negative ? -(long)atanh : (long)atanh;
        fraction = k == 0 ? 62 + up : 56;
        return k == 0 ? log : k * 0x00B17217F7D1CF7Al + (log >> (6 + up));                    // ln 2 with 56 bits
    }

    // The upper 64 bits of a product
    private static ulong MulHigh(ulong a, ulong b)
    {
        ulong al = (uint)a, ah = a >> 32, bl = (uint)b, bh = b >> 32;
        ulong mid = ah * bl + ((al * bl) >> 32), mid2 = al * bh + (uint)mid;
        return ah * bh + (mid >> 32) + (mid2 >> 32);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool operator <(SoftFloat a, SoftFloat b) => Order(a.Bits) < Order(b.Bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool operator >(SoftFloat a, SoftFloat b) => Order(a.Bits) > Order(b.Bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool operator >=(SoftFloat a, SoftFloat b) => Order(a.Bits) >= Order(b.Bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool operator <=(SoftFloat a, SoftFloat b) => Order(a.Bits) <= Order(b.Bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat Min(SoftFloat a, SoftFloat b) => new(Order(a.Bits) < Order(b.Bits) ? a.Bits : b.Bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SoftFloat Max(SoftFloat a, SoftFloat b) => new(Order(a.Bits) > Order(b.Bits) ? a.Bits : b.Bits);

    // Ints in the order of the numbers; both zeroes are 0
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Order(int bits) => bits < 0 ? int.MinValue - bits : bits;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Unpack(int bits, out int e, out uint m)
    {
        uint fraction = (uint)bits & 0x7FFFFF;
        int exponent = (bits >> 23) & 0xFF;
        int up = BitOperations.LeadingZeroCount(fraction | 1) - 8;                            // for denormals
        m = exponent != 0 ? fraction | 0x800000 : fraction << (up & 31);
        e = exponent != 0 ? exponent : 1 - up;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static SoftFloat Pack(int sign, int e, uint m)
    {
        int down = e < 1 ? 1 - e : 0;
        uint cut = down > 31 ? (m != 0 ? 1u : 0u) : (m >> (down & 31)) | ((m & ((1u << (down & 31)) - 1)) != 0 ? 1u : 0u);
        uint rounded = (cut + 0x3F + ((cut >> 7) & 1)) >> 7;
        int exponent = e < 1 ? 0 : e - 1;
        return new SoftFloat(sign | (m == 0 ? 0 : (exponent << 23) + (int)rounded));
    }
}

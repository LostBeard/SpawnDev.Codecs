// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// binary32 arithmetic in kernels with the same last bit on every backend, for encoders whose choices hang on it.
//
// Every backend rounds a single product or sum correctly, but compilers may fuse a * b + c or regroup sums: each result goes through an exclusive or with a zero that no compiler
// knows. Quotients and square roots are only close on GPUs (a few units in the last place): the exact one is found from the remainder, which is small and so is known from its low
// 32 bits. SoftFloat (Audio/Opus) does all of it in integers, for code that needs more than normal numbers.

using ILGPU;
using ILGPU.Algorithms;
using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs;

internal static class ExactFloat
{
    /// <summary>The value; <paramref name="zero"/> is a zero that is only known when the kernel runs, such as <c>(uint)(width >> 31)</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Keep(float value, uint zero) => Interop.IntAsFloat(Interop.FloatAsInt(value) ^ zero);

    /// <summary>a * b, rounded once.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Mul(float a, float b, uint zero) => Keep(a * b, zero);

    /// <summary>a + b, rounded once.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Add(float a, float b, uint zero) => Keep(a + b, zero);

    /// <summary>a - b, rounded once.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sub(float a, float b, uint zero) => Keep(a - b, zero);

    /// <summary>a / b to the nearest (ties to even), for normal numbers whose quotient is a normal number.</summary>
    public static float Div(float a, float b)
    {
        uint x = Interop.FloatAsInt(a), y = Interop.FloatAsInt(b);
        uint m = (x & 0x7FFFFF) | 0x800000, n = (y & 0x7FFFFF) | 0x800000;
        bool large = m >= n;
        int shift = large ? 24 : 25;
        // 25 bits: 24 of the result and one to round by; the hardware's quotient is a few units off
        uint q = (uint)((float)m / (float)n * (large ? 16777216f : 33554432f));
        int rest = (int)((m << shift) - q * n), more = rest / (int)n;
        rest -= more * (int)n;
        if (rest < 0)
        {
            rest += (int)n;
            more--;
        }
        q = (uint)((int)q + more);
        uint half = q >> 1;
        if (((q & 1) != 0) & ((rest != 0) | ((half & 1) != 0))) half++;
        int exponent = (int)((x >> 23) & 255) - (int)((y >> 23) & 255) + (large ? 127 : 126);
        return Interop.IntAsFloat(((x ^ y) & 0x80000000) | ((uint)(exponent << 23) + half - 0x800000));
    }

    /// <summary>The square root of a positive normal number, to the nearest.</summary>
    public static float Sqrt(float a)
    {
        uint x = Interop.FloatAsInt(a), m = (x & 0x7FFFFF) | 0x800000;
        int exponent = (int)(x >> 23) - 127;
        if ((exponent & 1) != 0)
        {
            m <<= 1;
            exponent--;
        }
        // the root of m * 2^25 has 25 bits, one of them to round by; the hardware's is a few units off
        int root = (int)XMath.Sqrt((float)m * 33554432f), rest = (int)((m << 25) - (uint)root * (uint)root);
        while (rest < 0)
        {
            root--;
            rest += 2 * root + 1;
        }
        while (rest > 2 * root)
        {
            rest -= 2 * root + 1;
            root++;
        }
        return Interop.IntAsFloat((uint)(((exponent >> 1) + 127) << 23) + (uint)((root >> 1) + (root & 1)) - 0x800000);
    }

    /// <summary>An integer below 2^63 as the nearest float (ties to even).</summary>
    public static float FromLong(ulong value)
    {
        uint high = (uint)(value >> 32), low = (uint)value;
        int bits = high != 0 ? 64 - LeadingZeros(high) : 32 - LeadingZeros(low), shift = bits - 24;
        if (shift <= 0) return low;
        uint m = (uint)(value >> shift);
        ulong rest = value - ((ulong)m << shift), half = 1UL << (shift - 1);
        if ((rest > half) | ((rest == half) & ((m & 1) != 0))) m++;
        // m may be 2^24 now, which the sum of exponent and mantissa takes care of
        return Interop.IntAsFloat((uint)((shift + 150) << 23) + m - 0x800000);
    }

    /// <summary>A float that is not negative and below 2^63, cut to an integer.</summary>
    public static ulong ToLong(float value)
    {
        uint x = Interop.FloatAsInt(value);
        int shift = (int)(x >> 23) - 150;
        ulong m = (x & 0x7FFFFF) | 0x800000;
        ulong result = 0;
        if (shift >= 0) result = m << shift;
        else if (shift > -24) result = m >> -shift;
        return result;
    }

    /// <summary>
    /// (ulong)((double)value * factor + 0.5) as binary64 gives it, without needing binary64: <paramref name="value"/> below 2^39, <paramref name="factor"/> from 2^-10 to 2^10.
    /// </summary>
    public static ulong TimesRounded(ulong value, float factor)
    {
        uint x = Interop.FloatAsInt(factor);
        ulong product = value * ((x & 0x7FFFFF) | 0x800000);
        // the product as a double: 53 bits, ties to even
        uint high = (uint)(product >> 32);
        int over = high != 0 ? 11 - LeadingZeros(high) : 0;
        if (over > 0)
        {
            ulong kept = product >> over, rest = product - (kept << over), half = 1UL << (over - 1);
            if ((rest > half) | ((rest == half) & ((kept & 1) != 0))) kept++;
            product = kept << over;
        }
        // the sum with a half has room for all its bits, or loses some that cannot reach the integer
        int shift = 150 - (int)(x >> 23);
        return (product + (1UL << (shift - 1))) >> shift;
    }

    private static int LeadingZeros(uint value)
    {
        int count = 0;
        if (value < 0x10000)
        {
            count = 16;
            value <<= 16;
        }
        if (value < 0x1000000)
        {
            count += 8;
            value <<= 8;
        }
        if (value < 0x10000000)
        {
            count += 4;
            value <<= 4;
        }
        if (value < 0x40000000)
        {
            count += 2;
            value <<= 2;
        }
        return value < 0x80000000 ? count + 1 : count;
    }
}

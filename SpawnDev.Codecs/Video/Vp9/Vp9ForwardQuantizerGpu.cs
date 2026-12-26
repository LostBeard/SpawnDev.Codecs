// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP9 forward quantizer, GPU-callable form for in-kernel reuse.
// Bit-exact mirror of Vp9ForwardQuantizer.QuantizeBlock.
//
// Naive truncation-toward-zero quantizer with rounding-half-up:
//   coefs[0] uses the DC dequantizer value
//   coefs[1..N-1] uses the AC dequantizer value
//   value /= q (positive) or -((-value) /= q) (negative)
//
// Production VP9 encoders use rate-distortion-optimized quantization;
// this is the v1 floor and exists so the upcoming
// Vp9FrameSequentialEncodeKernel can quantize a per-block coefficient
// vector inline.
//
// The integer division here uses positive divisors only (dcQ / acQ
// are derived from the 256-entry DC/AC quantizer tables which start
// at 4, so always > 0). The numerator can be negative; the explicit
// sign extraction keeps the result truncate-toward-zero on every
// ILGPU backend (see feedback_ilgpu_int_div_two_breaks_on_negatives
// for why we never trust the implicit signed-int division
// semantics).

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>
/// GPU-callable VP9 forward quantizer helper. Bit-exact mirror of
/// <see cref="Vp9ForwardQuantizer"/> for in-kernel use.
/// </summary>
public static class Vp9ForwardQuantizerGpu
{
    /// <summary>
    /// Quantize a coefficient block in place. Reads
    /// <paramref name="count"/> ints starting at
    /// <paramref name="coefBase"/> in <paramref name="coefs"/>;
    /// scan position 0 uses <paramref name="dcQ"/>; positions 1..N-1
    /// use <paramref name="acQ"/>.
    /// </summary>
    public static void QuantizeBlock(
        ArrayView<int> coefs, long coefBase, int count,
        int dcQ, int acQ)
    {
        coefs[coefBase] = RoundedDivide(coefs[coefBase], dcQ);
        for (int i = 1; i < count; i++)
            coefs[coefBase + i] = RoundedDivide(coefs[coefBase + i], acQ);
    }

    /// <summary>
    /// Quantize with a dead zone (libvpx's vp9_quantize_b shape): a coefficient whose magnitude is below
    /// <paramref name="zbinQ7"/> / 128 of its step becomes zero; the others are
    /// (magnitude + step * <paramref name="roundQ7"/> / 128) / step, with the sign put back. zbinQ7 = roundQ7 = 64
    /// is <see cref="QuantizeBlock"/> exactly (round to nearest). libvpx: zbin 80 to 84, round 48.
    /// </summary>
    public static void QuantizeBlockDeadZone(
        ArrayView<int> coefs, long coefBase, int count,
        int dcQ, int acQ, int zbinQ7, int roundQ7)
    {
        for (int i = 0; i < count; i++)
        {
            int v = coefs[coefBase + i];
            int level = LevelOf(v < 0 ? -v : v, i == 0 ? dcQ : acQ, zbinQ7, roundQ7);
            coefs[coefBase + i] = v < 0 ? -level : level;
        }
    }

    /// <summary>
    /// The level of a coefficient of this <paramref name="magnitude"/> with step <paramref name="q"/>, as <see cref="QuantizeBlockDeadZone"/> makes it. One
    /// less where the rounded up level's coefficient would not fit 16 bits: VP9 requires that it does, and decoders that keep 16 bits would read another number.
    /// <paramref name="limit"/>: the largest level * step; 65535 at 32x32, where a coefficient is half of that; more with samples above 8 bits (<see cref="Vp9EncodeCost.Levels"/>).
    /// </summary>
    internal static int LevelOf(int magnitude, int q, int zbinQ7, int roundQ7, int limit = 32767)
    {
        int level = 0;
        if (magnitude * 128 >= zbinQ7 * q) level = (magnitude + ((roundQ7 * q) >> 7)) / q;
        if (level * q > limit) level--;
        return level;
    }

    /// <summary>
    /// Round-half-up signed integer division. Mirrors C#
    /// <c>(value + divisor/2) / divisor</c> for positive values and
    /// <c>-(((-value) + divisor/2) / divisor)</c> for negatives, one step closer to zero where the
    /// dequantized value would not fit 16 bits (<see cref="LevelOf"/>).
    /// Caller guarantees <paramref name="divisor"/> &gt; 0.
    /// </summary>
    private static int RoundedDivide(int value, int divisor)
    {
        int level = LevelOf(value < 0 ? -value : value, divisor, 64, 64);
        return value < 0 ? -level : level;
    }
}

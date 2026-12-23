// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The bool decisions of a VP8 first partition as data: what the encoder's kernels decide to write, before the bool encoder writes it.
// A kernel that calls the bool encoder at every syntax element holds a copy of it for each (a shader compiler inlines every call): the
// frame kernel had about a hundred, 63,000 lines of WGSL. The kernels that know the syntax put decisions here, every macroblock at
// once, and one loop with one call writes them.

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>
/// A list of bool decisions in regions: 0 the frame header's, 1 + mb a macroblock's. A region starts with its number of decisions, then
/// each as probability * 2 + bit; a probability from <see cref="Adaptive"/> on is the number of one the frame may still change (its intra modes' and vectors').
/// </summary>
internal static class Vp8DecisionList
{
    /// <summary>The header's region: at most 10,036 decisions (1056 coefficient updates of a flag and 8 bits, 38 vector updates of a flag and 7, about 230 others).</summary>
    public const int HeaderStride = 10240;
    /// <summary>
    /// A macroblock's region: at most 445 decisions (SPLITMV in sixteen partitions: 3 sub_mv_ref bits and two vector components of 12
    /// each; 13 before them). B_PRED's sixteen modes of up to 7 are fewer.
    /// </summary>
    public const int MacroblockStride = 448;

    /// <summary>The shorts the list of a picture takes.</summary>
    public static long Length(int macroblocks) => HeaderStride + (long)macroblocks * MacroblockStride;

    /// <summary>Where a region starts.</summary>
    public static long At(int region) => region == 0 ? 0 : HeaderStride + (region - 1L) * MacroblockStride;

    /// <summary>One bool with the probability (1 .. 255) of a 0.</summary>
    public static void Put(ArrayView<short> list, ref long pos, int bit, int probability)
    {
        list[pos] = (short)(probability * 2 + (bit != 0 ? 1 : 0));
        pos++;
    }

    /// <summary>From here on a decision's probability is Adaptive + its slot in <see cref="Vp8InterEncodeKernels.ModeProbsAt"/>.</summary>
    public const int Adaptive = 256;

    /// <summary>One bool with the adaptive probability in <paramref name="slot"/>: known when the frame's decisions are counted, looked up when they are coded.</summary>
    public static void PutAdaptive(ArrayView<short> list, ref long pos, int bit, int slot) => Put(list, ref pos, bit, Adaptive + slot);

    /// <summary>The low <paramref name="bits"/> bits of <paramref name="data"/>, the highest first, each at an even probability.</summary>
    public static void PutValue(ArrayView<short> list, ref long pos, int data, int bits)
    {
        for (int b = bits - 1; b >= 0; b--) Put(list, ref pos, (data >> b) & 1, 128);
    }
}

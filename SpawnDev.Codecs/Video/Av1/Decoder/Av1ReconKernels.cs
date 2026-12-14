// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 reconstruction kernels (Plans/PLAN-AV1-Decoder.md, phase 3). The inverse transforms do not depend on any pixel, so
// they run for every transform block of the frame at once (this kernel), turning each coded block's coefficients into its
// residual in place (Av1Itx); the intra prediction + residual add then runs in decode order per tile.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1ReconKernels
{
    /// <summary>Threads of the inverse transform launch (grid-stride over the records): scratch = Threads * Av1Itx.ScratchInts.</summary>
    public const int ItxThreads = 16384;

    /// <summary>
    /// Inverse transform of every coded transform block (grid-stride over <paramref name="count"/> records): the residual,
    /// in place of the coefficients (Av1TxRec: SizeType valid + nonzero; lossless: the 4x4 Walsh-Hadamard).
    /// </summary>
    public static void InverseTransformKernel(
        Index1D thread, ArrayView<int> txr, ArrayView<int> coef, ArrayView<int> tab, ArrayView<int> scratch, int count, int bd)
    {
        int sAt = thread * Av1Itx.ScratchInts;
        for (int k = thread; k < count; k += ItxThreads)
        {
            int st = txr[k * Av1TxRec.Stride + Av1TxRec.SizeType];
            if ((st & Av1TxRec.Valid) == 0 || (st & Av1TxRec.NonZero) == 0) continue;
            int at = txr[k * Av1TxRec.Stride + Av1TxRec.Eob];
            int tx = st & 31, type = (st >> 8) & 15;
            if ((st & Av1TxRec.Lossless) != 0)
            {
                Av1Itx.Iwht4x4(coef, at);
                continue;
            }
            int w = tab[Av1Tables.TxSizeWide + tx], h = tab[Av1Tables.TxSizeHigh + tx];
            Av1Itx.Inverse2d(coef, at, tx, w, h, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type], bd, scratch, sAt);
        }
    }
}

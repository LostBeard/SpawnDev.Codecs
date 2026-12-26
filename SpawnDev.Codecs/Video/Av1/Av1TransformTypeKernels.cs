// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks: which transform type. A block of 8x8, 16x8 or 8x16 may have any of the sixteen (DCT, ADST, flipped ADST or none, each way), one of 16x16
// twelve of them. Before the
// residual pass (Av1InterEncodeKernels.TypedResidualKernel) every type is tried on what the prediction leaves over, chroma too, which has luma's type: the forward transform, the quantizer (with InterTrim the levels that stay, as in that pass), the squared error it
// leaves, and the symbols' prices with the probabilities the frame starts from (Av1LargeTransformKernels.Coefficients, the walk that writes them). The contexts, which are the
// neighbours' coefficients, are not known yet: a transform as large as its block has one context for its first symbol anyway, and the sign of the first coefficient that of no neighbours.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The pass that chooses the inter blocks' transform types (see the file header).</summary>
internal static class Av1TransformTypeKernels
{
    /// <summary>args.Modes: the levels are those that are worth their bits (<see cref="Av1InterEncodeKernels.Trim"/>), as in the residual pass behind this one.</summary>
    internal const int WithTrim = 1;

    /// <summary>In a thread's transform ints: the coefficients before the quantizer.</summary>
    private const int KeptAt = 2 * 256;

    /// <summary>
    /// Thread = block, from args.Start on, as Av1DropKernels has them; its type to the mode info of its first cell. <paramref name="prediction"/>: the frame's.
    /// <paramref name="ints"/>, <paramref name="shorts"/>, <paramref name="levels"/>: scratch, Av1FrameSequentialEncodeKernel's XfIntLength, XfShortLength and LevelsLength a thread.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> src, ArrayView<int> prediction, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> ints,
        ArrayView<short> shorts, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        if (!Av1DropKernels.Locate(mi, p, args.Start + i, out int miRow, out int miCol, out int w4, out int h4)) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.QIndex], false);
        p = args.P;
        int log4 = w4 < h4 ? w4 >> 1 : h4 >> 1;   // the largest square in it
        int planes = Av1InterEncodeKernels.HasChroma(p, Av1InterEncodeKernels.BlockOf(w4, h4), miRow, miCol) ? Av1InterEncodeKernels.Planes(p) : 1;
        var work = ints.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        var residual = shorts.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        int set = Av1LargeTransformKernels.TypeSet(tab, true, true, log4), types = tab[Av1Tables.NumExtTxSet + set], best = 0;
        long least = long.MaxValue;
        for (int k = 0; k < types; k++)
        {
            int type = tab[Av1Tables.ExtTxInv + set * 16 + k];
            long cost = 0;
            for (int plane = 0; plane < planes; plane++)
            {
                if (cost <= least)   // chroma only where luma alone does not cost more already
                {
                    int w = Av1InterEncodeKernels.PlaneSize(w4, Av1InterEncodeKernels.SsX(p, plane)), h = Av1InterEncodeKernels.PlaneSize(h4, Av1InterEncodeKernels.SsY(p, plane)), n = w * h, any = 0;
                    Av1InterEncodeKernels.Residual(src, prediction, residual, miRow, miCol, plane, w, h, p, out _);
                    Av1ForwardTypedGpu.Forward2d(residual, work, 0, n, 2 * n, w, h, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type]);
                    Av1InterEncodeKernels.ThroughMatrix(work, tab, Av1InterEncodeKernels.MatrixOf(p, tab, plane, w, h, type), w, h);
                    var q = Av1InterEncodeKernels.OfPlane(args, plane);
                    for (int c = 0; c < n; c++) work[KeptAt + c] = work[c];
                    if ((args.Modes & WithTrim) != 0) Av1InterEncodeKernels.QuantizeTrimmed(work, w, h, q.QDc, q.QAc, q.Lambda, args.DeadZone, 0);
                    else Av1ForwardQuantizerGpu.QuantizeBlockDeadZone(work, 0, n, q.QDc, q.QAc, args.DeadZone);
                    long left = 0, energy = 0;
                    for (int c = 0; c < n; c++)
                    {
                        long v = work[KeptAt + c], e = v - (long)work[c] * (c == 0 ? q.QDc : q.QAc);
                        energy += v * v;
                        left += e * e;
                        any |= work[c];
                    }
                    int context = plane == 0 ? 0 : 7, price = 0;   // chroma between blocks without any
                    Av1LargeTransformKernels.Coefficients<Av1SymbolPrice>(tab, work, 0, true, prices, 0, ref price, 0, scratch, w, h, plane, context, 0,
                        plane == 0 ? Av1LargeTransformKernels.TypeEntry(tab, true, true, log4, type, 0) : 0, type);
                    long with = left + Av1LargeTransformKernels.Worth(q.Lambda, price), without = energy + Av1LargeTransformKernels.Worth(q.Lambda, Av1SymbolPrice.Of(prices,
                        Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.TxbSkipCdf + (Av1LargeTransformKernels.SizeContext(w, h) * Av1KeyframeConstantsGpu.TxbSkipContexts + context) * 3, 2)));
                    // luma without levels cannot say a type: that is DCT_DCT's case alone, and with another luma keeps its levels (Av1DropKernels)
                    cost += plane == 0 & type != 0 ? any != 0 ? with : long.MaxValue / 2
                        : Av1InterEncodeKernels.Weighed(with < without ? with : without, Av1InterEncodeKernels.WeightOf(p, plane));
                }
            }
            if (cost < least | (cost == least & type == 0)) { least = cost; best = type; }
        }
        mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.TxType] = best;
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks: which transform blocks keep their coefficients. After the residual pass (Av1InterEncodeKernels.ResidualKernel), which codes every
// coefficient that does not round to zero, and before anything looks at the blocks' contexts:
//   1. Gains (thread = a plane of a block): the squared error its coefficients take away.
//   2. Choice (thread = block): a plane keeps them if that is worth more than their symbols cost, with the probabilities the frame starts from
//      (Av1LargeTransformKernels.Coefficients, the walk that writes them); and the block any at all only if they are worth more than its skip flag, with which no
//      plane has a symbol. The contexts are the neighbours' as the residual pass left them, so every backend decides alike, in any order.
//   3. Apply (thread = a plane of a block): the others get their prediction back and no coefficients.
// A pass of its own, not a part of the residual kernel: the time WebGPU takes to build a pipeline grows faster than the shader.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The passes that leave out coefficients of AV1 inter blocks which are not worth their bits (see the file header).</summary>
internal static class Av1DropKernels
{
    /// <summary>
    /// Block number <paramref name="block"/> (as many a 16x16 position as may start in it, Av1InterEncodeKernels.StartsLog2, row by row) and its size in 4x4 units: false where no inter block starts.
    /// None is larger than 16x16 yet.
    /// </summary>
    internal static bool Locate(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int block, out int miRow, out int miCol, out int w4, out int h4)
    {
        int cols = Av1InterEncodeKernels.Cols16(p), log2 = Av1InterEncodeKernels.StartsLog2(p), position = block >> log2;
        int row16 = position / cols * 4, col16 = (position - position / cols * cols) * 4;
        Av1InterEncodeKernels.StartOf(p, block - (position << log2), out miRow, out miCol);
        miRow += row16;
        miCol += col16;
        w4 = h4 = 0;
        if (!((miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return false;
        int cell = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        Av1InterEncodeKernels.UnitsOf(mi[cell + Av1Mi.BSize] - 1, out w4, out h4);
        return mi[cell + Av1Mi.RefFrame] != 0 & mi[cell + Av1Mi.Origin] == ((miRow << 16) | miCol);
    }

    /// <summary>
    /// A plane of a block that <see cref="Locate"/> found: false where the block has none (chroma that a later one codes for it). Its size, and the mode info cell it starts at: that of the first
    /// block that shares it.
    /// </summary>
    private static bool Plane(Av1FrameSeqEncodeParams p, int plane, int w4, int h4, ref int miRow, ref int miCol, out int w, out int h)
    {
        int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane);
        bool has = plane == 0 | Av1InterEncodeKernels.HasChroma(p, Av1InterEncodeKernels.BlockOf(w4, h4), miRow, miCol);
        w = Av1InterEncodeKernels.PlaneSize(w4, ssx);
        h = Av1InterEncodeKernels.PlaneSize(h4, ssy);
        miRow &= ~ssy;
        miCol &= ~ssx;
        return has;
    }

    /// <summary>Gains are kept in ints: those of 12-bit samples without their last bits.</summary>
    public static int GainShift(Av1FrameSeqEncodeParams p) => p.BitDepth > 10 ? 4 : 0;

    /// <summary>Gains: thread = a plane of a block (<see cref="Locate"/>; a 16x16 block is its position's first). Pixels past the picture count for nothing.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void GainsKernel(Index1D i, ArrayView<int> src, ArrayView<int> prediction, ArrayView<int> frame, ArrayView<int> mi, ArrayView<int> gains,
        Av1FrameSeqEncodeParams p)
    {
        int block = i / 3, plane = i - block * 3;
        if (!Locate(mi, p, block, out int miRow, out int miCol, out int w4, out int h4) || !Plane(p, plane, w4, h4, ref miRow, ref miCol, out int w, out int h)) return;
        int at = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride), x = miCol * 4 >> Av1InterEncodeKernels.SsX(p, plane), y = miRow * 4 >> Av1InterEncodeKernels.SsY(p, plane);
        int srcW = plane == 0 ? p.Width : p.ChromaWidth, srcH = plane == 0 ? p.Height : p.ChromaHeight;
        int srcAt = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
        long gain = 0;   // at most 256 * 4095^2
        int inside = srcW - x < w ? srcW - x : w;
        for (int r = 0; r < h; r++)
        {
            int row = 0;
            if (y + r < srcH)
                for (int c = 0; c < inside; c++)
                {
                    int s = src[srcAt + (y + r) * srcW + x + c], before = s - prediction[at + r * stride + c], after = s - frame[at + r * stride + c];
                    row += before * before - after * after;
                }
            gain += row;
        }
        gains[i] = (int)(gain >> GainShift(p));
    }

    /// <summary>
    /// Choice: thread = block, from args.Start on. In the place of its first gain it leaves the planes that keep their coefficients, a bit each.
    /// <paramref name="levels"/>: Av1FrameSequentialEncodeKernel.LevelsLength bytes of scratch a thread.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> coefs, ArrayView<int> mi, ArrayView<int> gains, ArrayView<byte> levels,
        Av1ResidualArgs args)
        => Choose(i, tab, prices, coefs, mi, gains, levels, args, false);

    /// <summary>The same for a frame whose blocks may have several luma transforms (Av1TransformSplitKernels): all of them stay or none.</summary>
    public static void ChooseSplitKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> coefs, ArrayView<int> mi, ArrayView<int> gains, ArrayView<byte> levels,
        Av1ResidualArgs args)
        => Choose(i, tab, prices, coefs, mi, gains, levels, args, true);

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]   // for the constant
    private static void Choose(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> coefs, ArrayView<int> mi, ArrayView<int> gains, ArrayView<byte> levels,
        Av1ResidualArgs args, bool splits)
    {
        var p = args.P;
        int block = args.Start + i;
        if (!Locate(mi, p, block, out int miRow, out int miCol, out int w4, out int h4)) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.QIndex], false);
        p = args.P;
        int g = Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out int slotBase), sbCols = Av1InterEncodeKernels.SbCols(tile);
        var tileCoefs = coefs.SubView((long)g * args.CoefStride, args.CoefStride);
        var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        // chroma has luma's transform type, which only luma's coefficients can say: another than DCT_DCT stays as long as the block has any
        int type = p.AllTypes != 0 ? mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.TxType] : 0;
        int kept = 0, planes = Av1InterEncodeKernels.Planes(p), partition = mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.Partition];
        long value = 0;   // against the skip flag
        if (!Av1InterEncodeKernels.HasChroma(p, Av1InterEncodeKernels.BlockOf(w4, h4), miRow, miCol)) planes = 1;
        for (int plane = 0; plane < planes; plane++)
        {
            int fromRow = miRow, fromCol = miCol, price = 0;
            Plane(p, plane, w4, h4, ref fromRow, ref fromCol, out int w, out int h);
            int across = (w << Av1InterEncodeKernels.SsX(p, plane)) >> 2, down = (h << Av1InterEncodeKernels.SsY(p, plane)) >> 2;
            int skipContext = Av1FrameSequentialEncodeKernel.GetTxbSkipContext(tileCoefs, tile, sbCols, plane, fromRow, fromCol, across, down);
            int signContext = Av1FrameSequentialEncodeKernel.GetDcSignContext(tileCoefs, tile, sbCols, plane, fromRow, fromCol, across, down);
            if (splits & plane == 0 & w4 > 1 & h4 > 1)
                Av1TransformSplitKernels.Luma<Av1SymbolPrice>(tab, mi, tileCoefs, Av1InterEncodeKernels.BlockCoefs(p, slotBase - g * args.CoefStride, w4, h4, miRow, miCol, 0, partition), prices, 0, ref price,
                    scratch, tile, sbCols, miRow, miCol, w4, h4, type);
            else Av1LargeTransformKernels.Coefficients<Av1SymbolPrice>(tab, coefs, Av1InterEncodeKernels.BlockCoefs(p, slotBase, w4, h4, miRow, miCol, plane, partition), true, prices, 0, ref price, 0,
                scratch, w, h, plane, skipContext, signContext,
                type == 0 & p.AllTypes == 0 ? Av1LargeTransformKernels.InterType(plane, w, h) : plane > 0 ? 0 : Av1LargeTransformKernels.TypeEntry(tab, true, true, w4 < h4 ? w4 >> 1 : h4 >> 1, type, 0), type);
            long with = Av1InterEncodeKernels.Weighed((long)gains[block * 3 + plane] << (6 + GainShift(p)), Av1InterEncodeKernels.WeightOf(p, plane))
                - Av1LargeTransformKernels.Worth(args.Lambda, price);
            long without = -Av1LargeTransformKernels.Worth(args.Lambda, Av1SymbolPrice.Of(prices,
                Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.TxbSkipCdf + (Av1LargeTransformKernels.SizeContext(w, h) * Av1KeyframeConstantsGpu.TxbSkipContexts + skipContext) * 3, 2)));
            bool keep = with > without | (plane == 0 & type != 0);   // never where it has none: the same price, and no gain
            if (keep) kept |= 1 << plane;
            value += keep ? with : without;
        }
        gains[block * 3] = value > 0 & mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1SegmentKernels.Rule] != Av1SegmentKernels.StandsStill ? kept : 0;
    }

    /// <summary>In the place of the gains and the choice, where a frame drops nothing by its price: thread = block; those of a segment that stands still lose their coefficients.</summary>
    public static void StillKernel(Index1D block, ArrayView<int> mi, ArrayView<int> gains, Av1FrameSeqEncodeParams p)
    {
        if (!Locate(mi, p, block, out int miRow, out int miCol, out _, out _)) return;
        gains[block * 3] = mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1SegmentKernels.Rule] != Av1SegmentKernels.StandsStill ? 7 : 0;
    }

    /// <summary>Apply: thread = a plane of a block. Luma without coefficients is one transform (Av1TransformSplitKernels).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ApplyKernel(Index1D i, ArrayView<int> prediction, ArrayView<int> frame, ArrayView<int> coefs, ArrayView<int> mi, ArrayView<int> gains, Av1ResidualArgs args)
    {
        var p = args.P;
        int block = i / 3, plane = i - block * 3;
        if (!Locate(mi, p, block, out int miRow, out int miCol, out int w4, out int h4) || ((gains[block * 3] >> plane) & 1) != 0) return;
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out _, out int slotBase);
        int from = Av1InterEncodeKernels.BlockCoefs(p, slotBase, w4, h4, miRow, miCol, plane, mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.Partition]);
        if (!Plane(p, plane, w4, h4, ref miRow, ref miCol, out int w, out int h)) return;
        int at = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride);
        for (int k = 0; k < w * h; k++)
        {
            int r = k / w, pixel = at + r * stride + (k - r * w);
            coefs[from + k] = 0;
            frame[pixel] = prediction[pixel];
        }
        coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, miRow, miCol)] = 0;
        Av1FrameSequentialEncodeKernel.SpreadContext(p, coefs, slotBase, plane, miRow, miCol, w4, h4);
        for (int k = 0; k < (plane == 0 ? w4 * h4 : 0); k++)
        {
            int cell = ((miRow + k / w4) * p.FrameMiCols + miCol + k % w4) * Av1Mi.Stride, tx = Av1LargeTransformKernels.TxOf(w, h);
            mi[cell + Av1Mi.TxSize] = tx;
            mi[cell + Av1Mi.InterTxSize] = tx;
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Warped motion of the AV1 encoder's inter blocks (motion mode WARPED_CAUSAL): a block's own vector and those of its neighbours that predict from the same frame say together how the
// picture turns, grows or leans there (av1_find_projection: least squares over at most eight of them), and the block is predicted that way, every 8x8 part of it from another place. The
// stream has the mode alone, the decoder finds the same model. It depends on the neighbours' vectors, references and sizes, not on whether they are warped, so every block decides at once:
//   1. ModelKernel gives every block whose neighbours make a valid model that model and the mode;
//   2. the decoder's own prediction (Av1InterPred.InterPredKernel) of the whole frame with these, beside the plain one;
//   3. ChooseKernel keeps the mode where the picture is closer that way;
//   4. Av1OverlapKernels.SelectKernel puts the plain prediction back everywhere else.
// A block beside a warped one keeps its size from then on (Beside): the model has its centre in it. Before the symbols ModelKernel runs once more to find which blocks say one of three
// motion modes and not one of two.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The kernels that choose warped motion (see the file header).</summary>
internal static class Av1WarpKernels
{
    /// <summary>In <see cref="Av1Mi.MotionMode"/>.</summary>
    internal const int Warped = 2;

    /// <summary>
    /// Mode info field of a block's first cell: bit 0 is 1 where a neighbour gives a sample for a model (the block then says one of three motion modes, where the frame allows warped motion). While
    /// the blocks choose, every cell has its block's interpolation filters there. The bits above are for the segments' map (<see cref="Av1SegmentKernels.OfLast"/>).
    /// </summary>
    internal const int MayWarp = Av1Mi.SegPredicted;

    /// <summary>
    /// Thread = 8x8 unit; the one a block of one reference starts in looks for its neighbours' samples (av1_findSamples). With <paramref name="choose"/> 1 a block with a valid model
    /// has it in <paramref name="meta"/> (the prediction's frame meta, the models behind it) and is marked <see cref="Warped"/>; with <paramref name="ownFilters"/> 1 (the blocks say their
    /// filters) it then has the usual filter, as a warped block says none. Else only <see cref="MayWarp"/> is written.
    /// </summary>
    public static void ModelKernel(Index1D i, ArrayView<int> meta, ArrayView<int> mi, ArrayView<int> tab, Av1FrameSeqEncodeParams p, int choose, int ownFilters)
    {
        int cols = p.FrameMiCols >> 1, miRow = i / cols * 2, miCol = (i - i / cols * cols) * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        if (mi[own + Av1Mi.RefFrame] <= 0 | mi[own + Av1Mi.RefFrame1] > 0 | mi[own + Av1Mi.Origin] != ((miRow << 16) | miCol) | (choose != 0 & (mi[own + Av1SegmentKernels.Rule] == Av1SegmentKernels.StandsStill
            | Av1GlobalMotionKernels.IsGlobal(mi, own, p)))) return;
        Av1InterEncodeKernels.SizeOf(mi[own + Av1Mi.BSize] - 1, out int w4, out int h4);
        int tileRows = p.TileHeightSb * 16, tileCols = p.TileWidthSb * 16, rowStart = miRow / tileRows * tileRows, colStart = miCol / tileCols * tileCols;
        int rowEnd = rowStart + tileRows < p.FrameMiRows ? rowStart + tileRows : p.FrameMiRows, colEnd = colStart + tileCols < p.FrameMiCols ? colStart + tileCols : p.FrameMiCols;
        var loc = LocalMemory.Allocate<int>(Av1ParseKernels.SampleInts);
        int samples = 0;
        if (Av1OverlapKernels.HasNeighbour(mi, p, miRow, miCol, w4, h4, rowStart, colStart))
            samples = Av1ParseKernels.FindSamplesCount(meta, 0, mi, tab, loc, 0, miRow, miCol, w4, h4, mi[own + Av1Mi.RefFrame], miRow > rowStart, miCol > colStart, colEnd, rowStart,
                colStart, rowEnd, 0, Av1LargePartitionKernels.BesideTall(mi, p, miRow, miCol, mi[own + Av1Mi.BSize] - 1, w4, h4));
        if (choose == 0) mi[own + MayWarp] = (mi[own + MayWarp] & ~1) | (samples > 0 ? 1 : 0);
        else if (samples > 0)
        {
            int mv = mi[own + Av1Mi.Mv0], row = Av1Mv.Row(mv), col = Av1Mv.Col(mv), model = meta[Av1FrameMeta.WarpAt] + (miRow * p.FrameMiCols + miCol) * Av1Warp.WarpInts;
            if (samples > 1) samples = Av1Warp.SelectSamples(loc, 0, Av1ParseKernels.SampleInts / 2, samples, row, col, w4 * 4, h4 * 4);
            Av1Warp.FindProjection(tab, loc, 0, Av1ParseKernels.SampleInts / 2, samples, w4 * 4, h4 * 4, row, col, miRow, miCol, meta, model);
            if (meta[model + Av1Warp.Valid] != 0)
                for (int r = 0; r < h4; r++)
                    for (int c = 0; c < w4; c++)
                    {
                        int m = ((miRow + r) * p.FrameMiCols + miCol + c) * Av1Mi.Stride;
                        mi[m + MayWarp] = mi[m + Av1Mi.InterpFilter];
                        if (ownFilters != 0) mi[m + Av1Mi.InterpFilter] = 0;
                        mi[m + Av1Mi.MotionMode] = Warped;
                    }
        }
    }

    /// <summary>
    /// Thread = 8x8 unit; the one a marked block starts in compares both predictions with the source, in every plane: the block stays warped where <paramref name="warped"/> is closer than
    /// <paramref name="plain"/> by more than <paramref name="bias"/>, else it has its filters back. <paramref name="count"/> gets how many stay.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> src, ArrayView<int> plain, ArrayView<int> warped, ArrayView<int> mi, ArrayView<int> count, Av1FrameSeqEncodeParams p, int bias)
    {
        int cols = p.FrameMiCols >> 1, miRow = i / cols * 2, miCol = (i - i / cols * cols) * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        if (mi[own + Av1Mi.MotionMode] != Warped | mi[own + Av1Mi.Origin] != ((miRow << 16) | miCol)) return;
        Av1InterEncodeKernels.SizeOf(mi[own + Av1Mi.BSize] - 1, out int w4, out int h4);
        if (Av1OverlapKernels.Gain(src, plain, warped, p, miRow, miCol, w4, h4) > bias)
        {
            Atomic.Add(ref count[0], 1);
            return;
        }
        for (int r = 0; r < h4; r++)
            for (int c = 0; c < w4; c++)
            {
                int m = ((miRow + r) * p.FrameMiCols + miCol + c) * Av1Mi.Stride;
                mi[m + Av1Mi.InterpFilter] = mi[m + MayWarp];
                mi[m + Av1Mi.MotionMode] = 0;
            }
    }

    /// <summary>
    /// Whether a warped block is beside the <paramref name="w4"/> x <paramref name="h4"/> mode-info cells at (<paramref name="miRow"/>, <paramref name="miCol"/>) that may have a sample of them: to
    /// the right, below, or cornerwise below. If they became one block, that one's model would be another than the one it was predicted with. <paramref name="overlapped"/> 1: also one that
    /// overlaps its neighbours, whose vectors it takes from where they begin when a reference is scaled.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Beside(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int miRow, int miCol, int w4, int h4, int overlapped)
    {
        bool any = false;
        for (int k = 0; k < h4 + w4 + 2; k++)
        {
            // down the right side, then along the bottom from one cell left of it to the corner
            bool right = k < h4;
            int row = right ? miRow + k : miRow + h4, col = right ? miCol + w4 : miCol - 1 + (k - h4);
            if (row < p.FrameMiRows & col >= 0 & col < p.FrameMiCols) any |= mi[(row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.MotionMode] >= Warped - overlapped;
        }
        return any;
    }
}

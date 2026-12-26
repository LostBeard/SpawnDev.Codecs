// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Overlapped block motion of the AV1 encoder's inter blocks (motion mode OBMC_CAUSAL): in the half of a block next to the one above, and in that next to the one to the left, what the
// neighbour's vector shows is blended in, with weights that fall away from the edge. Where neighbours move a little differently (a zoom, a turn, something that bends) this leaves
// no edge between them. The neighbours count with their vectors only, whether they overlap themselves or not, so every block decides at once:
//   1. AllowKernel marks every block that may have it and is not warped already (Av1WarpKernels);
//   2. the decoder's own prediction (Av1InterPred.InterPredKernel) of the whole frame with these marks, beside the plain one;
//   3. ChooseKernel keeps the mark where the picture is closer that way;
//   4. SelectKernel puts the plain prediction back everywhere else.

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The kernels that choose overlapped block motion (see the file header).</summary>
internal static class Av1OverlapKernels
{
    /// <summary>In <see cref="Av1Mi.MotionMode"/>: SIMPLE_TRANSLATION is 0.</summary>
    private const int Overlapped = 1;

    /// <summary>
    /// Whether an inter block directly above or to the left, in the tile, is there to overlap (av1_count_overlappable_neighbors != 0): the blocks for which a frame with
    /// is_motion_mode_switchable codes use_obmc, if they have one reference. An 8x8 unit is all inter or all intra.
    /// </summary>
    internal static bool HasNeighbour(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int miRow, int miCol, int w4, int h4, int tileMiRowStart, int tileMiColStart)
    {
        bool any = false;
        if (miRow > tileMiRowStart)
            for (int c = 0; c < w4; c += 2)
                if (miCol + c < p.FrameMiCols) any |= mi[((miRow - 1) * p.FrameMiCols + miCol + c) * Av1Mi.Stride + Av1Mi.RefFrame] > 0;
        if (miCol > tileMiColStart)
            for (int r = 0; r < h4; r += 2)
                if (miRow + r < p.FrameMiRows) any |= mi[((miRow + r) * p.FrameMiCols + miCol - 1) * Av1Mi.Stride + Av1Mi.RefFrame] > 0;
        return any;
    }

    /// <summary>Thread = mode-info cell: marks the cells of the blocks that may overlap their neighbours.</summary>
    public static void AllowKernel(Index1D i, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        int m = i * Av1Mi.Stride;
        if (mi[m + Av1Mi.RefFrame] <= 0 | mi[m + Av1Mi.RefFrame1] > 0 | mi[m + Av1Mi.MotionMode] != 0 | mi[m + Av1SegmentKernels.Rule] == Av1SegmentKernels.StandsStill
            | Av1GlobalMotionKernels.IsGlobal(mi, m, p)) return;
        int origin = mi[m + Av1Mi.Origin], row = origin >> 16, col = origin & 0xFFFF, tileRows = p.TileHeightSb * 16, tileCols = p.TileWidthSb * 16;
        Av1InterEncodeKernels.SizeOf(mi[m + Av1Mi.BSize] - 1, out int w4, out int h4);
        if (HasNeighbour(mi, p, row, col, w4, h4, row / tileRows * tileRows, col / tileCols * tileCols)) mi[m + Av1Mi.MotionMode] = Overlapped;
    }

    /// <summary>
    /// Thread = 8x8 unit; the one a marked block starts in compares both predictions with the source, in every plane: the block keeps its mark where
    /// <paramref name="overlapped"/> is closer than <paramref name="plain"/> by more than <paramref name="bias"/>. <paramref name="count"/> gets how many do.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> src, ArrayView<int> plain, ArrayView<int> overlapped, ArrayView<int> mi, ArrayView<int> count, Av1FrameSeqEncodeParams p, int bias)
    {
        int cols = p.FrameMiCols >> 1, miRow = i / cols * 2, miCol = (i - i / cols * cols) * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        if (mi[own + Av1Mi.MotionMode] != Overlapped | mi[own + Av1Mi.Origin] != ((miRow << 16) | miCol)) return;
        Av1InterEncodeKernels.SizeOf(mi[own + Av1Mi.BSize] - 1, out int w4, out int h4);
        if (Gain(src, plain, overlapped, p, miRow, miCol, w4, h4) > bias)
        {
            Atomic.Add(ref count[0], 1);
            return;
        }
        for (int r = 0; r < h4; r++)
            for (int c = 0; c < w4; c++)
                mi[((miRow + r) * p.FrameMiCols + miCol + c) * Av1Mi.Stride + Av1Mi.MotionMode] = 0;
    }

    /// <summary>How much closer <paramref name="other"/> is to the source than <paramref name="plain"/> in a block of <paramref name="w4"/> x <paramref name="h4"/> mode-info cells: the absolute differences of every plane.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int Gain(ArrayView<int> src, ArrayView<int> plain, ArrayView<int> other, Av1FrameSeqEncodeParams p, int miRow, int miCol, int w4, int h4)
    {
        int gain = 0, planes = Av1InterEncodeKernels.Planes(p);
        for (int plane = 0; plane < planes; plane++)
        {
            int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), x = miCol * 4 >> ssx, y = miRow * 4 >> ssy, w = w4 * 4 >> ssx, h = h4 * 4 >> ssy;
            int srcW = plane == 0 ? p.Width : p.ChromaWidth, srcH = plane == 0 ? p.Height : p.ChromaHeight, srcAt = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
            int at = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride);
            if (srcW - x < w) w = srcW - x;
            if (srcH - y < h) h = srcH - y;
            for (int r = 0; r < h; r++)
                for (int c = 0; c < w; c++)
                {
                    int s = src[srcAt + (y + r) * srcW + x + c], a = s - plain[at + r * stride + c], b = s - other[at + r * stride + c];
                    gain += (a < 0 ? -a : a) - (b < 0 ? -b : b);
                }
        }
        return gain;
    }

    /// <summary>Thread = sample of the frame: the plain prediction where the block is not marked.</summary>
    public static void SelectKernel(Index1D i, ArrayView<int> plain, ArrayView<int> frame, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        int plane = i < p.ReconUOff ? 0 : i < p.ReconVOff ? 1 : 2, at = i - (plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff);
        int stride = p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane), y = at / stride, x = at - y * stride;
        int row = (y << Av1InterEncodeKernels.SsY(p, plane)) >> 2, col = (x << Av1InterEncodeKernels.SsX(p, plane)) >> 2;
        if (row >= p.FrameMiRows | col >= p.FrameMiCols) return;
        if (mi[(row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.MotionMode] == 0) frame[i] = plain[i];
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// The CDEF strength sets of a frame of the AV1 encoder, and which of them each 64x64 unit takes: every unit's error at every strength, then for
// 1, 2, 4 and 8 sets the ones with which the frame, each unit at its best, is closest to the source: one set after the other, then each of them once more against the
// others.

using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Kernels of the search (see the file header).</summary>
internal static class Av1CdefSearchKernels
{
    /// <summary>The strengths tried, of luma and of chroma: a set is one of each.</summary>
    public const int Candidates = 32;
    /// <summary>The most sets a frame has.</summary>
    public const int MostSets = 8;
    /// <summary>The sets of a size are at size - 1 (luma &lt;&lt; 8 | chroma); behind them the units that code an index.</summary>
    public const int CodedAt = 2 * MostSets - 1, SetsLength = 2 * MostSets;

    private static int UnitCols(Av1FrameSeqEncodeParams p) => (p.FrameMiCols + 15) >> 4;

    /// <summary>The 64x64 units of a frame.</summary>
    public static int Units(Av1FrameSeqEncodeParams p) => UnitCols(p) * ((p.FrameMiRows + 15) >> 4);

    /// <summary>
    /// One thread per 64x64 unit: the squared errors of its luma and of its chroma in <paramref name="frame"/>, filtered at strength <paramref name="candidate"/>, in 8-bit samples; 0 for a unit
    /// that is not filtered. The first strength counts the others in <paramref name="sets"/>.
    /// </summary>
    public static void UnitErrorsKernel(Index1D i, ArrayView<int> frame, ArrayView<int> src, ArrayView<int> mi, ArrayView<int> errors, ArrayView<int> sets, Av1FrameSeqEncodeParams p, int candidate)
    {
        int unit = i, cols = UnitCols(p), units = Units(p), row = unit / cols, col = unit - row * cols;
        bool coded = mi[(row * 16 * p.FrameMiCols + col * 16) * Av1Mi.Stride + Av1Mi.CdefStrength] >= 0;
        if (coded & candidate == 0) Atomic.Add(ref sets[CodedAt], 1);
        int luma = 0, chroma = 0, shift = 2 * (p.BitDepth - 8), planes = !coded ? 0 : p.Monochrome != 0 ? 1 : 3;
        for (int plane = 0; plane < planes; plane++)
        {
            int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane);
            int width = plane == 0 ? p.Width : p.ChromaWidth, height = plane == 0 ? p.Height : p.ChromaHeight, stride = p.ReconWidth >> ssx;
            int x0 = (col * 64) >> ssx, y0 = (row * 64) >> ssy, x1 = x0 + (64 >> ssx), y1 = y0 + (64 >> ssy);
            x1 = x1 < width ? x1 : width;
            y1 = y1 < height ? y1 : height;
            int at = plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff, srcAt = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
            int sum = 0, part = 0;
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++)
                {
                    int d = frame[at + y * stride + x] - src[srcAt + y * width + x];
                    part += d * d;
                    sum += part >> shift;
                    part &= (1 << shift) - 1;
                }
            if (plane == 0) luma = sum;
            else chroma += sum;
        }
        errors[candidate * units + unit] = luma;
        errors[(Candidates + candidate) * units + unit] = chroma;
    }

    private static int ErrorOf(ArrayView<int> errors, int units, int unit, int luma, int chroma) => errors[luma * units + unit] + errors[(Candidates + chroma) * units + unit];

    /// <summary>One thread per unit: its least error with the first <paramref name="count"/> of the <paramref name="size"/> sets, but not with <paramref name="without"/>.</summary>
    public static void BestKernel(Index1D i, ArrayView<int> errors, ArrayView<int> sets, ArrayView<int> best, int units, int size, int count, int without)
    {
        int unit = i, least = int.MaxValue;
        for (int s = 0; s < count; s++)
        {
            int set = sets[size - 1 + s], error = ErrorOf(errors, units, unit, set >> 8, set & 255);
            if (s != without & error < least) least = error;
        }
        best[unit] = least;
    }

    /// <summary>One thread per possible set: the frame's error when it is there beside those of <paramref name="best"/>.</summary>
    public static void TotalsKernel(Index1D i, ArrayView<int> errors, ArrayView<int> best, ArrayView<long> totals, int units)
    {
        int set = i, luma = set / Candidates, chroma = set - luma * Candidates;
        long total = 0;
        for (int unit = 0; unit < units; unit++)
        {
            int error = ErrorOf(errors, units, unit, luma, chroma), least = best[unit];
            total += error < least ? error : least;
        }
        totals[set] = total;
    }

    /// <summary>
    /// Thread 0: the set with the least total becomes number <paramref name="place"/> of <paramref name="size"/> sets, and of the larger sizes, which go on from these;
    /// <paramref name="costs"/> gets that total at <paramref name="log2"/>.
    /// </summary>
    public static void TakeKernel(Index1D i, ArrayView<long> totals, ArrayView<int> sets, ArrayView<long> costs, int size, int log2, int place)
    {
        long least = totals[0];
        int at = 0;
        for (int set = 1; set < Candidates * Candidates; set++)
        {
            long total = totals[set];
            if (total < least) { least = total; at = set; }
        }
        int luma = at / Candidates, chroma = at - luma * Candidates;
        for (int of = size; of <= MostSets; of *= 2) sets[of - 1 + place] = luma << 8 | chroma;
        costs[log2] = least;
    }

    /// <summary>
    /// One thread per unit: which of the <paramref name="size"/> sets it takes, where the decoder's CDEF reads it, and on the block that codes it: the first in coding order that is not
    /// skipped. In that order the cells' numbers have the bits of column and row in turn, and a block's first cell is its top left one.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> mi, ArrayView<int> errors, ArrayView<int> sets, Av1FrameSeqEncodeParams p, int size)
    {
        int unit = i, cols = UnitCols(p), units = Units(p), row = unit / cols, col = unit - row * cols;
        int first = (row * 16 * p.FrameMiCols + col * 16) * Av1Mi.Stride, index = 0, least = int.MaxValue;
        for (int s = 0; s < size; s++)
        {
            int set = sets[size - 1 + s], error = ErrorOf(errors, units, unit, set >> 8, set & 255);
            if (error < least) { least = error; index = s; }
        }
        bool open = mi[first + Av1Mi.CdefStrength] >= 0;
        if (open) mi[first + Av1Mi.CdefStrength] = index;
        for (int k = 0; k < 256; k++)
        {
            int miRow = row * 16 + EvenBits(k >> 1), miCol = col * 16 + EvenBits(k);
            if (miRow < p.FrameMiRows & miCol < p.FrameMiCols)
            {
                int m = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
                bool codes = open & mi[m + Av1Mi.Skip] == 0;
                mi[m + Av1Mi.CdefCode] = codes ? index + 1 : 0;
                if (codes) open = false;
            }
        }
    }

    private static int EvenBits(int k) => (k & 1) | ((k >> 1) & 2) | ((k >> 2) & 4) | ((k >> 3) & 8);
}

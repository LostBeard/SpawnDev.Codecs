// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks of 32x16, 16x32, 64x32 and 32x64: where two of the four blocks of an area of 32x32 or 64x64 lie side by side, move alike and leave nothing to code, they become one, the same
// prediction in fewer symbols. The area is then two such blocks, or one of them and two squares with whatever those have (PARTITION_HORZ, VERT, HORZ_A, HORZ_B, VERT_A and VERT_B). It comes after
// four blocks of one kind have become a larger square (Av1InterEncodeKernels.MergeKernel), before the blocks' modes are chosen.
//
// How an area is divided is not written down anywhere: the sizes of its blocks say it (KindOf). Where one of them is higher than wide, those on the left come first, so that what goes over an area in
// coding order asks for its places (PlaceOf), and with PARTITION_VERT_A the lower left square sees nothing above it on the right (BesideTall).
//
// The areas may also be four strips, 32x8, 8x32, 64x16 or 16x64 (PARTITION_HORZ_4 and VERT_4): only with motions and coefficients of their own (Av1LargeTransformKernels.StripsKernel). The strips of
// 32x32 do not begin where 16x16 positions do: each of the area's four symbol slots stands for one of them (CellOf).
//
// Such blocks with coefficients, a transform of their own size each, come from Av1LargeTransformKernels (args.Halves), before the intra blocks; the choice between the partitions is the same (Cheapest).

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The areas of 32x32 and 64x64 that are divided into two or three inter blocks (see the file header).</summary>
internal static class Av1LargePartitionKernels
{
    private const int None = 0, Horizontal = 1, Vertical = 2, Split = 3, HorizontalA = 4, HorizontalB = 5, VerticalA = 6, VerticalB = 7;
    internal const int Horizontal4 = 8, Vertical4 = 9;

    /// <summary>The size (BLOCK_SIZE) of the strips higher than wide of an area of 8 &lt;&lt; <paramref name="log2"/> pixels; those wider than high have the next one.</summary>
    internal static int StripOf(int log2) => Av1InterEncodeKernels.Block4x16 + 2 * (log2 - 1);

    /// <summary>Which halves of the area are one block, by its partition (four bits each): 1 the upper, 2 the lower, 4 the left, 8 the right one.</summary>
    private const int HalvesOf = 0x48120C30;

    /// <summary>
    /// The partition of the area of 8 &lt;&lt; <paramref name="log2"/> pixels (2 or 3) at a mode info position, if it is one of those that have a block of half its size, or four strips; else 0. An area over the
    /// picture's edge has none.
    /// </summary>
    internal static int KindOf(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int miRow, int miCol, int log2)
    {
        int size4 = 2 << log2, half = size4 >> 1, square = Av1InterEncodeKernels.SquareBlock(log2 - 1), tall = square + 1, wide = square + 2, strip = StripOf(log2), kind = None;
        if (miRow + size4 <= p.FrameMiRows & miCol + size4 <= p.FrameMiCols)
        {
            int first = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.BSize;
            int one = mi[first] - 1, right = mi[first + half * Av1Mi.Stride] - 1, below = mi[first + half * p.FrameMiCols * Av1Mi.Stride] - 1;
            kind = one == wide ? below == wide ? Horizontal : HorizontalB
                : one == tall ? right == tall ? Vertical : VerticalB
                : one == strip ? Vertical4 : one == strip + 1 ? Horizontal4
                : one != square ? None : below == wide ? HorizontalA : right == tall ? VerticalA : None;
        }
        return kind;
    }

    /// <summary>
    /// The 16x16 position that symbol slot <paramref name="q"/> of a superblock stands for, 0 .. 15 in rows of two within rows of two: q itself, but where an area has a block higher than wide its
    /// second and third quarter change places: the slots of each block follow each other, and the blocks are in coding order. <paramref name="kind64"/>, <paramref name="kind32"/>: the partitions of the 64x64 and of the 32x32 it is in (<see cref="KindOf"/>).
    /// </summary>
    internal static int PlaceOf(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int sbMiRow, int sbMiCol, int q, out int kind64, out int kind32)
    {
        kind64 = KindOf(mi, p, sbMiRow, sbMiCol, 3);
        // (the four slots of a strip of 64 pixels follow each other: q counts strips, then positions in one)
        int along = q & 3, strip = q >> 2, q32 = kind64 == Horizontal4 ? (strip >> 1) * 2 + (along >> 1) : kind64 == Vertical4 ? (along >> 1) * 2 + (strip >> 1) : Turned(strip, kind64);
        if (kind64 == Horizontal4) q = (strip & 1) * 2 + (along & 1);
        if (kind64 == Vertical4) q = (along & 1) * 2 + (strip & 1);
        kind32 = kind64 != None ? None : KindOf(mi, p, sbMiRow + (q32 >> 1) * 8, sbMiCol + (q32 & 1) * 8, 2);
        return q32 * 4 + Turned(q & 3, kind32);
    }

    /// <summary>
    /// The mode info position that a slot of place <paramref name="place"/> (<see cref="PlaceOf"/>) stands for, from its superblock's in <paramref name="miRow"/> and <paramref name="miCol"/>: that of
    /// its 16x16 position, or in an area of 32x32 in strips where one of them begins.
    /// </summary>
    internal static void CellOf(int place, int kind32, ref int miRow, ref int miCol)
    {
        int q32 = place >> 2, k = place & 3;
        miRow += (q32 >> 1) * 8 + (kind32 == Horizontal4 ? k * 2 : kind32 == Vertical4 ? 0 : (k >> 1) * 4);
        miCol += (q32 & 1) * 8 + (kind32 == Vertical4 ? k * 2 : kind32 == Horizontal4 ? 0 : (k & 1) * 4);
    }

    /// <summary>The halves of an area that are blocks of their own with a partition: bits as in <see cref="Cheapest"/>'s alike.</summary>
    internal static int Halves(int kind) => (HalvesOf >> (4 * kind)) & 15;

    private static int Turned(int k, int kind) => kind == Vertical | kind == VerticalA | kind == VerticalB ? (k >> 1) | ((k & 1) << 1) : k;

    /// <summary>
    /// The partition of a square block's area as far as it matters to what the block may look at: PARTITION_VERT_A for the lower left one of three, whose neighbour above it on the right comes
    /// later; else 0.
    /// </summary>
    internal static int BesideTall(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int miRow, int miCol, int bsize, int w4, int h4)
    {
        bool lower = w4 == h4 & w4 >= 4 & (miRow & h4) != 0 & (miCol & w4) == 0 & miCol + w4 < p.FrameMiCols;
        int beside = lower ? mi[(miRow * p.FrameMiCols + miCol + w4) * Av1Mi.Stride + Av1Mi.BSize] - 1 : -1;
        return beside == bsize + 1 ? VerticalA : None;
    }

    /// <summary>
    /// What costs least against four squares in the area of 8 &lt;&lt; <paramref name="log2"/> pixels (2 or 3) at a mode info position, all of it inside the picture: a partition, or 0.
    /// <paramref name="alike"/>: the halves that may be one block (1 the upper, 2 the lower, 4 the left, 8 the right one), and what each gains besides the partitions, in squared error, a bit's
    /// worth of which is <paramref name="lambda"/>, and all of it <paramref name="margin"/> (1/512 bit) at least. <paramref name="intra"/>: the other two may be intra blocks.
    /// <paramref name="partitions"/>: what the area says of its partition and of those of its quarters now, where these may be divided themselves; -1: they are not.
    /// </summary>
    internal static int Cheapest(ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, Av1FrameSeqEncodeParams p, int miRow, int miCol, int log2, int alike, int upper, int lower, int left, int right,
        int lambda, bool intra, int margin, int partitions = -1)
    {
        int half = 1 << log2, square = Av1InterEncodeKernels.SquareBlock(log2 - 1), divided = partitions < 0 ? 0 : partitions, squares = 0;
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
        bool stillLeft = false, stillRight = false;   // one of the two on that side is intra or warped
        for (int k = 0; k < 4; k++)
        {
            int row = miRow + (k >> 1) * half, col = miCol + (k & 1) * half, m = (row * p.FrameMiCols + col) * Av1Mi.Stride;
            bool still = mi[m + Av1Mi.RefFrame] <= 0 | mi[m + Av1Mi.MotionMode] >= Av1WarpKernels.Warped;
            if (mi[m + Av1Mi.BSize] - 1 == square & (intra | mi[m + Av1Mi.RefFrame] > 0)) squares |= 1 << k;
            stillLeft |= still & (k & 1) == 0;
            stillRight |= still & (k & 1) != 0;
            if (partitions < 0) divided += Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, row, col, log2 - 1, None);
        }
        int chosen = None;
        if (squares == 15 | partitions >= 0)
        {
            if (partitions < 0) divided += Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, miRow, miCol, log2, Split);
            long best = Av1LargeTransformKernels.Worth(lambda, margin);
            for (int kind = Horizontal; kind <= VerticalB; kind++)
            {
                int halves = Halves(kind);
                // what is no part of a half stays the square that it is
                int covered = ((halves & 1) != 0 ? 3 : 0) | ((halves & 2) != 0 ? 12 : 0) | ((halves & 4) != 0 ? 5 : 0) | ((halves & 8) != 0 ? 10 : 0);
                // beside a high block an intra one has other neighbours, and in the first of the two so has a warped one
                bool may = halves != 0 & (alike & halves) == halves & (squares | covered) == 15 & (kind != VerticalA | !stillLeft) & (kind != VerticalB | !stillRight);
                if (may)
                {
                    long gain = Av1LargeTransformKernels.Worth(lambda, divided - Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, miRow, miCol, log2, kind));
                    if ((halves & 1) != 0) gain += upper;
                    if ((halves & 2) != 0) gain += lower;
                    if ((halves & 4) != 0) gain += left;
                    if ((halves & 8) != 0) gain += right;
                    if (gain > best) { best = gain; chosen = kind; }
                }
            }
        }
        return chosen;
    }

    /// <summary>
    /// Thread = an area of 8 &lt;&lt; <paramref name="log2"/> pixels inside the picture (raster): its partition (<see cref="Cheapest"/>), to the place of its first cell in <paramref name="choice"/>,
    /// where two squares that are alike (<see cref="Av1InterEncodeKernels.Alike"/>) become one.
    /// </summary>
    public static void ProposeKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> choice, Av1FrameSeqEncodeParams p, int log2, int margin)
    {
        int size4 = 2 << log2, half = size4 >> 1, cols = p.FrameMiCols / size4, miRow = i / cols * size4, miCol = (i - i / cols * cols) * size4, square = Av1InterEncodeKernels.SquareBlock(log2 - 1);
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
        int alike = 0, upper = 0, lower = 0, left = 0, right = 0, chosen = None;
        for (int k = 0; k < 4; k++)
        {
            bool across = k < 2;
            int row = miRow + (k == 1 ? half : 0), col = miCol + (k == 3 ? half : 0), row2 = across ? row : row + half, col2 = across ? col + half : col;
            int first = (row * p.FrameMiCols + col) * Av1Mi.Stride, second = (row2 * p.FrameMiCols + col2) * Av1Mi.Stride;
            bool global = Av1GlobalMotionKernels.IsGlobal(mi, first, p);
            bool same = Av1InterEncodeKernels.Alike(mi, p, first, first, square, global) & Av1InterEncodeKernels.Alike(mi, p, first, second, square, global)
                & !Av1WarpKernels.Beside(mi, p, row, col, across ? size4 : half, across ? half : size4, global ? 1 : 0) & (across | p.HalfChroma == 0);   // 4:2:2 has no block higher than wide
            if (same)
            {
                int spared = Av1LargeTransformKernels.ModePrice(prices, mi, tile, row2, col2, 1);   // all that the second says besides its partition
                alike |= 1 << k;
                if (k == 0) upper = spared;
                if (k == 1) lower = spared;
                if (k == 2) left = spared;
                if (k == 3) right = spared;
            }
        }
        if (alike != 0) chosen = Cheapest(tab, prices, mi, p, miRow, miCol, log2, alike, upper, lower, left, right, 512, intra: true, margin);   // (a unit of the prices each)
        choice[miRow * p.FrameMiCols + miCol] = chosen;
    }

    /// <summary>Thread = an area, as in <see cref="ProposeKernel"/>: its blocks as <paramref name="choice"/> has them.</summary>
    public static void ApplyKernel(Index1D i, ArrayView<int> mi, ArrayView<int> choice, Av1FrameSeqEncodeParams p, int log2)
    {
        int size4 = 2 << log2, half = size4 >> 1, cols = p.FrameMiCols / size4, miRow = i / cols * size4, miCol = (i - i / cols * cols) * size4, square = Av1InterEncodeKernels.SquareBlock(log2 - 1);
        int halves = Halves(choice[miRow * p.FrameMiCols + miCol]);
        if (halves == 0) return;
        bool across = (halves & 3) != 0;
        int size = square + (across ? 2 : 1), tx = Av1LargeTransformKernels.TxOf(across ? size4 * 4 : half * 4, across ? half * 4 : size4 * 4);
        for (int r = 0; r < size4; r++)
            for (int c = 0; c < size4; c++)
            {
                int k = across ? (r >= half ? 1 : 0) : c >= half ? 3 : 2;
                if (((halves >> k) & 1) != 0)
                {
                    int m = ((miRow + r) * p.FrameMiCols + miCol + c) * Av1Mi.Stride;
                    mi[m + Av1Mi.BSize] = size + 1;
                    mi[m + Av1Mi.TxSize] = tx;
                    mi[m + Av1Mi.InterTxSize] = tx;
                    mi[m + Av1Mi.Origin] = ((miRow + (k == 1 ? half : 0)) << 16) | (miCol + (k == 3 ? half : 0));
                }
            }
    }

    /// <summary>
    /// How often a grid read back has each partition (diagnostics): of 32x32 two blocks one above the other, two side by side, three with the large one below, above, on the right, on the left; then the
    /// same of 64x64.
    /// </summary>
    internal static int[] Count(int[] mi, Av1FrameSeqEncodeParams p)
    {
        var n = new int[12];
        for (int log2 = 2; log2 <= 3; log2++)
        {
            int size4 = 2 << log2, square = Av1InterEncodeKernels.SquareBlock(log2 - 1);
            int At(int row, int col) => mi[(row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.BSize] - 1 - square;   // 0 a square, 1 a high, 2 a wide block
            for (int row = 0; row + size4 <= p.FrameMiRows; row += size4)
                for (int col = 0; col + size4 <= p.FrameMiCols; col += size4)
                {
                    int one = At(row, col), right = At(row, col + size4 / 2), below = At(row + size4 / 2, col);
                    int kind = one == 2 ? below == 2 ? 0 : 3 : one == 1 ? right == 1 ? 1 : 5 : one != 0 ? -1 : below == 2 ? 2 : right == 1 ? 4 : -1;
                    if (kind >= 0) n[(log2 - 2) * 6 + kind]++;
                }
        }
        return n;
    }
}

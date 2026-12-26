// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, inter blocks larger than 16x16 (Plans/PLAN-VP9-Encoder-Inter-Frames.md, S4 b and d): once every 16x16 position has its vectors,
// filter and cost, areas of 32x32 are tried as one block and as two halves, one above the other and side by side; then areas of 64x64 in the same way.
//
// A block's vector (with its references and filter) is that of one of its quarters: the one whose prediction of the whole block is nearest to
// the source. For each size and shape:
//
//   AreaKernel Gather  the candidates of each block
//   SadKernel          a candidate's prediction of one 16x16 position against the source
//   AreaKernel Pick    each block's best candidate by the sum over its positions, and the blocks into the records, the grid and the block table
//   [Vp9ReconKernels.InterPredictKernel: the prediction, into the new frame buffer]
//   LargeKernel        what the area costs so: one block's syntax, transforms from 32x32 to 8x8 or from 16x16 to 4x4; the shape that costs least stays
//
// Then the positions' own blocks come back, AreaKernel Final writes the areas that stay over them, and after the last prediction LargeKernel makes their levels.
//
// The transform here is a DCT as the sum it is: one small loop for every size, in a buffer (two 32x32 areas a thread are too much for
// function-scope arrays). No decoder repeats a forward transform, so it needs no particular rounding.

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9LargeBlockKernels
{
    /// <summary>Work ints of one thread of <see cref="LargeKernel"/>: two areas of 32x32, then the eobs of a plane's transform blocks (at most 256: of 4x4 in a lossless 64x64 block).</summary>
    public const int ThreadInts = 2 * 1024 + 256;

    /// <summary>What an area is: its quarters, one block, two halves one above the other, two side by side. One less is the partition's number in the bitstream (NONE, HORZ, VERT).</summary>
    public const int Split = 0, One = 1, Rows = 2, Columns = 3;

    /// <summary>
    /// An area's ints in the work buffer, from <see cref="Vp9IArg.Areas"/> on, those of all 32x32 areas, then those of all 64x64 ones: the shape it is best as; whether it can be anything
    /// but its quarters; whether the shape that is being tried is worth trying.
    /// </summary>
    private const int Choice = 0, Valid = 1, Tried = 2;
    /// <summary>For each shape from <see cref="One"/> on and each of its two halves: the block (<see cref="Pack"/>), its vector, its second one, its transform size.</summary>
    private const int Kept = 4;
    /// <summary>For each half of the shape that is being tried and each of four candidates: the block, its vector, its second one. A block of 0: no candidate.</summary>
    private const int Candidates = Kept + 3 * 2 * 4;
    public const int AreaInts = Candidates + 8 * 3;
    /// <summary>After the areas' ints: what each of four candidates is off by at each 16x16 position.</summary>
    public const int PositionInts = 4;

    /// <summary><see cref="AreaKernel"/>'s phases.</summary>
    public const int Gather = 0, Pick = 1, Final = 2;

    /// <summary>Areas of 8 &lt;&lt; <paramref name="log2"/> pixels a picture has, those at its edges included.</summary>
    public static int Areas(int miCols, int miRows, int log2) => (((miCols - 1) >> log2) + 1) * (((miRows - 1) >> log2) + 1);

    /// <summary>Where the ints of area <paramref name="unit"/> start.</summary>
    private static int AreaAt(ArrayView<int> a, int log2, int unit) =>
        a[Vp9IArg.Areas] + ((log2 == 3 ? Areas(a[Vp9RArg.MiCols], a[Vp9RArg.MiRows], 2) : 0) + unit) * AreaInts;

    /// <summary>Where the sums of the 16x16 position <paramref name="leaf"/> start.</summary>
    private static int SumsAt(ArrayView<int> a, int leaf) =>
        a[Vp9IArg.Areas] + (Areas(a[Vp9RArg.MiCols], a[Vp9RArg.MiRows], 2) + Areas(a[Vp9RArg.MiCols], a[Vp9RArg.MiRows], 3)) * AreaInts + leaf * PositionInts;

    /// <summary>Where the least that area <paramref name="unit"/> costs is, in the costs: after the 16x16 positions' three values each.</summary>
    private static int CostAt(ArrayView<int> a, int log2, int unit)
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        return 3 * ((miCols + 1) >> 1) * ((miRows + 1) >> 1) + (log2 == 3 ? Areas(miCols, miRows, 2) : 0) + unit;
    }

    /// <summary>A block's references and filter in one int, never 0.</summary>
    private static int Pack(int reference, int second, int filter) => reference | (second > Vp9Mi.IntraFrame ? second << 2 : 0) | filter << 4;

    /// <summary>
    /// Thread = an area of 8 &lt;&lt; <paramref name="log2"/> pixels (2: 32x32, 3: 64x64, from the 32x32 areas' blocks), <paramref name="shape"/> as <paramref name="phase"/> says (see the top).
    /// Its quarters have to be of one segment (by activity: of any, see <see cref="Vp9Segments"/>), which can have inter blocks; a position that is an intra block so far can become a part of the area (its vector is a candidate like the
    /// others'). At the picture's edge an area of which exactly one half is inside can be that half. <paramref name="mvs"/>,
    /// <paramref name="refs"/> and <paramref name="reference"/>, <paramref name="filters"/>: the 16x16 positions', as <see cref="Vp9InterEncodeKernels.SetupKernel"/> and
    /// <see cref="Vp9InterEncodeKernels.FilterKernel"/> have them.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void AreaKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> mvs, ArrayView<int> refs, ArrayView<int> filters,
        ArrayView<int> work, int log2, int shape, int phase, int reference)
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], cols16 = (miCols + 1) >> 1;
        int side = 1 << log2, half = side >> 1, cols = ((miCols - 1) >> log2) + 1;
        int unit = index, areaRow = unit / cols, miRow = areaRow << log2, miCol = (unit - areaRow * cols) << log2, at = AreaAt(a, log2, unit);
        int high = miRows - miRow >= side ? 2 : 1, wide = miCols - miCol >= side ? 2 : 1;   // halves inside the picture
        int kind = shape;
        if (phase == Final) kind = work[at + Choice];
        else if (phase == Gather)
        {
            if (shape == One)
            {
                bool valid = (high == 2 | miRows - miRow == half) & (wide == 2 | miCols - miCol == half) & high + wide > 2;
                int segment = Vp9InterEncodeKernels.SegmentOf(a, mi, miRow, miCol, log2 - 1);
                bool joins = Vp9InterEncodeKernels.JoinsSegments(a, mi);
                valid &= a[Vp9IArg.Segments + segment * Vp9IArg.SegmentStride + Vp9IArg.Reference] != Vp9Mi.IntraFrame;
                for (int q = 0; q < 4; q++)
                    if (valid & q >> 1 < high & (q & 1) < wide)
                    {
                        int row = miRow + (q >> 1) * half, col = miCol + (q & 1) * half;
                        if (log2 == 3) valid = work[AreaAt(a, 2, (row >> 2) * (((miCols - 1) >> 2) + 1) + (col >> 2)) + Valid] != 0;
                        valid &= joins | Vp9InterEncodeKernels.SegmentOf(a, mi, row, col) == segment;
                    }
                work[at + Choice] = Split;
                work[at + Valid] = valid ? 1 : 0;
            }
            bool can = work[at + Valid] != 0 & (shape == One ? high + wide == 4 : (shape == Rows ? wide : high) == 2);
            work[at + Tried] = can ? 1 : 0;
            for (int j = 0; j < 8; j++)
            {
                int h = j >> 2, k = j & 3, q = shape == One ? k : shape == Rows ? 2 * h + k : h + 2 * k;
                int block = 0, mv = 0, mv1 = 0;
                bool quarter = shape == One ? h == 0 : k < 2 & h < (shape == Rows ? high : wide);
                if (can & quarter)
                {
                    int row = miRow + (q >> 1) * half, col = miCol + (q & 1) * half;
                    if (log2 == 3)
                    {
                        int from = AreaAt(a, 2, (row >> 2) * (((miCols - 1) >> 2) + 1) + (col >> 2)) + Kept;   // as one block: every quarter is inside the picture
                        block = work[from];
                        mv = work[from + 1];
                        mv1 = work[from + 2];
                    }
                    else
                    {
                        int leaf = (row >> 1) * cols16 + (col >> 1), first = reference, second = Vp9Mi.NoRefFrame, filter = (int)Vp9Interp.EightTap;
                        if (first == 0) first = refs[leaf];
                        if (first > Vp9Mi.AltrefFrame)
                        {
                            second = first >> 2;
                            first &= 3;
                            mv1 = refs[cols16 * ((miRows + 1) >> 1) + leaf];
                        }
                        if (a[Vp9IArg.Segments + Vp9InterEncodeKernels.SegmentOf(a, mi, row, col) * Vp9IArg.SegmentStride + Vp9IArg.Still] == 0) mv = mvs[leaf];
                        if (a[Vp9IArg.FilterSelect] != 0)
                            if (Vp9InterEncodeKernels.Fraction(a, mv, mv1) != 0) filter = filters[leaf];
                        block = Pack(first, second, filter);
                    }
                }
                else if (can & shape != One & k == 2 & h < 2 & high + wide == 4)   // the whole area's
                {
                    block = work[at + Kept];
                    mv = work[at + Kept + 1];
                    mv1 = work[at + Kept + 2];
                }
                for (int before = 0; before < k; before++)
                {
                    int same = at + Candidates + (h * 4 + before) * 3;
                    if (work[same] == block & work[same + 1] == mv & work[same + 2] == mv1) block = 0;
                }
                int to = at + Candidates + j * 3;
                work[to] = block;
                work[to + 1] = mv;
                work[to + 2] = mv1;
            }
            kind = Split;
        }
        else if (work[at + Tried] == 0) kind = Split;
        else
        {
            int halves = shape == One ? 1 : shape == Rows ? high : wide, down = shape == Rows ? half : side, across = shape == Columns ? half : side;   // a block's 8x8 units
            for (int h = 0; h < halves; h++)
            {
                int best = int.MaxValue, from = at + Candidates, to = at + Kept + ((shape - 1) * 2 + h) * 4;
                int corner = ((miRow + (shape == Rows ? h * half : 0)) >> 1) * cols16 + ((miCol + (shape == Columns ? h * half : 0)) >> 1);
                for (int k = 0; k < 4; k++)
                {
                    int candidate = at + Candidates + (h * 4 + k) * 3, sum = 0;
                    if (work[candidate] != 0)
                        for (int y = 0; y < down >> 1; y++)
                            for (int x = 0; x < across >> 1; x++) sum += work[SumsAt(a, corner + y * cols16 + x) + k];
                    if (work[candidate] != 0 & sum < best)
                    {
                        best = sum;
                        from = candidate;
                    }
                }
                for (int k = 0; k < 3; k++) work[to + k] = work[from + k];
            }
            if (halves == 2)
            {
                // two halves with one vector: the area as one block says the same for less
                int first = at + Kept + (shape - 1) * 8;
                if (work[first] == work[first + 4] & work[first + 1] == work[first + 5] & work[first + 2] == work[first + 6])
                {
                    work[at + Tried] = 0;
                    kind = One;   // some of the records were used for the candidates: whole ones again, for the prices of the blocks around
                }
            }
        }
        int blocks = kind == Split ? 0 : kind == One ? 1 : kind == Rows ? high : wide;
        for (int h = 0; h < blocks; h++)
        {
            int kept = at + Kept + ((kind - 1) * 2 + h) * 4, block = work[kept], second = (block >> 2) & 3;
            Vp9InterEncodeKernels.WriteBlock(a, mi, sbBuf, miRow + (kind == Rows ? h * half : 0), miCol + (kind == Columns ? h * half : 0), kind == Columns ? half : side,
                kind == Rows ? half : side, block & 3, work[kept + 1], block >> 4, second != 0 ? second : Vp9Mi.NoRefFrame, work[kept + 2]);
        }
    }

    /// <summary>
    /// Thread = 4 * a 16x16 position + a candidate of the block of <paramref name="shape"/> it is in: what the block's prediction at this position is off by (<see cref="SumsAt"/>).
    /// The block's record for it is made in the place of one of the position's four 8x8 units. <paramref name="tmp"/>: <see cref="Vp9MotionSearchKernels.LeafBytes"/> samples a unit.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SadKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> work,
        int log2, int shape) =>
        Sad<Vp9Bits8>(index, pool, src, tmp, a, mi, work, log2, shape);

    /// <summary><see cref="SadKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Sad<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> work,
        int log2, int shape) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], cols16 = (miCols + 1) >> 1;
        int k = index & 3, leaf = index >> 2, r16 = leaf / cols16, miRow = r16 * 2, miCol = (leaf - r16 * cols16) * 2, half = 1 << log2 >> 1;
        int at = AreaAt(a, log2, (miRow >> log2) * (((miCols - 1) >> log2) + 1) + (miCol >> log2));
        if (work[at + Tried] == 0) return;
        int h = shape == One ? 0 : ((shape == Rows ? miRow : miCol) & half) != 0 ? 1 : 0, candidate = at + Candidates + (h * 4 + k) * 3, block = work[candidate];
        if (block == 0) return;
        int side = 1 << log2, blockRow = miRow & (shape == Rows ? -half : -side), blockCol = miCol & (shape == Columns ? -half : -side);
        int unit = (miRow + (k >> 1)) * miCols + miCol + (k & 1), b = unit * Vp9Mi.Stride, second = (block >> 2) & 3;
        for (int i = 0; i < Vp9Mi.Stride; i++) mi[b + i] = 0;
        mi[b + Vp9Mi.SbType] = 3 * log2 + (shape == One ? 3 : shape == Rows ? 2 : 1);   // BLOCK_16X32 7, 32X16 8, 32X32 9 .. 64X64 12
        mi[b + Vp9Mi.Ref0] = block & 3;
        mi[b + Vp9Mi.Ref1] = second != 0 ? second : Vp9Mi.NoRefFrame;
        mi[b + Vp9Mi.Interp] = block >> 4;
        mi[b + Vp9Mi.Mv0] = work[candidate + 1];
        mi[b + Vp9Mi.Mv1] = work[candidate + 2];
        int rx = (miCol - blockCol) * 8, ry = (miRow - blockRow) * 8, tmpAt = unit * Vp9MotionSearchKernels.LeafBytes;
        Vp9InterPred.PredictBlockPlaneRegion<TB>(0, 0, blockRow, blockCol, miRows, miCols, mi, b, pool, Vp9ReconKernels.RefPlane(a, block & 3, 0),
            Vp9ReconKernels.RefPlane(a, second != 0 ? second : block & 3, 0), tmp, tmpAt - ry * 16 - rx, 16, rx, ry, 16, 16, work, unit * Vp9InterPred.ScratchInts);
        int stride = a[Vp9MArg.Stride], srcAt = a[Vp9MArg.SrcAt] + miRow * 8 * stride + miCol * 8, sad = 0;
        int insideW = a[Vp9MArg.Width] - miCol * 8, insideH = a[Vp9MArg.Height] - miRow * 8;
        for (int r = 0; r < (insideH < 16 ? insideH : 16); r++)
            for (int c = 0; c < (insideW < 16 ? insideW : 16); c++)
            {
                int d = default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(tmp, tmpAt + r * 16 + c);
                sad += d < 0 ? -d : d;
            }
        work[SumsAt(a, leaf) + k] = sad;
    }

    /// <summary>
    /// Thread = an area, with the prediction of its blocks in the frame buffer. <paramref name="shape"/> from <see cref="One"/> on: what the area costs as <see cref="AreaKernel"/> set it up
    /// (before the first shape: as its quarters); the one that costs least stays. <see cref="Split"/>: the levels, eobs, skip flags and transform sizes of the blocks of this
    /// size and its halves that the records have. <paramref name="costs"/>: see <see cref="Vp9InterEncodeKernels.SetupKernel"/>, then the least that each 32x32 and each 64x64 area costs.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void LargeKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> dq, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> work, int log2, int shape) =>
        Large<Vp9Bits8>(index, pool, src, a, t, ctx, mi, sbBuf, dq, levels, costs, work, log2, shape);

    /// <summary><see cref="LargeKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Large<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> dq, ArrayView<short> levels, ArrayView<long> costs, ArrayView<int> work, int log2, int shape) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], grid = a[Vp9RArg.GridOffset];
        int side = 1 << log2, half = side >> 1, cols = ((miCols - 1) >> log2) + 1, cols16 = (miCols + 1) >> 1;
        int unit = index, areaRow = unit / cols, miRow = areaRow << log2, miCol = (unit - areaRow * cols) << log2, rec = miRow * miCols + miCol;
        int at = AreaAt(a, log2, unit), costAt = CostAt(a, log2, unit), kind = shape;
        int high = miRows - miRow >= side ? 2 : 1, wide = miCols - miCol >= side ? 2 : 1;   // halves inside the picture
        bool write = shape == Split, select = a[Vp9IArg.TxSelect] != 0, lossless = a[Vp9RArg.Lossless] != 0;
        long total = 0;
        if (write)
        {
            int size = 0;
            if (mi[grid + rec] == rec) size = mi[rec * Vp9Mi.Stride + Vp9Mi.SbType] - 3 * log2;   // 1 two columns, 2 two rows, 3 one block
            kind = size >= 1 & size <= 3 ? 4 - size : Split;
        }
        else
        {
            if (work[at + Valid] != 0)
            {
                int above = -1, left = -1;
                if (miRow != 0) above = mi[grid + rec - miCols];
                if (miCol != 0) left = mi[grid + rec - 1];
                int worth = a[Vp9IArg.Segments + Vp9InterEncodeKernels.SegmentOf(a, mi, miRow, miCol, log2 - 1) * Vp9IArg.SegmentStride + Vp9IArg.InterLambda];
                long lambda = worth;
                for (int j = shape == One ? 0 : 1; j < 2; j++)   // the quarters' partition, then this shape's
                {
                    total = (lambda * Vp9EncodeCost.Partition(t, ctx, mi, false, log2, j == 0 ? 3 : shape - 1, above, left, miRow, miCol, miRows, miCols)) >> 9;
                    if (j == 0)
                    {
                        for (int q = 0; q < 4; q++)
                            if (q >> 1 < high & (q & 1) < wide)
                            {
                                int row = miRow + (q >> 1) * half, col = miCol + (q & 1) * half;
                                long quarter = costs[log2 == 2 ? 2 * ((row >> 1) * cols16 + (col >> 1)) : CostAt(a, 2, (row >> 2) * (((miCols - 1) >> 2) + 1) + (col >> 2))];
                                total += Vp9InterEncodeKernels.Exchange(quarter, worth,
                                    a[Vp9IArg.Segments + Vp9InterEncodeKernels.SegmentOf(a, mi, row, col, log2 - 2) * Vp9IArg.SegmentStride + Vp9IArg.InterLambda]);
                            }
                        costs[costAt] = total;
                    }
                }
            }
            if (work[at + Tried] == 0) kind = Split;
        }
        int blocksHere = kind == Split ? 0 : kind == One ? 1 : kind == Rows ? high : wide;
        for (int h = 0; h < blocksHere; h++)
        {
            int blockRow = miRow + (kind == Rows ? h * half : 0), blockCol = miCol + (kind == Columns ? h * half : 0), own16 = blockRow * miCols + blockCol, b = own16 * Vp9Mi.Stride;
            int bsize = mi[b + Vp9Mi.SbType], width = (kind == Columns ? half : side) * 8, height = (kind == Rows ? half : side) * 8;   // in luma pixels
            int own = Vp9IArg.Of(mi, own16), keptTx = at + Kept + ((kind - 1) * 2 + h) * 4 + 3, maxTx = lossless ? 0 : t[Vp9T.MaxTxsizeLookup + bsize], bestTx = maxTx;
            long lambda = a[own + Vp9IArg.InterLambda];
            if (write) bestTx = work[keptTx];
            int tb = ((blockRow >> 3) * a[Vp9RArg.SbCols] + (blockCol >> 3)) * Vp9PLayout.SbStride;
            int e = tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
            int zbin = a[Vp9IArg.ZbinQ7], round = a[Vp9IArg.RoundQ7];
            int areaAt = unit * ThreadInts, eobAt = areaAt + 2048, any = 0;
            long best = long.MaxValue, coded = 0, skipped = 0;
            int tries = write | !select ? 0 : 3;   // luma with the largest transform and the two sizes below it, then every plane with the best one
            for (int m = 0; m <= tries; m++)
            {
                bool all = m == tries;
                int blockTx = all ? bestTx : maxTx - m;
                long cost = 0;
                if (select) cost = (lambda * Vp9EncodeCost.TxSize(t, ctx, maxTx, 1, blockTx)) >> 9;
                for (int plane = 0; plane < (all ? 3 : 1); plane++)
                {
                    int chroma = plane == 0 ? 0 : 1, sx = 0, sy = 0, tx = blockTx;
                    if (plane != 0)
                    {
                        sx = a[Vp9RArg.SsX];
                        sy = a[Vp9RArg.SsY];
                        tx = t[Vp9T.UvTxsizeLookup + ((bsize * 4 + blockTx) * 2 + sx) * 2 + sy];
                    }
                    int n = 4 << tx, count = n * n, across = (width >> sx) / n, blocks = across * ((height >> sy) / n);
                    int dcQ = a[own + (plane == 0 ? Vp9IArg.YDc : Vp9IArg.UvDc)], acQ = a[own + (plane == 0 ? Vp9IArg.YAc : Vp9IArg.UvAc)];
                    int stride = a[Vp9RArg.Cur + plane * 4 + 1];
                    for (int k = 0; k < blocks & cost < best; k++)
                    {
                        int down = k / across, right = k - down * across;
                        int x = (blockCol * 8 >> sx) + right * n, y = (blockRow * 8 >> sy) + down * n, pixel = y * stride + x;
                        int predAt = a[Vp9RArg.Cur + plane * 4] + pixel, srcAt = a[Vp9IArg.SrcY + plane] + pixel;
                        // no residual past the picture's edge (Vp9InterEncodeKernels.ForwardKernel)
                        int insideW = ((a[Vp9MArg.Width] + sx) >> sx) - x, insideH = ((a[Vp9MArg.Height] + sy) >> sy) - y;
                        for (int r = 0; r < n; r++)
                            for (int c = 0; c < n; c++)
                                work[areaAt + r * n + c] = r < insideH & c < insideW ? default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(pool, predAt + r * stride + c) : 0;
                        if (lossless) Vp9ForwardWht4x4Gpu.TransformInPlace(work, areaAt);
                        else Transform(work, t, areaAt, n);
                        int aboveSet = 1, leftSet = 0;   // outside the block: one of the two, as its middle case
                        if (down > 0) aboveSet = work[eobAt + k - across] > 0 ? 1 : 0;
                        if (right > 0) leftSet = work[eobAt + k - 1] > 0 ? 1 : 0;
                        cost += Vp9EncodeCost.Levels(work.SubView(areaAt, 1024), ctx, t, tx, Vp9PScan.Offset(tx, 0), tx * 4 + chroma * 2 + 1, aboveSet + leftSet, dcQ, acQ,
                            zbin, round, lambda, a[Vp9RArg.BitDepth], lossless, out int eob, out long nothing);
                        work[eobAt + k] = eob;
                        if (all)
                        {
                            any |= eob;
                            skipped += nothing;
                        }
                        if (write)
                        {
                            sbBuf[tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane] + k] = eob;
                            int dqAt = sbBuf[e + Vp9PLayout.BlkDqY + plane] + k * count;
                            for (int i = 0; i < count; i++)
                            {
                                int level = work[areaAt + i], magnitude = (level < 0 ? -level : level) * (i == 0 ? dcQ : acQ);
                                if (tx == 3) magnitude >>= 1;   // vp9_decode_block_tokens: (val * dqv) >> dq_shift, then the sign
                                levels[dqAt + i] = (short)level;
                                dq[dqAt + i] = level < 0 ? -magnitude : magnitude;
                            }
                        }
                    }
                }
                if (all) coded = cost;
                else if (cost < best)
                {
                    best = cost;
                    bestTx = blockTx;
                }
                if (m == tries - 1) best = long.MaxValue;   // the last round is not cut short
            }
            int skipProb = ctx[Vp9Ctx.Skip + 1];
            skipped += (lambda * Vp9EncodeCost.Bit(t, 1, skipProb)) >> 9;
            coded += (lambda * Vp9EncodeCost.Bit(t, 0, skipProb)) >> 9;
            bool skip = any == 0 | skipped <= coded | a[own + Vp9IArg.Still] != 0;
            if (write)
            {
                mi[b + Vp9Mi.Skip] = skip ? 1 : 0;
                mi[b + Vp9Mi.TxSize] = skip ? maxTx : bestTx;   // a skipped block codes no size: decoders take the largest
            }
            else
            {
                int above = -1, left = -1, reference = mi[b + Vp9Mi.Ref0], reference1 = mi[b + Vp9Mi.Ref1];
                if (blockRow != 0) above = mi[grid + own16 - miCols];
                if (blockCol != 0) left = mi[grid + own16 - 1];
                total += (skip ? skipped : coded) + ((lambda * Vp9EncodeCost.InterMode(t, ctx, mi, reference, reference1, Vp9EncodeCost.Pair(a, reference, reference1), false,
                    mi[b + Vp9Mi.Mv0], mi[b + Vp9Mi.Mv1], a[Vp9IArg.FilterSelect] != 0 ? mi[b + Vp9Mi.Interp] : -1, above, left, a[Vp9MArg.VectorFlags] != 0)) >> 9);
                work[keptTx] = bestTx;
            }
        }
        if (!write & kind != Split)
            if (total < costs[costAt])
            {
                costs[costAt] = total;
                work[at + Choice] = kind;
            }
    }

    /// <summary>
    /// The DCT of the <paramref name="n"/> x <paramref name="n"/> residual (4 to 32, raster) at <paramref name="at"/>, in place, through the 1024 ints after it: 8 times
    /// the orthonormal transform, as the smaller ones here have it. (VP9's own 32x32 coefficients are half of that, and so is what a level stands for.)
    /// </summary>
    internal static void Transform(ArrayView<int> work, ArrayView<int> t, int at, int n)
    {
        int step = 32 / n, down = n == 32 ? 10 : n == 16 ? 9 : n == 8 ? 8 : 7;
        for (int pass = 0; pass < 2; pass++)   // the columns, then the rows
            for (int line = 0; line < n; line++)
                for (int u = 0; u < n; u++)
                {
                    int high = 0, low = 0;
                    for (int k = 0; k < n; k++)
                    {
                        // 16384 cos((2k + 1) u pi / 2n), the first frequency's 1 / sqrt(2)
                        int c = t[Vp9EncT.Cosine + (u == 0 ? 16 : ((2 * k + 1) * u * step) & 127)];
                        int v = pass == 0 ? work[at + k * n + line] : work[at + 1024 + line * n + k];
                        // the rows' inputs have 18 bits, 22 with 12-bit samples: their products are summed in two parts, so that each sum fits 32
                        high += (v >> 9) * c;
                        low += (v & 511) * c;
                    }
                    // four fraction bits after the columns, none after the rows
                    if (pass == 0) work[at + 1024 + u * n + line] = ((high << 9) + low + 512) >> 10;
                    else work[at + line * n + u] = (high + (low >> 9) + (1 << down >> 1)) >> down;
                }
    }
}

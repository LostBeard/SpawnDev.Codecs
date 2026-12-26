// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 inter frame encoder, the motion search (Plans/PLAN-VP9-Encoder-Inter-Frames.md, stage 2): one MV per leaf
// (16x16 position), every leaf independent of the others, so each launch is one thread per leaf (or per pixel).
//
//   DownsampleKernel  2x2 box filter: the source and the reference luma at 1/2 and 1/4 size (a pyramid)
//   FullPelKernel     coarse to fine: every offset within +-8 at 1/4 size (+-32 pixels), +-2 around it at 1/2 size,
//                     +-2 at full size: sum of absolute differences, a small cost on the MV's length (zero motion and
//                     short MVs win ties, so flat areas do not get noise for MVs)
//   RefineKernel      a few candidates per leaf, each scored on the prediction the decoder will really make
//                     (Vp9InterPred.PredictBlockPlane: the EIGHTTAP filter, the edge handling): the half-pel
//                     neighbours, then the quarter-pel neighbours, then the neighbouring leaves' MVs and zero (a leaf
//                     that takes a neighbour's MV is coded NEARESTMV / NEARMV instead of NEWMV + the MV)
//   VectorFlagsKernel where vectors may have eighths of a pixel, per superblock; then RefineKernel tries them for each leaf's own reference
//   SmallRefineKernel the same for every 8x8 unit, from the MVs of its leaf and the leaves around it: the MVs of a leaf split in four;
//                     then for its halves of 16x8 and of 8x16, from those and the MVs of their two units
//
// The search only chooses MVs. The prediction, and so the reference the encoder keeps, is made by the decoder's
// InterPredictKernel from the MVs in the mode info, whatever the search did.

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>The motion search's frame arguments, after the encoder's (<see cref="Vp9IArg"/>).</summary>
internal static class Vp9MArg
{
    /// <summary>The picture's size (crop), and the pyramid levels' sizes.</summary>
    public const int Width = Vp9IArg.Count, Height = Width + 1, HalfW = Width + 2, HalfH = Width + 3, QuarterW = Width + 4, QuarterH = Width + 5;
    /// <summary>The source's and the reference's luma: stride (both), absolute offsets in the source buffer and the pool.</summary>
    public const int Stride = Width + 6, SrcAt = Width + 7, RefAt = Width + 8;
    /// <summary>Cost (in SAD units) of a pixel of MV length in the full-pel search.</summary>
    public const int LengthCost = Width + 9;
    /// <summary>Cost (in SAD units) of an MV that is none of the leaf's neighbours' and not zero: a NEWMV.</summary>
    public const int NewMvCost = Width + 10;
    /// <summary>Where the superblocks' vector flags start in the mode info buffer (<see cref="Vp9MotionSearchKernels.VectorFlagsKernel"/>); 0: no vector has eighths of a pixel.</summary>
    public const int VectorFlags = Width + 11;
    public const int Count = Width + 12;
}

internal static class Vp9MotionSearchKernels
{
    /// <summary>The search range at 1/4 size (+-8 = +-32 pixels) and the refinement range at 1/2 and full size.</summary>
    public const int CoarseRange = 8, FineRange = 2;
    /// <summary>Prediction scratch per leaf (one 16x16 block), in samples: bytes with 8 bits.</summary>
    public const int LeafBytes = 256;

    /// <summary>
    /// One thread per pixel of the smaller plane (launch <paramref name="dstW"/> x its height): the rounded mean of the
    /// 2x2 pixels of the larger one (positions past its edge repeat the edge).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void DownsampleKernel(Index1D index, ArrayView<byte> src, ArrayView<byte> dst, int srcAt, int srcStride, int srcW, int srcH,
        int dstAt, int dstW) =>
        Downsample<Vp9Bits8>(index, src, dst, srcAt, srcStride, srcW, srcH, dstAt, dstW);

    /// <summary><see cref="DownsampleKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Downsample<TB>(Index1D index, ArrayView<byte> src, ArrayView<byte> dst, int srcAt, int srcStride, int srcW, int srcH,
        int dstAt, int dstW) where TB : struct, IVp9Bits
    {
        int y = index / dstW, x = index - y * dstW;
        int x0 = 2 * x, x1 = x0 + 1, y0 = 2 * y, y1 = y0 + 1;
        if (x1 > srcW - 1) x1 = srcW - 1;
        if (y1 > srcH - 1) y1 = srcH - 1;
        int r0 = srcAt + y0 * srcStride, r1 = srcAt + y1 * srcStride;
        int sum = default(TB).Get(src, r0 + x0) + default(TB).Get(src, r0 + x1) + default(TB).Get(src, r1 + x0) + default(TB).Get(src, r1 + x1);
        default(TB).Set(dst, dstAt + (int)index, (sum + 2) >> 2);
    }

    /// <summary>
    /// Sum of absolute differences between the <paramref name="w"/> x <paramref name="h"/> block of the current plane at
    /// (x, y) and the reference plane's block at (x + dx, y + dy); positions outside a plane repeat its edge.
    /// </summary>
    private static int Sad<TB>(ArrayView<byte> cur, int curAt, ArrayView<byte> reference, int refAt, int stride, int planeW, int planeH,
        int x, int y, int w, int h, int dx, int dy) where TB : struct, IVp9Bits
    {
        int sad = 0;
        for (int r = 0; r < h; r++)
        {
            int cy = y + r, ry = cy + dy;
            if (cy < 0) cy = 0;
            if (cy > planeH - 1) cy = planeH - 1;
            if (ry < 0) ry = 0;
            if (ry > planeH - 1) ry = planeH - 1;
            for (int c = 0; c < w; c++)
            {
                int cx = x + c, rx = cx + dx;
                if (cx < 0) cx = 0;
                if (cx > planeW - 1) cx = planeW - 1;
                if (rx < 0) rx = 0;
                if (rx > planeW - 1) rx = planeW - 1;
                int d = default(TB).Get(cur, curAt + cy * stride + cx) - default(TB).Get(reference, refAt + ry * stride + rx);
                sad += d < 0 ? -d : d;
            }
        }
        return sad;
    }

    /// <summary>
    /// One thread per leaf: its full-pel MV, coarse to fine over the pyramid (<paramref name="quarter"/> and
    /// <paramref name="half"/> hold the source's plane then the reference's, tightly packed; the full size planes are
    /// in <paramref name="src"/> and <paramref name="pool"/>). Writes the MV (1/8 pixel) to <paramref name="mvs"/>.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FullPelKernel(Index1D index, ArrayView<byte> quarter, ArrayView<byte> half, ArrayView<byte> src, ArrayView<byte> pool,
        ArrayView<int> a, ArrayView<int> mvs) =>
        FullPel<Vp9Bits8>(index, quarter, half, src, pool, a, mvs);

    /// <summary><see cref="FullPelKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void FullPel<TB>(Index1D index, ArrayView<byte> quarter, ArrayView<byte> half, ArrayView<byte> src, ArrayView<byte> pool,
        ArrayView<int> a, ArrayView<int> mvs) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        int cols16 = (miCols + 1) >> 1;
        int r16 = index / cols16, c16 = index - r16 * cols16;
        int shape = Vp9InterEncodeKernels.LeafShape(r16 * 2, c16 * 2, miRows, miCols);
        int bw = shape == 0 | shape == 1 ? 16 : 8, bh = shape == 0 | shape == 2 ? 16 : 8;
        int x = c16 * 16, y = r16 * 16;
        int lengthCost = a[Vp9MArg.LengthCost];

        // 1/4 size: an 8x8 window around the leaf's 4x4 (32x32 pixels of picture), every offset in the range
        int qw = a[Vp9MArg.QuarterW], qh = a[Vp9MArg.QuarterH];
        int bestX = 0, bestY = 0, best = int.MaxValue;
        for (int dy = -CoarseRange; dy <= CoarseRange; dy++)
            for (int dx = -CoarseRange; dx <= CoarseRange; dx++)
            {
                int cost = Sad<TB>(quarter, 0, quarter, qw * qh, qw, qw, qh, (x >> 2) - 2, (y >> 2) - 2, 8, 8, dx, dy) * 16
                    + ((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy)) * lengthCost;
                if (cost < best)
                {
                    best = cost;
                    bestX = dx;
                    bestY = dy;
                }
            }
        // 1/2 size: the leaf's own 8x8, around twice the 1/4 size offset
        int hw = a[Vp9MArg.HalfW], hh = a[Vp9MArg.HalfH];
        int cx = bestX * 2, cy = bestY * 2;
        best = int.MaxValue;
        for (int dy = cy - FineRange; dy <= cy + FineRange; dy++)
            for (int dx = cx - FineRange; dx <= cx + FineRange; dx++)
            {
                int cost = Sad<TB>(half, 0, half, hw * hh, hw, hw, hh, x >> 1, y >> 1, bw >> 1, bh >> 1, dx, dy) * 4
                    + ((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy)) * lengthCost * 2;
                if (cost < best)
                {
                    best = cost;
                    bestX = dx;
                    bestY = dy;
                }
            }
        // full size: the leaf, around twice the 1/2 size offset
        int w = a[Vp9MArg.Width], h = a[Vp9MArg.Height], stride = a[Vp9MArg.Stride];
        cx = bestX * 2;
        cy = bestY * 2;
        best = int.MaxValue;
        for (int dy = cy - FineRange; dy <= cy + FineRange; dy++)
            for (int dx = cx - FineRange; dx <= cx + FineRange; dx++)
            {
                int cost = Sad<TB>(src, a[Vp9MArg.SrcAt], pool, a[Vp9MArg.RefAt], stride, w, h, x, y, bw, bh, dx, dy)
                    + ((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy)) * lengthCost;
                if (cost < best)
                {
                    best = cost;
                    bestX = dx;
                    bestY = dy;
                }
            }
        mvs[index] = Vp9ParseKernels.PackMv(bestY * 8, bestX * 8);
    }

    /// <summary>
    /// One thread per leaf, after <see cref="Vp9InterEncodeKernels.SetupKernel"/>: of a few candidate MVs, the one whose
    /// real prediction (<see cref="Vp9InterPred.PredictBlockPlane"/>, luma) is nearest to the source, into the leaf's
    /// mode info record and <paramref name="mvsOut"/>. The candidates start from the leaf's MV in <paramref name="mvsIn"/>:
    /// <paramref name="mode"/> 0 its 8 half-pel neighbours, 1 its 8 quarter-pel neighbours, 2 zero and the MVs of the
    /// leaves to the left, above, right and below (from <paramref name="mvsIn"/>: every leaf reads the same snapshot), 3 its 8 neighbours an eighth of a pixel away.
    /// One prediction call site, in the candidate loop. <paramref name="reference"/>: the frame searched (LAST 1, GOLDEN 2, ALTREF 3); 0: each leaf's own, in its record, and
    /// only vectors that <see cref="VectorFlagsKernel"/>'s flags allow. Leaves with two references keep their vectors then.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RefineKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a,
        ArrayView<int> mi, ArrayView<int> mvsIn, ArrayView<int> mvsOut, ArrayView<int> scratch, int mode, int reference) =>
        Refine<Vp9Bits8>(index, pool, src, tmp, a, mi, mvsIn, mvsOut, scratch, mode, reference);

    /// <summary><see cref="RefineKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Refine<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a,
        ArrayView<int> mi, ArrayView<int> mvsIn, ArrayView<int> mvsOut, ArrayView<int> scratch, int mode, int reference) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        int cols16 = (miCols + 1) >> 1, rows16 = (miRows + 1) >> 1;
        int r16 = index / cols16, c16 = index - r16 * cols16;
        int miRow = r16 * 2, miCol = c16 * 2;
        int shape = Vp9InterEncodeKernels.LeafShape(miRow, miCol, miRows, miCols);
        int bw = shape == 0 | shape == 1 ? 16 : 8, bh = shape == 0 | shape == 2 ? 16 : 8;
        int b = (miRow * miCols + miCol) * Vp9Mi.Stride;
        int stride = a[Vp9MArg.Stride];
        int srcAt = a[Vp9MArg.SrcAt] + r16 * 16 * stride + c16 * 16;
        int tmpAt = index * LeafBytes;
        bool own = reference == 0, small = false, even = false, alone = true;
        int from = reference;
        if (own)
        {
            int flags = a[Vp9MArg.VectorFlags] + 2 * ((miRow >> 3) * a[Vp9RArg.SbCols] + (miCol >> 3));
            small = mi[flags] != 0;
            even = mi[flags + 1] == 0;
            from = mi[b + Vp9Mi.Ref0];
            alone = mi[b + Vp9Mi.Ref1] <= Vp9Mi.IntraFrame;
        }
        var plane = Vp9ReconKernels.RefPlane(a, from, 0);
        int center = mvsIn[index];
        int step = mode == 0 ? 4 : mode == 1 ? 2 : 1;   // half-pel, quarter-pel, eighths (1/8 pixel units)
        int newMvCost = a[Vp9MArg.NewMvCost];

        // merge pass: the leaf's own MV is free too when it is zero or a neighbouring leaf already has it
        bool centerFree = center == 0;
        if (mode == 2)
            for (int k = 0; k < 4; k++)
            {
                int nr = r16 + (k == 1 ? -1 : k == 3 ? 1 : 0), nc = c16 + (k == 0 ? -1 : k == 2 ? 1 : 0);
                if (nr >= 0 & nc >= 0 & nr < rows16 & nc < cols16)
                {
                    int theirs = from;
                    if (own) theirs = mi[(nr * miCols + nc) * 2 * Vp9Mi.Stride + Vp9Mi.Ref0];
                    if (theirs == from & mvsIn[nr * cols16 + nc] == center) centerFree = true;
                }
            }

        // score only the pixels inside the picture (an edge leaf reaches into the padding)
        int insideW = a[Vp9MArg.Width] - c16 * 16, insideH = a[Vp9MArg.Height] - r16 * 16;
        if (bw > insideW) bw = insideW;
        if (bh > insideH) bh = insideH;

        int bestMv = center, best = int.MaxValue;
        for (int k = 0; k < 9; k++)
        {
            // candidate k: 0 = the leaf's MV; then the 8 sub-pel neighbours, or zero and the 4 neighbouring leaves' MVs
            int cand = center;
            bool valid = k == 0;
            bool free = centerFree;   // costs no MV in the stream: zero, or a neighbouring leaf's MV
            if (mode == 2)
            {
                if (k == 1)
                {
                    cand = 0;
                    valid = true;
                }
                else if (k >= 2 & k <= 5)
                {
                    int nr = r16, nc = c16;
                    if (k == 2) nc = c16 - 1;
                    if (k == 3) nr = r16 - 1;
                    if (k == 4) nc = c16 + 1;
                    if (k == 5) nr = r16 + 1;
                    valid = nr >= 0 & nc >= 0 & nr < rows16 & nc < cols16;
                    if (valid)
                    {
                        cand = mvsIn[nr * cols16 + nc];
                        if (own) valid = mi[(nr * miCols + nc) * 2 * Vp9Mi.Stride + Vp9Mi.Ref0] == from;   // a decoder predicts it only for the same reference
                    }
                }
                if (k != 0) free = true;
                if (cand == center & k != 0) valid = false;   // already scored
            }
            else if (k != 0)
            {
                int j = k - 1 + (k > 4 ? 1 : 0);   // 0..8 without the centre (4): a 3x3 neighbourhood
                cand = Vp9ParseKernels.PackMv(Vp9ParseKernels.MvRow(center) + (j / 3 - 1) * step, Vp9ParseKernels.MvCol(center) + (j % 3 - 1) * step);
                valid = true;
            }
            if (k != 0) valid &= alone & Fits(cand, small, even);
            if (valid)
            {
                mi[b + Vp9Mi.Mv0] = cand;
                Vp9InterPred.PredictBlockPlane<TB>(0, 0, miRow, miCol, miRows, miCols, mi, b, pool, plane, plane, tmp, tmpAt, 16,
                    scratch, index * Vp9InterPred.ScratchInts);
                int sad = 0;
                for (int r = 0; r < bh; r++)
                    for (int c = 0; c < bw; c++)
                    {
                        int d = default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(tmp, tmpAt + r * 16 + c);
                        sad += d < 0 ? -d : d;
                    }
                // in the merge pass an MV of the leaf's own costs a NEWMV unless it is zero
                int cost = sad + (mode == 2 & !free ? newMvCost : 0);
                if (cost < best)
                {
                    best = cost;
                    bestMv = cand;
                }
            }
        }
        mi[b + Vp9Mi.Mv0] = bestMv;
        mvsOut[index] = bestMv;
    }

    /// <summary><see cref="PairRefine"/>'s steps after those by <see cref="PairSteps"/>: taking the vectors of others.</summary>
    public const int PairMerge = 8;
    /// <summary>The steps of the first ones, in 1/8 pixels, four bits each: whole pixels twice, halves, quarters, each for either vector.</summary>
    private const int PairSteps = 0x2488;

    /// <summary><see cref="PairRefine"/> for bytes.</summary>
    public static void PairRefineKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> vectors,
        ArrayView<int> scratch, int mode, int set) =>
        PairRefine<Vp9Bits8>(index, pool, src, tmp, a, mi, vectors, scratch, mode, set);

    /// <summary>
    /// One thread per leaf, whose block has two references (<see cref="Vp9InterEncodeKernels.CompoundKernel"/>, 0): of a few pairs of vectors, the one with which the mean of both predictions
    /// is nearest to the source, as libvpx's joint_motion_search does it. In <paramref name="vectors"/> are three sets of what that kernel reads: the leaves' vectors in each frame. The
    /// pairs come from set <paramref name="set"/> (0 or 1), the better ones go to the other; the third set has the vectors that were found in each frame alone. <paramref name="mode"/>
    /// below <see cref="PairMerge"/>: one of the two vectors, by its lowest bit, moves to its 8 neighbours, the other stays. <see cref="PairMerge"/>: the leaf can also take both vectors as
    /// they were found alone, zero, or those of the leaf to the left, above, right or below.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void PairRefine<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> vectors,
        ArrayView<int> scratch, int mode, int set) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        int cols16 = (miCols + 1) >> 1, rows16 = (miRows + 1) >> 1, leaves = cols16 * rows16;
        int r16 = index / cols16, c16 = index - r16 * cols16, miRow = r16 * 2, miCol = c16 * 2;
        int shape = Vp9InterEncodeKernels.LeafShape(miRow, miCol, miRows, miCols);
        int bw = shape == 0 | shape == 1 ? 16 : 8, bh = shape == 0 | shape == 2 ? 16 : 8;
        int unit = miRow * miCols + miCol, b = unit * Vp9Mi.Stride;
        int stride = a[Vp9MArg.Stride], srcAt = a[Vp9MArg.SrcAt] + r16 * 16 * stride + c16 * 16, tmpAt = index * LeafBytes;
        int first = mi[b + Vp9Mi.Ref0], second = mi[b + Vp9Mi.Ref1];
        // where the frames' vectors begin in a set
        int at0 = (a[Vp9IArg.SameFrame + first] - 1) * leaves, at1 = (a[Vp9IArg.SameFrame + second] - 1) * leaves, sets = 3 * leaves, now = set * sets;
        int center0 = vectors[now + at0 + index], center1 = vectors[now + at1 + index];
        bool merge = mode == PairMerge, still = a[Vp9IArg.Of(mi, unit) + Vp9IArg.Still] != 0;
        int step = merge ? 0 : (PairSteps >> ((mode >> 1) * 4)) & 15;
        // a pair of the leaf's own costs two vectors in the stream
        int pairCost = a[Vp9MArg.NewMvCost] * 2;
        int insideW = a[Vp9MArg.Width] - c16 * 16, insideH = a[Vp9MArg.Height] - r16 * 16;
        if (bw > insideW) bw = insideW;
        if (bh > insideH) bh = insideH;

        int best0 = center0, best1 = center1, best = int.MaxValue;
        for (int k = 0; k < 9; k++)
        {
            int mv0 = center0, mv1 = center1;
            bool valid = k == 0, free = false;
            if (merge)
            {
                if (k == 1)
                {
                    mv0 = vectors[2 * sets + at0 + index];
                    mv1 = vectors[2 * sets + at1 + index];
                    valid = true;
                }
                else if (k >= 2 & k <= 6)
                {
                    int nr = r16, nc = c16;
                    if (k == 2) nc = c16 - 1;
                    if (k == 3) nr = r16 - 1;
                    if (k == 4) nc = c16 + 1;
                    if (k == 5) nr = r16 + 1;
                    valid = nr >= 0 & nc >= 0 & nr < rows16 & nc < cols16;
                    free = true;
                    if (valid)
                    {
                        mv0 = vectors[now + at0 + nr * cols16 + nc];
                        mv1 = vectors[now + at1 + nr * cols16 + nc];
                    }
                    if (k == 6)
                    {
                        mv0 = 0;
                        mv1 = 0;
                    }
                }
            }
            else if (k != 0)
            {
                int j = k - 1 + (k > 4 ? 1 : 0);   // 0..8 without the centre (4): a 3x3 neighbourhood
                int from = (mode & 1) == 0 ? center0 : center1;
                int moved = Vp9ParseKernels.PackMv(Vp9ParseKernels.MvRow(from) + (j / 3 - 1) * step, Vp9ParseKernels.MvCol(from) + (j % 3 - 1) * step);
                if ((mode & 1) == 0) mv0 = moved;
                else mv1 = moved;
                valid = true;
            }
            if (k != 0) valid &= !still;
            if (valid)
            {
                mi[b + Vp9Mi.Mv0] = mv0;
                mi[b + Vp9Mi.Mv0 + 1] = mv1;
                Vp9InterPred.PredictBlockPlane<TB>(0, 0, miRow, miCol, miRows, miCols, mi, b, pool, Vp9ReconKernels.RefPlane(a, first, 0), Vp9ReconKernels.RefPlane(a, second, 0), tmp, tmpAt, 16,
                    scratch, index * Vp9InterPred.ScratchInts);
                int cost = merge & !free ? pairCost : 0;
                for (int r = 0; r < bh; r++)
                    for (int c = 0; c < bw; c++)
                    {
                        int d = default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(tmp, tmpAt + r * 16 + c);
                        cost += d < 0 ? -d : d;
                    }
                // of the same cost: the later one, which others have too
                if (cost < best | (cost == best & free))
                {
                    best = cost;
                    best0 = mv0;
                    best1 = mv1;
                }
            }
        }
        int other = (1 - set) * sets;
        vectors[other + at0 + index] = best0;
        vectors[other + at1 + index] = best1;
    }

    /// <summary>Whether a superblock with the flags <paramref name="small"/> and <paramref name="even"/> (no eighths) can have the vector.</summary>
    private static bool Fits(int mv, bool small, bool even) => (!small | Vp9ParseKernels.UseMvHp(mv)) & (!even | (mv & 0x10001) == 0);

    /// <summary>
    /// One thread per superblock: where vectors may have eighths of a pixel, as two flags at <see cref="Vp9MArg.VectorFlags"/> + 2 * superblock in <paramref name="mi"/>. A stream
    /// can only have such a vector where the one a decoder predicts for the block is short (<see cref="Vp9ParseKernels.UseMvHp"/>), and it predicts from the blocks above and
    /// left, at most three 8x8 units away (mv_ref_blocks), and from the frame before at the same place. <paramref name="phase"/> 0, the first flag: all vectors of this
    /// superblock are short, those of its 16x16 positions (one block each, in their records) and those of the frame before (<paramref name="maps"/> from
    /// <paramref name="previous"/> on; -1: decoders do not look at it). The passes after this one keep them short. 1, the second flag: that is so here and in the superblocks
    /// left, above and between those two. Then every vector here may have eighths, whatever the modes and references are, and no block has to know what is predicted for it.
    /// (Decoders also clamp what they predict to the block's surroundings, but no block here reaches past the picture's edge, and for those short vectors stay as they are.)
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void VectorFlagsKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> maps, int previous, int phase)
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], sbCols = a[Vp9RArg.SbCols], flags = a[Vp9MArg.VectorFlags];
        int sb = index, sbRow = sb / sbCols, sbCol = sb - sbRow * sbCols;
        bool all = true;
        if (phase == 0)
        {
            for (int k = 0; k < 64; k++)
            {
                int miRow = sbRow * 8 + (k >> 3), miCol = sbCol * 8 + (k & 7);
                if (miRow < miRows & miCol < miCols)
                {
                    int rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride, at = previous + rec * Vp9PLayout.MvStride;
                    for (int r = 0; r < 2; r++)
                    {
                        if ((k & 9) == 0)   // even row, even column: a position's record
                            if (mi[b + Vp9Mi.Ref0 + r] > Vp9Mi.IntraFrame) all &= Vp9ParseKernels.UseMvHp(mi[b + Vp9Mi.Mv0 + r]);
                        if (previous >= 0)
                            if (maps[at + r] > Vp9Mi.IntraFrame) all &= Vp9ParseKernels.UseMvHp(maps[at + 2 + r]);
                    }
                }
            }
        }
        else
            for (int k = 0; k < 4; k++)
            {
                int row = sbRow - (k >> 1), col = sbCol - (k & 1);
                if (row >= 0 & col >= 0) all &= mi[flags + 2 * (row * sbCols + col)] != 0;
            }
        mi[flags + 2 * sb + phase] = all ? 1 : 0;
    }

    /// <summary>
    /// One thread per 8x8 unit of the picture (launch miCols x miRows): the vector it would have as a block of its own, to <paramref name="mvsOut"/>. Candidates: its
    /// leaf's, zero and those of the leaves around (<paramref name="mvs"/>), then twice the 8 full-pel neighbours of the best so far, its half-pel and its quarter-pel
    /// neighbours, and where <see cref="VectorFlagsKernel"/> allows them those an eighth of a pixel away.
    /// <paramref name="part"/>: <see cref="Vp9InterEncodeKernels.Quarters"/> as said; then <see cref="Vp9InterEncodeKernels.Rows"/> or <see cref="Vp9InterEncodeKernels.Columns"/>:
    /// the vectors of a leaf's two halves, in the threads of their first units, with those of their two units among the candidates and no full-pel steps. Each kind has its own
    /// place in <paramref name="mvsOut"/>, one int per unit of the picture.
    /// Uses the mode info record at the unit's position for the prediction: <see cref="Vp9InterEncodeKernels.SetupKernel"/> writes the records after it.
    /// <paramref name="reference"/>: the frame searched; 0: the leaf's own (of two the first), in <paramref name="refs"/>.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SmallRefineKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a,
        ArrayView<int> mi, ArrayView<int> mvs, ArrayView<int> refs, ArrayView<int> mvsOut, ArrayView<int> scratch, int reference, int part) =>
        SmallRefine<Vp9Bits8>(index, pool, src, tmp, a, mi, mvs, refs, mvsOut, scratch, reference, part);

    /// <summary><see cref="SmallRefineKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SmallRefine<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a,
        ArrayView<int> mi, ArrayView<int> mvs, ArrayView<int> refs, ArrayView<int> mvsOut, ArrayView<int> scratch, int reference, int part) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        int cols16 = (miCols + 1) >> 1, rows16 = (miRows + 1) >> 1;
        int miRow = index / miCols, miCol = index - miRow * miCols, r16 = miRow >> 1, c16 = miCol >> 1;
        bool quarter = part == Vp9InterEncodeKernels.Quarters, row = part == Vp9InterEncodeKernels.Rows, idle = false;
        if (!quarter) idle = (miRow | 1) >= miRows | (miCol | 1) >= miCols | ((row ? miCol : miRow) & 1) != 0;   // halves only of positions inside the picture
        if (idle) return;
        int wide = row ? 16 : 8, high = quarter | row ? 8 : 16;
        int b = index * Vp9Mi.Stride, from = reference;
        if (from == 0) from = refs[r16 * cols16 + c16] & 3;   // of two references the first
        for (int k = 0; k < Vp9Mi.Stride; k++) mi[b + k] = 0;
        mi[b + Vp9Mi.SbType] = Vp9Mi.Block8x8 + (quarter ? 0 : row ? 2 : 1);   // BLOCK_8X16 4, BLOCK_16X8 5
        mi[b + Vp9Mi.Ref0] = from;
        mi[b + Vp9Mi.Ref1] = Vp9Mi.NoRefFrame;
        mi[b + Vp9Mi.Interp] = (int)Vp9Interp.EightTap;
        int stride = a[Vp9MArg.Stride], srcAt = a[Vp9MArg.SrcAt] + miRow * 8 * stride + miCol * 8;
        int tmpAt = quarter ? index * 64 : (r16 * cols16 + c16) * LeafBytes + ((row ? miRow : miCol) & 1) * (LeafBytes / 2);
        var plane = Vp9ReconKernels.RefPlane(a, from, 0);
        int newMvCost = a[Vp9MArg.NewMvCost];
        // what is around already, the vectors of a half's units, the rings
        int flags = a[Vp9MArg.VectorFlags], known = quarter ? 6 : 8, tries = known + (quarter ? 4 : 2) * 8;
        bool small = false, even = false;
        if (flags != 0)
        {
            flags += 2 * ((miRow >> 3) * a[Vp9RArg.SbCols] + (miCol >> 3));
            small = mi[flags] != 0;
            even = mi[flags + 1] == 0;
            if (!even) tries += 8;
        }
        // only the pixels inside the picture
        int w = a[Vp9MArg.Width] - miCol * 8, h = a[Vp9MArg.Height] - miRow * 8;
        if (w > wide) w = wide;
        if (h > high) h = high;

        int own = mvs[r16 * cols16 + c16], bestMv = own, centre = own, best = int.MaxValue;
        for (int k = 0; k < tries; k++)
        {
            int cand = own;
            bool valid = true, free = k < 6;   // free: a vector that is around already
            if (k == 1) cand = 0;
            else if (free & k > 1)
            {
                int nr = r16 + (k == 3 ? -1 : k == 5 ? 1 : 0), nc = c16 + (k == 2 ? -1 : k == 4 ? 1 : 0);
                valid = nr >= 0 & nc >= 0 & nr < rows16 & nc < cols16;
                if (valid) cand = mvs[nr * cols16 + nc];
            }
            else if (k > 1 & k < known) cand = mvsOut[index + (k == 6 ? 0 : row ? 1 : miCols)];
            else if (k >= known)
            {
                int ring = ((k - known) >> 3) + (quarter ? 0 : 2), j = (k - known) & 7;
                if (j == 0) centre = bestMv;
                if (j > 3) j++;   // 0..8 without the centre (4): a 3x3 neighbourhood
                int step = ring < 2 ? 8 : ring == 2 ? 4 : ring == 3 ? 2 : 1;
                cand = Vp9ParseKernels.PackMv(Vp9ParseKernels.MvRow(centre) + (j / 3 - 1) * step, Vp9ParseKernels.MvCol(centre) + (j % 3 - 1) * step);
            }
            if (k > 0 & k < known & cand == own) valid = false;   // already scored
            valid &= Fits(cand, small, even);
            if (valid)
            {
                mi[b + Vp9Mi.Mv0] = cand;
                Vp9InterPred.PredictBlockPlane<TB>(0, 0, miRow, miCol, miRows, miCols, mi, b, pool, plane, plane, tmp, tmpAt, wide,
                    scratch, index * Vp9InterPred.ScratchInts);
                int cost = free ? 0 : newMvCost;
                for (int r = 0; r < h; r++)
                    for (int c = 0; c < w; c++)
                    {
                        int d = default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(tmp, tmpAt + r * wide + c);
                        cost += d < 0 ? -d : d;
                    }
                if (cost < best)
                {
                    best = cost;
                    bestMv = cand;
                }
            }
        }
        mvsOut[(part - 1) * miRows * miCols + index] = bestMv;   // Vp9InterEncodeKernels.SetupKernel reads each kind there
    }

    /// <summary>
    /// One thread per 8x8 unit of the picture (launch miCols x miRows), after <see cref="SmallRefineKernel"/> found the units' vectors: the parts the unit could have as a block of
    /// 8x8, two of 8x4, two of 4x8 or four of 4x4, each with a vector of its own, by what they are off by and what vectors cost: the best of the three into
    /// <paramref name="mvs8"/> (<see cref="Vp9InterEncodeKernels.TinyAt"/>), 0 where one block looks as good. Candidates of a quarter: the unit's vector, zero, those of the units
    /// around, then the half-pel, quarter-pel and, where <see cref="VectorFlagsKernel"/> allows them, eighth neighbours of the best so far; of a half also its quarters' vectors.
    /// Units that one vector predicts to within what a vector costs are left alone. Uses the mode info record at the unit's position for the prediction.
    /// <paramref name="reference"/>, <paramref name="refs"/>: as in <see cref="SmallRefineKernel"/>.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void TinyRefineKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a,
        ArrayView<int> mi, ArrayView<int> refs, ArrayView<int> mvs8, ArrayView<int> scratch, int reference) =>
        TinyRefine<Vp9Bits8>(index, pool, src, tmp, a, mi, refs, mvs8, scratch, reference);

    /// <summary><see cref="TinyRefineKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void TinyRefine<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<byte> tmp, ArrayView<int> a,
        ArrayView<int> mi, ArrayView<int> refs, ArrayView<int> mvs8, ArrayView<int> scratch, int reference) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], cols16 = (miCols + 1) >> 1;
        int unit = index, miRow = unit / miCols, miCol = unit - miRow * miCols, b = unit * Vp9Mi.Stride, from = reference;
        if (from == 0) from = refs[(miRow >> 1) * cols16 + (miCol >> 1)] & 3;   // of two references the first
        for (int k = 0; k < Vp9Mi.Stride; k++) mi[b + k] = 0;
        mi[b + Vp9Mi.SbType] = Vp9Mi.Block8x8;
        mi[b + Vp9Mi.Ref0] = from;
        mi[b + Vp9Mi.Ref1] = Vp9Mi.NoRefFrame;
        mi[b + Vp9Mi.Interp] = (int)Vp9Interp.EightTap;
        int stride = a[Vp9MArg.Stride], srcAt = a[Vp9MArg.SrcAt] + miRow * 8 * stride + miCol * 8, tmpAt = unit * 64;
        int insideW = a[Vp9MArg.Width] - miCol * 8, insideH = a[Vp9MArg.Height] - miRow * 8;
        var plane = Vp9ReconKernels.RefPlane(a, from, 0);
        int flags = a[Vp9MArg.VectorFlags], rings = 2, newMvCost = a[Vp9MArg.NewMvCost], own = mvs8[unit];
        bool small = false, even = false;
        if (flags != 0)
        {
            flags += 2 * ((miRow >> 3) * a[Vp9RArg.SbCols] + (miCol >> 3));
            small = mi[flags] != 0;
            even = mi[flags + 1] == 0;
            if (!even) rings = 3;
        }
        // 0 the unit; 1 .. 4 its quarters, in rows; 5, 6 its upper and lower half; 7, 8 its left and right one
        var least = LocalMemory.Allocate<int>(9);
        var vector = LocalMemory.Allocate<int>(9);
        for (int k = 0; k < 9; k++)
        {
            least[k] = int.MaxValue;
            vector[k] = own;
        }
        bool worth = true;
        for (int g = 0; g < 9 & worth; g++)
        {
            int q = g - 1, h = (g - 5) & 1;
            bool quarter = g >= 1 & g <= 4, upper = g == 5 | g == 6;
            int gx = quarter ? (q & 1) * 4 : g > 6 ? h * 4 : 0, gy = quarter ? (q >> 1) * 4 : upper ? h * 4 : 0;
            int gw = quarter | g > 6 ? 4 : 8, gh = quarter | upper ? 4 : 8;
            int known = g == 0 ? 1 : quarter ? 6 : 8, tries = g == 0 ? 1 : known + 8 * rings, centre = own;
            for (int k = 0; k < tries; k++)
            {
                int cand = own;
                bool valid = true;
                if (k == 1) cand = 0;
                else if (k > 1 & k < 6)
                {
                    int nr = miRow + (k == 3 ? -1 : k == 5 ? 1 : 0), nc = miCol + (k == 2 ? -1 : k == 4 ? 1 : 0);
                    valid = nr >= 0 & nc >= 0 & nr < miRows & nc < miCols;
                    if (valid) cand = mvs8[nr * miCols + nc];
                }
                else if (k > 5 & k < known) cand = vector[upper ? 1 + 2 * h + (k - 6) : 1 + h + 2 * (k - 6)];
                else if (k >= known)
                {
                    int ring = (k - known) >> 3, j = (k - known) & 7, step = 4 >> ring;
                    if (j == 0) centre = vector[g];
                    if (j > 3) j++;   // 0..8 without the centre (4): a 3x3 neighbourhood
                    cand = Vp9ParseKernels.PackMv(Vp9ParseKernels.MvRow(centre) + (j / 3 - 1) * step, Vp9ParseKernels.MvCol(centre) + (j % 3 - 1) * step);
                }
                if (k > 0 & k < known & cand == own) valid = false;   // already scored
                valid &= Fits(cand, small, even);
                if (valid)
                {
                    mi[b + Vp9Mi.Mv0] = cand;
                    Vp9InterPred.PredictBlockPlaneRegion<TB>(0, 0, miRow, miCol, miRows, miCols, mi, b, pool, plane, plane, tmp, tmpAt, 8, gx, gy, gw, gh,
                        scratch, unit * Vp9InterPred.ScratchInts);
                    int cost = k < 6 ? 0 : newMvCost;
                    for (int r = gy; r < gy + gh; r++)
                        for (int c = gx; c < gx + gw; c++)
                            if (r < insideH & c < insideW)
                            {
                                int d = default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(tmp, tmpAt + r * 8 + c);
                                cost += d < 0 ? -d : d;
                            }
                    if (cost < least[g])
                    {
                        least[g] = cost;
                        vector[g] = cand;
                    }
                }
            }
            if (g == 0) worth = least[0] > newMvCost;
        }
        int partition = 0;
        if (worth)
        {
            // each part more is a mode more
            int best = least[0], extra = newMvCost >> 1;
            for (int p = 1; p < 4; p++)
            {
                int cost = p == 1 ? least[5] + least[6] + extra : p == 2 ? least[7] + least[8] + extra : least[1] + least[2] + least[3] + least[4] + 3 * extra;
                if (cost < best)
                {
                    best = cost;
                    partition = p;
                }
            }
        }
        int at = Vp9InterEncodeKernels.TinyAt(miRows, miCols, unit);
        mvs8[at] = partition;
        for (int j = 0; j < 4; j++) mvs8[at + 1 + j] = vector[partition == 1 ? 5 + (j >> 1) : partition == 2 ? 7 + (j & 1) : partition == 3 ? 1 + j : 0];
    }
}

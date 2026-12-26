// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 inter frame encoder, the parallel kernels (Plans/PLAN-VP9-Encoder-Inter-Frames.md).
//
// The encoder writes the full decoder's own layouts - mode info records + grid (Vp9Mi), the per-superblock block table
// and eobs (Vp9PLayout), dequantized coefficients (dq) and the frame buffer pool - and runs the decoder's reconstruction
// kernels on them (Vp9ReconKernels.InterPredictKernel, InterResidualKernel). The frame the encoder keeps as its
// reference is therefore what any decoder reconstructs from the bitstream, through the same kernels.
//
// An inter block reads only the reference frame: no block depends on another, so nothing in this file needs a wavefront (an inter
// frame's intra blocks: Vp9IntraEncodeKernels). One thread per 16x16 position of the picture (a "leaf": the
// whole BLOCK_16X16, or at the picture's edge the part inside it, as the keyframe encoder codes it: the top
// BLOCK_16X8, the left BLOCK_8X16, or the top-left BLOCK_8X8).
//
//   SetupKernel    mode info record + grid + block table entry of each leaf (its MV from the MV buffer), or of its parts of 16x8, 8x16 or 8x8, and of those of 8x4, 4x8 or 4x4
//   [Vp9ReconKernels.InterPredictKernel: the prediction, into the new frame buffer]
//   ReferenceKernel, FilterKernel  between codings with one reference frame or filter and another: which one each leaf keeps
//   ForwardKernel  source - prediction, the transform size by cost, forward transform, quantize: levels (the entropy coder's input),
//                  dequantized coefficients and eobs (the decoder's layout), the leaf's skip flag
//   [Vp9ReconKernels.InterResidualKernel: the residual, added in place = the reconstruction]

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>
/// The encoder's frame arguments: the decoder's reconstruction arguments (<see cref="Vp9RArg"/>, read by its kernels)
/// followed by the encoder's own.
/// </summary>
internal static class Vp9IArg
{
    /// <summary>Source planes Y, U, V: absolute offsets in the source buffer (strides = the current frame's).</summary>
    public const int SrcY = Vp9RArg.Count, SrcU = SrcY + 1, SrcV = SrcY + 2;
    /// <summary>
    /// What the blocks of each of the eight segments have, <see cref="SegmentStride"/> values a segment, from <see cref="Of"/> on. In a frame without segments every block is
    /// in the first one, which has the frame's.
    /// </summary>
    public const int Segments = SrcY + 3, SegmentStride = 8;
    /// <summary>Of a segment: the quantizer steps.</summary>
    public const int YDc = 0, YAc = 1, UvDc = 2, UvAc = 3;
    /// <summary>Of a segment: what a bit is worth in an intra block's squared error (the transforms' scale: 64 times the pixels'); in inter frames as <see cref="InterLambda"/>.</summary>
    public const int IntraLambda = 4;
    /// <summary>Of a segment: what a bit is worth in inter blocks, as <see cref="IntraLambda"/>; 0: levels are kept as the quantizer makes them.</summary>
    public const int InterLambda = 5;
    /// <summary>Of a segment: the reference its blocks have to have (0 intra, 1 to 3); -1: they choose.</summary>
    public const int Reference = 6;
    /// <summary>Of a segment, 1: its blocks have the zero vector and no coefficients.</summary>
    public const int Still = 7;
    /// <summary>The quantizer's dead zone and rounding, in 1/128 of a step (64, 64 = round to nearest).</summary>
    public const int ZbinQ7 = Segments + 8 * SegmentStride, RoundQ7 = ZbinQ7 + 1;
    /// <summary>The same for intra blocks.</summary>
    public const int IntraZbinQ7 = ZbinQ7 + 2, IntraRoundQ7 = ZbinQ7 + 3;
    /// <summary>1: a key frame or an intra-only one, every block is an intra block.</summary>
    public const int Key = ZbinQ7 + 4;
    /// <summary>1: blocks choose their transform size (TX_MODE_SELECT); 0: each block's largest.</summary>
    public const int TxSelect = ZbinQ7 + 5;
    /// <summary>1: a 16x16 position with intra modes can be four 8x8 blocks.</summary>
    public const int SmallBlocks = ZbinQ7 + 6;
    /// <summary>1: every inter block says which interpolation filter it has.</summary>
    public const int FilterSelect = ZbinQ7 + 7;
    /// <summary>Where the frame's segment map starts in the mode info buffer, an int a 16x16 position; 0: no segments.</summary>
    public const int SegmentMap = ZbinQ7 + 8;
    /// <summary>For the references 1 to 3 (at SameFrame + reference): the first one that is the same frame, which vectors are searched in.</summary>
    public const int SameFrame = ZbinQ7 + 9;
    /// <summary>
    /// In a frame whose blocks may have two references, the one that all such blocks have (vp9_setup_compound_reference_mode); 0: every block has one reference.
    /// Then the two that can be the other one, and which of a block's two is the one all have (0 or 1: its sign bias).
    /// </summary>
    public const int Compound = SameFrame + 4, CompoundOther = Compound + 1, CompoundPlace = Compound + 3;
    /// <summary>Where the areas' ints start in the scratch buffer (<see cref="Vp9LargeBlockKernels"/>).</summary>
    public const int Areas = Compound + 4;
    /// <summary>1: an 8x8 block of an inter frame can have parts of 8x4, 4x8 or 4x4 (<see cref="Vp9MotionSearchKernels.TinyRefineKernel"/>).</summary>
    public const int TinyBlocks = Areas + 1;
    /// <summary>Where the 8x8 units' costs start in the costs, two for each: as one block, in parts.</summary>
    public const int UnitCosts = Areas + 2;
    /// <summary>1: a 16x16 position with intra modes that is four 8x8 blocks can divide each of them, down to 4x4.</summary>
    public const int TinyIntra = Areas + 3;
    /// <summary>1: a 16x16 position with intra modes can be two blocks of 16x8 or of 8x16.</summary>
    public const int RectangularIntra = Areas + 4;
    public const int Count = Areas + 5;

    /// <summary>Where the values of the segment of the block with record <paramref name="rec"/> start.</summary>
    public static int Of(ArrayView<int> mi, int rec) => Segments + mi[rec * Vp9Mi.Stride + Vp9Mi.SegmentId] * SegmentStride;
}

internal static class Vp9InterEncodeKernels
{
    /// <summary>
    /// The leaf at 16x16 position (miRow, miCol): 0 BLOCK_16X16, 1 the top BLOCK_16X8 (bottom edge), 2 the left
    /// BLOCK_8X16 (right edge), 3 the top-left BLOCK_8X8 (the corner).
    /// </summary>
    internal static int LeafShape(int miRow, int miCol, int miRows, int miCols)
    {
        bool hasRows = miRow + 1 < miRows, hasCols = miCol + 1 < miCols;
        int shape = 3;
        if (hasRows & hasCols) shape = 0;
        else if (hasCols) shape = 1;
        else if (hasRows) shape = 2;
        return shape;
    }

    /// <summary>The leaf's slot in its superblock's block table: its z-order index among the 16 positions.</summary>
    internal static int LeafSlot(int miRow, int miCol) =>
        ((((miRow >> 2) & 1) * 2 + ((miCol >> 2) & 1)) << 2) + ((miRow >> 1) & 1) * 2 + ((miCol >> 1) & 1);

    /// <summary>
    /// The segment of a block with the 8x8 unit (<paramref name="miRow"/>, <paramref name="miCol"/>) in the area of <paramref name="level"/>: 0 up to 16x16, 1 32x32, 2 64x64, their
    /// halves included; 0 in a frame without segments.
    /// </summary>
    internal static int SegmentOf(ArrayView<int> a, ArrayView<int> mi, int miRow, int miCol, int level = 0)
    {
        int map = a[Vp9IArg.SegmentMap], segment = 0;
        if (map != 0) segment = (mi[map + (miRow >> 1) * ((a[Vp9RArg.MiCols] + 1) >> 1) + (miCol >> 1)] >> (3 * level)) & 7;
        return segment;
    }

    /// <summary>Whether a block may join 16x16 positions of several segments (<see cref="Vp9SegmentKernels.Joins"/>).</summary>
    internal static bool JoinsSegments(ArrayView<int> a, ArrayView<int> mi)
    {
        int map = a[Vp9IArg.SegmentMap], entry = 0;
        if (map != 0) entry = mi[map];
        return (entry & Vp9SegmentKernels.Joins) != 0;
    }

    /// <summary>
    /// A cost (squared error + lambda * bits) of blocks in whose segment a bit is worth <paramref name="was"/>, where it is worth <paramref name="worth"/>: the same number of bits.
    /// Costs of blocks in different segments cannot be compared or added otherwise, an error in a flat part weighs more than one in a busy part.
    /// </summary>
    internal static long Exchange(long cost, int worth, int was)
    {
        long r = cost;
        if (worth != was)
        {
            uint to = (uint)worth, from = (uint)was;
            if (to >= 1u << 20)
            {
                to >>= 8;
                from >>= 8;
            }
            if (from == 0) from = 1;
            r = ((cost >> 8) * (long)((to << 12) / from)) >> 4;
        }
        return r;
    }

    /// <summary>
    /// A block of <paramref name="wide"/> x <paramref name="high"/> 8x8 units (1, 2, 4 or 8 each, one at most twice the other): its mode info record (<paramref name="reference"/>
    /// <see cref="Vp9Mi.IntraFrame"/>: DC prediction so far; else inter: <paramref name="filter"/>, <paramref name="mv"/>), the second reference and its vector <paramref name="second"/> and <paramref name="mv1"/>, its segment (that of its first position: larger blocks are only made of positions of one segment), its grid entries and its block table entry. The table's slots are fixed (the z-order index of its first 8x8 unit), not packed in
    /// parse order: every reader here finds a block's entry by the slot in its record.
    /// </summary>
    internal static void WriteBlock(ArrayView<int> a, ArrayView<int> mi, ArrayView<int> sbBuf, int miRow, int miCol, int wide, int high, int reference, int mv,
        int filter = (int)Vp9Interp.EightTap, int second = Vp9Mi.NoRefFrame, int mv1 = 0)
    {
        bool intra = reference == Vp9Mi.IntraFrame;
        int miCols = a[Vp9RArg.MiCols], rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
        int grid = a[Vp9RArg.GridOffset];
        for (int y = 0; y < high; y++)
            for (int x = 0; x < wide; x++) mi[grid + rec + y * miCols + x] = rec;
        for (int k = 0; k < Vp9Mi.Stride; k++) mi[b + k] = 0;
        int log2W = wide == 8 ? 3 : wide >> 1, log2H = high == 8 ? 3 : high >> 1, log2 = log2W < log2H ? log2W : log2H;
        // BLOCK_8X8 3, 8X16 4, 16X8 5, 16X16 6 .. 64X64 12
        mi[b + Vp9Mi.SbType] = 3 + 3 * log2 + (log2H > log2W ? 1 : log2W > log2H ? 2 : 0);
        mi[b + Vp9Mi.Mode] = intra ? Vp9ParseKernels.DcPred : Vp9ParseKernels.ZeroMv;   // chosen by the intra wave; by the symbol pass from the vector
        mi[b + Vp9Mi.TxSize] = a[Vp9RArg.Lossless] != 0 ? 0 : log2 < 2 ? log2 + 1 : 3;     // the largest: TX_8X8 .. TX_32X32; lossless frames have only TX_4X4
        mi[b + Vp9Mi.SegmentId] = SegmentOf(a, mi, miRow, miCol, (wide > high ? wide : high) >> 2);
        mi[b + Vp9Mi.Ref0] = reference;
        mi[b + Vp9Mi.Ref1] = second;
        mi[b + Vp9Mi.Interp] = intra ? Vp9Mi.SwitchableFilters : filter;   // an intra block: none, for the contexts of the blocks after it
        mi[b + Vp9Mi.Mv0] = mv;
        mi[b + Vp9Mi.Mv1] = mv1;
        int slot = LeafSlot(miRow, miCol) * 4 + (miRow & 1) * 2 + (miCol & 1);
        mi[b + Vp9Mi.TableSlot] = slot;

        int sb = (miRow >> 3) * a[Vp9RArg.SbCols] + (miCol >> 3);
        int e = sb * Vp9PLayout.SbStride + Vp9PLayout.SbBlocks + slot * Vp9PLayout.BlkStride;
        int dqSb = sb * a[Vp9RArg.DqStride];
        // Where its coefficients are, in 8x8 units: its position's own, but the right one of two tall blocks comes after the left one, which takes twice as many as its first
        // square has
        int place = slot;
        if (high > wide & (miCol & wide) != 0) place += wide * wide;
        sbBuf[e + Vp9PLayout.BlkRec] = rec;
        sbBuf[e + Vp9PLayout.BlkBwl] = log2W + 1;   // log2 of the width in 4x4 units: 16 pixels 2, 8 pixels 1
        sbBuf[e + Vp9PLayout.BlkBhl] = log2H + 1;
        // an 8x8 unit's coefficients: 64 luma, and of each chroma plane as many as it has samples (4:2:0: 16); its eobs: down to 4x4 transforms
        int sampling = a[Vp9RArg.SsX] + a[Vp9RArg.SsY];
        sbBuf[e + Vp9PLayout.BlkDqY] = dqSb + place * 64;
        sbBuf[e + Vp9PLayout.BlkDqU] = dqSb + a[Vp9RArg.DqU] + place * (64 >> sampling);
        sbBuf[e + Vp9PLayout.BlkDqV] = dqSb + a[Vp9RArg.DqV] + place * (64 >> sampling);
        sbBuf[e + Vp9PLayout.BlkEobY] = place * 4;
        sbBuf[e + Vp9PLayout.BlkEobU] = place * (4 >> sampling);
        sbBuf[e + Vp9PLayout.BlkEobV] = place * (4 >> sampling);
    }

    /// <summary>A leaf as one block with its vector.</summary>
    public const int SetupWhole = 0;
    /// <summary>The leaves <see cref="Vp9IntraEncodeKernels.IntraTestKernel"/> chose, as one intra block each; the others stay as they are.</summary>
    public const int SetupIntra = 1;
    /// <summary>Every leaf as the parts that cost least, once more (<see cref="SetupTry"/>).</summary>
    public const int SetupKept = 2;
    /// <summary>The leaves that <see cref="SetupTry"/> has set up as four blocks of 8x8 for the first try, those blocks now in the parts that were found for them.</summary>
    public const int SetupTiny = 3;
    /// <summary>A leaf in parts, by tries (<see cref="SetupTry"/>).</summary>
    public const int SetupTries = 4;
    /// <summary>What a leaf can be: one block, four of 8x8, two of 16x8, two of 8x16.</summary>
    public const int Whole = 0, Quarters = 1, Rows = 2, Columns = 3;

    /// <summary>
    /// The phase that keeps the parts <paramref name="tried"/> where they cost less than the best so far (<see cref="ForwardKernel"/>'s costs; <see cref="Whole"/>: the first try, a
    /// leaf as one block is the best so far), and sets the leaves up as the parts <paramref name="next"/>, where one of them has another vector than the leaf;
    /// <see cref="Whole"/>: after the last try, as what stays.
    /// </summary>
    public static int SetupTry(int tried, int next) => SetupTries + tried * 4 + next;

    /// <summary>
    /// Where the parts of an 8x8 unit are, after the vectors of the leaves' three kinds of parts: the partition (0: one block, HORZ 1, VERT 2, SPLIT 3), then the vectors of its
    /// four quarters.
    /// </summary>
    internal static int TinyAt(int miRows, int miCols, int unit) => 3 * miRows * miCols + 5 * unit;

    /// <summary>
    /// Whether the leaf can be the parts <paramref name="part"/> and one of them has another vector than <paramref name="own"/>, or parts itself (<paramref name="tiny"/>). The parts'
    /// vectors: see <see cref="SetupKernel"/>.
    /// </summary>
    private static bool Divides(ArrayView<int> mvs8, int part, int own, int miRow, int miCol, int miRows, int miCols, int wide, int high, bool tiny)
    {
        bool differs = false;
        if (part == Quarters | wide + high == 4)   // at the picture's edge only the 8x8 units inside
            for (int y = 0; y < high; y += part == Columns ? 2 : 1)
                for (int x = 0; x < wide; x += part == Rows ? 2 : 1)
                {
                    int unit = (miRow + y) * miCols + miCol + x;
                    if (mvs8[(part - 1) * miRows * miCols + unit] != own) differs = true;
                    if (tiny & part == Quarters)
                        if (mvs8[TinyAt(miRows, miCols, unit)] != 0) differs = true;
                }
        return differs;
    }

    /// <summary>
    /// One thread per 16x16 position inside the picture (launch <c>((miCols + 1) / 2) * ((miRows + 1) / 2)</c>): the
    /// leaf's blocks (<see cref="WriteBlock"/>), as <paramref name="phase"/> says. <paramref name="mvs"/>: one packed int_mv
    /// per leaf, 1/8 pixel; <paramref name="mvs8"/>: those of the parts, of each kind (<see cref="Quarters"/>, <see cref="Rows"/>, <see cref="Columns"/>) one per 8x8 unit of the
    /// picture, a part's at its first unit, then the units' own parts (<see cref="TinyAt"/>), which are given up here where one block costs less. Key frames: intra blocks, whole.
    /// <paramref name="costs"/>: two values a leaf, then what each leaf is best as so far; at <see cref="Vp9IArg.UnitCosts"/> two values a unit.
    /// <paramref name="reference"/>: the frame every inter block predicts from; 0: each leaf's own, in <paramref name="refs"/>, with a second one and its vector where the leaf has two (<see cref="CompoundKernel"/>): as one block; its
    /// parts have the first one only. Segments of still blocks have the zero vector.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SetupKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> mvs, ArrayView<int> mvs8,
        ArrayView<int> refs, ArrayView<long> costs, int phase, int reference)
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows];
        int cols16 = (miCols + 1) >> 1;
        int r16 = index / cols16, c16 = index - r16 * cols16;
        int miRow = r16 * 2, miCol = c16 * 2;
        int shape = LeafShape(miRow, miCol, miRows, miCols);
        int wide = shape == 0 | shape == 1 ? 2 : 1, high = shape == 0 | shape == 2 ? 2 : 1;   // in mi (8 pixels)
        bool intra = a[Vp9IArg.Key] != 0 | phase == SetupIntra, stays = false;
        if (phase == SetupIntra) stays = costs[index * 2 + 1] == 0;
        if (stays) return;
        int own = 0, from = Vp9Mi.IntraFrame, second = Vp9Mi.NoRefFrame, own1 = 0;
        bool still = a[Vp9IArg.Segments + SegmentOf(a, mi, miRow, miCol) * Vp9IArg.SegmentStride + Vp9IArg.Still] != 0;
        if (!intra)
        {
            if (!still) own = mvs[index];
            from = reference;
            if (from == 0) from = refs[index];
            if (from > Vp9Mi.AltrefFrame)
            {
                second = from >> 2;
                from &= 3;
                own1 = refs[cols16 * ((miRows + 1) >> 1) + index];
            }
        }
        int part = Whole;
        bool tiny = a[Vp9IArg.TinyBlocks] != 0;
        if (phase == SetupKept & !still) part = (int)costs[2 * cols16 * ((miRows + 1) >> 1) + index];
        else if (phase == SetupTiny & !still) part = Divides(mvs8, Quarters, own, miRow, miCol, miRows, miCols, wide, high, tiny) ? Quarters : Whole;
        else if (phase >= SetupTries & !still)
        {
            int tried = (phase - SetupTries) >> 2, next = (phase - SetupTries) & 3, kept = Whole, keptAt = 2 * cols16 * ((miRows + 1) >> 1) + index;
            if (tried != Whole)
            {
                kept = (int)costs[keptAt];
                bool better = false, was = Divides(mvs8, tried, own, miRow, miCol, miRows, miCols, wide, high, tiny);
                if (was & tiny & tried == Quarters)
                {
                    // each 8x8 unit as one block or in its parts, what costs less; the leaf is their sum
                    long sum = 0;
                    for (int y = 0; y < high; y++)
                        for (int x = 0; x < wide; x++)
                        {
                            int unit = (miRow + y) * miCols + miCol + x, at = TinyAt(miRows, miCols, unit), costAt = a[Vp9IArg.UnitCosts] + 2 * unit;
                            long least = costs[costAt];
                            if (mvs8[at] != 0)
                            {
                                if (costs[costAt + 1] < least) least = costs[costAt + 1];
                                else mvs8[at] = 0;
                            }
                            sum += least;
                        }
                    costs[index * 2 + 1] = sum;
                    was = Divides(mvs8, tried, own, miRow, miCol, miRows, miCols, wide, high, tiny);
                }
                if (was) better = costs[index * 2 + 1] < costs[index * 2];
                if (better)
                {
                    costs[index * 2] = costs[index * 2 + 1];   // what the leaf costs as it is best
                    kept = tried;
                }
            }
            costs[keptAt] = kept;
            part = next != Whole ? next : kept;
            if (part != Whole)
                if (!Divides(mvs8, part, own, miRow, miCol, miRows, miCols, wide, high, tiny)) part = Whole;
        }
        int partWide = part == Whole ? wide : part == Rows ? 2 : 1, partHigh = part == Whole ? high : part == Columns ? 2 : 1;
        for (int y = 0; y < high; y += partHigh)
            for (int x = 0; x < wide; x += partWide)
            {
                int mv = own;
                if (part != Whole) mv = mvs8[((part - 1) * miRows + miRow + y) * miCols + miCol + x];
                int unit = (miRow + y) * miCols + miCol + x, at = TinyAt(miRows, miCols, unit), divided = 0;
                if (tiny & part == Quarters & phase != SetupTries + Quarters) divided = mvs8[at];   // the first try: blocks of 8x8
                if (divided != 0) mv = mvs8[at + 4];   // what the blocks around see is the last quarter's
                WriteBlock(a, mi, sbBuf, miRow + y, miCol + x, partWide, partHigh, from, mv, (int)Vp9Interp.EightTap, part != Whole ? Vp9Mi.NoRefFrame : second, part != Whole ? 0 : own1);
                if (divided != 0)
                {
                    int b = unit * Vp9Mi.Stride;
                    mi[b + Vp9Mi.SbType] = 3 - divided;   // BLOCK_4X4 0, 4X8 1, 8X4 2
                    mi[b + Vp9Mi.TxSize] = 0;
                    for (int j = 0; j < 4; j++) mi[b + Vp9Mi.BmiMv0 + j] = mvs8[at + 1 + j];
                }
            }
    }

    /// <summary>
    /// One thread per 16x16 position: the frame it predicts from, by tries, each with every position as one block from <paramref name="tried"/>. LAST is the first; its cost is
    /// <paramref name="costs"/>[2 * leaf]. Another one's is [2 * leaf + 1], its vector in <paramref name="mvsTried"/>. The better one stays: its cost in [2 * leaf], its vector in
    /// <paramref name="mvs"/>, itself in <paramref name="refs"/>. A segment with a reference of its own keeps that one, with the vector from the try of the same frame.
    /// <paramref name="tried"/> 0: other vectors into each position's own reference, which stays.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ReferenceKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, ArrayView<long> costs, ArrayView<int> mvs, ArrayView<int> mvsTried, ArrayView<int> refs,
        int tried)
    {
        int leaf = index, miCols = a[Vp9RArg.MiCols], cols16 = (miCols + 1) >> 1, r16 = leaf / cols16, c16 = leaf - r16 * cols16;
        int wanted = a[Vp9IArg.Of(mi, r16 * 2 * miCols + c16 * 2) + Vp9IArg.Reference], from = 0;
        if (wanted > Vp9Mi.IntraFrame) from = a[Vp9IArg.SameFrame + wanted];
        bool first = tried == Vp9Mi.LastFrame, own = tried == 0, better = first;
        if (from != 0 & !own) better = tried == from;
        else if (!first) better = costs[leaf * 2 + 1] < costs[leaf * 2];
        if (better & !first)
        {
            costs[leaf * 2] = costs[leaf * 2 + 1];
            mvs[leaf] = mvsTried[leaf];
        }
        if (better & !own) refs[leaf] = from != 0 ? wanted : tried;
    }

    /// <summary>
    /// One thread per 16x16 position, after <see cref="ReferenceKernel"/>'s tries: two references, the mean of their predictions. <paramref name="choose"/> 0: every position as
    /// one block that predicts from the reference all such blocks have (<see cref="Vp9IArg.Compound"/>) and from <paramref name="other"/>, with the vectors that were found in
    /// each (<paramref name="vectors"/>: the positions' into LAST, then into GOLDEN, then into ALTREF). 1: where that cost less ([2 * leaf + 1] of <paramref name="costs"/>
    /// against [2 * leaf]) it stays: in <paramref name="refs"/> the first reference and four times the second, after all positions' references its vector; the first one's in
    /// <paramref name="mvs"/>. <paramref name="counted"/>[0]: how many positions have two. Segments with a reference of their own keep that one.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CompoundKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<long> costs, ArrayView<int> mvs, ArrayView<int> vectors,
        ArrayView<int> refs, ArrayView<int> counted, int other, int choose)
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], cols16 = (miCols + 1) >> 1, leaves = cols16 * ((miRows + 1) >> 1);
        int leaf = index, r16 = leaf / cols16, c16 = leaf - r16 * cols16, miRow = r16 * 2, miCol = c16 * 2;
        int always = a[Vp9IArg.Compound], first = other, second = always;
        if (a[Vp9IArg.CompoundPlace] == 0)
        {
            first = always;
            second = other;
        }
        int mv = 0, mv1 = 0;
        if (a[Vp9IArg.Of(mi, miRow * miCols + miCol) + Vp9IArg.Still] == 0)   // a segment of still blocks has zero vectors, both
        {
            mv = vectors[(a[Vp9IArg.SameFrame + first] - 1) * leaves + leaf];
            mv1 = vectors[(a[Vp9IArg.SameFrame + second] - 1) * leaves + leaf];
        }
        if (choose == 0)
        {
            int shape = LeafShape(miRow, miCol, miRows, miCols);
            WriteBlock(a, mi, sbBuf, miRow, miCol, shape == 0 | shape == 1 ? 2 : 1, shape == 0 | shape == 2 ? 2 : 1, first, mv, (int)Vp9Interp.EightTap, second, mv1);
        }
        else
        {
            bool better = costs[leaf * 2 + 1] < costs[leaf * 2] & a[Vp9IArg.Of(mi, miRow * miCols + miCol) + Vp9IArg.Reference] < 0;
            if (better)
            {
                if (refs[leaf] <= Vp9Mi.AltrefFrame) Atomic.Add(ref counted[0], 1);
                costs[leaf * 2] = costs[leaf * 2 + 1];
                mvs[leaf] = mv;
                refs[leaf] = first | second << 2;
                refs[leaves + leaf] = mv1;
            }
        }
    }

    /// <summary>
    /// One thread per 16x16 position: the interpolation filter of its blocks, by tries. <paramref name="tried"/> 1 or 2: the filter its blocks had in the last coding, which
    /// costs <paramref name="costs"/>[2 * leaf + 1]; the better one stays in <paramref name="filters"/>, its cost in [2 * leaf]. 0: there was none yet, that cost is EIGHTTAP's.
    /// -1: nothing was tried since the one that stays is known. Then the blocks get the filter <paramref name="next"/>, with 0 the one that stays. A vector of whole pixels in luma and
    /// chroma needs none: always EIGHTTAP.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FilterKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, ArrayView<long> costs, ArrayView<int> filters, int tried, int next)
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], grid = a[Vp9RArg.GridOffset];
        int leaf = index, cols16 = (miCols + 1) >> 1, r16 = leaf / cols16, c16 = leaf - r16 * cols16;
        int kept = (int)Vp9Interp.EightTap;
        if (tried != 0) kept = filters[leaf];
        if (tried > 0)
        {
            long cost = costs[leaf * 2 + 1];
            if (cost < costs[leaf * 2])
            {
                costs[leaf * 2] = cost;
                kept = tried;
            }
        }
        filters[leaf] = kept;
        for (int q = 0; q < 4; q++)
        {
            int miRow = r16 * 2 + (q >> 1), miCol = c16 * 2 + (q & 1), rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
            bool starts = false;
            if (miRow < miRows & miCol < miCols) starts = mi[grid + rec] == rec;
            if (starts)
            {
                int part = Fraction(a, mi[b + Vp9Mi.Mv0], mi[b + Vp9Mi.Mv1]);
                if (mi[b + Vp9Mi.SbType] < Vp9Mi.Block8x8) part = 1;   // four vectors, and for chroma their mean
                mi[b + Vp9Mi.Interp] = part == 0 ? (int)Vp9Interp.EightTap : next != 0 ? next : kept;
            }
        }
    }

    /// <summary>
    /// 0 where a block with the vectors <paramref name="mv"/> and <paramref name="mv1"/> (0 without a second reference) takes whole pixels in luma and chroma, which no filter changes.
    /// In 1/8 luma pixels: where chroma has half as many, 16 is its whole pixel.
    /// </summary>
    internal static int Fraction(ArrayView<int> a, int mv, int mv1) =>
        (Vp9ParseKernels.MvRow(mv) | Vp9ParseKernels.MvCol(mv) | Vp9ParseKernels.MvRow(mv1) | Vp9ParseKernels.MvCol(mv1)) & ((a[Vp9RArg.SsX] | a[Vp9RArg.SsY]) != 0 ? 15 : 7);

    /// <summary><see cref="ForwardKernel"/>'s variant for a reference, or two, that are being tried (<see cref="ReferenceKernel"/>, <see cref="CompoundKernel"/>).</summary>
    public const int OtherReference = 3;
    /// <summary>The variants for <see cref="SetupTry"/>'s blocks of 8x8 and for <see cref="SetupTiny"/>: as 1, and what each of the leaf's blocks costs, the first or second value of its unit.</summary>
    public const int Units = 5, TinyUnits = 7;

    /// <summary>
    /// One thread per 16x16 position inside the picture, after the prediction is in the new frame buffer: of each of the leaf's blocks the transform size by what its luma costs
    /// (<see cref="Vp9EncodeCost.Levels"/>), then per transform block of every plane (the decoder's order) the residual source - prediction, the forward transform and the
    /// levels. Writes the levels (raster order, at the decoder's coefficient positions) for the entropy coder, the dequantized coefficients and the eobs for
    /// <see cref="Vp9ReconKernels.InterResidualKernel"/>, and the block's skip flag (nothing to code, or not worth its bits).
    /// <paramref name="t"/>: <see cref="Vp9EncT.Tables"/>; <paramref name="ctx"/>: the frame's probabilities. The blocks around a leaf are chosen at the same time, so
    /// what depends on them (contexts of the outer transform blocks, of the size and of the skip flag) is taken as its middle case: for the prices only.
    /// <paramref name="variant"/> 0 or 1: what all of the leaf costs, squared error + lambda * bits, to <paramref name="costs"/>[2 * leaf + variant]; <see cref="OtherReference"/>: the same
    /// as 1, while every block has a reference that is being tried; -1: not needed.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ForwardKernel(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> dq, ArrayView<short> levels, ArrayView<long> costs, int variant) =>
        Forward<Vp9Bits8>(index, pool, src, a, t, ctx, mi, sbBuf, dq, levels, costs, variant);

    /// <summary><see cref="ForwardKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Forward<TB>(Index1D index, ArrayView<byte> pool, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> t, ArrayView<int> ctx,
        ArrayView<int> mi, ArrayView<int> sbBuf, ArrayView<int> dq, ArrayView<short> levels, ArrayView<long> costs, int variant) where TB : struct, IVp9Bits
    {
        int miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], grid = a[Vp9RArg.GridOffset];
        int cols16 = (miCols + 1) >> 1;
        int r16 = index / cols16, c16 = index - r16 * cols16;
        int leafRow = r16 * 2, leafCol = c16 * 2;
        int tb = ((leafRow >> 3) * a[Vp9RArg.SbCols] + (leafCol >> 3)) * Vp9PLayout.SbStride;

        // 2688 bytes of function-scope arrays per thread: under the 4096 that SpawnDev.ILGPU's NVIDIA flush starts at
        // (SpawnDev.ILGPU issue 10; the device is lost from 6608). The coefficients, then the transform's two work areas
        var residual = LocalMemory.Allocate<short>(256);
        var coefs = LocalMemory.Allocate<int>(256 + 256 + 32);

        int own = Vp9IArg.Of(mi, leafRow * miCols + leafCol);   // the leaf's blocks are of one segment
        long lambda = a[own + Vp9IArg.InterLambda];
        int zbin = a[Vp9IArg.ZbinQ7], round = a[Vp9IArg.RoundQ7];
        bool select = a[Vp9IArg.TxSelect] != 0, lossless = a[Vp9RArg.Lossless] != 0, still = a[own + Vp9IArg.Still] != 0;
        long leafCost = 0;
        for (int q = 0; q < 4; q++)
        {
            int miRow = leafRow + (q >> 1), miCol = leafCol + (q & 1), rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
            bool starts = false;
            if (miRow < miRows & miCol < miCols) starts = mi[grid + rec] == rec;
            // larger blocks: Vp9LargeBlockKernels; an inter frame's intra blocks: Vp9IntraEncodeKernels
            if (starts) starts = mi[b + Vp9Mi.SbType] <= Vp9Mi.Block8x8 + 3 & mi[b + Vp9Mi.Ref0] > Vp9Mi.IntraFrame;
            if (starts)
            {
                int e = tb + Vp9PLayout.SbBlocks + mi[b + Vp9Mi.TableSlot] * Vp9PLayout.BlkStride;
                int bsize = mi[b + Vp9Mi.SbType], high4 = t[Vp9T.Num8x8BlocksHighLookup + bsize] * 2;
                int maxTx = lossless ? 0 : t[Vp9T.MaxTxsizeLookup + bsize], bestTx = maxTx, any = 0;
                long best = long.MaxValue, coded = 0, skipped = 0;
                for (int m = select ? maxTx : -1; m >= -1; m--)   // the largest size first: it costs the least to try
                {
                    bool keep = m < 0;   // the last round: every plane, with the best size
                    int blockTx = keep ? bestTx : m;
                    mi[b + Vp9Mi.TxSize] = blockTx;
                    long cost = 0;
                    if (select) cost = (lambda * Vp9EncodeCost.TxSize(t, ctx, maxTx, 1, blockTx)) >> 9;
                    for (int plane = 0; plane < (keep ? 3 : 1); plane++)
                    {
                        int chroma = plane == 0 ? 0 : 1, sx = 0, sy = 0;
                        if (plane != 0)
                        {
                            sx = a[Vp9RArg.SsX];
                            sy = a[Vp9RArg.SsY];
                        }
                        int tx = Vp9BlockSymbols.PlaneTx(mi, t, b, plane, sx, sy), n = 4 << tx, count = n * n;
                        int bx4 = (miCol * 2) >> sx, by4 = (miRow * 2) >> sy;
                        int across = Vp9BlockSymbols.TxAcross(t, bsize, tx, sx, bx4, (miCols * 2) >> sx);
                        int blocks = across * (((high4 >> sy) + (1 << tx) - 1) >> tx);   // a block ends inside the picture's 8 pixel grid
                        int dcQ = a[own + (plane == 0 ? Vp9IArg.YDc : Vp9IArg.UvDc)], acQ = a[own + (plane == 0 ? Vp9IArg.YAc : Vp9IArg.UvAc)];
                        int stride = a[Vp9RArg.Cur + plane * 4 + 1], eobs = tb + Vp9PLayout.SbEobY + plane * 256 + sbBuf[e + Vp9PLayout.BlkEobY + plane];
                        for (int k = 0; k < blocks & cost < best; k++)
                        {
                            int down = k / across, right = k - down * across;
                            int x = (bx4 + (right << tx)) * 4, y = (by4 + (down << tx)) * 4, at = y * stride + x;
                            int predAt = a[Vp9RArg.Cur + plane * 4] + at, srcAt = a[Vp9IArg.SrcY + plane] + at;
                            // Pixels past the picture's edge (the leaf reaches into the padding up to the 8 pixel grid) get no
                            // residual: no decoder shows them and none predicts from them (inter prediction repeats the cropped
                            // picture's edge), so whatever is cheapest is right. The zero padded source against the prediction was
                            // a full-height step there, coded again in every frame.
                            int insideW = ((a[Vp9MArg.Width] + sx) >> sx) - x, insideH = ((a[Vp9MArg.Height] + sy) >> sy) - y;
                            for (int r = 0; r < n; r++)
                                for (int c = 0; c < n; c++)
                                    residual[r * n + c] = r < insideH & c < insideW ? (short)(default(TB).Get(src, srcAt + r * stride + c) - default(TB).Get(pool, predAt + r * stride + c)) : (short)0;
                            Vp9EncodeCost.Forward(residual, coefs, tx, 0, lossless);
                            // the first coefficient's context: the block's own transform blocks above and left, else one of the two
                            int above = 1, left = 0;
                            if (down > 0) above = sbBuf[eobs + k - across] > 0 ? 1 : 0;
                            if (right > 0) left = sbBuf[eobs + k - 1] > 0 ? 1 : 0;
                            cost += Vp9EncodeCost.Levels(coefs, ctx, t, tx, Vp9PScan.Offset(tx, 0), tx * 4 + chroma * 2 + 1, above + left, dcQ, acQ, zbin, round, lambda,
                                a[Vp9RArg.BitDepth], lossless, out int eob, out long nothing);
                            sbBuf[eobs + k] = eob;
                            if (keep)
                            {
                                // the k-th transform of the plane: its coefficients follow the ones before it (count each)
                                int dqAt = sbBuf[e + Vp9PLayout.BlkDqY + plane] + k * count;
                                for (int i = 0; i < count; i++)
                                {
                                    int level = coefs[i];
                                    levels[dqAt + i] = (short)level;
                                    // the decoder's dequantization (vp9_decode_block_tokens: (val * dqv) >> dq_shift, 0 below 32x32)
                                    dq[dqAt + i] = level * (i == 0 ? dcQ : acQ);
                                }
                                any |= eob;
                                skipped += nothing;
                            }
                        }
                    }
                    if (keep) coded = cost;
                    else if (cost < best)
                    {
                        best = cost;
                        bestTx = blockTx;
                    }
                    if (m == 0) best = long.MaxValue;   // the last round is not cut short
                }
                // libvpx: an inter block of 8x8 or more without coefficients is skipped (the skip flag, coded by the entropy pass); so is one whose coefficients
                // are not worth their bits, and every block of a still segment. Its transform size is not coded: decoders take the block's largest
                int skipProb = ctx[Vp9Ctx.Skip + 1];
                skipped += (lambda * Vp9EncodeCost.Bit(t, 1, skipProb)) >> 9;
                coded += (lambda * Vp9EncodeCost.Bit(t, 0, skipProb)) >> 9;
                bool skip = any == 0 | skipped <= coded | still;
                mi[b + Vp9Mi.Skip] = skip ? 1 : 0;
                if (skip) mi[b + Vp9Mi.TxSize] = maxTx;
                if (variant >= 0)
                {
                    int aboveRec = -1, leftRec = -1;
                    if (miRow != 0) aboveRec = mi[grid + rec - miCols];
                    if (miCol != 0) leftRec = mi[grid + rec - 1];
                    long blockCost = (skip ? skipped : coded) + ((lambda * (Vp9EncodeCost.InterMode(t, ctx, mi, mi[b + Vp9Mi.Ref0], mi[b + Vp9Mi.Ref1], Vp9EncodeCost.Pair(a, mi[b + Vp9Mi.Ref0], mi[b + Vp9Mi.Ref1]), variant == OtherReference,
                            mi[b + Vp9Mi.Mv0], mi[b + Vp9Mi.Mv1], a[Vp9IArg.FilterSelect] != 0 ? mi[b + Vp9Mi.Interp] : -1, aboveRec, leftRec, a[Vp9MArg.VectorFlags] != 0, bsize < Vp9Mi.Block8x8 ? b : -1)
                        + Vp9EncodeCost.Partitions(t, ctx, mi, false, bsize, aboveRec, leftRec, miRow, miCol, miRows, miCols))) >> 9);
                    leafCost += blockCost;
                    if (variant >= Units) costs[a[Vp9IArg.UnitCosts] + 2 * rec + ((variant >> 1) & 1)] = blockCost;
                }
            }
        }
        if (variant >= 0) costs[index * 2 + (variant & 1)] = leafCost;
    }

    /// <summary>
    /// The source above 8 bits, one thread per sample of a plane of the source buffer (<paramref name="stride"/> samples a row, from sample <paramref name="at"/> on): that of the
    /// tight plane <paramref name="plane"/> of <paramref name="w"/> x <paramref name="h"/> samples, at most <paramref name="largest"/>; past its edges 0 (<see cref="PlanePadKernel"/>).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SourceHighKernel(Index1D index, ArrayView<byte> plane, ArrayView<byte> src, int w, int h, int stride, int at, int largest)
    {
        int i = index, r = i / stride, c = i - r * stride, v = 0;
        bool inside = r < h & c < w;
        if (inside) v = default(Vp9Bits16).Get(plane, r * w + c);
        default(Vp9Bits16).Set(src, at + i, v > largest ? largest : v);
    }
}

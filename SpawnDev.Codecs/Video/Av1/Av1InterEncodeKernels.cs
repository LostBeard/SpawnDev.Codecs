// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 inter frame encoding, milestone M4 (Plans/PLAN-Encoders-Full-Coverage.md, step 1): a block is inter on
// LAST_FRAME with a motion vector of quarter or eighth pixels: NEARESTMV / NEARMV where a neighbour's vector from the decoder's MV stack is
// its own, GLOBALMV (identity global motion) for a zero vector, else NEWMV; with a DCT_DCT residual of its largest transforms,
// or skipped where nothing is left to code; or intra (DC_PRED) where its neighbours predict it better than the last frame.
//
// Passes:
//   0. Motion vectors, one per 16x16 position: the VP9 encoder's full-pel pyramid search (Vp9MotionSearchKernels; the units
//      and the packing are the same), then refined at half, quarter and eighth pixels on the decoder's own prediction, and merged with
//      the neighbours' vectors (RefineKernel). Then the positions whose picture is new become intra (IntraKernel): the vector
//      buffer holds IntraBlock for them. After pass 1 the inter blocks may choose their interpolation filter (FilterErrorKernel,
//      ChooseFilterKernel, ApplyFilterKernel).
//   1. Mode info (one thread per 4x4 cell): the frame's mode-info grid, in the DECODER's layout (Av1Mi). The frame's
//      prediction is then the decoder's own kernel on it (Av1InterPred.InterPredKernel), so both reconstruct the same.
//      The block's mode comes from the MV stack, which depends on the neighbours' vectors but not on their modes, so every block
//      decides at once (ModeKernel, then ApplyModesKernel writes the grid).
//   2. Residual (one thread per 16x16 position): source - prediction through the key frame encoder's transform, quantizer and
//      reconstruction (Av1FrameSequentialEncodeKernel.CodeResidual). The inter blocks first, all at once (none depends on
//      another's reconstruction), then the intra blocks, which predict from what is above and to the left of them, diagonal by
//      diagonal.
//   3. Skip (one thread per cell): the skip flag of every block without a coefficient.
//   4. Loop filter: the decoder's kernel (Av1Deblock.DeblockKernel) over a copy of the frame at a few levels; the frame keeps the
//      one closest to the source, luma and chroma each (none when none is closer), and the header signals it.
//   5. Symbols (one thread per 16x16 slot, like the key frame's symbol pass): each block's syntax. Its contexts come from
//      the decoder's own helpers on the finished grid (Av1ParseKernels.IntraInterCtx / AddOne / CountCtx, Av1MvRef.Find),
//      so the encoder and the decoder cannot disagree. The contexts look only at blocks earlier in decode order, whose
//      cells hold the same values the decoder sees, so the slots are independent.
// The key frame's range coder pass (Av1FrameSequentialEncodeKernel.Av1RangeCodeTileKernel) then codes the entries.

using System.Runtime.CompilerServices;
using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Kernels of the AV1 inter frame encoder (see the file header).</summary>
/// <summary>
/// The launch arguments of the AV1 inter frame encoder's residual passes (Av1InterEncodeKernels.ResidualKernel and IntraResidualKernel), the frame's
/// parameters among them: one struct (each struct argument takes a binding of its own, and WebGPU allows 10). Public (as
/// <see cref="Av1FrameSeqEncodeParams"/>) so the generated kernel can load it.
/// </summary>
public struct Av1ResidualArgs
{
    /// <summary>The frame's parameters.</summary>
    public Av1FrameSeqEncodeParams P;
    /// <summary>ResidualKernel: the first 16x16 position.</summary>
    public int Start;
    /// <summary>Ints of a tile's coefficient buffer.</summary>
    public int CoefStride;
    /// <summary>IntraResidualKernel: the wave.</summary>
    public int Diagonal;
    /// <summary>Where the intra threads' prediction scratch starts in the transform ints.</summary>
    public int ScratchStart;
    /// <summary>0: DC only; <see cref="Av1InterEncodeKernels.EveryMode"/>, with <see cref="Av1InterEncodeKernels.WithCfl"/>: chroma from luma too.</summary>
    public int Modes;
    /// <summary>The quantizer's DC and AC steps (8-bit, the frame's base_q_idx).</summary>
    public int QDc, QAc;
    /// <summary>
    /// The rate-distortion lambda, the squared error (transform units) one bit is worth: IntraResidualKernel's for its modes; Av1DropKernels' for
    /// a transform block's coefficients.
    /// </summary>
    public int Lambda;
    /// <summary>IntraResidualKernel: the bits four 8x8 blocks take more than one 16x16 block, before their modes and coefficients; 0: a position stays what it is.</summary>
    public int SplitBits;
    /// <summary>The quantizer's dead zone (<see cref="Av1ForwardQuantizerGpu.DeadZone"/>).</summary>
    public int DeadZone;
    /// <summary>IntraResidualKernel: where the frame's prices (Av1LargeTransformKernels.PricesLength) are behind its tables.</summary>
    public int PricesAt;
    /// <summary>
    /// IntraResidualKernel: the steps of a position this launch does, from FirstStep to before LastStep (<see cref="Av1InterEncodeKernels.IntraSteps"/> in all). Av1LargeIntraKernels: FirstStep is
    /// the launch's first thread of the wave.
    /// </summary>
    public int FirstStep, LastStep;
    /// <summary>IntraResidualKernel: 1 to 4: the waves go by blocks of 32x32, and this is the quarter of each (<see cref="Av1InterEncodeKernels.IntraPosition"/>); 0: by positions.</summary>
    public int Quarter;
    /// <summary>Where the threads' quarters leave what they cost, behind the scratch in the transform ints: two ints each.</summary>
    public int CostsAt;
    /// <summary>Av1LargeIntraKernels: where the large blocks' levels start in the coefficient buffer, and the second half of its own work buffer.</summary>
    public int LevelsAt, Half;

    /// <summary>The arguments of one launch.</summary>
    public Av1ResidualArgs(Av1FrameSeqEncodeParams p, int start, int coefStride, int diagonal, int scratchStart, int modes, int qDc, int qAc, int lambda, int deadZone, int splitBits = 0, int pricesAt = 0, int firstStep = 0, int lastStep = Av1InterEncodeKernels.IntraSteps)
    {
        P = p; Start = start; CoefStride = coefStride; Diagonal = diagonal; ScratchStart = scratchStart; Modes = modes; QDc = qDc; QAc = qAc;
        Lambda = lambda; DeadZone = deadZone; SplitBits = splitBits; PricesAt = pricesAt; FirstStep = firstStep; LastStep = lastStep;
    }
}

internal static class Av1InterEncodeKernels
{
    /// <summary>Constant int buffer: the frame meta (<see cref="Av1FrameMeta"/>), the default CDFs of the frame's q context
    /// (<see cref="Av1ContextLayout"/>), the decoder's tables (<see cref="Av1Tables"/>).</summary>
    public const int MetaAt = 0, CtxAt = Av1FrameMeta.Size, TabAt = CtxAt + Av1ContextLayout.Size;

    /// <summary>Scratch ints per symbol thread (after the threads' symbol slots, in their buffer: WebGPU binds at most 7 views
    /// next to the two parameter structs): the MV stack search, then the 8 neighbour reference counts.</summary>
    public const int LocInts = Av1MvRef.Ints + 8;

    /// <summary>Scratch ints of a <see cref="SymbolizeKernel"/> thread: those, then a palette block's.</summary>
    public const int SymbolLocInts = LocInts + Av1PaletteKernels.LocInts;

    internal const int LastFrame = 1;
    internal const int NoneFrame = -1;
    /// <summary>GOLDEN_FRAME, the name an older reference than the last frame has here.</summary>
    internal const int OlderFrame = 4;
    /// <summary>ALTREF_FRAME, the name of a frame that is shown later than this one.</summary>
    internal const int AheadFrame = 7;
    /// <summary>In the frame meta: a reference whose view is bound alone, from its first sample on, as the motion search has it (no name of a frame: INTRA_FRAME's place).</summary>
    private const int SearchedFrame = 0;
    internal const int NearestMvMode = 13, NearMvMode = 14, GlobalMvMode = 15, NewMvMode = 16;
    /// <summary>The modes of a block with two references, by what each vector is.</summary>
    internal const int NearestNearestMvMode = 17, NearNearMvMode = 18, NearestNewMvMode = 19, NewNearestMvMode = 20, NearNewMvMode = 21, NewNearMvMode = 22, GlobalGlobalMvMode = 23, NewNewMvMode = 24;
    internal const int Block4x4 = 0, Block4x8 = 1, Block8x4 = 2, Block8x8 = 3, Block8x16 = 4, Block16x8 = 5, Block16x16 = 6, Block4x16 = 16, Block16x4 = 17;
    private const int PartitionNone = 0, PartitionHorizontal = 1, PartitionVertical = 2, PartitionHorizontal4 = 8, PartitionVertical4 = 9, DcPred = 0, VPred = 1, D67Pred = 8;

    /// <summary>
    /// PARTITION_HORZ_A, HORZ_B, VERT_A and VERT_B: three blocks. Of the horizontal ones two 8x8 blocks above one of 16x8, or below it; of the vertical ones two to the left of one of 8x16, or to its
    /// right. Their cells have it in <see cref="Av1Mi.Partition"/>, all others 0.
    /// </summary>
    internal const int PartitionHorizontalA = 4, PartitionVerticalA = 6, PartitionVerticalB = 7;

    /// <summary>In the vector buffer: this 16x16 position is intra.</summary>
    public const int IntraBlock = int.MinValue;

    /// <summary>In the vector buffer: this 16x16 position is four 8x8 blocks, each with a vector of its own in the 8x8 units' buffer.</summary>
    public const int SplitBlock = int.MinValue + 1;

    /// <summary>In the vector buffer: this 16x16 position is two blocks of 16x8, one above the other, or two of 8x16; each of the 8x8 units has its block's vector.</summary>
    public const int AcrossBlocks = int.MinValue + 2, TallBlocks = int.MinValue + 3;

    /// <summary>In the vector buffer: this 16x16 position is three blocks; the partitions from <see cref="PartitionHorizontalA"/> on follow each other.</summary>
    internal const int ThreeBlocks = int.MinValue + 4;

    /// <summary>Whether a value of the vector buffer says that the vectors are in the 8x8 units' buffer.</summary>
    internal static bool InUnits(int vector) => vector >= SplitBlock & vector < ThreeBlocks + 4;

    /// <summary>
    /// What a vector in the vector buffers is into, from <see cref="PairKernel"/> and <see cref="ReferenceKernel"/> on: bit 14 of its row, of its column or of both turned (no vector is so long
    /// that these bits are others than the signs'). The row's: into the older reference; the column's: into the last frame, one of two, the other being where the search in the second
    /// reference left it; both: into the frame ahead; neither: into the last frame.
    /// </summary>
    internal const int OlderMark = 1 << 14, PairMark = 1 << 30, AheadMark = OlderMark | PairMark;

    /// <summary>On the second vector of a block of two references: they are weighted by how far away they are.</summary>
    private const int WeightedMark = OlderMark;

    private static int MarkOf(int vector) => (vector ^ (vector >> 1)) & AheadMark;

    /// <summary>The name of the reference a value of the vector buffers is a vector into (the first one, of two).</summary>
    internal static int ReferenceOf(int vector)
    {
        int mark = MarkOf(vector);
        return mark == OlderMark ? OlderFrame : mark == AheadMark ? AheadFrame : LastFrame;
    }

    /// <summary>The vector itself.</summary>
    internal static int WithoutMark(int vector) => vector ^ MarkOf(vector);

    /// <summary>The launch arguments with the quantizer's steps, and the worth of a bit, of a <paramref name="plane"/>.</summary>
    internal static Av1ResidualArgs OfPlane(Av1ResidualArgs args, int plane)
    {
        if (plane == 0) return args;
        args.QDc = plane == 1 ? args.P.UDc : args.P.VDc;
        args.QAc = plane == 1 ? args.P.UAc : args.P.VAc;
        args.Lambda = (int)((long)args.Lambda * (plane == 1 ? args.P.UWorth : args.P.VWorth) >> 8);
        return args;
    }

    /// <summary>Where the quantizer matrix of a transform block of <paramref name="type"/> is in the tables; -1: it has none (Av1ParseKernels.MatrixAt).</summary>
    internal static int MatrixOf(Av1FrameSeqEncodeParams p, ArrayView<int> tab, int plane, int w, int h, int type)
        => Av1ParseKernels.MatrixAt(tab, 15 - ((p.Matrices >> (plane * 4)) & 15), plane, Av1LargeTransformKernels.TxOf(w, h), type);

    /// <summary>
    /// The coefficients of a transform (row by row), each divided by what its matrix multiplies the step with: then the plane's step is right for all of them, and a squared error counts for less where the
    /// step is coarser. Everything that chooses and weighs levels stays as it is without matrices.
    /// </summary>
    internal static void ThroughMatrix(ArrayView<int> c, ArrayView<int> tab, int matrixAt, int w, int h)
    {
        int n = matrixAt < 0 ? 0 : w * h;
        for (int i = 0; i < n; i++)
        {
            int row = i / w, m = tab[matrixAt + (i - row * w) * h + row], v = c[i], a = ((v < 0 ? -v : v) * 32 + (m >> 1)) / m;
            c[i] = v < 0 ? -a : a;
        }
    }

    /// <summary>The step a decoder gives the coefficient at <paramref name="at"/> (column by column) of a block with the matrix at <paramref name="matrixAt"/>.</summary>
    internal static int StepOf(ArrayView<int> tab, int matrixAt, int at, int step) => matrixAt < 0 ? step : (tab[matrixAt + at] * step + 16) >> 5;

    /// <summary>
    /// How much more than luma's a squared error of a <paramref name="plane"/> counts, in 256ths, where a decision adds up the planes at luma's price of a bit: 256 with luma's quantizer. Without it
    /// a finer chroma quantizer's levels were chosen by the plane's price (<see cref="OfPlane"/>) and then left out with the whole block, as not worth luma's.
    /// </summary>
    internal static int WeightOf(Av1FrameSeqEncodeParams p, int plane) => plane == 0 ? 256 : 65536 / (plane == 1 ? p.UWorth : p.VWorth);

    /// <summary>A plane's squared error, or its cost at its own price of a bit, as part of a block's at luma's price (<see cref="WeightOf"/>).</summary>
    internal static long Weighed(long value, int weight) => value * weight >> 8;

    /// <summary>Whether a value of the vector buffers is the first vector of a block with two references.</summary>
    internal static bool IsPair(int vector) => MarkOf(vector) == PairMark & vector != IntraBlock & !InUnits(vector);

    /// <summary>The constant buffer of a frame (host-built metadata and constant tables, no codec data).</summary>
    public static int[] BuildConstants(Av1FrameSeqEncodeParams p)
    {
        var tables = Av1TableData.Data;
        var c = new int[TabAt + tables.Length + Av1QuantizerSteps.Length];   // the steps of every quantizer index behind the tables
        c[MetaAt + Av1FrameMeta.MiCols] = p.FrameMiCols;
        c[MetaAt + Av1FrameMeta.MiRows] = p.FrameMiRows;
        c[MetaAt + Av1FrameMeta.MiStride] = p.FrameMiCols;
        c[MetaAt + Av1FrameMeta.MibSizeLog2] = 4;        // 64x64 superblocks
        // what the prediction reads: the planes as the key frame encoder's reconstruction has them (the same layout
        // for the frame and its one reference, unscaled, which is read inside the picture: samples past it repeat its edge)
        c[MetaAt + Av1FrameMeta.NumPlanes] = 3;
        // the tiles, over whose edges no block overlaps (Av1InterPred)
        c[MetaAt + Av1FrameMeta.TileCols] = p.TileCols; c[MetaAt + Av1FrameMeta.TileRows] = p.TileRows;
        for (int k = 0; k <= p.TileCols; k++) c[MetaAt + Av1FrameMeta.MiColStarts + k] = Math.Min(k * p.TileWidthSb * 16, p.FrameMiCols);
        for (int k = 0; k <= p.TileRows; k++) c[MetaAt + Av1FrameMeta.MiRowStarts + k] = Math.Min(k * p.TileHeightSb * 16, p.FrameMiRows);
        c[MetaAt + Av1FrameMeta.SsX] = SsX(p, 1); c[MetaAt + Av1FrameMeta.SsY] = SsY(p, 1);
        c[MetaAt + Av1FrameMeta.BitDepth] = p.BitDepth;
        c[MetaAt + Av1FrameMeta.FrameWidth] = p.Width; c[MetaAt + Av1FrameMeta.FrameHeight] = p.Height;   // the loop filter's bounds
        for (int plane = 0; plane < 3; plane++)
        {
            int at = plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff, stride = p.ReconWidth >> SsX(p, plane);
            c[MetaAt + Av1FrameMeta.PlaneAt + plane] = at; c[MetaAt + Av1FrameMeta.PlaneStride + plane] = stride;
            for (int rf = SearchedFrame; rf < 8; rf++)
            {
                c[MetaAt + Av1FrameMeta.RefPlaneAt + rf * 3 + plane] = at; c[MetaAt + Av1FrameMeta.RefPlaneStride + rf * 3 + plane] = stride;
                c[MetaAt + Av1FrameMeta.RefPlaneW + rf * 3 + plane] = plane == 0 ? p.Width : p.ChromaWidth;
                c[MetaAt + Av1FrameMeta.RefPlaneH + rf * 3 + plane] = plane == 0 ? p.Height : p.ChromaHeight;
            }
        }
        for (int rf = 0; rf < 8; rf++)
        {
            c[MetaAt + Av1FrameMeta.RefScaleX + rf] = 1 << 14; c[MetaAt + Av1FrameMeta.RefScaleY + rf] = 1 << 14;
            c[MetaAt + Av1FrameMeta.RefStepX + rf] = 1024; c[MetaAt + Av1FrameMeta.RefStepY + rf] = 1024;
        }
        // zero = what the inter header signals: no order hints, no vectors of earlier frames, IDENTITY global motion, no integer MVs, no reference
        // sign bias; and what it signals until Av1InterFrameEncoderGpu says otherwise: no high precision, the EIGHTTAP filter
        int row = Av1DefaultContext.QContext(p.BaseQIndex) * Av1ContextLayout.Size;
        var cdfs = Av1DefaultContext.All;
        for (int i = 0; i < Av1ContextLayout.Size; i++) c[CtxAt + i] = cdfs[row + i];
        Array.Copy(tables, 0, c, TabAt, tables.Length);
        return c;
    }

    /// <summary>
    /// A 16x16 position that starts inside the picture can be one 16x16 block when all of it is inside, else it is 8x8 blocks. What a position is
    /// (it can also be split by choice, <see cref="SplitKernel"/>) the mode info tells: <see cref="IsWhole"/>.
    /// </summary>
    internal static bool Whole16(Av1FrameSeqEncodeParams p, int miRow16, int miCol16)
        => (miRow16 + 2 < p.FrameMiRows) & (miCol16 + 2 < p.FrameMiCols);

    /// <summary>Whether the 16x16 position at (<paramref name="miRow16"/>, <paramref name="miCol16"/>), inside the picture, is one 16x16 block; else 8x8 blocks.</summary>
    internal static bool IsWhole(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int miRow16, int miCol16)
        => mi[(miRow16 * p.FrameMiCols + miCol16) * Av1Mi.Stride + Av1Mi.BSize] - 1 == Block16x16;

    /// <summary>The planes that are coded: 1 or 3.</summary>
    internal static int Planes(Av1FrameSeqEncodeParams p) => p.Monochrome != 0 ? 1 : 3;

    /// <summary>log2 of the luma samples a plane's sample stands for across: 1 for the chroma of 4:2:0 and 4:2:2, else 0.</summary>
    internal static int SsX(Av1FrameSeqEncodeParams p, int plane) => plane == 0 ? 0 : 1 - p.FullChroma;

    /// <summary>log2 of the luma samples a plane's sample stands for down: 1 for the chroma of 4:2:0, else 0.</summary>
    internal static int SsY(Av1FrameSeqEncodeParams p, int plane) => plane == 0 ? 0 : 1 - p.FullChroma - p.HalfChroma;

    /// <summary>
    /// Whether the block at (<paramref name="miRow"/>, <paramref name="miCol"/>) has chroma, where there is any. Where chroma has fewer samples, 4x4 blocks share a chroma block of
    /// 4x4, which the last of them has: four with 4:2:0, two beside each other with 4:2:2. So do two blocks of which each is 4 samples wide or high, in that direction.
    /// </summary>
    internal static bool HasChroma(Av1FrameSeqEncodeParams p, int bsize, int miRow, int miCol)
    {
        int high = bsize == Block4x4 | bsize == Block8x4 | bsize == Block16x4 ? 0 : 1, wide = bsize == Block4x4 | bsize == Block4x8 | bsize == Block4x16 ? 0 : 1;
        return ((miRow | high | (1 - SsY(p, 1))) & (miCol | wide | (1 - SsX(p, 1))) & 1) != 0;
    }

    /// <summary>
    /// The size of the block at a mode info cell (<paramref name="cell"/>: its index times the stride), a square one of 8 &lt;&lt; this pixels. A position of 8 &lt;&lt; n that is in halves or in four
    /// strips has n - 1.
    /// </summary>
    internal static int BlockLog2(ArrayView<int> mi, int cell)
    {
        int bsize = mi[cell + Av1Mi.BSize] - 1;
        return bsize >= Block4x16 ? (bsize - Block4x16) >> 1 : bsize / 3 - 1;
    }

    /// <summary>A block's width and height in 4x4 units, from its size (BLOCK_SIZE).</summary>
    internal static void UnitsOf(int bsize, out int w4, out int h4)
    {
        // in threes: a square, twice as high as wide, twice as wide as high; then in twos: four times as high as wide, four times as wide as high
        bool strip = bsize >= Block4x16;
        int b = strip ? bsize - Block4x16 : bsize, log2 = strip ? b >> 1 : b / 3, shape = strip ? 1 + (b & 1) : b - log2 * 3, longer = (strip ? 4 : 2) << log2;
        w4 = shape == 2 ? longer : 1 << log2;
        h4 = shape == 1 ? longer : 1 << log2;
    }

    /// <summary>log2 of how many places of a 16x16 position a block may start at: its four 8x8 units, or with <see cref="Av1FrameSeqEncodeParams.Narrow"/> its sixteen 4x4 units.</summary>
    internal static int StartsLog2(Av1FrameSeqEncodeParams p) => p.Narrow != 0 ? 4 : 2;

    /// <summary>Place <paramref name="k"/> of these, row by row: its 4x4 unit in the position.</summary>
    internal static void StartOf(Av1FrameSeqEncodeParams p, int k, out int r4, out int c4)
    {
        int half = StartsLog2(p) >> 1, across = 1 << half;
        r4 = (k >> half) << (2 - half);
        c4 = (k & (across - 1)) << (2 - half);
    }

    /// <summary>The size (BLOCK_SIZE) of a block of <paramref name="w4"/> x <paramref name="h4"/> 4x4 units, 1 to 4 each.</summary>
    internal static int BlockOf(int w4, int h4)
        => w4 + h4 == 5 ? w4 > h4 ? Block16x4 : Block4x16 : ((w4 < h4 ? w4 : h4) >> 1) * 3 + (w4 == h4 ? 0 : w4 < h4 ? 1 : 2);

    /// <summary>The size of the transforms that a luma block of <paramref name="w"/> x <paramref name="h"/> pixels has at tx_depth <paramref name="depth"/>: the longer side in half each time, of a square both.</summary>
    internal static void PartOf(ref int w, ref int h, int depth)
    {
        for (int k = 0; k < depth; k++)
        {
            int across = w, down = h;
            if (across >= down) w >>= 1;
            if (down >= across) h >>= 1;
        }
    }

    /// <summary>A block's width and height in 4x4 units, from its size, for what goes by 8x8 units: 2 at least.</summary>
    internal static void SizeOf(int bsize, out int w4, out int h4)
    {
        UnitsOf(bsize, out w4, out h4);
        if (w4 < 2) w4 = 2;
        if (h4 < 2) h4 = 2;
    }

    /// <summary>BLOCK_8X8, 16X16, 32X32, 64X64 for <paramref name="log2"/> 0 to 3; the transform as large as the block is <paramref name="log2"/> + 1.</summary>
    internal static int SquareBlock(int log2) => 3 * (log2 + 1);

    /// <summary>
    /// The partition context of a block of 8 &lt;&lt; <paramref name="log2"/> pixels (partition_plane_context): whether the blocks above and to the left, in
    /// the tile, are smaller than it, from their sizes in the mode info. <paramref name="table"/>: where Av1Tables.PartitionContextLookup is in <paramref name="constants"/>.
    /// </summary>
    internal static int PartitionContext(ArrayView<int> constants, int table, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int log2)
    {
        int above = 0, left = 0;
        if (miRow > tile.TileMiRowStart)
            above = (constants[table + (mi[((miRow - 1) * tile.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.BSize] - 1) * 2] >> log2) & 1;
        if (miCol > tile.TileMiColStart)
            left = (constants[table + (mi[(miRow * tile.FrameMiCols + miCol - 1) * Av1Mi.Stride + Av1Mi.BSize] - 1) * 2 + 1] >> log2) & 1;
        return left * 2 + above + log2 * 4;
    }

    /// <summary>16x16 positions across the picture: the motion vectors' stride.</summary>
    public static int Cols16(Av1FrameSeqEncodeParams p) => (p.FrameMiCols + 3) >> 2;

    /// <summary>One thread per sample: a plane set of bytes (the key frame encoder's reconstruction) as the int samples the prediction reads.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ToSamplesKernel(Index1D i, ArrayView<byte> src, ArrayView<int> dst) => dst[i] = src[i];

    /// <summary>One thread per sample: a source plane as int samples, to <paramref name="dst"/> from <paramref name="at"/> on. <paramref name="most"/> above 255: two bytes a sample, the low one first.</summary>
    public static void SourceKernel(Index1D i, ArrayView<byte> plane, ArrayView<int> dst, int at, int most)
    {
        int v = plane[most > 255 ? 2 * i.X : i.X];
        if (most > 255) v |= plane[2 * i.X + 1] << 8;
        dst[at + i] = v < most ? v : most;
    }

    /// <summary>One thread per sample: the way back, samples (0 .. 255) as bytes.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ToBytesKernel(Index1D i, ArrayView<int> src, ArrayView<byte> dst) => dst[i] = (byte)src[i];

    /// <summary>One thread per pixel of the picture's luma: the reference's (or the source's), tightly packed, its upper eight bits (the motion search reads bytes).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void LumaKernel(Index1D i, ArrayView<int> samples, ArrayView<byte> luma, int width, int stride, int shift)
    {
        int y = i / width;
        luma[i] = (byte)(samples[y * stride + (i - y * width)] >> shift);
    }

    /// <summary>One thread per output byte: the picture's planes (Y, U, V, cropped, tightly packed) of a frame's samples; above 8 bits two bytes a sample, the low one first.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PackKernel(Index1D i, ArrayView<int> samples, ArrayView<byte> dst, Av1FrameSeqEncodeParams p)
    {
        int yLen = p.Width * p.Height, uvLen = p.ChromaWidth * p.ChromaHeight, wide = p.BitDepth > 8 ? 1 : 0;
        int k = i >> wide, at = 0, w = p.Width, stride = p.ReconWidth;
        if (k >= yLen)
        {
            w = p.ChromaWidth; stride = p.ReconWidth >> SsX(p, 1);
            k -= yLen; at = p.ReconUOff;
            if (k >= uvLen) { k -= uvLen; at = p.ReconVOff; }
        }
        int y = k / w;
        dst[i] = (byte)(samples[at + y * stride + (k - y * w)] >> (8 * (i & wide)));
    }

    /// <summary>
    /// Refinement passes of <see cref="RefineKernel"/>: the 8 half-pel neighbours, the 8 quarter-pel neighbours, then
    /// <see cref="RefineMerge"/> and the passes after it: zero and the vectors of the 4 positions at a distance of 4, 2, 1 and 1
    /// positions. The search can settle on a false match in a repeating texture; a right vector nearby spreads over it this way.
    /// </summary>
    public const int RefineHalf = 0, RefineQuarter = 1, RefineMerge = 2, RefinePasses = 6;

    /// <summary>A pass over the 8 whole-pixel neighbours (the 8x8 blocks', which start from the 16x16 positions' vectors).</summary>
    public const int RefineWhole = RefinePasses;

    /// <summary>A pass over the 8 neighbours at an eighth of a pixel, for a frame that allows them (<see cref="Av1InterSyntax.HighPrecision"/>).</summary>
    public const int RefineEighth = RefinePasses + 1;

    /// <summary>interpolation_filter = SWITCHABLE: every block says its own.</summary>
    internal const int SwitchableFilter = 4;

    /// <summary>EIGHTTAP, EIGHTTAP_SMOOTH and EIGHTTAP_SHARP, what a block can have.</summary>
    internal const int BlockFilters = 3;

    /// <summary>What a block can choose where a stream has filters for each direction (enable_dual_filter): every pair of the three.</summary>
    internal const int FilterPairs = BlockFilters * BlockFilters;

    /// <summary>
    /// A block's filters as the mode info has them, the vertical one in the low 16 bits and the horizontal one above it: the first <see cref="BlockFilters"/> have the same both ways, the
    /// others up to <see cref="FilterPairs"/> two that differ.
    /// </summary>
    private static int FiltersOf(int candidate)
    {
        int mixed = candidate - BlockFilters, down = mixed >> 1, across = down + 1 + (mixed & 1);
        return mixed < 0 ? candidate * 0x10001 : down | (across < BlockFilters ? across : across - BlockFilters) << 16;
    }

    /// <summary>
    /// One thread per 16x16 position, or per 8x8 unit (<paramref name="size"/>: 16 or 8; the buffers have a value per thread): of its vector in <paramref name="mvsIn"/> and this pass's candidates, the one with the least
    /// cost: the luma difference between the source and the decoder's own prediction (Av1InterPred.PredictTranslation: EIGHTTAP,
    /// its edge handling), plus <paramref name="newMvCost"/> for a vector that has to be coded. Every position reads the same snapshot.
    /// <paramref name="costs"/> gets the cost of the vector kept.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RefineKernel(
        Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src,
        ArrayView<int> mvsIn, ArrayView<int> mvsOut, ArrayView<int> costs, Av1FrameSeqEncodeParams p, int pass, int newMvCost, int size)
        => Refine(i, reference, meta, tables, src, mvsIn, mvsOut, costs, p, pass, newMvCost, size, tables, false);

    /// <summary><see cref="RefineKernel"/> with the differences transformed (<see cref="Hadamard"/>).</summary>
    public static void RefineTransformedKernel(
        Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src,
        ArrayView<int> mvsIn, ArrayView<int> mvsOut, ArrayView<int> costs, Av1FrameSeqEncodeParams p, int pass, int newMvCost, int size)
    {
        var d = LocalMemory.Allocate<int>(64);
        Refine(i, reference, meta, tables, src, mvsIn, mvsOut, costs, p, pass, newMvCost, size, d, true);
    }

    /// <summary>
    /// 64 differences as an 8x8 Hadamard transform in place, for a sum of its sizes that says better than that of the differences what a transform will have to code: a gentle slope costs little, noise
    /// all of it. <paramref name="points"/> is 64 (not a constant, or the loops would be unrolled).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Hadamard(ArrayView<int> d, int at, int points)
    {
        for (int step = 1; step < points; step <<= 1)
            for (int k = 0; k < points >> 1; k++)
            {
                // the pairs that differ in one bit of their number: three stages along the rows, three down the columns
                int low = k & (step - 1), a = at + ((k - low) << 1) + low, one = d[a], other = d[a + step];
                d[a] = one + other;
                d[a + step] = one - other;
            }
    }

    /// <summary>The sum of a transform's sizes, scaled so that noise has the sum it has without the transform.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int TransformedSum(ArrayView<int> d, int at, int points)
    {
        int sum = 0;
        for (int n = 0; n < points; n++) sum += d[at + n] < 0 ? -d[at + n] : d[at + n];
        return (sum + 4) >> 3;
    }

    /// <summary>
    /// <paramref name="cost"/> and what the prediction of a block of <paramref name="w"/> x <paramref name="h"/> (its <paramref name="inside"/> x <paramref name="lines"/> pixels in the picture) with
    /// one vector leaves of the source's luma; less exact once it is <paramref name="most"/>. <paramref name="transformed"/>, a constant: by pieces of 8x8 in <paramref name="d"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BlockCost(ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, Av1FrameSeqEncodeParams p, int from, int mv, int w, int h, int inside,
        int lines, int x, int y, int toLeft, int toRight, int toTop, int toBottom, int cost, int most, ArrayView<int> d, bool transformed)
    {
        if (transformed)
        {
            int points = w > 0 ? 64 : 0, across = w >> 3, pieces = across * (h >> 3);
            for (int b = 0; b < pieces && cost < most; b++)
            {
                int left = b % across * 8, top = b / across * 8;
                for (int n = 0; n < points; n++)
                {
                    int dx = left + (n & 7), dy = top + (n >> 3), v = 0;
                    if (dx < inside & dy < lines)
                        v = src[p.YPlaneOff + (y + dy) * p.Width + x + dx] - Av1InterPred.PredictTranslation(reference, meta, tables, from, 0, 0, 0,
                            mv, 0, w, h, x, y, dx, dy, toLeft, toRight, toTop, toBottom, false, p.BitDepth);
                    d[n] = v;
                }
                Hadamard(d, 0, points);
                cost += TransformedSum(d, 0, points);
            }
        }
        else
        {
            for (int dy = 0; dy < lines && cost < most; dy++)
                for (int dx = 0; dx < inside; dx++)
                    cost += Difference(src[p.YPlaneOff + (y + dy) * p.Width + x + dx], Av1InterPred.PredictTranslation(reference, meta, tables, from, 0, 0, 0,
                        mv, 0, w, h, x, y, dx, dy, toLeft, toRight, toTop, toBottom, false, p.BitDepth));
        }
        return cost;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Refine(
        int i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src,
        ArrayView<int> mvsIn, ArrayView<int> mvsOut, ArrayView<int> costs, Av1FrameSeqEncodeParams p, int pass, int newMvCost, int size, ArrayView<int> differences, bool transformed)
    {
        int size4 = size >> 2;
        int cols = (p.FrameMiCols + size4 - 1) / size4, rows = (p.FrameMiRows + size4 - 1) / size4;
        int row = i / cols, col = i - row * cols;
        int x = col * size, y = row * size;
        int w = p.Width - x < size ? p.Width - x : size, h = p.Height - y < size ? p.Height - y : size;
        int toLeft = -(col * size4 * 32), toRight = (p.FrameMiCols - size4 - col * size4) * 32;
        int toTop = -(row * size4 * 32), toBottom = (p.FrameMiRows - size4 - row * size4) * 32;
        int centre = mvsIn[i];
        bool centreFree = centre == 0;   // costs no vector in the stream: zero, or (merge pass) a neighbour's
        bool merge = pass >= RefineMerge & pass < RefinePasses;
        int distance = pass == RefineMerge ? 4 : pass == RefineMerge + 1 ? 2 : 1;
        if (merge | size == 8)   // an 8x8 block's search starts from vectors its neighbours have
            for (int k = 0; k < 4; k++)
            {
                int nr = row + (k == 1 ? -1 : k == 3 ? 1 : 0), nc = col + (k == 0 ? -1 : k == 2 ? 1 : 0);
                if (nr >= 0 & nc >= 0 & nr < rows & nc < cols)
                    if (mvsIn[nr * cols + nc] == centre) centreFree = true;
            }
        int step = pass == RefineWhole ? 8 : pass == RefineHalf ? 4 : pass == RefineQuarter ? 2 : 1;
        int best = int.MaxValue, bestMv = centre;
        int candidates = merge ? 6 : 9;   // a runtime bound: one prediction call site
        for (int k = 0; k < candidates; k++)
        {
            int mv = centre;
            bool valid = true, free = centreFree;
            if (k > 0)
            {
                if (merge)
                {
                    free = distance == 1;   // a direct neighbour's vector is not coded again
                    mv = 0;
                    if (k > 1)
                    {
                        int nr = row + (k == 3 ? -distance : k == 5 ? distance : 0), nc = col + (k == 2 ? -distance : k == 4 ? distance : 0);
                        valid = nr >= 0 & nc >= 0 & nr < rows & nc < cols;
                        if (valid) mv = mvsIn[nr * cols + nc];
                    }
                    if (mv == centre) valid = false;   // scored as the centre
                }
                else
                {
                    int j = k - 1 + (k > 4 ? 1 : 0);   // the 3x3 neighbourhood without its centre
                    mv = Av1Mv.Make(Av1Mv.Row(centre) + (j / 3 - 1) * step, Av1Mv.Col(centre) + (j % 3 - 1) * step);
                    free = false;
                }
            }
            if (valid)
            {
                int cost = BlockCost(reference, meta, tables, src, p, SearchedFrame, mv, size, size, w, h, x, y, toLeft, toRight, toTop, toBottom, free || mv == 0 ? 0 : newMvCost, best,
                    differences, transformed);
                if (cost < best) { best = cost; bestMv = mv; }
            }
        }
        mvsOut[i] = bestMv;
        costs[i] = best;
    }

    /// <summary>
    /// The mean of the last frame and a second reference (<paramref name="with"/>: its name), before <see cref="ReferenceKernel"/>: thread = 16x16 position or 8x8 unit (<paramref name="size"/>: 16 or 8). With the vectors the two searches
    /// found it is taken where its difference to the source, what both vectors cost and <paramref name="bias"/> are less than either reference alone
    /// (<paramref name="otherBias"/>: that kernel's); the first vector is marked (<see cref="IsPair"/>). Weighted by how far away the two are it is taken where that is closer than the
    /// mean by more than <paramref name="weightBias"/> (negative: never), and the second vector is marked.
    /// </summary>
    public static void PairKernel(Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs,
        ArrayView<int> otherMvs, ArrayView<int> otherCosts, Av1FrameSeqEncodeParams p, int bias, int otherBias, int size, int with, int weightBias)
        => Pair(i, reference, meta, tables, src, mvs, costs, otherMvs, otherCosts, p, bias, otherBias, size, with, weightBias, tables, false);

    /// <summary><see cref="PairKernel"/> after a search with <see cref="RefineTransformedKernel"/>.</summary>
    public static void PairTransformedKernel(Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs,
        ArrayView<int> otherMvs, ArrayView<int> otherCosts, Av1FrameSeqEncodeParams p, int bias, int otherBias, int size, int with, int weightBias)
    {
        var d = LocalMemory.Allocate<int>(128);
        Pair(i, reference, meta, tables, src, mvs, costs, otherMvs, otherCosts, p, bias, otherBias, size, with, weightBias, d, true);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Pair(int i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs,
        ArrayView<int> otherMvs, ArrayView<int> otherCosts, Av1FrameSeqEncodeParams p, int bias, int otherBias, int size, int with, int weightBias, ArrayView<int> d, bool transformed)
    {
        int size4 = size >> 2, cols = (p.FrameMiCols + size4 - 1) / size4, row = i / cols, col = i - row * cols, x = col * size, y = row * size;
        int w = p.Width - x < size ? p.Width - x : size, h = p.Height - y < size ? p.Height - y : size;
        int toLeft = -(col * size4 * 32), toRight = (p.FrameMiCols - size4 - col * size4) * 32;
        int toTop = -(row * size4 * 32), toBottom = (p.FrameMiRows - size4 - row * size4) * 32;
        int first = mvs[i], second = otherMvs[i], references = size > 0 ? 2 : 0;   // a runtime bound: one prediction call site
        int alone = 0, both = 0, apart = 0, share = 8, otherShare = 8;   // apart: weighted, with these shares of 16
        if (weightBias >= 0) Av1InterPred.DistWeights(meta, tables, LastFrame, with, out share, out otherShare);
        if (transformed)
        {
            int points = 32 * references, across = size >> 3;
            for (int b = 0; b < across * across; b++)
            {
                int left = b % across * 8, top = b / across * 8;
                for (int k = 0; k < references; k++)
                {
                    for (int n = 0; n < points; n++)
                    {
                        int dx = left + (n & 7), dy = top + (n >> 3), v = 0;
                        if (dx < w & dy < h)
                            v = src[p.YPlaneOff + (y + dy) * p.Width + x + dx] - Av1InterPred.Average(2 * Av1InterPred.PredictTranslation(reference, meta, tables, k == 0 ? LastFrame : with, 0, 0, 0,
                                k == 0 ? first : second, 0, size, size, x, y, dx, dy, toLeft, toRight, toTop, toBottom, true, p.BitDepth), p.BitDepth);
                        d[64 * k + n] = v;
                    }
                    Hadamard(d, 64 * k, points);
                    alone += TransformedSum(d, 64 * k, points);
                }
                // what the mean leaves is the mean of what both leave, and so are the transforms; weighted likewise
                for (int n = 0; n < points; n++)
                {
                    int one = d[n], other = d[64 + n];
                    d[n] = one + other;
                    d[64 + n] = one * share + other * otherShare;
                }
                both += (TransformedSum(d, 0, points) + 1) >> 1;
                apart += (TransformedSum(d, 64, points) + 8) >> 4;
            }
        }
        else
        {
            for (int dy = 0; dy < h; dy++)
                for (int dx = 0; dx < w; dx++)
                {
                    int s = src[p.YPlaneOff + (y + dy) * p.Width + x + dx], sum = 0, shares = 0;
                    for (int k = 0; k < references; k++)
                    {
                        int v = Av1InterPred.PredictTranslation(reference, meta, tables, k == 0 ? LastFrame : with, 0, 0, 0, k == 0 ? first : second, 0, size, size, x, y, dx, dy,
                            toLeft, toRight, toTop, toBottom, true, p.BitDepth);
                        alone += Difference(s, Av1InterPred.Average(2 * v, p.BitDepth));
                        sum += v;
                        shares += v * (k == 0 ? share : otherShare);
                    }
                    both += Difference(s, Av1InterPred.Average(sum, p.BitDepth));
                    apart += Difference(s, Av1InterPred.Weighted(shares, p.BitDepth));
                }
        }
        bool weighted = weightBias >= 0 & apart + weightBias < both;
        if (weighted) both = apart + weightBias;
        // a search's cost: the difference it left, and its vector's
        int cost = both + costs[i] + otherCosts[i] - alone + bias;
        if (cost >= costs[i] | cost >= otherCosts[i] + otherBias) return;
        mvs[i] = first ^ PairMark;
        costs[i] = cost;
        if (weighted) otherMvs[i] = second ^ WeightedMark;   // no kernel after this one takes it from there but PairInfoKernel: a pair costs less than either alone
    }

    private static int Difference(int a, int b) => a < b ? b - a : a - b;

    /// <summary>
    /// After <see cref="ModeInfoKernel"/>: thread = mode-info cell; a block with two references gets the second one (<paramref name="with"/>) and both vectors. <paramref name="count"/> gets the 8x8 units
    /// that have two. A block of the last frame alone gets the vector into the second reference as <see cref="Av1MaskKernels.OtherVector"/>.
    /// </summary>
    public static void PairInfoKernel(Index1D i, ArrayView<int> mi, ArrayView<int> mvs, ArrayView<int> mvs8, ArrayView<int> otherMvs, ArrayView<int> otherMvs8, ArrayView<int> count,
        Av1FrameSeqEncodeParams p, int with)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, m = i * Av1Mi.Stride;
        int position = (row >> 2) * Cols16(p) + (col >> 2), unit = (row >> 1) * (p.FrameMiCols >> 1) + (col >> 1), first = mvs[position];
        bool split = InUnits(first);
        if (split) first = mvs8[unit];
        int second = split ? otherMvs8[unit] : otherMvs[position];
        if (!IsPair(first))
        {
            if (mi[m + Av1Mi.RefFrame] == LastFrame) mi[m + Av1MaskKernels.OtherVector] = WithoutMark(second);
            return;
        }
        first = WithoutMark(first);
        if (MarkOf(second) == WeightedMark) mi[m + Av1Mi.CompIdx] = 0;
        second = WithoutMark(second);
        mi[m + Av1Mi.YMode] = Av1GlobalMotionKernels.PairModeOf(p, LastFrame, with, first | second);
        mi[m + Av1Mi.RefFrame] = LastFrame;
        mi[m + Av1Mi.RefFrame1] = with;
        mi[m + Av1Mi.Mv0] = first;
        mi[m + Av1Mi.Mv1] = second;
        if (((row | col) & 1) == 0) Atomic.Add(ref count[0], 1);
    }

    /// <summary>
    /// After <see cref="PairInfoKernel"/>, for blocks that have the reference <paramref name="with"/> alone: thread = mode-info cell; as <see cref="Av1MaskKernels.OtherVector"/> it gets the vector that
    /// the search found for its place in another one (<paramref name="lastMvs"/>, <paramref name="lastMvs8"/>: a further reference's, or the last frame's before another took their place).
    /// </summary>
    public static void LastVectorKernel(Index1D i, ArrayView<int> mi, ArrayView<int> mvs, ArrayView<int> lastMvs, ArrayView<int> lastMvs8, Av1FrameSeqEncodeParams p, int with)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, m = i * Av1Mi.Stride, position = (row >> 2) * Cols16(p) + (col >> 2);
        if (mi[m + Av1Mi.RefFrame] == with & mi[m + Av1Mi.RefFrame1] <= 0)
            mi[m + Av1MaskKernels.OtherVector] = InUnits(mvs[position]) ? WithoutMark(lastMvs8[(row >> 1) * (p.FrameMiCols >> 1) + (col >> 1)]) : WithoutMark(lastMvs[position]);
    }

    /// <summary>
    /// The choice of one more reference: thread = 16x16 position or 8x8 unit; the vector into it takes the place of what was chosen so far where its cost is lower by more than
    /// <paramref name="bias"/>, and gets the reference's <paramref name="mark"/> (<see cref="OlderMark"/>, <see cref="AheadMark"/>).
    /// </summary>
    public static void ReferenceKernel(Index1D i, ArrayView<int> mvs, ArrayView<int> costs, ArrayView<int> otherMvs, ArrayView<int> otherCosts, int bias, int mark)
    {
        int cost = otherCosts[i] + bias;
        if (cost >= costs[i]) return;
        mvs[i] = otherMvs[i] ^ mark;
        costs[i] = cost;
    }

    /// <summary>One thread per 8x8 unit: it starts with the vector of the 16x16 position it is in.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void UnitMotionKernel(Index1D i, ArrayView<int> mvs, ArrayView<int> mvs8, Av1FrameSeqEncodeParams p)
    {
        int cols = p.FrameMiCols >> 1, row = i / cols, col = i - row * cols;
        mvs8[i] = mvs[(row >> 1) * Cols16(p) + (col >> 1)];
    }

    /// <summary>
    /// One thread per 16x16 position: it becomes <see cref="SplitBlock"/> where its 8x8 units with vectors of their own (whose
    /// costs are <paramref name="costs8"/>) cost less than its one vector by more than <paramref name="bias"/>, what three more blocks take to code. Four units of one
    /// vector, chosen the same way, are one block of it (not those with two): its chroma is then predicted as a 16x16 block's. At the picture's edge it is 8x8 blocks either way. <paramref name="costs"/> gets the cost of what the position is now.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SplitKernel(Index1D i, ArrayView<int> mvs, ArrayView<int> costs, ArrayView<int> mvs8, ArrayView<int> costs8, Av1FrameSeqEncodeParams p, int bias)
    {
        int cols = Cols16(p), row = i / cols, col = i - row * cols;
        int cols8 = p.FrameMiCols >> 1, rows8 = p.FrameMiRows >> 1;
        bool whole = Whole16(p, row * 4, col * 4), one = whole;
        int cost = whole ? bias : 0, vector = mvs8[row * 2 * cols8 + col * 2];
        one &= !IsPair(vector);
        for (int k = 0; k < 4; k++)
        {
            int r = row * 2 + (k >> 1), c = col * 2 + (k & 1);
            if (r < rows8 & c < cols8)
            {
                cost += costs8[r * cols8 + c];
                one &= mvs8[r * cols8 + c] == vector;
            }
        }
        if (!whole | cost < costs[i])
        {
            mvs[i] = one ? vector : SplitBlock;
            costs[i] = cost;
        }
    }

    /// <summary>
    /// After <see cref="SplitKernel"/>, thread = 16x16 position: it becomes two blocks of 16x8 or 8x16 where these cost less than what it is by more than <paramref name="bias"/>, what
    /// one more block takes to code. A half's vector is one of the position's units or its own, the one with the least luma difference and <paramref name="newMvCost"/>, unless a unit
    /// beside the half has it too (one of the mean of two references is not tried). Two halves with one vector are one block. The units' vectors go to <paramref name="unitsOut"/>.
    /// 4:2:2 has no blocks of 8x16.
    /// </summary>
    public static void HalvesKernel(Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs,
        ArrayView<int> units, ArrayView<int> unitsOut, Av1FrameSeqEncodeParams p, int bias, int newMvCost)
        => Halves(i, reference, meta, tables, src, mvs, costs, units, unitsOut, p, bias, newMvCost, tables, false);

    /// <summary><see cref="HalvesKernel"/> after a search with <see cref="RefineTransformedKernel"/>.</summary>
    public static void HalvesTransformedKernel(Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs,
        ArrayView<int> units, ArrayView<int> unitsOut, Av1FrameSeqEncodeParams p, int bias, int newMvCost)
    {
        var d = LocalMemory.Allocate<int>(64);
        Halves(i, reference, meta, tables, src, mvs, costs, units, unitsOut, p, bias, newMvCost, d, true);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Halves(int i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs,
        ArrayView<int> units, ArrayView<int> unitsOut, Av1FrameSeqEncodeParams p, int bias, int newMvCost, ArrayView<int> differences, bool transformed)
    {
        int cols = Cols16(p), row = i / cols, col = i - row * cols, cols8 = p.FrameMiCols >> 1, rows8 = p.FrameMiRows >> 1;
        int first = row * 2 * cols8 + col * 2, current = mvs[i], least = costs[i], shape = -1, one = 0, other = 0;
        int shapes = Whole16(p, row * 4, col * 4) ? 2 - p.HalfChroma : 0;
        for (int s = 0; s < shapes; s++)
        {
            // 0: 16x8, 1: 8x16; the position is all inside the picture's 8x8 units, its last pixels may not be
            int w = s == 0 ? 16 : 8, h = 24 - w, total = 0, v0 = 0, v1 = 0;
            for (int half = 0; half < 2; half++)
            {
                int x = col * 16 + s * half * 8, y = row * 16 + (1 - s) * half * 8, at = first + (s == 0 ? half * cols8 : half);
                int inside = p.Width - x < w ? p.Width - x : w, lines = p.Height - y < h ? p.Height - y : h;
                int toLeft = -(x * 8), toRight = (p.FrameMiCols * 4 - w - x) * 8, toTop = -(y * 8), toBottom = (p.FrameMiRows * 4 - h - y) * 8;
                int above = y > 0 ? units[at - cols8] : 0, left = x > 0 ? units[at - 1] : 0, best = int.MaxValue, vector = 0;
                for (int k = 0; k < 5; k++)
                {
                    int v = k < 4 ? units[first + (k >> 1) * cols8 + (k & 1)] : InUnits(current) ? 0 : current;
                    bool valid = !IsPair(v);
                    for (int q = 0; q < k & q < 4; q++) valid &= units[first + (q >> 1) * cols8 + (q & 1)] != v;   // tried already
                    if (valid)
                    {
                        int cost = BlockCost(reference, meta, tables, src, p, ReferenceOf(v), WithoutMark(v), w, h, inside, lines, x, y, toLeft, toRight, toTop, toBottom,
                            v == 0 | v == above | v == left ? 0 : newMvCost, best, differences, transformed);
                        if (cost < best) { best = cost; vector = v; }
                    }
                }
                // (no candidate only where all are of two references: the shape is not taken)
                total = best == int.MaxValue | total == int.MaxValue ? int.MaxValue : total + best;
                if (half == 0) v0 = vector; else v1 = vector;
            }
            if (total != int.MaxValue & v0 != v1) total += bias;
            if (total < least) { least = total; shape = s; one = v0; other = v1; }
        }
        for (int k = 0; k < 4; k++)
        {
            int r = row * 2 + (k >> 1), c = col * 2 + (k & 1);
            if (r < rows8 & c < cols8) unitsOut[r * cols8 + c] = shape < 0 ? units[r * cols8 + c] : (shape == 0 ? k >> 1 : k & 1) == 0 ? one : other;
        }
        if (shape < 0) return;
        mvs[i] = one == other ? one : shape == 0 ? AcrossBlocks : TallBlocks;
        costs[i] = least;
    }

    /// <summary>
    /// What each interpolation filter leaves of the inter blocks: thread = 8x8 unit (raster) of filters i / units (FiltersOf). The unit that starts a block writes the
    /// difference between the source and the decoder's own prediction with that filter, of every plane; 0 where all are the same, at whole pixels in every plane.
    /// After <see cref="ModeInfoKernel"/>: the blocks are of 16x16 at most.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FilterErrorKernel(Index1D i, ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src,
        ArrayView<int> mi, ArrayView<int> errors, Av1FrameSeqEncodeParams p)
    {
        int cols = p.FrameMiCols >> 1, units = cols * (p.FrameMiRows >> 1);
        int candidate = i / units, unit = i - candidate * units, filters = FiltersOf(candidate);
        int miRow = unit / cols * 2, miCol = (unit - unit / cols * cols) * 2;
        int m = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, mv = mi[m + Av1Mi.Mv0], second = mi[m + Av1Mi.Mv1], from = mi[m + Av1Mi.RefFrame];
        int with = mi[m + Av1Mi.RefFrame1];
        bool pair = with > 0;
        bool starts = mi[m + Av1Mi.Origin] == ((miRow << 16) | miCol) & from > 0;
        int planes = starts & ((mv | second) & 0x000F000F) != 0 ? Planes(p) : 0, references = pair ? 2 : 1;   // (one call site of the prediction)
        int share = pair ? 8 : 1, otherShare = 8;
        if (pair & mi[m + Av1Mi.CompIdx] == 0) Av1InterPred.DistWeights(meta, tables, from, with, out share, out otherShare);
        SizeOf(mi[m + Av1Mi.BSize] - 1, out int w4, out int h4);
        int toLeft = -(miCol * 32), toRight = (p.FrameMiCols - w4 - miCol) * 32, toTop = -(miRow * 32), toBottom = (p.FrameMiRows - h4 - miRow) * 32;
        int error = 0;
        for (int plane = 0; plane < planes; plane++)
        {
            int ssx = SsX(p, plane), ssy = SsY(p, plane), across = w4 * 4 >> ssx, down = h4 * 4 >> ssy, x = miCol * 4 >> ssx, y = miRow * 4 >> ssy;
            int width = plane == 0 ? p.Width : p.ChromaWidth, height = plane == 0 ? p.Height : p.ChromaHeight;
            int w = width - x < across ? width - x : across, h = height - y < down ? height - y : down;
            int at = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
            for (int dy = 0; dy < h; dy++)
                for (int dx = 0; dx < w; dx++)
                {
                    int predicted = 0;
                    for (int k = 0; k < references; k++)
                        predicted += (k == 0 ? share : otherShare) * Av1InterPred.PredictTranslation(reference, meta, tables, k == 0 ? from : with, plane, ssx, ssy,
                            k == 0 ? mv : second, filters, across, down, x, y, dx, dy, toLeft, toRight, toTop, toBottom, pair, p.BitDepth);
                    error += Difference(src[at + (y + dy) * width + x + dx], pair ? Av1InterPred.Weighted(predicted, p.BitDepth) : predicted);
                }
        }
        errors[i] = error;
    }

    /// <summary>
    /// One pass of the filters' choice: thread = 8x8 unit; its block's filter to <paramref name="chosen"/>, the one with the least of its difference (<paramref name="errors"/>,
    /// <see cref="FilterErrorKernel"/>) and its symbol's price, <paramref name="bitCost"/> / 512 a bit, with the probabilities the frame starts from and the filters that the last
    /// pass gave the blocks above and to the left (<paramref name="filters"/>; 3 each way before the first). Every pass starts from one snapshot, and any choice is valid. A block that does
    /// not move has the first filter: as GLOBALMV it codes none. <paramref name="candidates"/>: <see cref="BlockFilters"/>, or <see cref="FilterPairs"/>, which have a symbol each way.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseFilterKernel(Index1D i, ArrayView<int> errors, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> filters, ArrayView<int> chosen,
        Av1FrameSeqEncodeParams p, int bitCost, int candidates)
    {
        int cols = p.FrameMiCols >> 1, units = cols * (p.FrameMiRows >> 1), row = i / cols, col = i - row * cols;
        int m = (row * 2 * p.FrameMiCols + col * 2) * Av1Mi.Stride, origin = mi[m + Av1Mi.Origin], miRow = origin >> 16, miCol = origin & 0xFFFF;
        int filter = 0, reference = mi[m + Av1Mi.RefFrame];   // the context counts neighbours with the same one
        if (reference > 0 & (mi[m + Av1Mi.Mv0] | mi[m + Av1Mi.Mv1]) != 0)
        {
            SlotOf(p, miRow, miCol, 0, out var tile, out _);
            int above = NoFilters, left = NoFilters, unit = (miRow >> 1) * cols + (miCol >> 1);
            if (miRow > tile.TileMiRowStart)
                if (Uses(mi, ((miRow - 1) * p.FrameMiCols + miCol) * Av1Mi.Stride, reference)) above = filters[unit - cols];
            if (miCol > tile.TileMiColStart)
                if (Uses(mi, (miRow * p.FrameMiCols + miCol - 1) * Av1Mi.Stride, reference)) left = filters[unit - 1];
            int cdf = Av1ContextLayout.SwitchableInterpCdf + (mi[m + Av1Mi.RefFrame1] > 0 ? 4 : 0) * 4, best = int.MaxValue, bits = candidates > BlockFilters ? 32 : 16;
            for (int k = 0; k < candidates; k++)
            {
                int two = FiltersOf(k), price = 0;
                for (int at = 0; at < bits; at += 16)   // the vertical filter's symbol, then the horizontal one's, whose contexts are 8 further
                    price += Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry((two >> at) & 0xFFFF,
                        cdf + (Av1ParseKernels.InterpTypes((left >> at) & 0xFFFF, (above >> at) & 0xFFFF) + (at >> 1)) * 4, BlockFilters));
                int cost = (errors[k * units + unit] << 9) + (int)((long)price * bitCost >> 9);
                if (cost < best) { best = cost; filter = two; }
            }
        }
        chosen[i] = filter;
    }

    /// <summary>The filters of a neighbour that does not count, both ways.</summary>
    internal const int NoFilters = BlockFilters * 0x10001;

    private static bool Uses(ArrayView<int> mi, int m, int reference) => mi[m + Av1Mi.RefFrame] == reference | mi[m + Av1Mi.RefFrame1] == reference;

    /// <summary>One thread per mode-info cell: its block's filters; <paramref name="count"/> gets the blocks that move by the filters they have, each once for either direction.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ApplyFilterKernel(Index1D i, ArrayView<int> mi, ArrayView<int> filters, ArrayView<int> count, Av1FrameSeqEncodeParams p)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, m = i * Av1Mi.Stride, filter = filters[(row >> 1) * (p.FrameMiCols >> 1) + (col >> 1)];
        mi[m + Av1Mi.InterpFilter] = filter;
        if (mi[m + Av1Mi.Origin] == ((row << 16) | col) & mi[m + Av1Mi.RefFrame] > 0 & (mi[m + Av1Mi.Mv0] | mi[m + Av1Mi.Mv1]) != 0)
        {
            Atomic.Add(ref count[filter & 0xFFFF], 1);
            Atomic.Add(ref count[filter >> 16], 1);
        }
    }

    /// <summary>
    /// One thread per 16x16 position, after the last refinement: where an intra prediction from the source pixels above and to the
    /// left (what the decoder's prediction makes, up to the neighbours' coding error) is closer to the source than the best vector's
    /// prediction by more than <paramref name="bias"/>, the position becomes <see cref="IntraBlock"/>. The predictions tried: DC, and
    /// with <paramref name="modes"/> also V, H and the two 45 degree diagonals (D45 from above and above right, D135 from above, the
    /// corner and the left), an estimate of what the residual pass's choice among every mode reaches. <paramref name="count"/>[0]
    /// counts the intra positions.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraKernel(Index1D i, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs, ArrayView<int> count,
        Av1FrameSeqEncodeParams p, int bias, int modes)
        => Intra(i, src, mvs, costs, count, p, bias, modes, src, false);

    /// <summary><see cref="IntraKernel"/> after a search with <see cref="RefineTransformedKernel"/>.</summary>
    public static void IntraTransformedKernel(Index1D i, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs, ArrayView<int> count,
        Av1FrameSeqEncodeParams p, int bias, int modes)
    {
        var d = LocalMemory.Allocate<int>(64);
        Intra(i, src, mvs, costs, count, p, bias, modes, d, true);
    }

    /// <summary>A pixel of <see cref="IntraKernel"/>'s prediction <paramref name="m"/> for the block at <paramref name="at"/>; <paramref name="last"/>: the last pixel above that there is.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FromEdge(ArrayView<int> src, int at, int width, int m, int dx, int dy, int dc, int last)
    {
        int pred = dc;
        if (m == 1) pred = src[at - width + dx];
        else if (m == 2) pred = src[at - 1 + dy * width];
        else if (m == 3)
        {
            int k = dx + dy + 1;
            pred = src[at - width + (k < last ? k : last)];
        }
        else if (m == 4)
            pred = dx > dy ? src[at - width + dx - dy - 1] : dx < dy ? src[at - 1 + (dy - dx - 1) * width] : src[at - width - 1];
        return pred;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Intra(int i, ArrayView<int> src, ArrayView<int> mvs, ArrayView<int> costs, ArrayView<int> count,
        Av1FrameSeqEncodeParams p, int bias, int modes, ArrayView<int> differences, bool transformed)
    {
        int cols = Cols16(p), r16 = i / cols, c16 = i - r16 * cols;
        int x = c16 * 16, y = r16 * 16;
        int w = p.Width - x < 16 ? p.Width - x : 16, h = p.Height - y < 16 ? p.Height - y : 16;
        int at = p.YPlaneOff + y * p.Width + x;
        // inside the tile: nothing predicts across its edge
        bool up = r16 % (p.TileHeightSb * 4) != 0, left = c16 % (p.TileWidthSb * 4) != 0;
        // above right: the next position's pixels when it is in the picture and the tile, else the last above pixel repeated
        int aboveRight = (c16 + 1) % (p.TileWidthSb * 4) != 0 && x + 16 < p.Width ? (p.Width - x - 16 < 16 ? p.Width - x - 16 : 16) : 0;
        int sum = 0, n = 0;
        if (up)
        {
            for (int k = 0; k < w; k++) sum += src[at - p.Width + k];
            n += w;
        }
        if (left)
        {
            for (int k = 0; k < h; k++) sum += src[at - 1 + k * p.Width];
            n += h;
        }
        int dc = n == 0 ? 1 << (p.BitDepth - 1) : (sum + (n >> 1)) / n;
        int limit = costs[i], best = limit;
        int tries = modes != 0 ? 5 : 1;   // DC, V, H, D45, D135
        for (int m = 0; m < tries; m++)
        {
            if ((m == 1 || m == 3) && !up) continue;
            if (m == 2 && !left) continue;
            if (m == 4 && !(up && left)) continue;
            int cost = bias, last = w + aboveRight - 1;
            if (transformed)
            {
                int points = w > 0 ? 64 : 0;
                for (int b = 0; b < 4 && cost < best; b++)
                {
                    int across = (b & 1) * 8, down = (b >> 1) * 8;
                    for (int q = 0; q < points; q++)
                    {
                        int dx = across + (q & 7), dy = down + (q >> 3), v = 0;
                        if (dx < w & dy < h) v = src[at + dy * p.Width + dx] - FromEdge(src, at, p.Width, m, dx, dy, dc, last);
                        differences[q] = v;
                    }
                    Hadamard(differences, 0, points);
                    cost += TransformedSum(differences, 0, points);
                }
            }
            else
            {
                for (int dy = 0; dy < h && cost < best; dy++)
                    for (int dx = 0; dx < w; dx++) cost += Difference(src[at + dy * p.Width + dx], FromEdge(src, at, p.Width, m, dx, dy, dc, last));
            }
            if (cost < best) best = cost;
        }
        if (best >= limit) return;
        mvs[i] = IntraBlock;
        Atomic.Add(ref count[0], 1);
    }

    /// <summary>Thread i: <paramref name="v"/>[i] = <paramref name="value"/>.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FillKernel(Index1D i, ArrayView<int> v, int value) => v[i] = value;

    /// <summary>
    /// Threads 0 .. 15: what the deblocking kernel reads of a frame's loop filter, a byte each of the four words (<see cref="Av1FilterLevels.Packed"/>): the levels of the vertical and horizontal
    /// edges of Y, of U and V, the sharpness, whether there are deltas, eight of them by reference and two by mode.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FilterLevelsKernel(Index1D i, ArrayView<int> meta, int a, int b, int c, int d)
    {
        int word = i < 8 ? i < 4 ? a : b : i < 12 ? c : d;
        meta[Av1FrameMeta.LfLevel + i] = word << (24 - ((i & 3) << 3)) >> 24;
    }

    /// <summary>
    /// One thread per picture row (luma, then U, then V): the squared error of the frame's row against the source, to
    /// <paramref name="rows"/>. At most 65536 pixels * 255 * 255 does not fit an int, so rows count in units of 16 (rounded down); of more bits a sample in as many more.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RowErrorKernel(Index1D i, ArrayView<int> frame, ArrayView<int> src, ArrayView<int> rows, Av1FrameSeqEncodeParams p)
    {
        int y = i, plane = 0;
        if (y >= p.Height) { y -= p.Height; plane = 1; }
        if (plane == 1 && y >= p.ChromaHeight) { y -= p.ChromaHeight; plane = 2; }
        int width = plane == 0 ? p.Width : p.ChromaWidth, stride = p.ReconWidth >> SsX(p, plane);
        int at = (plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff) + y * stride;
        int srcAt = (plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff) + y * width;
        int sum = 0, part = 0, unit = 4 + 2 * (p.BitDepth - 8);
        for (int x = 0; x < width; x++)
        {
            int d = frame[at + x] - src[srcAt + x];
            part += d * d;
            sum += part >> unit;
            part &= (1 << unit) - 1;
        }
        rows[i] = sum;
    }

    /// <summary>Thread 0: the luma rows' sum, thread 1: the chroma rows', to <paramref name="sums"/>[slot * 2 + thread].</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ErrorSumKernel(Index1D i, ArrayView<int> rows, ArrayView<long> sums, int slot, int lumaRows)
    {
        int from = i == 0 ? 0 : lumaRows, to = i == 0 ? lumaRows : rows.IntLength;
        long sum = 0;
        for (int r = from; r < to; r++) sum += rows[r];
        sums[slot * 2 + i] = sum;
    }

    /// <summary>Threads 0, 1 and 2: the sums of the luma, the U and the V rows (<see cref="RowErrorKernel"/>), to <paramref name="sums"/>[slot * 3 + thread].</summary>
    public static void PlaneErrorSumKernel(Index1D i, ArrayView<int> rows, ArrayView<long> sums, int slot, int lumaRows, int chromaRows)
    {
        int from = i == 0 ? 0 : lumaRows + (i - 1) * chromaRows, to = from + (i == 0 ? lumaRows : chromaRows);
        long sum = 0;
        for (int r = from; r < to; r++) sum += rows[r];
        sums[slot * 3 + i] = sum;
    }

    /// <summary>
    /// CDEF units: thread = one 64x64 unit (raster over the frame's units). The unit's strength index, where the decoder's CDEF
    /// kernel reads it (the unit's first cell: this encoder's blocks never cross a unit), as read_cdef leaves it with cdef_bits 0:
    /// 0 when a block of the unit is not skipped, else -1 (never coded: CDEF leaves the unit alone). <paramref name="coded"/> 1: every
    /// block is first marked not skipped (key frames, whose blocks all code skip = 0).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CdefUnitsKernel(Index1D i, ArrayView<int> mi, Av1FrameSeqEncodeParams p, int coded)
    {
        int unitCols = (p.FrameMiCols + 15) >> 4;
        int row0 = (i / unitCols) * 16, col0 = (i - (i / unitCols) * unitCols) * 16;
        int rows = p.FrameMiRows - row0 < 16 ? p.FrameMiRows - row0 : 16, cols = p.FrameMiCols - col0 < 16 ? p.FrameMiCols - col0 : 16;
        int strength = -1;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
            {
                int m = ((row0 + r) * p.FrameMiCols + col0 + c) * Av1Mi.Stride;
                if (coded != 0) mi[m + Av1Mi.Skip] = 0;
                if (mi[m + Av1Mi.Skip] == 0) strength = 0;
            }
        mi[(row0 * p.FrameMiCols + col0) * Av1Mi.Stride + Av1Mi.CdefStrength] = strength;
    }

    /// <summary>Thread 0: the frame's CDEF damping and its strengths at index <paramref name="set"/> (secondary strengths as used: 4, not the coded 3).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CdefStrengthsKernel(Index1D i, ArrayView<int> meta, int set, int damping, int yPri, int ySec, int uvPri, int uvSec)
    {
        meta[Av1FrameMeta.CdefDamping] = damping;
        meta[Av1FrameMeta.CdefYPri + set] = yPri;
        meta[Av1FrameMeta.CdefYSec + set] = ySec;
        meta[Av1FrameMeta.CdefUvPri + set] = uvPri;
        meta[Av1FrameMeta.CdefUvSec + set] = uvSec;
    }

    /// <summary>Mode info pass: thread = one mode-info cell (row * FrameMiCols + col); <paramref name="mvs"/> has a vector per 16x16 position, <paramref name="mvs8"/> one per 8x8 unit, for the positions that are <see cref="SplitBlock"/>.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ModeInfoKernel(Index1D i, ArrayView<int> mi, ArrayView<int> mvs, ArrayView<int> mvs8, Av1FrameSeqEncodeParams p)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        int mv = mvs[(row >> 2) * Cols16(p) + (col >> 2)];
        bool units = InUnits(mv), whole = Whole16(p, row & ~3, col & ~3) & !units;
        int threes = units & mv >= ThreeBlocks ? mv - ThreeBlocks + PartitionHorizontalA : PartitionNone, half = (threes & 2) == 0 ? row & 2 : col & 2;   // (in which half the cell is, of those one of which is one block)
        bool large = threes != PartitionNone & (half != 0) == ((threes & 1) == 0);   // HORZ_A and VERT_A: the second half
        int w4 = whole | mv == AcrossBlocks | (large & (threes & 2) == 0) ? 4 : 2, h4 = whole | mv == TallBlocks | (large & (threes & 2) != 0) ? 4 : 2;
        if (units) mv = mvs8[(row >> 1) * (p.FrameMiCols >> 1) + (col >> 1)];
        int m = i * Av1Mi.Stride;
        bool intra = mv == IntraBlock;
        int reference = ReferenceOf(mv);
        mv = WithoutMark(mv);
        for (int k = 0; k < Av1Mi.Stride; k++) mi[m + k] = 0;
        mi[m + Av1Mi.BSize] = (whole ? Block16x16 : w4 > h4 ? Block16x8 : w4 < h4 ? Block8x16 : Block8x8) + 1;
        mi[m + Av1Mi.YMode] = intra ? DcPred : Av1GlobalMotionKernels.ModeOf(p, reference, mv);   // the chroma mode is 0: UV_DC_PRED
        mi[m + Av1Mi.Mv0] = intra ? 0 : mv;
        mi[m + Av1Mi.Skip] = 1;
        int tx = whole ? 2 : w4 == h4 ? 1 : w4 > h4 ? 8 : 7;   // TX_16X16, TX_8X8, TX_16X8, TX_8X16 (TX_MODE_LARGEST)
        mi[m + Av1Mi.TxSize] = tx;
        mi[m + Av1Mi.InterTxSize] = tx;
        mi[m + Av1Mi.RefFrame] = intra ? 0 : reference;
        mi[m + Av1Mi.RefFrame1] = NoneFrame;
        mi[m + Av1Mi.QIndex] = p.BaseQIndex;
        mi[m + Av1Mi.CompIdx] = 1;
        mi[m + Av1Mi.Partition] = threes;
        mi[m + Av1Mi.Origin] = ((row & -h4) << 16) | (col & -w4);
    }

    /// <summary>The tile a 16x16 position is in, its parameters, and the position's slot in the tile's coefficient buffer.</summary>
    internal static int SlotOf(Av1FrameSeqEncodeParams p, int miRow, int miCol, int coefStride, out Av1FrameSeqEncodeParams tile, out int slotBase)
    {
        int g = miRow / (p.TileHeightSb * 16) * p.TileCols + miCol / (p.TileWidthSb * 16);
        tile = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        int row = (miRow - tile.TileMiRowStart) >> 2, col = (miCol - tile.TileMiColStart) >> 2;
        int sb = (row >> 2) * SbCols(tile) + (col >> 2);
        int z = (((row >> 1) & 1) * 2 + ((col >> 1) & 1)) * 4 + (row & 1) * 2 + (col & 1);
        slotBase = g * coefStride + (sb * 16 + z) * Av1FrameSequentialEncodeKernel.SlotIntsOf(p);
        return g;
    }

    internal static int SbCols(Av1FrameSeqEncodeParams tile) => (tile.TileMiColEnd - tile.TileMiColStart + 15) >> 4;

    /// <summary>
    /// The first position row of the intra wave <paramref name="wave"/>: the positions with 2 * row + column == wave, so each
    /// comes after the positions above, to its left and above right of it (the decoder may predict from all three; the one below
    /// left always comes later: see <see cref="NeedsLater"/>).
    /// </summary>
    public static int IntraWaveFirstRow(int wave, int cols) => wave - (cols - 1) <= 0 ? 0 : (wave - (cols - 1) + 1) >> 1;

    /// <summary>The number of positions of the intra wave <paramref name="wave"/> (<see cref="IntraWaveFirstRow"/>).</summary>
    public static int IntraWaveCount(int wave, int cols, int rows)
    {
        int last = wave >> 1;
        if (last > rows - 1) last = rows - 1;
        return last - IntraWaveFirstRow(wave, cols) + 1;
    }

    /// <summary>The columns and rows of 16x16 positions of a frame's largest tile: the waves run in every tile at once, no block predicts from another tile.</summary>
    internal static int IntraTile(Av1FrameSeqEncodeParams p, out int rows)
    {
        int cols = p.TileWidthSb * 4, all = (p.FrameMiRows + 3) >> 2;
        rows = p.TileHeightSb * 4;
        if (rows > all) rows = all;
        return cols < Cols16(p) ? cols : Cols16(p);
    }

    /// <summary>
    /// The position of a thread of an intra wave, each tile's one after another; false: outside the frame, whose last tiles can be smaller. <paramref name="quarter"/> 0: the waves go by positions;
    /// 1 to 4: by blocks of 32x32, and this is the position of the block's first to fourth quarter (<see cref="WithLarge"/>).
    /// </summary>
    internal static bool IntraPosition(Av1FrameSeqEncodeParams p, int wave, int thread, int quarter, out int miRow, out int miCol)
    {
        int cols = IntraTile(p, out int rows), large = quarter != 0 ? 1 : 0;
        cols = (cols + large) >> large;
        int count = IntraWaveCount(wave, cols, (rows + large) >> large), tile = thread / count, tileRow = tile / p.TileCols, first = quarter - large;
        int row = IntraWaveFirstRow(wave, cols) + thread - tile * count;
        miRow = (tileRow * p.TileHeightSb * 4 + (row << large) + (first >> 1)) * 4;
        miCol = ((tile - tileRow * p.TileCols) * p.TileWidthSb * 4 + (wave - 2 * row << large) + (first & 1)) * 4;
        return (miRow < p.FrameMiRows) & (miCol < p.FrameMiCols);
    }

    /// <summary>
    /// The entropy context an intra block's units have until it is coded, for the choices among the inter blocks next to it, which come before (Av1DropKernels, Av1LargeTransformKernels):
    /// it most likely has coefficients, and the sign of its DC is not known. Without it they would read what the last frame left there.
    /// </summary>
    internal const int ContextToCome = 1;

    /// <summary>
    /// Residual pass of the inter blocks: thread = one 16x16 position (raster, from args.Start). <paramref name="frame"/> has the frame's prediction and gets
    /// its reconstruction; the coefficients and entropy contexts go to the position's slot of <paramref name="coefs"/>, laid out as the key frame's transform
    /// pass leaves them. The intra blocks (<see cref="IntraResidualKernel"/>) come after it.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ResidualKernel(
        Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> coefs,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<int> tab, ArrayView<int> mi, Av1ResidualArgs args)
        => Residuals(i, src, frame, coefs, xfInt, xfShort, tab, mi, args, false);

    /// <summary>
    /// As <see cref="ResidualKernel"/>, each block with the transform type Av1TransformTypeKernels.ChooseKernel left in the mode info of its first cell; chroma has luma's. A block whose
    /// luma has no level says no type: it is DCT_DCT, also for chroma. A kernel of its own: every transform is in it, and the other one's shader has the DCT's alone.
    /// </summary>
    public static void TypedResidualKernel(
        Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> coefs,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<int> tab, ArrayView<int> mi, Av1ResidualArgs args)
        => Residuals(i, src, frame, coefs, xfInt, xfShort, tab, mi, args, true);

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]   // for the constant
    private static void Residuals(
        Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> coefs,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<int> tab, ArrayView<int> mi, Av1ResidualArgs args, bool typed)
    {
        var p = args.P;
        int cols = Cols16(p), pos = args.Start + i;
        int miRow = pos / cols * 4, miCol = (pos - pos / cols * cols) * 4;
        if (!((miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        if (typed) args = Av1QuantizerSteps.OfBlock(args, tab, mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.QIndex], false);
        SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out int slotBase);
        var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        int planes = Planes(p);
        for (int k = 0; k < 1 << StartsLog2(p); k++)
        {
            StartOf(p, k, out int r, out int c);   // a block starts here, or it is a part of one
            r += miRow;
            c += miCol;
            // the intra blocks (reference frame INTRA_FRAME: 0) are IntraResidualKernel's: here each of their units says what is known of them
            int own = (r * p.FrameMiCols + c) * Av1Mi.Stride;
            bool intra = false, codes = (r < p.FrameMiRows) & (c < p.FrameMiCols);
            if (codes)
            {
                intra = mi[own + Av1Mi.RefFrame] == 0;
                codes = intra ? ((r | c) & 1) == 0 : mi[own + Av1Mi.Origin] == ((r << 16) | c);
            }
            if (codes)
            {
                int bsize = intra ? Block8x8 : mi[own + Av1Mi.BSize] - 1, type = typed ? mi[own + Av1Mi.TxType] : 0;
                UnitsOf(bsize, out int w4, out int h4);
                for (int plane = 0; plane < (HasChroma(p, bsize, r, c) ? planes : 1); plane++)
                {
                    int w = PlaneSize(w4, SsX(p, plane)), h = PlaneSize(h4, SsY(p, plane)), at = BlockCoefs(p, slotBase, w4, h4, r, c, plane, intra ? PartitionNone : mi[own + Av1Mi.Partition]), ctx = Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, r, c);
                    if (intra) coefs[ctx] = ContextToCome;
                    else
                    {
                        // the inverse transform's scratch is behind the coefficients of the largest block, twice
                        var quantizer = OfPlane(args, plane);
                        bool any = TypedResidual(src, frame, coefs, at, ctx, quantizer.QDc, quantizer.QAc, ints, shorts, r, c, plane, w, h, typed ? type : 0, tile, ints, 512, tab, args.DeadZone,
                            quantizer.Lambda, 0);
                        if (typed & plane == 0 & !any)
                        {
                            type = 0;
                            mi[own + Av1Mi.TxType] = 0;
                        }
                    }
                    Av1FrameSequentialEncodeKernel.SpreadContext(p, coefs, slotBase, plane, r, c, w4, h4);
                }
            }
        }
    }

    /// <summary>
    /// The intra blocks of one wave of 16x16 positions (args.Diagonal; thread, after args.Start: <see cref="IntraPosition"/>), after the inter
    /// blocks and the waves before it: each block picks its luma mode (args.Modes 0: DC only) and writes it to <paramref name="mi"/>, predicts, and codes its
    /// residual as <see cref="ResidualKernel"/> does. A thread's prediction scratch is <paramref name="xfInt"/> at args.ScratchStart + thread *
    /// <see cref="IntraScratchInts"/>; <paramref name="tab"/>: the decoder's tables. With args.SplitBits a 16x16 position is coded as one block, then as
    /// four 8x8 blocks, and stays the one of the lower rate-distortion cost; with <see cref="WithIntraHalves"/> two of 16x8 and two of 8x16 compete too; with <see cref="WithIntra4x4"/> so is each
    /// 8x8 block against four 4x4 blocks. A launch does all of these steps or some (args.FirstStep, args.LastStep). Step <see cref="IntraSteps"/>, by itself, is the luma of the block of 32x32 whose
    /// first quarter the position is, in four transforms of 16x16, for Av1LargeIntraKernels.
    /// </summary>
    /// <remarks>A kernel of its own, for the time WebGPU takes to build the pipelines: they grow faster than the shaders, and two are built side by side.
    /// Every transform type goes one way here (<see cref="TypedResidual"/>, DCT_DCT too: the same forward transforms, and the decoder's inverse).</remarks>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraResidualKernel(
        Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> coefs,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<int> tab, ArrayView<int> mi, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        if (!IntraPosition(p, args.Diagonal, args.Start + i, args.Quarter, out int miRow, out int miCol)) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.QIndex], true);
        p = args.P;
        int tileIndex = SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out int slotBase);
        var tileCoefs = coefs.SubView((long)tileIndex * args.CoefStride, args.CoefStride);
        var lv = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        int sAt = args.ScratchStart + (int)i * IntraScratchInts, positionAt = sAt + Av1IntraPred.ScratchInts, leafAt = positionAt + PositionInts, lumaAt = leafAt + LeafInts;
        int runnersAt = sAt + RunnersAt, stateAt = runnersAt + RunnersInts, runners = args.Modes >> RunnersShift & 15;
        // the mode info grid tells the intra blocks (reference frame INTRA_FRAME: 0) from the inter ones
        int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        // what the steps hand on: whether the position is one block, whether it may become four, whether the frame has the best so far (else the scratch has it), whether the scratch has the 8x8 block
        // as it is in the frame, and the costs so far; from one launch to the next in the scratch
        bool whole, choose, better = true, kept = false, halves = (args.Modes & WithIntraHalves) != 0, strips = (args.Modes & WithIntraStrips) != 0;
        bool threes = halves & (args.Modes & WithIntraThrees) != 0;
        int threesAt = stateAt + JoinedState + 3;   // what each of the partitions into three may cost, from its blocks in the others
        long wholeCost = 0, splitCost = (long)args.Lambda * args.SplitBits, leafCost = 0;
        int leafSide = 0, wholeSide = 0, ssx = SsX(p, 1), ssy = SsY(p, 1), planes = Planes(p);
        if (args.FirstStep == 0)
        {
            whole = IsWhole(mi, p, miRow, miCol);
            choose = args.SplitBits > 0 & args.Modes != 0 & whole && mi[own + Av1Mi.RefFrame] == 0;
            for (int t = 0; t < 4; t++) SetLong(xfInt, threesAt + 2 * t, t > 1 & p.HalfChroma != 0 ? long.MaxValue >> 2 : 0);
        }
        else
        {
            whole = (xfInt[stateAt] & 1) != 0;
            choose = (xfInt[stateAt] & 2) != 0;
            better = (xfInt[stateAt] & 4) != 0;
            kept = (xfInt[stateAt] & 8) != 0;
            leafSide = xfInt[stateAt + 1];
            wholeCost = Long(xfInt, stateAt + 2);
            splitCost = Long(xfInt, stateAt + 4);
            leafCost = Long(xfInt, stateAt + 6);
            wholeSide = xfInt[stateAt + 8];
        }
        // one call site of everything large: step 0 is the position as one block, 1 and 2 as two of 16x8, 3 and 4 as two of 8x16, 5 as four of 16x4, 6 as four of 4x16; then each 8x8 block as it is
        // (7, 11, 15, 19), as two of 8x4, two of 4x8 and four of 4x4, of which the cheapest stays; 23 to 25 are the blocks of the likeliest partition into three; the last step keeps the best of all of them
        for (int step = args.FirstStep; step < args.LastStep; step++)
        {
            bool large = step == 0, decide = step == IntraSteps - 1, joined = step == IntraSteps, half = !large & step < FirstStrips, strip = step >= FirstStrips & step < FirstQuarter;
            bool three = step >= FirstThree & step < IntraSteps - 1, quarter = step >= FirstQuarter & step < FirstThree, second = (half & (step & 1) == 0) | (three & step > FirstThree);
            int kind = quarter ? (step - FirstQuarter) & 3 : 0;
            bool upright = half ? step > 2 : strip ? step == FirstStrips + 1 : kind == 2, several = strip | kind > 0;
            // the 8x8 unit where the step's area starts, and its size in 4x4 units: that of the block or of the several blocks that the step codes there; then that of each block
            int leaf = quarter ? (step - FirstQuarter) >> 2 : !second ? 0 : upright ? 1 : 2;
            int w4 = joined ? 8 : quarter | (half & upright) ? 2 : 4, h4 = joined ? 8 : quarter | (half & !upright) ? 2 : 4, partition = PartitionNone;
            if (three)
            {
                int type = 0, block = step - FirstThree;
                for (int t = 1; t < 4; t++)
                    if (Long(xfInt, threesAt + 2 * t) < Long(xfInt, threesAt + 2 * type)) type = t;
                partition = PartitionHorizontalA + type;
                bool after = (type & 1) != 0, big = block == (after ? 0 : 2);   // the large one comes first or last
                leaf = after & block > 0 ? block + 1 : block;
                if (type > 1) leaf = Turned(leaf);
                w4 = big & type < 2 ? 4 : 2;
                h4 = big & type > 1 ? 4 : 2;
            }
            int bw4 = !several ? w4 : kind == 1 | (strip & !upright) ? w4 : 1, bh4 = !several ? h4 : upright ? h4 : 1;
            int r = miRow + (leaf >> 1) * 2, c = miCol + (leaf & 1) * 2;
            // (4:2:2 has no chroma transforms for blocks higher than wide)
            bool shaped = !(upright & p.HalfChroma != 0);
            bool run = decide ? choose : joined ? xfInt[stateAt + JoinedState] != 0 : large ? whole : half ? choose & halves & shaped : strip ? choose & strips & shaped : three ? choose & threes & (!second | leafCost < wholeCost)
                : (!whole | choose) & (kind == 0 | (kind == 3 ? (args.Modes & WithIntra4x4) != 0 : strips & shaped));
            if (run) run = (r < p.FrameMiRows) & (c < p.FrameMiCols) && mi[(r * p.FrameMiCols + c) * Av1Mi.Stride + Av1Mi.RefFrame] == 0;
            if (run)
            {
                int bsize = joined ? Block32x32 : BlockOf(bw4, bh4);
                if (several | three | (choose & ((half & !second) | step == FirstQuarter)))
                {
                    // the best so far, to come back to; then the cells are those of its parts
                    if (kind > 0 ? !kept : three ? !second & splitCost < wholeCost : better) CopyBlock(frame, coefs, slotBase, xfInt, kind > 0 ? leafAt : positionAt, mi, r, c, kind > 0 ? 2 : 4, p, keep: true);
                    if (kind > 0) kept = true;
                    else if (!three) better = false;
                    else if (!second)
                    {
                        if (splitCost < wholeCost) wholeCost = splitCost;
                        splitCost = long.MaxValue;
                    }
                    SplitCells(mi, r, c, three | several ? w4 : 4, three | several ? h4 : 4, bsize, bw4, bh4, partition, p);
                }
                bool restore;
                if (decide) restore = wholeCost <= splitCost;
                else
                {
                    long cost = 0;
                    int blocks = w4 * h4 / (bw4 * bh4), block = 0, plane = 0;
                    // a block's luma in one transform, for which every mode is tried with one or two types; then, WithDepths, with the same mode in transforms of half and of a quarter of its size,
                    // each of a type of its own and predicted from those before it; then all of this with the modes that came next
                    bool sizes = bsize != Block4x4 & (args.Modes & WithDepths) != 0;
                    int depth = 0, unit = 0, round = 0, chosenDepth = 0, chosenRound = 0, deepest = !sizes ? 0 : joined ? 1 : (bw4 > bh4 ? bw4 : bh4) >> 1;
                    long lumaCost = 0, partsCost = 0;
                    if (joined)
                    {
                        // the block in one transform is priced already: these have to cost less
                        CopyJoined(frame, coefs, xfInt, positionAt, mi, r, c, args.CoefStride, -1, p, keep: true);
                        lumaCost = Long(xfInt, stateAt + JoinedState + 1);
                        partsCost = Long(xfInt, runnersAt + 3) + ((long)args.Lambda * DepthPrice(tab, args.PricesAt, mi, tile, r, c, bsize, bw4, bh4, 1) >> 9);
                        depth = 1;
                    }
                    while (block < blocks)
                    {
                        // of blocks that share their chroma the last one has it, after its luma; it starts with the first
                        int br = r + block / (w4 / bw4) * bh4, bc = c + block % (w4 / bw4) * bw4, partW = bw4 * 4, partH = bh4 * 4;
                        int blockAt = joined ? args.LevelsAt + Av1LargeTransformKernels.Block32At(p, r, c) : BlockCoefs(p, slotBase, bw4, bh4, br, bc, plane, partition), slot = slotBase;
                        PartOf(ref partW, ref partH, depth);
                        int across = bw4 * 4 / partW, unitRow = unit / across * (partH >> 2), unitCol = unit % across * (partW >> 2), at = blockAt + unit * partW * partH;
                        bool first = depth == 0 & round == 0, tries = plane == 0 & (sizes | runners > 0);
                        br += unitRow;
                        bc += unitCol;
                        if (joined) SlotOf(p, br, bc, args.CoefStride, out _, out slot);
                        int blockW = PlaneSize(bw4, SsX(p, plane)), blockH = PlaneSize(bh4, SsY(p, plane)), w = depth > 0 ? partW : blockW, h = depth > 0 ? partH : blockH;
                        int cell = (br * p.FrameMiCols + bc) * Av1Mi.Stride, given = first ? 0 : xfInt[runnersAt + round * RunnerInts];
                        bool next = false;   // the plane is done
                        var quantizer = OfPlane(args, plane);
                        long took = Weighed(IntraPlane(src, frame, quantizer.QDc, quantizer.QAc, quantizer.Lambda, br, bc, plane, w, h, bsize, tile, xfInt, sAt, tab, mi, args.Modes, p, ints, shorts,
                            args.DeadZone, args.PricesAt, tileCoefs, lv, given, depth > 0, unitRow, unitCol, blockW, blockH, runnersAt, runners, out int once), WeightOf(p, plane));
                        // the transform type: luma's is IntraPlane's choice, which the block codes; chroma's what the decoder derives from the uv mode
                        int type = plane == 0 ? mi[cell + Av1Mi.TxType] : tab[Av1Tables.UvModeToTxType + mi[cell + Av1Mi.UvMode]];
                        int sampleAt = TypedTransform(src, frame, ints, shorts, br, bc, plane, w, h, type, tile, tab, out int stride, out int matrixAt);
                        if ((args.Modes & WithTrim) != 0)
                        {
                            LevelContexts(tileCoefs, tile, plane, br, bc, w, h, depth > 0, out int skipContext, out int signContext);
                            Av1LevelChoice.Choose(tab, tab.SubView(args.PricesAt, Av1LargeTransformKernels.PricesLength), ints, 0, true, w, h, plane, type, once, skipContext, signContext,
                                quantizer.QDc, quantizer.QAc, quantizer.Lambda, args.DeadZone, lv);
                            Av1LevelChoice.Keep(ints, 0, true, w, h, quantizer.QDc, quantizer.QAc, args.DeadZone, lv);
                        }
                        else Av1ForwardQuantizerGpu.QuantizeBlockDeadZone(ints, 0, w * h, quantizer.QDc, quantizer.QAc, args.DeadZone);
                        TypedReconstruct(frame, coefs, at, Av1FrameSequentialEncodeKernel.ContextAt(p, slot, plane, br, bc), sampleAt, stride, matrixAt, quantizer.QDc, quantizer.QAc, ints,
                            w, h, type, tile, xfInt, sAt, tab);
                        Av1FrameSequentialEncodeKernel.SpreadContext(p, coefs, slot, plane, br, bc, (w << SsX(p, plane)) >> 2, (h << SsY(p, plane)) >> 2);
                        if (!tries)
                        {
                            cost += took;
                            next = true;
                        }
                        else
                        {
                            if (first)
                            {
                                partsCost = !sizes ? 0 : (long)args.Lambda * DepthPrice(tab, args.PricesAt, mi, tile, br, bc, bsize, bw4, bh4, 0) >> 9;
                                lumaCost = long.MaxValue;
                                chosenDepth = chosenRound = 0;
                            }
                            partsCost += took;
                            unit++;
                            bool over = partsCost >= lumaCost, all = depth == 0 | unit * partW * partH == bw4 * bh4 * 16;
                            if (all & !over)
                            {
                                lumaCost = partsCost;
                                chosenDepth = depth;
                                chosenRound = round;
                            }
                            if (all | over)
                            {
                                bool plain = first && (mi[cell + Av1Mi.PaletteSize] & 255) != 0, deeper = depth < deepest;
                                bool again = !deeper & round < runners && xfInt[runnersAt + (round + 1) * RunnerInts] != 0;
                                int copy;   // the best luma so far: 1 to keep it, 2 to bring it back
                                unit = 0;
                                if ((deeper | again) & !plain)
                                {
                                    copy = over ? 0 : 1;
                                    depth = deeper ? depth + 1 : joined ? 1 : 0;
                                    round += again ? 1 : 0;
                                    partsCost = Weighed(Long(xfInt, runnersAt + round * RunnerInts + 3), WeightOf(p, 0));
                                    if (sizes) partsCost += (long)args.Lambda * DepthPrice(tab, args.PricesAt, mi, tile, br - unitRow, bc - unitCol, bsize, bw4, bh4, depth) >> 9;
                                }
                                else
                                {
                                    copy = !over ? joined ? 1 : 0 : joined ? 0 : 2;
                                    cost += lumaCost;
                                    next = true;
                                    if (chosenRound > 0 & !joined) SetMode(mi, br - unitRow, bc - unitCol, bw4, bh4, xfInt[runnersAt + chosenRound * RunnerInts], p);
                                    if (chosenDepth > 0 & !joined)
                                    {
                                        int chosenW = bw4 * 4, chosenH = bh4 * 4;
                                        PartOf(ref chosenW, ref chosenH, chosenDepth);
                                        SetTransforms(mi, br - unitRow, bc - unitCol, bw4, bh4, Av1LargeTransformKernels.TxOf(chosenW, chosenH), p);
                                    }
                                    depth = round = 0;
                                }
                                if (copy != 0 & !joined) CopyLuma(frame, coefs, slotBase, blockAt, xfInt, lumaAt, mi, br - unitRow, bc - unitCol, bw4, bh4, p, copy == 1);
                                if (copy != 0 & joined) CopyJoined(frame, coefs, xfInt, positionAt + JoinedInts, mi, r, c, args.CoefStride, blockAt, p, keep: true);
                            }
                        }
                        if (next)
                        {
                            bool all = plane == planes - 1 | joined || !HasChroma(p, bsize, br - unitRow, bc - unitCol);
                            plane = all ? 0 : plane + 1;
                            block += all ? 1 : 0;
                        }
                    }
                    int side = 0;
                    if (joined)
                    {
                        // the best of them stays in the scratch; the quarters are back
                        CopyJoined(frame, coefs, xfInt, positionAt, mi, r, c, args.CoefStride, -1, p, keep: false);
                        xfInt[stateAt + JoinedState] = chosenDepth == 0 ? 0 : xfInt[runnersAt + chosenRound * RunnerInts];
                        SetLong(xfInt, stateAt + JoinedState + 1, lumaCost);
                    }
                    else if (halves | strips | (args.Modes & WithIntra4x4) != 0 | args.Quarter != 0)
                    {
                        SkipFlags(mi, coefs, slotBase, r, c, w4, h4, bsize, bw4, bh4, p);
                        if (halves | strips | !large | args.Quarter != 0)
                            side = BlocksPrice(tab, args.PricesAt, mi, tile, r, c, quarter ? 0 : 1, second ? -1 : kind == 3 ? Av1FrameSequentialEncodeKernel.PartitionSplit : three ? partition : !(half | several) ? PartitionNone
                                : strip ? upright ? PartitionVertical4 : PartitionHorizontal4 : upright ? PartitionVertical : PartitionHorizontal, w4, h4, bw4, bh4, (args.Modes & KeyFrame) != 0);
                    }
                    restore = false;
                    if (threes & (half | (quarter & kind == 0)))
                        for (int t = 0; t < 4; t++)
                            if (half ? t == (upright ? 2 : 0) + (second ? 0 : 1) : t == leaf >> 1 | t == 2 + (leaf & 1)) SetLong(xfInt, threesAt + 2 * t, Long(xfInt, threesAt + 2 * t) + cost);
                    if (large)
                    {
                        wholeCost = cost;
                        leafSide = wholeSide = side;
                    }
                    else if (half | strip | three)
                    {
                        // several blocks against one: what they cost, without what one says of itself
                        cost += (long)args.Lambda * (second ? side : side - wholeSide) >> 9;
                        leafCost = second ? leafCost + cost : cost;
                        bool less = leafCost < wholeCost;
                        if (three) { if (step == FirstThree + 2 & less) splitCost = leafCost; }
                        else
                        {
                            better = (second | strip) & less;
                            if (better) wholeCost = leafCost;
                        }
                    }
                    else if (kind == 0)
                    {
                        kept = false;
                        leafCost = cost;
                        leafSide = side;
                        splitCost += cost;
                    }
                    else
                    {
                        long more = cost - leafCost + ((long)args.Lambda * (side - leafSide) >> 9);
                        restore = more >= 0;
                        if (!restore)
                        {
                            splitCost += more;
                            leafCost = cost;
                            leafSide = side;
                            kept = false;
                        }
                    }
                }
                if (restore) CopyBlock(frame, coefs, slotBase, xfInt, kind > 0 ? leafAt : positionAt, mi, r, c, kind > 0 ? 2 : 4, p, keep: false);
            }
        }
        if (args.LastStep < IntraSteps)
        {
            xfInt[stateAt] = (whole ? 1 : 0) | (choose ? 2 : 0) | (better ? 4 : 0) | (kept ? 8 : 0);
            xfInt[stateAt + 1] = leafSide;
            SetLong(xfInt, stateAt + 2, wholeCost);
            SetLong(xfInt, stateAt + 4, splitCost);
            SetLong(xfInt, stateAt + 6, leafCost);
            xfInt[stateAt + 8] = wholeSide;
        }
        else if (args.Quarter != 0 & args.FirstStep < IntraSteps)
            SetLong(xfInt, args.CostsAt + (i * 4 + args.Quarter - 1) * 2, (choose & splitCost < wholeCost ? splitCost : wholeCost) + ((long)args.Lambda * wholeSide >> 9));
    }

    /// <summary>
    /// Steps of a position in <see cref="IntraResidualKernel"/>: as one block, the halves of 16x8 and those of 8x16, from <see cref="FirstStrips"/> on four of 16x4 and of 4x16, from
    /// <see cref="FirstQuarter"/> on each of its four 8x8 blocks as one, as two of 8x4 and of 4x8 and as four, from <see cref="FirstThree"/> on the three blocks of
    /// one partition into 16x8 or 8x16 and two of 8x8, and the choice.
    /// </summary>
    public const int IntraSteps = 27, FirstStrips = 5, FirstQuarter = 7, FirstThree = 23;

    /// <summary>
    /// In a thread's scratch, for step <see cref="IntraSteps"/>: after what the steps hand on whether there is a block (afterwards its mode where four transforms cost less than one, else 0), then
    /// what its luma may cost, and costs; and where its samples, contexts, transform types and levels are (<see cref="CopyJoined"/>). Its modes are the runners (<see cref="Line"/>).
    /// </summary>
    private const int JoinedState = 9, JoinedInts = 1024 + 64 + 64;
    internal const int JoinedAt = IntraScratchInts - ThreesInts - 3, JoinedLumaAt = Av1IntraPred.ScratchInts + JoinedInts;

    /// <summary>
    /// The reconstructed luma of an area of 32x32, its cells' contexts (after 1024 samples) and transform types (after 64 of those), and from <paramref name="levelsAt"/> (0 or more) its levels, to a
    /// thread's scratch at <paramref name="at"/>, or back.
    /// </summary>
    private static void CopyJoined(ArrayView<int> frame, ArrayView<int> coefs, ArrayView<int> scratch, int at, ArrayView<int> mi, int miRow, int miCol, int coefStride, int levelsAt,
        Av1FrameSeqEncodeParams p, bool keep)
    {
        int origin = PlaneAt(p, 0, miRow, miCol, out int stride);
        for (int k = 0; k < 1024; k++)
        {
            int pixel = origin + (k >> 5) * stride + (k & 31);
            if (keep) scratch[at + k] = frame[pixel];
            else frame[pixel] = scratch[at + k];
            if (levelsAt >= 0) scratch[at + JoinedInts + k] = coefs[levelsAt + k];
        }
        for (int k = 0; k < 64; k++)
        {
            int row = miRow + (k >> 3), col = miCol + (k & 7), type = (row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.TxType;
            SlotOf(p, row, col, coefStride, out _, out int slotBase);
            int context = Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, 0, row, col);
            if (keep)
            {
                scratch[at + 1024 + k] = coefs[context];
                scratch[at + 1088 + k] = mi[type];
            }
            else
            {
                coefs[context] = scratch[at + 1024 + k];
                mi[type] = scratch[at + 1088 + k];
            }
        }
    }

    /// <summary>Ints of each mode in a thread's line (<see cref="Line"/>), and where the line is in its scratch.</summary>
    internal const int RunnerInts = 5, RunnersAt = Av1IntraPred.ScratchInts + (PositionInts + LeafInts + LumaInts > 2 * JoinedInts + 1024 ? PositionInts + LeafInts + LumaInts : 2 * JoinedInts + 1024);
    private const int RunnersInts = (MostRunners + 1) * RunnerInts;

    /// <summary>
    /// A block's luma modes in the order of what they cost with one transform, the best and up to <paramref name="runners"/> after it, at <paramref name="at"/> of <paramref name="scratch"/>: each
    /// mode + 1 | (angle delta + 3) &lt;&lt; 8 | filter &lt;&lt; 16 (0: none), its cost, and what of that is the mode's. This puts one more in its place, or with <paramref name="word"/> 0 empties the line.
    /// </summary>
    internal static void Line(ArrayView<int> scratch, int at, int runners, int word, long cost, long modeCost)
    {
        int place = runners + 1;
        for (int k = runners; k >= 0; k--)
        {
            int here = at + k * RunnerInts;
            if (word == 0)
            {
                scratch[here] = 0;
                SetLong(scratch, here + 1, long.MaxValue);
            }
            else if (cost < Long(scratch, here + 1))
            {
                place = k;
                if (k < runners)
                    for (int e = 0; e < RunnerInts; e++) scratch[here + RunnerInts + e] = scratch[here + e];
            }
        }
        if (place <= runners)
        {
            int here = at + place * RunnerInts;
            scratch[here] = word;
            SetLong(scratch, here + 1, cost);
            SetLong(scratch, here + 3, modeCost);
        }
    }

    internal static long Long(ArrayView<int> a, int at) => ((long)a[at + 1] << 32) | (uint)a[at];

    internal static void SetLong(ArrayView<int> a, int at, long value)
    {
        a[at] = (int)value;
        a[at + 1] = (int)(value >> 32);
    }

    /// <summary>
    /// The skip flags of the cells of an area of <paramref name="w4"/> x <paramref name="h4"/> units, in blocks of <paramref name="bw4"/> x <paramref name="bh4"/> (<paramref name="bsize"/>), as
    /// <see cref="SkipKernel"/> sets them later, for the prices of the blocks after it.
    /// </summary>
    private static void SkipFlags(ArrayView<int> mi, ArrayView<int> coefs, int slotBase, int miRow, int miCol, int w4, int h4, int bsize, int bw4, int bh4, Av1FrameSeqEncodeParams p)
    {
        int coded = 0;   // one bit a cell (a block of several transforms has levels in some of its cells)
        for (int k = 0; k < w4 * h4; k++)
            if (Coded(p, coefs, slotBase, miRow + k / w4, miCol + k % w4, bsize)) coded |= 1 << k;
        for (int k = 0; k < w4 * h4; k++)
        {
            int row = k / w4, col = k % w4, any = 0;
            for (int n = 0; n < bw4 * bh4; n++) any |= coded >> (((row & -bh4) + n / bw4) * w4 + (col & -bw4) + n % bw4) & 1;
            mi[((miRow + row) * p.FrameMiCols + miCol + col) * Av1Mi.Stride + Av1Mi.Skip] = 1 - any;
        }
    }

    /// <summary>What an intra block that starts at (<paramref name="miRow"/>, <paramref name="miCol"/>) says of its luma transforms' size costs, 512 a bit: <paramref name="depth"/> times half its own.</summary>
    internal static int DepthPrice(ArrayView<int> tab, int pricesAt, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int bsize, int w4, int h4, int depth)
        => Av1SymbolPrice.Of(tab.SubView(pricesAt, Av1LargeTransformKernels.PricesLength), Av1TransformSplitKernels.DepthEntry(tab, mi, tile, miRow, miCol, bsize, w4, h4, depth));

    /// <summary>A block's luma mode, as the line has it (<see cref="Line"/>), to its cells; chroma has none yet.</summary>
    private static void SetMode(ArrayView<int> mi, int miRow, int miCol, int w4, int h4, int word, Av1FrameSeqEncodeParams p)
    {
        for (int k = 0; k < w4 * h4; k++)
        {
            int m = ((miRow + k / w4) * p.FrameMiCols + miCol + k % w4) * Av1Mi.Stride;
            mi[m + Av1Mi.YMode] = (word & 255) - 1;
            mi[m + Av1Mi.AngleDelta] = (word >> 8 & 15) | 3 << 4;
            mi[m + Av1Mi.FilterIntra] = word >> 16;
        }
    }

    /// <summary>The size of a block's luma transforms to its cells.</summary>
    private static void SetTransforms(ArrayView<int> mi, int miRow, int miCol, int w4, int h4, int tx, Av1FrameSeqEncodeParams p)
    {
        for (int k = 0; k < w4 * h4; k++)
        {
            int m = ((miRow + k / w4) * p.FrameMiCols + miCol + k % w4) * Av1Mi.Stride;
            mi[m + Av1Mi.TxSize] = tx;
            mi[m + Av1Mi.InterTxSize] = tx;
        }
    }

    /// <summary>Ints <see cref="CopyLuma"/> keeps at most: the levels, the contexts, the pixels and the transform types of a 16x16 block.</summary>
    private const int LumaInts = 256 + 16 + 256 + 16;

    /// <summary>Copies the coded luma of a block to the thread's scratch at <paramref name="at"/> (<paramref name="keep"/>), or back. <paramref name="levelsAt"/>: where its levels start.</summary>
    private static void CopyLuma(ArrayView<int> frame, ArrayView<int> coefs, int slotBase, int levelsAt, ArrayView<int> scratch, int at, ArrayView<int> mi,
        int miRow, int miCol, int w4, int h4, Av1FrameSeqEncodeParams p, bool keep)
    {
        int units = w4 * h4, origin = PlaneAt(p, 0, miRow, miCol, out int stride), w = w4 * 4;
        for (int k = 0; k < units * 16; k++)
        {
            int pixel = origin + k / w * stride + k % w;
            if (keep) { scratch[at + k] = coefs[levelsAt + k]; scratch[at + 256 + k] = frame[pixel]; }
            else { coefs[levelsAt + k] = scratch[at + k]; frame[pixel] = scratch[at + 256 + k]; }
        }
        for (int k = 0; k < units; k++)
        {
            int row = miRow + k / w4, col = miCol + k % w4, context = Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, 0, row, col), type = (row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.TxType;
            if (keep) { scratch[at + 512 + k] = coefs[context]; scratch[at + 528 + k] = mi[type]; }
            else { coefs[context] = scratch[at + 512 + k]; mi[type] = scratch[at + 528 + k]; }
        }
    }

    /// <summary>
    /// Whether the block at a mode info cell has a coefficient there, from its entropy contexts. Of those below 8x8 (<paramref name="bsize"/>) not all have chroma (<see cref="HasChroma"/>).
    /// </summary>
    internal static bool Coded(Av1FrameSeqEncodeParams p, ArrayView<int> coefs, int slotBase, int row, int col, int bsize)
    {
        int any = 0, planes = HasChroma(p, bsize, row, col) ? 3 : 1;
        for (int plane = 0; plane < planes; plane++) any |= coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, row, col)];
        return any != 0;
    }

    /// <summary>
    /// What the partition of a position of 8 &lt;&lt; <paramref name="log2"/> pixels (<paramref name="partition"/>, below 0: said already), and the skip flags and, in an inter frame, reference
    /// flags of its intra blocks there cost, 512 a bit: of those of <paramref name="bw4"/> x <paramref name="bh4"/> units in an area of <paramref name="w4"/> x <paramref name="h4"/>.
    /// </summary>
    private static int BlocksPrice(ArrayView<int> tab, int pricesAt, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int log2, int partition, int w4, int h4, int bw4, int bh4,
        bool keyFrame)
    {
        var prices = tab.SubView(pricesAt, Av1LargeTransformKernels.PricesLength);
        int price = 0;
        if (partition >= 0)
        {
            int ctx = PartitionContext(tab, Av1Tables.PartitionContextLookup, mi, tile, miRow, miCol, log2);
            price = Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(partition, Av1ContextLayout.PartitionCdf + ctx * 11, log2 == 0 ? 4 : 10));
        }
        for (int k = 0; k < w4 * h4 / (bw4 * bh4); k++)
        {
            int row = miRow + k / (w4 / bw4) * bh4, col = miCol + k % (w4 / bw4) * bw4, cell = (row * tile.FrameMiCols + col) * Av1Mi.Stride;
            int above = row > tile.TileMiRowStart ? cell - tile.FrameMiCols * Av1Mi.Stride : -1, left = col > tile.TileMiColStart ? cell - Av1Mi.Stride : -1;
            int skips = (above >= 0 ? mi[above + Av1Mi.Skip] : 0) + (left >= 0 ? mi[left + Av1Mi.Skip] : 0);
            price += Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(mi[cell + Av1Mi.Skip], Av1ContextLayout.SkipTxfmCdfs + skips * 3, 2));
            if (!keyFrame) price += Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(0, Av1ContextLayout.IntraInterCdf + Av1ParseKernels.IntraInterCtx(mi, above, left) * 3, 2));
        }
        return price;
    }

    /// <summary>Ints <see cref="CopyBlock"/> keeps of a 16x16 and of an 8x8 position at most (full chroma): coefficients, contexts, pixels and mode info.</summary>
    private const int PositionInts = 3 * (256 + 16 + 256) + 16 * Av1Mi.Stride, LeafInts = 3 * (64 + 4 + 64) + 4 * Av1Mi.Stride;

    /// <summary>Ints of an intra thread's scratch: the decoder's predictor's, a 16x16 and an 8x8 block to come back to, and what its steps hand on.</summary>
    public const int IntraScratchInts = RunnersAt + RunnersInts + JoinedState + 3 + ThreesInts;
    private const int ThreesInts = 8;   // four costs

    /// <summary>
    /// Copies a coded position of <paramref name="size4"/> 4x4 units a side (4 or 2), one block or several, to the thread's scratch at <paramref name="at"/> (<paramref name="keep"/>), or
    /// back: its coefficients and contexts, its reconstruction in the three planes, and its mode info.
    /// </summary>
    private static void CopyBlock(ArrayView<int> frame, ArrayView<int> coefs, int slotBase, ArrayView<int> scratch, int at, ArrayView<int> mi,
        int miRow, int miCol, int size4, Av1FrameSeqEncodeParams p, bool keep)
    {
        int first = slotBase + (size4 == 4 ? 0 : (((miRow >> 1) & 1) * 2 + ((miCol >> 1) & 1)) * Av1FrameSequentialEncodeKernel.LeafIntsOf(p)), count = size4 * size4 * (Av1FrameSequentialEncodeKernel.LeafIntsOf(p) >> 2);
        for (int k = 0; k < count; k++)
        {
            if (keep) scratch[at + k] = coefs[first + k];
            else coefs[first + k] = scratch[at + k];
        }
        at += count;
        for (int plane = 0; plane < 3; plane++)
        {
            int ssx = SsX(p, plane), ssy = SsY(p, plane), unitsW = size4 >> ssx, units = unitsW * (size4 >> ssy), w = unitsW * 4, stride = p.ReconWidth >> ssx;
            for (int k = 0; k < units; k++)
            {
                int context = Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, miRow + (k / unitsW << ssy), miCol + (k % unitsW << ssx));
                if (keep) scratch[at + k] = coefs[context];
                else coefs[context] = scratch[at + k];
            }
            at += units;
            int origin = PlaneAt(p, plane, miRow, miCol, out _);
            for (int k = 0; k < units * 16; k++)
            {
                int pixel = origin + k / w * stride + k % w;
                if (keep) scratch[at + k] = frame[pixel];
                else frame[pixel] = scratch[at + k];
            }
            at += units * 16;
        }
        for (int k = 0; k < size4 * size4; k++)
            for (int field = 0; field < Av1Mi.Stride; field++)
            {
                int m = ((miRow + k / size4) * p.FrameMiCols + miCol + k % size4) * Av1Mi.Stride + field;
                if (keep) scratch[at + k * Av1Mi.Stride + field] = mi[m];
                else mi[m] = scratch[at + k * Av1Mi.Stride + field];
            }
    }

    /// <summary>
    /// The mode info of the cells of an area of <paramref name="across"/> x <paramref name="down"/> 4x4 units, as those of blocks of <paramref name="w4"/> x <paramref name="h4"/>
    /// (<paramref name="bsize"/>; the sizes: the modes are the blocks' own to choose). <paramref name="partition"/>: of a position in three blocks.
    /// </summary>
    private static void SplitCells(ArrayView<int> mi, int miRow, int miCol, int across, int down, int bsize, int w4, int h4, int partition, Av1FrameSeqEncodeParams p)
    {
        int size = bsize + 1, tx = Av1LargeTransformKernels.TxOf(w4 * 4, h4 * 4);
        for (int cell = 0; cell < across * down; cell++)
        {
            int row = miRow + cell / across, col = miCol + cell % across, m = (row * p.FrameMiCols + col) * Av1Mi.Stride;
            mi[m + Av1Mi.Partition] = partition;
            mi[m + Av1Mi.BSize] = size;
            mi[m + Av1Mi.TxSize] = tx;
            mi[m + Av1Mi.InterTxSize] = tx;
            mi[m + Av1Mi.Origin] = ((row & ~(h4 - 1)) << 16) | (col & ~(w4 - 1));
        }
    }

    /// <summary>
    /// The width of a plane's transform in a 16x16 position: a 16x16 block (<paramref name="whole"/>) has Y TX_16X16, U / V TX_8X8; an 8x8 block Y TX_8X8, U / V TX_4X4; full chroma has
    /// luma's; that of 4:2:2 is half as wide and as high: TX_8X16, TX_4X8.
    /// </summary>
    internal static int PlaneWidth(Av1FrameSeqEncodeParams p, bool whole, int plane) => (whole ? 16 : 8) >> SsX(p, plane);

    /// <summary>The height of a plane's transform (<see cref="PlaneWidth"/>).</summary>
    internal static int PlaneHeight(Av1FrameSeqEncodeParams p, bool whole, int plane) => (whole ? 16 : 8) >> SsY(p, plane);

    /// <summary>Where the coefficients of a plane of the position's block <paramref name="k"/> start.</summary>
    internal static int PlaneCoefs(Av1FrameSeqEncodeParams p, int slotBase, bool whole, int k, int plane) => PlaneCoefs(p, slotBase, whole ? 4 : 2, whole ? 4 : 2, k, plane);

    /// <summary>The same for a block of <paramref name="w4"/> x <paramref name="h4"/> 4x4 units that starts in the position's 8x8 unit <paramref name="k"/>: two of 16x8 or 8x16 have half of the slot each.</summary>
    internal static int PlaneCoefs(Av1FrameSeqEncodeParams p, int slotBase, int w4, int h4, int k, int plane)
    {
        int luma = w4 * h4 * 16;
        return slotBase + (h4 > w4 ? 2 * k : k) * Av1FrameSequentialEncodeKernel.LeafIntsOf(p) + (plane == 0 ? 0 : luma + (plane - 1) * (luma >> (SsX(p, plane) + SsY(p, plane))));
    }

    /// <summary>
    /// The same for a block of any size up to 16x16, at (<paramref name="miRow"/>, <paramref name="miCol"/>). Those below 8x8 share their 8x8 unit's place; the strips of a position have that of one 8x8 unit
    /// each, and two that share their chroma have U where the first one's chroma would be, V where the second one's. The 8x8 blocks beside one of 8x16 (<paramref name="partition"/>) have the half of the
    /// place that it does not.
    /// </summary>
    internal static int BlockCoefs(Av1FrameSeqEncodeParams p, int slotBase, int w4, int h4, int miRow, int miCol, int plane, int partition)
    {
        int ssx = SsX(p, plane), ssy = SsY(p, plane), k = ((miRow >> 1) & 1) * 2 + ((miCol >> 1) & 1);
        if (w4 > 1 & h4 > 1) return PlaneCoefs(p, slotBase, w4, h4, partition >= PartitionVerticalA & w4 == h4 ? Turned(k) : k, plane);
        bool strip = w4 + h4 == 5, shared = strip & (h4 == 1 ? ssy : ssx) != 0;
        if (strip) k = ((h4 == 1 ? miRow : miCol) & 3) - (shared ? 2 - plane : 0);
        int within = strip ? 0 : (((miRow & 1) >> ssy) * (2 >> ssx) + ((miCol & 1) >> ssx) * h4) * 16;
        return slotBase + k * Av1FrameSequentialEncodeKernel.LeafIntsOf(p) + (plane == 0 ? 0 : 64 + (shared ? 0 : (plane - 1) * (64 >> (ssx + ssy)))) + within;
    }

    /// <summary>One of four 8x8 units, in rows, as it is counted in columns: 0, 2, 1, 3.</summary>
    private static int Turned(int k) => (k >> 1) | ((k & 1) << 1);

    /// <summary>A block's width or height in a plane's samples, from its 4x4 units and the plane's subsampling: at least 4, of blocks that share their chroma that of all.</summary>
    internal static int PlaneSize(int units, int ss)
    {
        int size = units * 4 >> ss;
        return size < 4 ? 4 : size;
    }

    /// <summary>
    /// An intra block's prediction of one plane into <paramref name="frame"/>, from the decoder's intra predictor, in the mode (luma:
    /// and transform type) of the least rate-distortion cost (<paramref name="modes"/> 0: DC with DCT_DCT). Luma (plane 0) tries every
    /// mode with its default transform type and, where that is not DCT_DCT, with DCT_DCT (the block codes its luma tx_type); chroma
    /// (plane 1, U and V together) every mode with the type the decoder derives from it. Luma's mode and type go to the block's cells
    /// of <paramref name="mi"/> (YMode, TxType), chroma's mode to UvMode; plane 2 is predicted in the uv mode. <paramref name="p"/>: the
    /// block's tile, <paramref name="frameP"/>: the frame's parameters; <paramref name="ints"/> / <paramref name="shorts"/>: the
    /// thread's transform lane, free until the block's residual. With <see cref="WithCfl"/> chroma also tries UV_CFL_PRED: the DC
    /// prediction plus the block's reconstructed luma (complete: plane 0 is coded before plane 1) times an alpha per plane. With
    /// <see cref="WithFilterIntra"/> luma also tries the five filter intra modes, which the block codes as DC_PRED with a filter (FilterIntra in
    /// <paramref name="mi"/>); their default transform type and its CDF are those of the mode each stands for (Av1Tables.FimodeToIntradir).
    /// With <see cref="WithPalette"/> luma's and chroma's palettes compete too (Av1PaletteKernels, which has worked them out); such a block is DC_PRED.
    /// <paramref name="bsize"/>: the block's size; a 4x4 block has no angle deltas and no palette, and the last of four has the chroma of all.
    /// With <see cref="WithTypes"/> luma's choice, a palette too, then tries every transform type that a block of its size may have.
    /// Returns the choice's cost (plane 1: U and V together, with U's quantizer; plane 2: 0; no choice without modes); <paramref name="once"/>: what its transform type costs where it has levels, 512 a bit.
    /// The luma modes go to the line at <paramref name="runnersAt"/> of the scratch (<see cref="Line"/>). With <paramref name="given"/>, a mode as the line has it, the block has its mode: this is luma's
    /// transform of <paramref name="w"/> x <paramref name="h"/> at <paramref name="unitRow"/> and <paramref name="unitCol"/> 4x4 units in the block of <paramref name="blockW"/> x
    /// <paramref name="blockH"/> (<paramref name="smaller"/>: it is a part of that), which chooses its type alone, and the cost is without the mode's.
    /// </summary>
    /// <remarks>
    /// CFL's alphas: the one of the least squared error in closed form (alpha / 8 is the slope of the residual on the luma), and
    /// the ones next to it, each priced like every other candidate: 3 transforms a plane where all 33 alphas would take 33.
    /// <para>The cost (<see cref="RdCost"/>) is that of the candidate's quantized transform, not of its prediction: the sum of absolute
    /// differences of the prediction chose modes that leave many coefficients near the quantizer step, and key frames came out 22 %
    /// larger at 50 % more error than DC alone (352x288 q100, 2026-12-20 ablation, Diag_Av1InterFrameEncoder_KeyFrameAblation).</para>
    /// </remarks>
    private static long IntraPlane(ArrayView<int> src, ArrayView<int> frame, int qDc, int qAc, int lambdaArg, int miRow, int miCol, int plane, int w, int h, int bsize,
        Av1FrameSeqEncodeParams p, ArrayView<int> scratch, int sAt, ArrayView<int> tab, ArrayView<int> mi, int modes, Av1FrameSeqEncodeParams frameP,
        ArrayView<int> ints, ArrayView<short> shorts, int deadZone, int pricesAt, ArrayView<int> tileCoefs, ArrayView<byte> lv,
        int given, bool smaller, int unitRow, int unitCol, int blockW, int blockH, int runnersAt, int runners, out int once)
    {
        if (plane == 0 & given == 0) Line(scratch, runnersAt, runners, 0, 0, 0);
        once = 0;
        bool isPart = given != 0;
        int txSizeIdx = Av1LargeTransformKernels.TxOf(w, h), typeSize = Av1LargeTransformKernels.TxOf(w < h ? w : h, w < h ? w : h);   // (transform types go by the largest square in the transform)
        int cell = (miRow * frameP.FrameMiCols + miCol) * Av1Mi.Stride;
        // where the plane's samples start: the chroma of four 4x4 blocks, which the last one has, starts with the first
        int ssx = SsX(p, plane), ssy = SsY(p, plane), rowAt = miRow & ~ssy, colAt = miCol & ~ssx;
        bool below8 = bsize < Block8x8;   // no angle deltas, no palette
        int n = w * h;
        long lambda = lambdaArg;
        // every mode the wave order allows, then the best again (one predictor call site, one forward transform call site)
        // candidates: mode k / 7 with angle delta k % 7 - 3 (directional modes only; an angle past 180 degrees, D203 and H_PRED with a positive delta, reads
        // below left: left out where the wave order has not reconstructed that)
        bool noBelowLeft = (modes & WithBelowLeft) == 0 | NeedsLater(tab, txSizeIdx, plane, h, bsize, miRow, miCol, p, frameP, (modes & WithLarge) != 0, mi[cell + Av1Mi.Partition]);
        int tries = plane < 2 & modes != 0 & !isPart ? IntraModes * 7 : 0;
        // chroma from luma: one more candidate after the modes (plane 1, for U and V), and its alphas so far
        bool tryCfl = plane == 1 & (modes & WithCfl) != 0;
        // filter intra: five more candidates after luma's modes
        bool tryFilter = plane == 0 & (modes & WithFilterIntra) != 0 & !isPart;
        int last = tries + (tryCfl ? 1 : tryFilter ? FilterIntraModes : 0);
        int cflU = 0, cflV = 0, lumaAvg = 0;
        long best = long.MaxValue;
        int ang = mi[cell + Av1Mi.AngleDelta];
        int mode = plane == 2 ? mi[cell + Av1Mi.UvMode] : DcPred, txType = 0, delta = plane == 2 ? (ang >> 4) - 3 : 0, filter = -1;
        // the luma both chroma planes predict from (one call site): the block's own, whole inside the frame
        if (tryCfl | (plane == 2 & mode == UvCflPred))
            lumaAvg = Av1IntraPred.CflLuma(frame, scratch, sAt, rowAt * 4 * p.ReconWidth + colAt * 4, p.ReconWidth, w << ssx, h << ssy, w, h, ssx, ssy);
        bool edgeFilter = (modes & WithEdgeFilter) != 0;
        int edgeType = edgeFilter ? EdgeType(mi, rowAt - unitRow, colAt - unitCol, plane, p, frameP.FrameMiCols) : 0;
        if (isPart)
        {
            int filtered = given >> 16;
            mode = (given & 255) - 1;
            delta = (given >> 8 & 15) - 3;
            filter = filtered == 0 ? -1 : filtered >> 1;
            txType = tab[Av1Tables.YModeToTxType + (filter >= 0 ? tab[Av1Tables.FimodeToIntradir + filter] : mode)];
        }
        // the neighbours in the tile, whose modes and palettes decide what the block's cost
        bool priced = (modes & WithPrices) != 0, trim = (modes & WithTrim) != 0;
        int above = miRow > p.TileMiRowStart ? cell - frameP.FrameMiCols * Av1Mi.Stride : -1, left = miCol > p.TileMiColStart ? cell - Av1Mi.Stride : -1;
        // how many colours the block's palette has, 0: none (halves have none: Av1PaletteKernels has worked out those of squares)
        int palette = 0, choice = 0;
        if ((modes & WithPalette) != 0 & !isPart & (bsize == Block8x8 | bsize == Block16x16))
        {
            choice = Av1PaletteKernels.ChoiceOf(mi, frameP, cell);
            palette = plane == 2 ? mi[cell + Av1Mi.PaletteSize] >> 8 : Av1PaletteKernels.SizeOf(mi, choice, plane);
        }
        for (int k = 0; k <= last; k++)
        {
            if (k == last & plane < 2 & palette != 0)
            {
                long cost = Av1PaletteKernels.CostOf(mi, choice, plane, p.BitDepth) + (lambda * ModePrice(tab, pricesAt, mi, cell, above, left, plane, bsize, modes, DcPred, 0, -1, 0, 1) >> 9);
                if (cost < best) { best = cost; mode = DcPred; delta = 0; txType = 0; filter = -1; once = 0; }
                else palette = 0;
            }
            bool retype = k == last & plane == 0 & (isPart | tries > 0 & (modes & WithTypes) != 0);   // the choice's other transform types
            bool cfl = tryCfl & k == tries;   // the CFL candidate
            int fi = k < tries ? -1 : k == last ? filter : tryFilter ? k - tries : -1;   // the filter intra mode, -1: none
            int m = k < tries ? k / 7 : cfl | fi >= 0 ? DcPred : mode, dl = k < tries ? k - k / 7 * 7 - 3 : cfl | fi >= 0 ? 0 : delta;
            bool directional = m >= VPred && m <= D67Pred;
            if (k < tries && (((!directional | below8) && dl != 0) || (noBelowLeft & directional && tab[Av1Tables.ModeToAngleMap + m] + dl * 3 > 180))) continue;
            int planes = k < last && plane == 1 ? 2 : 1;
            // luma: [0] the mode's default type, [1] DCT_DCT (only where the default is another); chroma: [0] the derived type, U + V
            int defType = plane == 0 ? tab[Av1Tables.YModeToTxType + (fi >= 0 ? tab[Av1Tables.FimodeToIntradir + fi] : m)] : 0;
            long cost0 = 0, cost1 = long.MaxValue;
            int once0 = 0, once1 = 0;
            for (int sub = 0; sub < planes; sub++)
            {
                int pl = plane + sub;
                bool luma = pl == 0;
                int x = colAt * 4 >> ssx, y = rowAt * 4 >> ssy, stride = p.ReconWidth >> ssx;
                int at = (luma ? 0 : pl == 1 ? p.ReconUOff : p.ReconVOff) + y * stride + x;
                if (k == last & palette != 0) Av1PaletteKernels.Paint(mi, choice, plane, w, h, bsize, frame, at, stride);
                else PredictIntra(frame, at, stride, tab, scratch, sAt, txSizeIdx, m == UvCflPred ? DcPred : m, directional ? dl * 3 : 0, fi, edgeFilter, edgeType, pl, blockW, blockH, bsize, miRow - unitRow, miCol - unitCol, p, frameP, unitRow, unitCol, mi[cell + Av1Mi.Partition]);
                if (k == last & !retype)
                {
                    // the choice, and CFL's second step over its DC prediction
                    if (m == UvCflPred)
                        Av1IntraPred.CflApply(frame, at, stride, scratch, sAt, lumaAvg, w, h,
                            plane == 1 ? cflU : Av1IntraPred.CflAlpha(mi[cell + Av1Mi.Cfl], 2), p.BitDepth);
                    continue;
                }
                // the residual the block would code (past the picture the difference at its last column / row goes on, as in Residual)
                int srcW = luma ? frameP.Width : frameP.ChromaWidth, srcH = luma ? frameP.Height : frameP.ChromaHeight;
                int srcAt = luma ? frameP.YPlaneOff : pl == 1 ? frameP.UPlaneOff : frameP.VPlaneOff;
                // CFL: the residual's products with the luma, whose quotient is the best alpha: 64 * sum(residual * ac) / sum(ac^2)
                // (ints: the luma's differences to its average are within 1020 on average, so 64 * |num| < 2^30 and den < 2^27 up to 8x8; the
                // sums of 8x16 and 16x16 lose two bits for it. Samples of more bits count without those: the alphas next to this one are tried too)
                int num = 0, den = 0, extra = p.BitDepth - 8, less = n > 64 ? 2 : 0;
                for (int r = 0; r < h; r++)
                {
                    int row = y + r < srcH ? r : srcH - 1 - y, rowNum = 0, rowDen = 0;
                    for (int c = 0; c < w; c++)
                    {
                        int col = x + c < srcW ? c : srcW - 1 - x;
                        int v = row < 0 | col < 0 ? 0 : src[srcAt + (y + row) * srcW + x + col] - frame[at + row * stride + col];
                        shorts[r * w + c] = (short)v;
                        int ac = cfl ? (Av1IntraPred.CflQ3(scratch, sAt, r, c) - lumaAvg) >> extra : 0;
                        rowNum += (v >> extra) * ac;
                        rowDen += ac * ac;
                    }
                    num += rowNum >> less;
                    den += rowDen >> less;
                }
                int alpha = 0;
                if (den != 0)
                {
                    int abs = (64 * (num < 0 ? -num : num) + den / 2) / den;   // rounded to the nearest
                    abs = abs > 16 ? 16 : abs;
                    alpha = num < 0 ? -abs : abs;
                }
                int ty = luma ? defType : tab[Av1Tables.UvModeToTxType + m];
                // the types of the block's set, after the one it has
                int set = retype ? Av1LargeTransformKernels.TypeSet(tab, frameP.AllTypes != 0, false, typeSize) : 0, bestType = txType;
                int trials = retype ? (modes & WithTypes) != 0 ? 1 + tab[Av1Tables.NumExtTxSet + set] : txType != 0 ? 2 : 1 : cfl ? 3 : luma && ty != 0 ? 2 : 1;
                long bestAlpha = long.MaxValue, had = 0;
                int skipContext = 0, signContext = 0;
                if (trim) LevelContexts(tileCoefs, p, pl, miRow, miCol, w, h, smaller, out skipContext, out signContext);
                for (int t = 0; t < trials; t++)
                {
                    int al = alpha - 1 + t;
                    al = al < -16 ? -16 : al > 16 ? 16 : al;
                    if (cfl)
                        for (int r = 0; r < h; r++)
                        {
                            int sy = y + r < srcH ? y + r : srcH - 1;
                            for (int c = 0; c < w; c++)
                            {
                                int sx = x + c < srcW ? x + c : srcW - 1;
                                shorts[r * w + c] = (short)(src[srcAt + sy * srcW + sx]
                                    - Av1IntraPred.CflPixel(frame[at + r * stride + c], Av1IntraPred.CflQ3(scratch, sAt, r, c) - lumaAvg, al, p.BitDepth));
                            }
                        }
                    int tt = retype ? (t == 0 ? txType : (modes & WithTypes) != 0 ? tab[Av1Tables.ExtTxInv + set * 16 + t - 1] : 0) : t == 0 | cfl ? ty : 0;
                    Av1ForwardTypedGpu.Forward2d(shorts, ints, 0, n, 2 * n, w, h, tab[Av1Tables.VtxTab + tt], tab[Av1Tables.HtxTab + tt]);
                    ThroughMatrix(ints, tab, MatrixOf(frameP, tab, pl, w, h, tt), w, h);
                    // luma's transform type is coded where the block has coefficients
                    int typePrice = 0;
                    if (priced & luma)
                        typePrice = Av1SymbolPrice.Of(tab.SubView(pricesAt, Av1LargeTransformKernels.PricesLength),
                            Av1LargeTransformKernels.TypeEntry(tab, frameP.AllTypes != 0, false, typeSize, tt, fi >= 0 ? tab[Av1Tables.FimodeToIntradir + fi] : m));
                    long j = trim ? Av1LevelChoice.Choose(tab, tab.SubView(pricesAt, Av1LargeTransformKernels.PricesLength), ints, 0, true, w, h, pl, tt, typePrice, skipContext, signContext, qDc, qAc, lambda, deadZone, lv)
                        : RdCost(ints, w, h, qDc, qAc, lambda, deadZone, priced, typePrice, !luma);
                    if (retype)
                    {
                        if (!priced & t > 0) j += 2 * lambda;   // about what another type than the usual one takes to say
                        if (t == 0) had = j;
                        if (j < bestAlpha) { bestAlpha = j; bestType = tt; once = typePrice; }
                    }
                    else if (cfl)
                    {
                        // an alpha's index: 1 to 9 bits, about one more for each step (default_cfl_alpha_cdf)
                        int mag = al < 0 ? -al : al;
                        j += lambda * (mag > 9 ? 9 : mag);
                        if (j < bestAlpha)
                        {
                            bestAlpha = j;
                            if (sub == 0) cflU = al; else cflV = al;
                        }
                    }
                    else if (t == 0) { cost0 += j; once0 = typePrice; }
                    else { cost1 = j; once1 = typePrice; }
                }
                if (retype)
                {
                    txType = bestType;
                    best = isPart ? bestAlpha : best + bestAlpha - had;
                }
                else if (cfl) cost0 += bestAlpha;
            }
            if (k == last) continue;
            // a mode other than DC: about 2 bits more to code; an angle delta other than 0 about 1 more; CFL's joint sign about 2 more
            long modeRate = (m == DcPred & !cfl ? 0 : 2 * lambda) + (dl != 0 ? lambda : 0) + (cfl ? 2 * lambda : 0);
            // where filter intra is enabled a DC_PRED block says whether it filters: no costs 1.4 bits (16x16) or 2 (8x8), yes with its mode
            // about 2 for FILTER_DC and FILTER_D157 and 4 for the others (default_filter_intra_cdfs, default_filter_intra_mode_cdf)
            if (tryFilter & m == DcPred) modeRate += lambda * (fi < 0 ? (w == 16 ? 1 : 2) : fi == 0 | fi == 3 ? 2 : 4);
            // both alphas 0 is DC_PRED, and has no joint sign
            if (cfl & cflU == 0 & cflV == 0) continue;
            if (priced)
                modeRate = lambda * ModePrice(tab, pricesAt, mi, cell, above, left, plane, bsize, modes, cfl ? UvCflPred : m, dl, fi,
                    (cflU == 0 ? 0 : cflU < 0 ? 3 : 6) + (cflV == 0 ? 0 : cflV < 0 ? 1 : 2) - 1, 0) >> 9;
            if (plane == 0) Line(scratch, runnersAt, runners, (m + 1) | (dl + 3) << 8 | (fi < 0 ? 0 : 1 | fi << 1) << 16, (cost0 < cost1 ? cost0 : cost1) + modeRate, modeRate);
            if (cost0 + modeRate < best) { best = cost0 + modeRate; mode = cfl ? UvCflPred : m; delta = dl; txType = defType; filter = fi; once = once0; }
            if (cost1 != long.MaxValue && cost1 + modeRate < best) { best = cost1 + modeRate; mode = m; delta = dl; txType = 0; filter = fi; once = once1; }
        }
        if (plane == 2) return 0;
        // as the decoder keeps them (read_cfl_alphas): idx U << 4 | idx V, the joint sign << 8; signs 0 zero, 1 negative, 2 positive
        int signU = cflU == 0 ? 0 : cflU < 0 ? 1 : 2, signV = cflV == 0 ? 0 : cflV < 0 ? 1 : 2;
        int idxU = cflU == 0 ? 0 : (cflU < 0 ? -cflU : cflU) - 1, idxV = cflV == 0 ? 0 : (cflV < 0 ? -cflV : cflV) - 1;
        int cflInfo = mode == UvCflPred ? idxU << 4 | idxV | (signU * 3 + signV - 1) << 8 : 0;
        int cellsW = (w << ssx) >> 2, cellsH = (h << ssy) >> 2;
        for (int r = 0; r < cellsH; r++)
            for (int c = 0; c < cellsW; c++)
                if ((rowAt + r < frameP.FrameMiRows) & (colAt + c < frameP.FrameMiCols))
                {
                    int at = ((rowAt + r) * frameP.FrameMiCols + colAt + c) * Av1Mi.Stride;
                    // AngleDelta as the decoder keeps it: y + 3 | (uv + 3) << 4 (luma first: chroma's 0 until plane 1 sets it)
                    if (isPart) mi[at + Av1Mi.TxType] = txType;
                    else if (plane == 0)
                    {
                        mi[at + Av1Mi.YMode] = mode; mi[at + Av1Mi.TxType] = txType; mi[at + Av1Mi.AngleDelta] = (delta + 3) | 3 << 4;
                        mi[at + Av1Mi.FilterIntra] = filter < 0 ? 0 : 1 | filter << 1;   // as the decoder keeps it
                        mi[at + Av1Mi.PaletteSize] = palette;                            // luma's | chroma's << 8
                    }
                    else { mi[at + Av1Mi.PaletteSize] = (mi[at + Av1Mi.PaletteSize] & 255) | palette << 8; mi[at + Av1Mi.UvMode] = mode; mi[at + Av1Mi.Cfl] = cflInfo; mi[at + Av1Mi.AngleDelta] = (mi[at + Av1Mi.AngleDelta] & 15) | (delta + 3) << 4; }
                }
        return best == long.MaxValue ? 0 : best;
    }

    /// <summary>
    /// What luma's (<paramref name="plane"/> 0) or chroma's mode costs, 512 a bit, with the probabilities the frame starts from: the mode, its angle, for luma
    /// whether and how it filters (<paramref name="filter"/>, -1: not), for chroma from luma the joint sign (<paramref name="joint"/>; the alphas are counted with
    /// their residuals), and for DC whether it has a palette (<paramref name="palette"/> 1). As <see cref="SymbolizeInterBlock"/> codes them.
    /// </summary>
    internal static int ModePrice(ArrayView<int> tab, int pricesAt, ArrayView<int> mi, int cell, int above, int left, int plane, int bsize, int modes,
        int mode, int delta, int filter, int joint, int palette, int lumaMode = -1)
    {
        var prices = tab.SubView(pricesAt, Av1LargeTransformKernels.PricesLength);
        int price = 0;
        bool luma = plane == 0, dc = mode == DcPred;
        for (int e = 0; e < 5; e++)
        {
            int entry = 0;
            if (e == 0)
            {
                if (luma)
                {
                    int aCtx = tab[Av1Tables.IntraModeContext + (above >= 0 ? mi[above + Av1Mi.YMode] : DcPred)], lCtx = tab[Av1Tables.IntraModeContext + (left >= 0 ? mi[left + Av1Mi.YMode] : DcPred)];
                    entry = Av1SymbolStreamGpu.NamedEntry(mode, (modes & KeyFrame) != 0 ? Av1ContextLayout.KfYCdf + (aCtx * 5 + lCtx) * 14
                        : Av1ContextLayout.YModeCdf + tab[Av1Tables.SizeGroupLookup + bsize] * 14, 13);
                }
                else entry = Av1SymbolStreamGpu.NamedEntry(mode, Av1ContextLayout.UvModeCdf + (((modes & NoCfl) != 0 ? 0 : 13) + (lumaMode < 0 ? mi[cell + Av1Mi.YMode] : lumaMode)) * 15, (modes & NoCfl) != 0 ? 13 : 14);
            }
            else if (e == 1)
            {
                if (mode >= VPred & mode <= D67Pred & (bsize >= Block8x8 | (modes & Lossless) == 0)) entry = Av1SymbolStreamGpu.NamedEntry(delta + 3, Av1ContextLayout.AngleDeltaCdf + (mode - VPred) * 8, 7);
            }
            else if (e == 2)
            {
                if (luma) { if (dc & palette == 0 & (modes & WithFilterIntra) != 0) entry = Av1SymbolStreamGpu.NamedEntry(filter < 0 ? 0 : 1, Av1ContextLayout.FilterIntraCdfs + bsize * 3, 2); }
                else if (mode == UvCflPred) entry = Av1SymbolStreamGpu.NamedEntry(joint, Av1ContextLayout.CflSignCdf, 8);
            }
            else if (e == 3)
            {
                if (filter >= 0) entry = Av1SymbolStreamGpu.NamedEntry(filter, Av1ContextLayout.FilterIntraModeCdf, FilterIntraModes);
            }
            else if (dc & (modes & WithPalette) != 0 & bsize >= Block8x8) entry = Av1PaletteKernels.FlagEntry(mi, above, left, plane, luma ? 0 : mi[cell + Av1Mi.PaletteSize], bsize, palette);
            if (entry != 0) price += Av1SymbolPrice.Of(prices, entry);
        }
        return price;
    }

    /// <summary>
    /// The rate-distortion cost of a candidate's forward transform (<paramref name="c"/>, <paramref name="w"/> x <paramref name="h"/> row by row, the transform's
    /// units: 8x orthonormal at every size): D + <paramref name="lambda"/> R with D the quantizer's squared error (with
    /// its dead zone) and R about 4 + 2 log2 |level| bits per non-zero level. <paramref name="priced"/>: R instead by the block's size, from how many levels it
    /// has, their log2 and the diagonal of the last, fitted to what the default probabilities make of square luma blocks (three pictures, q 50 to 225, 2026-12-23:
    /// the choice between one block and four then loses 0.5 to 0.7 % of D + lambda R against exact prices, instead of 3; a block twice as high as wide counts as between
    /// the squares of both), and <paramref name="once"/> (512 a bit) if there is a level.
    /// </summary>
    internal static long RdCost(ArrayView<int> c, int w, int h, int qDc, int qAc, long lambda, int deadZone, bool priced = false, int once = 0, bool chroma = false)
    {
        long d = 0;
        int n = w * h, levels = 0, logs = 0, diagonals = 0, log2 = w == 4 ? 2 : w == 8 ? 3 : 4, mask = (1 << log2) - 1;
        for (int i = 0; i < n; i++)
        {
            int q = i == 0 ? qDc : qAc, v = c[i] < 0 ? -c[i] : c[i];
            int level = Av1ForwardQuantizerGpu.LevelOf(v, q, deadZone);
            long e = v - (long)level * q;
            d += e * e;
            if (level != 0)
            {
                levels++;
                for (int t = level; t > 1; t >>= 1) logs++;
                int diagonal = (i >> log2) + (i & mask) + 1;
                if (diagonal > diagonals) diagonals = diagonal;
            }
        }
        if (!priced) return d + lambda * (4 * levels + 2 * logs);
        Prices(n, chroma, out int none, out int some, out int level1, out int doubling, out int diagonal1);
        int price = levels == 0 ? none : once + some + level1 * levels + doubling * logs + diagonal1 * diagonals;
        return d + (lambda * price >> 9);
    }

    /// <summary>
    /// What a block of <paramref name="n"/> coefficients costs, 512 a bit: without a level; else with some, for each level, for each doubling of a level, and for each diagonal
    /// up to that of the last level. Sizes 4x4, 8x8, 16x16, then 4x8 and 8x16, 32x32 and 16x32. <paramref name="chroma"/>: an intra block's, most of whose blocks have no levels, so that
    /// this costs next to nothing (key frames of four clips at quantizer indices of 80 to 200, by the probabilities their tiles start and end with). See <see cref="RdCost"/>.
    /// </summary>
    internal static void Prices(int n, bool chroma, out int none, out int some, out int level, out int doubling, out int diagonal)
    {
        if (chroma)
        {
            none = n <= 64 ? 260 : 450;
            some = n == 16 ? -250 : n <= 64 ? -640 : n <= 256 ? -700 : -1700;
            level = n == 16 ? 745 : n == 32 ? 980 : n == 64 ? 1055 : n == 128 ? 1250 : n == 256 ? 1460 : 1980;
            doubling = n == 16 ? 1310 : n == 32 ? 1460 : n == 64 ? 1260 : n == 128 ? 1150 : n == 256 ? 1040 : 410;
            diagonal = n == 16 ? 1540 : n == 32 ? 1610 : n == 64 ? 1570 : n == 128 ? 1350 : n == 256 ? 1140 : 1050;
            return;
        }
        none = n == 16 ? 1311 : n == 64 ? 2685 : n == 256 ? 3578 : n == 32 ? 1998 : n == 128 ? 3131 : 4000;
        some = n == 16 ? -7 : n == 64 ? -631 : n == 256 ? -1212 : n == 32 ? -319 : n == 128 ? -921 : -1500;
        level = n == 16 ? 937 : n == 64 ? 1378 : n == 256 ? 1766 : n == 32 ? 1157 : n == 128 ? 1572 : 2100;
        doubling = n == 16 ? 823 : n == 64 ? 751 : n == 256 ? 499 : n == 32 ? 787 : n == 128 ? 625 : 300;
        diagonal = n == 16 ? 1300 : n == 64 ? 1170 : n == 256 ? 1012 : n == 32 ? 1235 : n == 128 ? 1091 : 900;
    }

    /// <summary>
    /// As <see cref="RdCost"/> with prices, of the block that <see cref="QuantizeTrimmed"/> makes: a level stays only where it lowers the squared error by more than its bits are worth, and
    /// the last diagonal that has any (<paramref name="last"/> of them, 0: none) is where the sum of both is least. One far level takes the bits of every diagonal before it with it.
    /// Uses <paramref name="c"/> behind the coefficients: two ints for each diagonal.
    /// </summary>
    internal static long Trim(ArrayView<int> c, int w, int h, int qDc, int qAc, long lambda, int deadZone, int once, bool chroma, out int last)
        => Trim(c, 0, w, h, qDc, qAc, lambda, deadZone, once, chroma, c, w * h, out last);

    /// <summary>The same of coefficients that start at <paramref name="from"/> of <paramref name="c"/>, with the diagonals' ints at <paramref name="gainsAt"/> of <paramref name="gains"/>.</summary>
    internal static long Trim(ArrayView<int> c, int from, int w, int h, int qDc, int qAc, long lambda, int deadZone, int once, bool chroma, ArrayView<int> gains, int gainsAt, out int last)
    {
        int n = w * h, log2 = w == 4 ? 2 : w == 8 ? 3 : w == 16 ? 4 : 5, mask = (1 << log2) - 1, diagonals = w + h - 1;
        Prices(n, chroma, out int none, out int some, out int level, out int doubling, out int diagonal);
        for (int k = 0; k < 2 * diagonals; k++) gains[gainsAt + k] = 0;
        long energy = 0;
        for (int i = 0; i < n; i++)
        {
            int s = c[from + i], v = s < 0 ? -s : s, at = gainsAt + 2 * ((i >> log2) + (i & mask));
            energy += (long)v * v;
            long gain = Gain(v, i == 0 ? qDc : qAc, lambda, deadZone, level, doubling, out _);
            if (gain > 0) SetLong(gains, at, Long(gains, at) + gain);
        }
        long without = lambda * none >> 9, step = lambda * diagonal >> 9, sum = without - (lambda * (once + some) >> 9), most = 0;
        last = 0;
        for (int k = 0; k < diagonals; k++)
        {
            sum += Long(gains, gainsAt + 2 * k) - step;
            if (sum > most) { most = sum; last = k + 1; }
        }
        return energy + without - most;
    }

    /// <summary>The squared error a coefficient's level takes away, less what its bits are worth; <paramref name="kept"/>: the level, 0 where that is not more than nothing.</summary>
    internal static long Gain(int magnitude, int q, long lambda, int deadZone, int level, int doubling, out int kept)
    {
        kept = Av1ForwardQuantizerGpu.LevelOf(magnitude, q, deadZone);
        int price = level;
        for (int t = kept; t > 1; t >>= 1) price += doubling;
        long e = magnitude - (long)kept * q, gain = (long)magnitude * magnitude - e * e - (lambda * price >> 9);
        if (gain <= 0) kept = 0;
        return gain;
    }

    /// <summary>Quantizes a block's coefficients in place, with the levels alone that are worth their bits (<see cref="Trim"/>).</summary>
    internal static void QuantizeTrimmed(ArrayView<int> c, int w, int h, int qDc, int qAc, long lambda, int deadZone, int once, bool chroma = false)
    {
        int n = w * h, log2 = w == 4 ? 2 : w == 8 ? 3 : 4, mask = (1 << log2) - 1;
        Trim(c, w, h, qDc, qAc, lambda, deadZone, once, chroma, out int last);
        Prices(n, chroma, out _, out _, out int level, out int doubling, out _);
        for (int i = 0; i < n; i++)
        {
            int v = c[i];
            Gain(v < 0 ? -v : v, i == 0 ? qDc : qAc, lambda, deadZone, level, doubling, out int kept);
            if ((i >> log2) + (i & mask) >= last) kept = 0;
            c[i] = v < 0 ? -kept : kept;
        }
    }

    /// <summary>
    /// A transform block of any type (<paramref name="type"/>, the decoder's TX_TYPE; 0: DCT_DCT); returns whether it has levels: residual
    /// to the prediction in <paramref name="frame"/>, the forward transform (Av1ForwardTypedGpu), the shared quantizer, the
    /// coefficients and entropy context to <paramref name="coefs"/> as the shared path stores them, then the reconstruction exactly as
    /// the decoder makes it: read_coeffs_txb's dequantization and its inverse transform (Av1Itx.Inverse2d, scratch at
    /// <paramref name="sAt"/>), the residual added and clipped. <paramref name="p"/>: the block's tile. <paramref name="lambda"/> other than 0: with the levels alone that are
    /// worth their bits (<see cref="QuantizeTrimmed"/>, <paramref name="once"/>: what is coded once where there is a level).
    /// </summary>
    internal static bool TypedResidual(ArrayView<int> src, ArrayView<int> frame, ArrayView<int> coefs, int coefBase, int ctxIndex,
        int qDc, int qAc, ArrayView<int> ints, ArrayView<short> shorts, int miRow, int miCol, int plane, int w, int h, int type,
        Av1FrameSeqEncodeParams p, ArrayView<int> scratch, int sAt, ArrayView<int> tab, int deadZone, long lambda, int once, bool chroma = false)
    {
        int at = TypedTransform(src, frame, ints, shorts, miRow, miCol, plane, w, h, type, p, tab, out int stride, out int matrixAt);
        if (lambda > 0) QuantizeTrimmed(ints, w, h, qDc, qAc, lambda, deadZone, once, chroma);
        else Av1ForwardQuantizerGpu.QuantizeBlockDeadZone(ints, 0, w * h, qDc, qAc, deadZone);
        return TypedReconstruct(frame, coefs, coefBase, ctxIndex, at, stride, matrixAt, qDc, qAc, ints, w, h, type, p, scratch, sAt, tab);
    }

    /// <summary>
    /// The contexts of a transform's levels: of whether it has any and of its first one's sign, by those above and to the left. <paramref name="tileCoefs"/>, <paramref name="tile"/>: its tile;
    /// <paramref name="isPart"/>: a luma transform that is smaller than its block.
    /// </summary>
    private static void LevelContexts(ArrayView<int> tileCoefs, Av1FrameSeqEncodeParams tile, int plane, int miRow, int miCol, int w, int h, bool isPart, out int skip, out int sign)
    {
        // (the chroma of four 4x4 blocks, which the last one has, starts with the first)
        int ssx = SsX(tile, plane), ssy = SsY(tile, plane), row = miRow & ~ssy, col = miCol & ~ssx, w4 = (w << ssx) >> 2, h4 = (h << ssy) >> 2, sbCols = SbCols(tile);
        skip = isPart ? Av1TransformSplitKernels.SkipContext(tileCoefs, tile, sbCols, row, col, w4, h4) : Av1FrameSequentialEncodeKernel.GetTxbSkipContext(tileCoefs, tile, sbCols, plane, row, col, w4, h4);
        sign = Av1FrameSequentialEncodeKernel.GetDcSignContext(tileCoefs, tile, sbCols, plane, row, col, w4, h4);
    }

    /// <summary>The first part of <see cref="TypedResidual"/>: a transform block's coefficients to <paramref name="ints"/>; returns where the block starts in the frame.</summary>
    private static int TypedTransform(ArrayView<int> src, ArrayView<int> frame, ArrayView<int> ints, ArrayView<short> shorts, int miRow, int miCol, int plane, int w, int h, int type,
        Av1FrameSeqEncodeParams p, ArrayView<int> tab, out int stride, out int matrixAt)
    {
        int n = w * h, at = Residual(src, frame, shorts, miRow, miCol, plane, w, h, p, out stride);
        Av1ForwardTypedGpu.Forward2d(shorts, ints, 0, n, 2 * n, w, h, type == 0 ? 0 : tab[Av1Tables.VtxTab + type], type == 0 ? 0 : tab[Av1Tables.HtxTab + type]);
        matrixAt = MatrixOf(p, tab, plane, w, h, type);
        ThroughMatrix(ints, tab, matrixAt, w, h);
        return at;
    }

    /// <summary>The last part of <see cref="TypedResidual"/>: the levels in <paramref name="ints"/> to their slot, and what a decoder makes of them to the frame.</summary>
    private static bool TypedReconstruct(ArrayView<int> frame, ArrayView<int> coefs, int coefBase, int ctxIndex, int at, int stride, int matrixAt, int qDc, int qAc, ArrayView<int> ints,
        int w, int h, int type, Av1FrameSeqEncodeParams p, ArrayView<int> scratch, int sAt, ArrayView<int> tab)
    {
        int n = w * h, any = 0, largest = (1 << (7 + p.BitDepth)) - 1;
        for (int i = 0; i < n; i++)
        {
            int level = ints[i];
            coefs[coefBase + i] = level;
            any |= level;
            // read_coeffs_txb's dequantization (no scale up to 16x16), into [n, 2n) in the decoder's
            // layout: coefficient (row r, column c) of this order at c * h + r
            int a = level < 0 ? -level : level, row = i / w, at2 = (i - row * w) * h + row;
            int dq = (int)(((long)a * StepOf(tab, matrixAt, at2, i == 0 ? qDc : qAc)) & 0xFFFFFF);
            dq = level < 0 ? -dq : dq;
            ints[n + at2] = dq > largest ? largest : dq < -largest - 1 ? -largest - 1 : dq;
        }
        coefs[ctxIndex] = Av1CoefEncoderGpu.ContextOf(ints, 0, n);
        if (any != 0)
            Av1Itx.Inverse2d(ints, n, Av1LargeTransformKernels.TxOf(w, h), w, h, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type], p.BitDepth, scratch, sAt, 16);
        int white = (1 << p.BitDepth) - 1;
        // the residual is column-major (col * h + row)
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                int v = frame[at + r * stride + c] + (any != 0 ? ints[n + c * h + r] : 0);
                frame[at + r * stride + c] = v < 0 ? 0 : v > white ? white : v;
            }
        return any != 0;
    }

    /// <summary>
    /// What the prediction in <paramref name="frame"/> leaves over of a transform block, row by row to <paramref name="shorts"/>. Past the picture the difference at its
    /// last column or row goes on, whatever the prediction has there: nobody sees those pixels, and this costs the fewest bits; a block that has none of the picture leaves nothing over. Returns where the block starts in the frame.
    /// </summary>
    internal static int Residual(ArrayView<int> src, ArrayView<int> frame, ArrayView<short> shorts, int miRow, int miCol, int plane, int w, int h, Av1FrameSeqEncodeParams p, out int stride)
    {
        bool luma = plane == 0;
        int ssx = SsX(p, plane), ssy = SsY(p, plane), x = (miCol & ~ssx) * 4 >> ssx, y = (miRow & ~ssy) * 4 >> ssy;   // the chroma that 4x4 blocks share starts with the first
        stride = p.ReconWidth >> ssx;
        int at = (luma ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff) + y * stride + x;
        int srcW = luma ? p.Width : p.ChromaWidth, srcH = luma ? p.Height : p.ChromaHeight;
        int srcAt = luma ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
        for (int r = 0; r < h; r++)
        {
            int row = y + r < srcH ? r : srcH - 1 - y;
            for (int c = 0; c < w; c++)
            {
                int col = x + c < srcW ? c : srcW - 1 - x;
                shorts[r * w + c] = (short)(row < 0 | col < 0 ? 0 : src[srcAt + (y + row) * srcW + x + col] - frame[at + row * stride + col]);
            }
        }
        return at;
    }

    /// <summary>Where a block's plane starts in the frame, and the plane's stride.</summary>
    internal static int PlaneAt(Av1FrameSeqEncodeParams p, int plane, int miRow, int miCol, out int stride)
    {
        int ssx = SsX(p, plane);
        stride = p.ReconWidth >> ssx;
        return (plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff) + (miRow * 4 >> SsY(p, plane)) * stride + (miCol * 4 >> ssx);
    }

    private const int IntraModes = 13, UvCflPred = 13, FilterIntraModes = 5;

    /// <summary>Bits of <see cref="Av1ResidualArgs.Modes"/>: every intra mode, chroma from luma, filter intra, the intra edge filter and palettes (<see cref="Av1SequenceTools"/>); the directions past 180 degrees where they can be (<see cref="NeedsLater"/>);
    /// the syntax at its real price instead of about 2 bits a mode (palettes need that); a key frame, whose luma modes have other probabilities. Of a lossless frame's
    /// WithTrim (with WithPrices): only levels worth their bits (<see cref="Trim"/>). WithIntraHalves (with WithPrices): two blocks of 16x8 or of 8x16 where one of 16x16 is; WithIntraStrips: four of 16x4 or 4x16, and two of 8x4 or 4x8 where one of 8x8 is; WithIntraThrees (with WithIntraHalves): one of 16x8 or 8x16 and two of 8x8. WithLarge: the waves go by blocks of 32x32 (Av1LargeIntraKernels). <see cref="ModePrice"/>: Lossless, and NoCfl for a chroma block that cannot be predicted from luma, whose mode then has other probabilities.</summary>
    public const int EveryMode = 1, WithCfl = 2, WithFilterIntra = 4, WithEdgeFilter = 8, WithPalette = 16, WithPrices = 32, KeyFrame = 64, WithIntra4x4 = 128, Lossless = 256, NoCfl = 512,
        WithTypes = 1024, WithBelowLeft = 2048, WithTrim = 4096, WithIntraHalves = 8192, WithLarge = 16384, WithDepths = 32768, WithIntraStrips = 1 << 20, WithIntraThrees = 1 << 21;

    /// <summary>In args.Modes, from this bit on, four bits: the runners-up of an intra block's luma mode that are tried in full (<see cref="MostRunners"/> at most).</summary>
    public const int RunnersShift = 16, MostRunners = 8;

    /// <summary>
    /// An intra transform block's prediction into <paramref name="frame"/> at <paramref name="at"/>: the decoder's
    /// Av1IntraPred.Predict with the geometry the decoder has for this encoder's blocks (4x4 to 32x32, one
    /// transform block a plane, 64x64 superblocks). <paramref name="w"/> x <paramref name="h"/> is the plane block's (and the
    /// transform's, unless that is a part of the block's, at <paramref name="unitRow"/> and <paramref name="unitCol"/> 4x4 units in it) size. The wave order (<see cref="IntraWaveFirstRow"/>) has every pixel the decoder may read from above, the left
    /// and above right reconstructed; an angle past 180 degrees (D203, and H_PRED with a positive angle delta) reads below left, so the
    /// caller asks <see cref="NeedsLater"/> first. <paramref name="angleDelta"/> in degrees (angle_delta * 3). <paramref name="filter"/>: the filter intra
    /// mode (with DC_PRED), or -1.
    /// </summary>
    internal static void PredictIntra(ArrayView<int> frame, int at, int stride, ArrayView<int> tab, ArrayView<int> scratch, int sAt,
        int txSizeIdx, int mode, int angleDelta, int filter, bool edgeFilter, int edgeType, int plane, int w, int h, int bsize, int miRow, int miCol, Av1FrameSeqEncodeParams tile, Av1FrameSeqEncodeParams frameP,
        int unitRow = 0, int unitCol = 0, int partition = PartitionNone)
    {
        int ssx = SsX(frameP, plane), ssy = SsY(frameP, plane);
        UnitsOf(bsize, out int bw4, out int bh4);   // the block's size in luma 4x4 units
        int up = miRow & ~ssy, before = miCol & ~ssx;   // the chroma that 4x4 blocks share starts with the first
        Av1IntraPred.Predict(frame, at, stride, tab, scratch, sAt, txSizeIdx, mode, angleDelta, filter, plane, ssx, ssy, frameP.BitDepth,
            w, h, unitCol, unitRow, (frameP.FrameMiCols - bw4 - miCol) * 32, (frameP.FrameMiRows - bh4 - miRow) * 32,
            up > tile.TileMiRowStart, before > tile.TileMiColStart, miRow, miCol, bsize, partition,
            Block64x64, tile.TileMiColEnd, tile.TileMiRowEnd, edgeFilter, edgeType);
    }

    /// <summary>
    /// Whether the decoder reads pixels below left of the block, for an angle past 180 degrees, that the wave order reconstructs only after it: those of the 16x16 position below the one to the left.
    /// That is so at 5 of a superblock's 16 positions. Elsewhere it has no such pixels, or they are in the position to the left, which is complete.
    /// </summary>
    private static bool NeedsLater(ArrayView<int> tab, int txSizeIdx, int plane, int h, int bsize, int miRow, int miCol, Av1FrameSeqEncodeParams tile, Av1FrameSeqEncodeParams frameP, bool large,
        int partition)
    {
        // by blocks of 32x32 only the third quarter's are later: the block to the left is complete, the one below that is not
        if (large & ((miRow >> 2) & 1) - ((miCol >> 2) & 1) != 1) return false;
        int ssx = SsX(frameP, plane), ssy = SsY(frameP, plane);
        UnitsOf(bsize, out _, out int bh4);
        if (((miRow & ~ssy) & 3) + (h << ssy >> 1) <= 4) return false;   // twice the block's height, in luma's 4x4 units, ends within the position
        return Av1IntraPred.ReadsBelowLeft(tab, txSizeIdx, ssx, ssy, h, (frameP.FrameMiRows - bh4 - miRow) * 32, (miCol & ~ssx) > tile.TileMiColStart, miRow, miCol, bsize, partition, Block64x64,
            tile.TileMiRowEnd);
    }

    /// <summary>The same of a block of 32x32 (<paramref name="plane"/> 0 or 1), where the waves go by those: what is below the block to its left comes later.</summary>
    internal static bool LargeNeedsLater(ArrayView<int> tab, int plane, int miRow, int miCol, Av1FrameSeqEncodeParams tile, Av1FrameSeqEncodeParams frameP)
    {
        int ssx = SsX(frameP, plane), ssy = SsY(frameP, plane), h = 32 >> ssy;
        return Av1IntraPred.ReadsBelowLeft(tab, Av1LargeTransformKernels.TxOf(32 >> ssx, h), ssx, ssy, h, (frameP.FrameMiRows - 8 - miRow) * 32, miCol > tile.TileMiColStart, miRow, miCol, Block32x32,
            PartitionNone, Block64x64, tile.TileMiRowEnd);
    }

    /// <summary>
    /// The intra edge filter's type for a block's luma (<paramref name="plane"/> 0) or chroma: 1 where the block above or to the left predicts it
    /// with a smooth mode, as the decoder has it (get_filt_type; an inter block has none).
    /// </summary>
    internal static int EdgeType(ArrayView<int> mi, int miRow, int miCol, int plane, Av1FrameSeqEncodeParams tile, int cols)
    {
        int field = plane == 0 ? Av1Mi.YMode : Av1Mi.UvMode, type = 0;
        if (miRow > tile.TileMiRowStart)
        {
            int at = ((miRow - 1) * cols + miCol) * Av1Mi.Stride;
            if (mi[at + Av1Mi.RefFrame] == 0 && Av1ReconKernels.IsSmooth(mi[at + field])) type = 1;
        }
        if (miCol > tile.TileMiColStart)
        {
            int at = (miRow * cols + miCol - 1) * Av1Mi.Stride;
            if (mi[at + Av1Mi.RefFrame] == 0 && Av1ReconKernels.IsSmooth(mi[at + field])) type = 1;
        }
        return type;
    }

    internal const int Block32x32 = 9, Block64x64 = 12;

    /// <summary>Skip pass: thread = one mode-info cell; its block's skip flag (no coefficient in any plane).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SkipKernel(Index1D i, ArrayView<int> mi, ArrayView<int> coefs, Av1FrameSeqEncodeParams p, int coefStride)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        SlotOf(p, row, col, coefStride, out _, out int slotBase);
        int m = i * Av1Mi.Stride;
        mi[m + Av1Mi.Skip] = Coded(p, coefs, slotBase, row, col, mi[m + Av1Mi.BSize] - 1) ? 0 : 1;
    }

    /// <summary>
    /// Merge pass, after the skip pass, for <paramref name="log2"/> 1, 2, 3: thread = one position of a 16x16, 32x32, 64x64 block that lies inside the picture
    /// (raster; the picture's width in such blocks, rounded down, a row). Its four quarters become that block where each is one block, all four are predicted
    /// with the same vectors and filter from the same references, none overlaps its neighbours, is warped or beside a warped one or has a mask, and none has a coefficient: the same picture, for one block's syntax. The modes are chosen after it.
    /// 8x8 blocks have chroma of 4x4, whose filters are of four taps where a 16x16 block's are of eight: they are merged where the vector ends on whole chroma samples, or chroma is full.
    /// (With 4:2:2 it is of 4x8: across only.) <paramref name="scaled"/> 1: a reference is, and the block is not the same picture (<see cref="WholeKernel"/>).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void MergeKernel(Index1D i, ArrayView<int> mi, Av1FrameSeqEncodeParams p, int log2, int scaled)
    {
        int size4 = 2 << log2, half = size4 >> 1, cols = p.FrameMiCols / size4;
        int miRow = i / cols * size4, miCol = (i - i / cols * cols) * size4;
        int first = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        int fraction = SsY(p, 1) != 0 ? 0x000F000F : SsX(p, 1) != 0 ? 0x000F0000 : 0;   // (a sixteenth of a chroma sample a step; the row is the low half)
        // blocks that the picture's own movement predicts have different vectors, and the large one another: nothing beside it may predict from that. Chroma of 4x4 is not warped with them
        bool global = Av1GlobalMotionKernels.IsGlobal(mi, first, p);
        bool same = (log2 > 1 | p.Monochrome != 0 | (global ? fraction : (mi[first + Av1Mi.Mv0] | mi[first + Av1Mi.Mv1]) & fraction) == 0)
            & !Av1WarpKernels.Beside(mi, p, miRow, miCol, size4, size4, global ? 1 : scaled);
        for (int k = 0; k < 4; k++)
        {
            int m = ((miRow + (k >> 1) * half) * p.FrameMiCols + miCol + (k & 1) * half) * Av1Mi.Stride;
            same &= Alike(mi, p, first, m, SquareBlock(log2 - 1), global);
        }
        if (!same) return;
        for (int r = 0; r < size4; r++)
            for (int c = 0; c < size4; c++)
            {
                int m = ((miRow + r) * p.FrameMiCols + miCol + c) * Av1Mi.Stride;
                mi[m + Av1Mi.BSize] = SquareBlock(log2) + 1;
                mi[m + Av1Mi.TxSize] = log2 + 1;
                mi[m + Av1Mi.InterTxSize] = log2 + 1;
                mi[m + Av1Mi.Origin] = (miRow << 16) | miCol;
            }
    }

    /// <summary>
    /// Whether the inter block at cell <paramref name="m"/> (its index times the stride) is one of size <paramref name="size"/> without coefficients that is predicted as the one at
    /// <paramref name="first"/> is; <paramref name="global"/>: that one moves as the picture does.
    /// </summary>
    internal static bool Alike(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int first, int m, int size, bool global)
        => (p.SegmentsApart == 0 | mi[m + Av1Mi.Segment] == mi[first + Av1Mi.Segment]) & mi[m + Av1Mi.BSize] - 1 == size & mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1Mi.Skip] != 0
            & (global | mi[m + Av1Mi.Mv0] == mi[first + Av1Mi.Mv0]) & Av1GlobalMotionKernels.IsGlobal(mi, m, p) == global
            & mi[m + Av1Mi.RefFrame] == mi[first + Av1Mi.RefFrame] & mi[m + Av1Mi.RefFrame1] == mi[first + Av1Mi.RefFrame1] & mi[m + Av1Mi.Mv1] == mi[first + Av1Mi.Mv1]
            & mi[m + Av1Mi.InterpFilter] == mi[first + Av1Mi.InterpFilter] & mi[m + Av1Mi.MotionMode] == 0 & mi[m + Av1Mi.CompIdx] == mi[first + Av1Mi.CompIdx] & mi[m + Av1Mi.CompIdx] != Av1MaskKernels.Masked;

    /// <summary>
    /// Where a reference has another size, a block's samples lie in it by steps from the block's corner, rounded: a block that four became is another picture than theirs. Thread = a sample of the
    /// three planes; <paramref name="whole"/>: the frame's inter blocks predicted as they are now, which <paramref name="prediction"/> takes over, and <paramref name="frame"/> where there is
    /// nothing to add. (Blocks that overlap their neighbours keep theirs: nothing beside them was merged.)
    /// </summary>
    public static void WholeKernel(Index1D i, ArrayView<int> mi, ArrayView<int> whole, ArrayView<int> prediction, ArrayView<int> frame, Av1FrameSeqEncodeParams p)
    {
        int plane = i < p.ReconUOff ? 0 : i < p.ReconVOff ? 1 : 2, at = plane == 0 ? i : plane == 1 ? i - p.ReconUOff : i - p.ReconVOff;
        int stride = p.ReconWidth >> SsX(p, plane), y = at / stride, x = at - y * stride;
        int m = ((y << SsY(p, plane) >> 2) * p.FrameMiCols + (x << SsX(p, plane) >> 2)) * Av1Mi.Stride;
        if (mi[m + Av1Mi.RefFrame] <= 0 | mi[m + Av1Mi.MotionMode] != 0) return;
        int v = whole[i];
        prediction[i] = v;
        if (mi[m + Av1Mi.Skip] != 0) frame[i] = v;
    }

    /// <summary>
    /// Symbol pass: working thread t = (tile g = t / WaveSlots, slot waveStart + t % WaveSlots), entries into the thread's
    /// symbol slot (Av1SymbolStreamGpu), as the key frame's Av1SymbolizeKernel does.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SymbolizeKernel(
        Index1D idx,
        ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants,
        ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> sym, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart, int keyFrame)
        => Symbolize<Av1LargestTransforms>(idx, constsByte, constsUshort, constants, mi, coefs, sym, levels, p, s, waveStart, keyFrame);

    /// <summary><see cref="SymbolizeKernel"/> of a lossless frame, whose levels are Av1LosslessKernels.ResidualKernel's.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SymbolizeLosslessKernel(
        Index1D idx,
        ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants,
        ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> sym, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart, int keyFrame)
        => Symbolize<Av1LosslessTransforms>(idx, constsByte, constsUshort, constants, mi, coefs, sym, levels, p, s, waveStart, keyFrame);

    /// <summary><see cref="SymbolizeKernel"/> of a 4:2:2 frame, whose chroma transforms are twice as high as wide.</summary>
    public static void SymbolizeRectanglesKernel(
        Index1D idx,
        ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants,
        ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> sym, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart, int keyFrame)
        => Symbolize<Av1RectangularTransforms>(idx, constsByte, constsUshort, constants, mi, coefs, sym, levels, p, s, waveStart, keyFrame);

    /// <summary><see cref="SymbolizeKernel"/> of an inter frame whose blocks choose their transform sizes (Av1TransformSplitKernels), in any chroma format.</summary>
    public static void SymbolizeSplitKernel(
        Index1D idx,
        ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants,
        ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> sym, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart, int keyFrame)
        => Symbolize<Av1SplitTransforms>(idx, constsByte, constsUshort, constants, mi, coefs, sym, levels, p, s, waveStart, keyFrame);

    /// <summary>
    /// How a block codes its transforms: <see cref="Av1LargestTransforms"/>, <see cref="Av1RectangularTransforms"/>, <see cref="Av1SplitTransforms"/>, <see cref="Av1LosslessTransforms"/>.
    /// </summary>
    internal interface IBlockCoefficients
    {
        /// <summary>What a block of any size says of its transforms' sizes, after its modes.</summary>
        void Sizes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, ArrayView<int> mi, int miRow, int miCol, int bsize, int w4, int h4, Av1FrameSeqEncodeParams p);

        /// <summary>The block at (miRow, miCol) in the slot that starts at <paramref name="slotAt"/> of the tile's coefficients; <paramref name="leaf"/>: the 8x8 block it is, or is in.</summary>
        void Code(ArrayView<int> sym, long slotBase, ref int n, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
            ArrayView<int> coefs, int slotAt, int leaf, ArrayView<byte> levels, int sbCols, int miRow, int miCol, int bsize, Av1FrameSeqEncodeParams p);
    }

    /// <summary>A transform as large as the block in each plane (TX_MODE_LARGEST).</summary>
    internal struct Av1LargestTransforms : IBlockCoefficients
    {
        public void Sizes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, ArrayView<int> mi, int miRow, int miCol, int bsize, int w4, int h4, Av1FrameSeqEncodeParams p) { }

        public void Code(ArrayView<int> sym, long slotBase, ref int n, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
            ArrayView<int> coefs, int slotAt, int leaf, ArrayView<byte> levels, int sbCols, int miRow, int miCol, int bsize, Av1FrameSeqEncodeParams p)
        {
            int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
            SymbolizeCoefficients(sym, slotBase, ref n, constsByte, constsUshort, coefs,
                slotAt + (bsize >= Block16x16 ? 0 : leaf * Av1FrameSequentialEncodeKernel.LeafIntsOf(p)),
                levels, sbCols, miRow, miCol, bsize, mi[own + Av1Mi.RefFrame] > 0, p, mi[own + Av1Mi.YMode], mi[own + Av1Mi.FilterIntra], mi[own + Av1Mi.TxType], constants);
        }
    }

    /// <summary>
    /// As <see cref="Av1LargestTransforms"/>, in one loop for any chroma format, also where a transform is twice as high as wide or as wide as high, and for every transform type. A kernel of its own
    /// for 4:2:2 and the frames whose inter blocks choose their type or may be of 16x8 and 8x16: the other one's shader has constant sizes.
    /// </summary>
    internal struct Av1RectangularTransforms : IBlockCoefficients
    {
        public void Sizes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, ArrayView<int> mi, int miRow, int miCol, int bsize, int w4, int h4, Av1FrameSeqEncodeParams p) { }

        public void Code(ArrayView<int> sym, long slotBase, ref int n, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
            ArrayView<int> coefs, int slotAt, int leaf, ArrayView<byte> levels, int sbCols, int miRow, int miCol, int bsize, Av1FrameSeqEncodeParams p)
            => CodePlanes(sym, slotBase, ref n, constants, mi, coefs, slotAt, leaf, levels, sbCols, miRow, miCol, bsize, p, 0);

        /// <summary>The planes from <paramref name="first"/> on.</summary>
        internal static void CodePlanes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, ArrayView<int> mi,
            ArrayView<int> coefs, int slotAt, int leaf, ArrayView<byte> levels, int sbCols, int miRow, int miCol, int bsize, Av1FrameSeqEncodeParams p, int first)
        {
            var tab = constants.SubView(TabAt, constants.IntLength - TabAt);
            int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
            UnitsOf(bsize, out int w4, out int h4);
            int lumaTx = (w4 < h4 ? w4 : h4) >> 1;   // the largest square in it: 4x4, 8x8, 16x16
            int planes = HasChroma(p, bsize, miRow, miCol) ? Planes(p) : 1;
            // luma's transform type: DCT_DCT of an inter block unless the frame has every type; an intra block's with the CDF of its mode or of the one its filter stands for. Chroma
            // has an inter block's too; an intra block's, by its mode, are all of the class that DCT_DCT is of
            bool inter = mi[own + Av1Mi.RefFrame] > 0;
            int filter = mi[own + Av1Mi.FilterIntra], mode = (filter & 1) != 0 ? tab[Av1Tables.FimodeToIntradir + (filter >> 1)] : mi[own + Av1Mi.YMode];
            int type = inter & p.AllTypes == 0 ? 0 : mi[own + Av1Mi.TxType];
            int typeEntry = Av1LargeTransformKernels.TypeEntry(tab, p.AllTypes != 0, inter, lumaTx, type, mode);
            for (int plane = first; plane < planes; plane++)
            {
                int ssx = SsX(p, plane), ssy = SsY(p, plane), w = PlaneSize(w4, ssx), h = PlaneSize(h4, ssy);
                int row = miRow & ~ssy, col = miCol & ~ssx, across = (w << ssx) >> 2, down = (h << ssy) >> 2;
                Av1LargeTransformKernels.Coefficients<Av1EverySymbol>(tab, coefs, BlockCoefs(p, slotAt, w4, h4, miRow, miCol, plane, mi[own + Av1Mi.Partition]), true,
                    sym, slotBase, ref n, 0, levels, w, h, plane, Av1FrameSequentialEncodeKernel.GetTxbSkipContext(coefs, p, sbCols, plane, row, col, across, down),
                    Av1FrameSequentialEncodeKernel.GetDcSignContext(coefs, p, sbCols, plane, row, col, across, down), plane == 0 ? typeEntry : 0, inter | plane == 0 ? type : 0);
            }
        }
    }

    /// <summary>As <see cref="Av1RectangularTransforms"/>, but a block's luma may have several transforms (TX_MODE_SELECT).</summary>
    internal struct Av1SplitTransforms : IBlockCoefficients
    {
        public void Sizes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, ArrayView<int> mi, int miRow, int miCol, int bsize, int w4, int h4, Av1FrameSeqEncodeParams p)
            => Av1TransformSplitKernels.Sizes(sym, slotBase, ref n, constants.SubView(TabAt, constants.IntLength - TabAt), mi, p, miRow, miCol, bsize, w4, h4);

        public void Code(ArrayView<int> sym, long slotBase, ref int n, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
            ArrayView<int> coefs, int slotAt, int leaf, ArrayView<byte> levels, int sbCols, int miRow, int miCol, int bsize, Av1FrameSeqEncodeParams p)
        {
            int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
            UnitsOf(bsize, out int w4, out int h4);
            bool inter = mi[own + Av1Mi.RefFrame] > 0, parts = (inter & w4 > 1 & h4 > 1) | mi[own + Av1Mi.InterTxSize] != Av1LargeTransformKernels.TxOf(w4 * 4, h4 * 4);
            if (parts)
                Av1TransformSplitKernels.Luma<Av1EverySymbol>(constants.SubView(TabAt, constants.IntLength - TabAt), mi, coefs, BlockCoefs(p, slotAt, w4, h4, miRow, miCol, 0, mi[own + Av1Mi.Partition]), sym, slotBase, ref n, levels, p,
                    sbCols, miRow, miCol, w4, h4, inter & p.AllTypes == 0 ? 0 : mi[own + Av1Mi.TxType], !inter);
            Av1RectangularTransforms.CodePlanes(sym, slotBase, ref n, constants, mi, coefs, slotAt, leaf, levels, sbCols, miRow, miCol, bsize, p, parts ? 1 : 0);
        }
    }

    /// <summary>
    /// A lossless frame's: 4x4 transform blocks in raster order, plane after plane, those that begin outside of the picture left out. A plane's are where
    /// Av1LosslessKernels.ResidualKernel has them: in raster order of the whole 16x16 position. Not every 4x4 block has chroma (<see cref="HasChroma"/>).
    /// </summary>
    internal struct Av1LosslessTransforms : IBlockCoefficients
    {
        public void Sizes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, ArrayView<int> mi, int miRow, int miCol, int bsize, int w4, int h4, Av1FrameSeqEncodeParams p) { }

        public void Code(ArrayView<int> sym, long slotBase, ref int n, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
            ArrayView<int> coefs, int slotAt, int leaf, ArrayView<byte> levels, int sbCols, int miRow, int miCol, int bsize, Av1FrameSeqEncodeParams p)
        {
            var tab = constants.SubView(TabAt, constants.IntLength - TabAt);
            int size4 = bsize >= Block16x16 ? 4 : bsize >= Block8x8 ? 2 : 1;
            for (int plane = 0; plane < Planes(p); plane++)
            {
                int ssx = SsX(p, plane), ssy = SsY(p, plane), across = size4 >> ssx, blocks = across * (size4 >> ssy);
                if (size4 == 1 & plane > 0)
                {
                    across = 1;
                    blocks = HasChroma(p, bsize, miRow, miCol) ? 1 : 0;
                }
                for (int tx = 0; tx < blocks; tx++)
                {
                    int row = (miRow & ~ssy) + (tx / across << ssy), col = (miCol & ~ssx) + (tx % across << ssx);
                    if ((row < p.FrameMiRows) & (col < p.FrameMiCols))
                        Av1LargeTransformKernels.Coefficients<Av1EverySymbol>(tab, coefs,
                            PlaneCoefs(p, slotAt, true, 0, plane) + (((row & 3) >> ssy) * (4 >> ssx) + ((col & 3) >> ssx)) * 16, true, sym, slotBase, ref n, 0, levels, 4, 4, plane,
                            SkipContext(coefs, p, sbCols, plane, row, col, blocks), Av1FrameSequentialEncodeKernel.GetDcSignContext(coefs, p, sbCols, plane, row, col, 1, 1), 0);
                }
            }
        }

        /// <summary>The txb_skip context of a 4x4 transform block in a plane block of <paramref name="blocks"/> of them (get_txb_ctx).</summary>
        private static int SkipContext(ArrayView<int> coefs, Av1FrameSeqEncodeParams p, int sbCols, int plane, int row, int col, int blocks)
        {
            int above = row > p.TileMiRowStart ? Av1FrameSequentialEncodeKernel.BlockContextAt(coefs, p, sbCols, plane, row - 1, col) : 0;
            int left = col > p.TileMiColStart ? Av1FrameSequentialEncodeKernel.BlockContextAt(coefs, p, sbCols, plane, row, col - 1) : 0;
            if (plane > 0) return 7 + (above != 0 ? 1 : 0) + (left != 0 ? 1 : 0) + (blocks > 1 ? 3 : 0);
            if (blocks == 1) return 0;
            return Av1TransformSplitKernels.SkipContext(above, left);
        }
    }

    private static void Symbolize<TCoefficients>(
        Index1D idx, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> sym, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart, int keyFrame) where TCoefficients : struct, IBlockCoefficients
    {
        int t = SerialThreadPlacement.WorkingThread(s.Placement, idx.X);
        if (t < 0) return;
        int g = t / s.WaveSlots;
        int slot = waveStart + (t - g * s.WaveSlots);
        var tp = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        tp.LevelsOff = 0;
        int slotInts = Av1SymbolStreamGpu.SlotIntsOf(p);
        long slotBase = (long)t * slotInts;
        long scratchAt = (long)p.TileCols * p.TileRows * s.WaveSlots * slotInts + (long)t * SymbolLocInts;
        int sbCols = SbCols(tp);
        int sbRows = (tp.TileMiRowEnd - tp.TileMiRowStart + 15) >> 4;
        int n = 0;
        if (slot < sbRows * sbCols * 16)
            SymbolizeSlot<TCoefficients>(sym, slotBase, ref n, constsByte, constsUshort, constants, mi, coefs.SubView((long)g * s.CoefStride, s.CoefStride),
                levels.SubView((long)t * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength),
                sym.SubView(scratchAt, SymbolLocInts), slot, sbCols, tp, keyFrame);
        sym[slotBase] = n;
    }

    /// <summary>
    /// Range coder pass, as the key frame encoder's Av1RangeCodeTileKernel (working thread = tile, the slots of one wave), with the tile's CDFs in
    /// <paramref name="ctx"/> (Decoder.Av1ContextLayout); <paramref name="update"/> 1: they adapt from symbol to symbol.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RangeCodeKernel(Index1D idx, ArrayView<byte> tileBytes, ArrayView<long> tileLen, ArrayView<int> sym, ArrayView<int> scratchInt, ArrayView<int> ctx,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart, int update)
    {
        int g = SerialThreadPlacement.WorkingThread(s.Placement, idx.X);
        if (g < 0) return;
        var state = scratchInt.SubView((long)g * s.ScratchIntStride, s.ScratchIntStride);
        if (state[Av1FrameSequentialEncodeKernel.StDone] != 0) return;
        var output = tileBytes.SubView((long)g * s.TileStride, s.TileStride);
        var tp = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        var re = Av1RangeEncoderGpu.Init();
        if (state[Av1FrameSequentialEncodeKernel.StStarted] != 0) re = Av1RangeEncoderGpu.Load(state, Av1FrameSequentialEncodeKernel.StEnc);
        state[Av1FrameSequentialEncodeKernel.StStarted] = 1;
        int slots = ((tp.TileMiRowEnd - tp.TileMiRowStart + 15) >> 4) * SbCols(tp) * 16;
        int end = waveStart + s.WaveSlots < slots ? waveStart + s.WaveSlots : slots;
        int slotInts = Av1SymbolStreamGpu.SlotIntsOf(p);
        long symBase = (long)g * s.WaveSlots * slotInts;
        for (int slot = waveStart; slot < end; slot++)
        {
            long slotBase = symBase + (long)(slot - waveStart) * slotInts;
            int n = sym[slotBase];
            // eight entries loaded together (why: Av1FrameSequentialEncodeKernel.RangeCodeStep); a slot has room for seven more than its entries
            for (int i = 1; i <= n; i += 8)
            {
                int e0 = sym[slotBase + i], e1 = sym[slotBase + i + 1], e2 = sym[slotBase + i + 2], e3 = sym[slotBase + i + 3];
                int e4 = sym[slotBase + i + 4], e5 = sym[slotBase + i + 5], e6 = sym[slotBase + i + 6], e7 = sym[slotBase + i + 7];
                int count = n - i + 1 < 8 ? n - i + 1 : 8;
                for (int k = 0; k < count; k++)
                {
                    int entry = k < 4 ? (k < 2 ? (k == 0 ? e0 : e1) : (k == 2 ? e2 : e3)) : (k < 6 ? (k == 4 ? e4 : e5) : (k == 6 ? e6 : e7));
                    Av1SymbolStreamGpu.Encode(ref re, output, entry, ctx, g * Av1ContextLayout.Size, update);
                }
            }
        }
        if (end >= slots)
        {
            Av1RangeEncoderGpu.Done(ref re, output);
            tileLen[g] = re.OutLen;
            state[Av1FrameSequentialEncodeKernel.StDone] = 1;
        }
        Av1RangeEncoderGpu.Save(state, Av1FrameSequentialEncodeKernel.StEnc, ref re);
    }

    /// <summary>The CDFs that the frame's kept tile (Av1ObuAssembleKernel's choice, at <paramref name="tileAt"/> of <paramref name="tileOffsets"/>) ended with.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void KeepContextKernel(Index1D i, ArrayView<int> ctx, ArrayView<int> kept, ArrayView<int> tileOffsets, int tileAt)
        => kept[i] = ctx[tileOffsets[tileAt] * Av1ContextLayout.Size + i];

    /// <summary>Every tile's CDFs (one after another in <paramref name="ctx"/>) from the ones at <paramref name="at"/> of <paramref name="from"/>.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void StartContextsKernel(Index1D i, ArrayView<int> ctx, ArrayView<int> from, int at) => ctx[i] = from[at + i % Av1ContextLayout.Size];

    /// <summary>The slot's partition syntax, then its one or up to four blocks; a block larger than 16x16 is all in the slot it starts in.</summary>
    private static void SymbolizeSlot<TCoefficients>(
        ArrayView<int> sym, long slotBase, ref int n,
        ArrayView<byte> constsByte, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
        ArrayView<int> coefs, ArrayView<byte> levels, ArrayView<int> loc,
        int slot, int sbCols, Av1FrameSeqEncodeParams p, int keyFrame) where TCoefficients : struct, IBlockCoefficients
    {
        int sb = slot >> 4, q = slot & 15;
        int sbRow = sb / sbCols, sbCol = sb - sbRow * sbCols;
        int sbMiRow = p.TileMiRowStart + sbRow * 16, sbMiCol = p.TileMiColStart + sbCol * 16;
        // the slots are in coding order, which is that of the positions unless an area has blocks higher than wide or strips
        int place = Av1LargePartitionKernels.PlaceOf(mi, p, sbMiRow, sbMiCol, q, out int kind64, out int kind32), q32 = place >> 2, q16 = place & 3;
        int miRow32 = sbMiRow + (q32 >> 1) * 8, miCol32 = sbMiCol + (q32 & 1) * 8;
        int miRow16 = sbMiRow, miCol16 = sbMiCol;   // (or where a strip of 32x8 or 8x32 begins)
        Av1LargePartitionKernels.CellOf(place, kind32, ref miRow16, ref miCol16);

        if (!((miRow16 < p.FrameMiRows) & (miCol16 < p.FrameMiCols))) return;
        // the block that covers the slot's position; one larger than 16x16 is coded in the slot it starts in
        int m16 = (miRow16 * p.FrameMiCols + miCol16) * Av1Mi.Stride;
        int log2 = BlockLog2(mi, m16), size16 = mi[m16 + Av1Mi.BSize] - 1, threes = mi[m16 + Av1Mi.Partition], halves = threes != PartitionNone ? threes : size16 == Block16x8 ? PartitionHorizontal : size16 == Block8x16 ? PartitionVertical
            : size16 == Block16x4 ? PartitionHorizontal4 : size16 == Block4x16 ? PartitionVertical4 : PartitionNone;
        if (q == 0)
        {
            SymbolizeRestoration(sym, slotBase, ref n, constants, sbMiRow, sbMiCol);
            Partition(sym, slotBase, ref n, constsUshort, constants, mi, p, sbMiRow, sbMiCol, 3, log2, kind64);
        }
        if (q16 == 0 & log2 < 3 & kind64 == PartitionNone) Partition(sym, slotBase, ref n, constsUshort, constants, mi, p, miRow32, miCol32, 2, log2, kind32);
        if (log2 < 2 & (kind64 | kind32) == PartitionNone) Partition(sym, slotBase, ref n, constsUshort, constants, mi, p, miRow16, miCol16, 1, log2, halves);
        else if (mi[m16 + Av1Mi.Origin] != ((miRow16 << 16) | miCol16)) return;

        bool whole = log2 > 0;
        for (int unit = 0; unit < (whole ? 1 : 16); unit++)   // the 4x4 units of four 8x8 blocks in coding order; a block is coded with its first
        {
            int k = threes == PartitionVerticalA ? Turned(unit >> 2) : unit >> 2, miRow8 = miRow16 + (k >> 1) * 2, miCol8 = miCol16 + (k & 1) * 2, miRow = miRow8 + ((unit >> 1) & 1), miCol = miCol8 + (unit & 1), own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
            if ((miRow8 < p.FrameMiRows) & (miCol8 < p.FrameMiCols) && (whole | mi[own + Av1Mi.Origin] == ((miRow << 16) | miCol)))
            {
                int bsize = mi[own + Av1Mi.BSize] - 1;
                if (!whole & (unit & 3) == 0 & halves == PartitionNone)
                    Partition(sym, slotBase, ref n, constsUshort, constants, mi, p, miRow, miCol, 0, bsize == Block4x4 ? -1 : 0, bsize == Block8x4 ? PartitionHorizontal : bsize == Block4x8 ? PartitionVertical : PartitionNone);
                UnitsOf(bsize, out int w4, out int h4);
                SymbolizeInterBlock(sym, slotBase, ref n, constants, mi, loc, miRow, miCol, bsize, w4, h4, p, keyFrame);
                default(TCoefficients).Sizes(sym, slotBase, ref n, constants, mi, miRow, miCol, bsize, w4, h4, p);
                if (mi[own + Av1Mi.Skip] == 0 & w4 <= 4 & h4 <= 4)   // a larger block's: Av1LargeTransformKernels.CoefficientsKernel
                    default(TCoefficients).Code(sym, slotBase, ref n, constsByte, constsUshort, constants, mi, coefs, (sb * 16 + place) * Av1FrameSequentialEncodeKernel.SlotIntsOf(p), k,
                        levels, sbCols, miRow, miCol, bsize, p);
            }
        }
    }

    /// <summary>The partition syntax of a square of 8 &lt;&lt; <paramref name="log2"/> pixels: one block when the block that starts there (<paramref name="blockLog2"/>) is that large, two of half its size (<paramref name="halves"/>: their partition), else split.</summary>
    private static void Partition(ArrayView<int> sym, long slotBase, ref int n, ArrayView<ushort> constsUshort, ArrayView<int> constants, ArrayView<int> mi,
        Av1FrameSeqEncodeParams p, int miRow, int miCol, int log2, int blockLog2, int halves = PartitionNone)
    {
        int ctx = PartitionContext(constants, TabAt + Av1Tables.PartitionContextLookup, mi, p, miRow, miCol, log2);
        if (blockLog2 == log2 | halves != PartitionNone)
            Av1FrameSequentialEncodeKernel.SymbolizePartition(sym, slotBase, ref n, constsUshort, SquareBlock(log2), halves, ctx, named: true);
        else
            Av1FrameSequentialEncodeKernel.SymbolizeSplit(sym, slotBase, ref n, constsUshort, p, miRow, miCol, SquareBlock(log2), 1 << log2, ctx, named: true);
    }

    /// <summary>
    /// The restoration units a superblock codes before its partition (at most one a plane: the decoder's ReadSbLr and ReadLrUnit inverted). Their
    /// filters and what those are coded against: Av1RestorationEncodeKernels.
    /// </summary>
    private static void SymbolizeRestoration(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, int miRow, int miCol)
    {
        const int taps = TabAt + Av1Tables.LrConsts, weights = taps + 12;   // per tap: least, most, code parameter, middle; the weights' least and most
        for (int plane = 0; plane < 3; plane++)
        {
            int frameType = constants[MetaAt + Av1FrameMeta.LrType + plane];
            int unit = -1;
            if (frameType != 0) unit = Av1RestorationEncodeKernels.UnitOfSuperblock(constants, plane, miRow, miCol);
            if (unit >= 0)
            {
                int type = constants[unit + Av1LrUnit.Type], against = unit + Av1RestorationEncodeKernels.ReferenceShift(constants);
                int cdf = frameType == 3 ? Av1ContextLayout.SwitchableRestoreCdf : frameType == 1 ? Av1ContextLayout.WienerRestoreCdf : Av1ContextLayout.SgrprojRestoreCdf;
                Symbol(sym, slotBase, ref n, cdf, frameType == 3 ? type : type != 0 ? 1 : 0, frameType == 3 ? 3 : 2);
                int r0 = 1, r1 = 1;
                if (type == 2)
                {
                    int ep = constants[unit + Av1LrUnit.Ep];
                    Av1SymbolStreamGpu.Bits(sym, slotBase, ref n, (uint)ep, constants[weights + 5]);
                    r0 = constants[TabAt + Av1Tables.SgrParams + ep * 4];
                    r1 = constants[TabAt + Av1Tables.SgrParams + ep * 4 + 2];
                }
                // Wiener: the taps v0 v1 v2 h0 h1 h2 (chroma: no v0 and h0, which are 0); self-guided: the weights its filters need
                int count = type == 1 ? 6 : type == 2 ? 2 : 0;
                for (int i = 0; i < count; i++)
                {
                    int min, max, k, at, to;
                    bool coded;
                    if (type == 1)
                    {
                        int tap = taps + i % 3 * 4;
                        min = constants[tap]; max = constants[tap + 1]; k = constants[tap + 2];
                        at = unit + Av1LrUnit.V0 + i; to = against + i;
                        coded = i % 3 != 0 | plane == 0;
                    }
                    else
                    {
                        min = constants[weights + i * 2]; max = constants[weights + i * 2 + 1]; k = constants[weights + 4];
                        at = unit + Av1LrUnit.Xqd0 + i; to = against + 6 + i;
                        coded = i == 0 ? r0 != 0 : r0 == 0 | r1 != 0;
                    }
                    if (coded) RefSubexpfin(sym, slotBase, ref n, max - min + 1, k, constants[to] - min, constants[at] - min);
                }
            }
        }
    }

    /// <summary>aom_write_primitive_refsubexpfin: <paramref name="value"/> of 0 .. <paramref name="count"/> - 1 by its distance to <paramref name="reference"/>, as one run of raw bits.</summary>
    private static void RefSubexpfin(ArrayView<int> sym, long slotBase, ref int n, int count, int k, int reference, int value)
    {
        bool low = (reference << 1) <= count;
        int r = low ? reference : count - 1 - reference, v = low ? value : count - 1 - value;
        int c = v > (r << 1) ? v : v >= r ? (v - r) << 1 : ((r - v) << 1) - 1;
        uint bits = 0;
        int length = 0, i = 0, mk = 0;
        bool done = false;
        while (!done)
        {
            int b = i != 0 ? k + i - 1 : k, a = 1 << b, rest = count - mk;
            if (rest <= 3 * a)
            {
                // the last range: a truncated binary code of its rest values
                int l = 0;
                for (int x = rest; x != 0; x >>= 1) l++;
                int spare = (1 << l) - rest, w = c - mk;
                bool brief = w < spare;
                if (rest > 1)
                {
                    int take = brief ? l - 1 : l;
                    bits = (bits << take) | (uint)(brief ? w : w + spare);
                    length += take;
                }
                done = true;
            }
            else if (c >= mk + a)
            {
                bits = (bits << 1) | 1u;
                length++;
                i++;
                mk += a;
            }
            else
            {
                bits = (bits << (b + 1)) | (uint)(c - mk);
                length += b + 1;
                done = true;
            }
        }
        Av1SymbolStreamGpu.Bits(sym, slotBase, ref n, bits, length);
    }

    /// <summary>The three planes' coefficients of a block that is not skipped (as the key frame's SymbolizeLeaf: a call site per transform size). Not for 4:2:2 (<see cref="Av1RectangularTransforms"/>).</summary>
    private static void SymbolizeCoefficients(
        ArrayView<int> sym, long slotBase, ref int n, ArrayView<byte> constsByte, ArrayView<ushort> constsUshort,
        ArrayView<int> coefs, int coefBase, ArrayView<byte> levels, int sbCols, int miRow, int miCol, int bsize, bool inter, Av1FrameSeqEncodeParams p,
        int mode, int filterIntra, int lumaType, ArrayView<int> constants)
    {
        bool whole = bsize >= Block16x16, small = bsize < Block8x8;
        int size = whole ? 4 : 2;
        // an intra block's luma tx_type CDF is its mode's, or that of the mode its filter stands for
        int yMode = inter ? 0 : (filterIntra & 1) != 0 ? constants[TabAt + Av1Tables.FimodeToIntradir + (filterIntra >> 1)] : mode;
        // and its transform type IntraPlane's choice (mi TxType, the residual pass's): its symbol in the reduced intra set (DTT4_IDTX, 2)
        int txSym = 1;
        if (!inter)
        {
            for (int k = 0; k < 5; k++)
                if (constants[TabAt + Av1Tables.ExtTxInv + 2 * 16 + k] == lumaType) txSym = k;
        }
        // full chroma has luma's transform sizes, else the next smaller one
        int planes = Planes(p);
        bool full = p.FullChroma != 0;
        for (int plane = 0; plane < (whole ? full ? planes : 1 : 0); plane++)
            Av1FrameSequentialEncodeKernel.SymbolizePlane(sym, slotBase, ref n, constsByte, constsUshort, coefs, coefBase + plane * 256, levels, sbCols,
                miRow, miCol, plane, 2, size, size, p, inter, plane == 0 ? yMode : 0, txSym, named: true);
        int last8 = whole ? full ? 0 : planes - 1 : small ? -1 : full ? planes - 1 : 0;
        for (int plane = whole ? 1 : 0; plane <= last8; plane++)
            Av1FrameSequentialEncodeKernel.SymbolizePlane(sym, slotBase, ref n, constsByte, constsUshort, coefs,
                plane == 0 ? coefBase : whole ? coefBase + 256 + (plane - 1) * 64 : coefBase + plane * 64, levels, sbCols, miRow, miCol, plane, 1, size, size, p, inter,
                plane == 0 ? yMode : 0, txSym, named: true);
        // a 4x4 block's luma, and chroma of an 8x8 block or, with the last of them, of four 4x4 blocks; full chroma: a 4x4 block's own
        int first4 = small ? 0 : whole | full ? 3 : 1, last4 = small & !full & ((miRow & miCol) & 1) == 0 ? 0 : planes - 1;
        for (int plane = first4; plane <= last4; plane++)
        {
            bool own = plane == 0 | full;
            int units = own ? 1 : size;
            Av1FrameSequentialEncodeKernel.SymbolizePlane(sym, slotBase, ref n, constsByte, constsUshort, coefs,
                coefBase + (own ? plane * 64 + (miRow & 1) * 32 + (miCol & 1) * 16 : 64 + (plane - 1) * 16), levels, sbCols,
                own ? miRow : miRow & ~1, own ? miCol : miCol & ~1, plane, 0, units, units, p, inter, plane == 0 ? yMode : 0, txSym, named: true);
        }
    }

    /// <summary>read_delta_qindex and read_delta_lflevel: by how many steps the superblock's quantizer index and filter levels differ from the last one's.</summary>
    private static void SuperblockOf(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, Av1FrameSeqEncodeParams p, int miRow, int miCol)
    {
        bool apart = constants[MetaAt + Av1FrameMeta.DeltaLfMulti] != 0;
        int count = constants[MetaAt + Av1FrameMeta.DeltaLfPresent] == 0 ? 1 : !apart ? 2 : p.Monochrome != 0 ? 3 : 5;
        for (int k = 0; k < count; k++)
        {
            int difference = Av1SuperblockKernels.Difference(constants, p, miRow, miCol, k), size = difference < 0 ? -difference : difference;
            Symbol(sym, slotBase, ref n, k == 0 ? Av1ContextLayout.DeltaQCdf : apart ? Av1ContextLayout.DeltaLfMultiCdf + (k - 1) * 5 : Av1ContextLayout.DeltaLfCdf, size < 3 ? size : 3, 4);
            if (size > 0)
            {
                // from 3 on: how many bits, less one, in three, then those of what is above 2^bits; the sign
                int bits = 0;
                for (int b = 1; b < 8; b++)
                    if (size >= 3 & (size - 1) >> b != 0) bits = b;
                n++;
                sym[slotBase + n] = Av1SymbolStreamGpu.BitsEntry((bits == 0 ? 0 : ((bits - 1) << bits | (size - (1 << bits) - 1)) << 1) | (difference < 0 ? 1 : 0), bits == 0 ? 1 : 3 + bits + 1);
            }
        }
    }

    /// <summary>
    /// segment_id: by how far the block's segment is from the one its neighbours let expect; where the map is coded against the last one, only if it is not what that has there
    /// (seg_id_predicted); nothing where the whole map is the last one.
    /// </summary>
    private static void SegmentOf(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> constants, ArrayView<int> mi, Av1FrameSeqEncodeParams p, int own, bool up, bool left)
    {
        bool says = constants[MetaAt + Av1FrameMeta.SegUpdateMap] != 0;
        if (says & constants[MetaAt + Av1FrameMeta.SegTemporalUpdate] != 0)
        {
            int expected = (mi[own + Av1SegmentKernels.OfLast] >> 1) & 1;
            Bool(sym, slotBase, ref n, Av1ContextLayout.SegPredCdf + Av1SegmentKernels.ExpectedContext(mi, p, own, up, left) * 3, expected);
            says = expected == 0;
        }
        if (says)
        {
            int predicted = Av1SegmentKernels.Predicted(mi, p, own, up, left, out int context);
            Symbol(sym, slotBase, ref n, Av1ContextLayout.SegSpatialPredSegCdf + context * 9,
                Av1SegmentKernels.Coded(mi[own + Av1Mi.Segment], predicted, constants[MetaAt + Av1FrameMeta.LastActiveSegId] + 1), 8);
        }
    }

    /// <summary>
    /// inter_frame_mode_info. An intra block: skip, is_inter, y_mode and uv_mode with their angles or CFL's alphas, its palettes and the filter intra mode where they are enabled. A
    /// block on LAST_FRAME, GOLDEN_FRAME or ALTREF_FRAME, or on the first and one of the others: skip, is_inter, where a frame has both comp_inter, single_ref_p1 / p3 / p4 or p5 or comp_ref_type and uni_comp_ref / p1 / p2, new_mv, then drl_mode and the vector
    /// (NEWMV), or zero_mv, ref_mv and NEARMV's drl_mode, or compound_mode, drl_mode and the new vectors; its filter, where every block has one of its own. Nothing else is coded, but for the CDEF index of a unit's first block that is not skipped: no segmentation or delta q;
    /// TX_MODE_LARGEST; SIMPLE motion.
    /// </summary>
    private static void SymbolizeInterBlock(
        ArrayView<int> sym, long slotBase, ref int n,
        ArrayView<int> constants, ArrayView<int> mi, ArrayView<int> loc,
        int miRow, int miCol, int bsize, int w4, int h4, Av1FrameSeqEncodeParams p, int keyFrame)
    {
        bool up = miRow > p.TileMiRowStart, left = miCol > p.TileMiColStart;
        int a = up ? ((miRow - 1) * p.FrameMiCols + miCol) * Av1Mi.Stride : -1;
        int l = left ? (miRow * p.FrameMiCols + miCol - 1) * Av1Mi.Stride : -1;

        int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        bool segments = constants[MetaAt + Av1FrameMeta.SegEnabled] != 0, first = constants[MetaAt + Av1FrameMeta.SegIdPreSkip] != 0;
        // a superblock's first block says its quantizer and filter levels, unless it is all of it and skipped
        bool says = constants[MetaAt + Av1FrameMeta.DeltaQPresent] != 0 & ((miRow | miCol) & 15) == 0 & (bsize != Block64x64 | mi[own + Av1Mi.Skip] == 0);
        if (segments & first) SegmentOf(sym, slotBase, ref n, constants, mi, p, own, up, left);
        // what the segment gives its blocks, they do not say: 1: their reference, 2: no coefficients, 4: no vector (GLOBALMV)
        int given = segments ? constants[MetaAt + Av1FrameMeta.SegFeatureMask + mi[own + Av1Mi.Segment]] >> 5 : 0;
        if (constants[MetaAt + Av1FrameMeta.SkipModeFlag] != 0 & keyFrame == 0 & w4 > 1 & h4 > 1 & given == 0)
        {
            // skip_mode: both references, both nearest vectors, the regular filter and no coefficients, all in this one flag
            Bool(sym, slotBase, ref n, Av1ContextLayout.SkipModeCdfs + ((a >= 0 ? mi[a + Av1Mi.SkipMode] : 0) + (l >= 0 ? mi[l + Av1Mi.SkipMode] : 0)) * 3, mi[own + Av1Mi.SkipMode]);
            if (mi[own + Av1Mi.SkipMode] != 0)
            {
                if (says) SuperblockOf(sym, slotBase, ref n, constants, p, miRow, miCol);
                return;
            }
        }
        int skipCtx = (a >= 0 ? mi[a + Av1Mi.Skip] : 0) + (l >= 0 ? mi[l + Av1Mi.Skip] : 0);
        if ((given & 2) == 0) Bool(sym, slotBase, ref n, Av1ContextLayout.SkipTxfmCdfs + skipCtx * 3, mi[own + Av1Mi.Skip]);
        if (segments & !first & mi[own + Av1Mi.Skip] == 0) SegmentOf(sym, slotBase, ref n, constants, mi, p, own, up, left);   // of a skipped block a decoder takes the one it predicts
        int cdefBits = constants[MetaAt + Av1FrameMeta.CdefBits], cdefCode = mi[own + Av1Mi.CdefCode];
        if (cdefBits != 0 & cdefCode != 0)
        {
            // cdef_idx, on the first block of a 64x64 unit that is not skipped
            n++;
            sym[slotBase + n] = Av1SymbolStreamGpu.BitsEntry(cdefCode - 1, cdefBits);
        }
        if (says) SuperblockOf(sym, slotBase, ref n, constants, p, miRow, miCol);
        bool intra = mi[own + Av1Mi.RefFrame] == 0;
        // a key frame (intra_frame_mode_info) codes no is_inter, and its y mode with the above / left modes' contexts (DC outside the tile)
        if (keyFrame == 0 & (given & 5) == 0)
            Bool(sym, slotBase, ref n, Av1ContextLayout.IntraInterCdf + Av1ParseKernels.IntraInterCtx(mi, a, l) * 3, intra ? 0 : 1);
        if (intra)
        {
            int yMode = mi[own + Av1Mi.YMode];
            int aCtx = constants[TabAt + Av1Tables.IntraModeContext + (a >= 0 ? mi[a + Av1Mi.YMode] : DcPred)];
            int lCtx = constants[TabAt + Av1Tables.IntraModeContext + (l >= 0 ? mi[l + Av1Mi.YMode] : DcPred)];
            Symbol(sym, slotBase, ref n, keyFrame != 0 ? Av1ContextLayout.KfYCdf + (aCtx * 5 + lCtx) * 14
                : Av1ContextLayout.YModeCdf + constants[TabAt + Av1Tables.SizeGroupLookup + bsize] * 14, yMode, 13);
            // a directional mode's angle_delta_y / _uv (blocks of 8x8 and up): delta + 3, as IntraPlane keeps them
            int angles = mi[own + Av1Mi.AngleDelta];
            if (bsize >= Block8x8 && yMode >= VPred && yMode <= D67Pred) Symbol(sym, slotBase, ref n, Av1ContextLayout.AngleDeltaCdf + (yMode - VPred) * 8, angles & 15, 7);
            bool chroma = p.Monochrome == 0 & HasChroma(p, bsize, miRow, miCol);
            int uvMode = chroma ? mi[own + Av1Mi.UvMode] : DcPred;
            // CFL is allowed up to 32x32, in a lossless frame for chroma blocks of 4x4; the mode has other probabilities where it is not
            bool cfl4x4 = p.BaseQIndex != 0 | bsize == Block4x4 | (bsize == Block8x8 & SsY(p, 1) != 0);
            if (chroma) Symbol(sym, slotBase, ref n, Av1ContextLayout.UvModeCdf + ((cfl4x4 ? 13 : 0) + yMode) * 15, uvMode, cfl4x4 ? 14 : 13);
            if (uvMode == UvCflPred)
            {
                // read_cfl_alphas inverted: the joint sign, then U's and V's index, each in the context of both signs
                int cfl = mi[own + Av1Mi.Cfl], joint = cfl >> 8;
                Symbol(sym, slotBase, ref n, Av1ContextLayout.CflSignCdf, joint, 8);
                int signU = (joint + 1) / 3, signV = (joint + 1) % 3;
                for (int uv = signU != 0 ? 0 : 1; uv < (signV != 0 ? 2 : 1); uv++)
                {
                    int sgn = uv == 0 ? signU : signV, other = uv == 0 ? signV : signU;
                    Symbol(sym, slotBase, ref n, Av1ContextLayout.CflAlphaCdf + ((sgn - 1) * 3 + other) * 17, uv == 0 ? (cfl & 255) >> 4 : cfl & 15, 16);
                }
            }
            if (bsize >= Block8x8 && uvMode >= VPred && uvMode <= D67Pred) Symbol(sym, slotBase, ref n, Av1ContextLayout.AngleDeltaCdf + (uvMode - VPred) * 8, angles >> 4, 7);
            bool palettes = constants[MetaAt + Av1FrameMeta.AllowScreenContentTools] != 0 & bsize >= Block8x8;
            if (palettes) Av1PaletteKernels.SymbolizeModes(sym, slotBase, ref n, mi, loc.SubView(LocInts, Av1PaletteKernels.LocInts), own, a, l, miRow, bsize, chroma, p);
            // read_filter_intra_mode_info: allowed for DC_PRED up to 32x32, without a luma palette
            if (yMode == DcPred && constants[MetaAt + Av1FrameMeta.EnableFilterIntra] != 0 && (mi[own + Av1Mi.PaletteSize] & 255) == 0)
            {
                int filter = mi[own + Av1Mi.FilterIntra];
                Bool(sym, slotBase, ref n, Av1ContextLayout.FilterIntraCdfs + bsize * 3, filter & 1);
                if ((filter & 1) != 0) Symbol(sym, slotBase, ref n, Av1ContextLayout.FilterIntraModeCdf, filter >> 1, FilterIntraModes);
            }
            if (palettes)
                Av1PaletteKernels.SymbolizeMaps(sym, slotBase, ref n, mi, loc.SubView(LocInts, Av1PaletteKernels.LocInts), constants.SubView(TabAt, constants.IntLength - TabAt), own, bsize, p);
            return;
        }

        int reference = mi[own + Av1Mi.RefFrame], second = mi[own + Av1Mi.RefFrame1];
        bool narrow = w4 == 1 | h4 == 1;
        if (given == 0) References<Av1EverySymbol>(sym, slotBase, ref n, constants, mi, loc, a, l, reference, second, !narrow);

        // new_mv (0: NEWMV), zero_mv (0: GLOBALMV), in the mode context of the MV stack search
        int count = FindStack(constants, mi, loc, miRow, miCol, bsize, w4, h4, Av1MvRef.RefFrameType(reference, second), p, out int modeCtx);
        if ((given & 6) == 0) InterMode<Av1EverySymbol>(sym, slotBase, ref n, loc, count, modeCtx, mi[own + Av1Mi.YMode], mi[own + Av1Mi.RefMvIdx], mi[own + Av1Mi.Mv0], mi[own + Av1Mi.Mv1],
            constants[MetaAt + Av1FrameMeta.AllowHp] != 0);
        if (!narrow & !Av1GlobalMotionKernels.IsGlobal(mi, own, p)) MotionAndMask<Av1EverySymbol>(sym, slotBase, ref n, constants, mi, p, miRow, miCol, a, l, bsize, w4, h4, reference, second, (mi[own + Av1WarpKernels.MayWarp] & 1) != 0, mi[own + Av1Mi.MotionMode],
            mi[own + Av1Mi.CompIdx], mi[own + Av1Mi.CompType]);
        // read_mb_interp_filter: not for warped blocks, nor for GLOBALMV, GLOBAL_GLOBALMV of a block that is not below 8x8 (is_nontrans_global_motion: the picture stands still, or has a model)
        if (narrow | mi[own + Av1Mi.YMode] != GlobalMvMode & mi[own + Av1Mi.YMode] != GlobalGlobalMvMode & mi[own + Av1Mi.MotionMode] != Av1WarpKernels.Warped)
            Filters<Av1EverySymbol>(sym, slotBase, ref n, constants, mi, a, l, reference, second, mi[own + Av1Mi.InterpFilter]);
    }

    /// <summary>
    /// The references of an inter block (ref_frames): <paramref name="reference"/>, and with <paramref name="second"/> above 0 that one too. <paramref name="mi"/>: its neighbours, at
    /// <paramref name="a"/> above and <paramref name="l"/> to the left (-1: none in the tile). <typeparamref name="TSink"/> writes the symbols or adds up their prices. <paramref name="mayPair"/>
    /// false: a block with a side of 4 pixels, which has one reference and does not say so (is_comp_ref_allowed).
    /// </summary>
    internal static void References<TSink>(ArrayView<int> to, long at, ref int n, ArrayView<int> constants, ArrayView<int> mi, ArrayView<int> loc, int a, int l, int reference, int second,
        bool mayPair = true)
        where TSink : struct, IAv1CoefficientSink
    {
        // single_ref_p1, p3, p4 = 0: LAST_FRAME; p1 = 0, p3, p5 = 1: GOLDEN_FRAME; p1, p2 = 1: ALTREF_FRAME (contexts: the neighbours' reference counts)
        int older = reference == OlderFrame ? 1 : 0, ahead = reference == AheadFrame ? 1 : 0;
        int cnt = Av1MvRef.Ints;
        for (int i = 0; i < 8; i++) loc[cnt + i] = 0;
        Av1ParseKernels.AddOne(loc, cnt, mi, a);
        Av1ParseKernels.AddOne(loc, cnt, mi, l);
        int last12 = loc[cnt + 1] + loc[cnt + 2], last34 = loc[cnt + 3] + loc[cnt + 4];
        int backward = loc[cnt + 5] + loc[cnt + 6] + loc[cnt + 7];
        bool pair = second > 0;
        if (constants[MetaAt + Av1FrameMeta.ReferenceMode] != 0 & mayPair) Say<TSink>(to, at, ref n, Av1ContextLayout.CompInterCdf + Av1ParseKernels.ReferenceModeCtx(mi, a, l) * 3, pair ? 1 : 0, 2);
        int all = Av1ParseKernels.CountCtx(last12 + last34, backward), last = Av1ParseKernels.CountCtx(loc[cnt + 1], loc[cnt + 2]);
        int farthest = Av1ParseKernels.CountCtx(loc[cnt + 5] + loc[cnt + 6], loc[cnt + 7]);   // ALTREF against the two before it
        if (pair & second == AheadFrame)
        {
            // comp_ref_type BIDIR, then not LAST3 and GOLDEN, not LAST2, not BWDREF and ALTREF2: LAST_FRAME and ALTREF_FRAME
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompRefTypeCdf + Av1ParseKernels.CompRefTypeCtx(mi, a, l) * 3, 1, 2);
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompRefCdf + (Av1ParseKernels.CountCtx(last12, last34) * 3 + 0) * 3, 0, 2);
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompRefCdf + (last * 3 + 1) * 3, 0, 2);
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompBwdrefCdf + (farthest * 2 + 0) * 3, 1, 2);
        }
        else if (pair)
        {
            // comp_ref_type UNIDIR, then not BWDREF and ALTREF, not LAST2, not LAST3: LAST_FRAME and GOLDEN_FRAME
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompRefTypeCdf + Av1ParseKernels.CompRefTypeCtx(mi, a, l) * 3, 0, 2);
            Say<TSink>(to, at, ref n, Av1ContextLayout.UniCompRefCdf + (all * 3 + 0) * 3, 0, 2);
            Say<TSink>(to, at, ref n, Av1ContextLayout.UniCompRefCdf + (Av1ParseKernels.CountCtx(loc[cnt + 2], last34) * 3 + 1) * 3, 1, 2);
            Say<TSink>(to, at, ref n, Av1ContextLayout.UniCompRefCdf + (Av1ParseKernels.CountCtx(loc[cnt + 3], loc[cnt + 4]) * 3 + 2) * 3, 1, 2);
        }
        else
        {
            SingleRef<TSink>(to, at, ref n, all, 0, ahead);
            SingleRef<TSink>(to, at, ref n, ahead != 0 ? farthest : Av1ParseKernels.CountCtx(last12, last34), 2 - ahead, older | ahead);
            if (ahead == 0) SingleRef<TSink>(to, at, ref n, older != 0 ? Av1ParseKernels.CountCtx(loc[cnt + 3], loc[cnt + 4]) : last, 3 + older, older);
        }
    }

    /// <summary>
    /// What an inter block says after its vectors: its motion mode <paramref name="motion"/> where it may have one (<paramref name="mayWarp"/>: a neighbour gives a sample for a model), or how its
    /// two references come together (<paramref name="compIdx"/>, <paramref name="mask"/>: <see cref="Av1Mi.CompIdx"/> and <see cref="Av1Mi.CompType"/>). <paramref name="tile"/>: the
    /// parameters of its tile. The rest as in <see cref="References"/>.
    /// </summary>
    internal static void MotionAndMask<TSink>(ArrayView<int> to, long at, ref int n, ArrayView<int> constants, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int a, int l,
        int bsize, int w4, int h4, int reference, int second, bool mayWarp, int motion, int compIdx, int mask) where TSink : struct, IAv1CoefficientSink
    {
        bool pair = second > 0;
        // read_motion_mode: use_obmc, or, where the frame allows warped motion and a neighbour gives a sample for a model, one of three
        if (constants[MetaAt + Av1FrameMeta.SwitchableMotionMode] != 0 & !pair)
            if (Av1OverlapKernels.HasNeighbour(mi, tile, miRow, miCol, w4, h4, tile.TileMiRowStart, tile.TileMiColStart))
            {
                bool three = constants[MetaAt + Av1FrameMeta.AllowWarpedMotion] != 0 & mayWarp;
                Say<TSink>(to, at, ref n, three ? Av1ContextLayout.MotionModeCdf + bsize * 4 : Av1ContextLayout.ObmcCdf + bsize * 3, motion, three ? 3 : 2);
            }
        // read_compound_type: comp_group_idx, 1 where the two have a mask, and which; else compound_idx, 0 where they are weighted by their distance
        bool masked = pair & compIdx == Av1MaskKernels.Masked;
        if (constants[MetaAt + Av1FrameMeta.EnableMaskedCompound] != 0 & pair)
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompGroupIdxCdf + Av1ParseKernels.CompGroupIdxCtx(mi, a, l) * 3, masked ? 1 : 0, 2);
        if (masked)
        {
            bool wedge = (mask & 15) == Av1MaskKernels.Wedge;
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompoundTypeCdf + bsize * 3, wedge ? 0 : 1, 2);
            if (wedge) Say<TSink>(to, at, ref n, Av1ContextLayout.WedgeIdxCdf + bsize * 17, (mask >> 4) & 15, 16);
            default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.BitsEntry((mask >> (wedge ? 8 : 9)) & 1, 1));   // wedge_sign, mask_type
        }
        else if (constants[MetaAt + Av1FrameMeta.EnableDistWtd] != 0 & pair)
            Say<TSink>(to, at, ref n, Av1ContextLayout.CompoundIndexCdf + Av1ParseKernels.CompIndexCtx(constants, MetaAt, mi, a, l, reference, second) * 3, compIdx, 2);
    }

    /// <summary>
    /// The filter an inter block says it has, where every block of the frame does: with enable_dual_filter the vertical one, then the horizontal one (<paramref name="filters"/>: 16 bits each). The rest
    /// as in <see cref="References"/>.
    /// </summary>
    internal static void Filters<TSink>(ArrayView<int> to, long at, ref int n, ArrayView<int> constants, ArrayView<int> mi, int a, int l, int reference, int second, int filters)
        where TSink : struct, IAv1CoefficientSink
    {
        if (constants[MetaAt + Av1FrameMeta.InterpFilterFrame] == SwitchableFilter)
            for (int dir = 0; dir <= constants[MetaAt + Av1FrameMeta.EnableDualFilter]; dir++)
                Say<TSink>(to, at, ref n, Av1ContextLayout.SwitchableInterpCdf + Av1ParseKernels.InterpCtx(mi, a, l, reference, second, dir) * 4, (filters >> (dir * 16)) & 0xFFFF, BlockFilters);
    }

    /// <summary>A symbol of <paramref name="nsyms"/> with the CDF at <paramref name="cdf"/> of the context layout, for either sink.</summary>
    private static void Say<TSink>(ArrayView<int> to, long at, ref int n, int cdf, int value, int nsyms) where TSink : struct, IAv1CoefficientSink
        => default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(value, cdf, nsyms));

    /// <summary>
    /// An inter block's mode and vector, read_inter_mode, read_drl_idx and read_mv inverted, with the vector stack in <paramref name="loc"/> (<paramref name="count"/>
    /// entries). NEWMV codes its vector against entry <paramref name="refMvIdx"/> (0 to 2), NEARMV takes entry 1 + <paramref name="refMvIdx"/>; without a
    /// stack both have the two-entry list. A block with two references (<paramref name="mode"/> from NEAREST_NEARESTMV on; its second vector is <paramref name="mv1"/>) has one symbol
    /// for what each vector is, and an entry of the stack has two. <paramref name="highPrecision"/>: the frame's vectors have eighths of a pixel. <typeparamref name="TSink"/> writes the
    /// symbols or adds up their prices.
    /// </summary>
    internal static void InterMode<TSink>(ArrayView<int> to, long at, ref int n, ArrayView<int> loc, int count, int modeContext, int mode, int refMvIdx, int mv, int mv1, bool highPrecision)
        where TSink : struct, IAv1CoefficientSink
    {
        bool pair = mode >= NearestNearestMvMode, isNew = mode == NewMvMode | mode == NewNewMvMode;
        bool near = mode == NearMvMode | mode == NearNearMvMode | mode == NearNewMvMode | mode == NewNearMvMode;
        int ctx = Av1MvRef.ModeContextAnalyzer(modeContext, pair ? OlderFrame : NoneFrame);
        default(TSink).Put(to, at, ref n, 0, pair ? Av1SymbolStreamGpu.NamedEntry(mode - NearestNearestMvMode, Av1ContextLayout.InterCompoundModeCdf + ctx * 9, 8)
            : Av1SymbolStreamGpu.NamedEntry(isNew ? 0 : 1, Av1ContextLayout.NewmvCdf + (ctx & 7) * 3, 2));
        if (!isNew & !pair)
        {
            default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(mode == GlobalMvMode ? 0 : 1, Av1ContextLayout.ZeromvCdf + ((ctx >> 3) & 1) * 3, 2));
            if (mode != GlobalMvMode)
                default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(mode == NearestMvMode ? 0 : 1, Av1ContextLayout.RefmvCdf + ((ctx >> 4) & 15) * 3, 2));
        }
        // one drl_mode for each entry it passes, and one for that it takes, while the stack has another
        int first = isNew ? 0 : 1, end = isNew | near ? first + 2 : first;
        bool more = true;
        for (int k = first; k < end; k++)
            if (more & count > k + 1)
            {
                more = refMvIdx > k - first;
                default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(more ? 1 : 0, Av1ContextLayout.DrlCdf + Av1MvRef.DrlCtx(loc, 0, k) * 3, 2));
            }
        // the new vectors, each against its half of the stack's entry; runtime bounds: one call site
        bool new0 = isNew | mode == NewNearestMvMode | mode == NewNearMvMode, new1 = mode == NewNewMvMode | mode == NearestNewMvMode | mode == NearNewMvMode;
        int entry = isNew ? refMvIdx : near ? 1 + refMvIdx : 0;
        for (int k = new0 ? 0 : 1; k < (new1 ? 2 : 1); k++)
        {
            int refMv = pair | count > 1 ? loc[(k == 0 ? Av1MvRef.SThis : Av1MvRef.SComp) + entry] : Av1Mv.Lower(loc[Av1MvRef.SCompList], highPrecision, false), own = k == 0 ? mv : mv1;
            MvDifference<TSink>(to, at, ref n, Av1Mv.Row(own) - Av1Mv.Row(refMv), Av1Mv.Col(own) - Av1Mv.Col(refMv), highPrecision);
        }
    }

    /// <summary>The decoder's MV stack search (Av1MvRef.Find) for a block of the encoder's grid, for its references (Av1MvRef.RefFrameType): the stack and the two-entry list in <paramref name="loc"/>.</summary>
    internal static int FindStack(ArrayView<int> constants, ArrayView<int> mi, ArrayView<int> loc, int miRow, int miCol, int bsize, int w4, int h4, int referenceType,
        Av1FrameSeqEncodeParams tile, out int modeContext)
    {
        var blk = new Av1MvRef.Block
        {
            MiRow = miRow, MiCol = miCol, W4 = w4, H4 = h4, Bsize = bsize, Partition = Av1LargePartitionKernels.BesideTall(mi, tile, miRow, miCol, bsize, w4, h4),
            TileRowStart = tile.TileMiRowStart, TileRowEnd = tile.TileMiRowEnd,
            TileColStart = tile.TileMiColStart, TileColEnd = tile.TileMiColEnd,
            Up = miRow > tile.TileMiRowStart, Left = miCol > tile.TileMiColStart,
        };
        return Av1MvRef.Find(constants.SubView(MetaAt, constants.IntLength - MetaAt), mi, constants.SubView(TabAt, constants.IntLength - TabAt), ref blk,
            referenceType, loc, 0, out modeContext);
    }

    /// <summary>
    /// Mode pass: thread = one 8x8 unit (raster, half the mode-info grid each way). For a block that starts in it, or each of the narrow ones, it writes the block's
    /// mode to the place of its first cell in <paramref name="modes"/>, its ref_mv_idx &lt;&lt; 8, and 1 &lt;&lt; 16 where the frame has skip_mode and that says all of the block: the cheapest that gives its vector, with the probabilities the frame starts from
    /// (<paramref name="prices"/>, Av1LargeTransformKernels.PricesLength). The grid's modes are still ModeInfoKernel's: the stack's vectors do not depend
    /// on them, the contexts may differ from those it is coded with. <paramref name="predictors"/>: the most entries of the stack a mode may choose from.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ModeKernel(Index1D i, ArrayView<int> constants, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> modes, ArrayView<int> scratch,
        Av1FrameSeqEncodeParams p, int start, int predictors)
    {
        int unit = start + i, cols = p.FrameMiCols >> 1;
        if (unit >= cols * (p.FrameMiRows >> 1)) return;
        int row8 = unit / cols, col8 = unit - row8 * cols;
        for (int k = 0; k < (p.Narrow != 0 ? 4 : 1); k++)
        {
            int miRow = row8 * 2 + (k >> 1), miCol = col8 * 2 + (k & 1), cell = miRow * p.FrameMiCols + miCol, own = cell * Av1Mi.Stride;
            // (inside of a block there is nothing to do, and an intra block has its mode)
            if (mi[own + Av1Mi.Origin] == ((miRow << 16) | miCol) & mi[own + Av1Mi.RefFrame] > 0)
            {
                int mode = mi[own + Av1Mi.YMode];   // GLOBALMV, where the block's segment stands still, or it moves as the picture does
                if (mi[own + Av1SegmentKernels.Rule] != Av1SegmentKernels.StandsStill & !Av1GlobalMotionKernels.IsGlobal(mi, own, p))
                    mode = ModeOf(constants, prices, mi, scratch.SubView((long)(int)i * LocInts, LocInts), p, miRow, miCol, predictors);
                modes[cell] = mode;
            }
        }
    }

    /// <summary>The mode of the inter block at (<paramref name="miRow"/>, <paramref name="miCol"/>), as <see cref="ModeKernel"/> writes it.</summary>
    private static int ModeOf(ArrayView<int> constants, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> loc, Av1FrameSeqEncodeParams p, int miRow, int miCol, int predictors)
    {
        int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        SlotOf(p, miRow, miCol, 0, out var tile, out _);
        int bsize = mi[own + Av1Mi.BSize] - 1, reference = mi[own + Av1Mi.RefFrame], second = mi[own + Av1Mi.RefFrame1];
        UnitsOf(bsize, out int w4, out int h4);
        int count = FindStack(constants, mi, loc, miRow, miCol, bsize, w4, h4, Av1MvRef.RefFrameType(reference, second), tile, out int modeContext);
        int mv = mi[own + Av1Mi.Mv0], mv1 = mi[own + Av1Mi.Mv1];
        bool pair = second > 0;
        bool highPrecision = constants[MetaAt + Av1FrameMeta.AllowHp] != 0;
        int filterPrice = 0;   // of every mode but GLOBALMV
        // skip_mode, where both vectors are the nearest ones too: one flag, less than any mode's symbols. It stands for one pair of references, whose second is the flag's value here
        bool switchable = constants[MetaAt + Av1FrameMeta.InterpFilterFrame] == SwitchableFilter;
        bool skips = pair & second == constants[MetaAt + Av1FrameMeta.SkipModeFlag] & mi[own + Av1Mi.Skip] != 0 & (!switchable | mi[own + Av1Mi.InterpFilter] == 0)
            & mi[own + Av1Mi.CompIdx] == 1;   // the mean
        if (switchable & w4 > 1 & h4 > 1)   // (a narrow block says it with any mode)
        {
            int a = miRow > tile.TileMiRowStart ? own - p.FrameMiCols * Av1Mi.Stride : -1, l = miCol > tile.TileMiColStart ? own - Av1Mi.Stride : -1;
            Filters<Av1SymbolPrice>(prices, 0, ref filterPrice, constants, mi, a, l, reference, second, mi[own + Av1Mi.InterpFilter]);
        }
        CheapestMode(prices, loc, count, modeContext, pair, mv, mv1, highPrecision, predictors, filterPrice, skips,
            Av1GlobalMotionKernels.VectorOf(constants, p, mi[own + Av1Mi.RefFrame], mi[own + Av1Mi.RefFrame1], bsize, w4, h4, miRow, miCol), false, out int cheapest);
        return cheapest;
    }

    /// <summary>
    /// The price of the cheapest mode that gives a block its vectors <paramref name="mv"/> and, with two references (<paramref name="pair"/>), <paramref name="mv1"/>, with the stack in
    /// <paramref name="loc"/> (<paramref name="count"/> entries): <paramref name="chosen"/>, as <see cref="ModeKernel"/> writes it. <paramref name="filterPrice"/>: what the block's filter costs,
    /// which GLOBALMV does not say; <paramref name="skips"/>: skip_mode may say it all; <paramref name="global"/>: the vector that GLOBALMV gives (Av1GlobalMotionKernels.VectorOf),
    /// <paramref name="onlyGlobal"/>: the block has that mode.
    /// </summary>
    internal static int CheapestMode(ArrayView<int> prices, ArrayView<int> loc, int count, int modeContext, bool pair, int mv, int mv1, bool highPrecision, int predictors, int filterPrice,
        bool skips, int global, bool onlyGlobal, out int chosen)
    {
        int nearest = Av1Mv.Lower(loc[Av1MvRef.SCompList], highPrecision, false), near = Av1Mv.Lower(loc[Av1MvRef.SCompList + 1], highPrecision, false);
        chosen = pair ? NewNewMvMode : NewMvMode;
        int best = int.MaxValue;
        // NEARESTMV, GLOBALMV, then NEARMV and NEWMV with each entry; of two references both nearest, either or both of them new or the global ones, then the same with near ones and
        // each entry. One call site, for the size of the shader
        int plain = pair ? 4 : 2;
        for (int candidate = 0; candidate < plain * (1 + predictors); candidate++)
        {
            int index, mode;
            bool gives;   // the vectors
            if (pair)
            {
                int kind = candidate & 3;
                index = candidate < 4 ? 0 : (candidate >> 2) - 1;
                mode = candidate < 4 ? kind == 0 ? NearestNearestMvMode : kind == 1 ? NearestNewMvMode : kind == 2 ? NewNearestMvMode : GlobalGlobalMvMode
                    : kind == 0 ? NearNearMvMode : kind == 1 ? NearNewMvMode : kind == 2 ? NewNearMvMode : NewNewMvMode;
                int entry = candidate < 4 ? 0 : mode == NewNewMvMode ? index : index + 1;
                bool first = Av1Mv.Lower(loc[Av1MvRef.SThis + entry], highPrecision, false) == mv, other = Av1Mv.Lower(loc[Av1MvRef.SComp + entry], highPrecision, false) == mv1;
                gives = count > entry & (kind == 0 ? first & other : kind == 1 ? first : kind == 2 ? other : candidate >= 4 | (mv | mv1 | global) == 0);
            }
            else
            {
                index = candidate < 2 ? 0 : (candidate - 2) >> 1;
                mode = candidate == 0 ? NearestMvMode : candidate == 1 ? GlobalMvMode : (candidate & 1) == 0 ? NearMvMode : NewMvMode;
                int entry = mode == NearMvMode ? index + 1 : index;   // of the stack; without one, both modes have the list
                int vector = mode == NearestMvMode ? nearest : mode == GlobalMvMode ? global : mode == NewMvMode ? mv : index == 0 ? near : loc[Av1MvRef.SThis + entry];
                gives = onlyGlobal ? mode == GlobalMvMode : vector == mv & (index == 0 | count > entry);
            }
            if (gives)
            {
                int price = mode == GlobalMvMode | mode == GlobalGlobalMvMode ? 0 : filterPrice;
                InterMode<Av1SymbolPrice>(prices, 0, ref price, loc, count, modeContext, mode, index, mv, mv1, highPrecision);
                bool flag = skips & mode == NearestNearestMvMode;
                if (flag) price = 0;
                if (price < best) { best = price; chosen = mode | index << 8 | (flag ? 1 << 16 : 0); }
            }
        }
        return best;
    }

    /// <summary>One thread per mode-info cell: its block's mode from <see cref="ModeKernel"/>.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ApplyModesKernel(Index1D i, ArrayView<int> mi, ArrayView<int> modes, Av1FrameSeqEncodeParams p)
    {
        int m = i * Av1Mi.Stride, origin = mi[m + Av1Mi.Origin];
        if (mi[m + Av1Mi.RefFrame] == 0) return;   // an intra block has its mode, and four 4x4 blocks have one each
        int mode = modes[(origin >> 16) * p.FrameMiCols + (origin & 0xFFFF)];
        mi[m + Av1Mi.YMode] = mode & 255;
        mi[m + Av1Mi.RefMvIdx] = (mode >> 8) & 255;
        mi[m + Av1Mi.SkipMode] = mode >> 16;
    }

    /// <summary>One thread per mode-info cell: <paramref name="count"/>[0] gets the cells of blocks with skip_mode.</summary>
    public static void CountSkipModesKernel(Index1D i, ArrayView<int> mi, ArrayView<int> count)
    {
        if (mi[i * Av1Mi.Stride + Av1Mi.SkipMode] != 0) Atomic.Add(ref count[0], 1);
    }

    /// <summary>
    /// read_mv inverted: the joint, then per nonzero component (row, then column) the sign, class, integer bits, the
    /// quarter-pel fraction and, with <paramref name="highPrecision"/>, the bit of the eighths. Without it differences are even, and that bit is the 1 the
    /// decoder assumes.
    /// </summary>
    internal static void MvDifference<TSink>(ArrayView<int> to, long at, ref int n, int diffRow, int diffCol, bool highPrecision) where TSink : struct, IAv1CoefficientSink
    {
        int joint = (diffCol != 0 ? 1 : 0) | (diffRow != 0 ? 2 : 0);
        default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(joint, Av1ContextLayout.NmvcJointsCdf, 4));
        for (int comp = joint >= 2 ? 0 : 1; comp < ((joint & 1) != 0 ? 2 : 1); comp++)
        {
            int b = comp == 0 ? 0 : Av1ContextLayout.NmvcC1ClassesCdf - Av1ContextLayout.NmvcC0ClassesCdf;
            int v = comp == 0 ? diffRow : diffCol;
            int offset = (v < 0 ? -v : v) - 1;
            // class 0: offsets 0 .. 15; class c: 2 << (c + 2) .. (2 << (c + 3)) - 1
            int mvClass = offset < 16 ? 0 : 28 - System.Numerics.BitOperations.LeadingZeroCount((uint)offset);
            int d = offset - (mvClass == 0 ? 0 : 2 << (mvClass + 2));
            int integer = d >> 3, fraction = (d >> 1) & 3;
            default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(v < 0 ? 1 : 0, Av1ContextLayout.NmvcC0SignCdf + b, 2));
            default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(mvClass, Av1ContextLayout.NmvcC0ClassesCdf + b, 11));
            if (mvClass == 0) default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(integer, Av1ContextLayout.NmvcC0Class0Cdf + b, 2));
            else
                for (int i = 0; i < mvClass; i++)
                    default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry((integer >> i) & 1, Av1ContextLayout.NmvcC0BitsCdf + b + i * 3, 2));
            default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(fraction, b + (mvClass == 0 ? Av1ContextLayout.NmvcC0Class0FpCdf + integer * 5 : Av1ContextLayout.NmvcC0FpCdf), 4));
            if (highPrecision)
                default(TSink).Put(to, at, ref n, 0, Av1SymbolStreamGpu.NamedEntry(d & 1, b + (mvClass == 0 ? Av1ContextLayout.NmvcC0Class0HpCdf : Av1ContextLayout.NmvcC0HpCdf), 2));
        }
    }

    /// <summary>single_ref_p(pos + 1).</summary>
    private static void SingleRef<TSink>(ArrayView<int> to, long at, ref int n, int ctx, int pos, int value) where TSink : struct, IAv1CoefficientSink
        => Say<TSink>(to, at, ref n, Av1ContextLayout.SingleRefCdf + (ctx * 6 + pos) * 3, value, 2);

    /// <summary>A two-valued symbol with the CDF at <paramref name="cdf"/> of the context layout.</summary>
    private static void Bool(ArrayView<int> sym, long slotBase, ref int n, int cdf, int value)
        => Symbol(sym, slotBase, ref n, cdf, value, 2);

    /// <summary>A symbol of <paramref name="nsyms"/> with the CDF at <paramref name="cdf"/> of the context layout.</summary>
    private static void Symbol(ArrayView<int> sym, long slotBase, ref int n, int cdf, int value, int nsyms)
        => Av1SymbolStreamGpu.Named(sym, slotBase, ref n, value, cdf, nsyms);
}

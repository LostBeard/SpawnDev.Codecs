// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 inter blocks of 32x32 and 64x64 with coefficients: TX_32X32 and TX_64X64 for luma, half of that for chroma. With full chroma (4:4:4)
// only those of 32x32, TX_32X32 in every plane: there is no chroma transform of 64 points, a block of 64x64 would have four of 32 in each plane.
// With 4:2:2 they are those too: TX_32X32 for luma, TX_16X32 for chroma (a block of 64x64 would have two of 32x32).
// 64x64 blocks without coefficients are there all the same (Av1InterEncodeKernels.MergeKernel).
// (Plans/PLAN-Encoders-Full-Coverage.md, M7e-3 c). They come after the inter blocks' residual pass (four quarters with one vector are coded, each
// with its own transforms) and before the intra blocks, which predict from this reconstruction. For blocks of 32x32, then of 64x64:
//   1. Candidates (thread = block): its quarters are one block each, inter, of one vector, and at least one has a coefficient (without any,
//      Av1InterEncodeKernels.MergeKernel makes them one block).
//   2. Residual (thread = sample): source - prediction.
//   3. Transform (thread = coefficient), columns, then rows: a DCT as the sum it is. A forward transform is the encoder's own business, no decoder
//      repeats it; as sums it is one small loop for every size, where the butterflies of 32 and 64 points would be most of a shader.
//   4. Levels (thread = coefficient), and what they and the quarters' cost in bits (thread = a plane of either): the walk that writes the symbols, with the
//      probabilities the frame starts from. A rule by the levels alone took large blocks for too cheap: it had no price for the zeros between them.
//   5. Choice (thread = block): does the block, coded with these, lower the squared error by more for its bits than its quarters do?
//   6. Quantizer (thread = coefficient), then the DECODER's inverse transform (Av1ReconKernels.InverseTransformKernel), the reconstruction
//      (thread = sample) and the grid (thread = mode-info cell).
// The symbols of such a block do not fit one 16x16 slot. Each of its slots walks all of them and keeps its share (CoefficientsKernel).
//
// A 64x64 unit's samples are UnitInts ints: a 64x64 block's Y, U, V, or its four 32x32 blocks one after another, each Y, U, V; a plane's column by
// column, as the decoder's transforms and scans have it. The levels are kept the same way, after the tiles' slots in the coefficient buffer.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The launch arguments of Av1LargeTransformKernels. Public so the generated kernels can load it.</summary>
public struct Av1LargeTransformArgs
{
    /// <summary>The frame's parameters.</summary>
    public Av1FrameSeqEncodeParams P;
    /// <summary>The blocks' size: 2: 32x32, 3: 64x64.</summary>
    public int Log2;
    /// <summary>Ints of a tile's coefficient buffer.</summary>
    public int CoefStride;
    /// <summary>Where the large blocks' levels start in the coefficient buffer.</summary>
    public int LevelsAt;
    /// <summary>Ints of one of the two halves of the work buffer.</summary>
    public int Half;
    /// <summary>The quantizer's DC and AC steps, and its dead zone (<see cref="Av1ForwardQuantizerGpu.DeadZone"/>).</summary>
    public int QDc, QAc, DeadZone;
    /// <summary>The squared error (transform units, 64 a sample's) one bit is worth.</summary>
    public int Lambda;
    /// <summary>1: a reference of the frame has another size.</summary>
    public int Scaled;
    /// <summary>Where the levels of a launch's candidates start, after <see cref="LevelsAt"/>: behind those of the chosen blocks, of which the ones higher than wide have a part of their own.</summary>
    public int Kept;
    /// <summary>
    /// 1: the launch is over blocks half as large, two one above the other and two side by side for each square; 2: over strips of a quarter of it, four and four. Those higher than wide have samples
    /// and levels of their own, <see cref="Half"/> ints after the others.
    /// </summary>
    public int Halves;
    /// <summary>With <see cref="Halves"/>: how much less an area must cost in halves, in 1/512 bit.</summary>
    public int Margin;
    /// <summary>
    /// Above 0: a block may have the motion of one of its quarters where these are not alike (Av1LargeMotionKernels), and this is the most entries of the vector stack that a mode may choose from. The
    /// candidates' prediction has a place of its own then, and that of the blocks higher than wide lies <see cref="Trial"/> ints after the others'.
    /// </summary>
    public int Motions;
    /// <inheritdoc cref="Motions"/>
    public int Trial;
}

internal static class Av1LargeTransformKernels
{
    /// <summary>Ints of a 64x64 unit: its luma, and two chroma planes of a quarter each.</summary>
    public const int UnitInts = 64 * 64 * 3 / 2;

    /// <summary><see cref="UnitInts"/> of a frame: full chroma's planes are as large as luma, 4:2:2's half of it.</summary>
    public static int UnitIntsOf(Av1FrameSeqEncodeParams p) => UnitInts + p.HalfChroma * (UnitInts / 3) + p.FullChroma * UnitInts;

    /// <summary>The largest blocks a frame has with coefficients (Log2).</summary>
    public static int LargestLog2(Av1FrameSeqEncodeParams p) => (p.FullChroma | p.HalfChroma) != 0 ? 2 : 3;

    /// <summary>Ints of a block's record: its <see cref="Candidate"/> / <see cref="Chosen"/> state, then the entropy context of each plane (0: no coefficient), then
    /// the prices (<see cref="PriceKernel"/>). <see cref="RecordsAnArea"/> an area of 32x32; one of 64x64 has those of its first.</summary>
    public const int BlockInts = 4 + PricedPlanes + 3 + 2 + 2 + 4 + 1 + 1 + 3 + 2;

    /// <summary>The records of an area: the square's in the first; or those of its halves or strips (args.Halves), up to four one above the other, then from the fifth on as many side by side.</summary>
    public const int RecordsAnArea = 8;

    /// <summary>In a block's place among the records: it is higher than wide.</summary>
    private const int Tall = 4;

    /// <summary>
    /// Planes with a price in a block's record: the block's three, then those of its quarters (a quarter's first with what else the quarter costs); after them
    /// the block's planes without a coefficient, then what else the block costs, with coefficients and without any; then the squared error (a sample's units) that
    /// the block's coefficients take off, and the quarters', and what the quarters cost besides their coefficients (<see cref="Choice"/>).
    /// </summary>
    public const int PricedPlanes = 5 * 3;
    private const int WithoutAt = 4 + PricedPlanes, GainAt = SkippedAt + 1;
    internal const int CodedAt = WithoutAt + 3, SkippedAt = CodedAt + 1, SidesAt = GainAt + 2, SegmentAt = SidesAt + 4, BetterAt = SegmentAt + 1;

    /// <summary>
    /// With args.Motions: the quarters whose motion the block may have (Av1LargeMotionKernels.Motions), the one that it has, and the squared error with that and what it says are worth; then what
    /// the block says besides its coefficients with the motion that is tried, with coefficients and without any.
    /// </summary>
    internal const int MotionsAt = BetterAt + 1, TakenAt = MotionsAt + 1, ErrorAt = TakenAt + 1, TriedAt = ErrorAt + 1;

    /// <summary>Ints of the prices' buffer: the CDFs (Av1ContextLayout), then what a symbol of probability i / 512 costs, 512 a bit.</summary>
    public const int PricesLength = Av1ContextLayout.Size + 513;

    /// <summary>The prices' second part. The range coder takes no more than nine bits of a probability; one below 1 / 512 counts as half of that.</summary>
    public static int[] Prices() => Enumerable.Range(0, 513).Select(i => (int)Math.Round(-512 * Math.Log2(Math.Max(0.5, i) / 512))).ToArray();

    private const int Candidate = 1;
    internal const int Chosen = 2;

    /// <summary>The most entries that precede a block's coefficients in its first slot (Av1SymbolStreamGpu.SlotInts: partitions, restoration units, modes and vectors).</summary>
    private const int HeaderEntries = 240;

    /// <summary>
    /// The entries each slot of a large block takes: what a slot has room for after its count, the header, and the seven the range coder may read past the
    /// last. Four slots hold 32x32's worst case, 8 a coefficient and 5 a plane: 12303 of 14112, with 4:2:2 16399 of 18720, with full chroma 24591 of 27936.
    /// </summary>
    internal static int Share(Av1FrameSeqEncodeParams p) => Av1SymbolStreamGpu.SlotIntsOf(p) - 1 - HeaderEntries - 7;

    /// <summary>64x64 units in a row of the frame.</summary>
    public static int UnitCols(Av1FrameSeqEncodeParams p) => (p.FrameMiCols + 15) >> 4;

    /// <summary>64x64 units of the frame.</summary>
    public static int Units(Av1FrameSeqEncodeParams p) => UnitCols(p) * ((p.FrameMiRows + 15) >> 4);

    /// <summary>16384 cos(m pi / 128), the cosine table of <see cref="TransformKernel"/>.</summary>
    public static int[] Cosines() => Enumerable.Range(0, 256).Select(m => (int)Math.Round(16384 * Math.Cos(m * Math.PI / 128))).ToArray();

    /// <summary>The blocks of a launch over blocks, and the threads of one over their samples.</summary>
    internal static int Blocks(Av1LargeTransformArgs a) => (a.Log2 == 2 ? 4 : 1) * Units(a.P) << Parts(a);

    /// <summary>log2 of the blocks that a launch has in an area: the square, two halves each way, four strips each way.</summary>
    private static int Parts(Av1LargeTransformArgs a) => a.Halves + (a.Halves != 0 ? 1 : 0);

    /// <inheritdoc cref="Blocks"/>
    internal static int Samples(Av1LargeTransformArgs a) => a.Halves != 0 ? 2 * a.Half : a.Half;

    /// <summary>The planes a block's record has prices of: its own, and those of the four or two blocks that it would replace.</summary>
    internal static int Priced(Av1LargeTransformArgs a) => a.Motions != 0 ? 3 : a.Halves != 0 ? 3 * 3 : PricedPlanes;   // (with motions Av1LargeMotionKernels.SlotPriceKernel says what the others cost)

    /// <summary>The block of a launch over blocks: its place among the records, and its position.</summary>
    internal static int BlockOf(int i, Av1LargeTransformArgs a, out int miRow, out int miCol)
    {
        int area = i >> Parts(a), block = (a.Log2 == 3 ? area * 4 : area) * RecordsAnArea + PartOf(i - (area << Parts(a)), a);
        PositionOf(block, a, out miRow, out miCol);
        return block;
    }

    /// <summary>The record, in its area's, of block <paramref name="k"/> of an area's: those one above the other, then those side by side.</summary>
    private static int PartOf(int k, Av1LargeTransformArgs a) => (k >> a.Halves) * Tall + (k & ((1 << a.Halves) - 1));

    /// <summary>The position of the block that a record is of.</summary>
    internal static void PositionOf(int block, Av1LargeTransformArgs a, out int miRow, out int miCol)
    {
        int area = block / RecordsAnArea, unit = area >> 2, cols = UnitCols(a.P), from = (block & (Tall - 1)) * (2 << a.Log2 >> a.Halves);   // (of a square only the first is there)
        bool tall = (block & Tall) != 0;
        miRow = unit / cols * 16 + ((area >> 1) & 1) * 8 + (tall ? 0 : from);
        miCol = unit % cols * 16 + (area & 1) * 8 + (tall ? from : 0);
    }

    /// <summary>The width and height of the block that a record is of.</summary>
    internal static void SidesOf(int block, Av1LargeTransformArgs a, out int width, out int height)
    {
        int size = 8 << a.Log2;
        bool tall = (block & Tall) != 0;
        width = tall ? size >> a.Halves : size;
        height = tall ? size : size >> a.Halves;
    }

    /// <summary>The size (BLOCK_SIZE) of a block of the launch.</summary>
    internal static int SizeOf(Av1LargeTransformArgs a, int width, int height)
        => a.Halves == 2 ? Av1LargePartitionKernels.StripOf(a.Log2) + (width > height ? 1 : 0)
            : Av1InterEncodeKernels.SquareBlock(a.Log2 - a.Halves) + (width == height ? 0 : width > height ? 2 : 1);

    /// <summary>The record of the block that a mode-info cell is in: with args.Halves of the one across, or (<paramref name="tall"/> 1) of the one higher than wide.</summary>
    internal static int RecordAt(Av1LargeTransformArgs a, int row, int col, int tall)
    {
        int block = (((row >> 4) * UnitCols(a.P) + (col >> 4)) * 4 + (a.Log2 == 3 ? 0 : ((row >> 3) & 1) * 2 + ((col >> 3) & 1))) * RecordsAnArea;
        return block + tall * Tall + (((tall != 0 ? col : row) & ((2 << a.Log2) - 1)) >> (a.Log2 + 1 - a.Halves));
    }

    /// <summary>The same of the one that was chosen, if any was.</summary>
    internal static int ChosenAt(ArrayView<int> blocks, Av1LargeTransformArgs a, int row, int col)
    {
        int block = RecordAt(a, row, col, 0);
        return a.Halves == 0 || blocks[block * BlockInts] == Chosen ? block : RecordAt(a, row, col, 1);
    }

    /// <summary>Where the candidates' prediction starts for the block that a record is of.</summary>
    internal static int TrialAt(int block, Av1LargeTransformArgs a) => (block & Tall) != 0 ? a.Trial : 0;

    /// <summary>Where the mode info of the block that a record is of is among the candidates'.</summary>
    internal static int TrialInfoAt(int block, Av1LargeTransformArgs a) => (block & Tall) != 0 ? a.P.FrameMiCols * a.P.FrameMiRows * Av1Mi.Stride : 0;

    /// <summary>Where the samples of the block that a record is of start: those of a launch over samples, and with them its levels among the candidates'.</summary>
    private static int StartOf(int block, Av1LargeTransformArgs a)
        => BlockAt(a.P, block / RecordsAnArea, a.Log2) + ((block & Tall) != 0 ? a.Half : 0) + (block & (Tall - 1)) * (UnitIntsOf(a.P) >> ((a.Log2 == 3 ? 0 : 2) + a.Halves));

    /// <summary>Of the blocks that one of <paramref name="width"/> pixels would replace, squares of half the area's size, where number <paramref name="k"/> lies in it.</summary>
    internal static void Quarter(int k, Av1LargeTransformArgs a, int width, out int row4, out int col4)
    {
        bool two = width == 8 << a.Log2;   // two in a row
        row4 = (two ? k >> 1 : k) << a.Log2;
        col4 = (two ? k & 1 : 0) << a.Log2;
    }

    /// <summary>Where a block's samples start.</summary>
    private static int BlockAt(Av1FrameSeqEncodeParams p, int block, int log2) => (block >> 2) * UnitIntsOf(p) + (log2 == 3 ? 0 : (block & 3) * (UnitIntsOf(p) >> 2));

    /// <summary>Where the samples of the 32x32 block at a mode info position start.</summary>
    internal static int Block32At(Av1FrameSeqEncodeParams p, int miRow, int miCol)
        => BlockAt(p, ((miRow >> 4) * UnitCols(p) + (miCol >> 4)) * 4 + ((miRow >> 3) & 1) * 2 + ((miCol >> 3) & 1), log2: 2);

    /// <summary>Where a plane's samples start in those of a block of <paramref name="area"/> pixels.</summary>
    private static int PlaneOffset(Av1FrameSeqEncodeParams p, int area, int plane)
        => plane == 0 ? 0 : area + (plane - 1) * (area >> (Av1InterEncodeKernels.SsX(p, plane) + Av1InterEncodeKernels.SsY(p, plane)));

    /// <summary>A sample of a launch over all of them: its block (returned), plane, the transform's width and height, the plane's start, and its column and row.</summary>
    internal static int Locate(int i, Av1LargeTransformArgs a, out int plane, out int w, out int h, out int start, out int col, out int row)
    {
        int high = i >= a.Half ? 1 : 0, unitInts = UnitIntsOf(a.P), k = i - high * a.Half, unit = k / unitInts, ints = a.Log2 == 3 ? unitInts : unitInts >> 2;
        k -= unit * unitInts;
        int quarter = k / ints, block = (unit * 4 + quarter) * RecordsAnArea;
        k -= quarter * ints;
        int one = ints >> a.Halves, part = k / one;
        block += high * Tall + part;
        k -= part * one;
        SidesOf(block, a, out int width, out int height);
        int luma = width * height, chroma = luma >> (Av1InterEncodeKernels.SsX(a.P, 1) + Av1InterEncodeKernels.SsY(a.P, 1));
        plane = k < luma ? 0 : k < luma + chroma ? 1 : 2;
        w = width >> Av1InterEncodeKernels.SsX(a.P, plane);
        h = height >> Av1InterEncodeKernels.SsY(a.P, plane);
        k -= PlaneOffset(a.P, luma, plane);
        start = i - k;
        col = k / h;
        row = k - col * h;
        return block;
    }

    /// <summary>The transform units' shift: coefficients are 8x orthonormal up to 16x16, 4x at 16x32 and 32x32, 2x at 64x64 (av1_get_tx_scale: by <paramref name="samples"/>).</summary>
    private static int Scale(int samples) => samples > 1024 ? 2 : samples > 256 ? 1 : 0;

    /// <summary>log2 of a transform's width or height, less 2: the index of the square size.</summary>
    internal static int Log4(int n) => n == 64 ? 4 : n == 32 ? 3 : n == 16 ? 2 : n == 8 ? 1 : 0;

    /// <summary>The decoder's transform size (TX_SIZE) of <paramref name="w"/> x <paramref name="h"/>: a square, or one side twice or four times the other.</summary>
    internal static int TxOf(int w, int h)
    {
        int smaller = Log4(w < h ? w : h);
        return w == h ? smaller : (w == 4 * h | h == 4 * w ? 13 : 5) + 2 * smaller + (w > h ? 1 : 0);
    }

    /// <summary>The size context of a transform's coefficients (get_txsize_entropy_ctx): between its smaller and its larger side.</summary>
    internal static int SizeContext(int w, int h) => (Log4(w) + Log4(h) + 1) >> 1;

    /// <summary>Candidates: thread = block.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CandidatesKernel(Index1D i, ArrayView<int> mi, ArrayView<int> constants, ArrayView<int> blocks, Av1LargeTransformArgs a)
    {
        var p = a.P;
        int block = BlockOf(i, a, out int miRow, out int miCol), size4 = 2 << a.Log2;
        SidesOf(block, a, out int width, out int height);
        int state = 0, segment = 0;
        // (all of the area lies in the picture, also where the block is half of it)
        if (((miRow & -size4) + size4 <= p.FrameMiRows) & ((miCol & -size4) + size4 <= p.FrameMiCols))
        {
            int first = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, vector = mi[first + Av1Mi.Mv0], filter = mi[first + Av1Mi.InterpFilter], reference = mi[first + Av1Mi.RefFrame], second = mi[first + Av1Mi.RefFrame1], vector1 = mi[first + Av1Mi.Mv1];
            bool global = Av1GlobalMotionKernels.IsGlobal(mi, first, p), coded = false;   // (their vectors differ, and the large block's is another: nothing beside it may predict from that)
            bool same = a.Halves < 2 & !Av1WarpKernels.Beside(mi, p, miRow, miCol, width >> 2, height >> 2, global ? 1 : a.Scaled) & (width >= height | p.HalfChroma == 0);   // 4:2:2 has none higher than wide
            segment = mi[first + Av1Mi.Segment];
            for (int k = 0; k < (a.Halves == 0 ? 4 : a.Halves == 1 ? 2 : 0); k++)
            {
                Quarter(k, a, width, out int row4, out int col4);
                int m = ((miRow + row4) * p.FrameMiCols + miCol + col4) * Av1Mi.Stride;
                same &= (p.SegmentsApart != 1 | mi[m + Av1Mi.Segment] == segment) & mi[m + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.SquareBlock(a.Log2 - 1) & reference > 0 & mi[m + Av1Mi.RefFrame] == reference
                    & mi[m + Av1Mi.RefFrame1] == second & mi[m + Av1Mi.Mv1] == vector1 & mi[m + Av1Mi.CompIdx] == mi[first + Av1Mi.CompIdx] & mi[m + Av1Mi.CompIdx] != Av1MaskKernels.Masked
                    & (global | mi[m + Av1Mi.Mv0] == vector) & Av1GlobalMotionKernels.IsGlobal(mi, m, p) == global & mi[m + Av1Mi.InterpFilter] == filter & mi[m + Av1Mi.MotionMode] == 0;
                coded |= mi[m + Av1Mi.Skip] == 0;
            }
            if (same & (coded | a.Halves != 0)) state = Candidate;   // (two without levels: with them two others may become one)
            if (a.Motions != 0)
            {
                int motions = same ? 1 : Av1LargeMotionKernels.Motions(mi, a, miRow, miCol, width, height, segment);
                blocks[block * BlockInts + MotionsAt] = motions;
                if (!same & motions != 0) state = Candidate;
            }
            // the area's own segment, unless no block may reach over two; half of an area has its first quarter's
            if (p.SegmentMapAt != 0 & p.SegmentsApart != 1 & a.Halves == 0) segment = (constants[p.SegmentMapAt + (miRow >> 2) * Av1InterEncodeKernels.Cols16(p) + (miCol >> 2)] >> (3 * (a.Log2 - 1))) & 7;
        }
        blocks[block * BlockInts] = state;
        blocks[block * BlockInts + SegmentAt] = segment | Av1QuantizerSteps.IndexOf(constants, p, miRow, miCol, segment) << 3;
    }

    /// <summary>Residual: thread = sample; past the picture the difference at its last row and column goes on (Av1InterEncodeKernels.Residual).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ResidualKernel(Index1D i, ArrayView<int> src, ArrayView<int> prediction, ArrayView<int> blocks, ArrayView<int> work, Av1LargeTransformArgs a)
    {
        int block = Locate(i, a, out int plane, out _, out _, out _, out int col, out int row);
        if (blocks[block * BlockInts] == 0) return;
        PositionOf(block, a, out int miRow, out int miCol);
        int at = Av1InterEncodeKernels.PlaneAt(a.P, plane, miRow, miCol, out int stride);
        work[i] = Source(src, a.P, plane, miRow, miCol, ref col, ref row) - prediction[TrialAt(block, a) + at + row * stride + col];
    }

    /// <summary>A source pixel of a block; past the picture that of its last column or row, which <paramref name="col"/> and <paramref name="row"/> then are.</summary>
    internal static int Source(ArrayView<int> src, Av1FrameSeqEncodeParams p, int plane, int miRow, int miCol, ref int col, ref int row)
    {
        int w = plane == 0 ? p.Width : p.ChromaWidth, h = plane == 0 ? p.Height : p.ChromaHeight;
        int x = miCol * 4 >> Av1InterEncodeKernels.SsX(p, plane), y = miRow * 4 >> Av1InterEncodeKernels.SsY(p, plane);
        if (x + col >= w) col = w - 1 - x;
        if (y + row >= h) row = h - 1 - y;
        return src[(plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff) + (y + row) * w + x + col];
    }

    /// <summary>
    /// One direction of the transform: thread = output. <paramref name="pass"/> 0 transforms the columns, from the first half of <paramref name="work"/> to
    /// the second, 1 the rows, back; each writes its lines across, so both read theirs as they lie. Of 64 points only the lower 32 frequencies are coded.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void TransformKernel(Index1D i, ArrayView<int> work, ArrayView<int> cosines, ArrayView<int> blocks, Av1LargeTransformArgs a, int pass)
    {
        int block = Locate(i, a, out _, out int w, out int h, out int start, out _, out _);
        if (blocks[block * BlockInts] == 0) return;
        int n = pass == 0 ? h : w, lines = pass == 0 ? w : h, frequency = (i - start) / lines, line = i - start - frequency * lines;
        int from = (pass == 0 ? 0 : Samples(a)) + start + line * n, to = (pass == 0 ? Samples(a) : 0) + i;
        int step = 64 / n * frequency;
        // the rows' inputs have 20 bits: their products are summed in two parts of 10, so that each sum fits 32; the columns' those above 8 apart
        int extra = a.P.BitDepth - 8, split = pass == 0 ? extra : 10, mask = (1 << split) - 1;
        int high = 0, low = 0;
        if (frequency < 32)
            for (int k = 0; k < n; k++)
            {
                int v = work[from + k], c = cosines[frequency == 0 ? 32 : ((2 * k + 1) * step) & 255];   // the first: 1 / sqrt(2)
                high += (v >> split) * c;
                low += (v & mask) * c;
            }
        // six fraction bits after the columns, less those above 8; after the rows the scale of the size (Scale): 1, 1/4, 1/16 of the plain sums at 16, 32, 64; of 4x16 twice them. One side four
        // times the other: as the square of as many samples
        int shift = pass == 0 ? 8 : 10 + 2 * Scale(w * h) - extra - (w * h == 64 ? 1 : 0);
        if (pass == 0 | w == h | w == 4 * h | h == 4 * w) work[to] = (high + (low >> split) + (1 << (shift - 1))) >> shift;
        else
        {
            // 16x32: sqrt(2) / 4 of them, 1 + 1697 / 4096 with one more bit (at most 2^19 before: 8 times the root of 256 a 12-bit sample)
            int v = (high + (low >> split) + (1 << (shift - 2))) >> (shift - 1);
            work[to] = (v + ((v * 1697 + 2048) >> 12) + 1) >> 1;
        }
    }

    private static int Abs(int v) => v < 0 ? -v : v;

    /// <summary>
    /// The candidates' levels: thread = coefficient. They wait behind those of the chosen blocks, which may be this one's quarters'. What a decoder makes of them
    /// takes the coefficients' place.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void LevelsKernel(Index1D i, ArrayView<int> tab, ArrayView<int> coefs, ArrayView<int> blocks, ArrayView<int> work, Av1LargeTransformArgs a)
    {
        int block = Locate(i, a, out int plane, out int w, out int h, out int start, out int col, out int row);
        if (blocks[block * BlockInts] == 0) return;
        a = Av1QuantizerSteps.OfBlock(a, tab, blocks[block * BlockInts + SegmentAt] >> 3);
        int dc = plane == 0 ? a.QDc : plane == 1 ? a.P.UDc : a.P.VDc, ac = plane == 0 ? a.QAc : plane == 1 ? a.P.UAc : a.P.VAc;
        int c = work[i], q = i == start ? dc : ac, scale = Scale(w * h), high = h < 32 ? h : 32;   // (of 64 points the lower 32 frequencies are coded, with the matrix of 32)
        int matrixAt = (col < 32) & (row < 32) ? Av1InterEncodeKernels.MatrixOf(a.P, tab, plane, w, h, 0) : -1, step = Av1InterEncodeKernels.StepOf(tab, matrixAt, col * high + row, q);
        // the level that its own step gives: as Av1InterEncodeKernels.ThroughMatrix makes it for the smaller transforms
        int level = Av1ForwardQuantizerGpu.LevelOf(Abs(c) << scale, step, a.DeadZone);
        int value = (int)(((long)level * step) & 0xFFFFFF) >> scale, most = 1 << (7 + a.P.BitDepth);   // read_coeffs_txb's
        coefs[a.LevelsAt + a.Kept + i] = c < 0 ? -level : level;
        work[i] = c < 0 ? (value > most ? -most : -value) : value >= most ? most - 1 : value;
    }

    /// <summary>
    /// What a block of 8 &lt;&lt; <paramref name="log2"/> pixels costs besides its coefficients: the partition, the skip flag, the reference and the mode. The first two
    /// have their own contexts, the rest those of a block among others that move like it: a block and its first quarter code one vector, the other quarters repeat it.
    /// </summary>
    internal static int SidePrice(ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int log2, int skip)
        => PartitionPrice(tab, prices, mi, tile, miRow, miCol, log2, 0) + ModePrice(prices, mi, tile, miRow, miCol, skip);

    /// <summary><see cref="SidePrice"/> without the partition.</summary>
    internal static int ModePrice(ArrayView<int> prices, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int skip)
    {
        int cell = (miRow * tile.FrameMiCols + miCol) * Av1Mi.Stride, reference = mi[cell + Av1Mi.RefFrame], older = reference == Av1InterEncodeKernels.OlderFrame ? 1 : 0;
        int skipContext = (miRow > tile.TileMiRowStart ? mi[cell - tile.FrameMiCols * Av1Mi.Stride + Av1Mi.Skip] : 0) + (miCol > tile.TileMiColStart ? mi[cell - Av1Mi.Stride + Av1Mi.Skip] : 0);
        int price = BoolPrice(prices, Av1ContextLayout.SkipTxfmCdfs + skipContext * 3, skip)
            + BoolPrice(prices, Av1ContextLayout.IntraInterCdf, 1);
        // of LAST and ALTREF: comp_inter, comp_ref_type, comp_ref, comp_ref_p1 and comp_bwdref with such blocks around (Av1ParseKernels.CountCtx: 2 what is there more often, 0 less)
        if (mi[cell + Av1Mi.RefFrame1] == Av1InterEncodeKernels.AheadFrame)
            return price + BoolPrice(prices, Av1ContextLayout.CompInterCdf + 4 * 3, 1) + BoolPrice(prices, Av1ContextLayout.CompRefTypeCdf + 0 * 3, 1)
                + BoolPrice(prices, Av1ContextLayout.CompRefCdf + (2 * 3 + 0) * 3, 0) + BoolPrice(prices, Av1ContextLayout.CompRefCdf + (2 * 3 + 1) * 3, 0)
                + BoolPrice(prices, Av1ContextLayout.CompBwdrefCdf + (0 * 2 + 0) * 3, 1)
                + Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(0, Av1ContextLayout.InterCompoundModeCdf + 7 * 9, 8));
        // of LAST and GOLDEN: comp_inter, comp_ref_type and uni_comp_ref to p2 with such blocks around, NEAREST_NEARESTMV in the context of two neighbours with the vectors
        if (mi[cell + Av1Mi.RefFrame1] > 0)
            return price + BoolPrice(prices, Av1ContextLayout.CompInterCdf + 4 * 3, 1) + BoolPrice(prices, Av1ContextLayout.CompRefTypeCdf + 4 * 3, 0)
                + BoolPrice(prices, Av1ContextLayout.UniCompRefCdf + (2 * 3 + 0) * 3, 0) + BoolPrice(prices, Av1ContextLayout.UniCompRefCdf + (0 * 3 + 1) * 3, 1)
                + BoolPrice(prices, Av1ContextLayout.UniCompRefCdf + (0 * 3 + 2) * 3, 1)
                + Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(0, Av1ContextLayout.InterCompoundModeCdf + 7 * 9, 8));
        price += reference == Av1InterEncodeKernels.AheadFrame
            // single_ref_p1, p2 with ALTREF_FRAME around it
            ? BoolPrice(prices, Av1ContextLayout.SingleRefCdf + (0 * 6 + 0) * 3, 1) + BoolPrice(prices, Av1ContextLayout.SingleRefCdf + (0 * 6 + 1) * 3, 1)
            // single_ref_p1, p3, p4 with LAST_FRAME around it (Av1ParseKernels.CountCtx: 2); p1, p3, p5 with GOLDEN_FRAME (2, 0, 0)
            : BoolPrice(prices, Av1ContextLayout.SingleRefCdf + (2 * 6 + 0) * 3, 0) + BoolPrice(prices, Av1ContextLayout.SingleRefCdf + ((2 - 2 * older) * 6 + 2) * 3, older)
            + BoolPrice(prices, Av1ContextLayout.SingleRefCdf + ((2 - 2 * older) * 6 + 3 + older) * 3, older);
        return price
            // NEARESTMV: new_mv and ref_mv in the context of two neighbours with the vector (Av1MvRef.Find: 5), zero_mv in that of a still one
            + BoolPrice(prices, Av1ContextLayout.NewmvCdf + 5 * 3, 1) + BoolPrice(prices, Av1ContextLayout.ZeromvCdf, 1) + BoolPrice(prices, Av1ContextLayout.RefmvCdf + 5 * 3, 0);
    }

    internal static int BoolPrice(ArrayView<int> prices, int cdf, int value) => Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(value, cdf, 2));

    /// <summary>The price of partition <paramref name="symbol"/> (0: none, 3: split) of a square of 8 &lt;&lt; <paramref name="log2"/> pixels, 16 or more.</summary>
    internal static int PartitionPrice(ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int log2, int symbol)
    {
        int ctx = Av1InterEncodeKernels.PartitionContext(tab, Av1Tables.PartitionContextLookup, mi, tile, miRow, miCol, log2);
        return Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(symbol, Av1ContextLayout.PartitionCdf + ctx * 11, 10));
    }

    /// <summary>
    /// Prices: thread = a plane of a candidate or of one of its quarters, from <paramref name="first"/> on: its symbols' cost with the CDFs of
    /// <paramref name="prices"/> and the contexts of the neighbours as they are now. <paramref name="levels"/>: scratch.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PriceKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> blocks, ArrayView<byte> levels,
        Av1LargeTransformArgs a, int first)
        => Price(i, tab, prices, mi, coefs, blocks, levels, a, first, false);

    /// <summary><see cref="PriceKernel"/> of a frame whose 16x16 blocks may have several luma transforms (Av1TransformSplitKernels).</summary>
    public static void PriceSplitKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> blocks, ArrayView<byte> levels,
        Av1LargeTransformArgs a, int first)
        => Price(i, tab, prices, mi, coefs, blocks, levels, a, first, true);

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]   // for the constant
    private static void Price(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> blocks, ArrayView<byte> levels,
        Av1LargeTransformArgs a, int first, bool splits)
    {
        var p = a.P;
        int index = first + i, b = index / Priced(a), priced = index - b * Priced(a), part = priced / 3 - 1, plane = priced % 3;   // part -1: the block
        int block = BlockOf(b, a, out int miRow, out int miCol), record = block * BlockInts, log2 = a.Log2;
        if (blocks[record] == 0) return;
        if (plane >= Av1InterEncodeKernels.Planes(p))
        {
            blocks[record + 4 + priced] = 0;   // not coded, and neutral: nothing to gain
            if (part < 0) blocks[record + WithoutAt + plane] = 0;
            return;
        }
        SidesOf(block, a, out int width, out int height);
        if (part >= 0)
        {
            Quarter(part, a, width, out int row4, out int col4);
            miRow += row4;
            miCol += col4;
            log2--;
            width = height = 8 << log2;
        }
        int g = Av1InterEncodeKernels.SlotOf(p, miRow, miCol, a.CoefStride, out var tile, out int slotBase), sbCols = Av1InterEncodeKernels.SbCols(tile);
        int at = part < 0 ? a.LevelsAt + a.Kept + StartOf(block, a) + PlaneOffset(p, width * height, plane)
            : log2 == 2 ? a.LevelsAt + Block32At(p, miRow, miCol) + PlaneOffset(p, 32 * 32, plane)
            : Av1InterEncodeKernels.PlaneCoefs(p, slotBase, true, 0, plane);
        int price = 0;
        if (part < 0 || mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.Skip] == 0)
        {
            var tileCoefs = coefs.SubView((long)g * a.CoefStride, a.CoefStride);
            int skipContext = Av1FrameSequentialEncodeKernel.GetTxbSkipContext(tileCoefs, tile, sbCols, plane, miRow, miCol, width >> 2, height >> 2);
            int signContext = Av1FrameSequentialEncodeKernel.GetDcSignContext(tileCoefs, tile, sbCols, plane, miRow, miCol, width >> 2, height >> 2);
            int w = width >> Av1InterEncodeKernels.SsX(p, plane), h = height >> Av1InterEncodeKernels.SsY(p, plane), type = p.AllTypes != 0 & log2 == 1 ? mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.TxType] : 0;
            var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
            if (splits & plane == 0 & log2 == 1)
                Av1TransformSplitKernels.Luma<Av1SymbolPrice>(tab, mi, tileCoefs, at - g * a.CoefStride, prices, 0, ref price, scratch, tile, sbCols, miRow, miCol, 4, 4, type);
            else Coefficients<Av1SymbolPrice>(tab, coefs, at, log2 == 1, prices, 0, ref price, 0, scratch, w, h, plane, skipContext, signContext,
                plane > 0 | p.AllTypes == 0 | log2 != 1 ? InterType(plane, w, h) : TypeEntry(tab, true, true, 2, type, 0), type);
            if (part < 0)
                blocks[record + WithoutAt + plane] = Av1SymbolPrice.Of(prices,
                    Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.TxbSkipCdf + (SizeContext(w, h) * Av1KeyframeConstantsGpu.TxbSkipContexts + skipContext) * 3, 2));
        }
        if (plane == 0 & a.Motions == 0)   // (else Av1LargeMotionKernels.ModePriceKernel says it)
        {
            int skip = part < 0 ? 0 : mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.Skip];
            // (half an area's partition is the area's: DivideKernel)
            int partition = a.Halves != 0 ? 0 : PartitionPrice(tab, prices, mi, tile, miRow, miCol, log2, 0), side = partition + ModePrice(prices, mi, tile, miRow, miCol, skip);
            if (part < 0)
            {
                blocks[record + CodedAt] = side;
                blocks[record + SkippedAt] = partition + ModePrice(prices, mi, tile, miRow, miCol, 1);
            }
            else
            {
                if (part == 0 & a.Halves == 0) side += PartitionPrice(tab, prices, mi, tile, miRow, miCol, a.Log2, 3);
                blocks[record + SidesAt + part] = side;
                price += side;
            }
        }
        blocks[record + 4 + priced] = price;
    }

    /// <summary>
    /// Choice: thread = block. What the coefficients take off the prediction's squared error, less lambda a bit: the block's (a plane that gains nothing
    /// stays without) against its quarters'. Both are measured on what the decoder shows (<paramref name="work"/>: the block's residual, inverted): whole samples
    /// cost a block of few coefficients a good part of what its transform promises. Of half an area only by how much it is better is written down: <see cref="DivideKernel"/>.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D i, ArrayView<int> tab, ArrayView<int> src, ArrayView<int> prediction, ArrayView<int> frame, ArrayView<int> coefs, ArrayView<int> blocks,
        ArrayView<int> work, Av1LargeTransformArgs a)
    {
        int block = BlockOf(i, a, out int miRow, out int miCol), record = block * BlockInts;
        if (blocks[record] == 0) return;
        a = Av1QuantizerSteps.OfBlock(a, tab, blocks[record + SegmentAt] >> 3);
        var p = a.P;
        int samples = StartOf(block, a);
        SidesOf(block, a, out int width, out int height);
        long whole = 0;
        long taken = 0, off = 0;   // the quarters' and the block's, 64 a squared sample
        bool any = false;
        for (int plane = 0; plane < 3; plane++)
        {
            int w = width >> Av1InterEncodeKernels.SsX(p, plane), h = height >> Av1InterEncodeKernels.SsY(p, plane), from = samples + PlaneOffset(p, width * height, plane);
            int at = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride), trial = TrialAt(block, a);
            long gain = 0, quartersGain = 0;
            int sum = 0, dc = coefs[a.LevelsAt + a.Kept + from], weight = Av1InterEncodeKernels.WeightOf(p, plane);
            for (int col = 0; col < w; col++)
            {
                int quarters = 0, whole1 = 0;   // of a column: at most 64 * 4095^2
                for (int row = 0; row < h; row++)
                {
                    int k = col * h + row;
                    sum += Abs(coefs[a.LevelsAt + a.Kept + from + k]);
                    int x = col, y = row, s = Source(src, p, plane, miRow, miCol, ref x, ref y), pixel = at + row * stride + col, predicted = prediction[trial + pixel];
                    int before = s - predicted, after = s - frame[pixel], own = s - Sample(predicted + work[from + k], p);
                    if (x != col | y != row) before = after = own = 0;   // past the picture nothing counts
                    quarters += before * before - after * after;
                    whole1 += before * before - own * own;
                }
                quartersGain += quarters;
                gain += whole1;
            }
            gain = Av1InterEncodeKernels.Weighed(64 * gain, weight);
            taken += Av1InterEncodeKernels.Weighed(64 * quartersGain, weight);
            long value = gain - Worth(a, blocks[record + 4 + plane]), none = -Worth(a, blocks[record + WithoutAt + plane]);
            bool coded = sum != 0 & value > none;
            whole += coded ? value : none;
            if (coded) off += gain;
            any |= coded;
            blocks[record + 1 + plane] = coded ? Av1TxbCommonGpu.SetDcSign(sum < Av1TxbCommonGpu.CoeffContextMask ? sum : Av1TxbCommonGpu.CoeffContextMask, dc) : 0;
        }
        whole -= Worth(a, blocks[record + CodedAt]);
        long skipped = -Worth(a, blocks[record + SkippedAt]);
        if (!any | skipped >= whole)
        {
            whole = skipped;   // its skip flag says so
            off = 0;
            for (int plane = 0; plane < 3; plane++) blocks[record + 1 + plane] = 0;
        }
        int price = a.Motions != 0 ? blocks[record + SidesAt] : 0;
        for (int k = 3; k < Priced(a); k++) price += blocks[record + 4 + k];
        blocks[record + GainAt] = (int)(off >> (6 + 2 * (p.BitDepth - 8)));   // diagnostics, in 8 bits' units
        blocks[record + GainAt + 1] = (int)(taken >> (6 + 2 * (p.BitDepth - 8)));
        long better = whole - taken + Worth(a, price);
        blocks[record + BetterAt] = (int)(better > Most ? Most : better < -Most ? -Most : better);
        if (better >= 0 & a.Halves == 0) blocks[record] = Chosen;
    }

    private const int Most = 1 << 28;

    /// <summary>
    /// Thread = an area whose halves <see cref="ChooseKernel"/> has weighed: what it is divided into, by what they are better than the squares in their places and by the prices of the
    /// partitions (Av1LargePartitionKernels.Cheapest). The halves that become blocks are chosen, the others no candidates any more. <paramref name="positions"/>: Av1LargeMotionKernels.SlotPriceKernel's.
    /// </summary>
    public static void DivideKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> blocks, ArrayView<int> positions, Av1LargeTransformArgs a)
    {
        int first = BlockOf(i * 4, a, out int miRow, out int miCol) * BlockInts, alike = 0, quantizer = 0;
        for (int k = 0; k < 4; k++)
            if (blocks[first + PartOf(k, a) * BlockInts] != 0)
            {
                alike |= 1 << k;
                quantizer = blocks[first + PartOf(k, a) * BlockInts + SegmentAt] >> 3;
            }
        if (alike == 0) return;
        a = Av1QuantizerSteps.OfBlock(a, tab, quantizer);
        int kind = Av1LargePartitionKernels.Cheapest(tab, prices, mi, a.P, miRow, miCol, a.Log2, alike, blocks[first + BetterAt], blocks[first + BlockInts + BetterAt], blocks[first + Tall * BlockInts + BetterAt],
            blocks[first + (Tall + 1) * BlockInts + BetterAt], a.Lambda, intra: false, a.Margin, a.Motions != 0 ? Av1LargeMotionKernels.Partitions(positions, a, miRow, miCol) : -1);   // (an intra block may be divided yet)
        for (int k = 0; k < 4; k++) blocks[first + PartOf(k, a) * BlockInts] = ((Av1LargePartitionKernels.Halves(kind) >> k) & 1) != 0 ? Chosen : 0;
    }

    /// <summary>
    /// Thread = an area whose strips <see cref="ChooseKernel"/> has weighed: four one above the other, or four side by side, where they are worth more for their bits than all that is coded in the area
    /// now (<paramref name="positions"/>: Av1LargeMotionKernels.SlotPriceKernel's).
    /// </summary>
    public static void StripsKernel(Index1D i, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> blocks, ArrayView<int> positions, Av1LargeTransformArgs a)
    {
        int first = BlockOf(i * RecordsAnArea, a, out int miRow, out int miCol) * BlockInts, quantizer = 0, chosen = -1, there = 0;
        for (int k = 0; k < RecordsAnArea; k++)
            if (blocks[first + k * BlockInts] != 0)
            {
                there |= 1 << k;
                quantizer = blocks[first + k * BlockInts + SegmentAt] >> 3;
            }
        if (there == 0) return;
        a = Av1QuantizerSteps.OfBlock(a, tab, quantizer);
        Av1InterEncodeKernels.SlotOf(a.P, miRow, miCol, 0, out var tile, out _);
        int now = Av1LargeMotionKernels.AreaPrice(positions, a, miRow, miCol);
        long best = 0;
        for (int tall = 0; tall < 2; tall++)
        {
            int at = first + tall * Tall * BlockInts;
            long better = Worth(a, now - PartitionPrice(tab, prices, mi, tile, miRow, miCol, a.Log2, tall != 0 ? Av1LargePartitionKernels.Vertical4 : Av1LargePartitionKernels.Horizontal4));
            for (int k = 0; k < Tall; k++) better += blocks[at + k * BlockInts + BetterAt];
            if (((there >> (tall * Tall)) & 15) == 15 & better > best)
            {
                best = better;
                chosen = tall;
            }
        }
        for (int k = 0; k < RecordsAnArea; k++) blocks[first + k * BlockInts] = k / Tall == chosen ? Chosen : 0;
    }

    /// <summary>
    /// What <see cref="ChooseKernel"/> weighed for a block it chose, from a copy of its records (diagnostics): the block's price and its quarters' (512ths of a
    /// bit), the squared error the block's coefficients take off and the quarters'; then the parts of the prices that are not for coefficients. Null: not chosen.
    /// </summary>
    internal static int[]? Choice(int[] blocks, int block)
    {
        int record = block * RecordsAnArea * BlockInts, price = 0, quarters = 0;
        if (blocks[record] != Chosen) return null;
        bool any = false;
        for (int plane = 0; plane < 3; plane++)
        {
            bool coded = blocks[record + 1 + plane] != 0;
            price += blocks[record + (coded ? 4 : WithoutAt) + plane];
            any |= coded;
        }
        for (int k = 3; k < PricedPlanes; k++) quarters += blocks[record + 4 + k];
        int side = blocks[record + (any ? CodedAt : SkippedAt)], sides = 0;
        for (int part = 0; part < 4; part++) sides += blocks[record + SidesAt + part];
        return new[] { any ? price + side : side, quarters, blocks[record + GainAt], blocks[record + GainAt + 1], side, sides };
    }

    /// <summary>The squared error that symbols of <paramref name="price"/> have to be worth.</summary>
    private static long Worth(Av1LargeTransformArgs a, int price) => Worth(a.Lambda, price);

    /// <inheritdoc cref="Worth(Av1LargeTransformArgs, int)"/>
    internal static long Worth(int lambda, int price) => ((long)lambda * price) >> 9;

    /// <summary>
    /// The chosen blocks' levels to where the symbol coder reads them: thread = coefficient. Those higher than wide do not lie over the others': of an area that has one, two squares may still be there
    /// with levels of their own.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void KeepKernel(Index1D i, ArrayView<int> coefs, ArrayView<int> blocks, Av1LargeTransformArgs a)
    {
        int block = Locate(i, a, out int plane, out _, out _, out _, out _, out _);
        if (blocks[block * BlockInts] != Chosen) return;
        coefs[a.LevelsAt + i] = blocks[block * BlockInts + 1 + plane] != 0 ? coefs[a.LevelsAt + a.Kept + i] : 0;
    }

    internal static int Sample(int v, Av1FrameSeqEncodeParams p)
    {
        int white = (1 << p.BitDepth) - 1;
        return v < 0 ? 0 : v > white ? white : v;
    }

    /// <summary>The decoder's transform records (<see cref="Av1TxRec"/>) of the candidates: thread = a plane of a block.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RecordsKernel(Index1D i, ArrayView<int> blocks, ArrayView<int> records, Av1LargeTransformArgs a)
    {
        int b = i / 3, plane = i - b * 3, block = BlockOf(b, a, out _, out _);
        SidesOf(block, a, out int width, out int height);
        bool candidate = blocks[block * BlockInts] != 0;
        int size = TxOf(width >> Av1InterEncodeKernels.SsX(a.P, plane), height >> Av1InterEncodeKernels.SsY(a.P, plane));   // DCT_DCT is type 0
        records[i * Av1TxRec.Stride + Av1TxRec.SizeType] = candidate ? size | Av1TxRec.Valid | Av1TxRec.NonZero : 0;
        records[i * Av1TxRec.Stride + Av1TxRec.Eob] = StartOf(block, a) + PlaneOffset(a.P, width * height, plane);
    }

    /// <summary>Reconstruction: thread = sample.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ReconstructKernel(Index1D i, ArrayView<int> prediction, ArrayView<int> frame, ArrayView<int> blocks, ArrayView<int> work, Av1LargeTransformArgs a)
    {
        int block = Locate(i, a, out int plane, out _, out _, out _, out int col, out int row);
        if (blocks[block * BlockInts] != Chosen) return;
        PositionOf(block, a, out int miRow, out int miCol);
        int at = Av1InterEncodeKernels.PlaneAt(a.P, plane, miRow, miCol, out int stride) + row * stride + col;
        frame[at] = Sample(prediction[at] + (blocks[block * BlockInts + 1 + plane] != 0 ? work[i] : 0), a.P);
    }

    /// <summary>The grid: thread = mode-info cell. A chosen block's size and skip flag, and its entropy contexts to every unit's place in the slots.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PlaceKernel(Index1D i, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> blocks, Av1LargeTransformArgs a)
    {
        var p = a.P;
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        int block = ChosenAt(blocks, a, row, col), record = block * BlockInts, m = i * Av1Mi.Stride;
        if (blocks[record] != Chosen) return;
        SidesOf(block, a, out int width, out int height);
        int tx = TxOf(width, height);
        int y = blocks[record + 1], u = blocks[record + 2], v = blocks[record + 3];
        mi[m + Av1Mi.BSize] = SizeOf(a, width, height) + 1;
        mi[m + Av1Mi.TxSize] = tx;
        mi[m + Av1Mi.InterTxSize] = tx;
        mi[m + Av1Mi.Partition] = 0;
        mi[m + Av1Mi.Origin] = ((row & -(height >> 2)) << 16) | (col & -(width >> 2));
        mi[m + Av1Mi.Segment] = blocks[record + SegmentAt] & 7;
        mi[m + Av1Mi.QIndex] = blocks[record + SegmentAt] >> 3;
        mi[m + Av1Mi.Skip] = (y | u | v) == 0 ? 1 : 0;
        Av1InterEncodeKernels.SlotOf(p, row, col, a.CoefStride, out _, out int slotBase);
        coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, 0, row, col)] = y;
        if (((row & Av1InterEncodeKernels.SsY(p, 1)) | (col & Av1InterEncodeKernels.SsX(p, 1))) != 0) return;   // subsampled chroma has a context for each of its own units
        coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, 1, row, col)] = u;
        coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, 2, row, col)] = v;
    }

    /// <summary>
    /// The coefficients' symbols, after Av1InterEncodeKernels.SymbolizeKernel, whose threads and slots these are: a slot of a block with a side of more than 16 walks
    /// all of the block's entries and appends its <see cref="Share"/> of them to its own. The slots of a block follow each other in coding order.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CoefficientsKernel(Index1D idx, ArrayView<int> tab, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> sym, ArrayView<byte> levels,
        Av1FrameSeqEncodeParams p, Av1FrameBatchStrides s, int waveStart, int levelsAt)
    {
        int t = SerialThreadPlacement.WorkingThread(s.Placement, idx.X);
        if (t < 0) return;
        int g = t / s.WaveSlots, slot = waveStart + (t - g * s.WaveSlots);
        var tile = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        int sbCols = Av1InterEncodeKernels.SbCols(tile), sb = slot >> 4;
        int sbRow = sb / sbCols, sbCol = sb - sbRow * sbCols, miRow = tile.TileMiRowStart + sbRow * 16, miCol = tile.TileMiColStart + sbCol * 16;
        int place = Av1LargePartitionKernels.PlaceOf(mi, p, miRow, miCol, slot & 15, out _, out int kind32);
        Av1LargePartitionKernels.CellOf(place, kind32, ref miRow, ref miCol);
        if (!((miRow < tile.TileMiRowEnd) & (miCol < tile.TileMiColEnd) & (miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        int cell = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        Av1InterEncodeKernels.UnitsOf(mi[cell + Av1Mi.BSize] - 1, out int w4, out int h4);
        if ((w4 <= 4 & h4 <= 4) || mi[cell + Av1Mi.Skip] != 0) return;
        bool intra = mi[cell + Av1Mi.RefFrame] == 0;

        int part = slot & ((w4 * h4 >> 4) - 1), size4 = w4 > h4 ? w4 : h4, log2 = size4 == 16 ? 3 : 2;
        miRow = mi[cell + Av1Mi.Origin] >> 16; miCol = mi[cell + Av1Mi.Origin] & 0xFFFF;
        int block = ((miRow >> 4) * UnitCols(p) + (miCol >> 4)) * 4 + ((miRow >> 3) & 1) * 2 + ((miCol >> 3) & 1);
        long slotBase = (long)t * Av1SymbolStreamGpu.SlotIntsOf(p);
        int header = sym[slotBase], share = Share(p), from = part * share, n = 0;
        var room = sym.SubView(slotBase + header + 1, share);   // the slot's part: as many entries as the view has
        var tileCoefs = coefs.SubView((long)g * s.CoefStride, s.CoefStride);
        var lv = levels.SubView((long)t * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        // the block's levels: the halves or strips of an area have them one behind the other, those higher than wide apart from the others (KeepKernel)
        int start = levelsAt + BlockAt(p, block, log2) + (h4 > w4 ? Units(p) * UnitIntsOf(p) : 0) + ((miRow | miCol) & (size4 - 1)) * ((UnitIntsOf(p) >> (log2 == 3 ? 0 : 2)) / size4);
        // an intra block's luma may have four transforms of 16x16, each of a type of its own; as large as the block it has no other type than DCT_DCT
        int first = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, more = intra & log2 == 2 & mi[first + Av1Mi.InterTxSize] == 2 ? 3 : 0, planes = Av1InterEncodeKernels.Planes(p);
        for (int k = 0; k < planes + more; k++)
        {
            int plane = k < more ? 0 : k - more, unit = k <= more ? k : 0, across = w4, down = h4, w = w4 * 4 >> Av1InterEncodeKernels.SsX(p, plane), h = h4 * 4 >> Av1InterEncodeKernels.SsY(p, plane), type = 0, typeEntry = 0;
            int row = miRow, col = miCol, skipContext;
            if (more != 0 & plane == 0)
            {
                across = down = 4;
                w = h = 16;
                row += (unit >> 1) * 4;
                col += (unit & 1) * 4;
                type = mi[(row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.TxType];
                typeEntry = TypeEntry(tab, p.AllTypes != 0, false, 2, type, mi[first + Av1Mi.YMode]);
                skipContext = Av1TransformSplitKernels.SkipContext(tileCoefs, tile, sbCols, row, col, 4, 4);
            }
            else
            {
                skipContext = Av1FrameSequentialEncodeKernel.GetTxbSkipContext(tileCoefs, tile, sbCols, plane, row, col, across, down);
                if (!intra) typeEntry = InterType(plane, w, h);
            }
            int signContext = Av1FrameSequentialEncodeKernel.GetDcSignContext(tileCoefs, tile, sbCols, plane, row, col, across, down);
            Coefficients<Av1SlotShare>(tab, coefs, start + PlaneOffset(p, w4 * h4 * 16, plane) + unit * 256, false, room, 0, ref n, from, lv,
                w, h, plane, skipContext, signContext, typeEntry, type);
        }
        int own = n - from;
        sym[slotBase] = header + (own < 0 ? 0 : own < share ? own : share);
    }

    internal const int LevelsStride = 32 + 4;   // a column of 32 levels, then TX_PAD_HOR zeros

    /// <summary>Where the levels of a block have the one that the scan calls <paramref name="pos"/>: (column << <paramref name="log2"/>) + row.</summary>
    internal static int LevelAt(int pos, int log2) => (pos >> log2) * LevelsStride + (pos & ((1 << log2) - 1));

    /// <summary>
    /// The levels after the one at <paramref name="l"/>, which decide its probabilities: <paramref name="near"/> for its first symbol, <paramref name="sum"/> for what it has over 2.
    /// <paramref name="lines"/>: 0 where the transform goes both ways, 1 or 2 where it goes one way only (Av1Tables.TxTypeToClass).
    /// </summary>
    internal static void Around(ArrayView<byte> lv, int l, int lines, out int near, out int sum)
    {
        int a1 = lv[l + 1], a2 = lv[l + LevelsStride], a3 = lv[l + LevelsStride + 1];
        int b1 = a3, b2 = lv[l + 2], b3 = lv[l + 2 * LevelsStride];
        if (lines != 0)
        {
            // the next ones along the lines' own direction, instead of those around
            int step = lines == 1 ? LevelsStride : 1;
            b1 = lv[l + 2 * step]; b2 = lv[l + 3 * step]; b3 = lv[l + 4 * step];
        }
        near = (Three(a1) + Three(a2) + Three(b1) + Three(b2) + Three(b3) + 1) >> 1;
        sum = (a1 + a2 + b1 + 1) >> 1;
    }

    /// <summary>The table of where a block's levels end, one for each number of coefficients: 16 << <paramref name="area"/>.</summary>
    internal static int EndCdf(int area) => area == 0 ? Av1ContextLayout.EobFlagCdf16 : area == 1 ? Av1ContextLayout.EobFlagCdf32 : area == 2 ? Av1ContextLayout.EobFlagCdf64
        : area == 3 ? Av1ContextLayout.EobFlagCdf128 : area == 4 ? Av1ContextLayout.EobFlagCdf256 : area == 5 ? Av1ContextLayout.EobFlagCdf512 : Av1ContextLayout.EobFlagCdf1024;

    /// <summary>
    /// One transform block's symbols, the decoder's ReadCoeffsTxbAfterSkip inverted: a block of <paramref name="w"/> x <paramref name="h"/>, 4 to 64 each and equal or one two or four times
    /// the other, of transform type <paramref name="txType"/>, with its levels at <paramref name="at"/>, column by column, or row by row as the slots have them. <typeparamref name="TSink"/> writes them
    /// or adds up their prices. <paramref name="typeEntry"/>: the entry that says the transform type (<see cref="TypeEntry"/>), 0: none.
    /// A type with a transform one way only (V_DCT and so on) has a scan of its own, line after line, and contexts by the line.
    /// </summary>
    internal static void Coefficients<TSink>(ArrayView<int> tab, ArrayView<int> coefs, int at, bool byRows, ArrayView<int> sym, long symAt, ref int n, int from, ArrayView<byte> lv,
        int w, int h, int plane, int skipContext, int signContext, int typeEntry, int txType = 0) where TSink : struct, IAv1CoefficientSink
    {
        int across = Log4(w), down = Log4(h), context = (across + down + 1) >> 1;
        across = across < 3 ? across : 3; down = down < 3 ? down : 3;   // 64 points: the lower 32 frequencies
        int log2 = down + 2, coded = 1 << log2, all = 16 << (across + down);
        int type = plane == 0 ? 0 : 1, row = context * 2 + type, scan = tab[Av1Tables.ScanOffset + TxOf(w, h) * 16 + txType];
        int lines = txType == 0 ? 0 : tab[Av1Tables.TxTypeToClass + txType];   // 0: transforms both ways or none, 1: along the rows alone (a line is a column), 2: along the columns
        int eob = 0;
        for (int c = 0; c < all; c++)
        {
            int pos = tab[scan + c];
            if (coefs[at + Place(pos >> log2, pos & (coded - 1), w, h, byRows)] != 0) eob = c + 1;
        }
        default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(eob == 0 ? 1 : 0, Av1ContextLayout.TxbSkipCdf + (context * Av1KeyframeConstantsGpu.TxbSkipContexts + skipContext) * 3, 2));
        if (eob == 0) return;
        if (typeEntry != 0) default(TSink).Put(sym, symAt, ref n, from, typeEntry);

        // the end of the block: its power of two, then the rest
        int group = 1;
        while (group < 11 && tab[Av1Tables.EobGroupStart + group + 1] <= eob) group++;
        int offsetBits = tab[Av1Tables.EobOffsetBits + group], extra = eob - tab[Av1Tables.EobGroupStart + group];
        int area = across + down, flags = EndCdf(area);
        default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(group - 1, flags + (type * 2 + (lines == 0 ? 0 : 1)) * (area + 6), area + 5));
        if (offsetBits > 0)
        {
            int shift = offsetBits - 1;
            default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry((extra >> shift) & 1, Av1ContextLayout.EobExtraCdf + (row * Av1KeyframeConstantsGpu.EobCoefContexts + group - 3) * 3, 2));
            if (shift > 0) default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.BitsEntry(extra & ((1 << shift) - 1), shift));
        }

        // the levels with a border of zeros, for the contexts
        for (int k = 0; k < ((4 << across) + 4) * LevelsStride; k++) lv[k] = 0;
        for (int k = 0; k < all; k++)
        {
            int col = k >> log2, r = k & (coded - 1), v = Abs(coefs[at + Place(col, r, w, h, byRows)]);
            if (v != 0) lv[col * LevelsStride + r] = (byte)(v < 127 ? v : 127);
        }
        int offsets = tab[Av1Tables.NzMapCtxOffsetOffset + TxOf(w, h)], brRow = (context < 3 ? context : 3) * 2 + type;
        for (int c = eob - 1; c >= 0; c--)
        {
            bool last = c == eob - 1;
            int pos = tab[scan + c], col = pos >> log2, r = pos & (coded - 1), l = col * LevelsStride + r, level = lv[l];
            int line = lines == 1 ? col : r;
            Around(lv, l, lines, out int near, out int sum);
            int levelContext = last ? (c == 0 ? 0 : c <= all / 8 ? 1 : c <= all / 4 ? 2 : 3)
                : lines == 0 & pos == 0 ? 0 : (near < 4 ? near : 4) + tab[lines == 0 ? offsets + pos : Av1Tables.NzMapCtxOffset1d + line];
            int symbol = last ? (level < 3 ? level : 3) - 1 : Three(level);
            default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(symbol, last
                ? Av1ContextLayout.CoeffBaseEobCdf + (row * Av1KeyframeConstantsGpu.SigCoefContextsEob + levelContext) * 4
                : Av1ContextLayout.CoeffBaseCdf + (row * Av1KeyframeConstantsGpu.SigCoefContexts + levelContext) * 5, last ? 3 : 4));
            if (level > 2)
            {
                int br = (last ? 0 : sum < 6 ? sum : 6) + (pos == 0 ? 0 : (lines == 0 ? r < 2 & col < 2 : line == 0) ? 7 : 14);
                int cdf = Av1ContextLayout.CoeffBrCdf + (brRow * Av1KeyframeConstantsGpu.LevelContexts + br) * 5;
                int rest = level - 3;
                bool more = true;
                for (int k = 0; k < 4 & more; k++)
                {
                    int part = rest < 3 ? rest : 3;
                    default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(part, cdf, 4));
                    rest -= part;
                    more = part == 3;
                }
            }
        }

        // the signs, each with what its level has over 14
        for (int c = 0; c < eob; c++)
        {
            int pos = tab[scan + c], v = coefs[at + Place(pos >> log2, pos & (coded - 1), w, h, byRows)], level = Abs(v);
            if (level != 0)
            {
                int sign = v < 0 ? 1 : 0;
                default(TSink).Put(sym, symAt, ref n, from, c == 0 ? Av1SymbolStreamGpu.NamedEntry(sign, Av1ContextLayout.DcSignCdf + (type * 3 + signContext) * 3, 2)
                    : Av1SymbolStreamGpu.BitsEntry(sign, 1));
                if (level > 14)
                {
                    int x = level - 14, length = 0;   // Golomb: as many zeros as x has bits after its first, then x
                    for (int y = x; y != 0; y >>= 1) length++;
                    if (length > 1) default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.BitsEntry(0, length - 1));
                    default(TSink).Put(sym, symAt, ref n, from, Av1SymbolStreamGpu.BitsEntry(x, length));
                }
            }
        }
    }

    private static int Three(int v) => v < 3 ? v : 3;

    internal static int Place(int col, int row, int w, int h, bool byRows) => byRows ? row * w + col : col * h + row;

    /// <summary>What says that an inter block's luma transform is DCT_DCT, of the reduced set; 0 for chroma, whose type follows, and 64 points, which have no other.</summary>
    internal static int InterType(int plane, int w, int h)
        => plane != 0 | w == 64 | h == 64 ? 0 : Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.InterExtTxCdf + (3 * 4 + Log4(w < h ? w : h)) * 17, 2);

    /// <summary>
    /// What says a luma block's transform type (the decoder's ReadLumaTxType inverted), of the reduced sets or of all that a block of its size may have: <paramref name="log4"/> 0 to 2 for
    /// 4x4 to 16x16; <paramref name="mode"/>: an intra block's, or the one its filter stands for.
    /// </summary>
    internal static int TypeEntry(ArrayView<int> tab, bool all, bool inter, int log4, int type, int mode)
    {
        int set = TypeSet(tab, all, inter, log4), types = tab[Av1Tables.NumExtTxSet + set], symbol = 0;
        for (int k = 1; k < 16; k++)
            if (k < types & tab[Av1Tables.ExtTxInv + set * 16 + k] == type) symbol = k;
        int row = tab[Av1Tables.ExtTxSetIndex + (inter ? 6 : 0) + set] * 4 + log4;
        return Av1SymbolStreamGpu.NamedEntry(symbol, inter ? Av1ContextLayout.InterExtTxCdf + row * 17 : Av1ContextLayout.IntraExtTxCdf + (row * 13 + mode) * 17, types);
    }

    /// <summary>The types a block may have (EXT_TX_SET; Av1Tables.ExtTxInv lists them).</summary>
    internal static int TypeSet(ArrayView<int> tab, bool all, bool inter, int log4) => all ? tab[Av1Tables.ExtTxSetLookup + (inter ? 2 : 0) + (log4 == 2 ? 1 : 0)] : inter ? 1 : 2;
}

/// <summary>What the encoder makes of a block's symbols: a transform block's (Av1LargeTransformKernels), an inter mode's (Av1InterEncodeKernels).</summary>
internal interface IAv1CoefficientSink
{
    /// <summary>The next entry (Av1SymbolStreamGpu). What <paramref name="n"/> counts, and what is at <paramref name="at"/> of <paramref name="to"/>, is the sink's.</summary>
    void Put(ArrayView<int> to, long at, ref int n, int from, int entry);
}

/// <summary>Writes the symbols: entry number n of the block, kept if it is one of the slot's, which start at <c>from</c> and are as many as the view takes.</summary>
internal struct Av1SlotShare : IAv1CoefficientSink
{
    public void Put(ArrayView<int> to, long at, ref int n, int from, int entry)
    {
        if (n >= from & n - from < to.IntLength) to[at + (n - from)] = entry;
        n++;
    }
}

/// <summary>Writes every symbol, as Av1SymbolStreamGpu.Named does.</summary>
internal struct Av1EverySymbol : IAv1CoefficientSink
{
    public void Put(ArrayView<int> to, long at, ref int n, int from, int entry)
    {
        n++;
        to[at + n] = entry;
    }
}

/// <summary>Adds up what the symbols cost, 512 a bit, with the CDFs and prices of Av1LargeTransformKernels.PricesLength ints.</summary>
internal struct Av1SymbolPrice : IAv1CoefficientSink
{
    public void Put(ArrayView<int> to, long at, ref int n, int from, int entry) => n += Of(to, entry);

    public static int Of(ArrayView<int> prices, int entry)
    {
        if (entry < 0) return ((entry >> 24) & 31) << 9;
        int cdf = entry & 0x3FFF, s = (entry >> 14) & 15;
        int probability = (s > 0 ? prices[cdf + s - 1] : Av1RangeEncoderGpu.CdfProbTop) - prices[cdf + s];
        return prices[Av1ContextLayout.Size + (probability >> 6)];
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 intra blocks of 32x32 (TX_32X32 for luma; chroma TX_16X16, with full chroma TX_32X32, with 4:2:2 TX_16X32) in key frames and pictures: areas where four
// blocks of 16x16 say the same mode four times and share their low frequencies between four transforms. aomenc without blocks above 16x16 makes key frames of
// 352x288 4 to 17 % larger at the quantizers a film's key frames have, with those of 32x32 4 to 6 % (2026-12-25).
//
// The waves of Av1InterEncodeKernels.IntraResidualKernel then go by blocks of 32x32: a block's four 16x16 positions one after another, each with its own choice of blocks,
// then this: is the area one block instead?
//   1. Residual (thread = candidate of a block): the decoder's prediction from the reconstruction around the block, for the modes without a direction, up, left, and the
//      directions its quarters took; what the source leaves over.
//   2. Transform (thread = coefficient), columns, then rows, as the sum it is (Av1LargeTransformKernels.TransformKernel says why).
//   3. Cost (thread = candidate): the levels that cost the least, by the price of their symbols (Av1LevelChoice).
//      Then, where blocks say their transforms' size: luma in four transforms of 16x16, each predicted from those before it, in the modes that are the cheapest with one (PickKernel, then
//      Av1InterEncodeKernels.IntraResidualKernel, whose passes those of a smaller block are, too).
//   4. Choice (thread = block): the cheapest mode for luma, then for chroma, against what the quarters cost. Where the block wins: its prediction, levels and mode info
//      take the quarters' places.
//   5. The decoder's inverse transform (Av1ReconKernels.InverseTransformKernel), then the reconstruction (thread = sample).
// The symbols are written as those of the inter blocks of this size (Av1LargeTransformKernels.CoefficientsKernel).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

internal static partial class Av1LargeIntraKernels
{
    /// <summary>Candidates of a block's luma, and of its chroma (U and V together): the seven of <see cref="ModeOf"/>, then one for each quarter.</summary>
    private const int Fixed = 7, PlaneCandidates = Fixed + 4;

    /// <summary>Threads of a block in the launches by candidate.</summary>
    public const int Candidates = 2 * PlaneCandidates;

    /// <summary>
    /// Ints of a block's record: its state (0: none, <see cref="Possible"/>, <see cref="Chosen"/>), its quantizer index, the entropy context of each plane, then a word for each
    /// candidate (0: none; else the mode + 1 | (angle delta + 3) &lt;&lt; 8), then their costs, two ints each. For the other shapes: whether the area could have been a block, the least it
    /// costs so far, the modes of its quarters (mode | (angle delta + 3) &lt;&lt; 8; luma's, then chroma's), and the records of the ways to divide it.
    /// </summary>
    public const int BlockInts = LanesAt + Shapes * LaneRecordInts;
    private const int PossibleAt = ModesAt + 3 * Candidates, LeastAt = PossibleAt + 1, QuartersAt = LeastAt + 2, LanesAt = QuartersAt + 8;
    private const int QuantizerAt = 1, ContextsAt = 2, ModesAt = 5, CostsAt = ModesAt + Candidates, Possible = 1, Chosen = 2;

    private const int DcPred = 0, VPred = 1, HPred = 2, D67Pred = 8, Side = 32, Units4 = 8, Block32x32 = 9;

    /// <summary>A candidate's prediction with its neighbours: the row above, the column to the left, both twice the block's length and the corner between.</summary>
    private const int PictureStride = 2 * Side + 1;

    /// <summary>Ints of a thread's scratch: that picture, then the predictor's.</summary>
    public const int ScratchInts = PictureStride * PictureStride + Av1IntraPred.ScratchInts;

    /// <summary>Ints of a block's samples: Y, U, V, each plane's column by column.</summary>
    public static int SamplesOf(Av1FrameSeqEncodeParams p) => Side * Side + 2 * ChromaOf(p);

    /// <summary>Ints of a block's candidates: luma's, then chroma's (U and V of each).</summary>
    public static int CandidateIntsOf(Av1FrameSeqEncodeParams p) => PlaneCandidates * SamplesOf(p);

    private static int ChromaOf(Av1FrameSeqEncodeParams p) => p.Monochrome != 0 ? 0 : Side * Side >> (Av1InterEncodeKernels.SsX(p, 1) + Av1InterEncodeKernels.SsY(p, 1));

    /// <summary>Where a candidate's samples of a plane start in its block's.</summary>
    private static int CandidateAt(Av1FrameSeqEncodeParams p, int candidate, int plane)
        => candidate < PlaneCandidates ? candidate * Side * Side : PlaneCandidates * Side * Side + (candidate - PlaneCandidates) * 2 * ChromaOf(p) + (plane == 2 ? ChromaOf(p) : 0);

    /// <summary>The modes every block tries: DC, up, left, the three smooth ones and Paeth.</summary>
    private static int ModeOf(int candidate) => candidate < 3 ? candidate : candidate + 6;

    private static bool Directional(int mode) => mode >= VPred & mode <= D67Pred;

    private static int Log2(int n) => n == 32 ? 5 : 4;

    /// <summary>The luma or chroma mode, and its angle delta, of the first block in a quarter.</summary>
    private static int QuarterMode(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int miRow, int miCol, int quarter, bool luma, out int delta)
    {
        int m = ((miRow + (quarter >> 1) * 4) * p.FrameMiCols + miCol + (quarter & 1) * 4) * Av1Mi.Stride, angles = mi[m + Av1Mi.AngleDelta];
        delta = (luma ? angles & 15 : angles >> 4) - 3;
        return mi[m + (luma ? Av1Mi.YMode : Av1Mi.UvMode)];
    }

    /// <summary>
    /// Residual: thread = a candidate of a block (args.FirstStep: the first of the launch; args.Start: the wave's first block). Writes the candidate to
    /// <paramref name="blocks"/>, and what its prediction leaves over to <paramref name="work"/>.
    /// </summary>
    public static void ResidualKernel(Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> work, ArrayView<int> blocks, ArrayView<int> tab, ArrayView<int> mi,
        ArrayView<int> scratch, Av1ResidualArgs args)
    {
        var p = args.P;
        int thread = args.FirstStep + i, block = thread / Candidates, candidate = thread - block * Candidates, record = block * BlockInts;
        bool inside = Av1InterEncodeKernels.IntraPosition(p, args.Diagonal, args.Start + block, 1, out int miRow, out int miCol);
        inside &= (miRow + Units4 <= p.FrameMiRows) & (miCol + Units4 <= p.FrameMiCols);
        int cell = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, luma = candidate < PlaneCandidates ? 1 : 0, index = luma != 0 ? candidate : candidate - PlaneCandidates;
        bool alike = inside & (luma != 0 | p.Monochrome == 0);
        int quantizer = 0, choice = 0;
        if (inside)
        {
            quantizer = mi[cell + Av1Mi.QIndex];
            for (int k = 1; k < 4; k++)
            {
                int quarter = ((miRow + (k >> 1) * 4) * p.FrameMiCols + miCol + (k & 1) * 4) * Av1Mi.Stride;
                alike &= mi[quarter + Av1Mi.RefFrame] == 0 & mi[quarter + Av1Mi.QIndex] == quantizer & mi[quarter + Av1Mi.Segment] == mi[cell + Av1Mi.Segment];
            }
            alike &= mi[cell + Av1Mi.RefFrame] == 0;
        }
        if (candidate == 0)
        {
            blocks[record] = alike ? Possible : 0;
            blocks[record + PossibleAt] = alike ? 1 : 0;
            blocks[record + QuantizerAt] = quantizer;
        }
        if (alike)
        {
            Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out _);
            int mode = 0, delta = 0;
            if (index < Fixed)
            {
                mode = ModeOf(index);
                choice = 1;
            }
            else
            {
                // a quarter's direction, unless one before it has the same, or it reads below left what comes only later
                int quarter = index - Fixed;
                mode = QuarterMode(mi, p, miRow, miCol, quarter, luma != 0, out delta);
                blocks[record + QuartersAt + (luma != 0 ? 0 : 4) + quarter] = mode | (delta + 3) << 8;
                choice = Directional(mode) & !((mode == VPred | mode == HPred) & delta == 0) ? 1 : 0;
                for (int k = 0; k < quarter; k++)
                {
                    int other = QuarterMode(mi, p, miRow, miCol, k, luma != 0, out int angle);
                    if (other == mode & angle == delta) choice = 0;
                }
                if (choice != 0 && tab[Av1Tables.ModeToAngleMap + mode] + delta * 3 > 180 && Av1InterEncodeKernels.LargeNeedsLater(tab, 1 - luma, miRow, miCol, tile, p)) choice = 0;
            }
            if (choice != 0) choice = (mode + 1) | (delta + 3) << 8;
            if (choice != 0)
            {
                int planes = luma != 0 ? 1 : 2, pictureAt = i * ScratchInts, sAt = pictureAt + PictureStride * PictureStride, at = pictureAt + PictureStride + 1;
                for (int k = 0; k < planes; k++)
                {
                    int plane = luma != 0 ? 0 : 1 + k, ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), w = Side >> ssx, h = Side >> ssy;
                    int from = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride);
                    bool up = miRow > tile.TileMiRowStart, left = miCol > tile.TileMiColStart;
                    int right = (tile.TileMiColEnd - miCol) * 4 >> ssx, bottom = (tile.TileMiRowEnd - miRow) * 4 >> ssy;   // the tile's end, from the block's start
                    for (int n = 0; n < 2 * Side; n++)
                    {
                        if (up & n < 2 * w & n < right) scratch[at - PictureStride + n] = frame[from - stride + n];
                        if (left & n < 2 * h & n < bottom) scratch[at + n * PictureStride - 1] = frame[from + n * stride - 1];
                    }
                    if (up & left) scratch[at - PictureStride - 1] = frame[from - stride - 1];
                    int edge = Av1InterEncodeKernels.EdgeType(mi, miRow, miCol, plane, tile, p.FrameMiCols);
                    Av1InterEncodeKernels.PredictIntra(scratch, at, PictureStride, tab, scratch, sAt, Av1LargeTransformKernels.TxOf(w, h), mode, delta * 3, -1,
                        (args.Modes & Av1InterEncodeKernels.WithEdgeFilter) != 0, edge, plane, w, h, Block32x32, miRow, miCol, tile, p);
                    int to = block * CandidateIntsOf(p) + CandidateAt(p, candidate, plane);
                    for (int n = 0; n < w * h; n++)
                    {
                        int col = n / h, row = n - col * h, x = col, y = row;
                        work[to + n] = Av1LargeTransformKernels.Source(src, p, plane, miRow, miCol, ref x, ref y) - scratch[at + y * PictureStride + x];
                    }
                }
            }
        }
        blocks[record + ModesAt + candidate] = choice;
    }

    /// <summary>The transform type of a candidate's chroma: what the decoder derives from the mode for 16x16; larger ones, and luma, are DCT_DCT.</summary>
    private static int TypeOf(ArrayView<int> tab, int plane, int w, int h, int mode) => plane == 0 | w + h > 32 ? 0 : tab[Av1Tables.UvModeToTxType + mode];

    /// <summary>
    /// One direction of the transform: thread = output. <paramref name="pass"/> 0: the columns, from the first half of <paramref name="work"/> to the second (args.Half); 1: the rows, back.
    /// The coefficients are 8x orthonormal at every size, as Av1InterEncodeKernels.Trim takes them.
    /// </summary>
    public static void TransformKernel(Index1D i, ArrayView<int> work, ArrayView<int> cosines, ArrayView<int> blocks, ArrayView<int> tab, Av1ResidualArgs args, int pass)
    {
        var p = args.P;
        int ints = CandidateIntsOf(p), block = i / ints, k = i - block * ints, lumas = PlaneCandidates * Side * Side, chroma = ChromaOf(p);
        bool luma = k < lumas;
        int candidate = luma ? k / (Side * Side) : PlaneCandidates + (k - lumas) / (2 * chroma);
        int choice = blocks[block * BlockInts + ModesAt + candidate];
        if (blocks[block * BlockInts] == 0 | choice == 0) return;
        int plane = luma ? 0 : k - CandidateAt(p, candidate, 1) < chroma ? 1 : 2, start = block * ints + CandidateAt(p, candidate, plane);
        int w = Side >> Av1InterEncodeKernels.SsX(p, plane), h = Side >> Av1InterEncodeKernels.SsY(p, plane), type = TypeOf(tab, plane, w, h, (choice & 255) - 1);
        bool sine = tab[(pass == 0 ? Av1Tables.VtxTab : Av1Tables.HtxTab) + type] != 0;
        int n = pass == 0 ? h : w, lines = pass == 0 ? w : h, frequency = (i - start) / lines, line = i - start - frequency * lines;
        int from = (pass == 0 ? 0 : args.Half) + start + line * n, to = (pass == 0 ? args.Half : 0) + i;
        // a DCT's cosines, cos((2 k + 1) f pi / 2n), or an ADST's sines, sin((2 k + 1) (2 f + 1) pi / 4n), in steps of pi / 128
        int step = 64 / n, extra = p.BitDepth - 8, split = pass == 0 ? extra : 10, mask = (1 << split) - 1;
        int high = 0, low = 0;
        for (int s = 0; s < n; s++)
        {
            int v = work[from + s], angle = sine ? 64 - (2 * s + 1) * (2 * frequency + 1) * (step >> 1) : frequency == 0 ? 32 : (2 * s + 1) * frequency * step, c = cosines[angle & 255];
            high += (v >> split) * c;
            low += (v & mask) * c;
        }
        // six fraction bits after the columns, less those above 8; after the rows the plain sums at 16x16, half of them at 32x32, 0.7071 of them at 16x32
        int shift = pass == 0 ? 8 : w + h == 32 ? 10 - extra : w == h ? 11 - extra : 8 - extra, value = (high + (low >> split) + (shift > 0 ? 1 << (shift - 1) : 0)) >> shift;
        work[to] = pass == 1 & w != h ? (value * 181 + 512) >> 10 : value;
    }

    /// <summary>Cost: thread = a candidate of a block (args.FirstStep: the first of the launch): the levels that cost the least (Av1LevelChoice) in place of the coefficients, and what they cost.</summary>
    public static void CostKernel(Index1D i, ArrayView<int> work, ArrayView<int> blocks, ArrayView<int> tab, ArrayView<int> coefs, ArrayView<byte> levels,
        Av1ResidualArgs args)
    {
        int thread = args.FirstStep + i, block = thread / Candidates, candidate = thread - block * Candidates, record = block * BlockInts, choice = blocks[record + ModesAt + candidate];
        if (blocks[record] == 0 | choice == 0) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, blocks[record + QuantizerAt], true);
        var p = args.P;
        int planes = candidate < PlaneCandidates ? 1 : 2;
        Av1InterEncodeKernels.IntraPosition(p, args.Diagonal, args.Start + block, 1, out int miRow, out int miCol);
        int tileIndex = Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out _), sbCols = Av1InterEncodeKernels.SbCols(tile);
        var tileCoefs = coefs.SubView((long)tileIndex * args.CoefStride, args.CoefStride);
        var lv = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        long cost = 0;
        for (int k = 0; k < planes; k++)
        {
            int plane = candidate < PlaneCandidates ? 0 : 1 + k, w = Side >> Av1InterEncodeKernels.SsX(p, plane), h = Side >> Av1InterEncodeKernels.SsY(p, plane);
            int at = block * CandidateIntsOf(p) + CandidateAt(p, candidate, plane), type = TypeOf(tab, plane, w, h, (choice & 255) - 1);
            int matrixAt = Av1InterEncodeKernels.MatrixOf(p, tab, plane, w, h, type);
            int divided = matrixAt < 0 ? 0 : w * h;
            for (int n = 0; n < divided; n++)
            {
                int m = tab[matrixAt + n], v = work[at + n], a = ((v < 0 ? -v : v) * 32 + (m >> 1)) / m;   // as Av1InterEncodeKernels.ThroughMatrix; both go column by column
                work[at + n] = v < 0 ? -a : a;
            }
            var quantizer = Av1InterEncodeKernels.OfPlane(args, plane);
            int skipContext = Av1FrameSequentialEncodeKernel.GetTxbSkipContext(tileCoefs, tile, sbCols, plane, miRow, miCol, Units4, Units4);
            int signContext = Av1FrameSequentialEncodeKernel.GetDcSignContext(tileCoefs, tile, sbCols, plane, miRow, miCol, Units4, Units4);
            cost += Av1InterEncodeKernels.Weighed(Av1LevelChoice.Choose(tab, tab.SubView(args.PricesAt, Av1LargeTransformKernels.PricesLength), work, at, false, w, h, plane, type, 0,
                skipContext, signContext, quantizer.QDc, quantizer.QAc, quantizer.Lambda, args.DeadZone, lv), Av1InterEncodeKernels.WeightOf(p, plane));
            Av1LevelChoice.Keep(work, at, false, w, h, quantizer.QDc, quantizer.QAc, args.DeadZone, lv);
        }
        Av1InterEncodeKernels.SetLong(blocks, record + CostsAt + 2 * candidate, cost);
    }

    /// <summary>The candidate of the least cost with what its mode costs, of luma's (<paramref name="group"/> 0) or of chroma's, beside the luma mode <paramref name="luma"/>.</summary>
    private static int Cheapest(ArrayView<int> blocks, int record, ArrayView<int> tab, ArrayView<int> mi, Av1ResidualArgs args, int cell, int above, int left, int group, int luma, out long least)
    {
        least = long.MaxValue;
        int chosen = group * PlaneCandidates;
        for (int k = 0; k < PlaneCandidates; k++)
        {
            int candidate = group * PlaneCandidates + k, choice = blocks[record + ModesAt + candidate];
            if (choice != 0)
            {
                int price = Av1InterEncodeKernels.ModePrice(tab, args.PricesAt, mi, cell, above, left, group, Block32x32, args.Modes, (choice & 255) - 1, (choice >> 8) - 3, -1, 0, 0,
                    luma);
                long cost = Av1InterEncodeKernels.Long(blocks, record + CostsAt + 2 * candidate) + ((long)args.Lambda * price >> 9);
                if (cost < least) { least = cost; chosen = candidate; }
            }
        }
        return chosen;
    }

    /// <summary>
    /// Thread = block: its luma modes in line (Av1InterEncodeKernels.Line) by what they cost with one transform, and what luma may cost with four at most, to its thread's place in
    /// <paramref name="scratch"/>, where Av1InterEncodeKernels.IntraResidualKernel tries them.
    /// </summary>
    public static void PickKernel(Index1D i, ArrayView<int> blocks, ArrayView<int> tab, ArrayView<int> mi, ArrayView<int> scratch, Av1ResidualArgs args)
    {
        int record = i * BlockInts, threadAt = args.ScratchStart + i * Av1InterEncodeKernels.IntraScratchInts, joinedAt = threadAt + Av1InterEncodeKernels.JoinedAt;
        int lineAt = threadAt + Av1InterEncodeKernels.RunnersAt, runners = args.Modes >> Av1InterEncodeKernels.RunnersShift & 15;
        scratch[joinedAt] = 0;
        if (blocks[record] == 0) return;
        Av1InterEncodeKernels.IntraPosition(args.P, args.Diagonal, args.Start + i, 1, out int miRow, out int miCol);
        args = Av1QuantizerSteps.OfBlock(args, tab, blocks[record + QuantizerAt], true);
        var p = args.P;
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out _);
        int cell = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        int above = miRow > tile.TileMiRowStart ? cell - p.FrameMiCols * Av1Mi.Stride : -1, left = miCol > tile.TileMiColStart ? cell - Av1Mi.Stride : -1;
        for (int k = -1; k < PlaneCandidates; k++)
        {
            int choice = k < 0 ? 0 : blocks[record + ModesAt + k];
            long cost = 0, price = 0;
            if (choice != 0)
            {
                price = (long)args.Lambda * Av1InterEncodeKernels.ModePrice(tab, args.PricesAt, mi, cell, above, left, 0, Block32x32, args.Modes, (choice & 255) - 1, (choice >> 8) - 3, -1, 0, 0) >> 9;
                cost = Av1InterEncodeKernels.Long(blocks, record + CostsAt + 2 * k) + price;
            }
            if (k < 0 | choice != 0) Av1InterEncodeKernels.Line(scratch, lineAt, runners, choice, cost, price);   // (first emptied)
        }
        scratch[joinedAt] = 1;
        Av1InterEncodeKernels.SetLong(scratch, joinedAt + 1, Av1InterEncodeKernels.Long(scratch, lineAt + 1)
            + ((long)args.Lambda * Av1InterEncodeKernels.DepthPrice(tab, args.PricesAt, mi, tile, miRow, miCol, Block32x32, Units4, Units4, 0) >> 9));
    }

    /// <summary>
    /// Choice: thread = block. The cheapest mode of luma, then of chroma with luma's in its context, against the quarters (their costs are at args.CostsAt of
    /// <paramref name="scratch"/>, as Av1InterEncodeKernels.IntraResidualKernel left them). A chosen block's prediction to <paramref name="frame"/>, its levels to the large blocks' part of
    /// <paramref name="coefs"/> (args.LevelsAt), what a decoder makes of them to the second half of <paramref name="work"/> with <paramref name="records"/> for its inverse transform,
    /// its mode info and entropy contexts to every cell.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> frame, ArrayView<int> coefs, ArrayView<int> work, ArrayView<int> blocks, ArrayView<int> records, ArrayView<int> tab,
        ArrayView<int> mi, ArrayView<int> scratch, Av1ResidualArgs args)
    {
        int record = i * BlockInts;
        for (int plane = 0; plane < 3; plane++) records[(i * 3 + plane) * Av1TxRec.Stride + Av1TxRec.SizeType] = 0;
        if (blocks[record] == 0) return;
        Av1InterEncodeKernels.IntraPosition(args.P, args.Diagonal, args.Start + i, 1, out int miRow, out int miCol);
        args = Av1QuantizerSteps.OfBlock(args, tab, blocks[record + QuantizerAt], true);
        var p = args.P;
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out _);
        int cell = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        int above = miRow > tile.TileMiRowStart ? cell - p.FrameMiCols * Av1Mi.Stride : -1, left = miCol > tile.TileMiColStart ? cell - Av1Mi.Stride : -1;
        // luma in four transforms, where that costs less
        int threadAt = args.ScratchStart + i * Av1InterEncodeKernels.IntraScratchInts, joinedAt = threadAt + Av1InterEncodeKernels.JoinedAt, lumaAt = threadAt + Av1InterEncodeKernels.JoinedLumaAt;
        bool sizes = (args.Modes & Av1InterEncodeKernels.WithDepths) != 0, four4 = sizes && scratch[joinedAt] != 0;
        int groups = p.Monochrome != 0 ? 1 : 2, chosenLuma = 0, chosenChroma = PlaneCandidates, y = 0;
        long total = 0;
        for (int group = 0; group < groups; group++)
        {
            int chosen = Cheapest(blocks, record, tab, mi, args, cell, above, left, group, (y & 255) - 1, out long least);
            if (group == 0)
            {
                chosenLuma = chosen;
                y = blocks[record + ModesAt + chosen];
                if (four4)
                {
                    y = scratch[joinedAt];
                    least = Av1InterEncodeKernels.Long(scratch, joinedAt + 1);
                }
            }
            else chosenChroma = chosen;
            total += least;
        }
        long quarters = 0;
        for (int k = 0; k < 4; k++) quarters += Av1InterEncodeKernels.Long(scratch, args.CostsAt + (i * 4 + k) * 2);
        // one block says so, and that it is not skipped; four say that they are (the rest is in what they cost)
        var prices = tab.SubView(args.PricesAt, Av1LargeTransformKernels.PricesLength);
        int skips = (above >= 0 ? mi[above + Av1Mi.Skip] : 0) + (left >= 0 ? mi[left + Av1Mi.Skip] : 0);
        int whole = Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, miRow, miCol, 2, 0) + Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(0, Av1ContextLayout.SkipTxfmCdfs + skips * 3, 2));
        if (sizes & !four4) whole += Av1InterEncodeKernels.DepthPrice(tab, args.PricesAt, mi, tile, miRow, miCol, Block32x32, Units4, Units4, 0);   // (four transforms' is in what they cost)
        int four = Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, miRow, miCol, 2, 3);
        bool wins = total + ((long)args.Lambda * (whole - four) >> 9) < quarters;
        Av1InterEncodeKernels.SetLong(blocks, record + LeastAt, wins ? total + ((long)args.Lambda * whole >> 9) : quarters + ((long)args.Lambda * four >> 9));
        if (!wins)
        {
            blocks[record] = 0;
            return;
        }
        blocks[record] = Chosen;
        int planes = p.Monochrome != 0 ? 1 : 3, sAt = threadAt, any = 0;
        int levelsAt = args.LevelsAt + Av1LargeTransformKernels.Block32At(p, miRow, miCol), samplesAt = args.Half + i * SamplesOf(p);
        if (four4)
        {
            // their levels row by row to column by column, as large blocks have them
            int at = Av1InterEncodeKernels.PlaneAt(p, 0, miRow, miCol, out int stride);
            for (int n = 0; n < 1024; n++)
            {
                coefs[levelsAt + (n & ~255) + (n & 15) * 16 + (n >> 4 & 15)] = scratch[lumaAt + 1152 + n];
                frame[at + (n >> 5) * stride + (n & 31)] = scratch[lumaAt + n];
            }
            for (int n = 0; n < 64; n++) any |= scratch[lumaAt + 1024 + n];
            blocks[record + ContextsAt] = 0;
        }
        for (int plane = four4 ? 1 : 0; plane < planes; plane++)
        {
            int candidate = plane == 0 ? chosenLuma : chosenChroma, choice = blocks[record + ModesAt + candidate], mode = (choice & 255) - 1, delta = (choice >> 8) - 3;
            int w = Side >> Av1InterEncodeKernels.SsX(p, plane), h = Side >> Av1InterEncodeKernels.SsY(p, plane), type = TypeOf(tab, plane, w, h, mode);
            int from = i * CandidateIntsOf(p) + CandidateAt(p, candidate, plane), planeAt = plane == 0 ? 0 : Side * Side + (plane - 1) * ChromaOf(p);
            var quantizer = Av1InterEncodeKernels.OfPlane(args, plane);
            int matrixAt = Av1InterEncodeKernels.MatrixOf(p, tab, plane, w, h, type), scale = w * h > 256 ? 1 : 0, most = 1 << (7 + p.BitDepth), sum = 0, dc = 0;
            for (int n = 0; n < w * h; n++)
            {
                int v = work[from + n], q = n == 0 ? quantizer.QDc : quantizer.QAc, level = v < 0 ? -v : v;
                sum += level;
                // read_coeffs_txb's dequantization
                int value = (int)(((long)level * Av1InterEncodeKernels.StepOf(tab, matrixAt, n, q)) & 0xFFFFFF) >> scale;
                if (n == 0) dc = v;
                coefs[levelsAt + planeAt + n] = v;
                work[samplesAt + planeAt + n] = v < 0 ? (value > most ? -most : -value) : value >= most ? most - 1 : value;
            }
            any |= sum;
            blocks[record + ContextsAt + plane] = sum == 0 ? 0 : Av1TxbCommonGpu.SetDcSign(sum < Av1TxbCommonGpu.CoeffContextMask ? sum : Av1TxbCommonGpu.CoeffContextMask, dc);
            int transform = (i * 3 + plane) * Av1TxRec.Stride;
            records[transform + Av1TxRec.SizeType] = sum == 0 ? 0 : Av1LargeTransformKernels.TxOf(w, h) | type << 8 | Av1TxRec.Valid | Av1TxRec.NonZero;
            records[transform + Av1TxRec.Eob] = samplesAt + planeAt;
            int at = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride), edge = Av1InterEncodeKernels.EdgeType(mi, miRow, miCol, plane, tile, p.FrameMiCols);
            Av1InterEncodeKernels.PredictIntra(frame, at, stride, tab, scratch, sAt, Av1LargeTransformKernels.TxOf(w, h), mode, delta * 3, -1,
                (args.Modes & Av1InterEncodeKernels.WithEdgeFilter) != 0, edge, plane, w, h, Block32x32, miRow, miCol, tile, p);
        }
        int uv = p.Monochrome != 0 ? 1 | 3 << 8 : blocks[record + ModesAt + chosenChroma];
        for (int k = 0; k < Units4 * Units4; k++)
        {
            int row = miRow + (k >> 3), col = miCol + (k & 7), m = (row * p.FrameMiCols + col) * Av1Mi.Stride;
            mi[m + Av1Mi.BSize] = Block32x32 + 1;
            mi[m + Av1Mi.Partition] = 0;
            mi[m + Av1Mi.TxSize] = four4 ? 2 : 3;
            mi[m + Av1Mi.InterTxSize] = four4 ? 2 : 3;
            mi[m + Av1Mi.TxType] = four4 ? scratch[lumaAt + 1088 + k] : 0;
            mi[m + Av1Mi.Origin] = (miRow << 16) | miCol;
            mi[m + Av1Mi.YMode] = (y & 255) - 1;
            mi[m + Av1Mi.UvMode] = (uv & 255) - 1;
            mi[m + Av1Mi.AngleDelta] = (y >> 8) | (uv >> 8) << 4;
            mi[m + Av1Mi.FilterIntra] = 0;
            mi[m + Av1Mi.PaletteSize] = 0;
            mi[m + Av1Mi.Cfl] = 0;
            mi[m + Av1Mi.Skip] = any == 0 ? 1 : 0;
            Av1InterEncodeKernels.SlotOf(p, row, col, args.CoefStride, out _, out int slotBase);
            for (int plane = 0; plane < planes; plane++)
                if (((row & Av1InterEncodeKernels.SsY(p, plane)) | (col & Av1InterEncodeKernels.SsX(p, plane))) == 0)   // subsampled chroma has a context for each of its own units
                    coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, row, col)] = plane == 0 & four4 ? scratch[lumaAt + 1024 + k] : blocks[record + ContextsAt + plane];
        }
    }

    /// <summary>Reconstruction: thread = sample of a block: what the decoder's inverse transform made of the levels, on the prediction.</summary>
    public static void ReconstructKernel(Index1D i, ArrayView<int> frame, ArrayView<int> work, ArrayView<int> blocks, Av1ResidualArgs args)
    {
        var p = args.P;
        int samples = SamplesOf(p), block = i / samples, k = i - block * samples, chroma = ChromaOf(p);
        int plane = k < Side * Side ? 0 : k < Side * Side + chroma ? 1 : 2;
        if (blocks[block * BlockInts] != Chosen || blocks[block * BlockInts + ContextsAt + plane] == 0) return;
        Av1InterEncodeKernels.IntraPosition(p, args.Diagonal, args.Start + block, 1, out int miRow, out int miCol);
        k -= plane == 0 ? 0 : Side * Side + (plane - 1) * chroma;
        int h = Side >> Av1InterEncodeKernels.SsY(p, plane), col = k / h;
        int at = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride) + (k - col * h) * stride + col;
        frame[at] = Av1LargeTransformKernels.Sample(frame[at] + work[args.Half + i], p);
    }
}

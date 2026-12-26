// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 intra blocks of 32x16, 16x32, 32x8 and 8x32: an area of 32x32 in two halves or four strips, one above the other or side by side, after the choice between its quarters and one block
// (Av1LargeIntraKernels.ChooseKernel). libaom's key frames are 0.2 to 1.5 % larger without the strips (2026-12-25).
//
// A part predicts from the one before it, so the parts come one after another; but the four ways to divide the area do not need each other, and go side by side, each in a picture of the area
// and with levels of its own: a "lane". For each part, as for the whole block:
//   1. PartResidual (thread = candidate of a lane): the prediction for the modes that the block tries too, and the directions its quarters took; what the source leaves over.
//   2. PartTransform (thread = coefficient), columns, then rows.
//   3. PartCost (thread = candidate): the levels that cost the least.
//   4. PartChoose (thread = lane): the cheapest mode for luma, then for chroma; its prediction and levels to the lane, what a decoder makes of the levels for its inverse transform.
//   5. The decoder's inverse transform, PartReconstruct (thread = sample).
// Then ShapeKernel (thread = area): the cheapest way, if it is cheaper than what the area has.

using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

internal static partial class Av1LargeIntraKernels
{
    /// <summary>The ways to divide an area: halves one above the other (32x16) and side by side (16x32), strips one above the other (32x8) and side by side (8x32).</summary>
    public const int Shapes = 4;

    // a lane's record: whether it is tried, what its parts cost so far, then for each part its luma and chroma mode (as the candidates' words), its entropy contexts, whether it has a level,
    // then the present part's candidates and their costs
    private const int LaneCostAt = 1, PartsAt = 3, PartInts = 6, PartContextsAt = 2, PartAnyAt = 5, TriesAt = PartsAt + 4 * PartInts, TryCostsAt = TriesAt + Candidates, LaneRecordInts = TryCostsAt + 2 * Candidates;

    /// <summary>Ints of a lane's candidates: those of a half, the largest part.</summary>
    public static int LaneInts(Av1FrameSeqEncodeParams p) => CandidateIntsOf(p) / 2;

    /// <summary>Ints of a lane's picture, and of its levels behind it.</summary>
    public static int LaneAreaInts(Av1FrameSeqEncodeParams p) => 2 * SamplesOf(p);

    private static bool Wide(int shape) => (shape & 1) == 0;
    private static int PartsOf(int shape) => shape < 2 ? 2 : 4;
    private static int SizeOf(int shape) => shape == 0 ? 8 : shape == 1 ? 7 : shape == 2 ? 19 : 18;
    private static int PartitionOf(int shape) => shape == 0 ? 1 : shape == 1 ? 2 : shape + 6;

    private static int LaneRecord(int lane) => (lane / Shapes) * BlockInts + LanesAt + (lane & (Shapes - 1)) * LaneRecordInts;

    /// <summary>A plane's size in a part.</summary>
    private static void PartSize(Av1FrameSeqEncodeParams p, int shape, int plane, out int w, out int h)
    {
        w = Side >> Av1InterEncodeKernels.SsX(p, plane);
        h = Side >> Av1InterEncodeKernels.SsY(p, plane);
        if (Wide(shape)) h /= PartsOf(shape);
        else w /= PartsOf(shape);
    }

    /// <summary>Where a candidate's samples of a plane start in its lane's.</summary>
    private static int PartCandidateAt(Av1FrameSeqEncodeParams p, int shape, int candidate, int plane)
    {
        int luma = Side * Side / PartsOf(shape), chroma = ChromaOf(p) / PartsOf(shape);
        return candidate < PlaneCandidates ? candidate * luma : PlaneCandidates * luma + (candidate - PlaneCandidates) * 2 * chroma + (plane == 2 ? chroma : 0);
    }

    /// <summary>The luma or chroma mode of the block above (<paramref name="side"/> 0) or to the left of a part: the part before, or the area's neighbour at mode info cell <paramref name="cell"/>.</summary>
    private static int ModeBeside(ArrayView<int> mi, ArrayView<int> blocks, int lane, int shape, int part, int side, int cell, bool luma)
    {
        int mode = DcPred;
        if (part > 0 & Wide(shape) == (side == 0)) mode = (blocks[LaneRecord(lane) + PartsAt + (part - 1) * PartInts + (luma ? 0 : 1)] & 255) - 1;
        else if (cell >= 0) mode = mi[cell + (luma ? Av1Mi.YMode : Av1Mi.UvMode)];
        return mode;
    }

    /// <summary>The cell of the area's neighbour above (<paramref name="side"/> 0) or to the left of a part, or -1: none in the tile, or the part before is there.</summary>
    private static int CellBeside(Av1FrameSeqEncodeParams p, Av1FrameSeqEncodeParams tile, int miRow, int miCol, int shape, int part, int side)
    {
        bool own = part > 0 & Wide(shape) == (side == 0), there = side == 0 ? miRow > tile.TileMiRowStart : miCol > tile.TileMiColStart;
        return own | !there ? -1 : ((miRow - (side == 0 ? 1 : 0)) * p.FrameMiCols + miCol - side) * Av1Mi.Stride;
    }

    /// <summary>
    /// A plane of a part, predicted into the picture at <paramref name="pictureAt"/> of <paramref name="scratch"/> (from its second row and column on), from the lane's picture at
    /// <paramref name="areaAt"/> (this plane's), and outside the area from the frame.
    /// </summary>
    private static void PredictPart(ArrayView<int> frame, ArrayView<int> area, int areaAt, ArrayView<int> scratch, int pictureAt, ArrayView<int> tab, ArrayView<int> mi, ArrayView<int> blocks,
        Av1ResidualArgs args, Av1FrameSeqEncodeParams tile, int lane, int part, int plane, int areaRow, int areaCol, int mode, int delta)
    {
        var p = args.P;
        int shape = lane & (Shapes - 1), ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), areaW = Side >> ssx, areaH = Side >> ssy;
        PartSize(p, shape, plane, out int w, out int h);
        bool wide = Wide(shape);
        int x0 = wide ? 0 : part * w, y0 = wide ? part * h : 0, step = Units4 / PartsOf(shape), miRow = areaRow + (wide ? part * step : 0), miCol = areaCol + (wide ? 0 : part * step);
        int from = Av1InterEncodeKernels.PlaneAt(p, plane, areaRow, areaCol, out int stride), at = pictureAt + PictureStride + 1, sAt = pictureAt + PictureStride * PictureStride;
        bool up = miRow > tile.TileMiRowStart, left = miCol > tile.TileMiColStart;
        int right = (tile.TileMiColEnd - miCol) * 4 >> ssx, bottom = (tile.TileMiRowEnd - miRow) * 4 >> ssy;   // the tile's end, from the part's start
        for (int n = 0; n <= 4 * Side; n++)
        {
            // the row above, the column to the left, the corner between
            bool corner = n == 4 * Side, above = n < 2 * Side;
            int k = above ? n : n - 2 * Side, x = above & !corner ? k : -1, y = above | corner ? -1 : k;
            if (corner ? up & left : above ? up & k < 2 * w & k < right : left & k < 2 * h & k < bottom)
            {
                int column = x0 + x, row = y0 + y, value;
                if (column >= 0 & row >= 0 & column < areaW & row < areaH) value = area[areaAt + row * areaW + column];
                else value = frame[from + row * stride + column];
                scratch[at + y * PictureStride + x] = value;
            }
        }
        int edge = 0;
        for (int side = 0; side < 2; side++)
            if (Av1ReconKernels.IsSmooth(ModeBeside(mi, blocks, lane, shape, part, side, CellBeside(p, tile, miRow, miCol, shape, part, side), plane == 0))) edge = 1;
        Av1InterEncodeKernels.PredictIntra(scratch, at, PictureStride, tab, scratch, sAt, Av1LargeTransformKernels.TxOf(w, h), mode, delta * 3, -1,
            (args.Modes & Av1InterEncodeKernels.WithEdgeFilter) != 0, edge, plane, w, h, SizeOf(shape), miRow, miCol, tile, p);
    }

    /// <summary>
    /// Thread = a candidate of a lane (args.FirstStep: the first of the launch; args.Start: the wave's first area), for its <paramref name="part"/>: what its prediction leaves over, to
    /// <paramref name="work"/>, and the candidate itself to the lane's record.
    /// </summary>
    public static void PartResidualKernel(Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> work, ArrayView<int> blocks, ArrayView<int> area, ArrayView<int> tab, ArrayView<int> mi,
        ArrayView<int> scratch, Av1ResidualArgs args, int part)
    {
        var p = args.P;
        int thread = args.FirstStep + i, lane = thread / Candidates, candidate = thread - lane * Candidates, block = lane / Shapes, shape = lane & (Shapes - 1), record = block * BlockInts, own = LaneRecord(lane);
        bool wide = Wide(shape), luma = candidate < PlaneCandidates;
        // 4:2:2 has no blocks higher than wide
        bool may = blocks[record + PossibleAt] != 0 & part < PartsOf(shape) & (wide | p.HalfChroma == 0);
        if (candidate == 0 & part == 0)
        {
            blocks[own] = may ? 1 : 0;
            Av1InterEncodeKernels.SetLong(blocks, own + LaneCostAt, 0);
        }
        int choice = 0;
        if (may & (luma | p.Monochrome == 0))
        {
            Av1InterEncodeKernels.IntraPosition(p, args.Diagonal, args.Start + block, 1, out int areaRow, out int areaCol);
            Av1InterEncodeKernels.SlotOf(p, areaRow, areaCol, args.CoefStride, out var tile, out _);
            int index = luma ? candidate : candidate - PlaneCandidates, mode = 0, delta = 0, first = luma ? 0 : 1;
            if (index < Fixed)
            {
                mode = ModeOf(index);
                choice = 1;
            }
            else
            {
                // a quarter's direction, unless one before it has the same, or it reads below left what comes only later
                int quarters = record + QuartersAt + (luma ? 0 : 4), quarter = index - Fixed, word = blocks[quarters + quarter];
                mode = word & 255;
                delta = (word >> 8) - 3;
                choice = Directional(mode) & !((mode == VPred | mode == HPred) & delta == 0) ? 1 : 0;
                for (int k = 0; k < quarter; k++)
                    if (blocks[quarters + k] == word) choice = 0;
                if (choice != 0 && tab[Av1Tables.ModeToAngleMap + mode] + delta * 3 > 180)
                {
                    PartSize(p, shape, first, out int w, out int h);
                    int step = Units4 / PartsOf(shape), high = wide ? step : Units4, miRow = areaRow + (wide ? part * step : 0), miCol = areaCol + (wide ? 0 : part * step);
                    // (what is below left of it within the area's height is there)
                    if (miRow + 2 * high > areaRow + Units4 && Av1IntraPred.ReadsBelowLeft(tab, Av1LargeTransformKernels.TxOf(w, h), Av1InterEncodeKernels.SsX(p, first), Av1InterEncodeKernels.SsY(p, first), h,
                        (p.FrameMiRows - high - miRow) * 32, miCol > tile.TileMiColStart, miRow, miCol, SizeOf(shape), 0, Av1InterEncodeKernels.Block64x64, tile.TileMiRowEnd)) choice = 0;
                }
            }
            if (choice != 0)
            {
                choice = (mode + 1) | (delta + 3) << 8;
                for (int plane = first; plane < (luma ? 1 : 3); plane++)
                {
                    int ssx = Av1InterEncodeKernels.SsX(p, plane), pictureAt = i * ScratchInts, areaAt = lane * LaneAreaInts(p) + PictureAt(p, plane);
                    PredictPart(frame, area, areaAt, scratch, pictureAt, tab, mi, blocks, args, tile, lane, part, plane, areaRow, areaCol, mode, delta);
                    PartSize(p, shape, plane, out int w, out int h);
                    int to = lane * LaneInts(p) + PartCandidateAt(p, shape, candidate, plane), x0 = wide ? 0 : part * w, y0 = wide ? part * h : 0;
                    for (int n = 0; n < w * h; n++)
                    {
                        int col = n / h, row = n - col * h, x = x0 + col, y = y0 + row;
                        work[to + n] = Av1LargeTransformKernels.Source(src, p, plane, areaRow, areaCol, ref x, ref y) - scratch[pictureAt + (row + 1) * PictureStride + 1 + col];
                    }
                }
            }
        }
        blocks[own + TriesAt + candidate] = choice;
    }

    /// <summary>Where a plane starts in a lane's picture, or in a block's samples.</summary>
    private static int PictureAt(Av1FrameSeqEncodeParams p, int plane) => plane == 0 ? 0 : Side * Side + (plane - 1) * ChromaOf(p);

    /// <summary>16384 times the square root of 8/9 times the sine of <paramref name="m"/> ninths of pi: ADST4's factors, as the table's cosines are DCT4's.</summary>
    private static int Ninth(int m)
    {
        m %= 18;
        bool minus = m >= 9;
        if (minus) m -= 9;
        if (m > 4) m = 9 - m;
        int value = m == 0 ? 0 : m == 1 ? 5283 : m == 2 ? 9929 : m == 3 ? 13377 : 15212;
        return minus ? -value : value;
    }

    /// <summary>One direction of the parts' transforms (<see cref="TransformKernel"/>): thread = output.</summary>
    public static void PartTransformKernel(Index1D i, ArrayView<int> work, ArrayView<int> cosines, ArrayView<int> blocks, ArrayView<int> tab, Av1ResidualArgs args, int part, int pass)
    {
        var p = args.P;
        int ints = LaneInts(p), lane = i / ints, k = i - lane * ints, shape = lane & (Shapes - 1), own = LaneRecord(lane), parts = PartsOf(shape);
        int lumas = PlaneCandidates * Side * Side / parts, chroma = ChromaOf(p) / parts;
        if (blocks[own] == 0 | part >= parts | k >= lumas + PlaneCandidates * 2 * chroma) return;
        bool luma = k < lumas;
        int candidate = luma ? k / (Side * Side / parts) : PlaneCandidates + (k - lumas) / (2 * chroma), choice = blocks[own + TriesAt + candidate];
        if (choice == 0) return;
        int plane = luma ? 0 : k - PartCandidateAt(p, shape, candidate, 1) < chroma ? 1 : 2, start = lane * ints + PartCandidateAt(p, shape, candidate, plane);
        PartSize(p, shape, plane, out int w, out int h);
        int type = TypeOf(tab, plane, w, h, (choice & 255) - 1);
        bool sine = tab[(pass == 0 ? Av1Tables.VtxTab : Av1Tables.HtxTab) + type] != 0;
        int n = pass == 0 ? h : w, lines = pass == 0 ? w : h, frequency = (i - start) / lines, line = i - start - frequency * lines;
        int from = (pass == 0 ? 0 : args.Half) + start + line * n, to = (pass == 0 ? args.Half : 0) + i;
        int step = 64 / n, extra = p.BitDepth - 8, split = pass == 0 ? extra : 10, mask = (1 << split) - 1;
        int high = 0, low = 0;
        for (int s = 0; s < n; s++)
        {
            int v = work[from + s], c;
            if (sine & n == 4) c = Ninth((s + 1) * (2 * frequency + 1));
            else c = cosines[(sine ? 64 - (2 * s + 1) * (2 * frequency + 1) * (step >> 1) : frequency == 0 ? 32 : (2 * s + 1) * frequency * step) & 255];
            high += (v >> split) * c;
            low += (v & mask) * c;
        }
        // six fraction bits after the columns, less those above 8; after the rows 16 / sqrt(w h) of the sums: 0.7071, 1, 1.4142, 2 of them from 512 samples to 64
        int area = w * h, shift = pass == 0 ? 8 : (area == 256 ? 10 : area == 64 ? 9 : 8) - extra;
        int value = (high + (low >> split) + (shift > 0 ? 1 << (shift - 1) : 0)) >> shift;
        work[to] = pass == 1 & area == 512 ? (value * 181 + 512) >> 10 : pass == 1 & area == 128 ? (value * 181 + 256) >> 9 : value;
    }

    /// <summary>The contexts of a plane's levels in a part: whether the blocks above and to the left have any, and the signs of their DC.</summary>
    private static void PartContexts(ArrayView<int> tileCoefs, ArrayView<int> blocks, Av1FrameSeqEncodeParams p, Av1FrameSeqEncodeParams tile, int lane, int part, int plane, int miRow, int miCol, out int skip, out int sign)
    {
        int shape = lane & (Shapes - 1), step = Units4 / PartsOf(shape), across = Wide(shape) ? Units4 : step, down = Wide(shape) ? step : Units4, sbCols = Av1InterEncodeKernels.SbCols(tile);
        int signs = 0, beside = 0;
        for (int n = 0; n < across + down; n++)
        {
            bool above = n < across;
            int k = above ? n : n - across;
            if ((k & (above ? Av1InterEncodeKernels.SsX(p, plane) : Av1InterEncodeKernels.SsY(p, plane))) == 0)   // (a unit of the plane once)
            {
                int context = 0;
                if (part > 0 & Wide(shape) == above) context = blocks[LaneRecord(lane) + PartsAt + (part - 1) * PartInts + PartContextsAt + plane];
                else if (above ? miRow > tile.TileMiRowStart : miCol > tile.TileMiColStart)
                    context = Av1FrameSequentialEncodeKernel.BlockContextAt(tileCoefs, tile, sbCols, plane, above ? miRow - 1 : miRow + k, above ? miCol + k : miCol - 1);
                if (context != 0) beside |= above ? 1 : 2;
                signs += Av1FrameSequentialEncodeKernel.DcSignDelta((context >> 6) & 3);
            }
        }
        skip = plane == 0 ? 0 : 7 + (beside & 1) + (beside >> 1);
        sign = signs == 0 ? 0 : signs < 0 ? 1 : 2;
    }

    /// <summary>Thread = a candidate of a lane (args.FirstStep: the first of the launch): the levels that cost the least (Av1LevelChoice) in place of the coefficients, and what they cost.</summary>
    public static void PartCostKernel(Index1D i, ArrayView<int> work, ArrayView<int> blocks, ArrayView<int> tab, ArrayView<int> coefs, ArrayView<byte> levels, Av1ResidualArgs args, int part)
    {
        int thread = args.FirstStep + i, lane = thread / Candidates, candidate = thread - lane * Candidates, block = lane / Shapes, shape = lane & (Shapes - 1), own = LaneRecord(lane), choice = blocks[own + TriesAt + candidate];
        if (blocks[own] == 0 | choice == 0) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, blocks[block * BlockInts + QuantizerAt], true);
        var p = args.P;
        Av1InterEncodeKernels.IntraPosition(p, args.Diagonal, args.Start + block, 1, out int miRow, out int miCol);
        int tileIndex = Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out _), step = Units4 / PartsOf(shape);
        if (Wide(shape)) miRow += part * step;
        else miCol += part * step;
        var tileCoefs = coefs.SubView((long)tileIndex * args.CoefStride, args.CoefStride);
        var lv = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        long cost = 0;
        int first = candidate < PlaneCandidates ? 0 : 1;
        for (int plane = first; plane < (first == 0 ? 1 : 3); plane++)
        {
            PartSize(p, shape, plane, out int w, out int h);
            int at = lane * LaneInts(p) + PartCandidateAt(p, shape, candidate, plane), type = TypeOf(tab, plane, w, h, (choice & 255) - 1);
            int matrixAt = Av1InterEncodeKernels.MatrixOf(p, tab, plane, w, h, type), divided = matrixAt < 0 ? 0 : w * h;
            for (int n = 0; n < divided; n++)
            {
                int m = tab[matrixAt + n], v = work[at + n], a = ((v < 0 ? -v : v) * 32 + (m >> 1)) / m;   // as Av1InterEncodeKernels.ThroughMatrix; both go column by column
                work[at + n] = v < 0 ? -a : a;
            }
            var quantizer = Av1InterEncodeKernels.OfPlane(args, plane);
            PartContexts(tileCoefs, blocks, p, tile, lane, part, plane, miRow, miCol, out int skipContext, out int signContext);
            cost += Av1InterEncodeKernels.Weighed(Av1LevelChoice.Choose(tab, tab.SubView(args.PricesAt, Av1LargeTransformKernels.PricesLength), work, at, false, w, h, plane, type, 0,
                skipContext, signContext, quantizer.QDc, quantizer.QAc, quantizer.Lambda, args.DeadZone, lv), Av1InterEncodeKernels.WeightOf(p, plane));
            Av1LevelChoice.Keep(work, at, false, w, h, quantizer.QDc, quantizer.QAc, args.DeadZone, lv);
        }
        Av1InterEncodeKernels.SetLong(blocks, own + TryCostsAt + 2 * candidate, cost);
    }

    /// <summary>What a part's luma or chroma mode costs in a key frame, 512 a bit (Av1InterEncodeKernels.ModePrice without what a part does not have: a filter, a palette, chroma from luma).</summary>
    private static int PartPrice(ArrayView<int> tab, Av1ResidualArgs args, ArrayView<int> mi, int bsize, bool luma, int mode, int delta, int aboveMode, int leftMode, int above, int left, int lumaMode)
    {
        var prices = tab.SubView(args.PricesAt, Av1LargeTransformKernels.PricesLength);
        int price = 0;
        bool dc = mode == DcPred;
        for (int e = 0; e < 4; e++)
        {
            int entry = 0;
            if (e == 0)
            {
                bool other = (args.Modes & Av1InterEncodeKernels.NoCfl) != 0;
                if (luma) entry = Av1SymbolStreamGpu.NamedEntry(mode, Av1ContextLayout.KfYCdf + (tab[Av1Tables.IntraModeContext + aboveMode] * 5 + tab[Av1Tables.IntraModeContext + leftMode]) * 14, 13);
                else entry = Av1SymbolStreamGpu.NamedEntry(mode, Av1ContextLayout.UvModeCdf + ((other ? 0 : 13) + lumaMode) * 15, other ? 13 : 14);
            }
            else if (e == 1)
            {
                if (Directional(mode)) entry = Av1SymbolStreamGpu.NamedEntry(delta + 3, Av1ContextLayout.AngleDeltaCdf + (mode - VPred) * 8, 7);
            }
            else if (e == 2)
            {
                if (luma & dc & (args.Modes & Av1InterEncodeKernels.WithFilterIntra) != 0) entry = Av1SymbolStreamGpu.NamedEntry(0, Av1ContextLayout.FilterIntraCdfs + bsize * 3, 2);
            }
            else if (dc & (args.Modes & Av1InterEncodeKernels.WithPalette) != 0) entry = Av1PaletteKernels.FlagEntry(mi, above, left, luma ? 0 : 1, 0, bsize, 0);
            if (entry != 0) price += Av1SymbolPrice.Of(prices, entry);
        }
        return price;
    }

    /// <summary>
    /// Thread = lane: the cheapest mode of its <paramref name="part"/>'s luma, then of chroma with luma's in its context; the prediction and the levels to the lane, what a decoder makes of these
    /// to the second half of <paramref name="work"/> with <paramref name="records"/> for its inverse transform.
    /// </summary>
    public static void PartChooseKernel(Index1D i, ArrayView<int> frame, ArrayView<int> area, ArrayView<int> work, ArrayView<int> blocks, ArrayView<int> records, ArrayView<int> tab, ArrayView<int> mi,
        ArrayView<int> scratch, Av1ResidualArgs args, int part)
    {
        int lane = i, block = lane / Shapes, shape = lane & (Shapes - 1), own = LaneRecord(lane), parts = PartsOf(shape);
        for (int plane = 0; plane < 3; plane++) records[(lane * 3 + plane) * Av1TxRec.Stride + Av1TxRec.SizeType] = 0;
        if (blocks[own] == 0 | part >= parts) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, blocks[block * BlockInts + QuantizerAt], true);
        var p = args.P;
        Av1InterEncodeKernels.IntraPosition(p, args.Diagonal, args.Start + block, 1, out int areaRow, out int areaCol);
        Av1InterEncodeKernels.SlotOf(p, areaRow, areaCol, args.CoefStride, out var tile, out _);
        bool wide = Wide(shape);
        int step = Units4 / parts, miRow = areaRow + (wide ? part * step : 0), miCol = areaCol + (wide ? 0 : part * step), bsize = SizeOf(shape), now = own + PartsAt + part * PartInts;
        int above = CellBeside(p, tile, miRow, miCol, shape, part, 0), left = CellBeside(p, tile, miRow, miCol, shape, part, 1);
        int aboveMode = ModeBeside(mi, blocks, lane, shape, part, 0, above, true), leftMode = ModeBeside(mi, blocks, lane, shape, part, 1, left, true);
        int planes = p.Monochrome != 0 ? 1 : 3;
        long total = 0;
        int chosenLuma = 0, chosenChroma = PlaneCandidates, y = 0, uv = 1 | 3 << 8;
        for (int group = 0; group < (planes + 1) / 2; group++)
        {
            long least = long.MaxValue;
            int chosen = group * PlaneCandidates;
            for (int k = 0; k < PlaneCandidates; k++)
            {
                int candidate = group * PlaneCandidates + k, choice = blocks[own + TriesAt + candidate];
                if (choice != 0)
                {
                    int price = PartPrice(tab, args, mi, bsize, group == 0, (choice & 255) - 1, (choice >> 8) - 3, aboveMode, leftMode, above, left, (y & 255) - 1);
                    long cost = Av1InterEncodeKernels.Long(blocks, own + TryCostsAt + 2 * candidate) + ((long)args.Lambda * price >> 9);
                    if (cost < least) { least = cost; chosen = candidate; }
                }
            }
            if (group == 0) { chosenLuma = chosen; y = blocks[own + TriesAt + chosen]; }
            else { chosenChroma = chosen; uv = blocks[own + TriesAt + chosen]; }
            total += least;
        }
        blocks[now] = y;
        blocks[now + 1] = uv;
        // that it is not skipped, and how large its transforms are
        var prices = tab.SubView(args.PricesAt, Av1LargeTransformKernels.PricesLength);
        int skips = 0;
        for (int side = 0; side < 2; side++)
        {
            int cell = side == 0 ? above : left;
            if (part > 0 & wide == (side == 0)) skips += blocks[now - PartInts + PartAnyAt] == 0 ? 1 : 0;
            else if (cell >= 0) skips += mi[cell + Av1Mi.Skip];
        }
        int says = Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(0, Av1ContextLayout.SkipTxfmCdfs + skips * 3, 2));
        if ((args.Modes & Av1InterEncodeKernels.WithDepths) != 0)
            says += Av1SymbolPrice.Of(prices, Av1TransformSplitKernels.DepthEntry(tab, mi, part > 0 & wide ? -2 : above, part > 0 & !wide ? -2 : left, bsize, wide ? Units4 : step, wide ? step : Units4, 0));
        total += (long)args.Lambda * says >> 9;
        Av1InterEncodeKernels.SetLong(blocks, own + LaneCostAt, Av1InterEncodeKernels.Long(blocks, own + LaneCostAt) + total);

        int any = 0, laneAt = lane * LaneAreaInts(p), partInts = SamplesOf(p) / parts, levelsAt = laneAt + SamplesOf(p) + part * partInts, samplesAt = args.Half + lane * (SamplesOf(p) / 2);
        for (int plane = 0; plane < planes; plane++)
        {
            int candidate = plane == 0 ? chosenLuma : chosenChroma, choice = plane == 0 ? y : uv, mode = (choice & 255) - 1, delta = (choice >> 8) - 3;
            PartSize(p, shape, plane, out int w, out int h);
            int type = TypeOf(tab, plane, w, h, mode), from = lane * LaneInts(p) + PartCandidateAt(p, shape, candidate, plane), planeAt = plane == 0 ? 0 : (Side * Side + (plane - 1) * ChromaOf(p)) / parts;
            var quantizer = Av1InterEncodeKernels.OfPlane(args, plane);
            int matrixAt = Av1InterEncodeKernels.MatrixOf(p, tab, plane, w, h, type), scale = w * h > 256 ? 1 : 0, most = 1 << (7 + p.BitDepth), sum = 0, dc = 0;
            for (int n = 0; n < w * h; n++)
            {
                int v = work[from + n], q = n == 0 ? quantizer.QDc : quantizer.QAc, level = v < 0 ? -v : v;
                sum += level;
                // read_coeffs_txb's dequantization
                int value = (int)(((long)level * Av1InterEncodeKernels.StepOf(tab, matrixAt, n, q)) & 0xFFFFFF) >> scale;
                if (n == 0) dc = v;
                area[levelsAt + planeAt + n] = v;
                work[samplesAt + planeAt + n] = v < 0 ? (value > most ? -most : -value) : value >= most ? most - 1 : value;
            }
            any |= sum;
            blocks[now + PartContextsAt + plane] = sum == 0 ? 0 : Av1TxbCommonGpu.SetDcSign(sum < Av1TxbCommonGpu.CoeffContextMask ? sum : Av1TxbCommonGpu.CoeffContextMask, dc);
            int transform = (lane * 3 + plane) * Av1TxRec.Stride;
            records[transform + Av1TxRec.SizeType] = sum == 0 ? 0 : Av1LargeTransformKernels.TxOf(w, h) | type << 8 | Av1TxRec.Valid | Av1TxRec.NonZero;
            records[transform + Av1TxRec.Eob] = samplesAt + planeAt;
            int pictureAt = lane * ScratchInts, areaAt = laneAt + PictureAt(p, plane), areaW = Side >> Av1InterEncodeKernels.SsX(p, plane), x0 = wide ? 0 : part * w, y0 = wide ? part * h : 0;
            PredictPart(frame, area, areaAt, scratch, pictureAt, tab, mi, blocks, args, tile, lane, part, plane, areaRow, areaCol, mode, delta);
            for (int n = 0; n < w * h; n++)
            {
                int row = n / w, col = n - row * w;
                area[areaAt + (y0 + row) * areaW + x0 + col] = scratch[pictureAt + (row + 1) * PictureStride + 1 + col];
            }
        }
        blocks[now + PartAnyAt] = any;
    }

    /// <summary>Thread = a sample of a lane's <paramref name="part"/>: what the decoder's inverse transform made of the levels, on the prediction in the lane's picture.</summary>
    public static void PartReconstructKernel(Index1D i, ArrayView<int> area, ArrayView<int> work, ArrayView<int> blocks, Av1ResidualArgs args, int part)
    {
        var p = args.P;
        int samples = SamplesOf(p) / 2, lane = i / samples, k = i - lane * samples, shape = lane & (Shapes - 1), own = LaneRecord(lane), parts = PartsOf(shape);
        if (blocks[own] == 0 | part >= parts | k >= SamplesOf(p) / parts) return;
        int luma = Side * Side / parts, chroma = ChromaOf(p) / parts, plane = k < luma ? 0 : k < luma + chroma ? 1 : 2;
        if (blocks[own + PartsAt + part * PartInts + PartContextsAt + plane] == 0) return;
        PartSize(p, shape, plane, out int w, out int h);
        k -= plane == 0 ? 0 : luma + (plane - 1) * chroma;
        int col = k / h, row = k - col * h, at = lane * LaneAreaInts(p) + PictureAt(p, plane) + ((Wide(shape) ? part * h : 0) + row) * (Side >> Av1InterEncodeKernels.SsX(p, plane)) + (Wide(shape) ? 0 : part * w) + col;
        area[at] = Av1LargeTransformKernels.Sample(area[at] + work[args.Half + i], p);
    }

    /// <summary>
    /// Thread = area, after every part: the cheapest way to divide it, where that costs less than what it has. Its picture to <paramref name="frame"/>, its levels to the large blocks' part of
    /// <paramref name="coefs"/> (args.LevelsAt; those of parts higher than wide behind all others, as Av1LargeTransformKernels.CoefficientsKernel has them), its mode info and entropy contexts to every cell.
    /// </summary>
    public static void ShapeKernel(Index1D i, ArrayView<int> frame, ArrayView<int> coefs, ArrayView<int> area, ArrayView<int> blocks, ArrayView<int> tab, ArrayView<int> mi, Av1ResidualArgs args)
    {
        int record = i * BlockInts;
        if (blocks[record + PossibleAt] == 0) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, blocks[record + QuantizerAt], true);
        var p = args.P;
        Av1InterEncodeKernels.IntraPosition(p, args.Diagonal, args.Start + i, 1, out int areaRow, out int areaCol);
        Av1InterEncodeKernels.SlotOf(p, areaRow, areaCol, args.CoefStride, out var tile, out _);
        var prices = tab.SubView(args.PricesAt, Av1LargeTransformKernels.PricesLength);
        long least = Av1InterEncodeKernels.Long(blocks, record + LeastAt);
        int shape = -1;
        for (int k = 0; k < Shapes; k++)
        {
            int own = record + LanesAt + k * LaneRecordInts;
            if (blocks[own] != 0)
            {
                long cost = Av1InterEncodeKernels.Long(blocks, own + LaneCostAt)
                    + ((long)args.Lambda * Av1LargeTransformKernels.PartitionPrice(tab, prices, mi, tile, areaRow, areaCol, 2, PartitionOf(k)) >> 9);
                if (cost < least) { least = cost; shape = k; }
            }
        }
        if (shape < 0) return;
        bool wide = Wide(shape);
        int laneAt = (i * Shapes + shape) * LaneAreaInts(p), planes = p.Monochrome != 0 ? 1 : 3, step = Units4 / PartsOf(shape), samples = SamplesOf(p);
        int levelsAt = args.LevelsAt + Av1LargeTransformKernels.Block32At(p, areaRow, areaCol) + (wide ? 0 : Av1LargeTransformKernels.Units(p) * Av1LargeTransformKernels.UnitIntsOf(p));
        // a part's levels begin at equal distances, which in grey pictures are longer than the parts (the room of 4:2:0)
        int parts = PartsOf(shape), partInts = samples / parts, gap = (Av1LargeTransformKernels.UnitIntsOf(p) >> 2) / parts - partInts;
        for (int n = 0; n < samples; n++) coefs[levelsAt + n + n / partInts * gap] = area[laneAt + samples + n];
        for (int plane = 0; plane < planes; plane++)
        {
            int at = Av1InterEncodeKernels.PlaneAt(p, plane, areaRow, areaCol, out int stride), w = Side >> Av1InterEncodeKernels.SsX(p, plane), h = Side >> Av1InterEncodeKernels.SsY(p, plane), from = laneAt + PictureAt(p, plane);
            for (int n = 0; n < w * h; n++)
            {
                int row = n / w;
                frame[at + row * stride + n - row * w] = area[from + n];
            }
        }
        int bsize = SizeOf(shape), tx = Av1LargeTransformKernels.TxOf(wide ? Side : 4 * step, wide ? 4 * step : Side);
        for (int k = 0; k < Units4 * Units4; k++)
        {
            int down = k >> 3, across = k & 7, part = (wide ? down : across) / step, now = record + LanesAt + shape * LaneRecordInts + PartsAt + part * PartInts, y = blocks[now], uv = blocks[now + 1];
            int row = areaRow + down, col = areaCol + across, m = (row * p.FrameMiCols + col) * Av1Mi.Stride;
            mi[m + Av1Mi.BSize] = bsize + 1;
            mi[m + Av1Mi.Partition] = 0;
            mi[m + Av1Mi.TxSize] = tx;
            mi[m + Av1Mi.InterTxSize] = tx;
            mi[m + Av1Mi.TxType] = 0;
            mi[m + Av1Mi.Origin] = (areaRow + (wide ? part * step : 0)) << 16 | (areaCol + (wide ? 0 : part * step));
            mi[m + Av1Mi.YMode] = (y & 255) - 1;
            mi[m + Av1Mi.UvMode] = (uv & 255) - 1;
            mi[m + Av1Mi.AngleDelta] = (y >> 8) | (uv >> 8) << 4;
            mi[m + Av1Mi.FilterIntra] = 0;
            mi[m + Av1Mi.PaletteSize] = 0;
            mi[m + Av1Mi.Cfl] = 0;
            mi[m + Av1Mi.Skip] = blocks[now + PartAnyAt] == 0 ? 1 : 0;
            Av1InterEncodeKernels.SlotOf(p, row, col, args.CoefStride, out _, out int slotBase);
            for (int plane = 0; plane < planes; plane++)
                if (((row & Av1InterEncodeKernels.SsY(p, plane)) | (col & Av1InterEncodeKernels.SsX(p, plane))) == 0)   // subsampled chroma has a context for each of its own units
                    coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, row, col)] = blocks[now + PartContextsAt + plane];
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks of two references: their two vectors by what they really cost, as Av1VectorChoiceKernels does it for blocks of one. The motion search finds each vector alone, against its own
// reference; coded in full both together take more bits than everything else a block between two frames has to say. The decoder's stack around the block has pairs of vectors for a few bits, and
// either half of one can go with a vector of the block's own. So each block weighs the two it has against all that its modes can say: what the transformed and quantized residual of the mean of both
// predictions leaves and costs in all planes (Av1BlockShapeKernels.PlaneCost), and the symbols of the mode that gives the two, with the probabilities the frame starts from.
//
// The block is read from one grid and its neighbours from another, a copy: where every block of the frame is made a pair to see what that would cost (Av1AlternativeKernels), the neighbours are what
// they were; where the vectors are chosen for good the blocks take turns, as the fields of a chess board, and the copy is of the turn before. No atomics but for a count, the same on every backend.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The pass that chooses both vectors of AV1 inter blocks with two references (see the file header).</summary>
internal static class Av1PairVectorKernels
{
    /// <summary>In a thread's transform ints, behind what Av1BlockShapeKernels.PlaneCost uses: the vector stack, then each different pair of vectors with the price of its cheapest mode.</summary>
    private const int LocAt = 768, PairsAt = LocAt + Av1InterEncodeKernels.LocInts;

    /// <summary>In args.Diagonal: every block at once, not those of one colour.</summary>
    internal const int EveryBlock = 2;

    /// <summary>Where a unit's two vectors go in the buffer that starts with the copy of the mode info: the place of an alternative's cost (Av1AlternativeKernels.CostInts), which is not known yet.</summary>
    private static int ChosenAt(Av1FrameSeqEncodeParams p, int unit) => p.FrameMiCols * p.FrameMiRows * Av1Mi.Stride + 2 * ((p.FrameMiCols >> 1) * (p.FrameMiRows >> 1) + unit);

    /// <summary>Whether the block at mode info <paramref name="own"/> is the plain mean of two references: no mask, no weights.</summary>
    private static bool IsMean(ArrayView<int> mi, int own) => mi[own + Av1Mi.RefFrame] > 0 & mi[own + Av1Mi.RefFrame1] > 0 & mi[own + Av1Mi.CompIdx] == 1 & mi[own + Av1Mi.CompType] == 0;

    /// <summary>
    /// Thread = 8x8 unit (raster, from args.Start on). The block that starts there, of <paramref name="mi"/>, gets its two vectors behind <paramref name="around"/>, which says what its neighbours
    /// are (<see cref="ApplyKernel"/> takes them from there): others than it has only where it is the mean of two references and it is its turn (args.Diagonal: the colour, or
    /// <see cref="EveryBlock"/>). args.Modes: as Av1VectorChoiceKernels.ChooseKernel; args.Lambda: the squared error a bit is worth, in the transform's units; args.SplitBits: what another pair has
    /// to save, in 1/512 bit.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> reference, ArrayView<int> constants, ArrayView<int> src, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> around,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        int unit = args.Start + i, cols = p.FrameMiCols >> 1;
        if (unit >= cols * (p.FrameMiRows >> 1)) return;
        int row8 = unit / cols, col8 = unit - row8 * cols, miRow = row8 * 2, miCol = col8 * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        int had = mi[own + Av1Mi.Mv0], had1 = mi[own + Av1Mi.Mv1], best = had, best1 = had1;
        int colour = Colour(mi, own, row8, col8, out int bsize, out int w4, out int h4);
        if (mi[own + Av1Mi.Origin] == ((miRow << 16) | miCol) & IsMean(mi, own) & (args.Diagonal == EveryBlock | colour == args.Diagonal))
        {
            int from = mi[own + Av1Mi.RefFrame], second = mi[own + Av1Mi.RefFrame1], predictors = args.Modes & (Av1VectorChoiceKernels.WithTrim - 1);
            var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
            var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
            var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
            var loc = ints.SubView(LocAt, Av1InterEncodeKernels.LocInts);
            var tables = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
            args = Av1QuantizerSteps.OfBlock(args, tables, mi[own + Av1Mi.QIndex], false);
            Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
            bool highPrecision = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0;
            int count = Av1InterEncodeKernels.FindStack(constants, around, loc, miRow, miCol, bsize, w4, h4, Av1MvRef.RefFrameType(from, second), tile, out int modeContext);

            // every mode of a block with two references, in Av1InterEncodeKernels.CheapestMode's order: both nearest, either of them new, both global; then with each further entry both near, either
            // of them new, and both new
            int pairs = 0;
            for (int candidate = 0; candidate < 4 * (1 + predictors); candidate++)
            {
                int kind = candidate & 3, index = candidate < 4 ? 0 : (candidate >> 2) - 1;
                int mode = candidate < 4
                    ? kind == 0 ? Av1InterEncodeKernels.NearestNearestMvMode : kind == 1 ? Av1InterEncodeKernels.NearestNewMvMode : kind == 2 ? Av1InterEncodeKernels.NewNearestMvMode : Av1InterEncodeKernels.GlobalGlobalMvMode
                    : kind == 0 ? Av1InterEncodeKernels.NearNearMvMode : kind == 1 ? Av1InterEncodeKernels.NearNewMvMode : kind == 2 ? Av1InterEncodeKernels.NewNearMvMode : Av1InterEncodeKernels.NewNewMvMode;
                int entry = candidate < 4 | mode == Av1InterEncodeKernels.NewNewMvMode ? index : index + 1;
                if (count > entry & !(candidate == 3 & (Av1GlobalMotionKernels.Has(p, from) | Av1GlobalMotionKernels.Has(p, second))))
                {
                    bool global = candidate == 3;
                    int vector = global ? 0 : kind >= 2 ? had : Av1Mv.Lower(loc[Av1MvRef.SThis + entry], highPrecision, false);
                    int vector1 = global ? 0 : (kind & 1) != 0 ? had1 : Av1Mv.Lower(loc[Av1MvRef.SComp + entry], highPrecision, false);
                    int price = 0, at = pairs;
                    Av1InterEncodeKernels.InterMode<Av1SymbolPrice>(prices, 0, ref price, loc, count, modeContext, mode, index, vector, vector1, highPrecision);
                    for (int k = 0; k < pairs; k++)
                        if (ints[PairsAt + 3 * k] == vector & ints[PairsAt + 3 * k + 1] == vector1) at = k;
                    if (at == pairs)
                    {
                        ints[PairsAt + 3 * at] = vector;
                        ints[PairsAt + 3 * at + 1] = vector1;
                        ints[PairsAt + 3 * at + 2] = price;
                        pairs++;
                    }
                    else if (price < ints[PairsAt + 3 * at + 2]) ints[PairsAt + 3 * at + 2] = price;
                }
            }

            int planes = Av1InterEncodeKernels.Planes(p);
            long least = long.MaxValue;
            for (int k = 0; k < pairs; k++)
            {
                int vector = ints[PairsAt + 3 * k], vector1 = ints[PairsAt + 3 * k + 1];
                bool same = vector == had & vector1 == had1;
                long cost = (long)args.Lambda * (ints[PairsAt + 3 * k + 2] + (same ? 0 : args.SplitBits)) >> 9;
                Av1BlockShapeKernels.StartCost(prices, args.Lambda, out long coded, out long empty);
                for (int plane = 0; plane < planes; plane++)
                {
                    Residual(reference, constants, tables, src, shorts, p, miRow, miCol, w4, h4, plane, from, second, vector, vector1, out int w, out int h);
                    Av1BlockShapeKernels.PlaneCost(tables, prices, ints, shorts, scratch, args, (args.Modes & Av1VectorChoiceKernels.WithTrim) != 0, plane, w, h, ref coded, ref empty);
                }
                cost += coded < empty ? coded : empty;
                if (cost < least) { least = cost; best = vector; best1 = vector1; }
            }
        }
        int to = ChosenAt(p, unit);
        around[to] = best;
        around[to + 1] = best1;
    }

    /// <summary>The steps of <see cref="SearchKernel"/>'s rounds, in eighths of a pixel, four bits each: whole pixels twice, halves, quarters and, where the frame has them, eighths.</summary>
    private const int SearchSteps = 0x12488;

    /// <summary>
    /// The two vectors of a block of two references searched together, as libaom's joint motion search does it: found each alone, neither knows that the mean takes away half of what is wrong with it.
    /// Thread = 8x8 unit (raster, from args.Start on). For a block that starts there and is the mean of two references, in every round one vector stays and the other goes to the best of its place and
    /// the 8 around it, by the luma difference between the source and the mean of both predictions (the regular filter), then the other way round. No neighbour is looked at. The two go behind
    /// <paramref name="around"/>, from where <see cref="ApplyKernel"/> takes them. <paramref name="xfInt"/>: scratch.
    /// </summary>
    public static void SearchKernel(Index1D i, ArrayView<int> reference, ArrayView<int> constants, ArrayView<int> src, ArrayView<int> mi, ArrayView<int> around, ArrayView<int> xfInt, Av1ResidualArgs args)
    {
        var p = args.P;
        int unit = args.Start + i, cols = p.FrameMiCols >> 1;
        if (unit >= cols * (p.FrameMiRows >> 1)) return;
        int row8 = unit / cols, col8 = unit - row8 * cols, miRow = row8 * 2, miCol = col8 * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        int first = mi[own + Av1Mi.Mv0], second = mi[own + Av1Mi.Mv1];
        if (mi[own + Av1Mi.Origin] == ((miRow << 16) | miCol) & IsMean(mi, own))
        {
            Av1InterEncodeKernels.SizeOf(mi[own + Av1Mi.BSize] - 1, out int w4, out int h4);
            int w = w4 * 4, h = h4 * 4, x = miCol * 4, y = miRow * 4, from = mi[own + Av1Mi.RefFrame], with = mi[own + Av1Mi.RefFrame1];
            int insideW = p.Width - x < w ? p.Width - x : w, insideH = p.Height - y < h ? p.Height - y : h;
            int toLeft = -(miCol * 32), toRight = (p.FrameMiCols - w4 - miCol) * 32, toTop = -(miRow * 32), toBottom = (p.FrameMiRows - h4 - miRow) * 32;
            var tables = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
            var stays = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, 256);
            int rounds = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0 ? 10 : 8, least = int.MaxValue;
            for (int round = 0; round < rounds; round++)
            {
                bool moves = (round & 1) == 0;   // the first one
                int step = (SearchSteps >> ((round >> 1) * 4)) & 15, centre = moves ? first : second, still = moves ? second : first, best = centre;
                // k = 0: the prediction of the one that stays, once; then the other's nine places, its own first
                for (int k = 0; k < 10; k++)
                {
                    int j = k < 2 ? 4 : k - 2 + (k > 5 ? 1 : 0), mv = k == 0 ? still : Av1Mv.Make(Av1Mv.Row(centre) + (j / 3 - 1) * step, Av1Mv.Col(centre) + (j % 3 - 1) * step), cost = 0;
                    bool one = k == 0 ? !moves : moves;   // whether this is a vector into the first reference
                    if (k != 1 | round == 0)   // (its own place's cost is known after the first round)
                    {
                        for (int r = 0; r < insideH; r++)
                            if (cost < least | k == 0)
                                for (int c = 0; c < insideW; c++)
                                {
                                    int v = Av1InterPred.PredictTranslation(reference, constants, tables, one ? from : with, 0, 0, 0, mv, 0, w, h, x, y, c, r, toLeft, toRight, toTop, toBottom, true, p.BitDepth);
                                    if (k == 0) stays[r * w + c] = v;
                                    else
                                    {
                                        int d = src[p.YPlaneOff + (y + r) * p.Width + x + c] - Av1InterPred.Average(stays[r * w + c] + v, p.BitDepth);
                                        cost += d < 0 ? -d : d;
                                    }
                                }
                        if (k > 0 & cost < least) { least = cost; best = mv; }
                    }
                }
                if (moves) first = best;
                else second = best;
            }
        }
        int to = ChosenAt(p, unit);
        around[to] = first;
        around[to + 1] = second;
    }

    /// <summary>The colour of the block at mode info <paramref name="own"/>, as Av1VectorChoiceKernels.ChooseKernel has them, and its size.</summary>
    private static int Colour(ArrayView<int> mi, int own, int row8, int col8, out int bsize, out int w4, out int h4)
    {
        bsize = mi[own + Av1Mi.BSize] - 1;
        Av1InterEncodeKernels.SizeOf(bsize, out w4, out h4);
        return (w4 == 4 & h4 == 4 ? (row8 >> 1) + (col8 >> 1) : row8 + col8) & 1;
    }

    /// <summary>
    /// What the mean of the predictions from references <paramref name="name"/> and <paramref name="name1"/>, both with the regular filter, leaves over of a plane of a block, row by row to
    /// <paramref name="shorts"/>, as Av1VectorChoiceKernels.Residual has it for one.
    /// </summary>
    private static void Residual(ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<short> shorts, Av1FrameSeqEncodeParams p, int miRow, int miCol,
        int w4, int h4, int plane, int name, int name1, int mv, int mv1, out int w, out int h)
    {
        int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), x = miCol * 4 >> ssx, y = miRow * 4 >> ssy;
        w = w4 * 4 >> ssx;
        h = h4 * 4 >> ssy;
        int toLeft = -(miCol * 32), toRight = (p.FrameMiCols - w4 - miCol) * 32, toTop = -(miRow * 32), toBottom = (p.FrameMiRows - h4 - miRow) * 32;
        int srcW = plane == 0 ? p.Width : p.ChromaWidth, srcH = plane == 0 ? p.Height : p.ChromaHeight, srcAt = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
        int references = w4 > 0 ? 2 : 0;   // a runtime bound: one prediction call site
        for (int r = 0; r < h; r++)
        {
            int row = y + r < srcH ? r : srcH - 1 - y;   // past the picture as Av1InterEncodeKernels.Residual has it; every block has some of it
            for (int c = 0; c < w; c++)
            {
                int col = x + c < srcW ? c : srcW - 1 - x, sum = 0;
                for (int k = 0; k < references; k++)
                    sum += Av1InterPred.PredictTranslation(reference, meta, tables, k == 0 ? name : name1, plane, ssx, ssy, k == 0 ? mv : mv1, 0, w, h, x, y, col, row, toLeft, toRight, toTop, toBottom,
                        true, p.BitDepth);
                shorts[r * w + c] = (short)(src[srcAt + (y + row) * srcW + x + col] - Av1InterPred.Average(sum, p.BitDepth));
            }
        }
    }

    /// <summary>
    /// One thread per mode-info cell of <paramref name="mi"/>: a block that is the mean of two references gets the vectors that <see cref="ChooseKernel"/> left behind <paramref name="around"/>;
    /// <paramref name="count"/>[0]: the blocks that took others.
    /// </summary>
    public static void ApplyKernel(Index1D i, ArrayView<int> mi, ArrayView<int> around, ArrayView<int> count, Av1FrameSeqEncodeParams p)
    {
        int m = i * Av1Mi.Stride, origin = mi[m + Av1Mi.Origin];
        if (!IsMean(mi, m)) return;
        int at = ChosenAt(p, (origin >> 17) * (p.FrameMiCols >> 1) + ((origin & 0xFFFF) >> 1)), vector = around[at], vector1 = around[at + 1];
        if ((vector != mi[m + Av1Mi.Mv0] | vector1 != mi[m + Av1Mi.Mv1]) & origin == ((i / p.FrameMiCols << 16) | i % p.FrameMiCols)) Atomic.Add(ref count[0], 1);
        mi[m + Av1Mi.Mv0] = vector;
        mi[m + Av1Mi.Mv1] = vector1;
        mi[m + Av1Mi.YMode] = Av1GlobalMotionKernels.PairModeOf(p, mi[m + Av1Mi.RefFrame], mi[m + Av1Mi.RefFrame1], vector | vector1);
    }

    /// <summary>One thread per mode-info cell, after a choice of filters that comes behind that of warped blocks: these have the regular one, as nothing says theirs.</summary>
    public static void WarpedFilterKernel(Index1D i, ArrayView<int> mi)
    {
        if (mi[i * Av1Mi.Stride + Av1Mi.MotionMode] == Av1WarpKernels.Warped) mi[i * Av1Mi.Stride + Av1Mi.InterpFilter] = 0;
    }
}

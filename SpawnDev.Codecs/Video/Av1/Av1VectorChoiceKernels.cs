// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks: their vectors by what they really cost. The motion search (Av1InterEncodeKernels.RefineKernel) looks for the least difference and takes one price for every vector
// that no neighbour in the grid has. What a vector costs in the stream is another matter: the decoder makes a stack of the vectors around a block (Av1MvRef.Find), and one of these takes a
// few bits, often less than one, while another is coded as its difference to one of them. So here, with every block in its place, each block with one reference weighs the vector it has against
// those of its stack and the zero vector: what the transformed and quantized residual of all planes leaves and costs (Av1BlockShapeKernels.PlaneCost), and the symbols of the mode that gives the vector,
// with the probabilities the frame starts from.
//
// A block's stack depends on its neighbours' choices, so the blocks take turns, as the fields of a chess board: in every launch those of one colour choose, from one snapshot of the grid,
// and take their choices together. Any choice is valid whatever the others do: Av1InterEncodeKernels.ModeKernel names the vectors afterwards. No atomics, the same on every backend.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The pass that chooses AV1 inter blocks' vectors among those they have and those their neighbours give them (see the file header).</summary>
internal static class Av1VectorChoiceKernels
{
    /// <summary>In a thread's transform ints, behind what Av1BlockShapeKernels.PlaneCost uses: the vector stack, then each different vector with the price of its cheapest mode.</summary>
    private const int LocAt = 768, VectorsAt = LocAt + Av1InterEncodeKernels.LocInts;

    /// <summary>In args.Modes, beside the most entries of the stack: the levels are those that are worth their bits.</summary>
    internal const int WithTrim = 512;

    /// <summary>
    /// Thread = 8x8 unit (raster, from args.Start on). <paramref name="chosen"/> gets the vector of the block that starts there: another than it has only for a block with one reference whose turn
    /// it is (args.Diagonal: the colour, 0 or 1). args.Modes: the most entries of the stack a mode may choose from; args.Lambda: the squared error a bit is worth, in the transform's units;
    /// args.SplitBits: what another vector has to save, in 1/512 bit.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> reference, ArrayView<int> constants, ArrayView<int> src, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> chosen,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        int unit = args.Start + i, cols = p.FrameMiCols >> 1;
        if (unit >= cols * (p.FrameMiRows >> 1)) return;
        int row8 = unit / cols, col8 = unit - row8 * cols, miRow = row8 * 2, miCol = col8 * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        int had = mi[own + Av1Mi.Mv0], from = mi[own + Av1Mi.RefFrame], second = mi[own + Av1Mi.RefFrame1], bsize = mi[own + Av1Mi.BSize] - 1;
        Av1InterEncodeKernels.SizeOf(bsize, out int w4, out int h4);
        int colour = (w4 == 4 & h4 == 4 ? (row8 >> 1) + (col8 >> 1) : row8 + col8) & 1, best = had;
        if (mi[own + Av1Mi.Origin] == ((miRow << 16) | miCol) & from > 0 & second <= 0 & colour == args.Diagonal & mi[own + Av1SegmentKernels.Rule] != Av1SegmentKernels.StandsStill
            & !Av1GlobalMotionKernels.IsGlobal(mi, own, p))
        {
            var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
            var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
            var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
            var loc = ints.SubView(LocAt, Av1InterEncodeKernels.LocInts);
            var tables = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
            Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
            args = Av1QuantizerSteps.OfBlock(args, tables, mi[own + Av1Mi.QIndex], false);
            bool highPrecision = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0;
            int count = Av1InterEncodeKernels.FindStack(constants, mi, loc, miRow, miCol, bsize, w4, h4, Av1MvRef.RefFrameType(from, second), tile, out int modeContext);

            // every mode of a block with one reference, as Av1InterEncodeKernels.ModeKernel goes through them: NEARESTMV, GLOBALMV, then NEARMV and NEWMV with each entry
            int vectors = 0;
            for (int candidate = 0; candidate < 2 * (1 + (args.Modes & (WithTrim - 1))); candidate++)
            {
                int index = candidate < 2 ? 0 : (candidate - 2) >> 1;
                int mode = candidate == 0 ? Av1InterEncodeKernels.NearestMvMode : candidate == 1 ? Av1InterEncodeKernels.GlobalMvMode
                    : (candidate & 1) == 0 ? Av1InterEncodeKernels.NearMvMode : Av1InterEncodeKernels.NewMvMode;
                int entry = mode == Av1InterEncodeKernels.NearMvMode ? index + 1 : index;
                if ((index == 0 | count > entry) & !(candidate == 1 & Av1GlobalMotionKernels.Has(p, from)))
                {
                    int vector = mode == Av1InterEncodeKernels.NewMvMode ? had : mode == Av1InterEncodeKernels.GlobalMvMode ? 0
                        : index > 0 ? loc[Av1MvRef.SThis + entry] : Av1Mv.Lower(loc[Av1MvRef.SCompList + entry], highPrecision, false);
                    int price = 0, at = vectors;
                    Av1InterEncodeKernels.InterMode<Av1SymbolPrice>(prices, 0, ref price, loc, count, modeContext, mode, index, vector, 0, highPrecision);
                    for (int k = 0; k < vectors; k++)
                        if (ints[VectorsAt + 2 * k] == vector) at = k;
                    if (at == vectors)
                    {
                        ints[VectorsAt + 2 * at] = vector;
                        ints[VectorsAt + 2 * at + 1] = price;
                        vectors++;
                    }
                    else if (price < ints[VectorsAt + 2 * at + 1]) ints[VectorsAt + 2 * at + 1] = price;
                }
            }

            int planes = Av1InterEncodeKernels.Planes(p);
            long least = long.MaxValue;
            for (int k = 0; k < vectors; k++)
            {
                int vector = ints[VectorsAt + 2 * k];
                long cost = (long)args.Lambda * (ints[VectorsAt + 2 * k + 1] + (vector == had ? 0 : args.SplitBits)) >> 9;
                Av1BlockShapeKernels.StartCost(prices, args.Lambda, out long coded, out long empty);
                for (int plane = 0; plane < planes; plane++)
                {
                    Residual(reference, constants, tables, src, shorts, p, miRow, miCol, w4, h4, plane, from, vector, out int w, out int h);
                    Av1BlockShapeKernels.PlaneCost(tables, prices, ints, shorts, scratch, args, (args.Modes & WithTrim) != 0, plane, w, h, ref coded, ref empty);
                }
                cost += coded < empty ? coded : empty;
                if (cost < least) { least = cost; best = vector; }
            }
        }
        chosen[unit] = best;
    }

    /// <summary>
    /// What the prediction from reference <paramref name="name"/> with vector <paramref name="mv"/> and the regular filter leaves over of a plane of a block, row by row to <paramref name="shorts"/>;
    /// <paramref name="w"/> x <paramref name="h"/>: its size there. <paramref name="meta"/>: the frame meta, <paramref name="tables"/>: the decoder's tables.
    /// </summary>
    internal static void Residual(ArrayView<int> reference, ArrayView<int> meta, ArrayView<int> tables, ArrayView<int> src, ArrayView<short> shorts, Av1FrameSeqEncodeParams p, int miRow, int miCol,
        int w4, int h4, int plane, int name, int mv, out int w, out int h)
    {
        int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), x = miCol * 4 >> ssx, y = miRow * 4 >> ssy;
        w = w4 * 4 >> ssx;
        h = h4 * 4 >> ssy;
        int toLeft = -(miCol * 32), toRight = (p.FrameMiCols - w4 - miCol) * 32, toTop = -(miRow * 32), toBottom = (p.FrameMiRows - h4 - miRow) * 32;
        int srcW = plane == 0 ? p.Width : p.ChromaWidth, srcH = plane == 0 ? p.Height : p.ChromaHeight, srcAt = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
        for (int r = 0; r < h; r++)
        {
            int row = y + r < srcH ? r : srcH - 1 - y;   // past the picture as Av1InterEncodeKernels.Residual has it; every block has some of it
            for (int c = 0; c < w; c++)
            {
                int col = x + c < srcW ? c : srcW - 1 - x;
                shorts[r * w + c] = (short)(src[srcAt + (y + row) * srcW + x + col] - Av1InterPred.PredictTranslation(reference, meta, tables, name, plane, ssx, ssy, mv, 0, w, h, x, y, col, row,
                    toLeft, toRight, toTop, toBottom, false, p.BitDepth));
            }
        }
    }

    /// <summary>One thread per mode-info cell: an inter block's cells get its first vector from <see cref="ChooseKernel"/>; <paramref name="count"/>[0]: the blocks that took another.</summary>
    public static void ApplyKernel(Index1D i, ArrayView<int> mi, ArrayView<int> chosen, ArrayView<int> count, Av1FrameSeqEncodeParams p)
    {
        int m = i * Av1Mi.Stride, origin = mi[m + Av1Mi.Origin];
        if (mi[m + Av1Mi.RefFrame] > 0)
        {
            int vector = chosen[(origin >> 17) * (p.FrameMiCols >> 1) + ((origin & 0xFFFF) >> 1)];
            if (vector != mi[m + Av1Mi.Mv0] & origin == ((i / p.FrameMiCols << 16) | i % p.FrameMiCols)) Atomic.Add(ref count[0], 1);
            mi[m + Av1Mi.Mv0] = vector;
            if (mi[m + Av1Mi.RefFrame1] <= 0 & !Av1GlobalMotionKernels.IsGlobal(mi, m, p)) mi[m + Av1Mi.YMode] = Av1GlobalMotionKernels.ModeOf(p, mi[m + Av1Mi.RefFrame], vector);
        }
    }
}

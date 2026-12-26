// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks: what a block could be instead, by what it really costs. A block can have another reference or two, a mask between the two, be warped, or overlap its neighbours. By the
// differences of the prediction alone such a block is often closer, and one number stands for everything it takes to code; whether the residual gets smaller by it the difference does not say.
// So here each of these is an alternative to what the block is, one after the other, for all blocks of the frame at once:
//   1. the mode info and the prediction are kept as they are; every block that may have the alternative takes it (ProposeKernel, or the kernels of masks, warps and overlaps);
//   2. the decoder's own prediction (Av1InterPred.InterPredKernel) of the whole frame with that;
//   3. CostKernel: what the transformed and quantized residual of all planes leaves and costs (Av1BlockShapeKernels.PlaneCost), and the symbols for references, vectors, motion mode, mask and
//      filter, with the probabilities the frame starts from and the neighbours as they are;
//   4. DecideKernel keeps it where that is less than what the block cost before, and gives every other block its mode info back; RestoreKernel gives those their prediction back.
// No block sees another's choice of the same turn: no order, the same on every backend.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The passes that weigh other references, masks, warps and overlaps for AV1's inter blocks by their real cost (see the file header).</summary>
internal static class Av1AlternativeKernels
{
    /// <summary>The alternatives, in the order they are tried: a block of one reference with both or with the second alone, one of two with the first or the second alone, then the others (the picture's own movement, Av1GlobalMotion, before warps and overlaps, which go by the vectors around them).</summary>
    internal const int Both = 0, Other = 1, FirstOfTwo = 2, SecondOfTwo = 3, Mask = 4, Warp = 5, Overlap = 6, Global = 7, Kinds = 8;

    /// <summary>In <see cref="ProposeKernel"/>'s options: the blocks say their filters; blocks that have the second reference alone are asked, too.</summary>
    internal const int OwnFilters = 1, EveryStart = 2;

    /// <summary>In args.Modes, beside the most entries of the vector stack a mode may choose from: the costs are those of the alternative, for the blocks alone that have it.</summary>
    internal const int OfAlternative = 256;

    /// <summary>In args.Modes: the levels are those that are worth their bits.</summary>
    internal const int WithTrim = 512;

    /// <summary>In a thread's transform ints, behind what Av1BlockShapeKernels.PlaneCost uses: the vector stack.</summary>
    private const int LocAt = 768;

    /// <summary>Behind the mode info that is kept: the blocks' costs, two ints for each 8x8 unit, first of what the block is, then of the alternative.</summary>
    internal static long CostInts(int units) => 4L * units;
    private static int CostsAt(Av1FrameSeqEncodeParams p) => p.FrameMiCols * p.FrameMiRows * Av1Mi.Stride;

    /// <summary>
    /// Thread = mode-info cell: the cell of a block that may have the alternative <paramref name="kind"/> (up to <see cref="SecondOfTwo"/>) takes it. The second reference is
    /// <paramref name="with"/>, and what a block of the last frame would have there is <see cref="Av1MaskKernels.OtherVector"/> of its first cell. With <see cref="OwnFilters"/> in <paramref name="options"/> (the
    /// blocks say their filters) one that does not move gets the usual filter, as it says none.
    /// </summary>
    public static void ProposeKernel(Index1D i, ArrayView<int> mi, Av1FrameSeqEncodeParams p, int kind, int with, int options)
    {
        int m = i * Av1Mi.Stride, from = mi[m + Av1Mi.RefFrame], first = mi[m + Av1Mi.Mv0], second = mi[m + Av1Mi.Mv1], origin = mi[m + Av1Mi.Origin];
        bool pair = mi[m + Av1Mi.RefFrame1] > 0, ofTwo = kind == FirstOfTwo | kind == SecondOfTwo;
        bool last = from == Av1InterEncodeKernels.LastFrame, far = from == with & (options & EveryStart) != 0;
        if (from <= 0 | pair != ofTwo | (!ofTwo & !last & !far) | mi[m + Av1SegmentKernels.Rule] != 0) return;
        if (!ofTwo)
        {
            int other = mi[((origin >> 16) * p.FrameMiCols + (origin & 0xFFFF)) * Av1Mi.Stride + Av1MaskKernels.OtherVector];
            second = last ? other : first;
            first = last ? first : other;
        }
        bool both = kind == Both, one = kind == Other ? last : kind == SecondOfTwo;   // whether it has the second reference alone then
        int vector = one ? second : first, moves = both ? first | second : vector;
        mi[m + Av1Mi.RefFrame] = one ? with : Av1InterEncodeKernels.LastFrame;
        mi[m + Av1Mi.RefFrame1] = both ? with : Av1InterEncodeKernels.NoneFrame;
        mi[m + Av1Mi.Mv0] = vector;
        mi[m + Av1Mi.Mv1] = both ? second : 0;
        mi[m + Av1Mi.YMode] = both ? Av1GlobalMotionKernels.PairModeOf(p, Av1InterEncodeKernels.LastFrame, with, moves) : Av1GlobalMotionKernels.ModeOf(p, mi[m + Av1Mi.RefFrame], moves);
        mi[m + Av1Mi.CompIdx] = 1;
        mi[m + Av1Mi.CompType] = 0;
        if ((options & OwnFilters) != 0 & moves == 0) mi[m + Av1Mi.InterpFilter] = 0;
    }

    /// <summary>
    /// Thread = 8x8 unit (raster, from args.Start on): what the inter block that starts there costs, to <paramref name="costs"/>. <paramref name="mi"/> says what it is,
    /// <paramref name="around"/> what its neighbours are; with <see cref="OfAlternative"/> in args.Modes a block that is the same in both is left out. <paramref name="frame"/>: the prediction;
    /// args.Lambda: the squared error a bit is worth, in the transform's units.
    /// </summary>
    public static void CostKernel(Index1D i, ArrayView<int> src, ArrayView<int> frame, ArrayView<int> constants, ArrayView<int> prices, ArrayView<int> mi, ArrayView<int> around,
        ArrayView<int> xfInt, ArrayView<short> xfShort, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        int unit = args.Start + i, cols = p.FrameMiCols >> 1, units = cols * (p.FrameMiRows >> 1);
        if (unit >= units) return;
        int miRow = unit / cols * 2, miCol = (unit - unit / cols * cols) * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, from = mi[own + Av1Mi.RefFrame];
        bool alternative = (args.Modes & OfAlternative) != 0;
        if (from <= 0 | mi[own + Av1Mi.Origin] != ((miRow << 16) | miCol)) return;
        if (alternative & Same(mi, around, own)) return;
        int bsize = mi[own + Av1Mi.BSize] - 1, second = mi[own + Av1Mi.RefFrame1], mv = mi[own + Av1Mi.Mv0], mv1 = mi[own + Av1Mi.Mv1], motion = mi[own + Av1Mi.MotionMode];
        Av1InterEncodeKernels.SizeOf(bsize, out int w4, out int h4);
        var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
        var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        var tab = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
        var loc = ints.SubView(LocAt, Av1InterEncodeKernels.LocInts);
        args = Av1QuantizerSteps.OfBlock(args, tab, mi[own + Av1Mi.QIndex], false);
        p = args.P;
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, 0, out var tile, out _);
        bool global = Av1GlobalMotionKernels.IsGlobal(mi, own, p);   // it says no filter and no motion mode
        bool highPrecision = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0, warps = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowWarpedMotion] != 0;
        int a = miRow > tile.TileMiRowStart ? own - p.FrameMiCols * Av1Mi.Stride : -1, l = miCol > tile.TileMiColStart ? own - Av1Mi.Stride : -1;

        // the symbols. That a neighbour gives a sample for a model is taken for granted where the frame has warped blocks
        int price = 0, filterPrice = 0;
        Av1InterEncodeKernels.References<Av1SymbolPrice>(prices, 0, ref price, constants, around, loc, a, l, from, second);
        if (!global) Av1InterEncodeKernels.MotionAndMask<Av1SymbolPrice>(prices, 0, ref price, constants, around, tile, miRow, miCol, a, l, bsize, w4, h4, from, second, warps, motion,
            mi[own + Av1Mi.CompIdx], mi[own + Av1Mi.CompType]);
        if (motion != Av1WarpKernels.Warped & !global) Av1InterEncodeKernels.Filters<Av1SymbolPrice>(prices, 0, ref filterPrice, constants, around, a, l, from, second, mi[own + Av1Mi.InterpFilter]);
        int count = Av1InterEncodeKernels.FindStack(constants, around, loc, miRow, miCol, bsize, w4, h4, Av1MvRef.RefFrameType(from, second), tile, out int modeContext);
        price += Av1InterEncodeKernels.CheapestMode(prices, loc, count, modeContext, second > 0, mv, mv1, highPrecision, args.Modes & (OfAlternative - 1), filterPrice, false,
            Av1GlobalMotionKernels.VectorOf(constants, p, from, second, bsize, w4, h4, miRow, miCol), global, out _);

        Av1BlockShapeKernels.StartCost(prices, args.Lambda, out long coded, out long empty);
        int planes = Av1InterEncodeKernels.Planes(p);
        for (int plane = 0; plane < planes; plane++)
        {
            int w = w4 * 4 >> Av1InterEncodeKernels.SsX(p, plane), h = h4 * 4 >> Av1InterEncodeKernels.SsY(p, plane);
            Av1InterEncodeKernels.Residual(src, frame, shorts, miRow, miCol, plane, w, h, p, out _);
            Av1BlockShapeKernels.PlaneCost(tab, prices, ints, shorts, scratch, args, (args.Modes & WithTrim) != 0, plane, w, h, ref coded, ref empty);
        }
        Av1InterEncodeKernels.SetLong(around, CostsAt(p) + 2 * (alternative ? units + unit : unit), ((long)args.Lambda * price >> 9) + (coded < empty ? coded : empty));
    }

    /// <summary>Whether the block that starts at mode info <paramref name="own"/> says the same in both grids, but for what no symbol says.</summary>
    private static bool Same(ArrayView<int> mi, ArrayView<int> other, int own)
    {
        bool same = mi[own + Av1Mi.YMode] == other[own + Av1Mi.YMode];
        for (int k = Av1Mi.RefFrame; k <= Av1Mi.CompIdx; k++)
            if (k == Av1Mi.RefFrame | k >= Av1Mi.RefFrame1) same &= mi[own + k] == other[own + k];
        return same;
    }

    /// <summary>
    /// Thread = 8x8 unit, after <see cref="CostKernel"/>: the block that starts there stays the alternative it is in <paramref name="mi"/> where that costs less than what it was, by more
    /// than <paramref name="margin"/>, which <paramref name="kept"/> still has, else it gets that back. <paramref name="taken"/>: 1 where it stays. <paramref name="count"/>, from 2 * <paramref name="kind"/> on: how many do, and how
    /// many 8x8 units more have two references by it.
    /// </summary>
    public static void DecideKernel(Index1D i, ArrayView<int> mi, ArrayView<int> kept, ArrayView<int> taken, ArrayView<int> count, Av1FrameSeqEncodeParams p, int kind,
        int margin)
    {
        int cols = p.FrameMiCols >> 1, units = cols * (p.FrameMiRows >> 1), miRow = i / cols * 2, miCol = (i - i / cols * cols) * 2, own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        taken[i] = 0;
        if (mi[own + Av1Mi.RefFrame] <= 0 | mi[own + Av1Mi.Origin] != ((miRow << 16) | miCol)) return;
        if (Same(mi, kept, own)) return;
        int costs = CostsAt(p);
        long cost = Av1InterEncodeKernels.Long(kept, costs + 2 * (units + i));
        Av1InterEncodeKernels.SizeOf(mi[own + Av1Mi.BSize] - 1, out int w4, out int h4);
        if (cost + margin < Av1InterEncodeKernels.Long(kept, costs + 2 * i))
        {
            Av1InterEncodeKernels.SetLong(kept, costs + 2 * i, cost);
            taken[i] = 1;
            int two = (mi[own + Av1Mi.RefFrame1] > 0 ? 1 : 0) - (kept[own + Av1Mi.RefFrame1] > 0 ? 1 : 0);
            Atomic.Add(ref count[2 * kind], 1);
            if (two != 0) Atomic.Add(ref count[2 * kind + 1], two * (w4 * h4 >> 2));
            return;
        }
        for (int r = 0; r < h4; r++)
            for (int c = 0; c < w4 * Av1Mi.Stride; c++)
            {
                int m = own + r * p.FrameMiCols * Av1Mi.Stride + c;
                mi[m] = kept[m];
            }
    }

    /// <summary>Thread = sample of the frame: the prediction it had, <paramref name="plain"/>, where <see cref="DecideKernel"/> did not take the alternative.</summary>
    public static void RestoreKernel(Index1D i, ArrayView<int> plain, ArrayView<int> frame, ArrayView<int> mi, ArrayView<int> taken, Av1FrameSeqEncodeParams p)
    {
        int plane = i < p.ReconUOff ? 0 : i < p.ReconVOff ? 1 : 2, at = i - (plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff);
        int stride = p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane), y = at / stride, x = at - y * stride;
        int row = (y << Av1InterEncodeKernels.SsY(p, plane)) >> 2, col = (x << Av1InterEncodeKernels.SsX(p, plane)) >> 2;
        if (row >= p.FrameMiRows | col >= p.FrameMiCols) return;
        int origin = mi[(row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.Origin];
        if (taken[(origin >> 17) * (p.FrameMiCols >> 1) + ((origin & 0xFFFF) >> 1)] == 0) frame[i] = plain[i];
    }
}

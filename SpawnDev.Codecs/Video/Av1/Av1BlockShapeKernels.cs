// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 inter blocks: the shape of each 16x16 position by what it really costs. A position can be one block, four of 8x8, two of 16x8 or two of 8x16, or one of the last two halves beside two 8x8
// blocks. By the differences of the prediction alone
// (Av1InterEncodeKernels.SplitKernel, HalvesKernel) smaller blocks are always closer, and one number stands for everything they take to code; whether what is left over has any coefficients in the
// end, and how many, the difference does not say. Here every shape is tried: the prediction, the transform, the quantizer and the prices of the symbols, with the probabilities the frame starts
// from. The shape with the least squared error plus lambda times bits stays.
//
// The vectors are the motion search's: for a block of a shape those of the 8x8 units in it, and the one of the whole position. What a vector costs depends on the blocks around it: those in the
// position are known, of those outside it the vectors the search found are taken. Every position reads the search's vectors and writes a place of its own: no order, the same on every backend.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The pass that chooses the shapes of AV1's inter blocks up to 16x16 (see the file header).</summary>
internal static class Av1BlockShapeKernels
{
    /// <summary>
    /// The shapes of a position, in the order they are tried, then those of three blocks, each with the number of its partition: put together from the parts of the others.
    /// <see cref="Shapes"/>: how many.
    /// </summary>
    internal const int OneBlock = 0, Quarters = 1, Across = 2, Tall = 3, Threes = Av1InterEncodeKernels.PartitionHorizontalA, Shapes = Threes + 4;

    /// <summary>args.Modes: two of 16x8 or 8x16 are allowed; the levels are those that are worth their bits (<see cref="Av1InterEncodeKernels.Trim"/>); with the first, three blocks too.</summary>
    internal const int WithHalves = 1, WithTrim = 2, WithThrees = 4;

    /// <summary>
    /// In a thread's transform ints: the coefficients before the quantizer, then for each shape that is tried the vectors of the position's four units, then what each block of those shapes costs
    /// (low and high half): four of 8x8, two of 16x8, two of 8x16.
    /// </summary>
    private const int KeptAt = 2 * 256, UnitsAt = KeptAt + 256, CostsAt = UnitsAt + Threes * 4;

    /// <summary>
    /// What a block says of its mode, 512 a bit, where its vector is a neighbour's, none, or a new one (whose difference comes on top): a film's average. The real prices need the vector stack,
    /// which is known when every block has its place (<see cref="Av1VectorChoiceKernels"/>).
    /// </summary>
    private const int NeighbourPrice = 768, ZeroPrice = 1792, NewPrice = 1126;

    /// <summary>In the vectors' buffer: the 8x8 units' of the search, the 16x16 positions' of the search, then the units' of the chosen shapes, and the shapes.</summary>
    internal static int PositionsAt(int units) => units;
    /// <inheritdoc cref="PositionsAt"/>
    internal static int ChosenAt(int units, int positions) => units + positions;
    /// <inheritdoc cref="PositionsAt"/>
    internal static int ShapesAt(int units, int positions) => 2 * units + positions;
    /// <summary>The length of the vectors' buffer.</summary>
    internal static int Length(int units, int positions) => 2 * (units + positions);

    /// <summary>
    /// Thread = 16x16 position (raster, from args.Start on). A position with a block of two references stays as it is (<see cref="ApplyKernel"/>). args.Lambda: the squared error a bit is worth, in
    /// the transform's units.
    /// </summary>
    public static void ChooseKernel(Index1D i, ArrayView<int> reference, ArrayView<int> constants, ArrayView<int> src, ArrayView<int> prices, ArrayView<int> vectors, ArrayView<int> xfInt,
        ArrayView<short> xfShort, ArrayView<byte> levels, Av1ResidualArgs args)
    {
        var p = args.P;
        int cols = Av1InterEncodeKernels.Cols16(p), position = args.Start + i, row = position / cols, col = position - row * cols;
        int cols8 = p.FrameMiCols >> 1, rows8 = p.FrameMiRows >> 1, units = cols8 * rows8, positions = cols * ((p.FrameMiRows + 3) >> 2), first = row * 2 * cols8 + col * 2;
        int whole = vectors[PositionsAt(units) + position], shape = OneBlock;
        args = Av1QuantizerSteps.OfBlock(args, constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt),
            Av1QuantizerSteps.IndexOf(constants, p, row << 2, col << 2, constants[p.SegmentMapAt + position] & 7), false);
        if (!HasPair(vectors, p, position))
        {
            var ints = xfInt.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfIntLength, Av1FrameSequentialEncodeKernel.XfIntLength);
            var shorts = xfShort.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
            var scratch = levels.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
            var tab = constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt);
            Av1InterEncodeKernels.SlotOf(p, row * 4, col * 4, 0, out var tile, out _);
            bool inside16 = Av1InterEncodeKernels.Whole16(p, row * 4, col * 4), highPrecision = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp] != 0;
            long least = long.MaxValue, sum = 0, best = long.MaxValue;
            // one block with its vector; four with the unit's or the whole position's; twice two with those of the two units in them or the whole position's
            for (int trial = 0; trial < 21; trial++)
            {
                int tried = trial == 0 ? OneBlock : trial < 9 ? Quarters : trial < 15 ? Across : Tall, from = trial == 0 ? 0 : trial < 9 ? 1 : trial < 15 ? 9 : 15;
                int candidates = tried == OneBlock ? 1 : tried == Quarters ? 2 : 3, block = (trial - from) / candidates, candidate = trial - from - block * candidates;
                int w4 = tried == OneBlock | tried == Across ? 4 : 2, h4 = tried == OneBlock | tried == Tall ? 4 : 2, unit = tried == Across ? block * 2 : block;
                int unitRow = unit >> 1, unitCol = unit & 1, at = first + unitRow * cols8 + unitCol, other = at + (tried == Across ? 1 : cols8);
                bool allowed = tried == Quarters | (inside16 & (tried == OneBlock | ((args.Modes & WithHalves) != 0 & (tried == Across | p.HalfChroma == 0))));
                bool there = allowed & (row * 2 + unitRow < rows8) & (col * 2 + unitCol < cols8), tries = there;
                int vector = whole;
                if (there & tried != OneBlock)
                {
                    int own = vectors[at], beside = tried == Quarters ? own : vectors[other];
                    vector = candidate == 0 ? own : candidate == 1 & tried != Quarters ? beside : whole;
                    tries = candidate == 0 | (vector != own & (candidate == 1 | vector != beside));
                }
                if (candidate == 0) best = long.MaxValue;
                if (tries)
                {
                    int miRow = row * 4 + unitRow * 2, miCol = col * 4 + unitCol * 2, name = Av1InterEncodeKernels.ReferenceOf(vector), mv = Av1InterEncodeKernels.WithoutMark(vector);
                    long cost = Av1LargeTransformKernels.Worth(args.Lambda, VectorPrice(vectors, prices, ints, tile, tried, unit, at, cols8, miRow, miCol, name, mv, highPrecision))
                        + BlockCost(reference, constants, tab, src, prices, ints, shorts, scratch, args, miRow, miCol, w4, h4, name, mv);
                    if (cost < best)
                    {
                        best = cost;
                        for (int k = 0; k < 4; k++)
                            if (tried == OneBlock | (tried == Quarters & k == unit) | (tried == Across & k >> 1 == block) | (tried == Tall & (k & 1) == block)) ints[UnitsAt + tried * 4 + k] = vector;
                    }
                }
                if (candidate == candidates - 1)
                {
                    if (there)
                    {
                        sum += best;
                        if (tried != OneBlock)
                        {
                            int to = CostsAt + ((tried == Quarters ? 0 : tried == Across ? 4 : 6) + block) * 2;
                            ints[to] = (int)(uint)best;
                            ints[to + 1] = (int)(best >> 32);
                        }
                    }
                    if (trial == 0 | trial == 8 | trial == 14 | trial == 20)
                    {
                        sum += Av1LargeTransformKernels.Worth(args.Lambda, PartitionPrice(prices, inside16, tried));
                        if (allowed & sum < least)
                        {
                            least = sum;
                            shape = tried;
                        }
                        sum = 0;
                    }
                }
            }
            // half of one shape and two quarters: what they cost is known, but for what the vectors of the blocks before them would be then
            bool threes = inside16 & (args.Modes & (WithHalves | WithThrees)) == (WithHalves | WithThrees);
            for (int tried = Threes; tried < Shapes; tried++)
            {
                bool tall = (tried & 2) != 0, second = (tried & 1) == 0;   // the half that is one block
                if (threes & (!tall | p.HalfChroma == 0))
                {
                    int firstOf = second ? 0 : tall ? 1 : 2;
                    sum = Av1LargeTransformKernels.Worth(args.Lambda, PartitionPrice(prices, true, tried)) + CostOf(ints, (tall ? 6 : 4) + (second ? 1 : 0)) + CostOf(ints, firstOf)
                        + CostOf(ints, firstOf + (tall ? 2 : 1));
                    if (sum < least)
                    {
                        least = sum;
                        shape = tried;
                    }
                }
            }
            for (int k = 0; k < 4; k++)
                if ((row * 2 + (k >> 1) < rows8) & (col * 2 + (k & 1) < cols8))
                {
                    int from = shape;
                    if (shape >= Threes)
                    {
                        bool tall = (shape & 2) != 0, large = ((tall ? k & 1 : k >> 1) != 0) == ((shape & 1) == 0);
                        from = !large ? Quarters : tall ? Tall : Across;
                    }
                    vectors[ChosenAt(units, positions) + first + (k >> 1) * cols8 + (k & 1)] = ints[UnitsAt + from * 4 + k];
                }
        }
        vectors[ShapesAt(units, positions) + position] = shape;
    }

    /// <summary>What a block of the shapes that were tried costs (<see cref="CostsAt"/>).</summary>
    private static long CostOf(ArrayView<int> ints, int block) => ((long)ints[CostsAt + block * 2 + 1] << 32) + (uint)ints[CostsAt + block * 2];

    /// <summary>Whether the position's one vector or one of its units' is the first of two.</summary>
    private static bool HasPair(ArrayView<int> vectors, Av1FrameSeqEncodeParams p, int position)
    {
        int cols = Av1InterEncodeKernels.Cols16(p), row = position / cols, col = position - row * cols, cols8 = p.FrameMiCols >> 1, rows8 = p.FrameMiRows >> 1;
        bool pair = Av1InterEncodeKernels.IsPair(vectors[PositionsAt(cols8 * rows8) + position]);
        for (int k = 0; k < 4; k++)
        {
            int r = row * 2 + (k >> 1), c = col * 2 + (k & 1);
            if (r < rows8 & c < cols8) pair |= Av1InterEncodeKernels.IsPair(vectors[r * cols8 + c]);
        }
        return pair;
    }

    /// <summary>
    /// What a block's vector costs, 512 a bit: little where the block to the left or above has the same into the same reference, else its difference to the nearer of the two. In the position they
    /// are what the blocks before took, outside of it what the search found.
    /// </summary>
    private static int VectorPrice(ArrayView<int> vectors, ArrayView<int> prices, ArrayView<int> ints, Av1FrameSeqEncodeParams tile, int shape, int unit, int at, int cols8, int miRow, int miCol,
        int name, int mv, bool highPrecision)
    {
        int nearest = int.MaxValue;
        for (int side = 0; side < 2; side++)
        {
            bool within = side == 0 ? (unit & 1) != 0 : unit > 1, there = side == 0 ? miCol > tile.TileMiColStart : miRow > tile.TileMiRowStart;
            int beside = 0;
            if (there)
            {
                int v = within ? ints[UnitsAt + shape * 4 + unit - 1 - side] : vectors[side == 0 ? at - 1 : at - cols8];
                there = Av1InterEncodeKernels.ReferenceOf(v) == name;
                if (there) beside = Av1InterEncodeKernels.WithoutMark(v);
            }
            int price = NeighbourPrice;
            if (!there | beside != mv)
            {
                price = NewPrice;
                Av1InterEncodeKernels.MvDifference<Av1SymbolPrice>(prices, 0, ref price, Av1Mv.Row(mv) - Av1Mv.Row(beside), Av1Mv.Col(mv) - Av1Mv.Col(beside), highPrecision);
            }
            if (price < nearest) nearest = price;
        }
        return mv == 0 & nearest > ZeroPrice ? ZeroPrice : nearest;
    }

    /// <summary>What a position's partition costs, 512 a bit, beside blocks as large as itself. At the picture's edge there is no choice.</summary>
    private static int PartitionPrice(ArrayView<int> prices, bool inside16, int shape)
    {
        if (!inside16) return 0;
        int symbol = shape >= Threes ? shape : shape == OneBlock ? 0 : shape == Across ? 1 : shape == Tall ? 2 : 3;   // PARTITION_NONE, _HORZ, _VERT, _SPLIT
        int price = Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(symbol, Av1ContextLayout.PartitionCdf + 4 * 11, 10));
        if (shape == Quarters) price += 4 * Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(0, Av1ContextLayout.PartitionCdf, 4));   // none of them in four of 4x4
        return price;
    }

    /// <summary>
    /// What a block with one vector leaves and costs in all planes: each plane with its levels or without any, whichever is less, or the whole block without (its skip flag). Without the block's
    /// mode and vector.
    /// </summary>
    private static long BlockCost(ArrayView<int> reference, ArrayView<int> constants, ArrayView<int> tab, ArrayView<int> src, ArrayView<int> prices, ArrayView<int> ints, ArrayView<short> shorts,
        ArrayView<byte> scratch, Av1ResidualArgs args, int miRow, int miCol, int w4, int h4, int name, int mv)
    {
        var p = args.P;
        int planes = Av1InterEncodeKernels.Planes(p);
        StartCost(prices, args.Lambda, out long coded, out long empty);
        for (int plane = 0; plane < planes; plane++)
        {
            Av1VectorChoiceKernels.Residual(reference, constants, tab, src, shorts, p, miRow, miCol, w4, h4, plane, name, mv, out int w, out int h);
            PlaneCost(tab, prices, ints, shorts, scratch, args, (args.Modes & WithTrim) != 0, plane, w, h, ref coded, ref empty);
        }
        return coded < empty ? coded : empty;
    }

    /// <summary>What a block's skip flag costs: with levels in some plane (<paramref name="coded"/>) and without any (<paramref name="empty"/>). <see cref="PlaneCost"/> adds the planes.</summary>
    internal static void StartCost(ArrayView<int> prices, int lambda, out long coded, out long empty)
    {
        coded = Av1LargeTransformKernels.Worth(lambda, SkipPrice(prices, 0));
        empty = Av1LargeTransformKernels.Worth(lambda, SkipPrice(prices, 1));
    }

    /// <summary>
    /// Adds what a plane of an inter block leaves and costs, whose residual is in <paramref name="shorts"/>, row by row: with its levels or without any, whichever is less, to
    /// <paramref name="coded"/>, and without any to <paramref name="empty"/>. By the symbols themselves: Av1InterEncodeKernels.Trim's prices are those of key frames, where few blocks are empty.
    /// Uses 768 of <paramref name="ints"/>. <paramref name="trim"/>: the levels are those that are worth their bits.
    /// </summary>
    internal static void PlaneCost(ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> ints, ArrayView<short> shorts, ArrayView<byte> scratch, Av1ResidualArgs args, bool trim, int plane,
        int w, int h, ref long coded, ref long empty)
    {
        int n = w * h;
        args = Av1InterEncodeKernels.OfPlane(args, plane);
        Av1ForwardTypedGpu.Forward2d(shorts, ints, 0, n, 2 * n, w, h, 0, 0);
        Av1InterEncodeKernels.ThroughMatrix(ints, tab, Av1InterEncodeKernels.MatrixOf(args.P, tab, plane, w, h, 0), w, h);
        for (int c = 0; c < n; c++) ints[KeptAt + c] = ints[c];
        if (trim) Av1InterEncodeKernels.QuantizeTrimmed(ints, w, h, args.QDc, args.QAc, args.Lambda, args.DeadZone, 0);
        else Av1ForwardQuantizerGpu.QuantizeBlockDeadZone(ints, 0, n, args.QDc, args.QAc, args.DeadZone);
        long left = 0, energy = 0;
        for (int c = 0; c < n; c++)
        {
            long v = ints[KeptAt + c], e = v - (long)ints[c] * (c == 0 ? args.QDc : args.QAc);
            energy += v * v;
            left += e * e;
        }
        int context = plane == 0 ? 0 : 7, price = 0;   // a transform as large as the block; chroma between blocks without any
        Av1LargeTransformKernels.Coefficients<Av1SymbolPrice>(tab, ints, 0, true, prices, 0, ref price, 0, scratch, w, h, plane, context, 0,
            plane == 0 & args.P.AllTypes != 0 ? Av1LargeTransformKernels.TypeEntry(tab, true, true, w < h ? w >> 3 : h >> 3, 0, 0) : Av1LargeTransformKernels.InterType(plane, w, h));
        long with = left + Av1LargeTransformKernels.Worth(args.Lambda, price), without = energy + Av1LargeTransformKernels.Worth(args.Lambda, Av1SymbolPrice.Of(prices,
            Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.TxbSkipCdf + (Av1LargeTransformKernels.SizeContext(w, h) * Av1KeyframeConstantsGpu.TxbSkipContexts + context) * 3, 2)));
        int weight = Av1InterEncodeKernels.WeightOf(args.P, plane);
        coded += Av1InterEncodeKernels.Weighed(with < without ? with : without, weight);
        empty += Av1InterEncodeKernels.Weighed(energy, weight);
    }

    /// <summary>The price of a block's skip flag, where one of its two neighbours has it.</summary>
    private static int SkipPrice(ArrayView<int> prices, int skip) => Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(skip, Av1ContextLayout.SkipTxfmCdfs + 3, 2));

    /// <summary>
    /// Thread = 16x16 position, after <see cref="ChooseKernel"/>: its vectors and its shape to where Av1InterEncodeKernels.ModeInfoKernel reads them. One with a block of two references takes
    /// <see cref="Av1InterEncodeKernels.SplitKernel"/>'s choice. <paramref name="costs"/> stays the differences, for the choice between inter and intra blocks. <paramref name="count"/>: the
    /// positions of each shape.
    /// </summary>
    public static void ApplyKernel(Index1D i, ArrayView<int> mvs, ArrayView<int> costs, ArrayView<int> mvs8, ArrayView<int> costs8, ArrayView<int> vectors, ArrayView<int> count,
        Av1FrameSeqEncodeParams p, int bias)
    {
        int cols = Av1InterEncodeKernels.Cols16(p), row = i / cols, col = i - row * cols, cols8 = p.FrameMiCols >> 1, rows8 = p.FrameMiRows >> 1, first = row * 2 * cols8 + col * 2;
        int units = cols8 * rows8, positions = cols * ((p.FrameMiRows + 3) >> 2);
        if (HasPair(vectors, p, i)) Av1InterEncodeKernels.SplitKernel(i, mvs, costs, mvs8, costs8, p, bias);
        else
        {
            int shape = vectors[ShapesAt(units, positions) + i], chosen = ChosenAt(units, positions), cost = bias;
            for (int k = 0; k < 4; k++)
            {
                int r = row * 2 + (k >> 1), c = col * 2 + (k & 1);
                if (r < rows8 & c < cols8)
                {
                    cost += costs8[r * cols8 + c];
                    mvs8[r * cols8 + c] = vectors[chosen + r * cols8 + c];
                }
            }
            if (shape != OneBlock)
            {
                mvs[i] = shape == Quarters ? Av1InterEncodeKernels.SplitBlock : shape == Across ? Av1InterEncodeKernels.AcrossBlocks : shape == Tall ? Av1InterEncodeKernels.TallBlocks
                    : Av1InterEncodeKernels.ThreeBlocks + shape - Threes;
                if (cost < costs[i] | !Av1InterEncodeKernels.Whole16(p, row * 4, col * 4)) costs[i] = cost;
            }
            Atomic.Add(ref count[shape], 1);
        }
    }
}

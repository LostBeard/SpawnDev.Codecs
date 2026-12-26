// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Lossless AV1 frames (base_q_idx 0): every transform block is a 4x4 Walsh-Hadamard transform whose levels give the residual back
// exactly, there are no loop filters, and the reconstruction is the source. So nothing waits for a neighbour: every 16x16 position
// predicts from the source around it, chooses and codes on its own. Two passes: ChooseKernel weighs inter, one, four or sixteen
// intra blocks, every mode of each and palettes by what their levels take; ResidualKernel makes the levels and contexts of what was
// chosen. Av1InterEncodeKernels.SymbolizeLosslessKernel codes them.

using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp9;

namespace SpawnDev.Codecs.Video.Av1;

internal static class Av1LosslessKernels
{
    private const int DcPred = 0, VPred = 1, D67Pred = 8, UvCflPred = 13, PartitionNone = 0, Block64x64 = 12, LastFrame = 1, NoneFrame = -1;

    // the candidates of a block's plane: mode * 7 + angle delta + 3; then luma's five filter intra modes or, for chroma, chroma from luma; then a palette
    private const int Modes = 13 * 7, FilterModes = 5, Candidates = Modes + FilterModes, FromPalette = Candidates;

    // the blocks of a position: the 16x16 one, four of 8x8, sixteen of 4x4 (4:2:0's chroma has four there, one for each 8x8, 4:2:2's eight, one for two luma blocks beside each other)
    private const int Units = 21, FirstSmall = 5;

    // a thread's scratch: the decoder's intra predictor, the neighbours of a 4x4 block of two planes with room for its prediction, a residual, the luma that
    // chroma is predicted from, inter prediction's costs by 8x8 block, chroma from luma's alphas by transform block, the candidates' costs, the best of each unit
    private const int WindowStride = 9, WindowInts = WindowStride * WindowStride, WindowOrigin = WindowStride + 1;
    private const int WindowAt = Av1IntraPred.ScratchInts, ResidualAt = WindowAt + 2 * WindowInts, LumaAt = ResidualAt + 16, InterAt = LumaAt + 16, AlphaAt = InterAt + 4;
    private const int CostsAt = AlphaAt + 16, BestAt = CostsAt + 2 * Units * Candidates;

    /// <summary>Scratch ints of a thread of <see cref="ChooseKernel"/>, and more than <see cref="ResidualKernel"/> needs.</summary>
    public const int ScratchInts = BestAt + 2 * Units * 2;

    // costs are in 1/512 bit
    private const int Never = 1 << 29, Bit = 512;

    /// <summary>A frame's reconstruction, the source: also beyond the picture, where its last column and row go on as the residual passes take them. A thread a sample.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ReconstructKernel(Index1D i, ArrayView<int> src, ArrayView<int> frame, Av1FrameSeqEncodeParams p)
    {
        int plane = i < p.ReconUOff ? 0 : i < p.ReconVOff ? 1 : 2, at = i - (plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff);
        int stride = p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane), y = at / stride;
        frame[i] = Av1PaletteKernels.Source(src, p, plane, at - y * stride, y);
    }

    /// <summary>
    /// A transform block's residual at <paramref name="at"/> of <paramref name="s"/> (raster) to its levels in place; returns about what they cost. The transform is
    /// exact: it gives four times a whole number, and the quantizer's step is 4.
    /// </summary>
    internal static int Transform(ArrayView<int> s, int at)
    {
        Vp9ForwardWht4x4Gpu.TransformInPlace(s, at);
        int last = -1;
        for (int k = 0; k < 16; k++)
        {
            int level = s[at + k] >> 2, diagonal = (k >> 2) + (k & 3);
            s[at + k] = level;
            if (level != 0 & diagonal > last) last = diagonal;
        }
        if (last < 0) return 60;
        int cost = 400 + last * 60;
        for (int k = 0; k < 16; k++)
        {
            int v = s[at + k] < 0 ? -s[at + k] : s[at + k];
            if (v == 0) cost += (k >> 2) + (k & 3) <= last ? 350 : 0;
            else
            {
                int log = 0;
                for (int t = v; t > 1; t >>= 1) log++;
                cost += 1000 + (log * Bit + ((v << 9) >> log) - Bit) * 5 / 4;
            }
        }
        return cost;
    }

    /// <summary>The source around a 4x4 block of a plane: the row above it, the column to its left, and the four pixels that follow on each.</summary>
    private static void Window(ArrayView<int> src, ArrayView<int> s, int window, Av1FrameSeqEncodeParams p, int plane, int x, int y)
    {
        for (int k = 0; k < 2 * WindowStride; k++)
        {
            int along = k >> 1, dx = (k & 1) == 0 ? along - 1 : -1, dy = (k & 1) == 0 ? -1 : along - 1;
            int from = x + dx < 0 ? 0 : x + dx, row = y + dy < 0 ? 0 : y + dy;   // (outside the picture: not read)
            s[window + (dy + 1) * WindowStride + dx + 1] = Av1PaletteKernels.Source(src, p, plane, from, row);
        }
    }

    /// <summary>
    /// The decoder's intra prediction of a 4x4 transform block into its <see cref="Window"/>, with the geometry of its block: <paramref name="bsize"/> at
    /// (<paramref name="miRow"/>, <paramref name="miCol"/>), of 4x4 blocks that share their chroma the last one; <paramref name="rowOff"/>, <paramref name="colOff"/>:
    /// where the transform block is in it, in its plane's 4x4 blocks.
    /// </summary>
    private static void Predict(ArrayView<int> s, int window, ArrayView<int> tab, int mode, int delta, int filter, bool edgeFilter, int edgeType, int plane, int bsize,
        int miRow, int miCol, int rowOff, int colOff, Av1FrameSeqEncodeParams tile, Av1FrameSeqEncodeParams p)
    {
        int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), bw4 = 1 << (bsize / 3);
        int w = bw4 >> ssx > 1 ? bw4 * 4 >> ssx : 4, h = bw4 >> ssy > 1 ? bw4 * 4 >> ssy : 4;
        Av1IntraPred.Predict(s, window + WindowOrigin, WindowStride, tab, s, 0, 0, mode, delta * 3, filter, plane, ssx, ssy, p.BitDepth, w, h, colOff, rowOff,
            (p.FrameMiCols - bw4 - miCol) * 32, (p.FrameMiRows - bw4 - miRow) * 32, (miRow & ~ssy) > tile.TileMiRowStart, (miCol & ~ssx) > tile.TileMiColStart,
            miRow, miCol, bsize, PartitionNone, Block64x64, tile.TileMiColEnd, tile.TileMiRowEnd, edgeFilter, edgeType);
    }

    /// <summary>The luma that a 4x4 chroma block at (<paramref name="x"/>, <paramref name="y"/>) is predicted from, in eighths, to <see cref="LumaAt"/>; returns its average.</summary>
    private static int LumaOf(ArrayView<int> src, ArrayView<int> s, Av1FrameSeqEncodeParams p, int x, int y)
    {
        int ssx = Av1InterEncodeKernels.SsX(p, 1), ssy = Av1InterEncodeKernels.SsY(p, 1), sum = 8;
        for (int k = 0; k < 16; k++)
        {
            int lx = x + (k & 3) << ssx, ly = y + (k >> 2) << ssy, v = 0;
            for (int n = 0; n < 1 << (ssx + ssy); n++) v += Av1PaletteKernels.Source(src, p, 0, lx + (n & 1), ly + (n >> 1));
            v <<= 3 - ssx - ssy;
            s[LumaAt + k] = v;
            sum += v;
        }
        return sum >> 4;
    }

    private static bool Directional(int mode) => mode >= VPred & mode <= D67Pred;

    /// <summary>
    /// The choice of the 16x16 position args.Start + <paramref name="i"/>: its cells in <paramref name="mi"/>, which have the inter blocks the motion search found and intra
    /// ones where it found none (<see cref="Av1InterEncodeKernels.ModeInfoKernel"/>), get the blocks that are coded. <paramref name="prediction"/>: those inter blocks';
    /// <paramref name="tab"/>: the decoder's tables, at args.PricesAt the prices of symbols. The neighbours' modes, which the others choose, count as DC, and the transform
    /// blocks of every block size are weighed as those of 8x8 blocks: only which pixels above right and below left they may read differs.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D i, ArrayView<int> src, ArrayView<int> prediction, ArrayView<int> tab, ArrayView<int> mi, ArrayView<int> scratch, Av1ResidualArgs args)
    {
        var p = args.P;
        int position = args.Start + i, cols16 = Av1InterEncodeKernels.Cols16(p), miRow = position / cols16 * 4, miCol = position % cols16 * 4;
        if (!((miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out _);
        var s = scratch.SubView((long)(int)i * ScratchInts, ScratchInts);
        int modes = args.Modes, ssx = Av1InterEncodeKernels.SsX(p, 1), ssy = Av1InterEncodeKernels.SsY(p, 1), sets = p.Monochrome != 0 ? 1 : 2;
        bool whole = (miRow + 2 < p.FrameMiRows) & (miCol + 2 < p.FrameMiCols), edgeFilter = (modes & Av1InterEncodeKernels.WithEdgeFilter) != 0;
        int own = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride;
        for (int k = AlphaAt - 4; k < CostsAt + sets * Units * Candidates; k++) s[k] = 0;

        // every candidate of every transform block: luma, then both chroma planes together
        for (int set = 0; set < sets; set++)
        {
            int shiftX = set == 0 ? 0 : ssx, shiftY = set == 0 ? 0 : ssy, across = 4 >> shiftX, planes = set + 1;
            for (int tx = 0; tx < 16 >> (shiftX + shiftY); tx++)
            {
                int row = miRow + (tx / across << shiftY), col = miCol + (tx % across << shiftX), quarter = ((row >> 1) & 1) * 2 + ((col >> 1) & 1);
                bool inside = (row < p.FrameMiRows) & (col < p.FrameMiCols);
                int x = col * 4 >> shiftX, y = row * 4 >> shiftY, first = CostsAt + set * Units * Candidates;
                bool inter = inside && mi[(row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.RefFrame] > 0;
                int average = 0;
                if (inside)
                {
                    for (int sub = 0; sub < planes; sub++) Window(src, s, WindowAt + sub * WindowInts, p, set + sub, x, y);
                    if (set == 1) average = LumaOf(src, s, p, x, y);
                }
                // the last candidate is the inter prediction
                for (int k = inside ? 0 : Candidates + 1; k <= Candidates; k++)
                {
                    bool predicted = k == Candidates, fromLuma = set == 1 & k == Modes;
                    int mode = k < Modes ? k / 7 : DcPred, delta = k < Modes ? k - k / 7 * 7 - 3 : 0, filter = set == 0 & k >= Modes ? k - Modes : -1;
                    bool run = predicted ? inter : k < Modes ? delta == 0 | Directional(mode)
                        : set == 0 ? (modes & Av1InterEncodeKernels.WithFilterIntra) != 0 : fromLuma & (modes & Av1InterEncodeKernels.WithCfl) != 0;
                    int cost = 0, alphas = 0;
                    for (int sub = 0; sub < (run ? planes : 0); sub++)
                    {
                        int window = WindowAt + sub * WindowInts, plane = set + sub, from = Av1InterEncodeKernels.PlaneAt(p, plane, row, col, out int stride);
                        if (!predicted)
                            Predict(s, window, tab, mode, delta, filter, edgeFilter, 0, plane, Av1InterEncodeKernels.Block8x8, row & ~1, col & ~1,
                                shiftY == 0 ? row & 1 : 0, shiftX == 0 ? col & 1 : 0, tile, p);
                        // chroma from luma: the alpha of the least squared error, and the ones next to it
                        int num = 0, den = 0, alpha = 0;
                        for (int t = 0; t < (fromLuma ? 16 : 0); t++)
                        {
                            int ac = (s[LumaAt + t] - average) >> (p.BitDepth - 8), pixel = s[window + WindowOrigin + (t >> 2) * WindowStride + (t & 3)];
                            num += ((Av1PaletteKernels.Source(src, p, plane, x + (t & 3), y + (t >> 2)) - pixel) >> (p.BitDepth - 8)) * ac;
                            den += ac * ac;
                        }
                        if (den != 0)
                        {
                            int abs = (64 * (num < 0 ? -num : num) + den / 2) / den;
                            abs = abs > 16 ? 16 : abs;
                            alpha = num < 0 ? -abs : abs;
                        }
                        int least = Never, chosen = 0;
                        for (int trial = 0; trial < (fromLuma ? 3 : 1); trial++)
                        {
                            int scale = alpha - 1 + trial;
                            scale = scale < -16 ? -16 : scale > 16 ? 16 : scale;
                            for (int t = 0; t < 16; t++)
                            {
                                int pixel = predicted ? prediction[from + (t >> 2) * stride + (t & 3)] : s[window + WindowOrigin + (t >> 2) * WindowStride + (t & 3)];
                                if (fromLuma) pixel = Av1IntraPred.CflPixel(pixel, s[LumaAt + t] - average, scale, p.BitDepth);
                                s[ResidualAt + t] = Av1PaletteKernels.Source(src, p, plane, x + (t & 3), y + (t >> 2)) - pixel;
                            }
                            int price = Transform(s, ResidualAt), size = scale < 0 ? -scale : scale;
                            if (fromLuma) price += (size > 9 ? 9 : size) * Bit;   // the alpha's index: 1 to 9 bits, about one more for each step
                            if (price < least) { least = price; chosen = scale; }
                        }
                        cost += least;
                        alphas |= (chosen & 255) << (sub * 8);
                    }
                    if (run & predicted) s[InterAt + quarter] += cost;
                    else if (run)
                    {
                        s[first + k] += cost;
                        s[first + (1 + quarter) * Candidates + k] += cost;
                        if (shiftY == 0) s[first + (FirstSmall + tx) * Candidates + k] = cost;   // (4:2:0's four are those of the 8x8 blocks)
                        if (fromLuma) s[AlphaAt + tx] = alphas;
                    }
                }
            }
        }

        // the best of each unit, luma's first, as chroma's mode has luma's as its context
        for (int set = 0; set < sets; set++)
            for (int u = 0; u < Units; u++)
            {
                bool small = u >= FirstSmall, shared = small & set == 1 & ssx != 0;   // shared: the chroma of four 4x4 blocks, or of two, which the last one has
                Unit(u, shared, ssy, miRow, miCol, out int row, out int col);
                int bsize = small ? Av1InterEncodeKernels.Block4x4 : u == 0 ? Av1InterEncodeKernels.Block16x16 : Av1InterEncodeKernels.Block8x8;
                bool run = (row < p.FrameMiRows) & (col < p.FrameMiCols) & (u > 0 | whole) & (!small | (modes & Av1InterEncodeKernels.WithIntra4x4) != 0) & (!shared | u < FirstSmall + (8 >> ssy));
                int best = Never, choice = 0, cell = (row * p.FrameMiCols + col) * Av1Mi.Stride;
                int from = CostsAt + (set * Units + (shared & ssy != 0 ? u - FirstSmall + 1 : u)) * Candidates;
                if (run & set == 1)
                {
                    int luma = s[BestAt + (shared ? FirstSmall + (row & 3) * 4 + (col & 3) : u) * 2 + 1];
                    mi[cell + Av1Mi.YMode] = luma < Modes ? luma / 7 : DcPred;
                    mi[cell + Av1Mi.PaletteSize] = luma == FromPalette ? Av1PaletteKernels.SizeOf(mi, Av1PaletteKernels.ChoiceAt(p, position, u), 0) : 0;
                }
                int palettes = (modes & Av1InterEncodeKernels.WithPalette) != 0 & !small ? Av1PaletteKernels.ChoiceAt(p, position, small ? 0 : u) : -1;
                bool narrow = small | (u > 0 & ssy != 0);   // a chroma block of 4x4: the only ones that lossless frames predict from luma
                for (int k = 0; k < (run ? Candidates + 1 : 0); k++)
                {
                    int mode = k < Modes ? k / 7 : DcPred, delta = k < Modes ? k - k / 7 * 7 - 3 : 0, filter = set == 0 & k >= Modes & k < Candidates ? k - Modes : -1;
                    bool fromLuma = set == 1 & k == Modes, palette = k == Candidates;
                    bool can = palette ? palettes >= 0 : k < Modes ? delta == 0 | (Directional(mode) & !small)
                        : set == 0 ? (modes & Av1InterEncodeKernels.WithFilterIntra) != 0 : fromLuma & narrow & (modes & Av1InterEncodeKernels.WithCfl) != 0;
                    if (palette & can) can = Av1PaletteKernels.SizeOf(mi, palettes, set) != 0;
                    int joint = 0;
                    if (fromLuma & can)
                    {
                        int cfl = Joint(s[AlphaAt + (small ? u - FirstSmall : u - 1)]);
                        can = cfl >= 0;   // both alphas 0 is DC_PRED, and has no joint sign
                        joint = cfl >> 8;
                    }
                    if (can)
                    {
                        long cost = palette ? Av1PaletteKernels.CostOf(mi, palettes, set, p.BitDepth) : s[from + k];
                        cost += Av1InterEncodeKernels.ModePrice(tab, args.PricesAt, mi, cell, -1, -1, set, bsize, narrow ? modes : modes | Av1InterEncodeKernels.NoCfl,
                            fromLuma ? UvCflPred : mode, delta, filter, joint, palette ? 1 : 0);
                        if (cost < best) { best = (int)cost; choice = k; }
                    }
                }
                s[BestAt + (set * Units + u) * 2] = best;
                s[BestAt + (set * Units + u) * 2 + 1] = choice;
            }

        // one block or four, each of them inter, intra or, as intra, four again
        int header = (modes & Av1InterEncodeKernels.KeyFrame) != 0 ? 0 : 6 * Bit;   // of an inter block: about what its mode and vector take
        int mv = mi[own + Av1Mi.Mv0], reference = mi[own + Av1Mi.RefFrame];
        bool one = mi[own + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.Block16x16;
        long four = 2 * Bit;
        int kinds = 0;   // of each 8x8 block: 0 inter, 1 intra, 2 four 4x4 blocks
        for (int q = 0; q < 4; q++)
        {
            int row = miRow + (q >> 1) * 2, col = miCol + (q & 1) * 2;
            if ((row < p.FrameMiRows) & (col < p.FrameMiCols))
            {
                long inter = mi[(row * p.FrameMiCols + col) * Av1Mi.Stride + Av1Mi.RefFrame] > 0 ? s[InterAt + q] + header : Never;
                long intra = Best(s, 0, 1 + q) + (sets == 2 ? Best(s, 1, 1 + q) : 0), small = 2 * Bit;
                for (int k = 0; k < 4; k++)
                {
                    int u = FirstSmall + ((q >> 1) * 2 + (k >> 1)) * 4 + (q & 1) * 2 + (k & 1);
                    small += Best(s, 0, u) + (sets == 2 & (ssx == 0 | (k & 1) != 0) & (ssy == 0 | k == 3) ? Best(s, 1, FirstSmall + SmallChroma(u - FirstSmall, ssx, ssy)) : 0);
                }
                int kind = inter <= intra & inter <= small ? 0 : intra <= small ? 1 : 2;
                kinds |= kind << (q * 2);
                four += Bit + (kind == 0 ? inter : kind == 1 ? intra : small);
            }
        }
        long oneInter = one & reference > 0 ? s[InterAt] + s[InterAt + 1] + s[InterAt + 2] + s[InterAt + 3] + (long)header : Never;
        long oneIntra = whole ? Best(s, 0, 0) + (sets == 2 ? Best(s, 1, 0) : 0) : Never;
        bool large = whole & (oneInter < oneIntra ? oneInter : oneIntra) <= four;
        for (int k = 0; k < 16; k++)
        {
            int row = miRow + (k >> 2), col = miCol + (k & 3), q = (k >> 3) * 2 + ((k >> 1) & 1), kind = large ? oneInter <= oneIntra ? 0 : 1 : (kinds >> (q * 2)) & 3;
            if ((row < p.FrameMiRows) & (col < p.FrameMiCols))
            {
                int m = (row * p.FrameMiCols + col) * Av1Mi.Stride, unit = large ? 0 : kind == 2 ? FirstSmall + k : 1 + q;
                int bsize = large ? Av1InterEncodeKernels.Block16x16 : kind == 2 ? Av1InterEncodeKernels.Block4x4 : Av1InterEncodeKernels.Block8x8, mask = large ? ~3 : kind == 2 ? ~0 : ~1;
                mi[m + Av1Mi.BSize] = bsize + 1;
                mi[m + Av1Mi.Origin] = ((row & mask) << 16) | (col & mask);
                mi[m + Av1Mi.TxSize] = 0;
                mi[m + Av1Mi.InterTxSize] = 0;
                if (kind == 0)
                {
                    mv = mi[m + Av1Mi.Mv0];
                    mi[m + Av1Mi.YMode] = mi[m + Av1Mi.RefFrame1] > 0 ? (mv | mi[m + Av1Mi.Mv1]) == 0 ? Av1InterEncodeKernels.GlobalGlobalMvMode : Av1InterEncodeKernels.NewNewMvMode
                        : mv == 0 ? Av1InterEncodeKernels.GlobalMvMode : Av1InterEncodeKernels.NewMvMode;
                    mi[m + Av1Mi.PaletteSize] = 0;
                }
                else
                {
                    int smallChroma = SmallChroma(k, ssx, ssy);
                    int luma = s[BestAt + unit * 2 + 1], chroma = sets == 1 ? 3 : s[BestAt + (Units + (kind == 2 ? FirstSmall + smallChroma : unit)) * 2 + 1];
                    int choice = kind == 2 ? 0 : Av1PaletteKernels.ChoiceAt(p, position, unit);
                    int sizes = (luma == FromPalette ? Av1PaletteKernels.SizeOf(mi, choice, 0) : 0) | (chroma == FromPalette ? Av1PaletteKernels.SizeOf(mi, choice, 1) : 0) << 8;
                    int cfl = chroma == Modes ? Joint(s[AlphaAt + smallChroma]) : 0;
                    mi[m + Av1Mi.RefFrame] = 0;
                    mi[m + Av1Mi.RefFrame1] = NoneFrame;
                    mi[m + Av1Mi.Mv0] = 0;
                    mi[m + Av1Mi.Mv1] = 0;
                    mi[m + Av1Mi.InterpFilter] = 0;
                    mi[m + Av1Mi.YMode] = luma < Modes ? luma / 7 : DcPred;
                    mi[m + Av1Mi.UvMode] = chroma < Modes ? chroma / 7 : chroma == Modes ? UvCflPred : DcPred;
                    mi[m + Av1Mi.AngleDelta] = (luma < Modes ? luma % 7 : 3) | (chroma < Modes ? chroma % 7 : 3) << 4;
                    mi[m + Av1Mi.FilterIntra] = luma >= Modes & luma < Candidates ? 1 | (luma - Modes) << 1 : 0;
                    mi[m + Av1Mi.Cfl] = cfl;
                    mi[m + Av1Mi.PaletteSize] = sizes;
                }
            }
        }
    }

    /// <summary>The 4x4 chroma block, of the position's in raster order, that has the chroma of the 4x4 luma block <paramref name="k"/>.</summary>
    private static int SmallChroma(int k, int ssx, int ssy) => ((k >> 2) >> ssy) * (4 >> ssx) + ((k & 3) >> ssx);

    /// <summary>The cell a unit's modes are kept in: its first, or, with <paramref name="shared"/>, the last of the 4x4 blocks whose chroma it is.</summary>
    private static void Unit(int u, bool shared, int ssy, int miRow, int miCol, out int row, out int col)
    {
        int k = u < FirstSmall ? u - 1 : u - FirstSmall;
        row = miRow + (u == 0 ? 0 : shared ? ((k >> 1) << ssy) + ssy : u < FirstSmall ? (k >> 1) * 2 : k >> 2);
        col = miCol + (u == 0 ? 0 : shared ? (k & 1) * 2 + 1 : u < FirstSmall ? (k & 1) * 2 : k & 3);
    }

    private static long Best(ArrayView<int> s, int set, int unit) => s[BestAt + (set * Units + unit) * 2];

    /// <summary>Both alphas (U's in the low eight bits, V's in the next) as the decoder keeps them: idx U &lt;&lt; 4 | idx V, the joint sign &lt;&lt; 8. -1: both are 0.</summary>
    private static int Joint(int alphas)
    {
        int u = alphas << 24 >> 24, v = alphas << 16 >> 24;
        int signU = u == 0 ? 0 : u < 0 ? 1 : 2, signV = v == 0 ? 0 : v < 0 ? 1 : 2;
        int idxU = u == 0 ? 0 : (u < 0 ? -u : u) - 1, idxV = v == 0 ? 0 : (v < 0 ? -v : v) - 1;
        return signU + signV == 0 ? -1 : idxU << 4 | idxV | (signU * 3 + signV - 1) << 8;
    }

    /// <summary>
    /// The levels of the position args.Start + <paramref name="i"/>, every block as its cells in <paramref name="mi"/> say, and the blocks' skip flags:
    /// a plane's 4x4 blocks in raster order from its place in the slot (Av1InterEncodeKernels.PlaneCoefs of a 16x16 block), with a context for each.
    /// <paramref name="prediction"/>: the inter blocks'.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ResidualKernel(Index1D i, ArrayView<int> src, ArrayView<int> prediction, ArrayView<int> tab, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> scratch,
        Av1ResidualArgs args)
    {
        var p = args.P;
        int position = args.Start + i, cols16 = Av1InterEncodeKernels.Cols16(p), miRow = position / cols16 * 4, miCol = position % cols16 * 4;
        if (!((miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        Av1InterEncodeKernels.SlotOf(p, miRow, miCol, args.CoefStride, out var tile, out int slotBase);
        var s = scratch.SubView((long)(int)i * ScratchInts, ScratchInts);
        bool edgeFilter = (args.Modes & Av1InterEncodeKernels.WithEdgeFilter) != 0;
        int coded = 0;   // a bit for each cell whose block has a level
        for (int plane = 0; plane < Av1InterEncodeKernels.Planes(p); plane++)
        {
            int ssx = Av1InterEncodeKernels.SsX(p, plane), ssy = Av1InterEncodeKernels.SsY(p, plane), across = 4 >> ssx;
            for (int tx = 0; tx < 16 >> (ssx + ssy); tx++)
            {
                int ty = tx / across, txCol = tx - ty * across, row = miRow + (ty << ssy), col = miCol + (txCol << ssx);
                if ((row < p.FrameMiRows) & (col < p.FrameMiCols))
                {
                    int cell = (row * p.FrameMiCols + col) * Av1Mi.Stride, bsize = mi[cell + Av1Mi.BSize] - 1, x = col * 4 >> ssx, y = row * 4 >> ssy;
                    bool small = bsize == Av1InterEncodeKernels.Block4x4, inter = mi[cell + Av1Mi.RefFrame] > 0;
                    // the block's place: with subsampled chroma that of the last of the 4x4 blocks that share it
                    int blockRow = small ? row | ssy : mi[cell + Av1Mi.Origin] >> 16, blockCol = small ? col | ssx : mi[cell + Av1Mi.Origin] & 0xFFFF;
                    int rowOff = small ? 0 : (row - blockRow) >> ssy, colOff = small ? 0 : (col - blockCol) >> ssx;
                    int palette = small ? 0 : (mi[cell + Av1Mi.PaletteSize] >> (plane == 0 ? 0 : 8)) & 255;
                    int angles = mi[cell + Av1Mi.AngleDelta], filtered = mi[cell + Av1Mi.FilterIntra];
                    int mode = plane == 0 ? mi[cell + Av1Mi.YMode] : mi[cell + Av1Mi.UvMode], average = 0, alpha = 0;
                    bool fromLuma = !inter & plane > 0 & mode == UvCflPred;
                    int from = Av1InterEncodeKernels.PlaneAt(p, plane, row, col, out int stride), choice = palette != 0 ? Av1PaletteKernels.ChoiceOf(mi, p, cell) : 0;
                    if (!inter & palette == 0)
                    {
                        Window(src, s, WindowAt, p, plane, x, y);
                        int edgeType = edgeFilter ? Av1InterEncodeKernels.EdgeType(mi, blockRow & ~ssy, blockCol & ~ssx, plane, tile, p.FrameMiCols) : 0;
                        Predict(s, WindowAt, tab, fromLuma ? DcPred : mode, (plane == 0 ? angles & 15 : angles >> 4) - 3, plane == 0 & (filtered & 1) != 0 ? filtered >> 1 : -1,
                            edgeFilter, edgeType, plane, bsize, blockRow, blockCol, rowOff, colOff, tile, p);
                    }
                    if (fromLuma)
                    {
                        average = LumaOf(src, s, p, x, y);
                        alpha = Av1IntraPred.CflAlpha(mi[cell + Av1Mi.Cfl], plane);
                    }
                    int w = Av1InterEncodeKernels.PlaneWidth(p, bsize == Av1InterEncodeKernels.Block16x16, plane);
                    for (int t = 0; t < 16; t++)
                    {
                        int dx = t & 3, dy = t >> 2, pixel = 0;
                        if (inter) pixel = prediction[from + dy * stride + dx];
                        else if (palette != 0) pixel = Av1PaletteKernels.PixelOf(mi, choice, plane, w, bsize, colOff * 4 + dx, rowOff * 4 + dy);
                        else pixel = s[WindowAt + WindowOrigin + dy * WindowStride + dx];
                        if (fromLuma) pixel = Av1IntraPred.CflPixel(pixel, s[LumaAt + t] - average, alpha, p.BitDepth);
                        s[ResidualAt + t] = Av1PaletteKernels.Source(src, p, plane, x + dx, y + dy) - pixel;
                    }
                    Transform(s, ResidualAt);
                    int to = Av1InterEncodeKernels.PlaneCoefs(p, slotBase, true, 0, plane) + tx * 16, any = 0;
                    for (int t = 0; t < 16; t++)
                    {
                        int level = s[ResidualAt + t];
                        coefs[to + t] = level;
                        any |= level;
                    }
                    coefs[Av1FrameSequentialEncodeKernel.ContextAt(p, slotBase, plane, row, col)] = Av1CoefEncoderGpu.ContextOf(s, ResidualAt, 16);
                    if (any != 0) coded |= 1 << (((row | (small ? ssy : 0)) & 3) * 4 + ((col | (small ? ssx : 0)) & 3));
                }
            }
        }
        for (int k = 0; k < 16; k++)
        {
            int row = miRow + (k >> 2), col = miCol + (k & 3);
            if ((row < p.FrameMiRows) & (col < p.FrameMiCols))
            {
                int m = (row * p.FrameMiCols + col) * Av1Mi.Stride, bsize = mi[m + Av1Mi.BSize] - 1;
                // the cells of its block
                int cells = bsize == Av1InterEncodeKernels.Block16x16 ? 0xFFFF : bsize == Av1InterEncodeKernels.Block8x8 ? 0x33 << ((k & 8) + (k & 2)) : 1 << k;
                mi[m + Av1Mi.Skip] = (coded & cells) != 0 ? 0 : 1;
            }
        }
    }
}

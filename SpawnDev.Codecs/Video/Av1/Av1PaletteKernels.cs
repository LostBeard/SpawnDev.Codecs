// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Palette blocks of the AV1 inter frame encoder's intra blocks (key frames too): two to eight colours, and for every pixel which of them it has. Made for
// screen content, whose few colours and hard edges no intra direction predicts.
//
// A palette predicts from nothing around the block, so ChooseKernel works out the best one of every block, luma's and chroma's (pairs of U and V), before
// the intra waves: colours by k-means over the block's distinct ones (exactly those where there are at most eight), for every number of colours, each with
// its real price (colours, colour map with its contexts, residual). What it chose is kept behind the mode info cells, for the 16x16 block and for the four
// 8x8 blocks of a position. The intra pass (Av1InterEncodeKernels.IntraPlane) then only compares that cost with its modes' and paints the block.
//
// The syntax is libaom's write_palette_mode_info and pack_map_tokens, the inverse of the decoder's (Decoder/Av1ParseKernels.Palette.cs), whose colour cache
// and colour contexts it shares. Colours a neighbour's palette has cost a bit each; the choice does not count on that.

using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

internal static class Av1PaletteKernels
{
    /// <summary>The blocks of a 16x16 position: itself, then its four 8x8 blocks.</summary>
    public const int Blocks = 5;

    // A block's choice: how many colours luma and chroma have (0: no palette; chroma << 8), what each costs (Av1InterEncodeKernels.RdCost's units), the
    // colours (8 of Y, U and V, ascending in Y and U), then luma's and chroma's colour of every pixel, eight an int
    private const int SizesAt = 0, CostAt = 1, ColorsAt = 3, MapAt = ColorsAt + 24;
    private const int Ints16 = MapAt + (256 + 256) / 8, Ints8 = MapAt + (64 + 64) / 8;   // (full chroma's)

    /// <summary>Ints of a position's choices, behind the mode info cells.</summary>
    public const int PositionInts = Ints16 + 4 * Ints8;

    // ChooseKernel's scratch of a thread: the transform's, the distinct colours (value, V, how many pixels), the palette's two rows of eight, the k-means
    // sums, the colour map, and the colour order of its contexts
    private const int MostDistinct = 64, MostColors = 8, Rounds = 8;
    private const int DistinctAt = Av1FrameSequentialEncodeKernel.XfIntLength, CentersAt = DistinctAt + MostDistinct * 3, SumsAt = CentersAt + 16;
    private const int PixelsAt = SumsAt + MostColors * 3, OrderAt = PixelsAt + 256;

    /// <summary>Scratch ints of a <see cref="ChooseKernel"/> thread.</summary>
    public const int ScratchInts = OrderAt + 16;

    // the symbol pass's scratch of a thread: a colour map, the colour order, the colours of the neighbours' palettes
    private const int LocMap = 0, LocOrder = 256, LocCache = LocOrder + 16;

    /// <summary>Scratch ints of a symbol thread.</summary>
    public const int LocInts = LocCache + 16;

    /// <summary>Where the choice for a position's block <paramref name="k"/> is in the mode info buffer (0: the 16x16 block, 1 to 4 the 8x8 ones).</summary>
    internal static int ChoiceAt(Av1FrameSeqEncodeParams p, int position, int k)
        => p.FrameMiRows * p.FrameMiCols * Av1Mi.Stride + position * PositionInts + (k == 0 ? 0 : Ints16 + (k - 1) * Ints8);

    /// <summary>Where the choice for the block that covers a mode info cell is (<paramref name="cell"/>: its index times the stride).</summary>
    public static int ChoiceOf(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int cell) => ChoiceOf(p, mi[cell + Av1Mi.Origin], mi[cell + Av1Mi.BSize] - 1);

    private static int ChoiceOf(Av1FrameSeqEncodeParams p, int origin, int bsize)
    {
        int row = origin >> 16, col = origin & 0xFFFF;
        return ChoiceAt(p, (row >> 2) * Av1InterEncodeKernels.Cols16(p) + (col >> 2), bsize == Av1InterEncodeKernels.Block16x16 ? 0 : 1 + ((row >> 1) & 1) * 2 + ((col >> 1) & 1));
    }

    /// <summary>The luma palette of the block that covers a cell, from the mode info buffer on the host (diagnostics); empty: none.</summary>
    public static int[] LumaColors(int[] mi, Av1FrameSeqEncodeParams p, int cell)
    {
        int n = mi[cell + Av1Mi.PaletteSize] & 255;
        return n == 0 ? Array.Empty<int>() : mi.AsSpan(ChoiceOf(p, mi[cell + Av1Mi.Origin], mi[cell + Av1Mi.BSize] - 1) + ColorsAt, n).ToArray();
    }

    /// <summary>The colours the choice at <paramref name="choice"/> has for luma (<paramref name="plane"/> 0) or chroma (1); 0: no palette.</summary>
    public static int SizeOf(ArrayView<int> mi, int choice, int plane) => (mi[choice + SizesAt] >> (plane * 8)) & 255;

    /// <summary>What that palette costs, without the flag that says there is one.</summary>
    public static long CostOf(ArrayView<int> mi, int choice, int plane, int bitDepth) => (long)mi[choice + CostAt + plane] << CostShift(bitDepth);

    /// <summary>Costs grow with the square of the samples: those of more than 8 bits are kept without the bits that adds.</summary>
    private static int CostShift(int bitDepth) => 2 * (bitDepth - 8);

    /// <summary>A plane's colour map in a choice: chroma's is behind luma's, eight pixels an int.</summary>
    private static int MapOf(int plane, int bsize) => MapAt + (plane == 0 ? 0 : bsize == Av1InterEncodeKernels.Block16x16 ? 256 / 8 : 64 / 8);

    /// <summary>A block's prediction from its palette: <paramref name="w"/> x <paramref name="h"/> pixels of plane 0 to 2 at <paramref name="at"/>.</summary>
    public static void Paint(ArrayView<int> mi, int choice, int plane, int w, int h, int bsize, ArrayView<int> frame, int at, int stride)
    {
        int colors = choice + ColorsAt + plane * 8, map = choice + MapOf(plane, bsize);
        for (int k = 0; k < w * h; k++)
            frame[at + k / w * stride + k % w] = mi[colors + ((mi[map + (k >> 3)] >> ((k & 7) * 4)) & 15)];
    }

    /// <summary>One pixel of what <see cref="Paint"/> paints.</summary>
    public static int PixelOf(ArrayView<int> mi, int choice, int plane, int w, int bsize, int x, int y)
    {
        int k = y * w + x;
        return mi[choice + ColorsAt + plane * 8 + ((mi[choice + MapOf(plane, bsize) + (k >> 3)] >> ((k & 7) * 4)) & 15)];
    }

    /// <summary>
    /// The best palettes of one block (thread + args.Start: position * <see cref="Blocks"/> + block), or none: for blocks that are not intra (in a lossless frame they may become it) or cannot
    /// occur, and for more than 64 distinct colours or only one. <paramref name="prices"/>: Av1SymbolPrice's; <paramref name="scratch"/>, <paramref name="shorts"/>:
    /// <see cref="ScratchInts"/> and Av1FrameSequentialEncodeKernel.XfShortLength a thread.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D i, ArrayView<int> src, ArrayView<int> mi, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> scratch,
        ArrayView<short> shorts, Av1ResidualArgs args)
    {
        var p = args.P;
        int t = args.Start + i, position = t / Blocks, k = t - position * Blocks, cols16 = Av1InterEncodeKernels.Cols16(p);
        int miRow = position / cols16 * 4, miCol = position % cols16 * 4;
        int choice = ChoiceAt(p, position, k);
        mi[choice + SizesAt] = 0;
        bool whole = k == 0;
        bool can = (miRow < p.FrameMiRows) & (miCol < p.FrameMiCols);
        if (can)
        {
            // a position is one block, or four, or tried as both (IntraResidualKernel)
            bool isWhole = Av1InterEncodeKernels.IsWhole(mi, p, miRow, miCol);
            can = whole ? isWhole : !isWhole | args.SplitBits > 0;
        }
        if (!whole) { miRow += ((k - 1) >> 1) * 2; miCol += ((k - 1) & 1) * 2; }
        can = can & (miRow < p.FrameMiRows) & (miCol < p.FrameMiCols);
        if (can & p.BaseQIndex != 0) can = mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.RefFrame] == 0;
        if (!can) return;
        args = Av1QuantizerSteps.OfBlock(args, tab, mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.QIndex], true);
        var io = scratch.SubView((long)(int)i * ScratchInts, ScratchInts);
        var residual = shorts.SubView((long)(int)i * Av1FrameSequentialEncodeKernel.XfShortLength, Av1FrameSequentialEncodeKernel.XfShortLength);
        for (int plane = 0; plane < (p.Monochrome != 0 ? 1 : 2); plane++) ChoosePlane(src, mi, tab, prices, io, residual, args, choice, miRow, miCol, plane, whole);
    }

    /// <summary>A source pixel of plane 0 to 2; past the picture its last column or row, as the residual passes take it.</summary>
    internal static int Source(ArrayView<int> src, Av1FrameSeqEncodeParams p, int plane, int x, int y)
    {
        int w = plane == 0 ? p.Width : p.ChromaWidth, h = plane == 0 ? p.Height : p.ChromaHeight;
        int at = plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff;
        return src[at + (y < h ? y : h - 1) * w + (x < w ? x : w - 1)];
    }

    /// <summary>The palette's colour next to (<paramref name="a"/>, <paramref name="b"/>); of two as near the first.</summary>
    private static int Nearest(ArrayView<int> io, int n, int a, int b)
    {
        int best = 0, least = int.MaxValue;
        for (int c = 0; c < n; c++)
        {
            int da = a - io[CentersAt + c], db = b - io[CentersAt + 8 + c], d = da * da + db * db;
            if (d < least) { least = d; best = c; }
        }
        return best;
    }

    private static void ChoosePlane(ArrayView<int> src, ArrayView<int> mi, ArrayView<int> tab, ArrayView<int> prices, ArrayView<int> io, ArrayView<short> residual,
        Av1ResidualArgs args, int choice, int miRow, int miCol, int plane, bool whole)
    {
        var p = args.P;
        int w = Av1InterEncodeKernels.PlaneWidth(p, whole, plane), h = Av1InterEncodeKernels.PlaneHeight(p, whole, plane), pixels = w * h;
        int x = miCol * 4 >> Av1InterEncodeKernels.SsX(p, plane), y = miRow * 4 >> Av1InterEncodeKernels.SsY(p, plane);
        // the distinct colours, ascending
        int distinct = 0;
        for (int k = 0; k < pixels & distinct <= MostDistinct; k++)
        {
            int a = Source(src, p, plane, x + k % w, y + k / w), b = plane == 0 ? 0 : Source(src, p, 2, x + k % w, y + k / w);
            int key = a << 16 | b, at = 0;
            while (at < distinct && (io[DistinctAt + at * 3] << 16 | io[DistinctAt + at * 3 + 1]) < key) at++;
            bool known = at < distinct && (io[DistinctAt + at * 3] << 16 | io[DistinctAt + at * 3 + 1]) == key;
            if (known) io[DistinctAt + at * 3 + 2]++;
            else
            {
                if (distinct < MostDistinct)
                {
                    for (int e = distinct * 3 - 1; e >= at * 3; e--) io[DistinctAt + e + 3] = io[DistinctAt + e];
                    io[DistinctAt + at * 3] = a;
                    io[DistinctAt + at * 3 + 1] = b;
                    io[DistinctAt + at * 3 + 2] = 1;
                }
                distinct++;   // one more than there is room for: too many
            }
        }
        if (distinct < 2 | distinct > MostDistinct) return;

        int most = distinct < MostColors ? distinct : MostColors, planes = plane + 1, sizeCtx = whole ? 2 : 0;
        long best = int.MaxValue;   // costs are kept in ints (CostShift): a dearer palette is none
        for (int n = 2; n <= most; n++)
        {
            for (int c = 0; c < n; c++)
            {
                int from = DistinctAt + (2 * c + 1) * distinct / (2 * n) * 3;
                io[CentersAt + c] = io[from];
                io[CentersAt + 8 + c] = io[from + 1];
            }
            bool moved = true;
            for (int round = 0; round < Rounds & moved; round++)
            {
                for (int s = 0; s < n * 3; s++) io[SumsAt + s] = 0;
                for (int e = 0; e < distinct; e++)
                {
                    int a = io[DistinctAt + e * 3], b = io[DistinctAt + e * 3 + 1], count = io[DistinctAt + e * 3 + 2], sum = SumsAt + Nearest(io, n, a, b) * 3;
                    io[sum] += a * count;
                    io[sum + 1] += b * count;
                    io[sum + 2] += count;
                }
                moved = false;
                for (int c = 0; c < n; c++)
                {
                    int count = io[SumsAt + c * 3 + 2];
                    if (count > 0)
                    {
                        int a = (io[SumsAt + c * 3] + count / 2) / count, b = (io[SumsAt + c * 3 + 1] + count / 2) / count;
                        moved = moved | a != io[CentersAt + c] | b != io[CentersAt + 8 + c];
                        io[CentersAt + c] = a;
                        io[CentersAt + 8 + c] = b;
                    }
                }
            }
            // ascending in Y or U, as they are coded; two of the same are a smaller palette, which had its turn
            for (int c = 1; c < n; c++)
                for (int e = c; e > 0 && (io[CentersAt + e] << 16 | io[CentersAt + 8 + e]) < (io[CentersAt + e - 1] << 16 | io[CentersAt + 7 + e]); e--)
                    for (int row = 0; row < 16; row += 8)
                    {
                        int v = io[CentersAt + row + e];
                        io[CentersAt + row + e] = io[CentersAt + row + e - 1];
                        io[CentersAt + row + e - 1] = v;
                    }
            bool twice = false;
            for (int c = 1; c < n; c++) twice = twice | (io[CentersAt + c] == io[CentersAt + c - 1] & io[CentersAt + 8 + c] == io[CentersAt + 7 + c]);
            if (!twice)
            {
                for (int k = 0; k < pixels; k++)
                    io[PixelsAt + k] = Nearest(io, n, Source(src, p, plane, x + k % w, y + k / w), plane == 0 ? 0 : Source(src, p, 2, x + k % w, y + k / w));
                int price = Av1SymbolPrice.Of(prices, SizeEntry(n, plane, sizeCtx));
                Colors<Av1SymbolPrice>(prices, 0, ref price, io, CentersAt, n, plane, io, 0, 0, p.BitDepth);
                Map<Av1SymbolPrice>(prices, 0, ref price, io, PixelsAt, io.SubView(OrderAt, 16), tab, n, plane, w, h);
                // of a lossless frame: 512 a bit, with what the levels take (Av1LosslessKernels)
                bool lossless = p.BaseQIndex == 0;
                var q = Av1InterEncodeKernels.OfPlane(args, plane);   // (V's too: the other chroma modes, which it competes with, are chosen by U's quantizer)
                long cost = lossless ? price : (long)q.Lambda * price >> 9;
                for (int block = 0; block < (lossless ? planes * (pixels >> 4) : 0); block++)
                {
                    int sub = block / (pixels >> 4), tx = block - sub * (pixels >> 4), left = tx % (w >> 2) * 4, top = tx / (w >> 2) * 4;
                    for (int k = 0; k < 16; k++)
                        io[k] = Source(src, p, plane + sub, x + left + (k & 3), y + top + (k >> 2)) - io[CentersAt + sub * 8 + io[PixelsAt + (top + (k >> 2)) * w + left + (k & 3)]];
                    cost += Av1LosslessKernels.Transform(io, 0);
                }
                for (int sub = 0; sub < (lossless ? 0 : planes); sub++)
                {
                    for (int k = 0; k < pixels; k++)
                        residual[k] = (short)(Source(src, p, plane + sub, x + k % w, y + k / w) - io[CentersAt + sub * 8 + io[PixelsAt + k]]);
                    Av1ForwardTypedGpu.Forward2d(residual, io, 0, pixels, 2 * pixels, w, h, 0, 0);
                    Av1InterEncodeKernels.ThroughMatrix(io, tab, Av1InterEncodeKernels.MatrixOf(p, tab, plane + sub, w, h, 0), w, h);
                    cost += (args.Modes & Av1InterEncodeKernels.WithTrim) != 0 ? Av1InterEncodeKernels.Trim(io, w, h, q.QDc, q.QAc, q.Lambda, args.DeadZone, 0, plane != 0, out _)
                        : Av1InterEncodeKernels.RdCost(io, w, h, q.QDc, q.QAc, q.Lambda, args.DeadZone, true, 0, plane != 0);
                }
                cost >>= CostShift(p.BitDepth);
                if (cost < best)
                {
                    best = cost;
                    mi[choice + SizesAt] = (mi[choice + SizesAt] & (plane == 0 ? ~255 : 255)) | n << (plane * 8);
                    mi[choice + CostAt + plane] = (int)cost;
                    for (int c = 0; c < planes * 8; c++) mi[choice + ColorsAt + plane * 8 + c] = io[CentersAt + c];
                    int map = choice + MapOf(plane, whole ? Av1InterEncodeKernels.Block16x16 : Av1InterEncodeKernels.Block8x8);
                    for (int at = 0; at < pixels >> 3; at++)
                    {
                        int packed = 0;
                        for (int e = 0; e < 8; e++) packed |= io[PixelsAt + at * 8 + e] << (e * 4);
                        mi[map + at] = packed;
                    }
                }
            }
        }
    }

    /// <summary>
    /// has_palette_y (<paramref name="value"/> 0 or 1), in the context of the neighbours (their cells in the tile, or -1) that have one, or has_palette_uv, in that
    /// of the block's own luma (<paramref name="sizes"/>: its PaletteSize).
    /// </summary>
    public static int FlagEntry(ArrayView<int> mi, int above, int left, int plane, int sizes, int bsize, int value)
    {
        int neighbours = (above >= 0 && (mi[above + Av1Mi.PaletteSize] & 255) != 0 ? 1 : 0) + (left >= 0 && (mi[left + Av1Mi.PaletteSize] & 255) != 0 ? 1 : 0);
        int above8 = bsize - Av1InterEncodeKernels.Block8x8, strip = bsize - Av1InterEncodeKernels.Block4x16;
        int size = strip >= 0 ? strip & ~1 : above8 / 3 * 2 + (above8 % 3 != 0 ? 1 : 0);   // how often the block is twice an 8x8: 8x16 1, 16x16 2, 32x32 4; 16x4 0
        int cdf = plane == 0 ? Av1ContextLayout.PaletteYModeCdf + (size * 3 + neighbours) * 3
            : Av1ContextLayout.PaletteUvModeCdf + ((sizes & 255) != 0 ? 3 : 0);
        return Av1SymbolStreamGpu.NamedEntry(value, cdf, 2);
    }

    /// <summary>palette_size_y_minus_2 / palette_size_uv_minus_2.</summary>
    private static int SizeEntry(int n, int plane, int sizeCtx)
        => Av1SymbolStreamGpu.NamedEntry(n - 2, (plane == 0 ? Av1ContextLayout.PaletteYSizeCdf : Av1ContextLayout.PaletteUvSizeCdf) + sizeCtx * 8, 7);

    /// <summary>
    /// palette_mode_info of an intra block: for DC_PRED luma and UV_DC_PRED chroma whether it has a palette, its size and its colours. The colour maps
    /// (<see cref="SymbolizeMaps"/>) come after the filter intra mode. <paramref name="above"/>, <paramref name="left"/>: the neighbours' cells in the tile, or -1.
    /// <paramref name="chroma"/>: the block has any (Av1InterEncodeKernels.HasChroma): one of 16x4 or 4x16 may be the first of two that share it.
    /// </summary>
    public static void SymbolizeModes(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> mi, ArrayView<int> loc, int own, int above, int left, int miRow, int bsize, bool chroma,
        Av1FrameSeqEncodeParams p)
    {
        int sizes = mi[own + Av1Mi.PaletteSize], choice = ChoiceOf(mi, p, own), sizeCtx = bsize == Av1InterEncodeKernels.Block16x16 ? 2 : 0;
        int first = mi[own + Av1Mi.YMode] == 0 ? 0 : 1, end = chroma & mi[own + Av1Mi.UvMode] == 0 ? 2 : 1;
        for (int plane = first; plane < end; plane++)
        {
            int size = (sizes >> (plane * 8)) & 255;
            default(Av1EverySymbol).Put(sym, slotBase, ref n, 0, FlagEntry(mi, above, left, plane, sizes, bsize, size != 0 ? 1 : 0));
            if (size != 0)
            {
                default(Av1EverySymbol).Put(sym, slotBase, ref n, 0, SizeEntry(size, plane, sizeCtx));
                // the colour cache: the neighbours' colours, the one above not from another row of superblocks (av1_get_palette_cache)
                int aboveN = above >= 0 & (miRow & 15) != 0 ? (mi[above + Av1Mi.PaletteSize] >> (plane * 8)) & 255 : 0;
                int leftN = left >= 0 ? (mi[left + Av1Mi.PaletteSize] >> (plane * 8)) & 255 : 0;
                int aboveAt = aboveN > 0 ? ChoiceOf(mi, p, above) + ColorsAt + plane * 8 : 0, leftAt = leftN > 0 ? ChoiceOf(mi, p, left) + ColorsAt + plane * 8 : 0;
                int cached = Av1ParseKernels.MergePalettes(mi, aboveAt, aboveN, leftAt, leftN, loc, LocCache);
                Colors<Av1EverySymbol>(sym, slotBase, ref n, mi, choice + ColorsAt + plane * 8, size, plane, loc, LocCache, cached, p.BitDepth);
            }
        }
    }

    /// <summary>palette_tokens: the colour maps of a block with palettes. <paramref name="tab"/>: the decoder's tables.</summary>
    public static void SymbolizeMaps(ArrayView<int> sym, long slotBase, ref int n, ArrayView<int> mi, ArrayView<int> loc, ArrayView<int> tab, int own, int bsize, Av1FrameSeqEncodeParams p)
    {
        int sizes = mi[own + Av1Mi.PaletteSize], choice = ChoiceOf(mi, p, own);
        bool whole = bsize == Av1InterEncodeKernels.Block16x16;
        for (int plane = 0; plane < 2; plane++)
        {
            int colors = (sizes >> (plane * 8)) & 255, w = Av1InterEncodeKernels.PlaneWidth(p, whole, plane), h = Av1InterEncodeKernels.PlaneHeight(p, whole, plane);
            if (colors != 0)
            {
                int map = choice + MapOf(plane, bsize);
                for (int k = 0; k < w * h; k++) loc[LocMap + k] = (mi[map + (k >> 3)] >> ((k & 7) * 4)) & 15;
                Map<Av1EverySymbol>(sym, slotBase, ref n, loc, LocMap, loc.SubView(LocOrder, 16), tab, colors, plane, w, h);
            }
        }
    }

    /// <summary>
    /// write_palette_colors_y / _uv: the <paramref name="size"/> colours at <paramref name="at"/> of <paramref name="colors"/> (Y, or U and 8 ints behind them V).
    /// A bit for each colour of the cache (<paramref name="cached"/> of them) until all are found, the others by their differences; V in differences or whole.
    /// </summary>
    private static void Colors<TSink>(ArrayView<int> to, long toAt, ref int n, ArrayView<int> colors, int at, int size, int plane, ArrayView<int> cache, int cacheAt, int cached, int bitDepth)
        where TSink : struct, IAv1CoefficientSink
    {
        int flags = 0, asked = 0, used = 0, found = 0;
        for (int i = 0; i < cached & found < size; i++)
        {
            int which = -1;
            for (int c = size - 1; c >= 0; c--)
                if (colors[at + c] == cache[cacheAt + i]) which = c;
            flags = flags << 1 | (which >= 0 ? 1 : 0);
            asked++;
            if (which >= 0) { used |= 1 << which; found++; }
        }
        // the largest difference of the colours the cache does not have; Y's differ, so their differences are coded less 1
        int least = plane == 0 ? 1 : 0, previous = -1, most = 0;
        for (int c = 0; c < size; c++)
            if (((used >> c) & 1) == 0)
            {
                int v = colors[at + c];
                if (previous >= 0 & v - previous > most) most = v - previous;
                previous = v;
            }
        int bits = Av1ParseKernels.CeilLog2(most + 1 - least), range = 0;
        if (bits < bitDepth - 3) bits = bitDepth - 3;
        previous = -1;
        // V: by differences modulo 256 (of 8 bits) where that takes fewer bits
        int mostV = 0, same = 0, all = 1 << bitDepth;
        for (int c = 1; c < size & plane == 1; c++)
        {
            int d = colors[at + 8 + c] - colors[at + 7 + c];
            d = d < 0 ? -d : d;
            d = all - d < d ? all - d : d;
            if (d > mostV) mostV = d;
            if (d == 0) same++;
        }
        int bitsV = Av1ParseKernels.CeilLog2(mostV + 1);
        if (bitsV < bitDepth - 4) bitsV = bitDepth - 4;
        bool differences = 2 + bitDepth + (bitsV + 1) * (size - 1) - same < bitDepth * size;

        // one place that writes: [0] the cache's flags, then Y's or U's colours, then V's
        int end = 1 + size * (plane + 1);
        for (int e = 0; e < end; e++)
        {
            int value = 0, count = 0;
            if (e == 0) { value = flags; count = asked; }
            else if (e <= size)
            {
                int c = e - 1, v = colors[at + c];
                if (((used >> c) & 1) == 0)
                {
                    if (previous < 0)
                    {
                        // the first whole, and where more follow how many bits their differences have
                        bool more = size - found > 1;
                        value = more ? v << 2 | (bits - bitDepth + 3) : v;
                        count = more ? bitDepth + 2 : bitDepth;
                        range = all - v - least;
                    }
                    else
                    {
                        value = v - previous - least;
                        count = bits;
                        range -= v - previous;
                        int enough = Av1ParseKernels.CeilLog2(range);
                        if (enough < bits) bits = enough;
                    }
                    previous = v;
                }
            }
            else
            {
                int c = e - 1 - size, v = colors[at + 8 + c];
                if (c == 0)
                {
                    value = differences ? (4 | (bitsV - bitDepth + 4)) << bitDepth | v : v;
                    count = bitDepth + (differences ? 3 : 1);
                }
                else if (differences)
                {
                    int d = v - colors[at + 7 + c], negative = d < 0 ? 1 : 0;
                    d = d < 0 ? -d : d;
                    if (all - d < d) { d = all - d; negative = 1 - negative; }
                    value = d == 0 ? 0 : d << 1 | negative;
                    count = d == 0 ? bitsV : bitsV + 1;
                }
                else
                {
                    value = v;
                    count = bitDepth;
                }
            }
            if (count > 0) default(TSink).Put(to, toAt, ref n, 0, Av1SymbolStreamGpu.BitsEntry(value, count));
        }
    }

    /// <summary>
    /// pack_map_tokens: which of <paramref name="colors"/> colours each pixel has (<paramref name="map"/> from <paramref name="mapAt"/>), the first pixel's as it is
    /// (write_uniform), then diagonal by diagonal each one's rank among the colours by its neighbours.
    /// </summary>
    private static void Map<TSink>(ArrayView<int> to, long toAt, ref int n, ArrayView<int> map, int mapAt, ArrayView<int> order, ArrayView<int> tab, int colors, int plane, int w, int h)
        where TSink : struct, IAv1CoefficientSink
    {
        int length = 0;
        for (int v = colors; v != 0; v >>= 1) length++;
        int shorter = (1 << length) - colors, first = map[mapAt];
        int cdfs = (plane == 0 ? Av1ContextLayout.PaletteYColorIndexCdf : Av1ContextLayout.PaletteUvColorIndexCdf) + (colors - 2) * 45;
        for (int d = 0; d < w + h - 1; d++)
        {
            int last = d - h + 1 > 0 ? d - h + 1 : 0;
            for (int c = d < w ? d : w - 1; c >= last; c--)
            {
                int entry;
                if (d == 0)
                    entry = first < shorter ? Av1SymbolStreamGpu.BitsEntry(first, length - 1)
                        : Av1SymbolStreamGpu.BitsEntry((shorter + ((first - shorter) >> 1)) << 1 | ((first - shorter) & 1), length);
                else
                {
                    int context = Av1ParseKernels.ColorIndexContext(map, mapAt, w, d - c, c, colors, order, tab), color = map[mapAt + (d - c) * w + c], rank = 0;
                    for (int e = 1; e < colors; e++)
                        if (order[e] == color) rank = e;
                    entry = Av1SymbolStreamGpu.NamedEntry(rank, cdfs + context * 9, colors);
                }
                default(TSink).Put(to, toAt, ref n, 0, entry);
            }
        }
    }
}

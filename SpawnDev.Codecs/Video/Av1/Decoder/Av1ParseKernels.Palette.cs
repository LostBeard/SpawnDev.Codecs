// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 parse kernel, palette: port of libaom v3.15.3 decodemv.c read_palette_mode_info / read_palette_colors_y /
// read_palette_colors_uv / merge_colors, pred_common.c av1_get_palette_cache, detokenize.c decode_color_map_tokens and
// entropymode.c av1_get_palette_color_index_context. Palette colors live in the palette pool of the state buffer (24 ints per
// 8x8 position: 8 Y, 8 U, 8 V); the color index map at the block's pixel footprint in the color-map region (Y, then the
// shared UV map).

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static partial class Av1ParseKernels
{
    /// <summary>Pool index (ints) of the palette of the block whose top-left is (miRow, miCol).</summary>
    public static int PaletteAt(ArrayView<int> st, int fm, int miRow, int miCol)
    {
        int cols8 = (st[fm + Av1FrameMeta.MiCols] + 1) >> 1;
        return st[fm + Av1FrameMeta.PalettePoolAt] + PalettePosition(cols8, miRow, miCol) * 24;
    }

    /// <summary>
    /// Which of the pool's palettes a block has, <paramref name="cols8"/> 8x8 positions to a row. Four 4x16 (16x4) blocks lie side by side in a 16x16 area, two of them in each
    /// 8x8 column (row): the second of a pair takes the position below (to the right), which is theirs too. Every other block with a palette starts at an even row and column.
    /// </summary>
    internal static int PalettePosition(int cols8, int miRow, int miCol) => ((miRow >> 1) + (miCol & 1)) * cols8 + (miCol >> 1) + (miRow & 1);

    /// <summary>
    /// Pixels in a row (rows in a plane) of the color maps, for a frame of <paramref name="mi"/> 4x4 units: whole 64x64 areas. A block may lie over the right or the bottom edge by
    /// almost half its size, and <see cref="ReadColorMap"/> writes all of it.
    /// </summary>
    internal static int ColorMapSide(int mi) => ((mi + 15) & ~15) * 4;

    /// <summary>
    /// Where a block's color map begins in its plane's, <paramref name="stride"/> pixels to a row. In a subsampled plane the last of the blocks that share a chroma block (4x16 at an
    /// odd column, 16x4 at an odd row) has its palette: the map begins where the chroma block does.
    /// </summary>
    internal static int ColorMapOffset(int stride, int miRow, int miCol, int ssx, int ssy) => ((miRow >> ssy) * stride + (miCol >> ssx)) * 4;

    /// <summary>
    /// av1_get_palette_cache into loc[<paramref name="cacheAt"/> ..] (local, 16). <paramref name="aboveMi"/> / <paramref name="leftMi"/>:
    /// the neighbouring cells' mode-info offsets or -1; the above one is not used across a 64x64 row boundary.
    /// </summary>
    private static int PaletteCache(ArrayView<int> st, int fm, ArrayView<int> mi, int aboveMi, int leftMi, int miRow, int plane, ArrayView<int> loc, int cacheAt)
    {
        if ((miRow & 15) == 0) aboveMi = -1;   // row % (1 << MIN_SB_SIZE_LOG2) in 4x4 units of a 64x64
        int sizeShift = plane != 0 ? 8 : 0;
        int aboveN = aboveMi >= 0 ? (mi[aboveMi + Av1Mi.PaletteSize] >> sizeShift) & 0xFF : 0;
        int leftN = leftMi >= 0 ? (mi[leftMi + Av1Mi.PaletteSize] >> sizeShift) & 0xFF : 0;
        int aboveAt = 0, leftAt = 0;
        if (aboveN > 0) { int o = mi[aboveMi + Av1Mi.Origin]; aboveAt = PaletteAt(st, fm, o >> 16, o & 0xFFFF) + plane * 8; }
        if (leftN > 0) { int o = mi[leftMi + Av1Mi.Origin]; leftAt = PaletteAt(st, fm, o >> 16, o & 0xFFFF) + plane * 8; }
        return MergePalettes(st, aboveAt, aboveN, leftAt, leftN, loc, cacheAt);
    }

    /// <summary>The colours of two palettes (ascending, in <paramref name="st"/>), each once and ascending, into loc[<paramref name="cacheAt"/> ..]; returns how many.</summary>
    internal static int MergePalettes(ArrayView<int> st, int aboveAt, int aboveN, int leftAt, int leftN, ArrayView<int> loc, int cacheAt)
    {
        int n = 0;
        while (aboveN > 0 && leftN > 0)
        {
            int va = st[aboveAt], vl = st[leftAt];
            if (vl < va)
            {
                if (n == 0 || loc[cacheAt + n - 1] != vl) loc[cacheAt + n++] = vl;
                ++leftAt; --leftN;
            }
            else
            {
                if (n == 0 || loc[cacheAt + n - 1] != va) loc[cacheAt + n++] = va;
                ++aboveAt; --aboveN;
                if (vl == va) { ++leftAt; --leftN; }
            }
        }
        while (aboveN-- > 0) { int v = st[aboveAt++]; if (n == 0 || loc[cacheAt + n - 1] != v) loc[cacheAt + n++] = v; }
        while (leftN-- > 0) { int v = st[leftAt++]; if (n == 0 || loc[cacheAt + n - 1] != v) loc[cacheAt + n++] = v; }
        return n;
    }

    internal static int CeilLog2(int x)
    {
        if (x < 2) return 0;
        int i = 1, p = 2;
        while (p < x) { i++; p <<= 1; }
        return i;
    }

    /// <summary>read_palette_colors_y / _uv (plane 0 / 1): colors into the pool at <paramref name="at"/> (+8 U, +16 V).</summary>
    private static void ReadPaletteColors(ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> st, int at, int plane, int n,
        int bitDepth, ArrayView<int> loc, int cacheAt, int nCache, int cachedAt)
    {
        int idx = 0;
        for (int i = 0; i < nCache && idx < n; ++i)
            if (Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u) != 0) loc[cachedAt + idx++] = loc[cacheAt + i];
        int c = at + (plane != 0 ? 8 : 0);
        if (idx < n)
        {
            int nCached = idx;
            st[c + idx] = Av1SymbolGpu.ReadLiteral(ref r, d, bitDepth);
            idx++;
            if (idx < n)
            {
                int minBits = bitDepth - 3;
                int bits = minBits + Av1SymbolGpu.ReadLiteral(ref r, d, 2);
                int range = (1 << bitDepth) - st[c + idx - 1] - (plane == 0 ? 1 : 0);
                int maxv = (1 << bitDepth) - 1;
                for (; idx < n; ++idx)
                {
                    int delta = Av1SymbolGpu.ReadLiteral(ref r, d, bits) + (plane == 0 ? 1 : 0);
                    int v = st[c + idx - 1] + delta;
                    v = v < 0 ? 0 : (v > maxv ? maxv : v);
                    st[c + idx] = v;
                    range -= v - st[c + idx - 1];
                    int cl = CeilLog2(range);
                    bits = bits < cl ? bits : cl;
                }
            }
            // merge_colors: the sorted cached colors with the sorted transmitted ones (st[c + nCached ..]); the transmitted
            // ones are moved to a scratch first (loc[cachedAt + 8 ..]) so the merge can write in place.
            if (nCached > 0)
            {
                for (int i = nCached; i < n; i++) loc[cachedAt + 8 + i] = st[c + i];
                int ci = 0, ti = nCached;
                for (int i = 0; i < n; ++i)
                {
                    if (ci < nCached && (ti >= n || loc[cachedAt + ci] <= loc[cachedAt + 8 + ti])) st[c + i] = loc[cachedAt + ci++];
                    else st[c + i] = loc[cachedAt + 8 + ti++];
                }
            }
        }
        else
        {
            for (int i = 0; i < n; i++) st[c + i] = loc[cachedAt + i];
        }
        if (plane != 0)
        {
            int v = at + 16;
            if (Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u) != 0)
            {
                // delta coded V
                int minBitsV = bitDepth - 4;
                int maxVal = 1 << bitDepth;
                int bits = minBitsV + Av1SymbolGpu.ReadLiteral(ref r, d, 2);
                st[v] = Av1SymbolGpu.ReadLiteral(ref r, d, bitDepth);
                for (int i = 1; i < n; ++i)
                {
                    int delta = Av1SymbolGpu.ReadLiteral(ref r, d, bits);
                    if (delta != 0 && Av1RangeDecoderGpu.DecodeBoolQ15(ref r, d, 16384u) != 0) delta = -delta;
                    int val = st[v + i - 1] + delta;
                    if (val < 0) val += maxVal;
                    if (val >= maxVal) val -= maxVal;
                    st[v + i] = val;
                }
            }
            else
            {
                for (int i = 0; i < n; ++i) st[v + i] = Av1SymbolGpu.ReadLiteral(ref r, d, bitDepth);
            }
        }
    }

    /// <summary>
    /// read_palette_mode_info: palette sizes (returned y | uv &lt;&lt; 8) and colors of the block at (miRow, miCol).
    /// </summary>
    public static int ReadPaletteModeInfo(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int fm, ArrayView<int> mi, int aboveMi, int leftMi, int miRow, int miCol, int bsize,
        int yMode, int uvMode, bool chromaRef, ArrayView<int> loc, int cacheAt, int cachedAt)
    {
        int numPlanes = st[fm + Av1FrameMeta.NumPlanes];
        int bitDepth = st[fm + Av1FrameMeta.BitDepth];
        int bsizeCtx = T(tab, Av1Tables.NumPelsLog2Lookup, bsize) - T(tab, Av1Tables.NumPelsLog2Lookup, 3);   // BLOCK_8X8 = 3
        int at = PaletteAt(st, fm, miRow, miCol);
        int ySize = 0, uvSize = 0;
        // Y (plane 0, DC_PRED luma) then UV (plane 1, UV_DC_PRED at a chroma reference) through ONE site per read and
        // routine (shader compilers inline every call); runtime bounds keep ILGPU from unrolling the loop
        bool uvCoded = numPlanes > 1 && uvMode == 0 && chromaRef;
        for (int plane = yMode == 0 ? 0 : 1; plane < (uvCoded ? 2 : 1); plane++)
        {
            int modeCdf = plane == 0
                ? Av1ContextLayout.PaletteYModeCdf + (bsizeCtx * 3
                    + (aboveMi >= 0 && (mi[aboveMi + Av1Mi.PaletteSize] & 0xFF) > 0 ? 1 : 0)
                    + (leftMi >= 0 && (mi[leftMi + Av1Mi.PaletteSize] & 0xFF) > 0 ? 1 : 0)) * 3
                : Av1ContextLayout.PaletteUvModeCdf + (ySize > 0 ? 1 : 0) * 3;
            if (Av1SymbolGpu.ReadBool(ref r, d, ctx, cx + modeCdf, upd) != 0)
            {
                int sizeCdf = (plane == 0 ? Av1ContextLayout.PaletteYSizeCdf : Av1ContextLayout.PaletteUvSizeCdf) + bsizeCtx * 8;
                int size = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cx + sizeCdf, 7, upd) + 2;
                int nCache = PaletteCache(st, fm, mi, aboveMi, leftMi, miRow, plane, loc, cacheAt);
                ReadPaletteColors(ref r, d, st, at, plane, size, bitDepth, loc, cacheAt, nCache, cachedAt);
                if (plane == 0) ySize = size; else uvSize = size;
            }
        }
        return ySize | (uvSize << 8);
    }

    /// <summary>
    /// decode_color_map_tokens for plane 0 (Y) or 1 (UV) of a block: the color indices into the color-map region at the
    /// block's footprint (<paramref name="mapAt"/> = its top-left, <paramref name="mapStride"/> = the plane's map width),
    /// in the wavefront order with the neighbour-ranked contexts; columns / rows outside the frame copy the last coded one.
    /// </summary>
    public static void ReadColorMap(
        ref Av1RangeDecoderGpuState r, ArrayView<byte> d, ArrayView<int> ctx, int cx, int upd, ArrayView<int> tab,
        ArrayView<int> st, int mapAt, int mapStride, int plane, int n, int blockW, int blockH, int rows, int cols, ArrayView<int> order)
    {
        // av1_read_uniform(n)
        int l = 0;
        for (int x = n; x != 0; x >>= 1) l++;
        int m = (1 << l) - n;
        int v = Av1SymbolGpu.ReadLiteral(ref r, d, l - 1);
        st[mapAt] = v < m ? v : (v << 1) - m + Av1SymbolGpu.ReadLiteral(ref r, d, 1);

        int cdfBase = cx + (plane != 0 ? Av1ContextLayout.PaletteUvColorIndexCdf : Av1ContextLayout.PaletteYColorIndexCdf) + (n - 2) * 5 * 9;
        for (int i = 1; i < rows + cols - 1; ++i)
        {
            int jHi = i < cols - 1 ? i : cols - 1;
            int jLo = i - rows + 1 > 0 ? i - rows + 1 : 0;
            for (int j = jHi; j >= jLo; --j)
            {
                int rr = i - j;
                int colorCtx = ColorIndexContext(st, mapAt, mapStride, rr, j, n, order, tab);
                int idx = Av1SymbolGpu.ReadSymbol(ref r, d, ctx, cdfBase + colorCtx * 9, n, upd);
                st[mapAt + rr * mapStride + j] = order[idx];
            }
        }
        if (cols < blockW)
            for (int i = 0; i < rows; ++i)
            {
                int last = st[mapAt + i * mapStride + cols - 1];
                for (int j = cols; j < blockW; j++) st[mapAt + i * mapStride + j] = last;
            }
        for (int i = rows; i < blockH; ++i)
            for (int j = 0; j < blockW; j++) st[mapAt + i * mapStride + j] = st[mapAt + (rows - 1) * mapStride + j];
    }

    /// <summary>av1_get_palette_color_index_context: the context, and the color order (local, 8) the symbol indexes.</summary>
    internal static int ColorIndexContext(ArrayView<int> st, int mapAt, int stride, int r, int c, int n, ArrayView<int> order, ArrayView<int> tab)
    {
        int n0 = c - 1 >= 0 ? st[mapAt + r * stride + c - 1] : -1;
        int n1 = (c - 1 >= 0 && r - 1 >= 0) ? st[mapAt + (r - 1) * stride + c - 1] : -1;
        int n2 = r - 1 >= 0 ? st[mapAt + (r - 1) * stride + c] : -1;
        // scores[0..7] in order[8..15] (local scratch shared with the order)
        for (int i = 0; i < 8; i++) { order[i] = i; order[8 + i] = 0; }
        if (n0 >= 0) order[8 + n0] += 2;
        if (n1 >= 0) order[8 + n1] += 1;
        if (n2 >= 0) order[8 + n2] += 2;
        for (int i = 0; i < 3; ++i)
        {
            int max = order[8 + i], maxIdx = i;
            for (int j = i + 1; j < n; ++j)
                if (order[8 + j] > max) { max = order[8 + j]; maxIdx = j; }
            if (maxIdx != i)
            {
                int maxScore = order[8 + maxIdx];
                int maxOrder = order[maxIdx];
                for (int k = maxIdx; k > i; --k)
                {
                    order[8 + k] = order[8 + k - 1];
                    order[k] = order[k - 1];
                }
                order[8 + i] = maxScore;
                order[i] = maxOrder;
            }
        }
        int hash = order[8 + 0] * 1 + order[8 + 1] * 2 + order[8 + 2] * 2;
        return T(tab, Av1Tables.PaletteColorIndexContextLookup, hash);
    }
}

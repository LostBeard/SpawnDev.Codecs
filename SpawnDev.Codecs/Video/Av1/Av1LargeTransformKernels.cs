// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 inter blocks of 32x32 and 64x64 with coefficients: TX_32X32 and TX_64X64 for luma, half of that for chroma
// (Plans/PLAN-Encoders-Full-Coverage.md, M7e-3 c). They come after the inter blocks' residual pass (four quarters with one vector are coded, each
// with its own transforms) and before the intra blocks, which predict from this reconstruction. For blocks of 32x32, then of 64x64:
//   1. Candidates (thread = block): its quarters are one block each, inter, of one vector, and at least one has a coefficient (without any,
//      Av1InterEncodeKernels.MergeKernel makes them one block).
//   2. Residual (thread = sample): source - prediction.
//   3. Transform (thread = coefficient), columns, then rows: a DCT as the sum it is. A forward transform is the encoder's own business, no decoder
//      repeats it; as sums it is one small loop for every size, where the butterflies of 32 and 64 points would be most of a shader.
//   4. Choice (thread = block): does the block, coded with these, lower the squared error by more for its bits than its quarters do?
//   5. Quantizer (thread = coefficient), then the DECODER's inverse transform (Av1ReconKernels.InverseTransformKernel), the reconstruction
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
}

internal static class Av1LargeTransformKernels
{
    /// <summary>Ints of a 64x64 unit: its luma, and two chroma planes of a quarter each.</summary>
    public const int UnitInts = 64 * 64 * 3 / 2;

    /// <summary>Ints of a block's record: its <see cref="Candidate"/> / <see cref="Chosen"/> state, then the entropy context of each plane (0: no coefficient). Four records a 64x64 unit; a 64x64 block has the first.</summary>
    public const int BlockInts = 4;

    private const int Candidate = 1, Chosen = 2;

    /// <summary>The most entries that precede a block's coefficients in its first slot (Av1SymbolStreamGpu.SlotInts: partitions, restoration units, modes and vectors).</summary>
    private const int HeaderEntries = 240;

    /// <summary>
    /// The entries each slot of a large block takes: what a slot has room for after its count, the header, and the seven the range coder may read past the
    /// last. Four slots hold 32x32's worst case, 8 a coefficient and 5 a plane: 12303 of 12320.
    /// </summary>
    private const int Share = Av1SymbolStreamGpu.SlotInts - 1 - HeaderEntries - 7;

    /// <summary>64x64 units in a row of the frame.</summary>
    public static int UnitCols(Av1FrameSeqEncodeParams p) => (p.FrameMiCols + 15) >> 4;

    /// <summary>64x64 units of the frame.</summary>
    public static int Units(Av1FrameSeqEncodeParams p) => UnitCols(p) * ((p.FrameMiRows + 15) >> 4);

    /// <summary>16384 cos(m pi / 128), the cosine table of <see cref="TransformKernel"/>.</summary>
    public static int[] Cosines() => Enumerable.Range(0, 256).Select(m => (int)Math.Round(16384 * Math.Cos(m * Math.PI / 128))).ToArray();

    /// <summary>The block of a launch over blocks: its place among the records, and its position.</summary>
    private static int BlockOf(int i, Av1LargeTransformArgs a, out int miRow, out int miCol)
    {
        int block = a.Log2 == 3 ? i * 4 : i, unit = block >> 2, cols = UnitCols(a.P);
        miRow = unit / cols * 16 + ((block >> 1) & 1) * 8;
        miCol = unit % cols * 16 + (block & 1) * 8;
        return block;
    }

    /// <summary>Where a block's samples start.</summary>
    private static int BlockAt(int block, int log2) => (block >> 2) * UnitInts + (log2 == 3 ? 0 : (block & 3) * (UnitInts / 4));

    /// <summary>The side of a block's transform of a plane.</summary>
    private static int SizeOf(int log2, int plane) => plane == 0 ? 8 << log2 : 4 << log2;

    /// <summary>Where a plane's samples start in the block's.</summary>
    private static int PlaneOffset(int log2, int plane) => plane == 0 ? 0 : (64 << (2 * log2)) + (plane - 1) * (16 << (2 * log2));

    /// <summary>A sample of a launch over all of them: its block (returned), plane, transform size, the plane's start, and its column and row.</summary>
    private static int Locate(int i, int log2, out int plane, out int n, out int start, out int col, out int row)
    {
        int unit = i / UnitInts, ints = log2 == 3 ? UnitInts : UnitInts / 4;
        int quarter = (i - unit * UnitInts) / ints, at = unit * UnitInts + quarter * ints, k = i - at;
        int luma = 64 << (2 * log2), chroma = luma >> 2;
        plane = k < luma ? 0 : k < luma + chroma ? 1 : 2;
        n = SizeOf(log2, plane);
        start = at + PlaneOffset(log2, plane);
        k = i - start;
        col = k / n;
        row = k - col * n;
        return unit * 4 + quarter;
    }

    /// <summary>The transform units' shift: coefficients are 8x orthonormal up to 16x16, 4x at 32x32, 2x at 64x64 (av1_get_tx_scale).</summary>
    private static int Scale(int n) => n == 64 ? 2 : n == 32 ? 1 : 0;

    /// <summary>Candidates: thread = block.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CandidatesKernel(Index1D i, ArrayView<int> mi, ArrayView<int> blocks, Av1LargeTransformArgs a)
    {
        var p = a.P;
        int block = BlockOf(i, a, out int miRow, out int miCol), size4 = 2 << a.Log2, half = size4 >> 1;
        int state = 0;
        if ((miRow + size4 <= p.FrameMiRows) & (miCol + size4 <= p.FrameMiCols))
        {
            int vector = mi[(miRow * p.FrameMiCols + miCol) * Av1Mi.Stride + Av1Mi.Mv0];
            bool same = true, coded = false;
            for (int k = 0; k < 4; k++)
            {
                int m = ((miRow + (k >> 1) * half) * p.FrameMiCols + miCol + (k & 1) * half) * Av1Mi.Stride;
                same &= mi[m + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.SquareBlock(a.Log2 - 1) & mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1Mi.Mv0] == vector;
                coded |= mi[m + Av1Mi.Skip] == 0;
            }
            if (same & coded) state = Candidate;
        }
        blocks[block * BlockInts] = state;
    }

    /// <summary>Residual: thread = sample; the source's last row and column go on past the picture.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ResidualKernel(Index1D i, ArrayView<byte> src, ArrayView<int> prediction, ArrayView<int> blocks, ArrayView<int> work, Av1LargeTransformArgs a)
    {
        int block = Locate(i, a.Log2, out int plane, out _, out _, out int col, out int row);
        if (blocks[block * BlockInts] == 0) return;
        BlockOf(a.Log2 == 3 ? block >> 2 : block, a, out int miRow, out int miCol);
        int at = Av1InterEncodeKernels.PlaneAt(a.P, plane, miRow, miCol, out int stride);
        work[i] = Source(src, a.P, plane, miRow, miCol, col, row) - prediction[at + row * stride + col];
    }

    private static int Source(ArrayView<byte> src, Av1FrameSeqEncodeParams p, int plane, int miRow, int miCol, int col, int row)
    {
        int w = plane == 0 ? p.Width : p.ChromaWidth, h = plane == 0 ? p.Height : p.ChromaHeight;
        int x = (plane == 0 ? miCol * 4 : miCol * 2) + col, y = (plane == 0 ? miRow * 4 : miRow * 2) + row;
        if (x >= w) x = w - 1;
        if (y >= h) y = h - 1;
        return src[(plane == 0 ? p.YPlaneOff : plane == 1 ? p.UPlaneOff : p.VPlaneOff) + y * w + x];
    }

    /// <summary>
    /// One direction of the transform: thread = output. <paramref name="pass"/> 0 transforms the columns, from the first half of <paramref name="work"/> to
    /// the second, 1 the rows, back; each writes its lines across, so both read theirs as they lie. Of 64 points only the lower 32 frequencies are coded.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void TransformKernel(Index1D i, ArrayView<int> work, ArrayView<int> cosines, ArrayView<int> blocks, Av1LargeTransformArgs a, int pass)
    {
        int block = Locate(i, a.Log2, out _, out int n, out int start, out int frequency, out int line);
        if (blocks[block * BlockInts] == 0) return;
        int from = (pass == 0 ? 0 : a.Half) + start + line * n, to = (pass == 0 ? a.Half : 0) + i;
        int step = 64 / n * frequency;
        // the rows' inputs have 20 bits: their products are summed in two parts of 10, so that each sum fits 32
        int split = pass == 0 ? 0 : 10, mask = (1 << split) - 1;
        int high = 0, low = 0;
        if (frequency < 32)
            for (int k = 0; k < n; k++)
            {
                int v = work[from + k], c = cosines[frequency == 0 ? 32 : ((2 * k + 1) * step) & 255];   // the first: 1 / sqrt(2)
                high += (v >> split) * c;
                low += (v & mask) * c;
            }
        // six fraction bits after the columns; after the rows the scale of the size (Scale): 1, 1/4, 1/16 of the plain sums at 16, 32, 64
        int shift = pass == 0 ? 8 : 10 + 2 * Scale(n);
        work[to] = (high + (low >> split) + (1 << (shift - 1))) >> shift;
    }

    /// <summary>A level's bits, as Av1InterEncodeKernels.RdCost takes them: about 4 + 2 log2.</summary>
    private static int LevelBits(int level)
    {
        int bits = level != 0 ? 4 : 0;
        for (int v = level; v > 1; v >>= 1) bits += 2;
        return bits;
    }

    private static int Abs(int v) => v < 0 ? -v : v;

    /// <summary>
    /// Choice: thread = block. What the coefficients take off the prediction's squared error, less lambda a bit: the block's (a plane that gains nothing
    /// stays without) against its quarters'. The quarters' is measured on their reconstruction, the block's on its transform, which keeps the squares.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseKernel(Index1D i, ArrayView<byte> src, ArrayView<int> prediction, ArrayView<int> frame, ArrayView<int> coefs, ArrayView<int> mi,
        ArrayView<int> blocks, ArrayView<int> work, Av1LargeTransformArgs a)
    {
        var p = a.P;
        int block = BlockOf(i, a, out int miRow, out int miCol), record = block * BlockInts;
        if (blocks[record] == 0) return;
        int samples = BlockAt(block, a.Log2);
        long whole = 0;
        int taken = 0, bits = 0;   // the quarters': at most 6144 * 255^2
        for (int plane = 0; plane < 3; plane++)
        {
            int n = SizeOf(a.Log2, plane), scale = Scale(n), from = samples + PlaneOffset(a.Log2, plane);
            int at = Av1InterEncodeKernels.PlaneAt(p, plane, miRow, miCol, out int stride);
            long gain = 0;
            int planeBits = 0, sum = 0, dc = 0;
            for (int k = 0; k < n * n; k++)
            {
                int col = k / n, row = k - col * n;
                int c = work[from + k], v = Abs(c) << scale, q = k == 0 ? a.QDc : a.QAc;
                int level = Av1ForwardQuantizerGpu.LevelOf(v, q, a.DeadZone);
                // v^2 - (v - level q)^2
                gain += (long)(level * q) * (2 * v - level * q);
                planeBits += LevelBits(level);
                sum += level;
                if (k == 0) dc = c < 0 ? -level : level;

                int s = Source(src, p, plane, miRow, miCol, col, row), pixel = at + row * stride + col;
                int before = s - prediction[pixel], after = s - frame[pixel];
                taken += before * before - after * after;
            }
            long value = gain - (long)a.Lambda * planeBits;
            bool coded = sum != 0 & value > 0;
            if (coded) whole += value;
            blocks[record + 1 + plane] = coded ? Av1TxbCommonGpu.SetDcSign(sum < Av1TxbCommonGpu.CoeffContextMask ? sum : Av1TxbCommonGpu.CoeffContextMask, dc) : 0;
        }
        int half = 1 << a.Log2, count = a.Log2 == 3 ? UnitInts / 4 : Av1FrameSequentialEncodeKernel.CoefsPerSlot;
        for (int k = 0; k < 4; k++)
        {
            int r = miRow + (k >> 1) * half, c = miCol + (k & 1) * half;
            if (mi[(r * p.FrameMiCols + c) * Av1Mi.Stride + Av1Mi.Skip] == 0)
            {
                // a 16x16 quarter's levels are in its slot, a 32x32 one's where this pass left them
                Av1InterEncodeKernels.SlotOf(p, r, c, a.CoefStride, out _, out int slotBase);
                int at = a.Log2 == 3 ? a.LevelsAt + samples + k * count : slotBase;
                for (int j = 0; j < count; j++) bits += LevelBits(Abs(coefs[at + j]));
            }
        }
        if (whole >= 64L * taken - (long)a.Lambda * bits) blocks[record] = Chosen;
    }

    /// <summary>Quantizer: thread = coefficient. The levels to the coefficient buffer, and what a decoder makes of them in their place.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void QuantizeKernel(Index1D i, ArrayView<int> coefs, ArrayView<int> blocks, ArrayView<int> work, Av1LargeTransformArgs a)
    {
        int block = Locate(i, a.Log2, out int plane, out int n, out int start, out _, out _);
        if (blocks[block * BlockInts] != Chosen) return;
        int c = work[i], q = i == start ? a.QDc : a.QAc, scale = Scale(n);
        int level = blocks[block * BlockInts + 1 + plane] != 0 ? Av1ForwardQuantizerGpu.LevelOf(Abs(c) << scale, q, a.DeadZone) : 0;
        int value = ((level * q) & 0xFFFFFF) >> scale;   // read_coeffs_txb's, 8 bits a sample
        coefs[a.LevelsAt + i] = c < 0 ? -level : level;
        work[i] = c < 0 ? (value > 32768 ? -32768 : -value) : value > 32767 ? 32767 : value;
    }

    /// <summary>The decoder's transform records (<see cref="Av1TxRec"/>): thread = a plane of a block.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RecordsKernel(Index1D i, ArrayView<int> blocks, ArrayView<int> records, Av1LargeTransformArgs a)
    {
        int b = i / 3, plane = i - b * 3, block = a.Log2 == 3 ? b * 4 : b, n = SizeOf(a.Log2, plane);
        bool coded = blocks[block * BlockInts] == Chosen & blocks[block * BlockInts + 1 + plane] != 0;
        int size = n == 64 ? 4 : n == 32 ? 3 : 2;   // TX_64X64, TX_32X32, TX_16X16; DCT_DCT is type 0
        records[i * Av1TxRec.Stride + Av1TxRec.SizeType] = coded ? size | Av1TxRec.Valid | Av1TxRec.NonZero : 0;
        records[i * Av1TxRec.Stride + Av1TxRec.Eob] = BlockAt(block, a.Log2) + PlaneOffset(a.Log2, plane);
    }

    /// <summary>Reconstruction: thread = sample.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ReconstructKernel(Index1D i, ArrayView<int> prediction, ArrayView<int> frame, ArrayView<int> blocks, ArrayView<int> work, Av1LargeTransformArgs a)
    {
        int block = Locate(i, a.Log2, out int plane, out _, out _, out int col, out int row);
        if (blocks[block * BlockInts] != Chosen) return;
        BlockOf(a.Log2 == 3 ? block >> 2 : block, a, out int miRow, out int miCol);
        int at = Av1InterEncodeKernels.PlaneAt(a.P, plane, miRow, miCol, out int stride) + row * stride + col;
        int v = prediction[at] + work[i];
        frame[at] = v < 0 ? 0 : v > 255 ? 255 : v;
    }

    /// <summary>The grid: thread = mode-info cell. A chosen block's size and skip flag, and its entropy contexts to every 8x8 unit's place in the slots.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PlaceKernel(Index1D i, ArrayView<int> mi, ArrayView<int> coefs, ArrayView<int> blocks, Av1LargeTransformArgs a)
    {
        var p = a.P;
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        int block = ((row >> 4) * UnitCols(p) + (col >> 4)) * 4 + (a.Log2 == 3 ? 0 : ((row >> 3) & 1) * 2 + ((col >> 3) & 1));
        int record = block * BlockInts, m = i * Av1Mi.Stride, mask = ~((2 << a.Log2) - 1);
        if (blocks[record] != Chosen) return;
        int y = blocks[record + 1], u = blocks[record + 2], v = blocks[record + 3];
        mi[m + Av1Mi.BSize] = Av1InterEncodeKernels.SquareBlock(a.Log2) + 1;
        mi[m + Av1Mi.TxSize] = a.Log2 + 1;
        mi[m + Av1Mi.InterTxSize] = a.Log2 + 1;
        mi[m + Av1Mi.Origin] = ((row & mask) << 16) | (col & mask);
        mi[m + Av1Mi.Skip] = (y | u | v) == 0 ? 1 : 0;
        if (((row | col) & 1) != 0) return;
        Av1InterEncodeKernels.SlotOf(p, row, col, a.CoefStride, out _, out int slotBase);
        int at = slotBase + Av1FrameSequentialEncodeKernel.CoefsPerSlot + (((row >> 1) & 1) * 2 + ((col >> 1) & 1)) * 3;
        coefs[at] = y; coefs[at + 1] = u; coefs[at + 2] = v;
    }

    /// <summary>
    /// The coefficients' symbols, after Av1InterEncodeKernels.SymbolizeKernel, whose threads and slots these are: a slot of a block larger than 16x16 walks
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
        int sbCols = Av1InterEncodeKernels.SbCols(tile), sb = slot >> 4, q32 = (slot >> 2) & 3, q16 = slot & 3;
        int sbRow = sb / sbCols, sbCol = sb - sbRow * sbCols;
        int miRow = tile.TileMiRowStart + sbRow * 16 + (q32 >> 1) * 8 + (q16 >> 1) * 4, miCol = tile.TileMiColStart + sbCol * 16 + (q32 & 1) * 8 + (q16 & 1) * 4;
        if (!((miRow < tile.TileMiRowEnd) & (miCol < tile.TileMiColEnd) & (miRow < p.FrameMiRows) & (miCol < p.FrameMiCols))) return;
        int cell = (miRow * p.FrameMiCols + miCol) * Av1Mi.Stride, log2 = Av1InterEncodeKernels.BlockLog2(mi, cell);
        if (log2 < 2 || mi[cell + Av1Mi.Skip] != 0) return;

        int part = slot & ((1 << (2 * log2 - 2)) - 1);
        miRow = mi[cell + Av1Mi.Origin] >> 16; miCol = mi[cell + Av1Mi.Origin] & 0xFFFF;
        int block = ((miRow >> 4) * UnitCols(p) + (miCol >> 4)) * 4 + ((miRow >> 3) & 1) * 2 + ((miCol >> 3) & 1);
        long slotBase = (long)t * Av1SymbolStreamGpu.SlotInts;
        int header = sym[slotBase], from = part * Share, n = 0;
        var tileCoefs = coefs.SubView((long)g * s.CoefStride, s.CoefStride);
        var lv = levels.SubView((long)t * Av1FrameSequentialEncodeKernel.LevelsLength, Av1FrameSequentialEncodeKernel.LevelsLength);
        for (int plane = 0; plane < 3; plane++)
        {
            int skipContext = Av1FrameSequentialEncodeKernel.GetTxbSkipContext(tileCoefs, tile, sbCols, plane, miRow, miCol, 2 << log2, 2 << log2);
            int signContext = Av1FrameSequentialEncodeKernel.GetDcSignContext(tileCoefs, tile, sbCols, plane, miRow, miCol, 2 << log2, 2 << log2);
            Coefficients(tab, coefs, levelsAt + BlockAt(block, log2) + PlaneOffset(log2, plane), sym, slotBase + header + 1, ref n, from, lv,
                SizeOf(log2, plane), plane, skipContext, signContext);
        }
        int own = n - from;
        sym[slotBase] = header + (own < 0 ? 0 : own < Share ? own : Share);
    }

    /// <summary>Entry number <paramref name="n"/> of the block, kept if it is one of the slot's.</summary>
    private static void Emit(ArrayView<int> sym, long at, ref int n, int from, int entry)
    {
        if (n >= from & n < from + Share) sym[at + (n - from)] = entry;
        n++;
    }

    private const int LevelsStride = 32 + 4;   // a column of 32 levels, then TX_PAD_HOR zeros

    /// <summary>
    /// One transform block's symbols, the decoder's ReadCoeffsTxbAfterSkip inverted: a DCT_DCT inter block of <paramref name="size"/> 16, 32 or 64 with its levels at
    /// <paramref name="at"/>, column by column.
    /// </summary>
    private static void Coefficients(ArrayView<int> tab, ArrayView<int> coefs, int at, ArrayView<int> sym, long symAt, ref int n, int from, ArrayView<byte> lv,
        int size, int plane, int skipContext, int signContext)
    {
        int tx = size == 64 ? 4 : size == 32 ? 3 : 2, log2 = size == 16 ? 4 : 5, coded = 1 << log2;   // 64 points: the lower 32 frequencies
        int type = plane == 0 ? 0 : 1, row = tx * 2 + type, scan = tab[Av1Tables.ScanOffset + tx * 16];
        int eob = 0;
        for (int c = 0; c < coded * coded; c++)
        {
            int pos = tab[scan + c];
            if (coefs[at + (pos >> log2) * size + (pos & (coded - 1))] != 0) eob = c + 1;
        }
        Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(eob == 0 ? 1 : 0, Av1ContextLayout.TxbSkipCdf + (tx * Av1KeyframeConstantsGpu.TxbSkipContexts + skipContext) * 3, 2));
        if (eob == 0) return;
        // DCT_DCT of an inter block's reduced set; 64 points have no other type
        if (plane == 0 & tx < 4) Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(1, Av1ContextLayout.InterExtTxCdf + (3 * 4 + tx) * 17, 2));

        // the end of the block: its power of two, then the rest
        int group = 1;
        while (group < 11 && tab[Av1Tables.EobGroupStart + group + 1] <= eob) group++;
        int offsetBits = tab[Av1Tables.EobOffsetBits + group], extra = eob - tab[Av1Tables.EobGroupStart + group];
        bool small = tx == 2;   // 256 coefficients, else 1024
        Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(group - 1,
            small ? Av1ContextLayout.EobFlagCdf256 + type * 2 * 10 : Av1ContextLayout.EobFlagCdf1024 + type * 2 * 12, small ? 9 : 11));
        if (offsetBits > 0)
        {
            int shift = offsetBits - 1;
            Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry((extra >> shift) & 1, Av1ContextLayout.EobExtraCdf + (row * Av1KeyframeConstantsGpu.EobCoefContexts + group - 3) * 3, 2));
            if (shift > 0) Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.BitsEntry(extra & ((1 << shift) - 1), shift));
        }

        // the levels with a border of zeros, for the contexts
        for (int k = 0; k < Av1FrameSequentialEncodeKernel.LevelsLength; k++) lv[k] = 0;
        for (int k = 0; k < coded * coded; k++)
        {
            int col = k >> log2, r = k & (coded - 1), v = Abs(coefs[at + col * size + r]);
            if (v != 0) lv[col * LevelsStride + r] = (byte)(v < 127 ? v : 127);
        }
        int offsets = tab[Av1Tables.NzMapCtxOffsetOffset + tx], brRow = (tx < 3 ? tx : 3) * 2 + type;
        for (int c = eob - 1; c >= 0; c--)
        {
            bool last = c == eob - 1;
            int pos = tab[scan + c], col = pos >> log2, r = pos & (coded - 1), l = col * LevelsStride + r, level = lv[l];
            int a1 = lv[l + 1], a2 = lv[l + LevelsStride], a3 = lv[l + LevelsStride + 1];
            int near = (Three(a1) + Three(a2) + Three(a3) + Three(lv[l + 2]) + Three(lv[l + 2 * LevelsStride]) + 1) >> 1;
            int context = last ? (c == 0 ? 0 : c <= coded * coded / 8 ? 1 : c <= coded * coded / 4 ? 2 : 3)
                : pos == 0 ? 0 : (near < 4 ? near : 4) + tab[offsets + pos];
            int symbol = last ? (level < 3 ? level : 3) - 1 : Three(level);
            Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(symbol, last
                ? Av1ContextLayout.CoeffBaseEobCdf + (row * Av1KeyframeConstantsGpu.SigCoefContextsEob + context) * 4
                : Av1ContextLayout.CoeffBaseCdf + (row * Av1KeyframeConstantsGpu.SigCoefContexts + context) * 5, last ? 3 : 4));
            if (level > 2)
            {
                int sum = (a1 + a2 + a3 + 1) >> 1;
                int br = (last ? 0 : sum < 6 ? sum : 6) + (pos == 0 ? 0 : r < 2 & col < 2 ? 7 : 14);
                int cdf = Av1ContextLayout.CoeffBrCdf + (brRow * Av1KeyframeConstantsGpu.LevelContexts + br) * 5;
                int rest = level - 3;
                bool more = true;
                for (int k = 0; k < 4 & more; k++)
                {
                    int part = rest < 3 ? rest : 3;
                    Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.NamedEntry(part, cdf, 4));
                    rest -= part;
                    more = part == 3;
                }
            }
        }

        // the signs, each with what its level has over 14
        for (int c = 0; c < eob; c++)
        {
            int pos = tab[scan + c], v = coefs[at + (pos >> log2) * size + (pos & (coded - 1))], level = Abs(v);
            if (level != 0)
            {
                int sign = v < 0 ? 1 : 0;
                Emit(sym, symAt, ref n, from, c == 0 ? Av1SymbolStreamGpu.NamedEntry(sign, Av1ContextLayout.DcSignCdf + (type * 3 + signContext) * 3, 2)
                    : Av1SymbolStreamGpu.BitsEntry(sign, 1));
                if (level > 14)
                {
                    int x = level - 14, length = 0;   // Golomb: as many zeros as x has bits after its first, then x
                    for (int y = x; y != 0; y >>= 1) length++;
                    if (length > 1) Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.BitsEntry(0, length - 1));
                    Emit(sym, symAt, ref n, from, Av1SymbolStreamGpu.BitsEntry(x, length));
                }
            }
        }
    }

    private static int Three(int v) => v < 3 ? v : 3;
}

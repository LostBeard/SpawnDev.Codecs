// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Lossless JPEG (SOF3, T.81 Annex H): no transform. Each sample is the prediction from its neighbours plus a difference that
// is Huffman coded like a DC difference.
//
//   DecodeScan   (1 thread / restart segment, chunked) the differences, into the planes the samples end up in.
//   Undifference (1 thread / tile of Tile x Tile samples) the samples, in place, modulo 2^16. A sample needs the ones to the
//                left, above and above left, so the tiles go in waves along the antidiagonals: the tiles of a wave are
//                independent, and the number of launches is the picture's width plus its height in tiles.
//
// The first row of the picture (and of each restart interval) is predicted from the left, its first sample from the middle of
// the range; the first sample of every other row from above; all others with the scan's predictor. Samples that only fill up
// the last MCU of a row are decoded but never predicted from. The point transform stays in the planes: the colour kernel
// shifts the samples up (JpegWideKernels).

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>Loads and launches the kernels for lossless files.</summary>
internal sealed class JpegLosslessKernels
{
    /// <summary>Side of the square of samples one thread reconstructs.</summary>
    public const int Tile = 32;

    private Action<Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _decode = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, int> _undifference = null!;

    private readonly Accelerator _accelerator;
    private Task? _kernelsLoad;

    public JpegLosslessKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load the kernels once.</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _decode = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(DecodeScanKernel),
            async () => _undifference = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<int>, int>(UndifferenceKernel));
    }

    /// <summary>Advance every restart segment of a scan by up to <paramref name="budget"/> MCUs (round 0 starts them).</summary>
    public void DecodeScan(ArrayView<byte> file, ArrayView<short> planes, ArrayView<int> meta, ArrayView<int> huff, ArrayView<int> segs,
        ArrayView<int> state, int scan, int segmentCount, int budget, int round)
        => _decode(segmentCount, file, planes, meta, huff, segs, state, scan, budget, round);

    /// <summary>Turn the differences of wave <paramref name="wave"/> (<see cref="TilesOfWave"/> tiles over all components) into samples.</summary>
    public void Undifference(ArrayView<short> planes, ArrayView<int> meta, int wave, int tiles) => _undifference(tiles, planes, meta, wave);

    /// <summary>Tiles of a component of <paramref name="width"/> x <paramref name="height"/> samples on antidiagonal <paramref name="wave"/>, and the first one's column.</summary>
    internal static int TilesOfWave(int width, int height, int wave, out int firstColumn)
    {
        int columns = (width + Tile - 1) / Tile;
        int rows = (height + Tile - 1) / Tile;
        int lo = wave - (rows - 1);
        if (lo < 0) lo = 0;
        int hi = wave;
        if (hi > columns - 1) hi = columns - 1;
        firstColumn = lo;
        int n = hi - lo + 1;
        if (n < 0) n = 0;
        return n;
    }

    private static void DecodeScanKernel(
        Index1D index, ArrayView<byte> file, ArrayView<short> planes, ArrayView<int> meta, ArrayView<int> huff, ArrayView<int> segs,
        ArrayView<int> state, int scan, int budget, int round)
    {
        if (meta[JpegMeta.Error] != 0) return;          // (an earlier stage's error: the segment table cannot be trusted)
        int seg = index.X;
        int sb = JpegMeta.Scans + scan * JpegMeta.ScanStride;
        int ns = meta[sb + JpegMeta.ScNs];
        JpegKernels.SegmentMcus(meta, sb, seg, 1, out int mcusX, out int first, out int last);

        var st = new JpegBitState();
        int mcu = first;
        int s = seg * JpegMeta.SegStateStride;
        if (round == 0)
        {
            st.Pos = segs[2 * seg];
            st.End = segs[2 * seg + 1];
        }
        else
        {
            st.Pos = state[s];
            st.End = state[s + 1];
            st.Buf = (uint)state[s + 2];
            st.Cnt = state[s + 3];
            st.Pad = state[s + 4];
            st.Err = state[s + 5];
            mcu = state[s + 6];
        }

        int stop = mcu + budget;
        if (stop > last) stop = last;
        bool go = (mcu < stop) & (st.Err == 0);
        while (go)
        {
            int mcuRow = mcu / mcusX;
            int mcuCol = mcu - mcuRow * mcusX;
            for (int k = 0; k < ns; k++)
            {
                int cb = JpegMeta.CompLayout + meta[sb + JpegMeta.ScComp + k] * JpegMeta.CompLayoutStride;
                int h = 1;
                int v = 1;
                if (ns > 1)
                {
                    h = meta[cb + JpegMeta.ClH];
                    v = meta[cb + JpegMeta.ClV];
                }
                int stride = meta[cb + JpegMeta.ClBlocksPerLine];
                int plane = meta[cb + JpegMeta.ClCoefOffset];
                int table = (meta[sb + JpegMeta.ScTables + k] >> 4) * JpegMeta.HuffStride;
                int samples = h * v;
                for (int b = 0; b < samples; b++)
                {
                    if (st.Err == 0)
                    {
                        int category = JpegEntropyGpu.DecodeHuff(ref st, file, huff, table);
                        int d = 32768;                  // category 16 has no more bits
                        if (category < 16) d = JpegEntropyGpu.Extend(JpegEntropyGpu.GetBits(ref st, file, category), category);
                        int by = b / h;
                        planes[plane + (mcuRow * v + by) * stride + mcuCol * h + b - by * h] = (short)d;
                    }
                }
            }
            mcu++;
            go = (mcu < stop) & (st.Err == 0);
        }

        bool overran = (st.Err == 0) & (mcu >= last) & (st.Pad > st.Cnt);
        if (overran) st.Err = (int)JpegError.EntropyTruncated;
        if (st.Err != 0)
        {
            if (meta[JpegMeta.Error] == 0) meta[JpegMeta.Error] = st.Err;
        }
        state[s] = st.Pos;
        state[s + 1] = st.End;
        state[s + 2] = (int)st.Buf;
        state[s + 3] = st.Cnt;
        state[s + 4] = st.Pad;
        state[s + 5] = st.Err;
        state[s + 6] = mcu;
    }

    /// <summary>The predictors of Table H.1: <paramref name="a"/> is the sample to the left, <paramref name="b"/> above, <paramref name="c"/> above left.</summary>
    private static int Predict(int selection, int a, int b, int c)
    {
        int p = a;
        if (selection == 2) p = b;
        if (selection == 3) p = c;
        if (selection == 4) p = a + b - c;
        if (selection == 5) p = a + ((b - c) >> 1);
        if (selection == 6) p = b + ((a - c) >> 1);
        if (selection == 7) p = (a + b) >> 1;
        return p;
    }

    private static void UndifferenceKernel(Index1D index, ArrayView<short> planes, ArrayView<int> meta, int wave)
    {
        // The wave's tiles of component 0, then of component 1 ...
        int nc = meta[JpegMeta.NumComps];
        int rest = index.X;
        int comp = -1;
        int tx = 0;
        for (int c = 0; c < nc; c++)
        {
            int l = JpegMeta.CompLayout + c * JpegMeta.CompLayoutStride;
            int n = TilesOfWave(meta[l + JpegMeta.ClDownW], meta[l + JpegMeta.ClDownH], wave, out int firstColumn);
            if (comp < 0)
            {
                if (rest < n)
                {
                    comp = c;
                    tx = firstColumn + rest;
                }
                rest -= n;
            }
        }
        if (comp < 0) return;

        int cb = JpegMeta.CompLayout + comp * JpegMeta.CompLayoutStride;
        int lb = JpegMeta.Lossless + comp * JpegMeta.LosslessStride;
        int stride = meta[cb + JpegMeta.ClBlocksPerLine];
        int plane = meta[cb + JpegMeta.ClCoefOffset];
        int selection = meta[lb + JpegMeta.LlPredictor];
        int restartRows = meta[lb + JpegMeta.LlRestartRows];
        int middle = 1 << (meta[JpegMeta.Precision] - meta[lb + JpegMeta.LlShift] - 1);
        int x0 = tx * Tile;
        int y0 = (wave - tx) * Tile;
        int x1 = x0 + Tile;
        int y1 = y0 + Tile;
        if (x1 > meta[cb + JpegMeta.ClDownW]) x1 = meta[cb + JpegMeta.ClDownW];
        if (y1 > meta[cb + JpegMeta.ClDownH]) y1 = meta[cb + JpegMeta.ClDownH];
        for (int y = y0; y < y1; y++)
        {
            int row = plane + y * stride;
            int above = row - stride;
            int rowOfInterval = y;
            if (restartRows > 0) rowOfInterval = y % restartRows;
            bool firstRow = rowOfInterval == 0;
            int a = 0;
            int c = 0;
            if (x0 > 0)
            {
                a = planes[row + x0 - 1] & 0xFFFF;
                if (!firstRow) c = planes[above + x0 - 1] & 0xFFFF;
            }
            for (int x = x0; x < x1; x++)
            {
                int b = 0;
                if (!firstRow) b = planes[above + x] & 0xFFFF;
                int p;
                if (x == 0) p = firstRow ? middle : b;
                else if (firstRow) p = a;
                else p = Predict(selection, a, b, c);
                a = (planes[row + x] + p) & 0xFFFF;
                planes[row + x] = (short)a;
                c = b;
            }
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Entropy decoding of arithmetic-coded JPEG (SOF9 sequential, SOF10 progressive): the QM coder of T.81 Annex D with the
// statistical models of F.1.4 and G.1.3, after libjpeg-turbo's jdarith.c (Guido Vollbeding; IJG licence, see NOTICE.md).
//
//   FirstPass (1 thread / restart segment, chunked) sequential scans, and the first scan of a band or of the DC values.
//   Refine    (1 thread / restart segment, chunked) the scans that add one bit to every value.
//
// Each thread keeps the statistics of its segment (JpegMeta.ArithStatsStride ints: a state index and the more probable
// symbol for each bin) in a storage buffer, so a launch can stop after a bounded number of blocks. The segments run in
// batches of SegmentsPerBatch: a file with a restart marker after each MCU would need gigabytes of statistics otherwise.
//
// Reaching the end of the segment is legal here: the encoder leaves trailing zero bytes out, and the decoder supplies them.
// What is missing at the end of a cut file cannot be seen from the data, so the decoder asks for the EOI marker.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>State of the arithmetic decoder of one restart segment.</summary>
internal struct JpegArithState
{
    /// <summary>Next byte and the end of the segment.</summary>
    public int Pos, End;
    /// <summary>The code register: the base of the interval with the bits read ahead below it.</summary>
    public int C;
    /// <summary>Size of the interval.</summary>
    public int A;
    /// <summary>Bits read ahead (-16 before the first two bytes).</summary>
    public int Ct;
    /// <summary><see cref="JpegError"/> raised by the decoder (0 = none).</summary>
    public int Err;
    /// <summary>The last DC value of each component of the scan.</summary>
    public int Dc0, Dc1, Dc2, Dc3;
    /// <summary>The conditioning category of each component's last DC difference: where its statistics start.</summary>
    public int Ctx0, Ctx1, Ctx2, Ctx3;
}

/// <summary>Loads and launches the kernels for arithmetic-coded files.</summary>
internal sealed class JpegArithmeticKernels
{
    /// <summary>Restart segments one launch decodes side by side.</summary>
    public const int SegmentsPerBatch = 2048;

    /// <summary>
    /// Table D.2 of T.81 in jdarith.c's compact form: Qe &lt;&lt; 16 | next state after the more probable symbol &lt;&lt; 8 |
    /// switch of the more probable symbol &lt;&lt; 7 | next state after the less probable one. The last entry keeps its estimate
    /// of one half (T.851, table 5).
    /// </summary>
    public static readonly int[] States = BuildStates();

    private static int[] BuildStates()
    {
        // Qe, next after LPS, next after MPS, switch
        int[] t =
        {
            0x5a1d, 1, 1, 1, 0x2586, 14, 2, 0, 0x1114, 16, 3, 0, 0x080b, 18, 4, 0, 0x03d8, 20, 5, 0, 0x01da, 23, 6, 0,
            0x00e5, 25, 7, 0, 0x006f, 28, 8, 0, 0x0036, 30, 9, 0, 0x001a, 33, 10, 0, 0x000d, 35, 11, 0, 0x0006, 9, 12, 0,
            0x0003, 10, 13, 0, 0x0001, 12, 13, 0, 0x5a7f, 15, 15, 1, 0x3f25, 36, 16, 0, 0x2cf2, 38, 17, 0, 0x207c, 39, 18, 0,
            0x17b9, 40, 19, 0, 0x1182, 42, 20, 0, 0x0cef, 43, 21, 0, 0x09a1, 45, 22, 0, 0x072f, 46, 23, 0, 0x055c, 48, 24, 0,
            0x0406, 49, 25, 0, 0x0303, 51, 26, 0, 0x0240, 52, 27, 0, 0x01b1, 54, 28, 0, 0x0144, 56, 29, 0, 0x00f5, 57, 30, 0,
            0x00b7, 59, 31, 0, 0x008a, 60, 32, 0, 0x0068, 62, 33, 0, 0x004e, 63, 34, 0, 0x003b, 32, 35, 0, 0x002c, 33, 9, 0,
            0x5ae1, 37, 37, 1, 0x484c, 64, 38, 0, 0x3a0d, 65, 39, 0, 0x2ef1, 67, 40, 0, 0x261f, 68, 41, 0, 0x1f33, 69, 42, 0,
            0x19a8, 70, 43, 0, 0x1518, 72, 44, 0, 0x1177, 73, 45, 0, 0x0e74, 74, 46, 0, 0x0bfb, 75, 47, 0, 0x09f8, 77, 48, 0,
            0x0861, 78, 49, 0, 0x0706, 79, 50, 0, 0x05cd, 48, 51, 0, 0x04de, 50, 52, 0, 0x040f, 50, 53, 0, 0x0363, 51, 54, 0,
            0x02d4, 52, 55, 0, 0x025c, 53, 56, 0, 0x01f8, 54, 57, 0, 0x01a4, 55, 58, 0, 0x0160, 56, 59, 0, 0x0125, 57, 60, 0,
            0x00f6, 58, 61, 0, 0x00cb, 59, 62, 0, 0x00ab, 61, 63, 0, 0x008f, 61, 32, 0, 0x5b12, 65, 65, 1, 0x4d04, 80, 66, 0,
            0x412c, 81, 67, 0, 0x37d8, 82, 68, 0, 0x2fe8, 83, 69, 0, 0x293c, 84, 70, 0, 0x2379, 86, 71, 0, 0x1edf, 87, 72, 0,
            0x1aa9, 87, 73, 0, 0x174e, 72, 74, 0, 0x1424, 72, 75, 0, 0x119c, 74, 76, 0, 0x0f6b, 74, 77, 0, 0x0d51, 75, 78, 0,
            0x0bb6, 77, 79, 0, 0x0a40, 77, 48, 0, 0x5832, 80, 81, 1, 0x4d1c, 88, 82, 0, 0x438e, 89, 83, 0, 0x3bdd, 90, 84, 0,
            0x34ee, 91, 85, 0, 0x2eae, 92, 86, 0, 0x299a, 93, 87, 0, 0x2516, 86, 71, 0, 0x5570, 88, 89, 1, 0x4ca9, 95, 90, 0,
            0x44d9, 96, 91, 0, 0x3e22, 97, 92, 0, 0x3824, 99, 93, 0, 0x32b4, 99, 94, 0, 0x2e17, 93, 86, 0, 0x56a8, 95, 96, 1,
            0x4f46, 101, 97, 0, 0x47e5, 102, 98, 0, 0x41cf, 103, 99, 0, 0x3c3d, 104, 100, 0, 0x375e, 99, 93, 0, 0x5231, 105, 102, 0,
            0x4c0f, 106, 103, 0, 0x4639, 107, 104, 0, 0x415e, 103, 99, 0, 0x5627, 105, 106, 1, 0x50e7, 108, 107, 0, 0x4b85, 109, 103, 0,
            0x5597, 110, 109, 0, 0x504f, 111, 107, 0, 0x5a10, 110, 111, 1, 0x5522, 112, 109, 0, 0x59eb, 112, 111, 1, 0x5a1d, 113, 113, 0,
        };
        if (t.Length != 4 * JpegMeta.ArithStates) throw new InvalidOperationException("Table D.2 has 113 states and the fixed one.");
        var r = new int[JpegMeta.ArithStates];
        for (int i = 0; i < r.Length; i++) r[i] = (t[4 * i] << 16) | (t[4 * i + 2] << 8) | (t[4 * i + 3] << 7) | t[4 * i + 1];
        return r;
    }

    private Action<Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        int, int, int, int> _firstPass = null!, _refine = null!;

    private readonly Accelerator _accelerator;
    private Task? _kernelsLoad;

    public JpegArithmeticKernels(Accelerator accelerator) => _accelerator = accelerator;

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
            async () => _firstPass = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                int, int, int, int>(FirstPassKernel),
            async () => _refine = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                int, int, int, int>(RefineKernel));
    }

    /// <summary>
    /// Advance <paramref name="segments"/> restart segments from <paramref name="firstSegment"/> on by up to <paramref name="budget"/> MCUs
    /// (round 0 starts them). <paramref name="stats"/> holds <see cref="JpegMeta.ArithStatsStride"/> ints for each of them.
    /// </summary>
    public void DecodeScan(bool refine, ArrayView<byte> file, ArrayView<short> coef, ArrayView<int> meta, ArrayView<int> segs, ArrayView<int> consts,
        ArrayView<int> state, ArrayView<int> stats, int scan, int firstSegment, int segments, int budget, int round)
        => (refine ? _refine : _firstPass)(segments, file, coef, meta, segs, consts, state, stats, scan, firstSegment, budget, round);

    // =================================================================================================================
    // The decoder (T.81 D.2)
    // =================================================================================================================

    /// <summary>The next byte of the segment; zero after its end. Every 0xFF inside is followed by a stuffed zero, anything else ends the data.</summary>
    private static int NextByte(ref JpegArithState e, ArrayView<byte> file)
    {
        int b = 0;
        if (e.Pos < e.End)
        {
            b = file[e.Pos];
            e.Pos++;
            if (b == 0xFF)
            {
                int next = 1;
                if (e.Pos < e.End) next = file[e.Pos];
                if (next == 0)
                {
                    e.Pos++;
                }
                else
                {
                    e.Pos = e.End;
                    b = 0;
                }
            }
        }
        return b;
    }

    /// <summary>One binary decision with the statistics bin at <paramref name="bin"/>.</summary>
    private static int Decode(ref JpegArithState e, ArrayView<byte> file, ArrayView<int> consts, ArrayView<int> stats, int bin)
    {
        bool more = e.A < 0x8000;
        while (more)
        {
            e.Ct--;
            if (e.Ct < 0)
            {
                e.C = (e.C << 8) | NextByte(ref e, file);
                e.Ct += 8;
                if (e.Ct < 0)
                {
                    // the first two bytes fill the register before there is an interval
                    e.Ct++;
                    if (e.Ct == 0) e.A = 0x8000;
                }
            }
            e.A <<= 1;
            more = e.A < 0x8000;
        }

        int s = stats[bin];
        int q = consts[JpegMeta.KArith + (s & 0x7F)];
        int afterLps = (s & 0x80) ^ (q & 0xFF);
        int afterMps = (s & 0x80) ^ ((q >> 8) & 0xFF);
        int qe = q >> 16;
        int bit = s >> 7;
        int a = e.A - qe;
        int split = a << e.Ct;
        if (e.C >= split)
        {
            // the lower part of the interval; the two symbols trade places when it is the larger one
            e.C -= split;
            e.A = qe;
            if (a < qe)
            {
                stats[bin] = afterMps;
            }
            else
            {
                stats[bin] = afterLps;
                bit ^= 1;
            }
        }
        else
        {
            e.A = a;
            if (a < 0x8000)
            {
                if (a < qe)
                {
                    stats[bin] = afterLps;
                    bit ^= 1;
                }
                else
                {
                    stats[bin] = afterMps;
                }
            }
        }
        return bit;
    }

    /// <summary>
    /// The rest of a value whose magnitude category is at least <paramref name="category"/> (Figures F.23 and F.24): more category
    /// decisions from <paramref name="bin"/> on when <paramref name="climb"/>, then the bits below the highest one, all with the bin
    /// 14 after the category's last. Returns the magnitude - 1; <paramref name="category"/> becomes the value of the highest bit.
    /// </summary>
    private static int Magnitude(ref JpegArithState e, ArrayView<byte> file, ArrayView<int> consts, ArrayView<int> stats, int bin, bool climb, ref int category)
    {
        int b = bin;
        int m = category;
        bool up = climb;
        while (up)
        {
            up = Decode(ref e, file, consts, stats, b) != 0;
            if (up)
            {
                m <<= 1;
                if (m == 0x8000)
                {
                    e.Err = (int)JpegError.BadArithmeticCode;
                    up = false;
                }
                else
                {
                    b++;
                }
            }
        }
        int v = m;
        int low = e.Err == 0 ? m >> 1 : 0;
        while (low != 0)
        {
            if (Decode(ref e, file, consts, stats, b + 14) != 0) v |= low;
            low >>= 1;
        }
        category = m;
        return v;
    }

    // =================================================================================================================
    // Blocks
    // =================================================================================================================

    private static int GetDc(ref JpegArithState e, int k)
    {
        int v = e.Dc0;
        if (k == 1) v = e.Dc1;
        if (k == 2) v = e.Dc2;
        if (k == 3) v = e.Dc3;
        return v;
    }

    private static void SetDc(ref JpegArithState e, int k, int v)
    {
        if (k == 0) e.Dc0 = v;
        if (k == 1) e.Dc1 = v;
        if (k == 2) e.Dc2 = v;
        if (k == 3) e.Dc3 = v;
    }

    private static int GetContext(ref JpegArithState e, int k)
    {
        int v = e.Ctx0;
        if (k == 1) v = e.Ctx1;
        if (k == 2) v = e.Ctx2;
        if (k == 3) v = e.Ctx3;
        return v;
    }

    private static void SetContext(ref JpegArithState e, int k, int v)
    {
        if (k == 0) e.Ctx0 = v;
        if (k == 1) e.Ctx1 = v;
        if (k == 2) e.Ctx2 = v;
        if (k == 3) e.Ctx3 = v;
    }

    /// <summary>The DC value of a block, sequential or in its first scan (F.1.4.4.1): the difference to the component's last block.</summary>
    private static void DecodeDc(ref JpegArithState e, ArrayView<byte> file, ArrayView<short> coef, ArrayView<int> consts, ArrayView<int> stats,
        int off, int dcBins, int conditioning, int comp, int al)
    {
        int bin = dcBins + GetContext(ref e, comp);
        int dc = GetDc(ref e, comp);
        int context = 0;
        if (Decode(ref e, file, consts, stats, bin) != 0)
        {
            int sign = Decode(ref e, file, consts, stats, bin + 1);
            bin += 2 + sign;
            int m = Decode(ref e, file, consts, stats, bin);
            bool climb = m != 0;
            int v = Magnitude(ref e, file, consts, stats, climb ? dcBins + 20 : bin, climb, ref m) + 1;
            int lower = (1 << (conditioning & 15)) >> 1;
            int upper = (1 << ((conditioning >> 4) & 15)) >> 1;
            if (m >= lower) context = (m > upper ? 12 : 4) + sign * 4;
            dc = (dc + (sign != 0 ? -v : v)) & 0xFFFF;
        }
        SetContext(ref e, comp, context);
        SetDc(ref e, comp, dc);
        coef[off] = (short)(dc << al);
    }

    /// <summary>The coefficients <paramref name="ss"/> to <paramref name="se"/> of a block, sequential or in their first scan (F.1.4.4.2).</summary>
    private static void DecodeAc(ref JpegArithState e, ArrayView<byte> file, ArrayView<short> coef, ArrayView<int> consts, ArrayView<int> stats,
        int off, int acBins, int fixedBin, int kx, int ss, int se, int al)
    {
        int k = ss;
        bool go = k <= se;
        while (go)
        {
            int bin = acBins + 3 * (k - 1);
            if (Decode(ref e, file, consts, stats, bin) != 0)
            {
                k = 64;                                 // the end of the block
            }
            else
            {
                bool zero = true;
                while (zero)
                {
                    zero = Decode(ref e, file, consts, stats, bin + 1) == 0;
                    if (zero)
                    {
                        bin += 3;
                        k++;
                        if (k > se)
                        {
                            e.Err = (int)JpegError.BadArithmeticCode;
                            zero = false;
                        }
                    }
                }
                if (e.Err == 0)
                {
                    int sign = Decode(ref e, file, consts, stats, fixedBin);
                    bin += 2;
                    int m = Decode(ref e, file, consts, stats, bin);
                    bool climb = false;
                    if (m != 0) climb = Decode(ref e, file, consts, stats, bin) != 0;
                    if (climb)
                    {
                        m = 2;
                        bin = acBins + (k <= kx ? 189 : 217);
                    }
                    int v = Magnitude(ref e, file, consts, stats, bin, climb, ref m) + 1;
                    if (sign != 0) v = -v;
                    if (e.Err == 0) coef[off + consts[JpegMeta.KZigZag + k]] = (short)(v << al);
                }
                k++;
            }
            go = (k <= se) & (e.Err == 0);
        }
    }

    /// <summary>One more bit of the coefficients <paramref name="ss"/> to <paramref name="se"/> of a block (G.1.3.3).</summary>
    private static void RefineAc(ref JpegArithState e, ArrayView<byte> file, ArrayView<short> coef, ArrayView<int> consts, ArrayView<int> stats,
        int off, int acBins, int fixedBin, int ss, int se, int al)
    {
        int p1 = 1 << al;
        // The last coefficient that is not zero so far: the end of the block is only coded after it.
        int last = se;
        bool seek = last > 0;
        while (seek)
        {
            if (coef[off + consts[JpegMeta.KZigZag + last]] != 0) seek = false;
            else last--;
            seek = seek & (last > 0);
        }

        int k = ss;
        bool go = k <= se;
        while (go)
        {
            int bin = acBins + 3 * (k - 1);
            int end = 0;
            if (k > last) end = Decode(ref e, file, consts, stats, bin);
            if (end != 0)
            {
                k = 64;
            }
            else
            {
                bool seeking = true;
                while (seeking)
                {
                    int pos = off + consts[JpegMeta.KZigZag + k];
                    int cur = coef[pos];
                    // a coefficient that is there may grow by this bit; a zero one may become +-1 of it
                    int bit = Decode(ref e, file, consts, stats, cur != 0 ? bin + 2 : bin + 1);
                    if (cur != 0)
                    {
                        if (bit != 0) coef[pos] = (short)(cur < 0 ? cur - p1 : cur + p1);
                        seeking = false;
                    }
                    else if (bit != 0)
                    {
                        coef[pos] = (short)(Decode(ref e, file, consts, stats, fixedBin) != 0 ? -p1 : p1);
                        seeking = false;
                    }
                    else
                    {
                        bin += 3;
                        k++;
                        if (k > se)
                        {
                            e.Err = (int)JpegError.BadArithmeticCode;
                            seeking = false;
                        }
                    }
                }
                k++;
            }
            go = (k <= se) & (e.Err == 0);
        }
    }

    // =================================================================================================================
    // Kernels
    // =================================================================================================================

    /// <summary>Start a segment (round 0: no statistics, no interval) or take up where the last launch stopped. Returns the next MCU.</summary>
    private static int Open(ref JpegArithState e, ArrayView<int> segs, ArrayView<int> state, ArrayView<int> stats, int seg, int statBase, int first, int round)
    {
        int mcu = first;
        if (round == 0)
        {
            e.Pos = segs[2 * seg];
            e.End = segs[2 * seg + 1];
            e.Ct = -16;
            for (int i = 0; i < JpegMeta.ArithStatsStride - 1; i++) stats[statBase + i] = 0;
            stats[statBase + JpegMeta.ArithStatsStride - 1] = JpegMeta.ArithStates - 1;
        }
        else
        {
            int s = seg * JpegMeta.SegStateStride;
            e.Pos = state[s];
            e.End = state[s + 1];
            e.C = state[s + 2];
            e.A = state[s + 3];
            e.Ct = state[s + 4];
            e.Err = state[s + 5];
            e.Dc0 = state[s + 6];
            e.Dc1 = state[s + 7];
            e.Dc2 = state[s + 8];
            e.Dc3 = state[s + 9];
            e.Ctx0 = state[s + 10];
            e.Ctx1 = state[s + 11];
            e.Ctx2 = state[s + 12];
            e.Ctx3 = state[s + 13];
            mcu = state[s + 14];
        }
        return mcu;
    }

    private static void Close(ref JpegArithState e, ArrayView<int> meta, ArrayView<int> state, int seg, int mcu)
    {
        // The first error wins.
        if (e.Err != 0)
        {
            if (meta[JpegMeta.Error] == 0) meta[JpegMeta.Error] = e.Err;
        }
        int s = seg * JpegMeta.SegStateStride;
        state[s] = e.Pos;
        state[s + 1] = e.End;
        state[s + 2] = e.C;
        state[s + 3] = e.A;
        state[s + 4] = e.Ct;
        state[s + 5] = e.Err;
        state[s + 6] = e.Dc0;
        state[s + 7] = e.Dc1;
        state[s + 8] = e.Dc2;
        state[s + 9] = e.Dc3;
        state[s + 10] = e.Ctx0;
        state[s + 11] = e.Ctx1;
        state[s + 12] = e.Ctx2;
        state[s + 13] = e.Ctx3;
        state[s + 14] = mcu;
    }

    private static void FirstPassKernel(
        Index1D index, ArrayView<byte> file, ArrayView<short> coef, ArrayView<int> meta, ArrayView<int> segs, ArrayView<int> consts,
        ArrayView<int> state, ArrayView<int> stats, int scan, int firstSegment, int budget, int round)
    {
        if (meta[JpegMeta.Error] != 0) return;          // (an earlier stage's error: the segment table cannot be trusted)
        int seg = firstSegment + index.X;
        int statBase = index.X * JpegMeta.ArithStatsStride;
        int sb = JpegMeta.Scans + scan * JpegMeta.ScanStride;
        int ns = meta[sb + JpegMeta.ScNs];
        int ss = meta[sb + JpegMeta.ScSs];
        int se = meta[sb + JpegMeta.ScSe];
        int al = meta[sb + JpegMeta.ScAl];
        JpegKernels.SegmentMcus(meta, sb, seg, 8, out int mcusX, out int first, out int last);

        var e = new JpegArithState();
        int mcu = Open(ref e, segs, state, stats, seg, statBase, first, round);
        int stop = mcu + budget;
        if (stop > last) stop = last;
        bool go = (mcu < stop) & (e.Err == 0);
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
                int perLine = meta[cb + JpegMeta.ClBlocksPerLine];
                int coefBase = meta[cb + JpegMeta.ClCoefOffset];
                int tables = meta[sb + JpegMeta.ScTables + k];
                int conditioning = meta[sb + JpegMeta.ScArith + k];
                int blocks = h * v;
                for (int b = 0; b < blocks; b++)
                {
                    int by = b / h;
                    int off = coefBase + ((mcuRow * v + by) * perLine + mcuCol * h + b - by * h) * 64;
                    // A sequential scan has both parts, a progressive one the DC values or a band.
                    if ((ss == 0) & (e.Err == 0))
                        DecodeDc(ref e, file, coef, consts, stats, off, statBase + (tables >> 4) * 64, conditioning & 0xFF, k, al);
                    if ((se != 0) & (e.Err == 0))
                        DecodeAc(ref e, file, coef, consts, stats, off, statBase + 256 + (tables & 15) * 256, statBase + JpegMeta.ArithStatsStride - 1,
                            conditioning >> 8, ss == 0 ? 1 : ss, se, al);
                }
            }
            mcu++;
            go = (mcu < stop) & (e.Err == 0);
        }
        Close(ref e, meta, state, seg, mcu);
    }

    private static void RefineKernel(
        Index1D index, ArrayView<byte> file, ArrayView<short> coef, ArrayView<int> meta, ArrayView<int> segs, ArrayView<int> consts,
        ArrayView<int> state, ArrayView<int> stats, int scan, int firstSegment, int budget, int round)
    {
        if (meta[JpegMeta.Error] != 0) return;
        int seg = firstSegment + index.X;
        int statBase = index.X * JpegMeta.ArithStatsStride;
        int fixedBin = statBase + JpegMeta.ArithStatsStride - 1;
        int sb = JpegMeta.Scans + scan * JpegMeta.ScanStride;
        int ns = meta[sb + JpegMeta.ScNs];
        int ss = meta[sb + JpegMeta.ScSs];
        int se = meta[sb + JpegMeta.ScSe];
        int al = meta[sb + JpegMeta.ScAl];
        JpegKernels.SegmentMcus(meta, sb, seg, 8, out int mcusX, out int first, out int last);

        var e = new JpegArithState();
        int mcu = Open(ref e, segs, state, stats, seg, statBase, first, round);
        int stop = mcu + budget;
        if (stop > last) stop = last;
        bool go = (mcu < stop) & (e.Err == 0);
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
                int perLine = meta[cb + JpegMeta.ClBlocksPerLine];
                int coefBase = meta[cb + JpegMeta.ClCoefOffset];
                int tables = meta[sb + JpegMeta.ScTables + k];
                int blocks = h * v;
                for (int b = 0; b < blocks; b++)
                {
                    int by = b / h;
                    int off = coefBase + ((mcuRow * v + by) * perLine + mcuCol * h + b - by * h) * 64;
                    if (ss == 0)
                    {
                        // the next bit of the DC value, with a fixed probability of one half
                        if (Decode(ref e, file, consts, stats, fixedBin) != 0) coef[off] = (short)(coef[off] | (1 << al));
                    }
                    else if (e.Err == 0)
                    {
                        RefineAc(ref e, file, coef, consts, stats, off, statBase + 256 + (tables & 15) * 256, fixedBin, ss, se, al);
                    }
                }
            }
            mcu++;
            go = (mcu < stop) & (e.Err == 0);
        }
        Close(ref e, meta, state, seg, mcu);
    }
}

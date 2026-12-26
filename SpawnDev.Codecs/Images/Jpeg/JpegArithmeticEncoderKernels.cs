// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Arithmetic coding of JPEG scans (SOF9 sequential, SOF10 progressive): the QM coder of T.81 Annex D with the statistical
// models of F.1.4 and G.1.3, after libjpeg-turbo's jcarith.c (Guido Vollbeding; IJG licence, see NOTICE.md). The files are the
// same byte for byte, the trailing zero bytes left out included.
//
//   Scan  (1 thread / restart segment, chunked)  every kind of scan: sequential, first scans and refinements.
//
// A block is a chain of binary decisions, each with a statistics bin that depends on the ones before. The kernel walks that chain
// as a machine with one state for each kind of decision and makes one decision a round: the coder itself, which every backend
// inlines wherever it is called, is there once.

using System.Numerics;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>State of the arithmetic encoder of one restart segment.</summary>
internal struct JpegArithEncoderState
{
    /// <summary>Bytes written.</summary>
    public int Pos;
    /// <summary>Base of the coding interval, with the bits not written yet.</summary>
    public uint C;
    /// <summary>Size of the coding interval.</summary>
    public int A;
    /// <summary>Shifts until the next byte is complete.</summary>
    public int Ct;
    /// <summary>The byte before the pending ones, which a carry can still reach (-1: none).</summary>
    public int Buffer;
    /// <summary>Pending 0xFF bytes: a carry turns them into zeros.</summary>
    public int Stacked;
    /// <summary>Pending zero bytes: written when anything else follows.</summary>
    public int Zeros;
    /// <summary>1 = the output is full.</summary>
    public int Err;
    /// <summary>The last DC value of each component of the scan (in a DC refinement: its bit).</summary>
    public int Dc0, Dc1, Dc2, Dc3;
    /// <summary>Conditioning category of each component's last DC difference.</summary>
    public int Ctx0, Ctx1, Ctx2, Ctx3;
}

/// <summary>Loads and launches the kernel that writes arithmetic-coded scans.</summary>
internal sealed class JpegArithmeticEncoderKernels
{
    /// <summary>Restart segments one launch codes side by side (each has its statistics).</summary>
    public const int SegmentsPerBatch = 2048;

    /// <summary>Ints of statistics of a segment: 2 DC tables of 64 bins, 2 AC tables of 256, and the bin that stays at one half.</summary>
    public const int StatsStride = 2 * 64 + 2 * 256 + 8;

    private const int AcBins = 128, FixedBin = 640;

    // what the next decision is about
    private const int DcZero = 0, DcSign = 1, MagnitudeFirst = 2, MagnitudeMore = 3, LowBits = 4, EndOfBlock = 5, Coefficient = 6, AcSign = 7, DcBit = 8, Done = 9;

    private Action<Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _scan = null!;

    private readonly Accelerator _accelerator;
    private Task? _kernelsLoad;

    public JpegArithmeticEncoderKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load the kernel once.</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
        => _scan = await _accelerator.LoadAutoGroupedStreamKernelAsync<
            Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(ScanKernel);

    /// <summary>
    /// Advance <paramref name="segments"/> restart segments of a scan from <paramref name="firstSegment"/> on by up to <paramref name="budget"/> MCUs (round 0
    /// starts them). <paramref name="stats"/> holds <see cref="StatsStride"/> ints for each of them.
    /// </summary>
    public void Scan(ArrayView<short> coefs, ArrayView<byte> dst, ArrayView<int> meta, ArrayView<int> consts, ArrayView<int> state, ArrayView<int> stats,
        int scan, int firstSegment, int segments, int budget, int round)
        => _scan(segments, coefs, dst, meta, consts, state, stats, scan, firstSegment, budget, round);

    // =================================================================================================================
    // The coder (T.81 D.1)
    // =================================================================================================================

    /// <summary>Write the byte that waited (one more when there is a <paramref name="carry"/>) and what is stacked behind it, each 0xFF with a zero after it.</summary>
    private static void Flush(ref JpegArithEncoderState e, ArrayView<byte> dst, int slotBase, bool carry)
    {
        int lead = e.Buffer;
        int ones = e.Stacked;
        if (carry)
        {
            if (lead >= 0) lead++;
            ones = 0;
        }
        else if (lead == 0)
        {
            e.Zeros++;
            lead = -1;
        }
        int p = slotBase + e.Pos;
        if ((lead >= 0) | (ones > 0))
        {
            for (int i = 0; i < e.Zeros; i++) dst[p + i] = 0;
            p += e.Zeros;
            e.Zeros = 0;
        }
        if (lead >= 0)
        {
            dst[p] = (byte)lead;
            p++;
            if (lead == 0xFF)
            {
                dst[p] = 0;
                p++;
            }
        }
        for (int i = 0; i < ones; i++)
        {
            dst[p] = 0xFF;
            dst[p + 1] = 0;
            p += 2;
        }
        if (carry) e.Zeros += e.Stacked;       // the carry went through the stacked 0xFF bytes
        e.Stacked = 0;
        e.Pos = p - slotBase;
    }

    /// <summary>One binary decision with the statistics bin at <paramref name="bin"/>.</summary>
    private static void Encode(ref JpegArithEncoderState e, ArrayView<byte> dst, int slotBase, ArrayView<int> consts, ArrayView<int> stats, int bin, int bit)
    {
        int s = stats[bin];
        int q = consts[JpegEncMeta.KArith + (s & 0x7F)];
        int qe = q >> 16;
        int a = e.A - qe;
        bool probable = bit == (s >> 7);
        bool renormalize = !probable | (a < 0x8000);
        if (renormalize)
        {
            // the more probable symbol has the lower part of the interval; the two trade places when it is the smaller one
            bool upper = probable ? a < qe : a >= qe;
            if (upper)
            {
                e.C += (uint)a;
                a = qe;
            }
            stats[bin] = (s & 0x80) ^ (probable ? (q >> 8) & 0xFF : q & 0xFF);
            int shift = BitOperations.LeadingZeroCount((uint)a) - 16;
            a <<= shift;
            while (shift > 0)
            {
                int now = shift;
                if (now > e.Ct) now = e.Ct;
                e.C <<= now;
                e.Ct -= now;
                shift -= now;
                if (e.Ct == 0)
                {
                    int next = (int)(e.C >> 19);
                    if (next == 0xFF)
                    {
                        e.Stacked++;
                    }
                    else
                    {
                        Flush(ref e, dst, slotBase, next > 0xFF);
                        e.Buffer = next & 0xFF;
                    }
                    e.C &= 0x7FFFF;
                    e.Ct = 8;
                }
            }
        }
        e.A = a;
    }

    /// <summary>The end of a segment (D.1.8): the value in the interval with the most zero bits at its end; zero bytes at the end are left out.</summary>
    private static void Finish(ref JpegArithEncoderState e, ArrayView<byte> dst, int slotBase)
    {
        uint t = ((uint)(e.A - 1) + e.C) & 0xFFFF0000u;
        uint c = t < e.C ? t + 0x8000u : t;
        c <<= e.Ct;
        Flush(ref e, dst, slotBase, (c & 0xF8000000u) != 0);
        if ((c & 0x7FFF800u) != 0)
        {
            int p = slotBase + e.Pos;
            for (int i = 0; i < e.Zeros; i++) dst[p + i] = 0;
            p += e.Zeros;
            int last = (c & 0x7F800u) != 0 ? 2 : 1;
            for (int i = 0; i < last; i++)
            {
                int b = (int)(c >> (19 - 8 * i)) & 0xFF;
                dst[p] = (byte)b;
                p++;
                if (b == 0xFF)
                {
                    dst[p] = 0;
                    p++;
                }
            }
            e.Pos = p - slotBase;
        }
        e.Zeros = 0;
    }

    // =================================================================================================================
    // The scan
    // =================================================================================================================

    private static int GetDc(ref JpegArithEncoderState e, int k)
    {
        int v = e.Dc0;
        if (k == 1) v = e.Dc1;
        if (k == 2) v = e.Dc2;
        if (k == 3) v = e.Dc3;
        return v;
    }

    private static void SetDc(ref JpegArithEncoderState e, int k, int v)
    {
        if (k == 0) e.Dc0 = v;
        if (k == 1) e.Dc1 = v;
        if (k == 2) e.Dc2 = v;
        if (k == 3) e.Dc3 = v;
    }

    private static int GetContext(ref JpegArithEncoderState e, int k)
    {
        int v = e.Ctx0;
        if (k == 1) v = e.Ctx1;
        if (k == 2) v = e.Ctx2;
        if (k == 3) v = e.Ctx3;
        return v;
    }

    private static void SetContext(ref JpegArithEncoderState e, int k, int v)
    {
        if (k == 0) e.Ctx0 = v;
        if (k == 1) e.Ctx1 = v;
        if (k == 2) e.Ctx2 = v;
        if (k == 3) e.Ctx3 = v;
    }

    private static int Abs(int v) => v < 0 ? -v : v;

    /// <summary>All decisions of one block. <paramref name="kind"/>: see <see cref="JpegEncMeta.SKind"/>; <paramref name="inside"/> is false for the blocks that only fill the last MCUs.</summary>
    private static void Block(ref JpegArithEncoderState e, ArrayView<byte> dst, int slotBase, ArrayView<short> coefs, ArrayView<int> consts, ArrayView<int> stats,
        int off, bool inside, int kind, int comp, int dcBins, int acBins, int fixedBin, int conditioning, int ss, int se, int ah, int al)
    {
        int phase = EndOfBlock;
        int diff = 0;
        int dcBit = 0;
        bool hasAc = (kind == 0) | (kind >= 3);
        if (kind <= 1)
        {
            // a block outside the picture repeats the DC value before it
            int dc = GetDc(ref e, comp);
            if (inside)
            {
                int now = coefs[off] >> al;
                diff = now - dc;
                SetDc(ref e, comp, now);
            }
            phase = DcZero;
        }
        else if (kind == 2)
        {
            dcBit = GetDc(ref e, comp);
            if (inside) dcBit = (coefs[off] >> al) & 1;
            SetDc(ref e, comp, dcBit);
            phase = DcBit;
        }

        // the last coefficient that is not zero in this scan, and the last one that was not in the scan before
        int k = ss > 0 ? ss : 1;
        int end = 0;
        int endBefore = 0;
        if (hasAc & inside)
        {
            for (int i = k; i <= se; i++)
            {
                int t = Abs(coefs[off + i]);
                if ((t >> al) != 0) end = i;
                if ((kind == 4) & ((t >> ah) != 0)) endBefore = i;
            }
        }

        bool dcPart = kind <= 1;
        int st = 0;          // the bin of the magnitude decisions
        int climb = 0;       // where they go on
        int v = 0;           // magnitude - 1
        int rest = 0;
        int m = 0;           // the highest bit of v
        int sign = 0;
        while (phase != Done)
        {
            int bin = 0;
            int bit = 0;
            bool decide = true;
            bool closed = false;
            if (phase == DcZero)
            {
                st = dcBins + GetContext(ref e, comp);
                bin = st;
                if (diff == 0)
                {
                    SetContext(ref e, comp, 0);
                    dcPart = false;
                    phase = hasAc ? EndOfBlock : Done;
                }
                else
                {
                    bit = 1;
                    phase = DcSign;
                }
            }
            else if (phase == DcSign)
            {
                sign = diff < 0 ? 1 : 0;
                bin = st + 1;
                bit = sign;
                st += 2 + sign;
                v = Abs(diff) - 1;
                climb = dcBins + 20;
                phase = MagnitudeFirst;
            }
            else if (phase == MagnitudeFirst)
            {
                bin = st;
                m = 0;
                rest = v;
                if (v != 0)
                {
                    bit = 1;
                    m = 1;
                    if (dcPart) st = climb;
                    phase = MagnitudeMore;
                }
                else
                {
                    closed = true;
                }
            }
            else if (phase == MagnitudeMore)
            {
                bin = st;
                rest >>= 1;
                if (rest != 0)
                {
                    bit = 1;
                    m <<= 1;
                    // the AC bins of the second decision are those of the first; from the third on both kinds have bins of their own
                    if (dcPart | (m > 2)) st++;
                    else st = climb;
                }
                else
                {
                    closed = true;
                }
            }
            else if (phase == LowBits)
            {
                bin = st;
                bit = (m & v) != 0 ? 1 : 0;
                m >>= 1;
            }
            else if (phase == EndOfBlock)
            {
                bin = acBins + 3 * (k - 1);
                if (k > se)
                {
                    decide = false;
                    phase = Done;
                }
                else if (k > end)
                {
                    bit = 1;
                    phase = Done;
                }
                else
                {
                    decide = k > endBefore;
                    phase = Coefficient;
                }
            }
            else if (phase == Coefficient)
            {
                int c = coefs[off + k];
                int t = Abs(c) >> al;
                bin = acBins + 3 * (k - 1) + 1;
                if (t == 0)
                {
                    k++;
                }
                else if ((kind == 4) & (t > 1))
                {
                    bin++;
                    bit = t & 1;
                    k++;
                    phase = EndOfBlock;
                }
                else
                {
                    bit = 1;
                    st = bin + 1;
                    v = t - 1;
                    sign = c < 0 ? 1 : 0;
                    phase = AcSign;
                }
            }
            else if (phase == AcSign)
            {
                bin = fixedBin;
                bit = sign;
                climb = acBins + (k <= (conditioning >> 8) ? 189 : 217);
                phase = MagnitudeFirst;
                if (kind == 4)
                {
                    k++;
                    phase = EndOfBlock;
                }
            }
            else
            {
                bin = fixedBin;
                bit = dcBit;
                phase = Done;
            }

            if (closed)
            {
                // the category is known: the DC context for the next block, then the bits below the highest one
                if (dcPart)
                {
                    int lower = (1 << (conditioning & 15)) >> 1;
                    int upper = (1 << ((conditioning >> 4) & 15)) >> 1;
                    int context = 0;
                    if (m >= lower) context = (m > upper ? 12 : 4) + sign * 4;
                    SetContext(ref e, comp, context);
                }
                st += 14;
                m >>= 1;
                phase = LowBits;
            }
            if ((phase == LowBits) & (m == 0))
            {
                phase = EndOfBlock;
                if (dcPart)
                {
                    if (!hasAc) phase = Done;
                }
                else
                {
                    k++;
                }
                dcPart = false;
            }
            if (decide) Encode(ref e, dst, slotBase, consts, stats, bin, bit);
        }
    }

    private static void ScanKernel(Index1D index, ArrayView<short> coefs, ArrayView<byte> dst, ArrayView<int> meta, ArrayView<int> consts,
        ArrayView<int> state, ArrayView<int> stats, int scan, int firstSegment, int budget, int round)
    {
        int seg = firstSegment + index.X;
        int bins = index.X * StatsStride;
        int sb = JpegEncMeta.Scans + scan * JpegEncMeta.ScanStride;
        int kind = meta[sb + JpegEncMeta.SKind];
        int ns = meta[sb + JpegEncMeta.SNs];
        int ss = meta[sb + JpegEncMeta.SSs];
        int se = meta[sb + JpegEncMeta.SSe];
        int ah = meta[sb + JpegEncMeta.SAh];
        int al = meta[sb + JpegEncMeta.SAl];
        int total = meta[sb + JpegEncMeta.STotalMcus];
        int mcusX = meta[sb + JpegEncMeta.SMcusX];
        int ri = meta[sb + JpegEncMeta.SRestart];
        int slot = meta[JpegEncMeta.SlotSize];
        int slotBase = meta[JpegEncMeta.DstBase] + seg * slot;
        int first = 0;
        int last = total;
        if (ri > 0)
        {
            first = seg * ri;
            last = first + ri;
            if (last > total) last = total;
        }

        var e = new JpegArithEncoderState();
        int mcu = first;
        int sbase = seg * JpegEncMeta.StateStride;
        if (round == 0)
        {
            for (int i = 0; i < StatsStride; i++) stats[bins + i] = 0;
            stats[bins + FixedBin] = JpegMeta.ArithStates - 1;
            e.A = 0x10000;
            e.Ct = 11;
            e.Buffer = -1;
        }
        else
        {
            e.Pos = state[sbase + 0];
            e.C = (uint)state[sbase + 1];
            e.A = state[sbase + 2];
            e.Ct = state[sbase + 3];
            e.Buffer = state[sbase + 4];
            e.Stacked = state[sbase + 5];
            e.Err = state[sbase + 6];
            mcu = state[sbase + 7];
            e.Zeros = state[sbase + 8];
            e.Dc0 = state[sbase + 11];
            e.Dc1 = state[sbase + 12];
            e.Dc2 = state[sbase + 13];
            e.Dc3 = state[sbase + 14];
            e.Ctx0 = state[sbase + 15];
            e.Ctx1 = state[sbase + 16];
            e.Ctx2 = state[sbase + 17];
            e.Ctx3 = state[sbase + 18];
        }

        int stop = mcu + budget;
        if (stop > last) stop = last;
        int mcuBytes = meta[sb + JpegEncMeta.SBlocksPerMcu] * meta[sb + JpegEncMeta.SBlockBytes];
        bool go = (mcu < stop) & (e.Err == 0);
        while (go)
        {
            if (e.Pos + e.Zeros + 2 * e.Stacked + mcuBytes + 16 > slot)
            {
                e.Err = 1;
            }
            else
            {
                int mcuRow = mcu / mcusX;
                int mcuCol = mcu - mcuRow * mcusX;
                for (int c = 0; c < ns; c++)
                {
                    int cb = JpegEncMeta.Comp + meta[sb + JpegEncMeta.SComp + c] * JpegEncMeta.CompStride;
                    int h = 1;
                    int v = 1;
                    if (ns > 1)
                    {
                        h = meta[cb + JpegEncMeta.CH];
                        v = meta[cb + JpegEncMeta.CV];
                    }
                    int wib = meta[cb + JpegEncMeta.CWidthInBlocks];
                    int hib = meta[cb + JpegEncMeta.CHeightInBlocks];
                    int table = meta[cb + JpegEncMeta.CDcTbl];
                    int blocks = h * v;
                    for (int b = 0; b < blocks; b++)
                    {
                        int row = mcuRow * v + b / h;
                        int col = mcuCol * h + b % h;
                        bool inside = (row < hib) & (col < wib);
                        int off = meta[cb + JpegEncMeta.CCoefOffset] + (row * wib + col) * 64;
                        Block(ref e, dst, slotBase, coefs, consts, stats, off, inside, kind, c, bins + 64 * table, bins + AcBins + 256 * table, bins + FixedBin,
                            consts[JpegEncMeta.KConditioning + table], ss, se, ah, al);
                    }
                }
                mcu++;
            }
            go = (mcu < stop) & (e.Err == 0);
        }

        if ((mcu >= last) & (e.Err == 0) & (e.A != 0))
        {
            Finish(ref e, dst, slotBase);
            e.A = 0;                                     // finished: a further round leaves the segment alone
        }
        if (e.Err != 0) meta[JpegEncMeta.Error] = e.Err;

        state[sbase + 0] = e.Pos;
        state[sbase + 1] = (int)e.C;
        state[sbase + 2] = e.A;
        state[sbase + 3] = e.Ct;
        state[sbase + 4] = e.Buffer;
        state[sbase + 5] = e.Stacked;
        state[sbase + 6] = e.Err;
        state[sbase + 7] = mcu;
        state[sbase + 8] = e.Zeros;
        state[sbase + 9] = e.Pos;                        // the segment's length once complete
        state[sbase + 11] = e.Dc0;
        state[sbase + 12] = e.Dc1;
        state[sbase + 13] = e.Dc2;
        state[sbase + 14] = e.Dc3;
        state[sbase + 15] = e.Ctx0;
        state[sbase + 16] = e.Ctx1;
        state[sbase + 17] = e.Ctx2;
        state[sbase + 18] = e.Ctx3;
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// The AV1 encoder's loop restoration search (Av1RestorationGpu). Every restoration unit (a square of the frame, per plane) gets a Wiener
// filter and a self-guided filter fitted to its source by least squares; both are then really applied with the decoder's own filter
// (Av1LoopRestoration.LrKernel), and the cheaper of none, Wiener and self-guided in error plus lambda times bits stays.
// All sums and solutions are integers, so every accelerator picks the same filters.
//
// The units and what each one's parameters are coded against live behind the frame's constants (the decoder's state layout:
// Av1FrameMeta.LrUnitsAt, Av1LrUnit records), because the symbol pass has no binding to spare on WebGPU.

using ILGPU;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

internal static class Av1RestorationEncodeKernels
{
    /// <summary>Ints of a unit's candidates: its Wiener filter, then its self-guided one, each as an <see cref="Av1LrUnit"/> record.</summary>
    public const int CandidateStride = 2 * Av1LrUnit.Stride;

    /// <summary>Longs of a row thread's sums.</summary>
    public const int Sums = 9;

    /// <summary>
    /// The frame's constants with its restoration units behind them: per plane the units' records, then as many records of what each unit
    /// is coded against. Luma units are <paramref name="unitSize"/> pixels wide and high (<see cref="UnitSize"/>), chroma units half that (the same area), or as large where chroma has fewer samples across only (4:2:2) or as many (4:4:4).
    /// </summary>
    public static int[] AddUnits(int[] constants, Av1FrameSeqEncodeParams p, int unitSize)
    {
        const int meta = Av1InterEncodeKernels.MetaAt;
        int at = constants.Length, units = 0;
        constants[meta + Av1FrameMeta.UpscaledWidth] = p.Width;
        for (int plane = 0; plane < 3; plane++)
        {
            int s = unitSize >> Av1InterEncodeKernels.SsY(p, plane);
            var (cols, rows) = Grid(p, plane, unitSize);
            constants[meta + Av1FrameMeta.LrUnitSize + plane] = s;
            constants[meta + Av1FrameMeta.LrUnitCols + plane] = cols;
            constants[meta + Av1FrameMeta.LrUnitRows + plane] = rows;
            constants[meta + Av1FrameMeta.LrUnitsAt + plane] = at + units * Av1LrUnit.Stride;
            units += cols * rows;
        }
        var all = new int[at + 2 * units * Av1LrUnit.Stride];
        constants.CopyTo(all, 0);
        return all;
    }

    /// <summary>A luma unit's width and height: <paramref name="wanted"/> (64, 128 or 256), or for 0 one by the picture: 128, 256 above 640x480.</summary>
    public static int UnitSize(Av1FrameSeqEncodeParams p, int wanted)
        => wanted is 64 or 128 or 256 ? wanted
            : wanted == 0 ? ((long)p.Width * p.Height > 640 * 480 ? 256 : 128)
            : throw new ArgumentOutOfRangeException(nameof(wanted), wanted, "A restoration unit is 64, 128 or 256 pixels wide.");

    /// <summary>A plane's units across and down (av1_lr_count_units: the last one takes a rest of less than half a unit).</summary>
    private static (int Cols, int Rows) Grid(Av1FrameSeqEncodeParams p, int plane, int unitSize)
    {
        int s = unitSize >> Av1InterEncodeKernels.SsY(p, plane), w = plane == 0 ? p.Width : p.ChromaWidth, h = plane == 0 ? p.Height : p.ChromaHeight;
        return (Math.Max((w + s / 2) / s, 1), Math.Max((h + s / 2) / s, 1));
    }

    /// <summary>The units and row threads of all planes with luma units of <paramref name="unitSize"/>.</summary>
    public static (int Units, int Rows) Counts(Av1FrameSeqEncodeParams p, int unitSize)
    {
        int units = 0, threads = 0;
        for (int plane = 0; plane < 3; plane++)
        {
            var (cols, rows) = Grid(p, plane, unitSize);
            units += cols * rows;
            threads += cols * (plane == 0 ? p.Height : p.ChromaHeight);
        }
        return (units, threads);
    }

    /// <summary>Units of the planes before <paramref name="plane"/> (3: of all).</summary>
    public static int UnitsBefore(ArrayView<int> st, int plane)
    {
        int n = 0;
        for (int p = 0; p < plane; p++) n += st[Av1FrameMeta.LrUnitCols + p] * st[Av1FrameMeta.LrUnitRows + p];
        return n;
    }

    /// <summary>From a unit's record to the record of what it is coded against.</summary>
    public static int ReferenceShift(ArrayView<int> st) => UnitsBefore(st, 3) * Av1LrUnit.Stride;

    private static int PlaneWidth(ArrayView<int> st, int plane) => plane == 0 ? st[Av1FrameMeta.UpscaledWidth] : (st[Av1FrameMeta.UpscaledWidth] + st[Av1FrameMeta.SsX]) >> st[Av1FrameMeta.SsX];
    private static int PlaneHeight(ArrayView<int> st, int plane) => plane == 0 ? st[Av1FrameMeta.FrameHeight] : (st[Av1FrameMeta.FrameHeight] + st[Av1FrameMeta.SsY]) >> st[Av1FrameMeta.SsY];

    /// <summary>Row threads (a thread for every row of every plane in every unit column) of the planes before <paramref name="plane"/>.</summary>
    private static int RowsBefore(ArrayView<int> st, int plane)
    {
        int n = 0;
        for (int p = 0; p < plane; p++) n += PlaneHeight(st, p) * st[Av1FrameMeta.LrUnitCols + p];
        return n;
    }

    /// <summary>What a row thread works on: a plane's row inside one unit, and the stripe the filters see around it.</summary>
    private struct Row
    {
        public int Plane, Y, X0, X1, Unit, Width, Height, At, Stride, Top, Bottom, SourceAt;
    }

    private static Row RowOf(ArrayView<int> st, int i, Av1FrameSeqEncodeParams p)
    {
        Row r = default;
        for (int k = 1; k < 3; k++)
            if (i >= RowsBefore(st, k)) r.Plane = k;
        i -= RowsBefore(st, r.Plane);
        int cols = st[Av1FrameMeta.LrUnitCols + r.Plane], rows = st[Av1FrameMeta.LrUnitRows + r.Plane], size = st[Av1FrameMeta.LrUnitSize + r.Plane];
        int ss = r.Plane > 0 ? st[Av1FrameMeta.SsY] : 0, off = 8 >> ss, stripe = 64 >> ss;
        r.Width = PlaneWidth(st, r.Plane);
        r.Height = PlaneHeight(st, r.Plane);
        r.Y = i / cols;
        int col = i - r.Y * cols, row = (r.Y + off) / size;
        row = row < rows - 1 ? row : rows - 1;
        r.X0 = col * size;
        r.X1 = col == cols - 1 ? r.Width : r.X0 + size;
        r.Unit = UnitsBefore(st, r.Plane) + row * cols + col;
        // the processing stripe, as Av1LoopRestoration.LrKernel has it
        int s = (r.Y + off) / stripe, top = s * stripe - off, bottom = top + stripe;
        r.Top = top < 0 ? 0 : top;
        r.Bottom = bottom < r.Height ? bottom : r.Height;
        r.At = st[Av1FrameMeta.PlaneAt + r.Plane];
        r.Stride = st[Av1FrameMeta.PlaneStride + r.Plane];
        r.SourceAt = (r.Plane == 0 ? p.YPlaneOff : r.Plane == 1 ? p.UPlaneOff : p.VPlaneOff) + r.Y * r.Width;
        return r;
    }

    /// <summary>A unit's plane, its row threads' first index and step, and their number.</summary>
    private static int UnitRows(ArrayView<int> st, int unit, out int plane, out int first, out int step)
    {
        plane = 0;
        for (int k = 1; k < 3; k++)
            if (unit >= UnitsBefore(st, k)) plane = k;
        int index = unit - UnitsBefore(st, plane);
        int cols = st[Av1FrameMeta.LrUnitCols + plane], rows = st[Av1FrameMeta.LrUnitRows + plane], size = st[Av1FrameMeta.LrUnitSize + plane];
        int row = index / cols, off = plane > 0 ? 8 >> st[Av1FrameMeta.SsY] : 8;
        int y0 = row == 0 ? 0 : row * size - off, y1 = row == rows - 1 ? PlaneHeight(st, plane) : (row + 1) * size - off;
        first = RowsBefore(st, plane) + y0 * cols + index - row * cols;
        step = cols;
        return y1 - y0;
    }

    /// <summary>
    /// Wiener statistics of a row in a unit. The filter is a vertical one after a horizontal one, each of three free taps: with one of them fixed
    /// (its taps in <paramref name="cand"/>), the best other one is a linear least squares problem. Even passes fix the horizontal filter and
    /// collect for the vertical one, odd passes the other way round. <paramref name="sums"/>: the 6 products of the three unknowns' samples, then
    /// their 3 products with the error (samples in eighths).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void WienerRowKernel(Index1D i, ArrayView<int> src, ArrayView<int> deb, ArrayView<int> source, ArrayView<int> st, ArrayView<int> cand,
        ArrayView<long> sums, Av1FrameSeqEncodeParams p, int pass)
    {
        var r = RowOf(st, i, p);
        bool across = (pass & 1) != 0;   // the horizontal filter is the unknown
        int f = r.Unit * CandidateStride + (across ? Av1LrUnit.V0 : Av1LrUnit.H0);
        int f0 = cand[f], f1 = cand[f + 1], f2 = cand[f + 2], f3 = 128 - 2 * (f0 + f1 + f2);
        long a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0, b0 = 0, b1 = 0, b2 = 0;
        int less = p.BitDepth > 10 ? 2 : 0;   // 12 bits: samples in halves, so that the products fit
        for (int x = r.X0; x < r.X1; x++)
        {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = -3; j <= 3; j++)
            {
                int sum = 0;
                for (int k = -3; k <= 3; k++)
                {
                    int far = k < 0 ? -k : k, tap = far == 3 ? f0 : far == 2 ? f1 : far == 1 ? f2 : f3;
                    sum += tap * Av1LoopRestoration.S(src, deb, r.At, r.Stride, r.Width, r.Height, r.Top, r.Bottom, x + (across ? j : k), r.Y + (across ? k : j));
                }
                int t = (sum + (1 << (3 + less))) >> (4 + less), out3 = j < 0 ? -j : j;
                s0 += out3 == 3 ? t : 0;
                s1 += out3 == 2 ? t : 0;
                s2 += out3 == 1 ? t : 0;
                s3 += out3 == 0 ? t : 0;
            }
            // a tap adds its two samples and takes them from the middle one (the taps' sum stays 1)
            s0 -= 2 * s3; s1 -= 2 * s3; s2 -= 2 * s3;
            int e = (source[r.SourceAt + x] << (3 - less)) - s3;
            a00 += s0 * s0; a01 += s0 * s1; a02 += s0 * s2;
            a11 += s1 * s1; a12 += s1 * s2; a22 += s2 * s2;
            b0 += s0 * e; b1 += s1 * e; b2 += s2 * e;
        }
        long at = (long)(int)i * Sums;
        sums[at] = a00; sums[at + 1] = a01; sums[at + 2] = a02; sums[at + 3] = a11; sums[at + 4] = a12; sums[at + 5] = a22;
        sums[at + 6] = b0; sums[at + 7] = b1; sums[at + 8] = b2;
    }

    private static long Abs(long v) => v < 0 ? -v : v;

    /// <summary>128 * <paramref name="num"/> / <paramref name="det"/>, rounded, from <paramref name="min"/> to <paramref name="max"/>; 0 where the problem has no solution.</summary>
    private static int Quotient(long num, long det, int min, int max)
    {
        long d = det >> 7;
        if (d <= 0) return 0;
        long half = d >> 1, q = (num + (num < 0 ? -half : half)) / d;
        return q < min ? min : q > max ? max : (int)q;
    }

    /// <summary>A unit's three taps from its rows' sums (<see cref="WienerRowKernel"/>, the same <paramref name="pass"/>), into its Wiener candidate.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void WienerSolveKernel(Index1D unit, ArrayView<int> st, ArrayView<int> tab, ArrayView<int> cand, ArrayView<long> sums, int pass)
    {
        int rows = UnitRows(st, unit, out int plane, out int first, out int step);
        long a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0, b0 = 0, b1 = 0, b2 = 0;
        for (int y = 0; y < rows; y++)
        {
            long at = (long)(first + y * step) * Sums;
            a00 += sums[at]; a01 += sums[at + 1]; a02 += sums[at + 2]; a11 += sums[at + 3]; a12 += sums[at + 4]; a22 += sums[at + 5];
            b0 += sums[at + 6]; b1 += sums[at + 7]; b2 += sums[at + 8];
        }
        // under 2^19 each, so the determinants (three products of three) fit in 63 bits
        long largest = a00 > a11 ? a00 : a11;
        largest = largest > a22 ? largest : a22;
        largest = largest > Abs(b0) ? largest : Abs(b0);
        largest = largest > Abs(b1) ? largest : Abs(b1);
        largest = largest > Abs(b2) ? largest : Abs(b2);
        int shift = 0;
        while ((largest >> shift) >= 1L << 19) shift++;
        a00 >>= shift; a01 >>= shift; a02 >>= shift; a11 >>= shift; a12 >>= shift; a22 >>= shift;
        b0 >>= shift; b1 >>= shift; b2 >>= shift;
        // chroma has five taps: the outermost pair is 0
        if (plane > 0) { a00 = 1; a01 = 0; a02 = 0; b0 = 0; }
        // a little weight on small taps: a flat unit has no solution of its own
        a00 += (a00 >> 10) + 1; a11 += (a11 >> 10) + 1; a22 += (a22 >> 10) + 1;
        long m0 = a11 * a22 - a12 * a12, m1 = a01 * a22 - a12 * a02, m2 = a01 * a12 - a11 * a02;
        long det = a00 * m0 - a01 * m1 + a02 * m2;
        long n0 = b1 * a22 - a12 * b2, n1 = b1 * a12 - a11 * b2, n2 = a01 * b2 - b1 * a02;
        int c = unit * CandidateStride, to = c + ((pass & 1) != 0 ? Av1LrUnit.H0 : Av1LrUnit.V0);
        const int taps = Av1Tables.LrConsts;   // per tap: least, most, code parameter, middle
        cand[c + Av1LrUnit.Type] = 1;
        cand[to] = plane > 0 ? 0 : Quotient(b0 * m0 - a01 * n0 + a02 * n1, det, tab[taps], tab[taps + 1]);
        cand[to + 1] = Quotient(a00 * n0 - b0 * m1 + a02 * n2, det, tab[taps + 4], tab[taps + 5]);
        cand[to + 2] = Quotient(b0 * m2 - a00 * n1 - a01 * n2, det, tab[taps + 8], tab[taps + 9]);
    }

    /// <summary>
    /// Self-guided statistics of a row in a unit for parameter set <paramref name="ep"/>: the products of its two filters' differences to the frame
    /// (<see cref="Av1LoopRestoration.SgrFilters"/>), 3, and theirs with the source's difference, 2 (samples in sixteenths).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SelfGuidedRowKernel(Index1D i, ArrayView<int> src, ArrayView<int> deb, ArrayView<int> source, ArrayView<int> st, ArrayView<int> tab,
        ArrayView<long> sums, Av1FrameSeqEncodeParams p, int ep)
    {
        var r = RowOf(st, i, p);
        long h00 = 0, h01 = 0, h11 = 0, c0 = 0, c1 = 0;
        int less = p.BitDepth > 10 ? 2 : 0;   // 12 bits: samples in quarters, so that the products fit
        for (int x = r.X0; x < r.X1; x++)
        {
            int u = Av1LoopRestoration.SgrFilters(src, deb, r.At, r.Stride, r.Width, r.Height, r.Top, r.Bottom, x, r.Y, tab, ep, p.BitDepth, out int f0, out int f1);
            int e = ((source[r.SourceAt + x] << 4) - u) >> less;
            f0 >>= less;
            f1 >>= less;
            h00 += f0 * f0; h01 += f0 * f1; h11 += f1 * f1;
            c0 += f0 * e; c1 += f1 * e;
        }
        long at = (long)(int)i * Sums;
        sums[at] = h00; sums[at + 1] = h01; sums[at + 2] = h11; sums[at + 3] = c0; sums[at + 4] = c1;
    }

    /// <summary>
    /// A unit's two weights for parameter set <paramref name="ep"/> from its rows' sums, and what they change of its squared error (in 1 / 2^22);
    /// kept in its self-guided candidate and <paramref name="best"/> where that is less than the sets before (<paramref name="firstSet"/> 1: none).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SelfGuidedSolveKernel(Index1D unit, ArrayView<int> st, ArrayView<int> tab, ArrayView<int> cand, ArrayView<long> sums, ArrayView<long> best,
        int ep, int firstSet)
    {
        int rows = UnitRows(st, unit, out _, out int first, out int step);
        long h00 = 0, h01 = 0, h11 = 0, c0 = 0, c1 = 0;
        for (int y = 0; y < rows; y++)
        {
            long at = (long)(first + y * step) * Sums;
            h00 += sums[at]; h01 += sums[at + 1]; h11 += sums[at + 2]; c0 += sums[at + 3]; c1 += sums[at + 4];
        }
        long largest = h00 > h11 ? h00 : h11;
        largest = largest > Abs(c0) ? largest : Abs(c0);
        largest = largest > Abs(c1) ? largest : Abs(c1);
        int shift = 0;
        while ((largest >> shift) >= 1L << 29) shift++;
        long a00 = (h00 >> shift) + 1, a01 = h01 >> shift, a11 = (h11 >> shift) + 1, b0 = c0 >> shift, b1 = c1 >> shift;
        const int wide = 1 << 10;   // more than any weight can be
        int r0 = tab[Av1Tables.SgrParams + ep * 4], r1 = tab[Av1Tables.SgrParams + ep * 4 + 2];
        // a set without one of the two filters has one weight: that filter's differences are all 0, so the other's solution is alone
        long det = a00 * a11 - a01 * a01;
        int x0 = r0 == 0 ? 0 : Quotient(b0 * a11 - a01 * b1, det, -wide, wide), x1 = r1 == 0 ? 0 : Quotient(a00 * b1 - a01 * b0, det, -wide, wide);
        // as they are coded (the inverse of av1_decode_xq)
        const int prj = Av1Tables.LrConsts + 12;
        int q0 = r0 == 0 ? 0 : Clamp(x0, tab[prj], tab[prj + 1]);
        int q1 = Clamp(128 - q0 - x1, tab[prj + 2], tab[prj + 3]);
        x0 = q0;
        x1 = r1 == 0 ? 0 : 128 - q0 - q1;
        long change = (long)(x0 * x0) * h00 + (long)(2 * x0 * x1) * h01 + (long)(x1 * x1) * h11 - 256 * (x0 * c0 + x1 * c1);
        if (firstSet == 0 && change >= best[unit]) return;
        best[unit] = change;
        int c = unit * CandidateStride + Av1LrUnit.Stride;
        cand[c + Av1LrUnit.Type] = 2;
        cand[c + Av1LrUnit.Ep] = ep;
        cand[c + Av1LrUnit.Xqd0] = q0;
        cand[c + Av1LrUnit.Xqd1] = q1;
    }

    private static int Clamp(int v, int min, int max) => v < min ? min : v > max ? max : v;

    /// <summary>Every unit takes its candidate <paramref name="which"/> (0 Wiener, 1 self-guided).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void TakeKernel(Index1D unit, ArrayView<int> st, ArrayView<int> cand, int which)
    {
        int from = unit * CandidateStride + which * Av1LrUnit.Stride, to = st[Av1FrameMeta.LrUnitsAt] + unit * Av1LrUnit.Stride;
        for (int k = 0; k < Av1LrUnit.Stride; k++) st[to + k] = cand[from + k];
    }

    /// <summary>The squared error of a row in a unit.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ErrorRowKernel(Index1D i, ArrayView<int> frame, ArrayView<int> source, ArrayView<int> st, ArrayView<long> sums, Av1FrameSeqEncodeParams p)
    {
        var r = RowOf(st, i, p);
        long sum = 0;   // at most 384 pixels of 4095^2
        for (int x = r.X0; x < r.X1; x++)
        {
            int d = frame[r.At + r.Y * r.Stride + x] - source[r.SourceAt + x];
            sum += d * d;
        }
        sums[(long)(int)i * Sums] = sum;
    }

    /// <summary>A unit's squared error with candidate <paramref name="slot"/> - 1 (0: unfiltered).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ErrorUnitKernel(Index1D unit, ArrayView<int> st, ArrayView<long> sums, ArrayView<long> errors, int slot)
    {
        int rows = UnitRows(st, unit, out _, out int first, out int step);
        long sum = 0;
        for (int y = 0; y < rows; y++) sum += sums[(long)(first + y * step) * Sums];
        errors[unit * 3 + slot] = sum;
    }

    /// <summary>
    /// A unit's choice: the least squared error plus lambda times about its bits. Lambda is a 2048th of the squared AC step
    /// (<paramref name="qAc"/>), the intra mode decision's (Av1InterFrameEncoderGpu.IntraLambdaDivisor) in pixels.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void DecideKernel(Index1D unit, ArrayView<int> st, ArrayView<int> cand, ArrayView<long> errors, int qAc)
    {
        long bit = (long)qAc * qAc;
        int plane = unit < UnitsBefore(st, 1) ? 0 : 1;
        // the type 1 or 2 bits, a tap about 5 (luma 6 of them, chroma 4), the self-guided set 4 and its weights about 5 each
        long none = errors[unit * 3] * 2048 + bit;
        long wiener = errors[unit * 3 + 1] * 2048 + bit * (plane == 0 ? 32 : 22);
        long guided = errors[unit * 3 + 2] * 2048 + bit * 16;
        int type = wiener < none ? 1 : 0;
        if (guided < (type == 1 ? wiener : none)) type = 2;
        int from = unit * CandidateStride + (type == 2 ? Av1LrUnit.Stride : 0), to = st[Av1FrameMeta.LrUnitsAt] + unit * Av1LrUnit.Stride;
        for (int k = 0; k < Av1LrUnit.Stride; k++) st[to + k] = type == 0 ? 0 : cand[from + k];
    }

    /// <summary>
    /// Thread = tile. A unit's taps and weights are coded as differences to those of the unit with the same filter before it in the tile (the first:
    /// to fixed ones). This walks the tile's superblocks in coding order and notes them, so the superblocks can be coded in parallel.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ReferenceKernel(Index1D tile, ArrayView<int> st, ArrayView<int> tab, Av1FrameSeqEncodeParams p)
    {
        var t = Av1FrameSequentialEncodeKernel.TileParams(p, tile);
        int shift = ReferenceShift(st);
        for (int plane = 0; plane < 3; plane++)
        {
            int wiener = -1, guided = -1;
            for (int row = t.TileMiRowStart; row < t.TileMiRowEnd; row += 16)
                for (int col = t.TileMiColStart; col < t.TileMiColEnd; col += 16)
                {
                    int unit = UnitOfSuperblock(st, plane, row, col);
                    if (unit >= 0)
                    {
                        for (int k = 0; k < 6; k++) st[unit + shift + k] = wiener < 0 ? tab[Av1Tables.LrConsts + k % 3 * 4 + 3] : st[wiener + Av1LrUnit.V0 + k];
                        for (int k = 0; k < 2; k++)
                            st[unit + shift + 6 + k] = guided < 0 ? (tab[Av1Tables.LrConsts + 12 + k * 2] + tab[Av1Tables.LrConsts + 13 + k * 2]) / 2 : st[guided + Av1LrUnit.Xqd0 + k];
                        int type = st[unit + Av1LrUnit.Type];
                        if (type == 1) wiener = unit;
                        else if (type == 2) guided = unit;
                    }
                }
        }
    }

    /// <summary>
    /// One thread: each plane's frame type (Av1RestorationChoice) from its units' filters, for the host and, in <paramref name="st"/>, for the symbol
    /// pass. <paramref name="on"/> 0: none.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FrameTypesKernel(Index1D i, ArrayView<int> st, ArrayView<int> types, int on)
    {
        for (int plane = 0; plane < 3; plane++)
        {
            int type = 0, units = on == 0 ? 0 : st[Av1FrameMeta.LrUnitCols + plane] * st[Av1FrameMeta.LrUnitRows + plane];
            for (int u = 0; u < units; u++) type |= st[st[Av1FrameMeta.LrUnitsAt + plane] + u * Av1LrUnit.Stride + Av1LrUnit.Type];
            st[Av1FrameMeta.LrType + plane] = type;
            types[plane] = type;
        }
    }

    /// <summary>
    /// The record of the unit whose top left corner lies in the 64x64 superblock at (<paramref name="miRow"/>, <paramref name="miCol"/>), which codes it
    /// (av1_loop_restoration_corners_in_sb), or -1. There is at most one: units are 64 pixels or more, those of 4:2:0's chroma 32.
    /// </summary>
    public static int UnitOfSuperblock(ArrayView<int> st, int plane, int miRow, int miCol)
    {
        int size = st[Av1FrameMeta.LrUnitSize + plane], cols = st[Av1FrameMeta.LrUnitCols + plane], rows = st[Av1FrameMeta.LrUnitRows + plane];
        int miW = plane > 0 ? 4 >> st[Av1FrameMeta.SsX] : 4, miH = plane > 0 ? 4 >> st[Av1FrameMeta.SsY] : 4;
        // a unit is in the picture as it is shown, a superblock in what is coded of it: with super-resolution denom / 8 as wide (units have 128 pixels or more then, so that at most one begins here)
        int denom = st[Av1FrameMeta.UseSuperres] != 0 ? st[Av1FrameMeta.SuperresDenom] : 8;
        int c = (miCol * miW * denom + size * 8 - 1) / (size * 8), r = (miRow * miH + size - 1) / size;
        bool here = c * size * 8 < (miCol + 16) * miW * denom & r * size < (miRow + 16) * miH & c < cols & r < rows;
        return here ? st[Av1FrameMeta.LrUnitsAt + plane] + (r * cols + c) * Av1LrUnit.Stride : -1;
    }
}

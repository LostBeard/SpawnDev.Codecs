// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 inverse transforms, kernel-callable: port of libaom v3.15.3 av1/common/av1_inv_txfm2d.c (inv_txfm2d_add_c,
// av1_get_inv_txfm_cfg, av1_gen_inv_stage_range, the 64-sample remaps, av1_highbd_iwht4x4_16_add_c) with the 1-D
// transforms of av1_inv_txfm1d.c (Av1Itx1d.g.cs, generated; av1_iadst4 and av1_iidentity*_c here). libaom's C decoder runs
// every bit depth through this high-bitdepth path (av1_inv_txfm_add_c widens 8-bit to it), so it is the one algorithm.
//
// 64-bit arithmetic of libaom (half_btf's sum, iadst4's products, the identity scalings, round_shift) is computed exactly
// in 32 bits: a value v = hi * 4096 + lo (lo = v & 4095) gives floor((v * c + 2048) / 4096) = hi * c + ((lo * c + 2048) >> 12),
// every term within int32 for libaom's ranges (cos_bit = INV_COS_BIT = 12 = NewSqrt2Bits).
//
// Layout: a transform block's coefficients sit in the coefficient buffer column-major with the transform's real height
// (index = col * H + row; the parse stores them so, 64-sample transforms included, their outer coefficients zero). The
// 2-D transform runs in place there: each row pass writes its outputs to its own positions (lr_flip folded in: the row's
// output for column c goes to column W-1-c), each column pass to its own column (ud_flip folded in), leaving the residual
// (col * H + row) for the reconstruction to add to the prediction (highbd_clip_pixel_add).

using System.Runtime.CompilerServices;
using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1Itx
{
    /// <summary>Scratch ints a thread needs: temp_in (64) + temp_out (64).</summary>
    public const int ScratchInts = 128;

    /// <summary>libaom half_btf (cos_bit 12): ROUND_POWER_OF_TWO_64((int64)(w0 * in0) + (int64)(w1 * in1), 12), exact in 32 bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int HalfBtf(int w0, int in0, int w1, int in1)
    {
        int p0 = w0 * in0, p1 = w1 * in1;   // int32 products, as libaom's (w0 * in0)
        return (p0 >> 12) + (p1 >> 12) + (((p0 & 4095) + (p1 & 4095) + 2048) >> 12);
    }

    /// <summary>libaom clamp_value(value, bit).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Clamp(int value, int bit)
    {
        if (bit <= 0) return value;
        int max = (1 << (bit - 1)) - 1, min = -(1 << (bit - 1));
        return value < min ? min : (value > max ? max : value);
    }

    /// <summary>round_shift((int64)x * c, 12) for 0 &lt;= c &lt; 2^19, exact in 32 bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int MulRound12(int x, int c) => (x >> 12) * c + (((x & 4095) * c + 2048) >> 12);

    /// <summary>libaom round_shift(value, bit) (bit &gt;= 1) of an int32 value, exact in 32 bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int RoundShift(int v, int bit) => (v >> bit) + (((v & ((1 << bit) - 1)) + (1 << (bit - 1))) >> bit);

    private const int NewSqrt2 = 5793, NewInvSqrt2 = 2896;

    /// <summary>
    /// libaom av1_iadst4 (cos_bit 12): its int64 s0..s7 as (hi, lo) pairs of base 4096: every s is a sum of sinpi * x terms
    /// whose final round_shift(., 12) is hi + ((lo + 2048) >> 12) after carrying lo into [0, 4096).
    /// </summary>
    public static void Iadst4(ArrayView<int> s, int i, int o)
    {
        const int Sin1 = 1321, Sin2 = 2482, Sin3 = 3344, Sin4 = 3803;   // av1_sinpi_arr_data[12 - 10]
        int x0 = s[i], x1 = s[i + 1], x2 = s[i + 2], x3 = s[i + 3];
        if ((x0 | x1 | x2 | x3) == 0)
        {
            s[o] = 0; s[o + 1] = 0; s[o + 2] = 0; s[o + 3] = 0;
            return;
        }
        // products sinpi * x (|x| < 2^20 after the row / column clamps, sinpi < 2^12): split x = xh * 4096 + xl
        // value(hi, lo) = hi * 4096 + lo
        Prod(Sin1, x0, out int s0h, out int s0l);
        Prod(Sin2, x0, out int s1h, out int s1l);
        Prod(Sin3, x1, out int s2h, out int s2l);
        Prod(Sin4, x2, out int s3h, out int s3l);
        Prod(Sin1, x2, out int s4h, out int s4l);
        Prod(Sin2, x3, out int s5h, out int s5l);
        Prod(Sin4, x3, out int s6h, out int s6l);
        int s7 = x0 - x2 + x3;   // int64 in libaom; |s7| < 3 * 2^20 fits int32
        // stage 3
        Add(s0h, s0l, s3h, s3l, out s0h, out s0l);
        Sub(s1h, s1l, s4h, s4l, out s1h, out s1l);
        s3h = s2h; s3l = s2l;
        Prod(Sin3, s7, out s2h, out s2l);
        // stage 4
        Add(s0h, s0l, s5h, s5l, out s0h, out s0l);
        Sub(s1h, s1l, s6h, s6l, out s1h, out s1l);
        // stage 5
        Add(s0h, s0l, s3h, s3l, out int y0h, out int y0l);
        Add(s1h, s1l, s3h, s3l, out int y1h, out int y1l);
        int y2h = s2h, y2l = s2l;
        Add(s0h, s0l, s1h, s1l, out int y3h, out int y3l);
        // stage 6
        Sub(y3h, y3l, s3h, s3l, out y3h, out y3l);
        s[o] = y0h + ((y0l + 2048) >> 12);
        s[o + 1] = y1h + ((y1l + 2048) >> 12);
        s[o + 2] = y2h + ((y2l + 2048) >> 12);
        s[o + 3] = y3h + ((y3l + 2048) >> 12);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Prod(int c, int x, out int hi, out int lo)
    {
        int l = (x & 4095) * c;   // < 2^24
        hi = (x >> 12) * c + (l >> 12);
        lo = l & 4095;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(int ah, int al, int bh, int bl, out int h, out int l)
    {
        int t = al + bl;
        h = ah + bh + (t >> 12);
        l = t & 4095;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Sub(int ah, int al, int bh, int bl, out int h, out int l)
    {
        int t = al - bl;          // in (-4096, 4096)
        h = ah - bh + (t >> 12);  // arithmetic shift borrows
        l = t & 4095;
    }

    // TXFM_TYPE of libaom (av1_txfm_type_ls[size idx][1-D type]): 1-D type DCT 0, ADST 1, FLIPADST 2, IDTX 3
    private const int TDct = 0, TAdst = 1, TIdtx = 3;

    /// <summary>
    /// One 1-D inverse transform of length n (4 .. 64), type t (DCT / ADST / IDTX), s[i..] -> s[o..]. <paramref name="longest"/>: the longest
    /// one the kernel can meet, a CONSTANT at the call site, so that a kernel with small blocks does not contain the 32- and 64-point ones.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Txfm1d(ArrayView<int> s, int i, int o, int n, int t, int range, int longest)
    {
        if (t == TDct)
        {
            if (n == 4) Av1Itx1d.Idct4(s, i, o, range);
            else if (n == 8) Av1Itx1d.Idct8(s, i, o, range);
            else if (n == 16) Av1Itx1d.Idct16(s, i, o, range);
            else if (longest > 16)
            {
                if (n == 32) Av1Itx1d.Idct32(s, i, o, range);
                else Av1Itx1d.Idct64(s, i, o, range);
            }
        }
        else if (t == TAdst)
        {
            if (n == 4) Iadst4(s, i, o);
            else if (n == 8) Av1Itx1d.Iadst8(s, i, o, range);
            else Av1Itx1d.Iadst16(s, i, o, range);
        }
        else
        {
            // av1_iidentity{4,8,16,32}_c
            for (int k = 0; k < n; k++)
            {
                int x = s[i + k];
                s[o + k] = n == 4 ? MulRound12(x, NewSqrt2) : (n == 8 ? x * 2 : (n == 16 ? MulRound12(x, 2 * NewSqrt2) : x * 4));
            }
        }
    }

    /// <summary>inv_shift_* [0] (the row pass shift; [1] is -4 for every size), by TX_SIZE.</summary>
    private static int RowShift(int tx)
    {
        // libaom av1_inv_txfm_shift_ls: 4x4 0, 8x8 -1, 16x16 -2, 32x32 -2, 64x64 -2, 4x8 0, 8x4 0, 8x16 -1, 16x8 -1,
        // 16x32 -1, 32x16 -1, 32x64 -1, 64x32 -1, 4x16 -1, 16x4 -1, 8x32 -2, 32x8 -2, 16x64 -2, 64x16 -2
        if (tx == 0 || tx == 5 || tx == 6) return 0;
        if (tx == 1 || (tx >= 7 && tx <= 14)) return 1;
        return 2;
    }

    /// <summary>
    /// The residual of one transform block, in place (see the file header): <paramref name="vtx"/> / <paramref name="htx"/>
    /// = libaom vtx_tab / htx_tab of the tx type (1-D DCT 0, ADST 1, FLIPADST 2, IDTX 3), <paramref name="w"/> x
    /// <paramref name="h"/> the transform's size, <paramref name="tx"/> its TX_SIZE, <paramref name="s"/> this thread's
    /// scratch at <paramref name="sAt"/> (ScratchInts). <paramref name="longest"/>: the longest side the kernel can meet, a CONSTANT at every
    /// call site (16: the kernel does not contain the 32- and 64-point transforms, most of this code).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Inverse2d(ArrayView<int> c, int at, int tx, int w, int h, int vtx, int htx, int bd, ArrayView<int> s, int sAt, int longest)
    {
        int rangeRow = bd == 8 ? 16 : (bd == 10 ? 18 : 20);
        int rangeCol = bd == 12 ? 18 : 16;
        int rowShift = RowShift(tx);
        bool rect = w == 2 * h || h == 2 * w;   // abs(get_rect_tx_log_ratio) == 1
        bool lrFlip = htx == 2, udFlip = vtx == 2;
        int tRow = htx == 2 ? TAdst : htx, tCol = vtx == 2 ? TAdst : vtx;
        int tin = sAt, tout = sAt + 64;
        // rows (rows past 32 of a 64-high transform: all-zero input, zero output, left as they are), then columns: one loop
        // and ONE Txfm1d call site (shader compilers inline every call; the 1-D transforms are long straight-line code)
        int rows = h > 32 ? 32 : h;
        int cols = w > 32 ? 32 : w;   // input columns past 32 are zero
        int colClamp = bd + 6 > 16 ? bd + 6 : 16;
        for (int li = 0; li < rows + w; li++)
        {
            bool rowPass = li < rows;
            bool run = true;   // no 'continue': it made the WGSL structurizer duplicate the whole loop body
            int n, type, range;
            if (rowPass)
            {
                int r = li;
                bool any = false;
                for (int k = 0; k < w; k++)
                {
                    int x = k < cols ? c[at + k * h + r] : 0;
                    if (rect) x = MulRound12(x, NewInvSqrt2);
                    x = Clamp(x, bd + 8);
                    s[tin + k] = x;
                    any |= x != 0;
                }
                run = any;   // zero in, zero out: the row's positions are already zero
                n = w; type = tRow; range = rangeRow;
            }
            else
            {
                int col = at + (li - rows) * h;
                for (int r = 0; r < h; r++) s[tin + r] = Clamp(c[col + r], colClamp);
                n = h; type = tCol; range = rangeCol;
            }
            if (run) Txfm1d(s, tin, tout, n, type, range, longest);
            if (rowPass && run)
            {
                int r = li;
                for (int k = 0; k < w; k++)
                {
                    int v = s[tout + k];
                    if (rowShift > 0) v = RoundShift(v, rowShift);
                    c[at + (lrFlip ? w - 1 - k : k) * h + r] = v;
                }
            }
            else if (!rowPass)   // (an all-zero row writes nothing)
            {
                int col = at + (li - rows) * h;
                for (int r = 0; r < h; r++) c[col + r] = RoundShift(s[tout + (udFlip ? h - 1 - r : r)], 4);
            }
        }
    }

    /// <summary>
    /// libaom av1_highbd_iwht4x4_16_add_c (lossless): the 4x4 Walsh-Hadamard residual, in place (col * 4 + row), with the
    /// eob == 1 form (av1_highbd_iwht4x4_1_add_c) giving the same values.
    /// </summary>
    public static void Iwht4x4(ArrayView<int> c, int at)
    {
        const int UnitQuantShift = 2;
        // first pass: for each row i, across the columns (input[4 * k + i] = column k, row i)
        for (int i = 0; i < 4; i++)
        {
            int a1 = c[at + i] >> UnitQuantShift;
            int c1 = c[at + 4 + i] >> UnitQuantShift;
            int d1 = c[at + 8 + i] >> UnitQuantShift;
            int b1 = c[at + 12 + i] >> UnitQuantShift;
            a1 += c1;
            d1 -= b1;
            int e1 = (a1 - d1) >> 1;
            b1 = e1 - b1;
            c1 = e1 - c1;
            a1 -= b1;
            d1 += c1;
            c[at + i] = a1;
            c[at + 4 + i] = b1;
            c[at + 8 + i] = c1;
            c[at + 12 + i] = d1;
        }
        // second pass: group i = column i (output[4 * i + k], k = the row of the pixel)
        for (int i = 0; i < 4; i++)
        {
            int a1 = c[at + 4 * i];
            int c1 = c[at + 4 * i + 1];
            int d1 = c[at + 4 * i + 2];
            int b1 = c[at + 4 * i + 3];
            a1 += c1;
            d1 -= b1;
            int e1 = (a1 - d1) >> 1;
            b1 = e1 - b1;
            c1 = e1 - c1;
            a1 -= b1;
            d1 += c1;
            c[at + 4 * i] = a1;
            c[at + 4 * i + 1] = b1;
            c[at + 4 * i + 2] = c1;
            c[at + 4 * i + 3] = d1;
        }
    }
}

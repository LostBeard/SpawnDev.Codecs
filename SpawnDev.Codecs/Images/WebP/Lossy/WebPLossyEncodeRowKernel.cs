// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Lossy WebP encoder, kernel 3: libwebp's VP8EncTokenLoop body for ONE macroblock row per launch (methods 3 and 4:
// RD_OPT_BASIC, no trellis), ONE thread. Per macroblock, in raster order: import the source block, refresh the token
// probabilities / level costs every `max_count` macroblocks (FinalizeTokenProbas + VP8CalculateLevelCosts), VP8Decimate
// (PickBestIntra16 / PickBestIntra4 / PickBestUV with the DC error diffusion), RecordTokens (token buffer + statistics),
// VP8IteratorSaveBoundary. The decisions of macroblock k depend on the statistics of every macroblock before it, so the
// walk is serial by construction; this kernel is the correctness-first form (one thread), checked byte for byte against
// SpawnDev.Codecs.References' Vp8LossyEncoderReference, whose structure it follows statement by statement. Parallelism
// inside a macroblock (the candidate modes) is the next step.
//
// State that crosses macroblocks lives in device buffers: the reconstructed top rows (yTop: luma mb_w*16 then u/v 8+8 per
// macroblock), the non-zero context row (nz, index 0 = nz[-1] = 0), the 4x4 prediction-mode map, the macroblock records,
// the top DC diffusion errors, probabilities / statistics / level costs, the token buffer, and the `cnt` countdown and
// partition-0 size in the meta block. Left state restarts every row (VP8IteratorSetRow -> InitLeft), so it is local.

using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncMeta;
using T = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncTables;

namespace SpawnDev.Codecs.Images.WebP.Lossy;

internal static partial class WebPLossyEncodeRowKernel
{
    public const int BPS = 32;

    /// <summary>
    /// The row stride of the intra-mode map (libwebp's preds_w = 4 * mb_w + 1), at least 16: two macroblocks of one
    /// wavefront diagonal (x, y) and (x - 2, y + 1) write their mode rows in the same launch, PredsStride - 11 bytes apart,
    /// so from 15 up they never share a 4-byte word (word-exclusive byte stores). The padding columns are never read.
    /// </summary>
    public static int PredsStride(int mbW) => 4 * mbW + 1 > 16 ? 4 * mbW + 1 : 16;
    // byte scratch
    public const int BIn = 0, BOutA = 512, BOutB = 1024, BPred = 1536, BLeft = 3328, BI4 = 3400;
    // BI4Lanes: the 4x4 reconstruction of each Intra4 mode lane (PickBestIntra4: 10 blocks, 8 per block row of BPS)
    public const int BI4Lanes = 3456;
    // BI16Lanes: the 16x16 reconstruction of each Intra16 mode lane (PickBestIntra16: 4 blocks, 2 per 16-row band)
    public const int BI16Lanes = BI4Lanes + 2 * 4 * BPS;
    // BUVLanes: each UV mode lane's chroma reconstruction (PickBestUV: 8 rows each, chroma at columns 16..31 as in BOutA)
    public const int BUVLanes = BI16Lanes + 2 * 16 * BPS;
    public const int ByteScratchSize = BUVLanes + 4 * 8 * BPS;
    // prediction cache layout inside BPred (vp8i_enc.h)
    private const int I16DC16 = 0, I16TM16 = 16, I16VE16 = 16 * BPS, I16HE16 = 16 * BPS + 16;
    private const int C8DC8 = 2 * 16 * BPS, C8TM8 = C8DC8 + 16, C8VE8 = 2 * 16 * BPS + 8 * BPS, C8HE8 = C8VE8 + 16;
    private const int I4DC4 = 3 * 16 * BPS, I4HD4 = 3 * 16 * BPS + 4 * BPS, I4TMP = I4HD4 + 8;
    // left memory inside BLeft: y_left at +1 (index -1 at +0), u_left = y_left + 32, v_left = u_left + 16
    private const int YLeft = 1, ULeft = 33, VLeft = 49;
    // int scratch
    public const int IRdA = 0;          // levels of ModeScore A: ydc 16 | yac 256 | uv 128  (400)
    public const int IRdB = 400;        // ModeScore B (I16 rd_tmp)
    public const int II4Best = 800;     // PickBestIntra4 rd_best.y_ac_levels (256)
    public const int ITmpLv = 1056;     // tmp_levels (16): unused since PickBestIntra4 went parallel (per-lane levels at II4Lanes)
    public const int IUvLv = 1072;      // PickBestUV rd_uv.uv_levels (128)
    public const int ITmp = 1200;       // transform tmp (256)
    public const int IDcTmp = 1456;     // dc_tmp (16)
    public const int IUvTmp = 1472;     // uv tmp (128)
    public const int IT16 = 1600;       // small tmp (16)
    public const int IT16b = 1616;      // small tmp (16)
    public const int ITopNz = 1632, ILeftNz = 1641;   // 9 each
    public const int ILeftDerr = 1650;  // 4
    public const int IDerrA = 1654, IDerrB = 1660, IDerrUv = 1666;   // 6 each
    public const int IModesI4 = 1672;   // rd->modes_i4 (16)
    public const int IRdScalars = 1688; // the ModeScore scalars between stage kernels (D, SD, H, R, Score as lo/hi, Nz: 11)
    public const int II4Ok = 1699;      // PickBestIntra4: the walk is still on (written by lane 0, read by every lane)
    // PickBestIntra4's mode lanes, I4LaneStride ints each: levels (16), two transform tmps (16 each), the ModeScore
    // (D, SD, H, R, Score as lo/hi, Nz)
    public const int II4Lanes = 1700;
    public const int I4LaneStride = 64, I4LLevels = 0, I4LTmpA = 16, I4LTmpB = 32, I4LScore = 48;
    // PickBestIntra16's mode lanes, I16LaneStride ints each: a ModeScore level slot (400), the transform tmp (256), the
    // dc tmp (16), the reconstruction tmp (16), the distortion tmp (16), top / left nz contexts (9 each), the ModeScore
    // (D, SD, H, R as lo/hi, Nz) and the level flatness
    public const int II16Lanes = II4Lanes + 10 * I4LaneStride;
    // (since the 64-lane Intra16, 2026-11-20: per 4x4 block a transform tmp (16 ints) and the block's partial results:
    // quantizer nz, level nz, AC flatness count, SSE, spectral distortion, token cost; and the mode's DC quantizer nz)
    public const int I16LaneStride = 1120, I16LSlot = 0, I16LTmp = 400, I16LDc = 656, I16LT16 = 672, I16LDisto = 688,
        I16LTopNz = 704, I16LLeftNz = 713, I16LScore = 722, I16LFlat = 733, I16LNzDc = 734, I16LBlk = 736, I16LPart = 992;
    private const int I16PartStride = 8, PQ = 0, PNzb = 1, PFlat = 2, PSse = 3, PDisto = 4, PCost = 5;
    // PickBestUV's mode lanes, UVLaneStride ints each: uv levels (128), the transform tmp (128), the reconstruction tmp
    // (16), the error-diffusion output (6), top / left nz contexts (9 each), the ModeScore. Read-only state they use:
    // ILeftDerr, topDerr, nzRow (lane 0 updates them after the choice, past the barrier).
    public const int IUVLanes = II16Lanes + 4 * I16LaneStride;
    // (since the 32-lane UV stage, 2026-11-20: per 4x4 block a transform tmp (16 ints) and its partial results)
    public const int UVLaneStride = 512, UVLLevels = 0, UVLTmp = 128, UVLT16 = 256, UVLDerr = 272, UVLTopNz = 278,
        UVLLeftNz = 287, UVLScore = 296, UVLBlk = 320, UVLPart = 448;
    // Per macroblock ROW (each row of macroblocks has its own scratch since the wavefront, 2026-11-20): the iterator's
    // output-buffer swap (yuv_out / yuv_out2), and the tokens this row recorded in the current probability window.
    public const int IRowOut = IUVLanes + 4 * UVLaneStride, IRowOut2 = IRowOut + 1, IRowTokens = IRowOut + 2;
    // Trellis (methods 5 / 6): each lane's trellis nodes (TrellisNodes ints: 16 positions x 2 candidate levels), then each
    // Intra16 mode's running top / left nz bytes (8 ints: ReconstructIntra16's trellis rewrites them block by block)
    public const int ITrellisNodes = IRowOut + 4, TrellisNodes = 32;
    public const int ITrellisNz = ITrellisNodes + 64 * TrellisNodes;
    public const int IntScratchSize = ITrellisNz + 4 * 8;
    // level-array offsets inside a ModeScore slot
    private const int LDc = 0, LAc = 16, LUv = 272;

    private const long MaxCost = 0x7fffffffffffffL;
    private const int RdDistoMult = 256;
    private const int FixedProbaBit = 1 << 14;

    // ================================================================== small helpers

    private static int Min(int a, int b) => a < b ? a : b;
    private static int Abs(int v) => v < 0 ? -v : v;
    private static byte Clip8b(int v) => (v & ~0xff) == 0 ? (byte)v : (v < 0 ? (byte)0 : (byte)255);
    private static int Mul1(int a) => ((a * 20091) >> 16) + a;
    private static int Mul2(int a) => (a * 35468) >> 16;

    private static int ScanY(int n) => (n & 3) * 4 + (n >> 2) * 4 * BPS;
    private static int ScanUV(int n) => (n & 1) * 4 + ((n >> 1) & 1) * 4 * BPS + (n >> 2) * 8;
    private static int I16Off(int mode) => mode == 0 ? I16DC16 : (mode == 1 ? I16TM16 : (mode == 2 ? I16VE16 : I16HE16));
    private static int UVOff(int mode) => mode == 0 ? C8DC8 : (mode == 1 ? C8TM8 : (mode == 2 ? C8VE8 : C8HE8));
    private static int I4Off(int mode) => mode < 8 ? I4DC4 + 4 * mode : I4HD4 + 4 * (mode - 8);

    private static int SegF(int seg, int field) => M.Seg + seg * M.SegStride + field;

    // ================================================================== dsp (libwebp dsp/enc.c C versions)

    // FTransform / ITransformOne keep their 4x4 intermediate in locals (16 ints in registers): it went through the
    // caller's int scratch in device memory, a write and a dependent read back per value. The transforms are the hot
    // part of the I4 decision (ReconstructIntra4: ~45% of Intra4Stage, nsys CUDA RTX 4070, lossy animated WebP, 2026-11-22).
    // Same integers in the same order as libwebp's dsp/enc.c FTransform_C / ITransformOne.

    // one row of the forward transform's first pass: the row's residual (s - r) -> its 4 intermediate values
    private static void FTransformRow(ArrayView<byte> s, int so, ArrayView<byte> r, int ro, out int t0, out int t1, out int t2, out int t3)
    {
        int d0 = s[so + 0] - r[ro + 0];
        int d1 = s[so + 1] - r[ro + 1];
        int d2 = s[so + 2] - r[ro + 2];
        int d3 = s[so + 3] - r[ro + 3];
        int a0 = d0 + d3, a1 = d1 + d2, a2 = d1 - d2, a3 = d0 - d3;
        t0 = (a0 + a1) * 8;
        t1 = (a2 * 2217 + a3 * 5352 + 1812) >> 9;
        t2 = (a0 - a1) * 8;
        t3 = (a3 * 2217 - a2 * 5352 + 937) >> 9;
    }

    // one column of the forward transform's second pass (rows' values u0..u3 of the column) -> o[oo], o[oo + 4], ...
    private static void FTransformCol(int u0, int u1, int u2, int u3, ArrayView<int> o, int oo)
    {
        int a0 = u0 + u3;
        int a1 = u1 + u2;
        int a2 = u1 - u2;
        int a3 = u0 - u3;
        int nz = a3 != 0 ? 1 : 0;
        o[oo + 0] = (short)((a0 + a1 + 7) >> 4);
        o[oo + 4] = (short)(((a2 * 2217 + a3 * 5352 + 12000) >> 16) + nz);
        o[oo + 8] = (short)((a0 - a1 + 7) >> 4);
        o[oo + 12] = (short)((a3 * 2217 - a2 * 5352 + 51000) >> 16);
    }

    private static void FTransform(ArrayView<byte> s, int so, ArrayView<byte> r, int ro, ArrayView<int> o, int oo)
    {
        FTransformRow(s, so + 0 * BPS, r, ro + 0 * BPS, out int t00, out int t01, out int t02, out int t03);
        FTransformRow(s, so + 1 * BPS, r, ro + 1 * BPS, out int t10, out int t11, out int t12, out int t13);
        FTransformRow(s, so + 2 * BPS, r, ro + 2 * BPS, out int t20, out int t21, out int t22, out int t23);
        FTransformRow(s, so + 3 * BPS, r, ro + 3 * BPS, out int t30, out int t31, out int t32, out int t33);
        FTransformCol(t00, t10, t20, t30, o, oo + 0);
        FTransformCol(t01, t11, t21, t31, o, oo + 1);
        FTransformCol(t02, t12, t22, t32, o, oo + 2);
        FTransformCol(t03, t13, t23, t33, o, oo + 3);
    }

    // one column of the inverse transform's first pass (input column i) -> the 4 values of intermediate row i
    private static void ITransformVert(ArrayView<int> input, int io, out int c0, out int c1, out int c2, out int c3)
    {
        int a = input[io] + input[io + 8];
        int b = input[io] - input[io + 8];
        int cc = Mul2(input[io + 4]) - Mul1(input[io + 12]);
        int dd = Mul1(input[io + 4]) + Mul2(input[io + 12]);
        c0 = a + dd;
        c1 = b + cc;
        c2 = b - cc;
        c3 = a - dd;
    }

    // one output row of the inverse transform (intermediate column values v0..v3) added to the prediction row
    private static void ITransformHorz(int v0, int v1, int v2, int v3, ArrayView<byte> r, int ro, ArrayView<byte> d, int dO)
    {
        int dc = v0 + 4;
        int a = dc + v2;
        int b = dc - v2;
        int cc = Mul2(v1) - Mul1(v3);
        int dd = Mul1(v1) + Mul2(v3);
        d[dO + 0] = Clip8b(r[ro + 0] + ((a + dd) >> 3));
        d[dO + 1] = Clip8b(r[ro + 1] + ((b + cc) >> 3));
        d[dO + 2] = Clip8b(r[ro + 2] + ((b - cc) >> 3));
        d[dO + 3] = Clip8b(r[ro + 3] + ((a - dd) >> 3));
    }

    private static void ITransformOne(ArrayView<byte> r, int ro, ArrayView<int> input, int io, ArrayView<byte> d, int dO)
    {
        ITransformVert(input, io + 0, out int c00, out int c01, out int c02, out int c03);
        ITransformVert(input, io + 1, out int c10, out int c11, out int c12, out int c13);
        ITransformVert(input, io + 2, out int c20, out int c21, out int c22, out int c23);
        ITransformVert(input, io + 3, out int c30, out int c31, out int c32, out int c33);
        // output row i reads the intermediate's column i: c[i], c[i + 4], c[i + 8], c[i + 12] = c_0i, c_1i, c_2i, c_3i
        ITransformHorz(c00, c10, c20, c30, r, ro + 0 * BPS, d, dO + 0 * BPS);
        ITransformHorz(c01, c11, c21, c31, r, ro + 1 * BPS, d, dO + 1 * BPS);
        ITransformHorz(c02, c12, c22, c32, r, ro + 2 * BPS, d, dO + 2 * BPS);
        ITransformHorz(c03, c13, c23, c33, r, ro + 3 * BPS, d, dO + 3 * BPS);
    }

    private static void FTransformWHT(ArrayView<int> input, int io, ArrayView<int> o, int oo, ArrayView<int> tmp)
    {
        for (int i = 0; i < 4; ++i)
        {
            int b = io + i * 64;
            int a0 = input[b + 0 * 16] + input[b + 2 * 16];
            int a1 = input[b + 1 * 16] + input[b + 3 * 16];
            int a2 = input[b + 1 * 16] - input[b + 3 * 16];
            int a3 = input[b + 0 * 16] - input[b + 2 * 16];
            tmp[0 + i * 4] = a0 + a1;
            tmp[1 + i * 4] = a3 + a2;
            tmp[2 + i * 4] = a3 - a2;
            tmp[3 + i * 4] = a0 - a1;
        }
        for (int i = 0; i < 4; ++i)
        {
            int a0 = tmp[0 + i] + tmp[8 + i];
            int a1 = tmp[4 + i] + tmp[12 + i];
            int a2 = tmp[4 + i] - tmp[12 + i];
            int a3 = tmp[0 + i] - tmp[8 + i];
            o[oo + 0 + i] = (short)((a0 + a1) >> 1);
            o[oo + 4 + i] = (short)((a3 + a2) >> 1);
            o[oo + 8 + i] = (short)((a3 - a2) >> 1);
            o[oo + 12 + i] = (short)((a0 - a1) >> 1);
        }
    }

    private static void TransformWHT(ArrayView<int> input, int io, ArrayView<int> o, int oo, ArrayView<int> tmp)
    {
        for (int i = 0; i < 4; ++i)
        {
            int a0 = input[io + 0 + i] + input[io + 12 + i];
            int a1 = input[io + 4 + i] + input[io + 8 + i];
            int a2 = input[io + 4 + i] - input[io + 8 + i];
            int a3 = input[io + 0 + i] - input[io + 12 + i];
            tmp[0 + i] = a0 + a1;
            tmp[8 + i] = a0 - a1;
            tmp[4 + i] = a3 + a2;
            tmp[12 + i] = a3 - a2;
        }
        for (int i = 0; i < 4; ++i)
        {
            int dc = tmp[0 + i * 4] + 3;
            int a0 = dc + tmp[3 + i * 4];
            int a1 = tmp[1 + i * 4] + tmp[2 + i * 4];
            int a2 = tmp[1 + i * 4] - tmp[2 + i * 4];
            int a3 = dc - tmp[3 + i * 4];
            int b = oo + i * 64;
            o[b + 0] = (short)((a0 + a1) >> 3);
            o[b + 16] = (short)((a3 + a2) >> 3);
            o[b + 32] = (short)((a0 - a1) >> 3);
            o[b + 48] = (short)((a3 - a2) >> 3);
        }
    }

    private static int SSE(ArrayView<byte> a, int ao, ArrayView<byte> b, int bo, int w, int h)
    {
        int count = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
            {
                int d = a[ao + y * BPS + x] - b[bo + y * BPS + x];
                count += d * d;
            }
        return count;
    }

    private static int TTransform(ArrayView<byte> input, int o, ArrayView<int> t, ArrayView<int> tmp)
    {
        int sum = 0;
        for (int i = 0; i < 4; ++i)
        {
            int r = o + i * BPS;
            int a0 = input[r + 0] + input[r + 2];
            int a1 = input[r + 1] + input[r + 3];
            int a2 = input[r + 1] - input[r + 3];
            int a3 = input[r + 0] - input[r + 2];
            tmp[0 + i * 4] = a0 + a1;
            tmp[1 + i * 4] = a3 + a2;
            tmp[2 + i * 4] = a3 - a2;
            tmp[3 + i * 4] = a0 - a1;
        }
        for (int i = 0; i < 4; ++i)
        {
            int a0 = tmp[0 + i] + tmp[8 + i];
            int a1 = tmp[4 + i] + tmp[12 + i];
            int a2 = tmp[4 + i] - tmp[12 + i];
            int a3 = tmp[0 + i] - tmp[8 + i];
            sum += t[T.WeightY + i + 0] * Abs(a0 + a1);
            sum += t[T.WeightY + i + 4] * Abs(a3 + a2);
            sum += t[T.WeightY + i + 8] * Abs(a3 - a2);
            sum += t[T.WeightY + i + 12] * Abs(a0 - a1);
        }
        return sum;
    }

    private static int Disto4x4(ArrayView<byte> a, int ao, ArrayView<byte> b, int bo, ArrayView<int> t, ArrayView<int> tmp)
        => Abs(TTransform(b, bo, t, tmp) - TTransform(a, ao, t, tmp)) >> 5;

    /// <summary>QuantizeBlock_C with the matrix of segment `seg`, kind 0 = y1, 1 = y2, 2 = uv. Levels in zigzag order.</summary>
    private static int QuantizeBlock(ArrayView<int> input, int io, ArrayView<int> output, int oo,
        ArrayView<int> meta, int seg, int kind, ArrayView<int> t)
    {
        int sb = M.Seg + seg * M.SegStride;
        int qS = kind == 0 ? M.SQY1 : (kind == 1 ? M.SQY2 : M.SQUV);
        int iqS = kind == 0 ? M.SIQY1 : (kind == 1 ? M.SIQY2 : M.SIQUV);
        int bS = kind == 0 ? M.SBiasY1 : (kind == 1 ? M.SBiasY2 : M.SBiasUV);
        int zS = kind == 0 ? M.SZtY1 : (kind == 1 ? M.SZtY2 : M.SZtUV);
        // the quantizer is one (zthresh, q, iq, bias) for the DC coefficient and one for the 15 AC ones: read the 8 values
        // once per block instead of 4 global reads per coefficient (in the Intra4 stage each mode lane quantizes 16
        // blocks per macroblock on the serial chain)
        uint zt0 = (uint)meta[sb + zS], zt1 = (uint)meta[sb + zS + 1];
        uint q0 = (uint)meta[sb + qS], q1 = (uint)meta[sb + qS + 1];
        uint iq0 = (uint)meta[sb + iqS], iq1 = (uint)meta[sb + iqS + 1];
        uint b0 = (uint)meta[sb + bS], b1 = (uint)meta[sb + bS + 1];
        int last = -1;
        for (int n = 0; n < 16; ++n)
        {
            int j = t[T.Zigzag + n];
            bool dc = j == 0;
            int v = input[io + j];
            bool sign = v < 0;
            int sharpen = kind == 0 ? meta[sb + M.SSharpY1 + j] : 0;
            uint coeff = (uint)((sign ? -v : v) + sharpen);
            uint zthresh = dc ? zt0 : zt1;
            if (coeff > zthresh)
            {
                uint Q = dc ? q0 : q1, iQ = dc ? iq0 : iq1, B = dc ? b0 : b1;
                int level = (int)((coeff * iQ + B) >> 17);
                if (level > 2047) level = 2047;
                if (sign) level = -level;
                input[io + j] = (short)(level * (int)Q);
                output[oo + n] = level;
                if (level != 0) last = n;
            }
            else
            {
                output[oo + n] = 0;
                input[io + j] = 0;
            }
        }
        return last >= 0 ? 1 : 0;
    }

    // ================================================================== predictions (into BPred)

    private static void Fill(ArrayView<byte> b, int o, int v, int size)
    {
        for (int j = 0; j < size; ++j)
            for (int i = 0; i < size; ++i) b[o + j * BPS + i] = (byte)v;
    }

    /// <summary>libwebp's DC rule: the top and / or left sum (a missing side counts the other twice), rounded; 0x80 with neither.</summary>
    private static int PredDc(int topSum, int leftSum, bool hasTop, bool hasLeft, int round, int shift)
    {
        if (!hasTop & !hasLeft) return 0x80;
        int s = hasTop ? (hasLeft ? topSum + leftSum : topSum + topSum) : leftSum + leftSum;
        return (s + round) >> shift;
    }

    /// <summary>
    /// Every I16 and UV prediction of the macroblock (what libwebp's VP8MakeLuma16Preds / VP8MakeChroma8Preds write for the 4 I16 modes and the 4
    /// UV modes of both chroma planes, sample for sample), as ONE flat loop over the 4 * 256 + 4 * 2 * 64 output samples.
    /// The former per-mode form (twelve inlined calls, each with constant-bound pixel loops the D3D shader compiler unrolls, cost ~60 s
    /// of FXC compile time alone (the WGSL of the whole stage 134 s); this form compiles in well under a second.
    /// Offsets: -1 = side absent; the left samples are in `b`, the top samples in `top`.
    /// </summary>
    // lane / lanes: the prediction pixels are independent; lane l of n writes the 4-pixel runs l, l + n, ... (a run is one
    // 4-byte word of the scratch: no two lanes write bytes of the same word; the DC sums are computed by every lane)
    private static void PredictAll(int lane, int lanes, ArrayView<byte> b, ArrayView<byte> top,
        int yLeft, int yTop, int uLeft, int uTop, int vLeft, int vTop)
    {
        bool yHasL = yLeft >= 0, yHasT = yTop >= 0, uHasL = uLeft >= 0, uHasT = uTop >= 0, vHasL = vLeft >= 0, vHasT = vTop >= 0;
        int yTs = 0, yLs = 0, uTs = 0, uLs = 0, vTs = 0, vLs = 0;
        for (int j = 0; j < 16; ++j)
        {
            if (yHasT) yTs += top[yTop + j];
            if (yHasL) yLs += b[yLeft + j];
            bool c8 = j < 8;
            if (c8 & uHasT) uTs += top[uTop + j];
            if (c8 & uHasL) uLs += b[uLeft + j];
            if (c8 & vHasT) vTs += top[vTop + j];
            if (c8 & vHasL) vLs += b[vLeft + j];
        }
        int yDc = PredDc(yTs, yLs, yHasT, yHasL, 16, 5);
        int uDc = PredDc(uTs, uLs, uHasT, uHasL, 8, 4);
        int vDc = PredDc(vTs, vLs, vHasT, vHasL, 8, 4);
        for (int k4 = lane; k4 < (4 * 256 + 4 * 2 * 64) / 4; k4 += lanes)
        for (int e = 0; e < 4; e++)
        {
            int k = 4 * k4 + e;
            int mode, x, y, o, leftOff, topOff, dc;
            bool hasL, hasT;
            if (k < 1024)
            {
                mode = k >> 8; y = (k >> 4) & 15; x = k & 15;
                o = BPred + I16Off(mode); leftOff = yLeft; topOff = yTop; hasL = yHasL; hasT = yHasT; dc = yDc;
            }
            else
            {
                int r = k - 1024;
                mode = r >> 7; y = (r >> 3) & 7; x = r & 7;
                bool isV = ((r >> 6) & 1) != 0;
                o = BPred + UVOff(mode) + (isV ? 8 : 0);
                leftOff = isV ? vLeft : uLeft; topOff = isV ? vTop : uTop;
                hasL = isV ? vHasL : uHasL; hasT = isV ? vHasT : uHasT; dc = isV ? vDc : uDc;
            }
            int v;
            if (mode == 0) v = dc;                                                    // DC
            else if (mode == 2) v = hasT ? top[topOff + x] : 127;                     // VE
            else if (mode == 3) v = hasL ? b[leftOff + y] : 129;                      // HE
            else if (hasL & hasT) v = Clip8b(b[leftOff + y] + top[topOff + x] - b[leftOff - 1]);   // TM
            else if (hasL) v = b[leftOff + y];
            else if (hasT) v = top[topOff + x];
            else v = 129;
            b[o + y * BPS + x] = (byte)v;
        }
    }

    private static byte Avg3(int a, int b, int c) => (byte)((a + 2 * b + c + 2) >> 2);
    private static byte Avg2(int a, int b) => (byte)((a + b + 1) >> 1);
    private static void P(ArrayView<byte> b, int o, int x, int y, byte v) => b[o + x + y * BPS] = v;

    /// <summary>Intra4Preds_C: the ten 4x4 predictions from the boundary at sb[to-5 .. to+7] (left L K J I, corner X, top A..H).</summary>
    private static void Intra4Preds(ArrayView<byte> b, int to)
    {
        int X = b[to - 1], I = b[to - 2], J = b[to - 3], K = b[to - 4], L = b[to - 5];
        int A = b[to], B = b[to + 1], C = b[to + 2], D = b[to + 3], E = b[to + 4], F = b[to + 5], G = b[to + 6], H = b[to + 7];
        int o;
        // DC4
        int dc = 4 + A + B + C + D + L + K + J + I;
        Fill(b, BPred + I4DC4, dc >> 3, 4);
        // TM4
        o = BPred + I4DC4 + 4;
        for (int y = 0; y < 4; ++y)
        {
            int l = b[to - 2 - y];
            for (int x = 0; x < 4; ++x) b[o + y * BPS + x] = Clip8b(l + b[to + x] - X);
        }
        // VE4
        o = BPred + I4DC4 + 8;
        byte v0 = Avg3(X, A, B), v1 = Avg3(A, B, C), v2 = Avg3(B, C, D), v3 = Avg3(C, D, E);
        for (int i = 0; i < 4; ++i) { P(b, o, 0, i, v0); P(b, o, 1, i, v1); P(b, o, 2, i, v2); P(b, o, 3, i, v3); }
        // HE4
        o = BPred + I4DC4 + 12;
        byte r0 = Avg3(X, I, J), r1 = Avg3(I, J, K), r2 = Avg3(J, K, L), r3 = Avg3(K, L, L);
        for (int x = 0; x < 4; ++x) { P(b, o, x, 0, r0); P(b, o, x, 1, r1); P(b, o, x, 2, r2); P(b, o, x, 3, r3); }
        byte v;
        // RD4
        o = BPred + I4DC4 + 16;
        P(b, o, 0, 3, Avg3(J, K, L));
        v = Avg3(I, J, K); P(b, o, 0, 2, v); P(b, o, 1, 3, v);
        v = Avg3(X, I, J); P(b, o, 0, 1, v); P(b, o, 1, 2, v); P(b, o, 2, 3, v);
        v = Avg3(A, X, I); P(b, o, 0, 0, v); P(b, o, 1, 1, v); P(b, o, 2, 2, v); P(b, o, 3, 3, v);
        v = Avg3(B, A, X); P(b, o, 1, 0, v); P(b, o, 2, 1, v); P(b, o, 3, 2, v);
        v = Avg3(C, B, A); P(b, o, 2, 0, v); P(b, o, 3, 1, v);
        P(b, o, 3, 0, Avg3(D, C, B));
        // VR4
        o = BPred + I4DC4 + 20;
        v = Avg2(X, A); P(b, o, 0, 0, v); P(b, o, 1, 2, v);
        v = Avg2(A, B); P(b, o, 1, 0, v); P(b, o, 2, 2, v);
        v = Avg2(B, C); P(b, o, 2, 0, v); P(b, o, 3, 2, v);
        P(b, o, 3, 0, Avg2(C, D));
        P(b, o, 0, 3, Avg3(K, J, I));
        P(b, o, 0, 2, Avg3(J, I, X));
        v = Avg3(I, X, A); P(b, o, 0, 1, v); P(b, o, 1, 3, v);
        v = Avg3(X, A, B); P(b, o, 1, 1, v); P(b, o, 2, 3, v);
        v = Avg3(A, B, C); P(b, o, 2, 1, v); P(b, o, 3, 3, v);
        P(b, o, 3, 1, Avg3(B, C, D));
        // LD4
        o = BPred + I4DC4 + 24;
        P(b, o, 0, 0, Avg3(A, B, C));
        v = Avg3(B, C, D); P(b, o, 1, 0, v); P(b, o, 0, 1, v);
        v = Avg3(C, D, E); P(b, o, 2, 0, v); P(b, o, 1, 1, v); P(b, o, 0, 2, v);
        v = Avg3(D, E, F); P(b, o, 3, 0, v); P(b, o, 2, 1, v); P(b, o, 1, 2, v); P(b, o, 0, 3, v);
        v = Avg3(E, F, G); P(b, o, 3, 1, v); P(b, o, 2, 2, v); P(b, o, 1, 3, v);
        v = Avg3(F, G, H); P(b, o, 3, 2, v); P(b, o, 2, 3, v);
        P(b, o, 3, 3, Avg3(G, H, H));
        // VL4
        o = BPred + I4DC4 + 28;
        P(b, o, 0, 0, Avg2(A, B));
        v = Avg2(B, C); P(b, o, 1, 0, v); P(b, o, 0, 2, v);
        v = Avg2(C, D); P(b, o, 2, 0, v); P(b, o, 1, 2, v);
        v = Avg2(D, E); P(b, o, 3, 0, v); P(b, o, 2, 2, v);
        P(b, o, 0, 1, Avg3(A, B, C));
        v = Avg3(B, C, D); P(b, o, 1, 1, v); P(b, o, 0, 3, v);
        v = Avg3(C, D, E); P(b, o, 2, 1, v); P(b, o, 1, 3, v);
        v = Avg3(D, E, F); P(b, o, 3, 1, v); P(b, o, 2, 3, v);
        P(b, o, 3, 2, Avg3(E, F, G));
        P(b, o, 3, 3, Avg3(F, G, H));
        // HD4
        o = BPred + I4HD4;
        v = Avg2(I, X); P(b, o, 0, 0, v); P(b, o, 2, 1, v);
        v = Avg2(J, I); P(b, o, 0, 1, v); P(b, o, 2, 2, v);
        v = Avg2(K, J); P(b, o, 0, 2, v); P(b, o, 2, 3, v);
        P(b, o, 0, 3, Avg2(L, K));
        P(b, o, 3, 0, Avg3(A, B, C));
        P(b, o, 2, 0, Avg3(X, A, B));
        v = Avg3(I, X, A); P(b, o, 1, 0, v); P(b, o, 3, 1, v);
        v = Avg3(J, I, X); P(b, o, 1, 1, v); P(b, o, 3, 2, v);
        v = Avg3(K, J, I); P(b, o, 1, 2, v); P(b, o, 3, 3, v);
        P(b, o, 1, 3, Avg3(L, K, J));
        // HU4
        o = BPred + I4HD4 + 4;
        P(b, o, 0, 0, Avg2(I, J));
        v = Avg2(J, K); P(b, o, 2, 0, v); P(b, o, 0, 1, v);
        v = Avg2(K, L); P(b, o, 2, 1, v); P(b, o, 0, 2, v);
        P(b, o, 1, 0, Avg3(I, J, K));
        v = Avg3(J, K, L); P(b, o, 3, 0, v); P(b, o, 1, 1, v);
        v = Avg3(K, L, L); P(b, o, 3, 1, v); P(b, o, 1, 2, v);
        byte lb = (byte)L;
        P(b, o, 3, 2, lb); P(b, o, 2, 2, lb); P(b, o, 0, 3, lb); P(b, o, 1, 3, lb); P(b, o, 2, 3, lb); P(b, o, 3, 3, lb);
    }
}

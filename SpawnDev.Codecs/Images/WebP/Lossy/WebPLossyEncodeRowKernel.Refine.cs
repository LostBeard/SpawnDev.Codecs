// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Methods 0..2 (RD_OPT_NONE): libwebp's VP8Decimate takes RefineUsingDistortion instead of the PickBest* RD stages: the
// I16 / I4 / UV modes are chosen by distortion (SSE against the prediction) + a fixed mode cost, then the chosen modes are
// quantized and reconstructed. One stage kernel (RefineStage, one thread per macroblock of the wavefront diagonal) between
// PrepareStage (import, I16 / UV predictions) and RecordStage. Port of Vp8LossyEncoderReference.RefineUsingDistortion,
// statement for statement:
//   - try_both_modes (method >= 2): score the 4 I16 modes and then walk the I4 blocks, falling back to I16 as soon as
//     the I4 score reaches the I16 one or the I4 mode bits pass mb_header_limit; method <= 1 keeps the analysis' choice
//     (FastMBAnalyze: I16 DC or all-DC I4).
//   - refine_uv_mode (method >= 1): the best of the 4 chroma modes by distortion; method 0 keeps the analysis' mode.
//   - ReconstructUV runs the DC error diffusion (quality <= 98) with the diffusion state as it stands: on this path
//     nothing stores new errors (only PickBestUV does), so the state is the initial one throughout - as in libwebp.
//   - no MaxEdge update (only PickBestIntra16 records the blockiness).

using SpawnDev.ILGPU;
using ILGPU;
using ILGPU.Runtime;
using M = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncMeta;
using T = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncTables;

namespace SpawnDev.Codecs.Images.WebP.Lossy;

internal static partial class WebPLossyEncodeRowKernel
{
    /// <summary>
    /// RD_OPT_NONE decision of the diagonal's macroblocks: thread g is macroblock (x - 2g, row + g). Replaces the Intra16,
    /// Intra4 and UV stages for methods 0..2.
    /// </summary>
    public static void RefineStage(
        Index1D g, ArrayView<byte> yuv, ArrayView<int> mbRecs, [ExclusiveWordWrites] ArrayView<byte> work, ArrayView<int> state,
        ArrayView<int> meta, ArrayView<int> t, ArrayView<int> tokens, int row, int x)
    {
        if (meta[M.Error] != 0) return;
        row += g; x -= 2 * g;   // the diagonal's macroblock of this thread
        int mbW = meta[M.MbW], mbH = meta[M.MbH];
        var preds = work.SubView(0, PredsStride(mbW) * (4 * mbH + 1));
        var yTop = work.SubView(meta[M.WorkYTopOff], 2 * mbW * 16);
        var sb = RowBytes(work, meta, row);
        var nzRow = state.SubView(meta[M.StNzOff], mbW + 1);
        var topDerr = state.SubView(meta[M.StTopDerrOff], mbW * 4);
        var coeffs = state.SubView(meta[M.StCoeffsOff], WebPLossySetupKernel.ProbaCount);
        var lc = state.SubView(meta[M.StLevelCostOff], WebPLossySetupKernel.LevelCostCount);
        var si = RowInts(state, meta, row);
        var c = MakeCtx(meta, si, mbRecs, row, x);
        var rd = LoadScore(si);
        int method = meta[M.Method];
        RefineUsingDistortion(sb, si, meta, t, coeffs, lc, nzRow, topDerr, preds, yTop, mbRecs, ref c, ref rd, method >= 2, method >= 1);
        SaveScore(si, ref rd);
        SaveOut(si, ref c);
    }

    private static void RefineUsingDistortion(ArrayView<byte> sb, ArrayView<int> si, ArrayView<int> meta, ArrayView<int> t,
        ArrayView<int> coeffs, ArrayView<int> lc, ArrayView<int> nzRow, ArrayView<int> topDerr, ArrayView<byte> preds,
        ArrayView<byte> yTop, ArrayView<int> mbRecs, ref RowCtx c, ref WebPModeScore rd, bool tryBothModes, bool refineUvMode)
    {
        const int lambdaDI16 = 106, lambdaDI4 = 11, lambdaDUV = 120;
        int rec = (c.Y * c.MbW + c.X) * M.MbStride;
        int segBase = M.Seg + c.Seg * M.SegStride;
        long bestScore = MaxCost;
        uint nz = 0;
        bool isI16 = tryBothModes | (mbRecs[rec + M.MbType] == 1);
        long scoreI4 = (uint)meta[segBase + M.SI4PenaltyLo];
        long i4BitSum = 0;
        long mbHeaderLimit = ((long)meta[M.MbHeaderLimitHi] << 32) | (uint)meta[M.MbHeaderLimitLo];
        long bitLimit = tryBothModes ? mbHeaderLimit : MaxCost;

        if (isI16)
        {
            int bestMode = -1;
            for (int mode = 0; mode < 4; ++mode)
            {
                int modeCost = t[T.FixedCostsI16 + mode];
                long score = (long)SSE(sb, BIn, sb, BPred + I16Off(mode), 16, 16) * RdDistoMult + modeCost * lambdaDI16;
                bool skip = (mode > 0) & (modeCost > bitLimit);
                if ((!skip) & (score < bestScore)) { bestMode = mode; bestScore = score; }
            }
            if ((c.X == 0) | (c.Y == 0))
            {
                // avoid starting a checkerboard resonance from the border (IsFlatSource16)
                if (IsFlatSource16(sb))
                {
                    bestMode = c.X == 0 ? 0 : 2;
                    tryBothModes = false;
                }
            }
            SetIntra16Mode(preds, ref c, bestMode);
            mbRecs[rec + M.MbType] = 1;
        }

        if (tryBothModes | !isI16)
        {
            isI16 = false;
            StartI4(sb, yTop, ref c, nzRow, si);
            for (int i4 = 0; i4 < 16; ++i4)
            {
                int bx = i4 & 3, by = i4 >> 2;
                int src = BIn + ScanY(i4);
                int left = bx == 0 ? preds[c.PredsIdx + by * c.PredsW - 1] : si[IModesI4 + i4 - 1];
                int top = by == 0 ? preds[c.PredsIdx - c.PredsW + bx] : si[IModesI4 + i4 - 4];
                int modeCosts = T.FixedCostsI4 + (top * 10 + left) * 10;
                Intra4Preds(sb, BI4 + TopLeftI4(i4));
                int bestI4Mode = -1;
                long bestI4Score = MaxCost;
                for (int mode = 0; mode < 10; ++mode)
                {
                    long score = (long)SSE(sb, src, sb, BPred + I4Off(mode), 4, 4) * RdDistoMult + t[modeCosts + mode] * lambdaDI4;
                    if (score < bestI4Score) { bestI4Mode = mode; bestI4Score = score; }
                }
                i4BitSum += t[modeCosts + bestI4Mode];
                si[IModesI4 + i4] = bestI4Mode;
                scoreI4 += bestI4Score;
                if ((scoreI4 >= bestScore) | (i4BitSum > bitLimit))
                {
                    // the I4 walk loses: back to the I16 decision
                    isI16 = true;
                    break;
                }
                nz |= (uint)ReconstructIntra4(sb, si, meta, t, c.Seg, IRdA + LAc + i4 * 16, src, c.Out2Buf + ScanY(i4), bestI4Mode, ITmp,
                    false, 0, coeffs, lc, 0) << i4;
                if (i4 < 15) RotateI4(sb, i4, c.Out2Buf);
            }
        }

        if (!isI16)
        {
            // VP8SetIntra4Mode, then the I4 reconstruction (yuv_out2) becomes yuv_out
            for (int y = 0; y < 4; ++y)
                for (int k = 0; k < 4; ++k) preds[c.PredsIdx + y * c.PredsW + k] = (byte)si[IModesI4 + y * 4 + k];
            mbRecs[rec + M.MbType] = 0;
            SwapOut(ref c);
            bestScore = scoreI4;
        }
        else
        {
            nz = ReconstructIntra16(sb, si, meta, t, c.Seg, preds[c.PredsIdx], c.OutBuf, false, coeffs, lc, nzRow, c.X);
        }

        if (refineUvMode)
        {
            int bestMode = -1;
            long bestUvScore = MaxCost;
            for (int mode = 0; mode < 4; ++mode)
            {
                long score = (long)SSE(sb, BIn + 16, sb, BPred + UVOff(mode), 16, 8) * RdDistoMult + t[T.FixedCostsUV + mode] * lambdaDUV;
                if (score < bestUvScore) { bestMode = mode; bestUvScore = score; }
            }
            mbRecs[rec + M.MbUVMode] = bestMode;
        }
        nz |= ReconstructUV(sb, si, meta, t, topDerr, ref c, mbRecs[rec + M.MbUVMode]);
        rd.Nz = nz;
        rd.Score = bestScore;
    }

    /// <summary>
    /// ReconstructIntra16 in one thread: the levels into ModeScore slot A, the reconstruction at <paramref name="dst"/>. With
    /// <paramref name="trellis"/> (DO_TRELLIS_I16) the AC levels are TrellisQuantizeBlock's, block by block in raster order,
    /// each at the iterator's running nz context (NzToBytes, then rewritten per block as libwebp does).
    /// </summary>
    private static uint ReconstructIntra16(ArrayView<byte> sb, ArrayView<int> si, ArrayView<int> meta, ArrayView<int> t,
        int seg, int mode, int dst, bool trellis, ArrayView<int> coeffs, ArrayView<int> lc, ArrayView<int> nzRow, int x)
    {
        int refO = BPred + I16Off(mode);
        for (int n = 0; n < 16; ++n) FTransform(sb, BIn + ScanY(n), sb, refO + ScanY(n), si, ITmp + n * 16);
        FTransformWHT(si, ITmp, si, IDcTmp, si.SubView(IT16, 16));
        uint nz = (uint)QuantizeBlock(si, IDcTmp, si, IRdA + LDc, meta, seg, 1, t) << 24;
        if (trellis)
        {
            NzToBytes(nzRow, x, si);
            int lambda = meta[M.Seg + seg * M.SegStride + M.SLambdaTrellisI16];
            for (int n = 0; n < 16; ++n)
            {
                int bx = n & 3, by = n >> 2;
                int nzT = TrellisQuantizeBlock(si, ITmp + n * 16, si, IRdA + LAc + n * 16, si[ITopNz + bx] + si[ILeftNz + by], 0,
                    meta, seg, lambda, t, coeffs, lc, si, ITrellisNodes);
                si[ITopNz + bx] = nzT;
                si[ILeftNz + by] = nzT;
                si[IRdA + LAc + n * 16] = 0;
                nz |= (uint)nzT << n;
            }
        }
        else
            for (int n = 0; n < 16; ++n)
            {
                si[ITmp + n * 16] = 0;   // the DC is the WHT's
                nz |= (uint)QuantizeBlock(si, ITmp + n * 16, si, IRdA + LAc + n * 16, meta, seg, 0, t) << n;
            }
        TransformWHT(si, IDcTmp, si, ITmp, si.SubView(IT16, 16));
        for (int n = 0; n < 16; ++n) ITransformOne(sb, refO + ScanY(n), si, ITmp + n * 16, sb, dst + ScanY(n));
        return nz;
    }

    /// <summary>ReconstructUV in one thread (with the DC error diffusion when on): levels into slot A, the chroma into yuv_out.</summary>
    private static uint ReconstructUV(ArrayView<byte> sb, ArrayView<int> si, ArrayView<int> meta, ArrayView<int> t,
        ArrayView<int> topDerr, ref RowCtx c, int mode)
    {
        int refO = BPred + UVOff(mode);
        for (int n = 0; n < 8; ++n) FTransform(sb, BIn + 16 + ScanUV(n), sb, refO + ScanUV(n), si, IUvTmp + n * 16);
        if (c.ErrDiff) CorrectDCValues(si, topDerr, c.X, meta, c.Seg, IDerrUv, IUvTmp);
        uint nz = 0;
        for (int n = 0; n < 8; ++n) nz |= (uint)QuantizeBlock(si, IUvTmp + n * 16, si, IRdA + LUv + n * 16, meta, c.Seg, 2, t) << n;
        for (int n = 0; n < 8; ++n) ITransformOne(sb, refO + ScanUV(n), si, IUvTmp + n * 16, sb, c.OutBuf + 16 + ScanUV(n));
        return nz << 16;
    }

    /// <summary>
    /// Method 5 (RD_OPT_TRELLIS): VP8Decimate's SimpleQuantize after the RD stages chose the modes: the chosen modes quantized
    /// again with the trellis (I16: running nz contexts; I4: the contexts StartI4 imports, which SimpleQuantize does not
    /// update between blocks, as in libwebp), the chroma with the error-diffusion state PickBestUV just stored. One thread
    /// per macroblock of the diagonal, between the UV stage and RecordStage.
    /// </summary>
    public static void SimpleQuantizeStage(
        Index1D g, ArrayView<byte> yuv, ArrayView<int> mbRecs, [ExclusiveWordWrites] ArrayView<byte> work, ArrayView<int> state,
        ArrayView<int> meta, ArrayView<int> t, ArrayView<int> tokens, int row, int x)
    {
        if (meta[M.Error] != 0) return;
        row += g; x -= 2 * g;   // the diagonal's macroblock of this thread
        int mbW = meta[M.MbW], mbH = meta[M.MbH];
        var preds = work.SubView(0, PredsStride(mbW) * (4 * mbH + 1));
        var yTop = work.SubView(meta[M.WorkYTopOff], 2 * mbW * 16);
        var sb = RowBytes(work, meta, row);
        var nzRow = state.SubView(meta[M.StNzOff], mbW + 1);
        var topDerr = state.SubView(meta[M.StTopDerrOff], mbW * 4);
        var coeffs = state.SubView(meta[M.StCoeffsOff], WebPLossySetupKernel.ProbaCount);
        var lc = state.SubView(meta[M.StLevelCostOff], WebPLossySetupKernel.LevelCostCount);
        var si = RowInts(state, meta, row);
        var c = MakeCtx(meta, si, mbRecs, row, x);
        var rd = LoadScore(si);
        int rec = (row * mbW + x) * M.MbStride;
        uint nz;
        if (mbRecs[rec + M.MbType] == 1)
        {
            nz = ReconstructIntra16(sb, si, meta, t, c.Seg, preds[c.PredsIdx], c.OutBuf, true, coeffs, lc, nzRow, x);
        }
        else
        {
            nz = 0;
            StartI4(sb, yTop, ref c, nzRow, si);
            for (int i4 = 0; i4 < 16; ++i4)
            {
                int bx = i4 & 3, by = i4 >> 2;
                int mode = preds[c.PredsIdx + by * c.PredsW + bx];
                int src = BIn + ScanY(i4);
                Intra4Preds(sb, BI4 + TopLeftI4(i4));
                nz |= (uint)ReconstructIntra4(sb, si, meta, t, c.Seg, IRdA + LAc + i4 * 16, src, c.OutBuf + ScanY(i4), mode, ITmp,
                    true, si[ITopNz + bx] + si[ILeftNz + by], coeffs, lc, ITrellisNodes) << i4;
                if (i4 < 15) RotateI4(sb, i4, c.OutBuf);
            }
        }
        nz |= ReconstructUV(sb, si, meta, t, topDerr, ref c, mbRecs[rec + M.MbUVMode]);
        rd.Nz = nz;
        SaveScore(si, ref rd);
    }

    /// <summary>Methods 0..2: empty every row's token buffer between the statistics window and the rest (no refresh there).</summary>
    public static void ClearRowTokensKernel(Index1D r, ArrayView<int> state, ArrayView<int> meta)
    {
        if (r < meta[M.MbH]) RowInts(state, meta, r)[IRowTokens] = 0;
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// Kernels of the VP8 inter frame encoder (Vp8InterFrameEncoderGpu). The encoder keeps the decoder's own per-macroblock state
// (Vp8MbRecord records, Vp8MvRecord vectors) and writes the bitstream from it, so what it codes is what the decoder parses:
// the near vectors and mode contexts come from Vp8NearMvs, the vectors from Vp8MvWriter, the tables from Vp8FullTables.
//
// Frame (RFC 6386 sections 9, 19.2, 19.3; libvpx bitstream.c vp8_pack_bitstream, pack_inter_mode_mvs):
//   frame tag      3 bytes: inter frame (bit 0 = 1), version 0, shown, first partition size
//   partition 0    the header: no colour space / clamping (key frames only), segmentation off, the loop filter level, one
//                  token partition, the quantizer without deltas, golden / alt-ref neither refreshed nor copied, sign biases 0,
//                  refresh_entropy_probs 1, refresh_last 1, no coefficient probability updates, mb_no_coeff_skip 1 and its
//                  probability, prob_intra / prob_last / prob_gf, no luma / chroma mode or motion vector probability updates;
//                  then per macroblock in raster order: mb_skip_coeff, is_inter_mb, the reference (LAST), the mode (ZEROMV /
//                  NEARESTMV / NEARMV / NEWMV with the vector relative to best_mv)
//   partition 1    the DCT tokens of the macroblocks with coefficients (ResidualKernel), default probabilities
//
// Motion (V1b): the VP9 encoder's pyramid search (Vp9MotionSearchKernels: its 16x16 leaves are VP8 macroblocks) gives a
// full-pixel vector per macroblock; RefineKernel moves it by half, then quarter pixels, scoring each candidate on the
// decoder's own prediction (Vp8FullInterKernel.Sample). Vectors stay inside the frame plus 16 pixels, so the decoder never
// clamps them. FrameKernel codes each vector as ZEROMV, NEARESTMV or NEARMV where it is that vector, else NEWMV.

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Kernels of <see cref="Vp8InterFrameEncoderGpu"/> (see the file header).</summary>
internal static class Vp8InterEncodeKernels
{
    /// <summary>
    /// One thread: the inter frame of the macroblocks in <paramref name="recs"/> / <paramref name="mvs"/> (the decoder's layout) and
    /// the levels in <paramref name="coeffs"/>, into <paramref name="output"/>; its length to <paramref name="outLen"/>[0].
    /// <paramref name="scratch"/> holds the first partition at 0 and the token partition at <paramref name="p1At"/>; <paramref name="tables"/>:
    /// <see cref="Vp8FullTables"/>, then the block coder's constants at <see cref="Vp8FullTables.Total"/>
    /// (<see cref="Vp8CoefBlockEncoderGpu.BuildConstsBuffer"/>). Eight storage buffers: under the ten a Mac's WebGPU allows.
    /// </summary>
    public static void FrameKernel(
        Index1D i, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> mvs, ArrayView<byte> scratch,
        ArrayView<byte> output, ArrayView<int> outLen, ArrayView<short> coeffs, ArrayView<byte> ctxs, ArrayView<int> meta,
        int mbCols, int mbRows, int qIndex, int p1At)
    {
        if (i != 0) return;
        // every macroblock is inter on LAST so far: is_inter_mb (prob_intra: the probability of intra) and the reference (prob_last:
        // of LAST) are almost free
        const int probIntra = 1, probLast = 255;
        var p0 = scratch.SubView(0, p1At);
        var p1 = scratch.SubView(p1At, scratch.Length - p1At);
        var blockConsts = tables.SubView(Vp8FullTables.Total, tables.Length - Vp8FullTables.Total);
        // prob_skip_false: how often a macroblock is NOT skipped (1 .. 255)
        int mbs = mbCols * mbRows, coded = 0;
        for (int k = 0; k < mbs; k++) coded += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.Skip] == 0 ? 1 : 0;
        int probSkipFalse = (coded * 256 + mbs / 2) / mbs;
        probSkipFalse = probSkipFalse < 1 ? 1 : probSkipFalse > 255 ? 255 : probSkipFalse;
        var bw = Vp8BoolEncoderGpu.Init();
        // segmentation off; loop filter: type 0 (normal), the level PickLevelKernel chose (meta), sharpness 0, no mode / ref
        // deltas; one token partition
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, meta[Vp8FullMeta.FilterLevel], 6);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 3);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 2);
        // quantizer: the base index, no y1 dc / y2 dc / y2 ac / uv dc / uv ac deltas
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, qIndex, 7);
        for (int k = 0; k < 5; k++) Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        // refresh_golden 0, refresh_alt 0, copy_to_golden 0, copy_to_alt 0, sign_bias_golden 0, sign_bias_alt 0
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 2);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 2);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        // refresh_entropy_probs 1, refresh_last 1
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 1, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 1, 1);
        // no coefficient probability updates (4 x 8 x 3 x 11)
        for (int k = 0; k < 1056; k++) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, tables[Vp8FullTables.UpdateCoef + k]);
        // mb_no_coeff_skip 1 and prob_skip_false; prob_intra, prob_last, prob_gf
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 1, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, probSkipFalse, 8);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, probIntra, 8);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, probLast, 8);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 128, 8);   // prob_gf: no macroblock references golden or alt-ref yet
        // no intra_16x16 / intra_chroma probability updates, no motion vector probability updates
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        for (int k = 0; k < 2 * Vp8FullContext.MvComponent; k++) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, tables[Vp8FullTables.MvUpdate + k]);

        for (int mbRow = 0; mbRow < mbRows; mbRow++)
            for (int mbCol = 0; mbCol < mbCols; mbCol++)
                WriteMacroblock(ref bw, p0, tables, recs, mvs, mbRow, mbCol, mbCols, mbRows, probSkipFalse, probIntra, probLast);
        Vp8BoolEncoderGpu.Stop(ref bw, p0);
        int first = (int)bw.OutLen;

        // the token partition: the coded macroblocks' blocks (Y2, 16 luma from position 1, 4 U, 4 V) in raster order, each with the
        // above / left "has coefficients" contexts (ctxs: 9 a macroblock column, then the 9 left ones of the row), as the decoder's
        // Vp8FullTokenKernel reads them; a skipped macroblock clears its contexts (Y2 too: every macroblock here has a Y2 block)
        var tw = Vp8BoolEncoderGpu.Init();
        long leftAt = (long)mbCols * 9;
        for (int k = 0; k < mbCols * 9 + 9; k++) ctxs[k] = 0;
        for (int mbRow = 0; mbRow < mbRows; mbRow++)
        {
            for (int k = 0; k < 9; k++) ctxs[leftAt + k] = 0;
            for (int mbCol = 0; mbCol < mbCols; mbCol++)
                WriteTokens(ref tw, p1, tables, recs, coeffs, ctxs, blockConsts, mbRow * mbCols + mbCol, (long)mbCol * 9, leftAt);
        }
        Vp8BoolEncoderGpu.Stop(ref tw, p1);
        int tokens = (int)tw.OutLen;

        // frame tag (little endian): bit 0 = 1 inter frame, bits 1..3 version 0, bit 4 shown, bits 5..23 the first partition's size
        int tag = 1 | (1 << 4) | (first << 5);
        output[0] = (byte)tag;
        output[1] = (byte)(tag >> 8);
        output[2] = (byte)(tag >> 16);
        for (int k = 0; k < first; k++) output[3 + k] = p0[k];
        for (int k = 0; k < tokens; k++) output[3 + first + k] = p1[k];
        outLen[0] = 3 + first + tokens;
    }

    /// <summary>One inter macroblock's mode info (pack_inter_mode_mvs): mb_skip_coeff, is_inter_mb, LAST, its mode and vector.</summary>
    private static void WriteMacroblock(
        ref Vp8BoolEncoderGpuState bw, ArrayView<byte> p0, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> mvs,
        int mbRow, int mbCol, int mbCols, int mbRows, int probSkipFalse, int probIntra, int probLast)
    {
        long rec = ((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size;
        long mvb = ((long)mbRow * mbCols + mbCol) * Vp8MvRecord.Stride;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, recs[rec + Vp8MbRecord.Skip], probSkipFalse);
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 1, probIntra);   // inter
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, probLast);    // LAST_FRAME

        // the neighbours as the decoder sees them (outside the frame: intra, zero vector)
        int aRef = 0, aMode = 0, aMv = 0, lRef = 0, lMode = 0, lMv = 0, alRef = 0, alMode = 0, alMv = 0;
        if (mbRow > 0)
        {
            long ar = rec - (long)mbCols * Vp8MbRecord.Size;
            aRef = recs[ar + Vp8MbRecord.RefFrame];
            aMode = recs[ar + Vp8MbRecord.YMode];
            aMv = mvs[mvb - (long)mbCols * Vp8MvRecord.Stride + Vp8MvRecord.Mb];
        }
        if (mbCol > 0)
        {
            long lr = rec - Vp8MbRecord.Size;
            lRef = recs[lr + Vp8MbRecord.RefFrame];
            lMode = recs[lr + Vp8MbRecord.YMode];
            lMv = mvs[mvb - Vp8MvRecord.Stride + Vp8MvRecord.Mb];
        }
        if ((mbRow > 0) & (mbCol > 0))
        {
            long alr = rec - ((long)mbCols + 1) * Vp8MbRecord.Size;
            alRef = recs[alr + Vp8MbRecord.RefFrame];
            alMode = recs[alr + Vp8MbRecord.YMode];
            alMv = mvs[mvb - ((long)mbCols + 1) * Vp8MvRecord.Stride + Vp8MvRecord.Mb];
        }
        // every reference here is LAST (sign bias 0)
        var near = Vp8NearMvs.Find(aRef, aMode, aMv, 0, lRef, lMode, lMv, 0, alRef, alMode, alMv, 0, 0,
            -((mbCol * 16) << 3), ((mbCols - 1 - mbCol) * 16) << 3, -((mbRow * 16) << 3), ((mbRows - 1 - mbRow) * 16) << 3);

        // the mode the vector is cheapest as: ZEROMV, NEARESTMV / NEARMV when it is that vector, else NEWMV
        int mv = mvs[mvb + Vp8MvRecord.Mb];
        int mode = mv == 0 ? Vp8MbRecord.ZeroMv : mv == near.Nearest ? Vp8MbRecord.NearestMv : mv == near.Near ? Vp8MbRecord.NearMv : Vp8MbRecord.NewMv;
        recs[rec + Vp8MbRecord.YMode] = (byte)mode;
        int mc = Vp8FullTables.ModeContexts;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == Vp8MbRecord.ZeroMv ? 0 : 1, tables[mc + near.ZeroCtx * 4 + 0]);
        if (mode == Vp8MbRecord.ZeroMv) return;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == Vp8MbRecord.NearestMv ? 0 : 1, tables[mc + near.NearestCtx * 4 + 1]);
        if (mode == Vp8MbRecord.NearestMv) return;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == Vp8MbRecord.NearMv ? 0 : 1, tables[mc + near.NearCtx * 4 + 2]);
        if (mode == Vp8MbRecord.NearMv) return;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, tables[mc + near.SplitCtx * 4 + 3]);   // NEWMV (not SPLITMV)
        Vp8MvWriter.WriteMv(ref bw, p0, tables, Vp8FullTables.DefaultMv, mvs[mvb + Vp8MvRecord.Mb], near.Best);
    }

    /// <summary>
    /// Thread = one macroblock: from the full-pixel search's vector (<paramref name="fullPel"/>, <see cref="Vp8MvRecord"/>
    /// packing), the half-pixel then the quarter-pixel neighbours and zero, each scored as the sum of absolute differences between
    /// the source luma (<paramref name="src"/>, the macroblock-aligned plane) and the decoder's prediction from the reference at
    /// <paramref name="refBase"/> in <paramref name="frames"/>, plus <paramref name="lengthCost"/> per quarter pixel of the vector.
    /// The vector stays inside the frame plus 16 pixels (libvpx's mv bounds: the decoder does not clamp it). Writes the macroblock's
    /// record (inter, LAST, skipped) and its vectors.
    /// </summary>
    public static void RefineKernel(Index1D index, ArrayView<byte> frames, ArrayView<int> itab, ArrayView<byte> src, ArrayView<int> fullPel,
        ArrayView<byte> recs, ArrayView<int> mvs, int refBase, int mbCols, int mbRows, int lengthCost)
    {
        int mb = index;
        int mbRow = mb / mbCols, mbCol = mb - mbRow * mbCols;
        int w = mbCols * 16, h = mbRows * 16;
        int lo = -((mbCol * 16) << 3) - 128, hi = (((mbCols - 1 - mbCol) * 16) << 3) + 128;
        int top = -((mbRow * 16) << 3) - 128, bottom = (((mbRows - 1 - mbRow) * 16) << 3) + 128;
        int start = fullPel[mb];
        int row = Vp8MvRecord.Row(start), col = Vp8MvRecord.Col(start);
        row = row < top ? top : row > bottom ? bottom : row;
        col = col < lo ? lo : col > hi ? hi : col;
        int bestRow = row, bestCol = col;
        int best = Cost(frames, itab, src, refBase, w, h, mbRow, mbCol, row, col, lengthCost);
        int zero = Cost(frames, itab, src, refBase, w, h, mbRow, mbCol, 0, 0, 0);
        if (zero <= best) { best = zero; bestRow = 0; bestCol = 0; }
        // half pixels (4 eighths), then quarter pixels (2) around the best so far
        for (int step = 4; step >= 2; step -= 2)
        {
            int cRow = bestRow, cCol = bestCol;
            for (int k = 0; k < 9; k++)
            {
                int r = cRow + (k / 3 - 1) * step, c = cCol + (k % 3 - 1) * step;
                if ((k == 4) | (r < top) | (r > bottom) | (c < lo) | (c > hi)) continue;
                int cost = Cost(frames, itab, src, refBase, w, h, mbRow, mbCol, r, c, lengthCost);
                if (cost < best) { best = cost; bestRow = r; bestCol = c; }
            }
        }
        long rec = (long)mb * Vp8MbRecord.Size;
        for (int k = 0; k < Vp8MbRecord.Size; k++) recs[rec + k] = 0;
        recs[rec + Vp8MbRecord.YMode] = Vp8MbRecord.NewMv;
        recs[rec + Vp8MbRecord.RefFrame] = 1;
        recs[rec + Vp8MbRecord.Skip] = 1;
        int mv = Vp8MvRecord.Pack(bestRow, bestCol);
        long mvb = (long)mb * Vp8MvRecord.Stride;
        for (int k = 0; k < Vp8MvRecord.Stride; k++) mvs[mvb + k] = mv;
    }

    /// <summary>The sum of absolute luma differences of a macroblock predicted with (row, col), plus the vector's length cost.</summary>
    private static int Cost(ArrayView<byte> frames, ArrayView<int> itab, ArrayView<byte> src, int refBase, int w, int h,
        int mbRow, int mbCol, int row, int col, int lengthCost)
    {
        int sad = 0;
        for (int k = 0; k < 256; k++)
        {
            int x = mbCol * 16 + (k & 15), y = mbRow * 16 + (k >> 4);
            int d = src[y * w + x] - Vp8FullInterKernel.Sample(frames, itab, refBase, w, h, x, y, row, col, 0);
            sad += d < 0 ? -d : d;
        }
        int ar = row < 0 ? -row : row, ac = col < 0 ? -col : col;
        return sad + lengthCost * ((ar + ac) >> 1);
    }

    /// <summary>One macroblock's tokens (Vp8CoefBlockEncoderGpu, the default probabilities), or its contexts cleared when it is skipped.</summary>
    private static void WriteTokens(ref Vp8BoolEncoderGpuState tw, ArrayView<byte> p1, ArrayView<byte> tables, ArrayView<byte> recs,
        ArrayView<short> coeffs, ArrayView<byte> ctxs, ArrayView<byte> blockConsts, int mb, long above, long left)
    {
        long cBase = (long)mb * Vp8FullTokenKernel.CoeffsPerMb;
        if (recs[(long)mb * Vp8MbRecord.Size + Vp8MbRecord.Skip] != 0)
        {
            for (int k = 0; k < 9; k++) { ctxs[above + k] = 0; ctxs[left + k] = 0; }
            return;
        }
        // block b: 0 = Y2 (type 1), 1 .. 16 luma (type 0, from position 1), 17 .. 24 U then V (type 2)
        for (int b = 0; b < 25; b++)
        {
            int type, first, ai, li;
            long at;
            if (b == 0) { type = 1; first = 0; ai = 8; li = 8; at = cBase + 24 * 16; }
            else if (b < 17) { int k = b - 1; type = 0; first = 1; ai = k & 3; li = k >> 2; at = cBase + k * 16; }
            else
            {
                int j = b - 17, plane = j >> 2, jj = j & 3;
                type = 2; first = 0; ai = 4 + plane * 2 + (jj & 1); li = 4 + plane * 2 + (jj >> 1); at = cBase + (16 + j) * 16;
            }
            int ctx = ctxs[above + ai] + ctxs[left + li];
            int eob = Vp8CoefBlockEncoderGpu.Encode(ref tw, p1, tables.SubView(Vp8FullTables.DefaultCoef + type * 264, 264), blockConsts,
                ctx, first, coeffs.SubView(at, 16));
            byte flag = (byte)(eob > 0 ? 1 : 0);
            ctxs[above + ai] = flag;
            ctxs[left + li] = flag;
        }
    }

    /// <summary>
    /// Thread = one macroblock: the residual of the source (<paramref name="src"/>, a Vp8FrameLayout frame) to the prediction
    /// in <paramref name="frames"/> at <paramref name="curBase"/>: sixteen 4x4 luma DCTs whose DCs go through the Walsh
    /// transform (Y2), four U and four V DCTs, each quantized with the frame's factors (Vp8FrameSequentialEncodeKernel's
    /// transforms and rounding: what the key frames use), stored raw in raster order as the decoder's token kernel stores them
    /// (coeffs[mb * 400 + block * 16 + position], Y2 = block 24); the record's HasCoef / Skip.
    /// </summary>
    public static void ResidualKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs,
        int curBase, int mbCols, int mbRows, int y1Ac, int y2Dc, int y2Ac, int uvDc, int uvAc)
    {
        int mb = index;
        int mbRow = mb / mbCols, mbCol = mb - mbRow * mbCols;
        int w = mbCols * 16, cw = mbCols * 8;
        long cBase = (long)mb * Vp8FullTokenKernel.CoeffsPerMb;
        int uOff = (int)Vp8FrameLayout.UOffset(mbCols, mbRows), vOff = (int)Vp8FrameLayout.VOffset(mbCols, mbRows);
        int any = 0;
        for (int b = 0; b < 16; b++)
        {
            long at = cBase + b * 16;
            Forward(frames, src, coeffs, at, curBase, 0, w, mbCol * 16 + (b & 3) * 4, mbRow * 16 + (b >> 2) * 4);
            coeffs[cBase + 24 * 16 + b] = coeffs[at];   // the DC, to the Walsh transform
            coeffs[at] = 0;
            for (int k = 1; k < 16; k++)
            {
                short q = Vp8FrameSequentialEncodeKernel.QuantS(coeffs[at + k], y1Ac);
                coeffs[at + k] = q;
                any |= q;
            }
        }
        long y2 = cBase + 24 * 16;
        Vp8FrameSequentialEncodeKernel.WalshAndQuantizeY2(
            coeffs[y2 + 0], coeffs[y2 + 1], coeffs[y2 + 2], coeffs[y2 + 3], coeffs[y2 + 4], coeffs[y2 + 5], coeffs[y2 + 6], coeffs[y2 + 7],
            coeffs[y2 + 8], coeffs[y2 + 9], coeffs[y2 + 10], coeffs[y2 + 11], coeffs[y2 + 12], coeffs[y2 + 13], coeffs[y2 + 14], coeffs[y2 + 15],
            coeffs, y2, y2Dc, y2Ac);
        for (int k = 0; k < 16; k++) any |= coeffs[y2 + k];
        for (int b = 0; b < 8; b++)
        {
            int k4 = b & 3, off = b < 4 ? uOff : vOff;
            long at = cBase + (16 + b) * 16;
            Forward(frames, src, coeffs, at, curBase + off, off, cw, mbCol * 8 + (k4 & 1) * 4, mbRow * 8 + (k4 >> 1) * 4);
            for (int k = 0; k < 16; k++)
            {
                short q = Vp8FrameSequentialEncodeKernel.QuantS(coeffs[at + k], k == 0 ? uvDc : uvAc);
                coeffs[at + k] = q;
                any |= q;
            }
        }
        long rec = (long)mb * Vp8MbRecord.Size;
        recs[rec + Vp8MbRecord.HasCoef] = (byte)(any != 0 ? 1 : 0);
        recs[rec + Vp8MbRecord.Skip] = (byte)(any != 0 ? 0 : 1);
    }

    /// <summary>The forward 4x4 DCT of the residual source - prediction at (x0, y0) of a plane (stride), into coeffs[at ..] raster.</summary>
    private static void Forward(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, long at, int predBase, int srcBase, int stride, int x0, int y0)
    {
        for (int r = 0; r < 4; r++)
        {
            int o = (y0 + r) * stride + x0;
            Vp8FrameSequentialEncodeKernel.FdctRow(
                (short)(src[srcBase + o] - frames[predBase + o]), (short)(src[srcBase + o + 1] - frames[predBase + o + 1]),
                (short)(src[srcBase + o + 2] - frames[predBase + o + 2]), (short)(src[srcBase + o + 3] - frames[predBase + o + 3]),
                out short t0, out short t1, out short t2, out short t3);
            coeffs[at + r * 4] = t0; coeffs[at + r * 4 + 1] = t1; coeffs[at + r * 4 + 2] = t2; coeffs[at + r * 4 + 3] = t3;
        }
        for (int c = 0; c < 4; c++)
        {
            Vp8FrameSequentialEncodeKernel.FdctCol(coeffs[at + c], coeffs[at + 4 + c], coeffs[at + 8 + c], coeffs[at + 12 + c],
                out short o0, out short o1, out short o2, out short o3);
            coeffs[at + c] = o0; coeffs[at + 4 + c] = o1; coeffs[at + 8 + c] = o2; coeffs[at + 12 + c] = o3;
        }
    }

    /// <summary>
    /// Thread = one row of the picture (luma rows, then U's, then V's, cropped to <paramref name="width"/> x <paramref name="height"/>):
    /// its squared error between the Vp8FrameLayout frame at <paramref name="frameBase"/> in <paramref name="frames"/> and the source
    /// (<paramref name="src"/>, the same layout), into <paramref name="sums"/>[<paramref name="sumAt"/> + row] (a row's sum fits an
    /// int: 16383 x 255^2). Scores a loop filter level (V3).
    /// </summary>
    public static void RowSseKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<int> sums,
        int frameBase, int sumAt, int mbCols, int mbRows, int width, int height)
    {
        int row = index;
        int ch = (height + 1) >> 1, cw = (width + 1) >> 1;
        int at, n;
        if (row < height) { at = row * mbCols * 16; n = width; }
        else
        {
            int k = row - height, plane = k < ch ? 0 : 1, r = plane == 0 ? k : k - ch;
            at = (int)(plane == 0 ? Vp8FrameLayout.UOffset(mbCols, mbRows) : Vp8FrameLayout.VOffset(mbCols, mbRows)) + r * mbCols * 8;
            n = cw;
        }
        int sse = 0;
        for (int x = 0; x < n; x++)
        {
            int d = frames[frameBase + at + x] - src[at + x];
            sse += d * d;
        }
        sums[sumAt + row] = sse;
    }

    /// <summary>
    /// One thread: of <paramref name="candidates"/> loop filter levels (<paramref name="levels"/>), the one whose filtered frame has
    /// the least squared error (each candidate's <paramref name="rows"/> row sums in <paramref name="sums"/>, added in 64 bits;
    /// a tie keeps the lower level) into meta[FilterLevel]: the level the frame's header signals and its reconstruction gets.
    /// </summary>
    public static void PickLevelKernel(Index1D i, ArrayView<int> sums, ArrayView<int> levels, ArrayView<int> meta, int candidates, int rows)
    {
        if (i != 0) return;
        long best = long.MaxValue;
        int level = 0;
        for (int c = 0; c < candidates; c++)
        {
            long total = 0;
            for (int r = 0; r < rows; r++) total += sums[(long)c * rows + r];
            if (total < best) { best = total; level = levels[c]; }
        }
        meta[Vp8FullMeta.FilterLevel] = level;
    }

    /// <summary>Thread = one macroblock: ZEROMV on LAST, skipped (no coefficients), its vectors 0.</summary>
    public static void ZeroMvKernel(Index1D mb, ArrayView<byte> recs, ArrayView<int> mvs)
    {
        long rec = (long)(int)mb * Vp8MbRecord.Size;
        for (int k = 0; k < Vp8MbRecord.Size; k++) recs[rec + k] = 0;
        recs[rec + Vp8MbRecord.YMode] = Vp8MbRecord.ZeroMv;
        recs[rec + Vp8MbRecord.RefFrame] = 1;
        recs[rec + Vp8MbRecord.Skip] = 1;
        long mvb = (long)(int)mb * Vp8MvRecord.Stride;
        for (int k = 0; k < Vp8MvRecord.Stride; k++) mvs[mvb + k] = 0;
    }
}

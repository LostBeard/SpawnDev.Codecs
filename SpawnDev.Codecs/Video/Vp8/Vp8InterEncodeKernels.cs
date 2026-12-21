// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// Kernels of the VP8 inter frame encoder (Vp8InterFrameEncoderGpu). The encoder keeps the decoder's own per-macroblock state
// (Vp8MbRecord records, Vp8MvRecord vectors) and writes the bitstream from it, so what it codes is what the decoder parses:
// the near vectors and mode contexts come from Vp8NearMvs, the vectors from Vp8MvWriter, the tables from Vp8FullTables.
//
// Frame (RFC 6386 sections 9, 19.2, 19.3; libvpx bitstream.c vp8_pack_bitstream, pack_inter_mode_mvs):
//   frame tag      3 bytes: inter frame (bit 0 = 1), version 0, shown, first partition size
//   partition 0    the header: no colour space / clamping (key frames only), segmentation off, loop filter level 0, one
//                  token partition, the quantizer without deltas, golden / alt-ref neither refreshed nor copied, sign biases 0,
//                  refresh_entropy_probs 1, refresh_last 1, no coefficient probability updates, mb_no_coeff_skip 1 and its
//                  probability, prob_intra / prob_last / prob_gf, no luma / chroma mode or motion vector probability updates;
//                  then per macroblock in raster order: mb_skip_coeff, is_inter_mb, the reference (LAST), the mode (ZEROMV /
//                  NEARESTMV / NEARMV / NEWMV with the vector relative to best_mv)
//   partition 1    the DCT tokens (none yet: every macroblock is skipped)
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
    /// One thread: the inter frame of the macroblocks in <paramref name="recs"/> / <paramref name="mvs"/> (the decoder's layout),
    /// into <paramref name="output"/>; its length to <paramref name="outLen"/>[0]. <paramref name="p0"/> and <paramref name="p1"/>
    /// are the two partitions' scratch. <paramref name="tables"/>: <see cref="Vp8FullTables"/>.
    /// </summary>
    public static void FrameKernel(
        Index1D i, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> mvs,
        ArrayView<byte> p0, ArrayView<byte> p1, ArrayView<byte> output, ArrayView<int> outLen,
        int mbCols, int mbRows, int qIndex, int probSkipFalse, int probIntra, int probLast, int probGolden)
    {
        if (i != 0) return;
        var bw = Vp8BoolEncoderGpu.Init();
        // segmentation off; loop filter: type 0, level 0, sharpness 0, no mode / ref deltas; one token partition
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 6);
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
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, probGolden, 8);
        // no intra_16x16 / intra_chroma probability updates, no motion vector probability updates
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        for (int k = 0; k < 2 * Vp8FullContext.MvComponent; k++) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, tables[Vp8FullTables.MvUpdate + k]);

        for (int mbRow = 0; mbRow < mbRows; mbRow++)
            for (int mbCol = 0; mbCol < mbCols; mbCol++)
                WriteMacroblock(ref bw, p0, tables, recs, mvs, mbRow, mbCol, mbCols, mbRows, probSkipFalse, probIntra, probLast);
        Vp8BoolEncoderGpu.Stop(ref bw, p0);
        int first = (int)bw.OutLen;

        // the token partition: every macroblock is skipped, so only the coder's flush
        var tw = Vp8BoolEncoderGpu.Init();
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

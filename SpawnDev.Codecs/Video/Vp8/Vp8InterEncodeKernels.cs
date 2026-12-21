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
    /// <summary>The meta block slot FrameKernel writes the frame's intra macroblock count to (no decoder kernel uses 79 .. 127).</summary>
    internal const int MetaIntraCount = 120;
    /// <summary>Meta slots of the picture's width and height (a key frame's header carries them).</summary>
    internal const int MetaWidth = 121, MetaHeight = 122;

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
        int mbCols, int mbRows, int qIndex, int p1At, int keyFrame)
    {
        if (i != 0) return;
        // every inter macroblock is on LAST so far: the reference (prob_last: the probability of LAST) is almost free
        const int probLast = 255;
        var p0 = scratch.SubView(0, p1At);
        var p1 = scratch.SubView(p1At, scratch.Length - p1At);
        var blockConsts = tables.SubView(Vp8FullTables.Total, tables.Length - Vp8FullTables.Total);
        // prob_skip_false: how often a macroblock is NOT skipped (1 .. 255)
        int mbs = mbCols * mbRows, coded = 0, intra = 0;
        for (int k = 0; k < mbs; k++)
        {
            coded += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.Skip] == 0 ? 1 : 0;
            intra += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.RefFrame] == 0 ? 1 : 0;
        }
        int probSkipFalse = (coded * 256 + mbs / 2) / mbs;
        probSkipFalse = probSkipFalse < 1 ? 1 : probSkipFalse > 255 ? 255 : probSkipFalse;
        // prob_intra: how often a macroblock is intra
        meta[MetaIntraCount] = intra;
        int probIntra = (intra * 256 + mbs / 2) / mbs;
        probIntra = probIntra < 1 ? 1 : probIntra > 255 ? 255 : probIntra;
        var bw = Vp8BoolEncoderGpu.Init();
        // a key frame: colour space 0, clamping 0 (decoders clamp)
        if (keyFrame != 0) { Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1); Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1); }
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
        if (keyFrame == 0)
        {
            // refresh_golden 0, refresh_alt 0, copy_to_golden 0, copy_to_alt 0, sign_bias_golden 0, sign_bias_alt 0
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 2);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 2);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
        }
        // refresh_entropy_probs 1; refresh_last 1 (inter frames: a key frame refreshes every reference)
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 1, 1);
        if (keyFrame == 0) Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 1, 1);
        // no coefficient probability updates (4 x 8 x 3 x 11)
        for (int k = 0; k < 1056; k++) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, tables[Vp8FullTables.UpdateCoef + k]);
        // mb_no_coeff_skip 1 and prob_skip_false; prob_intra, prob_last, prob_gf
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 1, 1);
        Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, probSkipFalse, 8);
        if (keyFrame == 0)
        {
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, probIntra, 8);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, probLast, 8);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 128, 8);   // prob_gf: no macroblock references golden or alt-ref yet
            // no intra_16x16 / intra_chroma probability updates, no motion vector probability updates
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
            Vp8BoolEncoderGpu.EncodeValue(ref bw, p0, 0, 1);
            for (int k = 0; k < 2 * Vp8FullContext.MvComponent; k++) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, tables[Vp8FullTables.MvUpdate + k]);
        }

        for (int mbRow = 0; mbRow < mbRows; mbRow++)
            for (int mbCol = 0; mbCol < mbCols; mbCol++)
            {
                if (keyFrame != 0) WriteKeyMacroblock(ref bw, p0, tables, recs, mbRow, mbCol, mbCols, probSkipFalse);
                else WriteMacroblock(ref bw, p0, tables, recs, mvs, mbRow, mbCol, mbCols, mbRows, probSkipFalse, probIntra, probLast);
            }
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

        // frame tag (little endian): bit 0 = 0 key / 1 inter frame, bits 1..3 version 0, bit 4 shown, bits 5..23 the first
        // partition's size; a key frame then the start code 9D 01 2A and the width and height (14 bits each, scale 0)
        int tag = (keyFrame != 0 ? 0 : 1) | (1 << 4) | (first << 5);
        output[0] = (byte)tag;
        output[1] = (byte)(tag >> 8);
        output[2] = (byte)(tag >> 16);
        int head = 3;
        if (keyFrame != 0)
        {
            int width = meta[MetaWidth], height = meta[MetaHeight];
            output[3] = 0x9D; output[4] = 0x01; output[5] = 0x2A;
            output[6] = (byte)width; output[7] = (byte)(width >> 8);
            output[8] = (byte)height; output[9] = (byte)(height >> 8);
            head = 10;
        }
        for (int k = 0; k < first; k++) output[head + k] = p0[k];
        for (int k = 0; k < tokens; k++) output[head + first + k] = p1[k];
        outLen[0] = head + first + tokens;
    }

    /// <summary>
    /// One key frame macroblock's mode info (vp8_kfwrite_ymode, write_bmode with the kf_bmode_prob[above][left] contexts, the
    /// uv mode): mb_skip_coeff, the luma mode on kf_ymode_tree {-B_PRED, 2, 4, 6, -DC, -V, -H, -TM}, B_PRED's sixteen sub-block
    /// modes each with the sub-block modes above and to its left as context (across the macroblock edge: the neighbour's bottom row
    /// / right column, B_DC outside the frame; a 16x16 macroblock's are the modes it implies), the chroma mode on its tree: the
    /// inverse of the decoder's Vp8FullModeKernel key frame branch.
    /// </summary>
    private static void WriteKeyMacroblock(ref Vp8BoolEncoderGpuState bw, ArrayView<byte> p0, ArrayView<byte> tables, ArrayView<byte> recs,
        int mbRow, int mbCol, int mbCols, int probSkipFalse)
    {
        long rec = ((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, recs[rec + Vp8MbRecord.Skip], probSkipFalse);
        int y = recs[rec + Vp8MbRecord.YMode];
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y == Vp8MbRecord.BPred ? 0 : 1, tables[Vp8FullTables.KfY + 0]);
        if (y != Vp8MbRecord.BPred)
        {
            Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y <= 1 ? 0 : 1, tables[Vp8FullTables.KfY + 1]);
            if (y <= 1) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y, tables[Vp8FullTables.KfY + 2]);       // DC 0, V 1
            else Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y - 2, tables[Vp8FullTables.KfY + 3]);          // H 0, TM 1
        }
        else
        {
            for (int i = 0; i < 16; i++)
            {
                int sr = i >> 2, sc = i & 3, above = 0, left = 0;
                if (sr > 0) above = recs[rec + Vp8MbRecord.BModes + (sr - 1) * 4 + sc];
                else if (mbRow > 0) above = recs[rec - (long)mbCols * Vp8MbRecord.Size + Vp8MbRecord.BModes + 12 + sc];
                if (sc > 0) left = recs[rec + Vp8MbRecord.BModes + sr * 4 + sc - 1];
                else if (mbCol > 0) left = recs[rec - Vp8MbRecord.Size + Vp8MbRecord.BModes + sr * 4 + 3];
                WriteBMode(ref bw, p0, tables, Vp8FullTables.KfB + (above * 10 + left) * 9, recs[rec + Vp8MbRecord.BModes + i]);
            }
        }
        int uv = recs[rec + Vp8MbRecord.UvMode];
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, uv == 0 ? 0 : 1, tables[Vp8FullTables.KfUv + 0]);
        if (uv != 0)
        {
            Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, uv == 1 ? 0 : 1, tables[Vp8FullTables.KfUv + 1]);
            if (uv != 1) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, uv - 2, tables[Vp8FullTables.KfUv + 2]);
        }
    }

    /// <summary>Thread = one macroblock: its inter cost "infinite" (a key frame: every macroblock intra).</summary>
    public static void AllIntraKernel(Index1D mb, ArrayView<long> costs) => costs[mb] = long.MaxValue;

    /// <summary>One inter macroblock's mode info (pack_inter_mode_mvs): mb_skip_coeff, is_inter_mb, LAST, its mode and vector.</summary>
    private static void WriteMacroblock(
        ref Vp8BoolEncoderGpuState bw, ArrayView<byte> p0, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> mvs,
        int mbRow, int mbCol, int mbCols, int mbRows, int probSkipFalse, int probIntra, int probLast)
    {
        long rec = ((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size;
        long mvb = ((long)mbRow * mbCols + mbCol) * Vp8MvRecord.Stride;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, recs[rec + Vp8MbRecord.Skip], probSkipFalse);
        if (recs[rec + Vp8MbRecord.RefFrame] == 0)
        {
            // an intra macroblock: is_inter_mb 0, the 16x16 mode on vp8_ymode_tree {-DC, 2, 4, 6, -V, -H, -TM, -B_PRED} and the chroma
            // mode on vp8_uv_mode_tree, with the inherited (here: default) inter-frame probabilities
            Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, 0, probIntra);
            int y = recs[rec + Vp8MbRecord.YMode], uv = recs[rec + Vp8MbRecord.UvMode];
            int py = Vp8FullTables.DefaultYMode, puv = Vp8FullTables.DefaultUvMode;
            Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y == 0 ? 0 : 1, tables[py + 0]);
            if (y != 0)
            {
                Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y <= 2 ? 0 : 1, tables[py + 1]);
                if (y <= 2) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y - 1, tables[py + 2]);   // V 0, H 1
                else Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, y - 3, tables[py + 3]);         // TM 0, B_PRED 1
            }
            // B_PRED: the sixteen sub-block modes on vp8_bmode_tree with the fixed inter-frame vp8_bmode_prob
            if (y == Vp8MbRecord.BPred)
                for (int k = 0; k < 16; k++) WriteBMode(ref bw, p0, tables, Vp8FullTables.BMode, recs[rec + Vp8MbRecord.BModes + k]);
            Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, uv == 0 ? 0 : 1, tables[puv + 0]);
            if (uv != 0)
            {
                Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, uv == 1 ? 0 : 1, tables[puv + 1]);
                if (uv != 1) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, uv - 2, tables[puv + 2]);   // H 0, TM 1
            }
            return;
        }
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

    /// <summary>
    /// A sub-block mode on vp8_bmode_tree (0 DC, 1 TM, 2 VE, 3 HE, 4 LD, 5 RD, 6 VR, 7 VL, 8 HD, 9 HU) with the probabilities at
    /// tables[pb ..]: the inverse of the decoder's Vp8FullModeKernel.ReadBMode.
    /// </summary>
    private static void WriteBMode(ref Vp8BoolEncoderGpuState bw, ArrayView<byte> p0, ArrayView<byte> tables, int pb, int mode)
    {
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == 0 ? 0 : 1, tables[pb + 0]);
        if (mode == 0) return;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == 1 ? 0 : 1, tables[pb + 1]);
        if (mode == 1) return;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == 2 ? 0 : 1, tables[pb + 2]);
        if (mode == 2) return;
        bool right = (mode == 4) | (mode >= 7);   // LD, VL, HD, HU
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, right ? 1 : 0, tables[pb + 3]);
        if (!right)
        {
            Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == 3 ? 0 : 1, tables[pb + 4]);
            if (mode != 3) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode - 5, tables[pb + 5]);   // RD 0, VR 1
            return;
        }
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == 4 ? 0 : 1, tables[pb + 6]);
        if (mode == 4) return;
        Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode == 7 ? 0 : 1, tables[pb + 7]);
        if (mode != 7) Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, mode - 8, tables[pb + 8]);   // HD 0, HU 1
    }

    /// <summary>One macroblock's tokens (Vp8CoefBlockEncoderGpu, the default probabilities), or its contexts cleared when it is skipped.</summary>
    private static void WriteTokens(ref Vp8BoolEncoderGpuState tw, ArrayView<byte> p1, ArrayView<byte> tables, ArrayView<byte> recs,
        ArrayView<short> coeffs, ArrayView<byte> ctxs, ArrayView<byte> blockConsts, int mb, long above, long left)
    {
        long cBase = (long)mb * Vp8FullTokenKernel.CoeffsPerMb;
        // B_PRED (and SPLITMV) macroblocks have no Y2 block: their luma blocks carry their own DC (type 3 from position 0)
        bool hasY2 = recs[(long)mb * Vp8MbRecord.Size + Vp8MbRecord.YMode] != Vp8MbRecord.BPred;
        if (recs[(long)mb * Vp8MbRecord.Size + Vp8MbRecord.Skip] != 0)
        {
            // a skipped macroblock clears its contexts; the Y2 one only when it has a Y2 block (as the decoder's token kernel)
            for (int k = 0; k < 8; k++) { ctxs[above + k] = 0; ctxs[left + k] = 0; }
            if (hasY2) { ctxs[above + 8] = 0; ctxs[left + 8] = 0; }
            return;
        }
        // block b: 0 = Y2 (type 1), 1 .. 16 luma (type 0 from position 1 after a Y2 block, else type 3 from 0), 17 .. 24 U then V (type 2)
        for (int b = hasY2 ? 0 : 1; b < 25; b++)
        {
            int type, first, ai, li;
            long at;
            if (b == 0) { type = 1; first = 0; ai = 8; li = 8; at = cBase + 24 * 16; }
            else if (b < 17) { int k = b - 1; type = hasY2 ? 0 : 3; first = hasY2 ? 1 : 0; ai = k & 3; li = k >> 2; at = cBase + k * 16; }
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
    /// Thread = one macroblock: the residual of the source (<paramref name="src"/>, a Vp8FrameLayout frame) to the prediction in
    /// <paramref name="frames"/> at <paramref name="curBase"/>, coded by <see cref="CodeLuma"/> / <see cref="CodeChroma"/> into
    /// coeffs[mb * 400 ..] as the decoder's token kernel stores them (Y2 = block 24); the record's HasCoef / Skip; its
    /// rate-distortion cost (the intra decision compares with it) into <paramref name="costs"/>[mb]. <paramref name="q"/>: y1Ac,
    /// y2Dc, y2Ac, uvDc, uvAc, lambda (<see cref="QArg"/>).
    /// </summary>
    public static void ResidualKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs,
        ArrayView<long> costs, ArrayView<int> q, int curBase, int mbCols, int mbRows)
    {
        int mb = index;
        int mbRow = mb / mbCols, mbCol = mb - mbRow * mbCols;
        long cBase = (long)mb * Vp8FullTokenKernel.CoeffsPerMb;
        int any = 0;
        long j = CodeLuma(frames, src, coeffs, cBase, curBase, mbCols, mbRow, mbCol, -1, 0, q, ref any)
            + CodeChroma(frames, src, coeffs, cBase, curBase, mbCols, mbRows, mbRow, mbCol, -1, q, ref any);
        long rec = (long)mb * Vp8MbRecord.Size;
        recs[rec + Vp8MbRecord.HasCoef] = (byte)(any != 0 ? 1 : 0);
        recs[rec + Vp8MbRecord.Skip] = (byte)(any != 0 ? 0 : 1);
        costs[mb] = j;
    }

    /// <summary>The <c>q</c> buffer of the residual and intra kernels: the frame's quantizer factors and the decision's lambda.</summary>
    internal static class QArg
    {
        public const int Y1Ac = 0, Y2Dc = 1, Y2Ac = 2, UvDc = 3, UvAc = 4, Lambda = 5, Y1Dc = 6, BPred = 7, Count = 8;
    }

    /// <summary>
    /// Thread = one macroblock of the wavefront diagonal <paramref name="diag"/> (rows from <paramref name="rowLo"/>): after the
    /// inter macroblocks are reconstructed (and the intra ones of earlier diagonals), the four 16x16 luma modes and the four
    /// chroma modes, each scored as its quantized residual's D + lambda R (prediction from the reconstructed neighbours by the
    /// decoder's rules, nothing written), against the macroblock's inter cost. Where intra is cheaper the macroblock becomes intra:
    /// its prediction is made by the decoder's own predictor (Vp8FullReconKernel.PredictBlock) and its residual coded against it,
    /// the record set (LAST -> intra, the modes, the vectors 0); the decoder's intra pass then reconstructs it. Trials use the
    /// thread's 400 coefficients past the frame's in <paramref name="coeffs"/>.
    /// </summary>
    public static void IntraKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs,
        ArrayView<int> mvs, ArrayView<long> costs, ArrayView<int> q, int curBase, int mbCols, int mbRows, int diag, int rowLo)
    {
        int mbRow = rowLo + index, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow;
        int mb = mbRow * mbCols + mbCol;
        // the thread's scratch: 16x16 trial levels (400), B_PRED's chosen levels (256), the saved luma (256), a sub-block's trial (16)
        long scratch = (long)mbCols * mbRows * Vp8FullTokenKernel.CoeffsPerMb + (long)(int)index * IntraScratch;
        long bp = scratch + 400, saved = scratch + 656, trial = scratch + 912;
        long lambda = q[QArg.Lambda];
        int w = mbCols * 16;
        long lumaBytes = Vp8FrameLayout.LumaSize(mbCols, mbRows), chromaBytes = Vp8FrameLayout.ChromaSize(mbCols, mbRows);
        var yPlane = frames.SubView(curBase, lumaBytes);
        // luma: the best 16x16 mode; a mode costs about 2 bits on the inter-frame ymode tree, is_inter_mb = 0 a few more
        long bestY = long.MaxValue;
        int yMode = 0;
        for (int m = 0; m < 4; m++)
        {
            int any = 0;
            long j = CodeLuma(frames, src, coeffs, scratch, curBase, mbCols, mbRow, mbCol, m, Dc(frames, curBase, w, mbRow, mbCol, 16), q, ref any) + 3 * lambda;
            if (j < bestY) { bestY = j; yMode = m; }
        }
        // B_PRED: sixteen 4x4 sub-blocks in order, each in the best of the ten modes (the decoder's BuildEdges / Predict4x4 on
        // the frame, which holds the sub-blocks before it reconstructed by the decoder's IdctAdd); the luma before it is saved
        for (int k = 0; k < 256; k++) coeffs[saved + k] = yPlane[(mbRow * 16 + (k >> 4)) * w + mbCol * 16 + (k & 15)];
        var s = LocalMemory.Allocate<int>(64);
        int y1Dc = q[QArg.Y1Dc], y1Ac = q[QArg.Y1Ac];
        long bModes = 0;
        long bestB = 4 * lambda;   // B_PRED on the ymode tree
        for (int i = 0; i < (q[QArg.BPred] != 0 ? 16 : 0); i++)
        {
            int sr = i >> 2, sc = i & 3, x = mbCol * 16 + sc * 4, y = mbRow * 16 + sr * 4;
            Vp8FullReconKernel.BuildEdges(yPlane, w, mbCols, mbRow, mbCol, sr, sc, s);
            long bestSub = long.MaxValue;
            int bm = 0;
            for (int m = 0; m < 10; m++)
            {
                Vp8FullReconKernel.Predict4x4(s, m);
                long j = CodeSubBlock(src, s, coeffs, trial, x, y, w, y1Dc, y1Ac, lambda) + lambda * (m == 0 ? 1 : m == 1 ? 2 : m == 2 ? 3 : 5);
                if (j < bestSub) { bestSub = j; bm = m; }
            }
            Vp8FullReconKernel.Predict4x4(s, bm);
            long at = bp + i * 16;
            CodeSubBlock(src, s, coeffs, at, x, y, w, y1Dc, y1Ac, lambda);
            for (int k = 0; k < 16; k++) yPlane[(y + (k >> 2)) * w + x + (k & 3)] = (byte)s[Vp8FullReconKernel.ScPred + k];
            Vp8FullReconKernel.IdctAdd(coeffs, at, (short)(coeffs[at] * y1Dc), y1Ac, s, yPlane, y * w + x, w);
            bModes |= (long)bm << (4 * i);
            bestB += bestSub;
        }
        bool bPred = (q[QArg.BPred] != 0) & (bestB < bestY);
        if (bPred) bestY = bestB;

        long bestUv = long.MaxValue;
        int uvMode = 0;
        for (int m = 0; m < 4; m++)
        {
            int any = 0;
            long j = CodeChroma(frames, src, coeffs, scratch, curBase, mbCols, mbRows, mbRow, mbCol, m, q, ref any) + 2 * lambda;
            if (j < bestUv) { bestUv = j; uvMode = m; }
        }
        if (bestY + bestUv + 4 * lambda >= costs[mb])
        {
            // inter stays: put back its reconstruction, which the B_PRED trial wrote over
            for (int k = 0; k < 256; k++) yPlane[(mbRow * 16 + (k >> 4)) * w + mbCol * 16 + (k & 15)] = (byte)coeffs[saved + k];
            return;
        }

        // intra: the decoder's predictions into the frame, the residual against them into the macroblock's coefficients
        int uOff = (int)Vp8FrameLayout.UOffset(mbCols, mbRows), vOff = (int)Vp8FrameLayout.VOffset(mbCols, mbRows);
        long cBase = (long)mb * Vp8FullTokenKernel.CoeffsPerMb;
        int coded = 0;
        if (bPred)
        {
            // the sub-blocks' levels as chosen (each with its own DC, no Y2 block); the frame already holds their reconstruction
            for (int k = 0; k < 256; k++) { short l = coeffs[bp + k]; coeffs[cBase + k] = l; coded |= l != 0 ? 1 : 0; }
            for (int k = 0; k < 16; k++) coeffs[cBase + 24 * 16 + k] = 0;
        }
        else
        {
            Vp8FullReconKernel.PredictBlock(yPlane, w, mbRow, mbCol, 16, yMode);
            CodeLuma(frames, src, coeffs, cBase, curBase, mbCols, mbRow, mbCol, -1, 0, q, ref coded);
        }
        Vp8FullReconKernel.PredictBlock(frames.SubView(curBase + uOff, chromaBytes), mbCols * 8, mbRow, mbCol, 8, uvMode);
        Vp8FullReconKernel.PredictBlock(frames.SubView(curBase + vOff, chromaBytes), mbCols * 8, mbRow, mbCol, 8, uvMode);
        CodeChroma(frames, src, coeffs, cBase, curBase, mbCols, mbRows, mbRow, mbCol, -1, q, ref coded);
        long rec = (long)mb * Vp8MbRecord.Size;
        recs[rec + Vp8MbRecord.RefFrame] = 0;
        recs[rec + Vp8MbRecord.YMode] = (byte)(bPred ? Vp8MbRecord.BPred : yMode);
        recs[rec + Vp8MbRecord.UvMode] = (byte)uvMode;
        recs[rec + Vp8MbRecord.HasCoef] = (byte)(coded != 0 ? 1 : 0);
        recs[rec + Vp8MbRecord.Skip] = (byte)(coded != 0 ? 0 : 1);
        // B_PRED: the chosen sub-block modes; a 16x16 mode: the ones it implies (libvpx: DC -> B_DC, V -> B_VE, H -> B_HE, TM -> B_TM)
        int implied = yMode == 1 ? 2 : yMode == 2 ? 3 : yMode == 3 ? 1 : 0;
        for (int k = 0; k < 16; k++) recs[rec + Vp8MbRecord.BModes + k] = (byte)(bPred ? (int)((bModes >> (4 * k)) & 15) : implied);
        long mvb = (long)mb * Vp8MvRecord.Stride;
        for (int k = 0; k < Vp8MvRecord.Stride; k++) mvs[mvb + k] = 0;
    }

    /// <summary>Shorts of a thread's intra scratch past the frame's levels in the coefficient buffer.</summary>
    internal const int IntraScratch = 1024;

    /// <summary>
    /// One 4x4 luma sub-block (B_PRED: its own DC, quantized with y1Dc) coded against the prediction in s[ScPred ..]: the levels
    /// into coeffs[at .. at + 16), D + lambda R returned.
    /// </summary>
    private static long CodeSubBlock(ArrayView<byte> src, ArrayView<int> s, ArrayView<short> coeffs, long at, int x0, int y0, int w,
        int y1Dc, int y1Ac, long lambda)
    {
        for (int r = 0; r < 4; r++)
        {
            int o = (y0 + r) * w + x0, p = Vp8FullReconKernel.ScPred + r * 4;
            Vp8FrameSequentialEncodeKernel.FdctRow((short)(src[o] - s[p]), (short)(src[o + 1] - s[p + 1]), (short)(src[o + 2] - s[p + 2]),
                (short)(src[o + 3] - s[p + 3]), out short t0, out short t1, out short t2, out short t3);
            coeffs[at + r * 4] = t0; coeffs[at + r * 4 + 1] = t1; coeffs[at + r * 4 + 2] = t2; coeffs[at + r * 4 + 3] = t3;
        }
        for (int c = 0; c < 4; c++)
        {
            Vp8FrameSequentialEncodeKernel.FdctCol(coeffs[at + c], coeffs[at + 4 + c], coeffs[at + 8 + c], coeffs[at + 12 + c],
                out short o0, out short o1, out short o2, out short o3);
            coeffs[at + c] = o0; coeffs[at + 4 + c] = o1; coeffs[at + 8 + c] = o2; coeffs[at + 12 + c] = o3;
        }
        long j = 0;
        int any = 0;
        for (int k = 0; k < 16; k++) j += Quantize(coeffs, at + k, k == 0 ? y1Dc : y1Ac, lambda, ref any);
        return j;
    }

    /// <summary>The 16x16 (n 16) or 8x8 (n 8) DC prediction of a macroblock's plane at <paramref name="planeBase"/> (stride), by the decoder's rule.</summary>
    private static int Dc(ArrayView<byte> frames, int planeBase, int stride, int r, int c, int n)
    {
        int x0 = c * n, y0 = r * n, log2n = n == 16 ? 4 : 3, sum = 0;
        bool haveA = r > 0, haveL = c > 0;
        if (haveA) for (int i = 0; i < n; i++) sum += frames[planeBase + (y0 - 1) * stride + x0 + i];
        if (haveL) for (int i = 0; i < n; i++) sum += frames[planeBase + (y0 + i) * stride + x0 - 1];
        if (haveA & haveL) return (sum + n) >> (log2n + 1);
        if (haveA | haveL) return (sum + (n >> 1)) >> log2n;
        return 128;
    }

    /// <summary>
    /// The prediction at (x, y) of the plane at <paramref name="planeBase"/> (stride): <paramref name="mode"/> -1 the frame's pixel
    /// there (already predicted), else the decoder's 16x16 / 8x8 rule (Vp8FullReconKernel.PredictBlock: DC <paramref name="dc"/>,
    /// V, H, TM; above row 127, left column 129 outside the frame) for the block of size n at macroblock (r, c), read from the
    /// reconstructed neighbours without writing.
    /// </summary>
    private static int Pred(ArrayView<byte> frames, int planeBase, int stride, int x, int y, int mode, int dc, int r, int c, int n)
    {
        if (mode < 0) return frames[planeBase + y * stride + x];
        if (mode == 0) return dc;
        int x0 = c * n, y0 = r * n;
        bool haveA = r > 0, haveL = c > 0;
        int a = haveA ? frames[planeBase + (y0 - 1) * stride + x] : 127;
        if (mode == 1) return a;
        int l = haveL ? frames[planeBase + y * stride + x0 - 1] : 129;
        if (mode == 2) return l;
        int tl = haveA ? (haveL ? frames[planeBase + (y0 - 1) * stride + x0 - 1] : 129) : 127;
        int p = l + a - tl;
        return p < 0 ? 0 : (p > 255 ? 255 : p);
    }

    /// <summary>
    /// The luma of a macroblock coded against its prediction (<paramref name="mode"/>: -1 the frame's pixels, else a 16x16 mode
    /// with DC <paramref name="dc"/>): sixteen 4x4 DCTs (the key frame encoder's), their AC quantized with y1Ac, their DCs through
    /// the Walsh transform quantized with y2Dc / y2Ac, the levels into coeffs[cBase ..] (blocks 0 .. 15, Y2 = 24). Returns
    /// D + lambda R in the transform's units (D the quantizer's squared error, R ~ 4 + 2 log2 |level| bits a level).
    /// </summary>
    private static long CodeLuma(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, long cBase, int curBase,
        int mbCols, int mbRow, int mbCol, int mode, int dc, ArrayView<int> q, ref int any)
    {
        int w = mbCols * 16, y1Ac = q[QArg.Y1Ac];
        long lambda = q[QArg.Lambda], j = 0, y2 = cBase + 24 * 16;
        for (int b = 0; b < 16; b++)
        {
            long at = cBase + b * 16;
            Forward(frames, src, coeffs, at, curBase, 0, w, mbCol * 16 + (b & 3) * 4, mbRow * 16 + (b >> 2) * 4, mode, dc, mbRow, mbCol, 16);
            coeffs[y2 + b] = coeffs[at];   // the DC, to the Walsh transform
            coeffs[at] = 0;
            for (int k = 1; k < 16; k++) j += Quantize(coeffs, at + k, y1Ac, lambda, ref any);
        }
        // the Walsh transform of the 16 DCs (rows, then columns: Vp8FrameSequentialEncodeKernel.WalshAndQuantizeY2's order)
        for (int r = 0; r < 4; r++)
        {
            long o = y2 + r * 4;
            Vp8FrameSequentialEncodeKernel.WalshRow(coeffs[o], coeffs[o + 1], coeffs[o + 2], coeffs[o + 3], out short t0, out short t1, out short t2, out short t3);
            coeffs[o] = t0; coeffs[o + 1] = t1; coeffs[o + 2] = t2; coeffs[o + 3] = t3;
        }
        for (int c = 0; c < 4; c++)
        {
            Vp8FrameSequentialEncodeKernel.WalshCol(coeffs[y2 + c], coeffs[y2 + 4 + c], coeffs[y2 + 8 + c], coeffs[y2 + 12 + c], out short t0, out short t1, out short t2, out short t3);
            coeffs[y2 + c] = t0; coeffs[y2 + 4 + c] = t1; coeffs[y2 + 8 + c] = t2; coeffs[y2 + 12 + c] = t3;
        }
        for (int k = 0; k < 16; k++) j += Quantize(coeffs, y2 + k, k == 0 ? q[QArg.Y2Dc] : q[QArg.Y2Ac], lambda, ref any);
        return j;
    }

    /// <summary>The chroma of a macroblock (U and V in <paramref name="mode"/>: -1 the frame's pixels, else an 8x8 mode), as <see cref="CodeLuma"/>: blocks 16 .. 23.</summary>
    private static long CodeChroma(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, long cBase, int curBase,
        int mbCols, int mbRows, int mbRow, int mbCol, int mode, ArrayView<int> q, ref int any)
    {
        int cw = mbCols * 8, uvDc = q[QArg.UvDc], uvAc = q[QArg.UvAc];
        long lambda = q[QArg.Lambda], j = 0;
        int uOff = (int)Vp8FrameLayout.UOffset(mbCols, mbRows), vOff = (int)Vp8FrameLayout.VOffset(mbCols, mbRows);
        int dcU = mode == 0 ? Dc(frames, curBase + uOff, cw, mbRow, mbCol, 8) : 0;
        int dcV = mode == 0 ? Dc(frames, curBase + vOff, cw, mbRow, mbCol, 8) : 0;
        for (int b = 0; b < 8; b++)
        {
            int k4 = b & 3, off = b < 4 ? uOff : vOff;
            long at = cBase + (16 + b) * 16;
            Forward(frames, src, coeffs, at, curBase + off, off, cw, mbCol * 8 + (k4 & 1) * 4, mbRow * 8 + (k4 >> 1) * 4, mode, b < 4 ? dcU : dcV, mbRow, mbCol, 8);
            for (int k = 0; k < 16; k++) j += Quantize(coeffs, at + k, k == 0 ? uvDc : uvAc, lambda, ref any);
        }
        return j;
    }

    /// <summary>One coefficient quantized in place (Vp8FrameSequentialEncodeKernel.QuantS's rounding); its squared error plus lambda times its bits.</summary>
    private static long Quantize(ArrayView<short> coeffs, long at, int step, long lambda, ref int any)
    {
        int v = coeffs[at];
        short level = Vp8FrameSequentialEncodeKernel.QuantS(v, step);
        coeffs[at] = level;
        long e = v - (long)level * step;
        int lv = level < 0 ? -level : level;
        any |= lv != 0 ? 1 : 0;
        int bits = 0;
        if (lv != 0) { bits = 4; for (int t = lv; t > 1; t >>= 1) bits += 2; }
        return e * e + lambda * bits;
    }

    /// <summary>The forward 4x4 DCT of source - prediction (<see cref="Pred"/>) at (x0, y0) of a plane (stride), into coeffs[at ..] raster.</summary>
    private static void Forward(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, long at, int predBase, int srcBase, int stride,
        int x0, int y0, int mode, int dc, int mbRow, int mbCol, int n)
    {
        for (int r = 0; r < 4; r++)
        {
            int y = y0 + r, o = y * stride + x0;
            Vp8FrameSequentialEncodeKernel.FdctRow(
                (short)(src[srcBase + o] - Pred(frames, predBase, stride, x0, y, mode, dc, mbRow, mbCol, n)),
                (short)(src[srcBase + o + 1] - Pred(frames, predBase, stride, x0 + 1, y, mode, dc, mbRow, mbCol, n)),
                (short)(src[srcBase + o + 2] - Pred(frames, predBase, stride, x0 + 2, y, mode, dc, mbRow, mbCol, n)),
                (short)(src[srcBase + o + 3] - Pred(frames, predBase, stride, x0 + 3, y, mode, dc, mbRow, mbCol, n)),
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

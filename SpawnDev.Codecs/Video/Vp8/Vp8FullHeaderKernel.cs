// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Full-syntax VP8 decoder, kernel 1: the frame header (RFC 6386 sections 9.2 - 9.11, 19.2; libvpx vp8_decode_frame +
// mb_mode_mv_init). ONE GPU thread parses everything after the uncompressed bytes (10 on a key frame, 3 on an inter
// frame): colour space / clamping (key frames), segmentation (map + data updates), the loop-filter header with mode/ref
// deltas, the token partition count, quantizer indices and deltas, the golden / alt-ref refresh and copy flags and sign
// biases (inter frames), refresh_entropy_probs and refresh_last, the coefficient probability updates, the skip
// probability, and on inter frames the intra / last / golden probabilities and the luma, chroma and motion vector
// probability updates. It writes the parsed values to the meta block, builds the per-segment dequantizer table, locates
// every token partition from the partition size table, and leaves the first-partition bool decoder (positioned at the
// first macroblock's mode data) in state slot 0.
//
// State a frame inherits (libvpx keeps it in VP8_COMMON / MACROBLOCKD across frames):
//   - the entropy context (ctx, Vp8FullContext): coefficient, luma / chroma mode and motion vector probabilities. A key
//     frame resets it to the defaults; a frame with refresh_entropy_probs = 0 saves it before its own updates and the next
//     frame's header puts the saved copy back (RestorePending) before anything else.
//   - segment quantizer / loop-filter values and their absolute / delta flag, and the loop-filter ref / mode deltas
//     (persist, Vp8FullPersist). A key frame resets them; an update replaces the segment values (all of them) but only the
//     deltas it sends.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Vp8;

internal static class Vp8FullHeaderKernel
{
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void HeaderKernel(
        Index1D _,
        ArrayView<byte> enc, ArrayView<int> meta, ArrayView<int> bdStates,
        ArrayView<byte> ctx, ArrayView<byte> tables, ArrayView<int> itab, ArrayView<int> persist)
    {
        int frameLen = meta[Vp8FullMeta.FrameLength];
        int p0Len = meta[Vp8FullMeta.FirstPartLen];
        int start = meta[Vp8FullMeta.HeaderStart];
        int key = meta[Vp8FullMeta.KeyFrame];

        // The previous frame decoded with refresh_entropy_probs = 0: its updates were for that frame only.
        if (persist[Vp8FullPersist.RestorePending] != 0)
        {
            for (int i = 0; i < Vp8FullContext.Size; i++) ctx[i] = ctx[Vp8FullContext.Saved + i];
            persist[Vp8FullPersist.RestorePending] = 0;
        }

        // libvpx init_frame: a key frame starts from the default context, no segment data, no loop-filter deltas.
        if (key != 0)
        {
            for (int i = 0; i < 1056; i++) ctx[Vp8FullContext.Coef + i] = tables[Vp8FullTables.DefaultCoef + i];
            for (int i = 0; i < 4; i++) ctx[Vp8FullContext.YMode + i] = tables[Vp8FullTables.DefaultYMode + i];
            for (int i = 0; i < 3; i++) ctx[Vp8FullContext.UvMode + i] = tables[Vp8FullTables.DefaultUvMode + i];
            for (int i = 0; i < 2 * Vp8FullContext.MvComponent; i++) ctx[Vp8FullContext.Mv + i] = tables[Vp8FullTables.DefaultMv + i];
            for (int i = 0; i < 8; i++) persist[Vp8FullPersist.SegQ + i] = 0;      // SegQ and SegLf
            persist[Vp8FullPersist.SegAbs] = 0;
            for (int i = 0; i < 8; i++) persist[Vp8FullPersist.RefLfDelta + i] = 0; // RefLfDelta and ModeLfDelta
        }

        var bd = Vp8BdOps.Init(enc, start, p0Len);

        if (key != 0)
        {
            Vp8BdOps.Literal(ref bd, enc, 1);                      // colour space (ignored by every decoder)
            meta[Vp8FullMeta.ClampingType] = Vp8BdOps.Literal(ref bd, enc, 1);   // decoding clamps either way
        }

        // ---- segmentation ----
        int segEnabled = Vp8BdOps.Literal(ref bd, enc, 1);
        int segUpdateMap = 0;
        for (int i = 0; i < 3; i++) meta[Vp8FullMeta.SegTreeProb + i] = 255;
        if (segEnabled != 0)
        {
            segUpdateMap = Vp8BdOps.Literal(ref bd, enc, 1);
            int segUpdateData = Vp8BdOps.Literal(ref bd, enc, 1);
            if (segUpdateData != 0)
            {
                persist[Vp8FullPersist.SegAbs] = Vp8BdOps.Literal(ref bd, enc, 1);
                for (int i = 0; i < 4; i++) persist[Vp8FullPersist.SegQ + i] = Vp8BdOps.OptionalSigned(ref bd, enc, 7);
                for (int i = 0; i < 4; i++) persist[Vp8FullPersist.SegLf + i] = Vp8BdOps.OptionalSigned(ref bd, enc, 6);
            }
            if (segUpdateMap != 0)
            {
                for (int i = 0; i < 3; i++)
                {
                    int present = Vp8BdOps.Literal(ref bd, enc, 1);
                    if (present != 0) meta[Vp8FullMeta.SegTreeProb + i] = Vp8BdOps.Literal(ref bd, enc, 8);
                }
            }
        }
        int segAbs = persist[Vp8FullPersist.SegAbs];
        meta[Vp8FullMeta.SegEnabled] = segEnabled;
        meta[Vp8FullMeta.SegUpdateMap] = segUpdateMap;
        meta[Vp8FullMeta.SegAbs] = segAbs;
        for (int i = 0; i < 4; i++)
        {
            meta[Vp8FullMeta.SegQ + i] = persist[Vp8FullPersist.SegQ + i];
            meta[Vp8FullMeta.SegLf + i] = persist[Vp8FullPersist.SegLf + i];
        }

        // ---- loop filter ----
        meta[Vp8FullMeta.FilterType] = Vp8BdOps.Literal(ref bd, enc, 1);
        meta[Vp8FullMeta.FilterLevel] = Vp8BdOps.Literal(ref bd, enc, 6);
        meta[Vp8FullMeta.Sharpness] = Vp8BdOps.Literal(ref bd, enc, 3);
        int lfDelta = Vp8BdOps.Literal(ref bd, enc, 1);
        if (lfDelta != 0)
        {
            int update = Vp8BdOps.Literal(ref bd, enc, 1);
            if (update != 0)
            {
                // Only the deltas that are sent change (libvpx keeps the others from earlier frames).
                for (int i = 0; i < 8; i++)
                {
                    if (Vp8BdOps.Literal(ref bd, enc, 1) != 0)
                    {
                        int v = Vp8BdOps.Literal(ref bd, enc, 6);
                        if (Vp8BdOps.Literal(ref bd, enc, 1) != 0) v = -v;
                        persist[Vp8FullPersist.RefLfDelta + i] = v;   // 0..3 ref deltas, 4..7 mode deltas (contiguous)
                    }
                }
            }
        }
        meta[Vp8FullMeta.LfDeltaEnabled] = lfDelta;
        for (int i = 0; i < 4; i++)
        {
            meta[Vp8FullMeta.RefLfDelta + i] = persist[Vp8FullPersist.RefLfDelta + i];
            meta[Vp8FullMeta.ModeLfDelta + i] = persist[Vp8FullPersist.ModeLfDelta + i];
        }

        // ---- partitions + quantizer ----
        int log2Parts = Vp8BdOps.Literal(ref bd, enc, 2);
        meta[Vp8FullMeta.Log2Parts] = log2Parts;
        meta[Vp8FullMeta.NumParts] = 1 << log2Parts;

        int baseQ = Vp8BdOps.Literal(ref bd, enc, 7);
        int y1DcDelta = Vp8BdOps.OptionalSigned(ref bd, enc, 4);
        int y2DcDelta = Vp8BdOps.OptionalSigned(ref bd, enc, 4);
        int y2AcDelta = Vp8BdOps.OptionalSigned(ref bd, enc, 4);
        int uvDcDelta = Vp8BdOps.OptionalSigned(ref bd, enc, 4);
        int uvAcDelta = Vp8BdOps.OptionalSigned(ref bd, enc, 4);

        // ---- reference buffer updates (all implied on a key frame) ----
        int refreshGolden = 1, refreshAlt = 1, copyGolden = 0, copyAlt = 0, signGolden = 0, signAlt = 0;
        if (key == 0)
        {
            refreshGolden = Vp8BdOps.Literal(ref bd, enc, 1);
            refreshAlt = Vp8BdOps.Literal(ref bd, enc, 1);
            if (refreshGolden == 0) copyGolden = Vp8BdOps.Literal(ref bd, enc, 2);
            if (refreshAlt == 0) copyAlt = Vp8BdOps.Literal(ref bd, enc, 2);
            signGolden = Vp8BdOps.Literal(ref bd, enc, 1);
            signAlt = Vp8BdOps.Literal(ref bd, enc, 1);
        }
        meta[Vp8FullMeta.RefreshGolden] = refreshGolden;
        meta[Vp8FullMeta.RefreshAlt] = refreshAlt;
        meta[Vp8FullMeta.CopyToGolden] = copyGolden;
        meta[Vp8FullMeta.CopyToAlt] = copyAlt;
        meta[Vp8FullMeta.SignBiasGolden] = signGolden;
        meta[Vp8FullMeta.SignBiasAlt] = signAlt;

        int refreshEntropy = Vp8BdOps.Literal(ref bd, enc, 1);
        meta[Vp8FullMeta.RefreshEntropy] = refreshEntropy;
        if (refreshEntropy == 0)
        {
            // libvpx: lfc = fc now, fc = lfc after the frame (this frame's updates below are for this frame only)
            for (int i = 0; i < Vp8FullContext.Size; i++) ctx[Vp8FullContext.Saved + i] = ctx[i];
            persist[Vp8FullPersist.RestorePending] = 1;
        }
        int refreshLast = 1;
        if (key == 0) refreshLast = Vp8BdOps.Literal(ref bd, enc, 1);
        meta[Vp8FullMeta.RefreshLast] = refreshLast;

        // ---- coefficient probability updates (4 x 8 x 3 x 11 = 1056 entries, onto the inherited context) ----
        for (int i = 0; i < 1056; i++)
        {
            int upd = Vp8BdOps.Bool(ref bd, enc, tables[Vp8FullTables.UpdateCoef + i]);
            if (upd != 0) ctx[Vp8FullContext.Coef + i] = (byte)Vp8BdOps.Literal(ref bd, enc, 8);
        }

        int noSkip = Vp8BdOps.Literal(ref bd, enc, 1);
        int probSkip = 0;
        if (noSkip != 0) probSkip = Vp8BdOps.Literal(ref bd, enc, 8);
        meta[Vp8FullMeta.MbNoSkipCoeff] = noSkip;
        meta[Vp8FullMeta.ProbSkipFalse] = probSkip;

        // ---- inter frames: reference probabilities and the mode / motion vector probability updates ----
        if (key == 0)
        {
            meta[Vp8FullMeta.ProbIntra] = Vp8BdOps.Literal(ref bd, enc, 8);
            meta[Vp8FullMeta.ProbLast] = Vp8BdOps.Literal(ref bd, enc, 8);
            meta[Vp8FullMeta.ProbGolden] = Vp8BdOps.Literal(ref bd, enc, 8);
            if (Vp8BdOps.Literal(ref bd, enc, 1) != 0)
                for (int i = 0; i < 4; i++) ctx[Vp8FullContext.YMode + i] = (byte)Vp8BdOps.Literal(ref bd, enc, 8);
            if (Vp8BdOps.Literal(ref bd, enc, 1) != 0)
                for (int i = 0; i < 3; i++) ctx[Vp8FullContext.UvMode + i] = (byte)Vp8BdOps.Literal(ref bd, enc, 8);
            // libvpx read_mvcontexts: a 7-bit value x becomes the probability x << 1 (1 for x = 0)
            for (int i = 0; i < 2 * Vp8FullContext.MvComponent; i++)
            {
                if (Vp8BdOps.Bool(ref bd, enc, tables[Vp8FullTables.MvUpdate + i]) != 0)
                {
                    int x = Vp8BdOps.Literal(ref bd, enc, 7);
                    ctx[Vp8FullContext.Mv + i] = (byte)(x != 0 ? x << 1 : 1);
                }
            }
        }

        // ---- per-segment dequantizers (libvpx vp8cx_init_de_quantizer + vp8_mb_init_dequantizer) ----
        for (int seg = 0; seg < 4; seg++)
        {
            int q = baseQ;
            if (segEnabled != 0)
            {
                int sq = persist[Vp8FullPersist.SegQ + seg];
                q = segAbs != 0 ? sq : baseQ + sq;
                q = q < 0 ? 0 : (q > 127 ? 127 : q);
            }
            int d = seg * 6 + Vp8FullMeta.Dequant;
            meta[d + 0] = itab[Vp8FullIntTables.DcQ + Clamp127(q + y1DcDelta)];
            meta[d + 1] = itab[Vp8FullIntTables.AcQ + q];
            meta[d + 2] = itab[Vp8FullIntTables.DcQ + Clamp127(q + y2DcDelta)] * 2;
            int y2ac = (itab[Vp8FullIntTables.AcQ + Clamp127(q + y2AcDelta)] * 101581) >> 16;
            meta[d + 3] = y2ac < 8 ? 8 : y2ac;
            int uvdc = itab[Vp8FullIntTables.DcQ + Clamp127(q + uvDcDelta)];
            meta[d + 4] = uvdc > 132 ? 132 : uvdc;
            meta[d + 5] = itab[Vp8FullIntTables.AcQ + Clamp127(q + uvAcDelta)];
        }

        // The first-partition decoder continues with the macroblock modes.
        int error = 0;
        if (bd.Err != 0) error = (int)Vp8DecodeError.FirstPartitionTruncated;
        Vp8BdOps.Save(bdStates, 0, bd);

        // ---- token partitions (RFC 6386 section 9.5) ----
        int nparts = 1 << log2Parts;
        int tokenStart = start + p0Len;
        int tableBytes = 3 * (nparts - 1);
        int offset = tokenStart + tableBytes;
        bool tableBad = (error == 0) & (offset > frameLen);
        if (tableBad) error = (int)Vp8DecodeError.PartitionTableTruncated;
        for (int p = 0; p < nparts; p++)
        {
            int pStart = offset;
            int len = 0;
            if (error == 0)
            {
                if (p < nparts - 1)
                {
                    int t = tokenStart + 3 * p;
                    len = enc[t] | (enc[t + 1] << 8) | (enc[t + 2] << 16);
                    if (pStart + len > frameLen) { error = (int)Vp8DecodeError.TokenPartitionExceedsFrame; len = 0; }
                }
                else
                {
                    len = frameLen - pStart;
                }
                var tp = Vp8BdOps.Init(enc, pStart, len);
                Vp8BdOps.Save(bdStates, 1 + p, tp);
                offset = pStart + len;
            }
        }
        meta[Vp8FullMeta.Error] = error;
    }

    private static int Clamp127(int v) => v < 0 ? 0 : (v > 127 ? 127 : v);
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Full-syntax VP8 decoder, kernel 2: per-macroblock mode info from the first partition (RFC 6386 sections 11, 16, 17;
// libvpx decodemv.c), ONE macroblock row per launch (one GPU thread; the bool decoder state is picked up from and put back
// into the state buffer, so no launch runs for long). Per macroblock, in stream order:
//   segment id (only when the segment map is being updated; else 0 on a key frame, the previous frame's on an inter
//   frame), mb_skip_coeff (only with mb_no_coeff_skip), then
//   key frame: the 16x16 luma mode (key-frame tree), for B_PRED the 16 sub-block modes (kf_bmode_prob[above][left]
//     contexts), and the chroma mode;
//   inter frame: intra or inter (prob_intra). Intra: luma mode from the inherited ymode probabilities, B_PRED sub-blocks
//     with the fixed vp8_bmode_prob, chroma mode. Inter: the reference frame (last / golden / alt-ref), the near / nearest
//     vectors of the above, left and above-left macroblocks (sign-bias corrected, libvpx read_mb_modes_mv), the mode from
//     vp8_mode_contexts, and the vector: NEAREST / NEAR (clamped to the frame + 16 pixels), ZERO, NEW (read + best), or
//     SPLIT (16x8 / 8x16 / 8x8 / 4x4 partitions, each LEFT / ABOVE / ZERO / NEW from the left and above sub-block vectors).
// The record carries 16 sub-block modes: the signalled ones for B_PRED, the implied ones (DC->B_DC, V->B_VE, H->B_HE,
// TM->B_TM) otherwise, so the next macroblock's key-frame contexts read them uniformly (neighbours outside the frame are
// B_DC_PRED). Motion vectors go to the vector buffer (Vp8MvRecord); neighbours outside the frame are intra with a zero
// vector, exactly libvpx's zeroed mode-info border.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Layout of the constant byte table the full decoder kernels share (libvpx's VP8 tables).</summary>
internal static class Vp8FullTables
{
    public const int Zigzag = 0;          // 16
    public const int Bands = 16;          // 17 (the 17th is the sentinel read after position 15)
    public const int Cat3 = 33;           // 3
    public const int Cat4 = 36;           // 4
    public const int Cat5 = 40;           // 5
    public const int Cat6 = 45;           // 11
    public const int KfY = 56;            // 4: key-frame luma mode tree probabilities
    public const int KfUv = 60;           // 3: key-frame chroma mode tree probabilities
    public const int KfB = 64;            // 10 x 10 x 9: kf_bmode_prob[above][left][node]
    public const int DefaultCoef = 964;   // 1056: default coefficient probabilities (the key-frame reset)
    public const int UpdateCoef = 2020;   // 1056: probabilities of a coefficient probability update
    public const int DefaultYMode = 3076; // 4: vp8_ymode_prob (inter-frame luma modes, the key-frame reset)
    public const int DefaultUvMode = 3080;// 3: vp8_uv_mode_prob
    public const int BMode = 3083;        // 9: vp8_bmode_prob (inter-frame B_PRED sub-block modes, never updated)
    public const int DefaultMv = 3092;    // 38: vp8_default_mv_context (row, column)
    public const int MvUpdate = 3130;     // 38: vp8_mv_update_probs
    public const int ModeContexts = 3168; // 6 x 4: vp8_mode_contexts
    public const int SubMvRef = 3192;     // 8 x 3: vp8_sub_mv_ref_prob3 (left / above sub-block vector context)
    public const int SplitFill = 3216;    // 4 x 16: mbsplit_fill_offset (sub-blocks of each partition, in partition order)
    public const int SplitFirst = 3280;   // 4 x 16: vp8_mbsplit_offset (first sub-block of each partition)
    public const int Total = 3344;

    public static byte[] Build()
    {
        var t = new byte[Total];
        Array.Copy(Vp8CoefTables.ZigzagScan, 0, t, Zigzag, 16);
        Array.Copy(Vp8CoefTables.CoefBands, 0, t, Bands, 17);
        Array.Copy(Vp8CoefTables.Cat3Probs, 0, t, Cat3, 3);
        Array.Copy(Vp8CoefTables.Cat4Probs, 0, t, Cat4, 4);
        Array.Copy(Vp8CoefTables.Cat5Probs, 0, t, Cat5, 5);
        Array.Copy(Vp8CoefTables.Cat6Probs, 0, t, Cat6, 11);
        byte[] ky = { 145, 156, 163, 128 };
        byte[] kuv = { 142, 114, 183 };
        Array.Copy(ky, 0, t, KfY, 4);
        Array.Copy(kuv, 0, t, KfUv, 3);
        for (int a = 0; a < 10; a++)
            for (int l = 0; l < 10; l++)
                for (int n = 0; n < 9; n++)
                    t[KfB + (a * 10 + l) * 9 + n] = Vp8KfBmodeProbs.Probs[a, l, n];
        Array.Copy(Vp8FrameSetupKernel.BuildDefaultCoefProbs(), 0, t, DefaultCoef, 1056);
        Array.Copy(Vp8FrameSetupKernel.BuildUpdateCoefProbs(), 0, t, UpdateCoef, 1056);
        Copy(t, DefaultYMode, 112, 86, 140, 37);
        Copy(t, DefaultUvMode, 162, 101, 204);
        Copy(t, BMode, 120, 90, 79, 133, 87, 85, 80, 111, 151);
        Copy(t, DefaultMv,
            162, 128, 225, 146, 172, 147, 214, 39, 156, 128, 129, 132, 75, 145, 178, 206, 239, 254, 254,
            164, 128, 204, 170, 119, 235, 140, 230, 228, 128, 130, 130, 74, 148, 180, 203, 236, 254, 254);
        Copy(t, MvUpdate,
            237, 246, 253, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 250, 250, 252, 254, 254,
            231, 243, 245, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 251, 251, 254, 254, 254);
        Copy(t, ModeContexts,
            7, 1, 1, 143,
            14, 18, 14, 107,
            135, 64, 57, 68,
            60, 56, 128, 65,
            159, 134, 128, 34,
            234, 188, 128, 28);
        Copy(t, SubMvRef,
            147, 136, 18,
            223, 1, 34,
            106, 145, 1,
            208, 1, 1,
            179, 121, 1,
            223, 1, 34,
            179, 121, 1,
            208, 1, 1);
        Copy(t, SplitFill,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
            0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        Copy(t, SplitFirst,
            0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 2, 8, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        return t;
    }

    private static void Copy(byte[] t, int at, params int[] v)
    {
        for (int i = 0; i < v.Length; i++) t[at + i] = (byte)v[i];
    }
}

/// <summary>Layout of the constant int table: the quantizer lookups and the motion-compensation filter taps.</summary>
internal static class Vp8FullIntTables
{
    public const int DcQ = 0;             // 128
    public const int AcQ = 128;           // 128
    public const int SixTap = 256;        // 8 x 6: vp8_sub_pel_filters
    public const int Bilinear = 304;      // 8 x 2: vp8_bilinear_filters
    public const int Total = 320;

    public static int[] Build()
    {
        var t = new int[Total];
        Array.Copy(Vp8FrameSetupKernel.BuildDcQLookup(), 0, t, DcQ, 128);
        Array.Copy(Vp8FrameSetupKernel.BuildAcQLookup(), 0, t, AcQ, 128);
        int[] six =
        {
            0, 0, 128, 0, 0, 0,
            0, -6, 123, 12, -1, 0,
            2, -11, 108, 36, -8, 1,
            0, -9, 93, 50, -6, 0,
            3, -16, 77, 77, -16, 3,
            0, -6, 50, 93, -9, 0,
            1, -8, 36, 108, -11, 2,
            0, -1, 12, 123, -6, 0,
        };
        Array.Copy(six, 0, t, SixTap, 48);
        for (int i = 0; i < 8; i++)
        {
            t[Bilinear + i * 2] = 128 - 16 * i;
            t[Bilinear + i * 2 + 1] = 16 * i;
        }
        return t;
    }
}

internal static class Vp8FullModeKernel
{
    public static void ModeKernel(
        Index1D _,
        ArrayView<byte> enc, ArrayView<int> meta, ArrayView<int> bdStates,
        ArrayView<byte> recs, ArrayView<byte> tables, ArrayView<byte> ctx, ArrayView<int> mvs, int mbRow)
    {
        if (meta[Vp8FullMeta.Error] != 0) return;
        int mbCols = meta[Vp8FullMeta.MbCols];
        int mbRows = meta[Vp8FullMeta.MbRows];
        int key = meta[Vp8FullMeta.KeyFrame];
        int segUpdateMap = meta[Vp8FullMeta.SegUpdateMap];
        int segP0 = meta[Vp8FullMeta.SegTreeProb + 0];
        int segP1 = meta[Vp8FullMeta.SegTreeProb + 1];
        int segP2 = meta[Vp8FullMeta.SegTreeProb + 2];
        int noSkip = meta[Vp8FullMeta.MbNoSkipCoeff];
        int probSkip = meta[Vp8FullMeta.ProbSkipFalse];
        var bd = Vp8BdOps.Load(bdStates, 0);

        for (int mbCol = 0; mbCol < mbCols; mbCol++)
        {
            long mb = (long)mbRow * mbCols + mbCol;
            long rec = mb * Vp8MbRecord.Size;
            long mvb = mb * Vp8MvRecord.Stride;

            int seg = 0;
            if (segUpdateMap != 0)
            {
                int s0 = Vp8BdOps.Bool(ref bd, enc, segP0);
                if (s0 == 0) seg = Vp8BdOps.Bool(ref bd, enc, segP1);
                else seg = 2 + Vp8BdOps.Bool(ref bd, enc, segP2);
            }
            else if (key == 0)
            {
                seg = recs[rec + Vp8MbRecord.Segment];   // an inter frame keeps the map (libvpx mode info persists)
            }
            int skip = 0;
            if (noSkip != 0) skip = Vp8BdOps.Bool(ref bd, enc, probSkip);

            int yMode;
            int uvMode = 0;
            int refFrame = 0;
            int needClamp = 0;
            int partitioning = 0;
            int mbMv = 0;
            bool isInter = false;
            if (key != 0)
            {
                // 16x16 luma mode: kf_ymode_tree {-B_PRED, 2, 4, 6, -DC, -V, -H, -TM}, probs {145, 156, 163, 128}.
                int b0 = Vp8BdOps.Bool(ref bd, enc, tables[Vp8FullTables.KfY + 0]);
                if (b0 == 0)
                {
                    yMode = 4;
                }
                else
                {
                    int b1 = Vp8BdOps.Bool(ref bd, enc, tables[Vp8FullTables.KfY + 1]);
                    if (b1 == 0) yMode = Vp8BdOps.Bool(ref bd, enc, tables[Vp8FullTables.KfY + 2]);       // 0 DC, 1 V
                    else yMode = 2 + Vp8BdOps.Bool(ref bd, enc, tables[Vp8FullTables.KfY + 3]);           // 2 H, 3 TM
                }
                if (yMode == 4)
                {
                    for (int i = 0; i < 16; i++)
                    {
                        int sr = i >> 2;
                        int sc = i & 3;
                        int above = 0;
                        if (sr > 0) above = recs[rec + Vp8MbRecord.BModes + (sr - 1) * 4 + sc];
                        else if (mbRow > 0) above = recs[rec - (long)mbCols * Vp8MbRecord.Size + Vp8MbRecord.BModes + 12 + sc];
                        int left = 0;
                        if (sc > 0) left = recs[rec + Vp8MbRecord.BModes + sr * 4 + sc - 1];
                        else if (mbCol > 0) left = recs[rec - Vp8MbRecord.Size + Vp8MbRecord.BModes + sr * 4 + 3];
                        int pb = Vp8FullTables.KfB + (above * 10 + left) * 9;
                        recs[rec + Vp8MbRecord.BModes + i] = (byte)ReadBMode(ref bd, enc, tables, pb);
                    }
                }
                uvMode = ReadUvMode(ref bd, enc, tables, Vp8FullTables.KfUv);
            }
            else if (Vp8BdOps.Bool(ref bd, enc, meta[Vp8FullMeta.ProbIntra]) == 0)
            {
                // Intra macroblock of an inter frame: vp8_ymode_tree {-DC, 2, 4, 6, -V, -H, -TM, -B_PRED}, inherited probabilities.
                int c0 = Vp8BdOps.Bool(ref bd, enc, ctx[Vp8FullContext.YMode + 0]);
                if (c0 == 0)
                {
                    yMode = 0;
                }
                else if (Vp8BdOps.Bool(ref bd, enc, ctx[Vp8FullContext.YMode + 1]) == 0)
                {
                    yMode = 1 + Vp8BdOps.Bool(ref bd, enc, ctx[Vp8FullContext.YMode + 2]);              // 1 V, 2 H
                }
                else
                {
                    yMode = 3 + Vp8BdOps.Bool(ref bd, enc, ctx[Vp8FullContext.YMode + 3]);              // 3 TM, 4 B_PRED
                }
                if (yMode == 4)
                    for (int i = 0; i < 16; i++)
                        recs[rec + Vp8MbRecord.BModes + i] = (byte)ReadBMode(ref bd, enc, tables, Vp8FullTables.BMode);
                uvMode = ReadUvModeCtx(ref bd, enc, ctx);
            }
            else
            {
                isInter = true;
                refFrame = 1;
                if (Vp8BdOps.Bool(ref bd, enc, meta[Vp8FullMeta.ProbLast]) != 0)
                    refFrame = 2 + Vp8BdOps.Bool(ref bd, enc, meta[Vp8FullMeta.ProbGolden]);
                int signHere = SignBias(meta, refFrame);

                // Neighbours: above, left, above-left (outside the frame: intra, zero vector, DC mode).
                int aRef = 0, aMode = 0, aMv = 0;
                int lRef = 0, lMode = 0, lMv = 0;
                int alRef = 0, alMode = 0, alMv = 0;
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

                // libvpx read_mb_modes_mv: near_mvs[0..3] (0 = the zero "intra" slot), cnt[0..3]
                int nm1 = 0, nm2 = 0, nm3 = 0;
                int cn0 = 0, cn1 = 0, cn2 = 0, cn3 = 0;
                int ni = 0;
                if (aRef != 0)
                {
                    if (aMv != 0)
                    {
                        ni = 1;
                        nm1 = Bias(aMv, SignBias(meta, aRef), signHere);
                    }
                    if (ni == 0) cn0 += 2; else cn1 += 2;
                }
                if (lRef != 0)
                {
                    if (lMv != 0)
                    {
                        int t = Bias(lMv, SignBias(meta, lRef), signHere);
                        int cur = ni == 0 ? 0 : nm1;
                        if (t != cur) { ni++; if (ni == 1) nm1 = t; else nm2 = t; }
                        if (ni == 0) cn0 += 2; else if (ni == 1) cn1 += 2; else cn2 += 2;
                    }
                    else
                    {
                        cn0 += 2;
                    }
                }
                if (alRef != 0)
                {
                    if (alMv != 0)
                    {
                        int t = Bias(alMv, SignBias(meta, alRef), signHere);
                        int cur = ni == 0 ? 0 : (ni == 1 ? nm1 : nm2);
                        if (t != cur)
                        {
                            ni++;
                            if (ni == 1) nm1 = t; else if (ni == 2) nm2 = t; else nm3 = t;
                        }
                        if (ni == 0) cn0 += 1; else if (ni == 1) cn1 += 1; else if (ni == 2) cn2 += 1; else cn3 += 1;
                    }
                    else
                    {
                        cn0 += 1;
                    }
                }

                // Edges in eighth pixels (libvpx mb_to_*_edge).
                int toLeft = -((mbCol * 16) << 3);
                int toRight = ((mbCols - 1 - mbCol) * 16) << 3;
                int toTop = -((mbRow * 16) << 3);
                int toBottom = ((mbRows - 1 - mbRow) * 16) << 3;

                int mc = Vp8FullTables.ModeContexts;
                if (Vp8BdOps.Bool(ref bd, enc, tables[mc + cn0 * 4 + 0]) == 0)
                {
                    yMode = Vp8MbRecord.ZeroMv;
                    mbMv = 0;
                }
                else
                {
                    // Three distinct vectors: the above-left one may merge with NEAREST.
                    int curNm = ni == 0 ? 0 : (ni == 1 ? nm1 : (ni == 2 ? nm2 : nm3));
                    if ((cn3 > 0) & (curNm == nm1)) cn1 += 1;
                    if (cn2 > cn1)
                    {
                        int tc = cn1; cn1 = cn2; cn2 = tc;
                        int tm = nm1; nm1 = nm2; nm2 = tm;
                    }
                    if (Vp8BdOps.Bool(ref bd, enc, tables[mc + cn1 * 4 + 1]) == 0)
                    {
                        yMode = Vp8MbRecord.NearestMv;
                        mbMv = ClampMv2(nm1, toLeft, toRight, toTop, toBottom);
                    }
                    else if (Vp8BdOps.Bool(ref bd, enc, tables[mc + cn2 * 4 + 2]) == 0)
                    {
                        yMode = Vp8MbRecord.NearMv;
                        mbMv = ClampMv2(nm2, toLeft, toRight, toTop, toBottom);
                    }
                    else
                    {
                        // best_mv = near_mvs[CNT_INTRA + (cnt[NEAREST] >= cnt[INTRA])], clamped
                        int best = cn1 >= cn0 ? nm1 : 0;
                        best = ClampMv2(best, toLeft, toRight, toTop, toBottom);
                        int bRow = Vp8MvRecord.Row(best), bCol = Vp8MvRecord.Col(best);
                        int lo = toLeft - 128, hi = toRight + 128, top = toTop - 128, bottom = toBottom + 128;
                        cn3 = (aMode == Vp8MbRecord.SplitMv ? 2 : 0) + (lMode == Vp8MbRecord.SplitMv ? 2 : 0)
                            + (alMode == Vp8MbRecord.SplitMv ? 1 : 0);
                        if (Vp8BdOps.Bool(ref bd, enc, tables[mc + cn3 * 4 + 3]) != 0)
                        {
                            yMode = Vp8MbRecord.SplitMv;
                            // libvpx decode_split_mv: s = 3 (4x4) | 2 (8x8) | read(150) (0 16x8, 1 8x16), probs {110, 111, 150}
                            int sp = 3, num = 16;
                            if (Vp8BdOps.Bool(ref bd, enc, 110) != 0)
                            {
                                sp = 2; num = 4;
                                if (Vp8BdOps.Bool(ref bd, enc, 111) != 0) { sp = Vp8BdOps.Bool(ref bd, enc, 150); num = 2; }
                            }
                            partitioning = sp;
                            int fillCount = 16 / num;
                            for (int j = 0; j < num; j++)
                            {
                                int k = tables[Vp8FullTables.SplitFirst + sp * 16 + j];
                                int leftMv;
                                if ((k & 3) == 0)
                                    leftMv = lMode != Vp8MbRecord.SplitMv ? lMv : mvs[mvb - Vp8MvRecord.Stride + k + 3];
                                else
                                    leftMv = mvs[mvb + k - 1];
                                int aboveMv;
                                if ((k >> 2) == 0)
                                    aboveMv = aMode != Vp8MbRecord.SplitMv ? aMv : mvs[mvb - (long)mbCols * Vp8MvRecord.Stride + k + 12];
                                else
                                    aboveMv = mvs[mvb + k - 4];
                                int lez = leftMv == 0 ? 1 : 0;
                                int aez = aboveMv == 0 ? 1 : 0;
                                int lea = leftMv == aboveMv ? 1 : 0;
                                int pb = Vp8FullTables.SubMvRef + ((aez << 2) | (lez << 1) | lea) * 3;
                                int blockMv;
                                if (Vp8BdOps.Bool(ref bd, enc, tables[pb + 0]) == 0)
                                {
                                    blockMv = leftMv;
                                }
                                else if (Vp8BdOps.Bool(ref bd, enc, tables[pb + 1]) == 0)
                                {
                                    blockMv = aboveMv;
                                }
                                else if (Vp8BdOps.Bool(ref bd, enc, tables[pb + 2]) == 0)
                                {
                                    blockMv = 0;
                                }
                                else
                                {
                                    int row = ReadMvComponent(ref bd, enc, ctx, Vp8FullContext.Mv) * 2 + bRow;
                                    int col = ReadMvComponent(ref bd, enc, ctx, Vp8FullContext.Mv + Vp8FullContext.MvComponent) * 2 + bCol;
                                    blockMv = Vp8MvRecord.Pack(row, col);
                                }
                                needClamp |= OutOfBounds(blockMv, lo, hi, top, bottom);
                                for (int f = 0; f < fillCount; f++)
                                    mvs[mvb + tables[Vp8FullTables.SplitFill + sp * 16 + j * fillCount + f]] = blockMv;
                            }
                            mbMv = mvs[mvb + 15];
                        }
                        else
                        {
                            yMode = Vp8MbRecord.NewMv;
                            int row = ReadMvComponent(ref bd, enc, ctx, Vp8FullContext.Mv) * 2 + bRow;
                            int col = ReadMvComponent(ref bd, enc, ctx, Vp8FullContext.Mv + Vp8FullContext.MvComponent) * 2 + bCol;
                            mbMv = Vp8MvRecord.Pack(row, col);
                            needClamp = OutOfBounds(mbMv, lo, hi, top, bottom);
                        }
                    }
                }
            }

            if (!isInter)
            {
                if (yMode != 4)
                {
                    // implied sub-block mode: DC->B_DC(0), V->B_VE(2), H->B_HE(3), TM->B_TM(1)
                    int implied = 0;
                    if (yMode == 1) implied = 2;
                    else if (yMode == 2) implied = 3;
                    else if (yMode == 3) implied = 1;
                    for (int i = 0; i < 16; i++) recs[rec + Vp8MbRecord.BModes + i] = (byte)implied;
                }
                for (int i = 0; i < Vp8MvRecord.Stride; i++) mvs[mvb + i] = 0;
            }
            else
            {
                for (int i = 0; i < 16; i++) recs[rec + Vp8MbRecord.BModes + i] = 0;
                if (yMode != Vp8MbRecord.SplitMv)
                    for (int i = 0; i < 16; i++) mvs[mvb + i] = mbMv;
                mvs[mvb + Vp8MvRecord.Mb] = mbMv;
            }

            recs[rec + Vp8MbRecord.YMode] = (byte)yMode;
            recs[rec + Vp8MbRecord.UvMode] = (byte)uvMode;
            recs[rec + Vp8MbRecord.Segment] = (byte)seg;
            recs[rec + Vp8MbRecord.Skip] = (byte)skip;
            recs[rec + Vp8MbRecord.HasCoef] = 0;
            recs[rec + Vp8MbRecord.RefFrame] = (byte)refFrame;
            recs[rec + Vp8MbRecord.NeedClamp] = (byte)needClamp;
            recs[rec + Vp8MbRecord.Partitioning] = (byte)partitioning;
        }

        Vp8BdOps.Save(bdStates, 0, bd);
        if (bd.Err != 0) meta[Vp8FullMeta.Error] = (int)Vp8DecodeError.FirstPartitionTruncated;
    }

    /// <summary>ref_frame_sign_bias: last 0, golden and alt-ref as signalled.</summary>
    private static int SignBias(ArrayView<int> meta, int refFrame)
    {
        int s = 0;
        if (refFrame == 2) s = meta[Vp8FullMeta.SignBiasGolden];
        else if (refFrame == 3) s = meta[Vp8FullMeta.SignBiasAlt];
        return s;
    }

    /// <summary>libvpx mv_bias: a neighbour vector toward a reference of the other sign bias is negated.</summary>
    private static int Bias(int mv, int neighbourSign, int sign)
    {
        if (neighbourSign == sign) return mv;
        return Vp8MvRecord.Pack(-Vp8MvRecord.Row(mv), -Vp8MvRecord.Col(mv));
    }

    /// <summary>libvpx vp8_clamp_mv2: inside the frame plus 16 pixels (LEFT_TOP_MARGIN / RIGHT_BOTTOM_MARGIN).</summary>
    private static int ClampMv2(int mv, int toLeft, int toRight, int toTop, int toBottom)
    {
        int row = Vp8MvRecord.Row(mv), col = Vp8MvRecord.Col(mv);
        if (col < toLeft - 128) col = toLeft - 128;
        else if (col > toRight + 128) col = toRight + 128;
        if (row < toTop - 128) row = toTop - 128;
        else if (row > toBottom + 128) row = toBottom + 128;
        return Vp8MvRecord.Pack(row, col);
    }

    /// <summary>libvpx vp8_check_mv_bounds (bounds already widened by the margins).</summary>
    private static int OutOfBounds(int mv, int lo, int hi, int top, int bottom)
    {
        int row = Vp8MvRecord.Row(mv), col = Vp8MvRecord.Col(mv);
        return ((col < lo) | (col > hi) | (row < top) | (row > bottom)) ? 1 : 0;
    }

    /// <summary>
    /// libvpx read_mvcomponent over the 19 probabilities at ctx[pb]: is_short, sign, 7 short-tree, 10 long-bit. Long values
    /// read bits 0..2, then 9..4, and bit 3 only when a higher bit is set (else it is implied 1).
    /// </summary>
    private static int ReadMvComponent(ref Vp8Bd bd, ArrayView<byte> enc, ArrayView<byte> ctx, int pb)
    {
        int x = 0;
        if (Vp8BdOps.Bool(ref bd, enc, ctx[pb + 0]) != 0)
        {
            for (int i = 0; i < 3; i++) x += Vp8BdOps.Bool(ref bd, enc, ctx[pb + 9 + i]) << i;
            for (int i = 9; i > 3; i--) x += Vp8BdOps.Bool(ref bd, enc, ctx[pb + 9 + i]) << i;
            if (((x & 0xFFF0) == 0) || (Vp8BdOps.Bool(ref bd, enc, ctx[pb + 9 + 3]) != 0)) x += 8;
        }
        else
        {
            // vp8_small_mvtree {2, 8, 4, 6, -0, -1, -2, -3, 10, 12, -4, -5, -6, -7} on the probabilities at pb + 2
            int p = pb + 2;
            if (Vp8BdOps.Bool(ref bd, enc, ctx[p + 0]) == 0)
            {
                if (Vp8BdOps.Bool(ref bd, enc, ctx[p + 1]) == 0) x = Vp8BdOps.Bool(ref bd, enc, ctx[p + 2]);
                else x = 2 + Vp8BdOps.Bool(ref bd, enc, ctx[p + 3]);
            }
            else
            {
                if (Vp8BdOps.Bool(ref bd, enc, ctx[p + 4]) == 0) x = 4 + Vp8BdOps.Bool(ref bd, enc, ctx[p + 5]);
                else x = 6 + Vp8BdOps.Bool(ref bd, enc, ctx[p + 6]);
            }
        }
        if ((x != 0) && (Vp8BdOps.Bool(ref bd, enc, ctx[pb + 1]) != 0)) x = -x;
        return x;
    }

    /// <summary>vp8_bmode_tree: DC | TM | VE | ( HE | RD VR ) , ( LD | VL | HD HU ), probabilities at tables[pb].</summary>
    private static int ReadBMode(ref Vp8Bd bd, ArrayView<byte> enc, ArrayView<byte> tables, int pb)
    {
        int mode;
        int t0 = Vp8BdOps.Bool(ref bd, enc, tables[pb + 0]);
        if (t0 == 0) mode = 0;
        else
        {
            int t1 = Vp8BdOps.Bool(ref bd, enc, tables[pb + 1]);
            if (t1 == 0) mode = 1;
            else
            {
                int t2 = Vp8BdOps.Bool(ref bd, enc, tables[pb + 2]);
                if (t2 == 0) mode = 2;
                else
                {
                    int t3 = Vp8BdOps.Bool(ref bd, enc, tables[pb + 3]);
                    if (t3 == 0)
                    {
                        int t4 = Vp8BdOps.Bool(ref bd, enc, tables[pb + 4]);
                        if (t4 == 0) mode = 3;
                        else mode = 5 + Vp8BdOps.Bool(ref bd, enc, tables[pb + 5]);   // 5 RD, 6 VR
                    }
                    else
                    {
                        int t6 = Vp8BdOps.Bool(ref bd, enc, tables[pb + 6]);
                        if (t6 == 0) mode = 4;
                        else
                        {
                            int t7 = Vp8BdOps.Bool(ref bd, enc, tables[pb + 7]);
                            if (t7 == 0) mode = 7;
                            else mode = 8 + Vp8BdOps.Bool(ref bd, enc, tables[pb + 8]);   // 8 HD, 9 HU
                        }
                    }
                }
            }
        }
        return mode;
    }

    /// <summary>uv_mode_tree {-DC, 2, -V, 4, -H, -TM} with the probabilities at tables[pb].</summary>
    private static int ReadUvMode(ref Vp8Bd bd, ArrayView<byte> enc, ArrayView<byte> tables, int pb)
    {
        if (Vp8BdOps.Bool(ref bd, enc, tables[pb + 0]) == 0) return 0;
        if (Vp8BdOps.Bool(ref bd, enc, tables[pb + 1]) == 0) return 1;
        return 2 + Vp8BdOps.Bool(ref bd, enc, tables[pb + 2]);
    }

    /// <summary>uv_mode_tree with the inherited inter-frame probabilities.</summary>
    private static int ReadUvModeCtx(ref Vp8Bd bd, ArrayView<byte> enc, ArrayView<byte> ctx)
    {
        if (Vp8BdOps.Bool(ref bd, enc, ctx[Vp8FullContext.UvMode + 0]) == 0) return 0;
        if (Vp8BdOps.Bool(ref bd, enc, ctx[Vp8FullContext.UvMode + 1]) == 0) return 1;
        return 2 + Vp8BdOps.Bool(ref bd, enc, ctx[Vp8FullContext.UvMode + 2]);
    }
}

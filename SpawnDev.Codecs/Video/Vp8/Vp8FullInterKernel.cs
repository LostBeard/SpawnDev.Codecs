// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Full-syntax VP8 decoder, inter prediction (RFC 6386 section 18, libvpx reconinter.c + filter.c): ONE GPU thread per
// predicted PIXEL of every inter macroblock (luma, then U, then V of the macroblock-aligned planes), one launch per frame.
// Intra macroblocks are left alone (the intra pass of Vp8FullReconKernel predicts them afterwards).
//
// Motion vectors (eighth-pixel units; luma vectors are quarter-pixel x 2, so luma fractions are even):
//   luma     the macroblock vector, or for SPLITMV the 4x4 sub-block's (sub-blocks of an 8x8 / 16x8 / 8x16 partition share
//            one, so libvpx's 8x8 / 8x4 / 4x4 predictions are this per-pixel rule); with need_to_clamp_mvs it is clamped
//            by clamp_mv_to_umv_border against the MACROBLOCK's edges (also for a sub-block vector).
//   chroma   16x16: the clamped luma vector, rounded away from zero and halved (C division), masked to full pixels in
//            version 3; SPLITMV: per 4x4 chroma block the sum of the four UNCLAMPED luma sub-block vectors it covers,
//            (sum + 4 + (sum < 0 ? -8 : 0)) / 8, masked, then clamp_uvmv_to_umv_border with need_to_clamp_mvs.
// Prediction: a full-pixel vector copies; otherwise the six-tap (version 0 and 4+) or bilinear (1..3) filter, horizontal
// pass then vertical, each rounded (+64, >> 7) and the six-tap passes clamped to 0..255 (filter_block2d). A zero fraction
// in one direction is that pass's identity tap, so the per-pixel form equals libvpx's block functions exactly.
// Reference pixels outside the macroblock-aligned plane read the nearest edge pixel: libvpx extends every reference frame's
// border by 32 (luma) / 16 (chroma) pixels after the loop filter, and its vector clamping keeps every read inside that
// border, so edge replication is exactly what it reads.
// (libvpx skips the 16x16 chroma prediction when the derived chroma vector points more than 19 pixels past the edges; a
// clamped or in-range luma vector never yields one, so a conforming stream never reaches that branch.)

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Vp8;

internal static class Vp8FullInterKernel
{
    /// <summary>
    /// <paramref name="frames"/> holds every frame buffer; a frame at byte offset <c>base</c> is laid out by
    /// <see cref="Vp8FrameLayout"/> (Y, U, V of the macroblock-aligned picture, each 256-byte aligned). <paramref name="dstBase"/> is the frame being decoded, the others the references.
    /// </summary>
    public static void InterPredictKernel(
        Index1D idx,
        ArrayView<byte> frames, ArrayView<byte> recs, ArrayView<int> mvs, ArrayView<int> meta, ArrayView<int> itab,
        int dstBase, int lastBase, int goldenBase, int altBase)
    {
        if (meta[Vp8FullMeta.Error] != 0) return;
        int mbCols = meta[Vp8FullMeta.MbCols];
        int mbRows = meta[Vp8FullMeta.MbRows];
        int w = mbCols * 16, h = mbRows * 16;
        int ySize = w * h;
        int cw = mbCols * 8, ch = mbRows * 8;
        int cSize = cw * ch;

        int i = idx.X;
        int plane, x, y, mbc, mbr;
        if (i < ySize)
        {
            plane = 0;
            y = i / w;
            x = i - y * w;
            mbc = x >> 4;
            mbr = y >> 4;
        }
        else
        {
            int j = i - ySize;
            plane = 1;
            if (j >= cSize) { plane = 2; j -= cSize; }
            y = j / cw;
            x = j - y * cw;
            mbc = x >> 3;
            mbr = y >> 3;
        }

        long mb = (long)mbr * mbCols + mbc;
        long rec = mb * Vp8MbRecord.Size;
        int refFrame = recs[rec + Vp8MbRecord.RefFrame];
        if (refFrame == 0) return;
        int mode = recs[rec + Vp8MbRecord.YMode];
        bool clamp = recs[rec + Vp8MbRecord.NeedClamp] != 0;
        long mvb = mb * Vp8MvRecord.Stride;

        int refBase = refFrame == 1 ? lastBase : (refFrame == 2 ? goldenBase : altBase);
        int fullMask = meta[Vp8FullMeta.FullPixel] != 0 ? ~7 : ~0;
        int v = PredictPixel(frames, itab, mvs, mvb, mode, clamp, refBase, mbCols, mbRows, mbc, mbr, plane, x, y, fullMask, meta[Vp8FullMeta.McFilter]);
        int dst = dstBase + (plane == 0 ? 0 : (int)(plane == 1 ? Vp8FrameLayout.UOffset(mbCols, mbRows) : Vp8FrameLayout.VOffset(mbCols, mbRows)));
        frames[dst + y * (plane == 0 ? w : cw) + x] = (byte)v;
    }

    /// <summary>
    /// The prediction of one pixel (<paramref name="x"/>, <paramref name="y"/>) of plane <paramref name="plane"/> (0 Y, 1 U, 2 V) in the inter
    /// macroblock at column <paramref name="mbc"/>, row <paramref name="mbr"/>, whose vectors are at mvs[<paramref name="mvb"/> ..]
    /// (<see cref="Vp8MvRecord"/>) and whose luma mode is <paramref name="mode"/>, from the reference frame at <paramref name="refBase"/>: the
    /// vector of its block (SPLITMV: the sub-block's; chroma: derived), clamped where <paramref name="clamp"/>. Shared with the encoder
    /// (Vp8InterEncodeKernels), which predicts its candidates with it.
    /// </summary>
    internal static int PredictPixel(ArrayView<byte> frames, ArrayView<int> itab, ArrayView<int> mvs, long mvb, int mode, bool clamp, int refBase,
        int mbCols, int mbRows, int mbc, int mbr, int plane, int x, int y, int fullMask, int bilinear)
    {
        int toLeft = -((mbc * 16) << 3);
        int toRight = ((mbCols - 1 - mbc) * 16) << 3;
        int toTop = -((mbr * 16) << 3);
        int toBottom = ((mbRows - 1 - mbr) * 16) << 3;

        int row, col, pw, ph, src;
        if (plane == 0)
        {
            int b = ((y & 15) >> 2) * 4 + ((x & 15) >> 2);
            int mv = mode == Vp8MbRecord.SplitMv ? mvs[mvb + b] : mvs[mvb + Vp8MvRecord.Mb];
            row = Vp8MvRecord.Row(mv);
            col = Vp8MvRecord.Col(mv);
            if (clamp)
            {
                // clamp_mv_to_umv_border
                if (col < toLeft - (19 << 3)) col = toLeft - (16 << 3);
                else if (col > toRight + (18 << 3)) col = toRight + (16 << 3);
                if (row < toTop - (19 << 3)) row = toTop - (16 << 3);
                else if (row > toBottom + (18 << 3)) row = toBottom + (16 << 3);
            }
            pw = mbCols * 16; ph = mbRows * 16;
            src = refBase;
        }
        else
        {
            if (mode != Vp8MbRecord.SplitMv)
            {
                int mv = mvs[mvb + Vp8MvRecord.Mb];
                row = Vp8MvRecord.Row(mv);
                col = Vp8MvRecord.Col(mv);
                if (clamp)
                {
                    if (col < toLeft - (19 << 3)) col = toLeft - (16 << 3);
                    else if (col > toRight + (18 << 3)) col = toRight + (16 << 3);
                    if (row < toTop - (19 << 3)) row = toTop - (16 << 3);
                    else if (row > toBottom + (18 << 3)) row = toBottom + (16 << 3);
                }
                // row += 1 | (row >> 31); row /= 2 (C: toward zero); & fullpixel_mask
                row = ChromaComponent(row, fullMask);
                col = ChromaComponent(col, fullMask);
            }
            else
            {
                // build_4x4uvmvs: chroma block (bi, bj) covers luma sub-blocks yoff, +1, +4, +5 with yoff = bi * 8 + bj * 2
                int bi = (y & 7) >> 2;
                int bj = (x & 7) >> 2;
                long yo = mvb + bi * 8 + bj * 2;
                int m0 = mvs[yo], m1 = mvs[yo + 1], m4 = mvs[yo + 4], m5 = mvs[yo + 5];
                int sr = Vp8MvRecord.Row(m0) + Vp8MvRecord.Row(m1) + Vp8MvRecord.Row(m4) + Vp8MvRecord.Row(m5);
                int sc = Vp8MvRecord.Col(m0) + Vp8MvRecord.Col(m1) + Vp8MvRecord.Col(m4) + Vp8MvRecord.Col(m5);
                sr += 4 + (sr < 0 ? -8 : 0);
                sc += 4 + (sc < 0 ? -8 : 0);
                row = TruncDiv(sr, 8) & fullMask;
                col = TruncDiv(sc, 8) & fullMask;
                if (clamp)
                {
                    // clamp_uvmv_to_umv_border (each test sees the value the previous one left)
                    if (2 * col < toLeft - (19 << 3)) col = (toLeft - (16 << 3)) >> 1;
                    if (2 * col > toRight + (18 << 3)) col = (toRight + (16 << 3)) >> 1;
                    if (2 * row < toTop - (19 << 3)) row = (toTop - (16 << 3)) >> 1;
                    if (2 * row > toBottom + (18 << 3)) row = (toBottom + (16 << 3)) >> 1;
                }
            }
            pw = mbCols * 8; ph = mbRows * 8;
            src = refBase + (int)(plane == 1 ? Vp8FrameLayout.UOffset(mbCols, mbRows) : Vp8FrameLayout.VOffset(mbCols, mbRows));
        }

        return Sample(frames, itab, src, pw, ph, x, y, row, col, bilinear);
    }

    /// <summary>
    /// The predicted sample at (<paramref name="x"/>, <paramref name="y"/>) moved by the vector (<paramref name="row"/>, <paramref name="col"/>,
    /// eighth pixels) in the plane at <paramref name="src"/> (<paramref name="pw"/> x <paramref name="ph"/>, edges replicated): a copy at a
    /// full-pixel position, else the six-tap filter (<paramref name="bilinear"/> 0: versions 0 and 4+) or the bilinear one (1..3). Shared
    /// with the encoder (Vp8InterEncodeKernels), which scores its candidate vectors with exactly the decoder's prediction.
    /// </summary>
    internal static int Sample(ArrayView<byte> frames, ArrayView<int> itab, int src, int pw, int ph, int x, int y, int row, int col, int bilinear)
    {
        int px = x + (col >> 3);
        int py = y + (row >> 3);
        int fx = col & 7;
        int fy = row & 7;
        int v;
        if ((fx | fy) == 0)
        {
            v = Ref(frames, src, pw, ph, px, py);
        }
        else if (bilinear == 0)
        {
            int hf = Vp8FullIntTables.SixTap + fx * 6;
            int vf = Vp8FullIntTables.SixTap + fy * 6;
            if (fy == 0)
            {
                v = SixTapRow(frames, itab, hf, fx, src, pw, ph, px, py);
            }
            else
            {
                int sum = 64;
                for (int t = 0; t < 6; t++)
                {
                    int tap = itab[vf + t];
                    if (tap != 0) sum += tap * SixTapRow(frames, itab, hf, fx, src, pw, ph, px, py + t - 2);
                }
                v = Clamp255(sum >> 7);
            }
        }
        else
        {
            int b0 = itab[Vp8FullIntTables.Bilinear + fx * 2], b1 = itab[Vp8FullIntTables.Bilinear + fx * 2 + 1];
            int r0 = (Ref(frames, src, pw, ph, px, py) * b0 + Ref(frames, src, pw, ph, px + 1, py) * b1 + 64) >> 7;
            int r1 = (Ref(frames, src, pw, ph, px, py + 1) * b0 + Ref(frames, src, pw, ph, px + 1, py + 1) * b1 + 64) >> 7;
            int c0 = itab[Vp8FullIntTables.Bilinear + fy * 2], c1 = itab[Vp8FullIntTables.Bilinear + fy * 2 + 1];
            v = (r0 * c0 + r1 * c1 + 64) >> 7;
        }
        return v;
    }

    /// <summary>A 16x16 macroblock's chroma vector component from its luma one: rounded away from zero, halved (C division), masked (full pixels in version 3).</summary>
    internal static int ChromaComponent(int c, int fullMask) => TruncDiv(c + (c < 0 ? -1 : 1), 2) & fullMask;

    /// <summary>The first (horizontal) six-tap pass at one pixel, clamped; the zero fraction is the identity.</summary>
    private static int SixTapRow(ArrayView<byte> frames, ArrayView<int> itab, int hf, int fx, int src, int pw, int ph, int px, int py)
    {
        if (fx == 0) return Ref(frames, src, pw, ph, px, py);
        int sum = 64;
        for (int t = 0; t < 6; t++)
        {
            int tap = itab[hf + t];
            if (tap != 0) sum += tap * Ref(frames, src, pw, ph, px + t - 2, py);
        }
        return Clamp255(sum >> 7);
    }

    private static int Ref(ArrayView<byte> frames, int src, int pw, int ph, int px, int py)
    {
        int cx = px < 0 ? 0 : (px >= pw ? pw - 1 : px);
        int cy = py < 0 ? 0 : (py >= ph ? ph - 1 : py);
        return frames[src + cy * pw + cx];
    }

    private static int Clamp255(int v) => v < 0 ? 0 : (v > 255 ? 255 : v);

    /// <summary>C integer division (truncates toward zero) of a value by a positive divisor.</summary>
    private static int TruncDiv(int a, int d) => a >= 0 ? a / d : -((-a) / d);
}

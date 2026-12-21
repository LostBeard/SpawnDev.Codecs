// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// The near / nearest motion vectors of a VP8 inter macroblock and the mode contexts they give (RFC 6386 section 18.3, libvpx
// vp8_find_near_mvs + read_mb_modes_mv), from the above, left and above-left macroblocks alone. GPU-callable and pure: the
// decoder's mode kernel (Vp8FullModeKernel) reads its mode with these contexts and the encoder writes it with them, so the
// two cannot disagree.

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>
/// The result of <see cref="Find"/>: the rows of vp8_mode_contexts each mode bit of an inter macroblock is coded with, and the
/// vectors NEARESTMV / NEARMV stand for and NEWMV is coded relative to (each clamped as libvpx vp8_clamp_mv2 does).
/// </summary>
internal struct Vp8NearMvs
{
    /// <summary>vp8_mode_contexts row of the ZEROMV bit (bit 0).</summary>
    public int ZeroCtx;
    /// <summary>Row of the NEARESTMV bit (bit 1).</summary>
    public int NearestCtx;
    /// <summary>Row of the NEARMV bit (bit 2).</summary>
    public int NearCtx;
    /// <summary>Row of the SPLITMV bit (bit 3): 2 per SPLITMV neighbour above or left, 1 above-left.</summary>
    public int SplitCtx;
    /// <summary>NEARESTMV's vector, clamped (<see cref="Vp8MvRecord"/> packing).</summary>
    public int Nearest;
    /// <summary>NEARMV's vector, clamped.</summary>
    public int Near;
    /// <summary>The vector NEWMV and the SPLITMV vectors are coded relative to: nearest when it counts at least as much as zero, clamped.</summary>
    public int Best;

    /// <summary>
    /// The near vectors of the macroblock whose neighbours are given: their reference frames (0 intra or outside the frame),
    /// <see cref="Vp8MbRecord"/> modes, macroblock vectors and the sign bias of their reference frames, the sign bias of this
    /// macroblock's reference (<paramref name="signHere"/>), and the macroblock's distances to the frame edges in eighth pixels
    /// (libvpx mb_to_left_edge etc.: 0 or negative to the left / top, 0 or positive to the right / bottom).
    /// </summary>
    public static Vp8NearMvs Find(
        int aRef, int aMode, int aMv, int aSign,
        int lRef, int lMode, int lMv, int lSign,
        int alRef, int alMode, int alMv, int alSign,
        int signHere, int toLeft, int toRight, int toTop, int toBottom)
    {
        // near_mvs[0..3] (0 = the zero "intra" slot), cnt[0..3]
        int nm1 = 0, nm2 = 0, nm3 = 0;
        int cn0 = 0, cn1 = 0, cn2 = 0, cn3 = 0;
        int ni = 0;
        if (aRef != 0)
        {
            if (aMv != 0)
            {
                ni = 1;
                nm1 = Bias(aMv, aSign, signHere);
            }
            if (ni == 0) cn0 += 2; else cn1 += 2;
        }
        if (lRef != 0)
        {
            if (lMv != 0)
            {
                int t = Bias(lMv, lSign, signHere);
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
                int t = Bias(alMv, alSign, signHere);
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

        var r = new Vp8NearMvs { ZeroCtx = cn0 };
        // Three distinct vectors: the above-left one may merge with NEAREST; then the more counted of nearest / near first
        int curNm = ni == 0 ? 0 : (ni == 1 ? nm1 : (ni == 2 ? nm2 : nm3));
        if ((cn3 > 0) & (curNm == nm1)) cn1 += 1;
        if (cn2 > cn1)
        {
            int tc = cn1; cn1 = cn2; cn2 = tc;
            int tm = nm1; nm1 = nm2; nm2 = tm;
        }
        r.NearestCtx = cn1;
        r.NearCtx = cn2;
        r.Nearest = ClampMv2(nm1, toLeft, toRight, toTop, toBottom);
        r.Near = ClampMv2(nm2, toLeft, toRight, toTop, toBottom);
        // best_mv = near_mvs[CNT_INTRA + (cnt[NEAREST] >= cnt[INTRA])], clamped
        r.Best = ClampMv2(cn1 >= cn0 ? nm1 : 0, toLeft, toRight, toTop, toBottom);
        r.SplitCtx = (aMode == Vp8MbRecord.SplitMv ? 2 : 0) + (lMode == Vp8MbRecord.SplitMv ? 2 : 0) + (alMode == Vp8MbRecord.SplitMv ? 1 : 0);
        return r;
    }

    /// <summary>libvpx mv_bias: a neighbour vector toward a reference of the other sign bias is negated.</summary>
    private static int Bias(int mv, int neighbourSign, int sign)
    {
        if (neighbourSign == sign) return mv;
        return Vp8MvRecord.Pack(-Vp8MvRecord.Row(mv), -Vp8MvRecord.Col(mv));
    }

    /// <summary>libvpx vp8_clamp_mv2: inside the frame plus 16 pixels (LEFT_TOP_MARGIN / RIGHT_BOTTOM_MARGIN).</summary>
    public static int ClampMv2(int mv, int toLeft, int toRight, int toTop, int toBottom)
    {
        int row = Vp8MvRecord.Row(mv), col = Vp8MvRecord.Col(mv);
        if (col < toLeft - 128) col = toLeft - 128;
        else if (col > toRight + 128) col = toRight + 128;
        if (row < toTop - 128) row = toTop - 128;
        else if (row > toBottom + 128) row = toBottom + 128;
        return Vp8MvRecord.Pack(row, col);
    }
}

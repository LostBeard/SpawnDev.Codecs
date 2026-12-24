// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// A channel's frame begins: its bits, the filter of a change of bandwidth, and the search for its pitch (libopus silk/enc_API.c, control_SNR.c,
// LP_variable_cutoff.c, fixed/encode_frame_FIX.c, find_pitch_lags_FIX.c, pitch_analysis_core_FIX.c and the small ones they call).
//
// The search is on the residual of a rough prediction: at 4 kHz over all lags, at 8 kHz around the best of those with the contours of stage 2, at SILK's rate
// around the best of those with the contours of stage 3.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;
using T = SpawnDev.Codecs.Audio.Opus.Silk.SilkEncoderTab;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

internal static partial class SilkEncoderGpu
{
    /// <summary>
    /// Channel <paramref name="n"/> of frame <paramref name="block"/>: how many bits it may take, and up to silk_find_pitch_lags. A prefill ends here, for its samples only have to
    /// be in the buffers. The later stages do nothing for a channel that gets no bits.
    /// </summary>
    public static void PitchKernel(Index1D i, ArrayView<int> ctl, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int block, int n)
    {
        int c = Channel(n), channels = ctl[(int)Ctl.ChannelsInternal], blocks = st[Channel(0) + CFramesPerPacket], V = WVars;
        bool prefill = ctl[(int)Ctl.Prefill] != 0;
        int maxBits = w[V + VMaxBits];
        if (blocks == 2 && block == 0) maxBits = maxBits * 3 / 5;
        else if (blocks == 3) maxBits = block == 0 ? maxBits * 2 / 5 : block == 1 ? maxBits * 3 / 4 : maxBits;
        bool cbr = ctl[(int)Ctl.Cbr] != 0 && block == blocks - 1;
        int rate = channels == 1 ? w[V + VTargetRate] : w[V + VRates + n];
        if (channels == 2 && n == 0 && w[V + VRates + 1] > 0)
        {
            // the side takes what is left of the constant rate
            cbr = false;
            maxBits -= w[V + VMaxBits] / (blocks * 2);
        }
        w[V + VChannelMaxBits] = maxBits;
        w[V + VChannelCbr] = cbr ? 1 : 0;
        w[V + VCond] = block == 0 ? CodeIndependently : n > 0 && st[EPrevOnlyMiddle] != 0 ? CodeIndependentlyNoLtpScaling : CodeConditionally;
        w[V + VActive] = rate > 0 ? 1 : 0;
        if (rate > 0)
        {
            ControlSnr(st, c, tab, rate);
            st[c + CIndices + IxSeed] = st[c + CFrameCounter] & 3;
            st[c + CFrameCounter]++;
            int frame = st[c + CFrame], fs = st[c + CFs];
            LowPass(st, c, tab, frame);
            for (int k = 0; k < frame; k++) st[c + CXBuf + st[c + CLtpMem] + 5 * fs + k] = st[c + CInput + 1 + k];
            if (prefill) ShiftInput(st, c);
            else FindPitchLags(st, c, w, tab);
        }
        if (prefill) EndChannel(st, c, block, n == channels - 1);
    }

    // silk_encode_frame's last steps that also a prefill takes: x_buf moves on by a frame
    private static void ShiftInput(ArrayView<int> st, int c)
    {
        int frame = st[c + CFrame], keep = st[c + CLtpMem] + 5 * st[c + CFs];
        for (int k = 0; k < keep; k++) st[c + CXBuf + k] = st[c + CXBuf + frame + k];
    }

    // what silk_Encode does after each channel, and after the last one
    private static void EndChannel(ArrayView<int> st, int c, int block, bool last)
    {
        st[c + CFramesEncoded]++;
        if (last) st[EPrevOnlyMiddle] = st[EMidOnly + block];
    }

    // silk_control_SNR
    private static void ControlSnr(ArrayView<int> st, int c, ArrayView<int> tab, int rate)
    {
        int fs = st[c + CFs];
        if (st[c + CNbSubfr] == 2) rate -= 2000 + fs / 16;
        int table = fs == 8 ? T.TargetRateNb : fs == 12 ? T.TargetRateMb : T.TargetRateWb;
        int count = fs == 8 ? T.TargetRateMb - T.TargetRateNb : fs == 12 ? T.TargetRateWb - T.TargetRateMb : T.TransitionB - T.TargetRateWb;
        int id = IMIN((rate + 200) / 400 - 10, count - 1);
        st[c + CSnr] = id <= 0 ? 0 : tab[table + id] * 21;
    }

    // silk_LP_variable_cutoff with silk_LP_interpolate_filter_taps and silk_biquad_alt_stride1, on the frame in the input buffer
    private static void LowPass(ArrayView<int> st, int c, ArrayView<int> tab, int frame)
    {
        int mode = st[c + CLpMode];
        if (mode != 0)
        {
            int fac = (256 - st[c + CLpFrame]) << 10, ind = fac >> 16;                        // TRANSITION_FRAMES, TRANSITION_INT_STEPS of 64
            fac -= ind << 16;
            int b0 = Tap(tab, T.TransitionB, 3, ind, fac, 0), b1 = Tap(tab, T.TransitionB, 3, ind, fac, 1), b2 = Tap(tab, T.TransitionB, 3, ind, fac, 2);
            int a0 = -Tap(tab, T.TransitionA, 2, ind, fac, 0), a1 = -Tap(tab, T.TransitionA, 2, ind, fac, 1);
            st[c + CLpFrame] = LIMIT(st[c + CLpFrame] + mode, 0, 256);
            int a0L = a0 & 0x3FFF, a0U = a0 >> 14, a1L = a1 & 0x3FFF, a1U = a1 >> 14;
            int s0 = st[c + CLpState], s1 = st[c + CLpState + 1], x = c + CInput + 1;
            for (int k = 0; k < frame; k++)
            {
                int v = st[x + k], y = SMLAWB(s0, b0, v) << 2;
                s0 = s1 + RSHIFT_ROUND(SMULWB(y, a0L), 14);
                s0 = SMLAWB(SMLAWB(s0, y, a0U), b1, v);
                s1 = RSHIFT_ROUND(SMULWB(y, a1L), 14);
                s1 = SMLAWB(SMLAWB(s1, y, a1U), b2, v);
                st[x + k] = SAT16((y + (1 << 14) - 1) >> 14);
            }
            st[c + CLpState] = s0;
            st[c + CLpState + 1] = s1;
        }
    }

    // one coefficient between two of the five filters of the transition
    private static int Tap(ArrayView<int> tab, int table, int taps, int ind, int fac, int k)
    {
        if (ind >= 4) return tab[table + 4 * taps + k];
        int a = tab[table + ind * taps + k], b = tab[table + (ind + 1) * taps + k];
        return fac <= 0 ? a : fac < 32768 ? SMLAWB(a, b - a, fac) : SMLAWB(b, b - a, fac - (1 << 16));
    }

    // silk_find_pitch_lags_FIX
    private static void FindPitchLags(ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab)
    {
        int order = st[c + CPitchOrder], win = st[c + CPitchWin], la = st[c + CLaPitch], total = la + st[c + CFrame] + st[c + CLtpMem], ix = c + CIndices;
        int x = c + CXBuf, sig = WScr, corr = WScr + 400, rc = corr + 20, a = rc + 20, scr = a + 20;
        int from = x + total - win;
        for (int k = la; k < win - la; k++) w[sig + k] = st[from + k];
        SineWindow(st, from, w, sig, tab, false, la);
        SineWindow(st, from + win - la, w, sig + win - la, tab, true, la);
        Autocorrelation(w, sig, win, corr, order);
        w[corr] = SMLAWB(w[corr], w[corr], 66) + 1;                                           // FIND_PITCH_WHITE_NOISE_FRACTION
        int nrg = Schur(w, rc, corr, order, scr);
        w[WCtrl + KPredGain] = DIV32_varQ(w[corr], IMAX(nrg, 1), 16);
        ReflectionToPrediction(w, a, rc, order);
        for (int k = 0; k < order; k++) w[a + k] = SAT16(w[a + k] >> 12);
        ExpandBandwidth16(w, a, order, 64881);                                                // FIND_PITCH_BANDWIDTH_EXPANSION
        AnalysisFilter(st, x, w, WResPitch, w, a, total, order);

        int lagIndex = 0, contour = 0, correlation = 0;
        for (int k = 0; k < 4; k++) w[WCtrl + KPitch + k] = 0;
        if (st[ix + IxSignal] != NoActivity && st[c + CFirstFrame] == 0)
        {
            int threshold = 4915;                                                             // SILK_FIX_CONST(0.6, 13)
            threshold = SMLABB(threshold, -32, order);                                        // -0.004
            threshold = SMLAWB(threshold, -209714, st[c + CSpeechActivity]);                  // -0.1, 21
            threshold = SMLABB(threshold, -1228, st[c + CPrevSignal] >> 1);                   // -0.15
            threshold = SMLAWB(threshold, -1637, st[c + CTilt]);                              // -0.1, 14
            correlation = st[c + CLtpCorr];
            bool voiced = PitchAnalysis(st, c, w, tab, SAT16(threshold), ref correlation, out lagIndex, out contour);
            st[ix + IxSignal] = voiced ? Voiced : Unvoiced;
        }
        st[ix + IxLag] = lagIndex;
        st[ix + IxContour] = contour;
        st[c + CLtpCorr] = correlation;
    }

    // silk_apply_sine_window: a quarter of a sine up, or its other half down
    private static void SineWindow(ArrayView<int> src, int x, ArrayView<int> w, int y, ArrayView<int> tab, bool down, int len)
    {
        int f = tab[T.SineFreq + (len >> 2) - 4], cq = SMULWB(f, -f), s0, s1;
        if (!down)
        {
            s0 = 0;
            s1 = f + (len >> 3);
        }
        else
        {
            s0 = 1 << 16;
            s1 = (1 << 16) + (cq >> 1) + (len >> 4);
        }
        for (int k = 0; k < len; k += 4)
        {
            w[y + k] = (short)SMULWB((s0 + s1) >> 1, src[x + k]);
            w[y + k + 1] = (short)SMULWB(s1, src[x + k + 1]);
            s0 = IMIN(SMULWB(s1, cq) + (s1 << 1) - s0 + 1, 1 << 16);
            w[y + k + 2] = (short)SMULWB((s0 + s1) >> 1, src[x + k + 2]);
            w[y + k + 3] = (short)SMULWB(s0, src[x + k + 3]);
            s1 = IMIN(SMULWB(s0, cq) + (s0 << 1) - s1, 1 << 16);
        }
    }

    // silk_autocorr (_celt_autocorr without a window) of the n values at w[x], which it shifts in place: lags 0 to last at w[r]. Returns the scale.
    private static int Autocorrelation(ArrayView<int> w, int x, int n, int r, int last)
    {
        int sum = 1 + (n << 7);
        for (int k = 0; k < n; k++) sum += (w[x + k] * w[x + k]) >> 9;
        int shift = (31 - CLZ32(sum) - 30 + 10) / 2;
        if (shift > 0)
        {
            for (int k = 0; k < n; k++) w[x + k] = (w[x + k] + (1 << (shift - 1))) >> shift;
        }
        else shift = 0;
        for (int lag = 0; lag <= last; lag++)
        {
            int d = 0;
            for (int k = lag; k < n; k++) d += w[x + k] * w[x + k - lag];
            w[r + lag] = d;
        }
        shift *= 2;
        if (shift <= 0) w[r] += 1;
        int first = w[r];
        if (first < 268435456)
        {
            int up = 29 - (32 - CLZ32(first));
            for (int k = 0; k <= last; k++) w[r + k] <<= up;
            shift -= up;
        }
        else if (first >= 536870912)
        {
            int down = first >= 1073741824 ? 2 : 1;
            for (int k = 0; k <= last; k++) w[r + k] >>= down;
            shift += down;
        }
        return shift;
    }

    // silk_schur: reflection coefficients (Q15) of a correlation, and what energy is left
    private static int Schur(ArrayView<int> w, int rc, int corr, int order, int scr)
    {
        int lz = CLZ32(w[corr]), a = scr, b = scr + 20;                                       // C[k][0], C[k][1]
        for (int k = 0; k <= order; k++)
        {
            int v = w[corr + k];
            v = lz < 2 ? v >> 1 : v << (lz - 2);
            w[a + k] = v;
            w[b + k] = v;
        }
        bool unstable = false;
        for (int k = 0; k < order; k++)
        {
            int r = 0;
            if (!unstable)
            {
                int next = w[a + k + 1];
                if (IABS(next) >= w[b])
                {
                    unstable = true;
                    r = next > 0 ? -32440 : 32440;                                            // SILK_FIX_CONST(0.99, 15)
                }
                else
                {
                    r = SAT16(-(next / IMAX(w[b] >> 15, 1)));
                    for (int m = 0; m < order - k; m++)
                    {
                        int c1 = w[a + m + k + 1], c2 = w[b + m];
                        w[a + m + k + 1] = SMLAWB(c1, c2 << 1, r);
                        w[b + m] = SMLAWB(c2, c1 << 1, r);
                    }
                }
            }
            w[rc + k] = r;
        }
        return IMAX(1, w[b]);
    }

    // silk_k2a: Q15 reflection coefficients to Q24 prediction coefficients
    private static void ReflectionToPrediction(ArrayView<int> w, int a, int rc, int order)
    {
        for (int k = 0; k < order; k++)
        {
            int r = w[rc + k];
            for (int m = 0; m < (k + 1) >> 1; m++)
            {
                int t1 = w[a + m], t2 = w[a + k - m - 1];
                w[a + m] = SMLAWB(t1, t2 << 1, r);
                w[a + k - m - 1] = SMLAWB(t2, t1 << 1, r);
            }
            w[a + k] = -(r << 9);
        }
    }

    // silk_bwexpander
    private static void ExpandBandwidth16(ArrayView<int> w, int a, int order, int chirp)
    {
        int less = chirp - 65536;
        for (int k = 0; k < order; k++)
        {
            w[a + k] = (short)RSHIFT_ROUND(chirp * w[a + k], 16);
            chirp += RSHIFT_ROUND(chirp * less, 16);
        }
    }

    // silk_bwexpander_32
    private static void ExpandBandwidth32(ArrayView<int> w, int a, int order, int chirp)
    {
        int less = chirp - 65536;
        for (int k = 0; k < order; k++)
        {
            w[a + k] = SMULWW(chirp, w[a + k]);
            chirp += RSHIFT_ROUND(chirp * less, 16);
        }
    }

    // silk_LPC_analysis_filter: what the Q12 coefficients at a do not predict; the first samples are 0
    private static void AnalysisFilter(ArrayView<int> src, int x, ArrayView<int> w, int y, ArrayView<int> coefs, int a, int len, int order)
    {
        for (int k = 0; k < order; k++) w[y + k] = 0;
        for (int k = order; k < len; k++)
        {
            int sum = 0;
            for (int j = 0; j < order; j++) sum += src[x + k - 1 - j] * coefs[a + j];
            w[y + k] = SAT16(RSHIFT_ROUND((src[x + k] << 12) - sum, 12));
        }
    }

    // silk_pitch_analysis_core, on the residual at WResPitch: whether there is a pitch, its lags at WCtrl + KPitch, and the indices for them
    private static bool PitchAnalysis(ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab, int threshold2, ref int correlation, out int lagIndex, out int contour)
    {
        const int MinLag4 = 8, MaxLag4 = 72, MinLag8 = 16, MaxLag8 = 143, Stride4 = 65, Stride8 = 132, CompMin = 13, CompMax = 147, Sub8 = 40;
        int fs = st[c + CFs], subframes = st[c + CNbSubfr], complexity = st[c + CPitchComplexity], previous = st[c + CPrevLag], pitch = WCtrl + KPitch;
        int length = (20 + subframes * 5) * fs, length8 = (20 + subframes * 5) * 8, length4 = (20 + subframes * 5) * 4;
        int frame = WScr, own8 = frame + 640, frame4 = own8 + 320, C = frame4 + 160, srch = C + 4 * Stride8, comp = srch + 24, cc = comp + (CompMax - CompMin);
        lagIndex = 0;
        contour = 0;

        // the frame, scaled so that sums over it fit
        SumSqrShift(w, WResPitch, length, out int energy, out int shift);
        shift += 3 - CLZ32(energy);
        shift = shift > 0 ? (shift + 1) >> 1 : 0;
        for (int k = 0; k < length; k++) w[frame + k] = w[WResPitch + k] >> shift;

        // at 8 kHz and at 4 kHz
        int frame8 = fs == 8 ? frame : own8;
        if (fs == 12) Down2To3(w, frame, own8, length, tab, cc);
        for (int pass = fs == 16 ? 0 : 1; pass < 2; pass++) Down2(w, pass == 0 ? frame : frame8, pass == 0 ? own8 : frame4, pass == 0 ? length : length8);
        for (int k = length4 - 1; k > 0; k--) w[frame4 + k] = SAT16(w[frame4 + k] + w[frame4 + k - 1]);

        // stage 1: every lag at 4 kHz, for each 10 ms
        for (int k = 0; k < subframes >> 1; k++)
        {
            int target = frame4 + 80 + k * Sub8, basis = target - MinLag4;
            int normalizer = Dot(w, target, target, Sub8) + Dot(w, basis, basis, Sub8) + Sub8 * 4000;
            for (int d = MinLag4; d <= MaxLag4; d++)
            {
                if (d > MinLag4)
                {
                    basis--;
                    normalizer += w[basis] * w[basis] - w[basis + Sub8] * w[basis + Sub8];
                }
                w[C + k * Stride4 + d - MinLag4] = (short)DIV32_varQ(Dot(w, target, basis, Sub8), normalizer, 14);
            }
        }
        for (int d = MaxLag4; d >= MinLag4; d--)
        {
            int at = C + d - MinLag4, sum = subframes == 4 ? w[at] + w[at + Stride4] : w[at] << 1;
            w[at] = (short)SMLAWB(sum, sum, -d << 4);                                         // short lags are more likely
        }
        int count = 4 + 2 * complexity;
        SortDecreasing(w, C, srch, Stride4, count);
        int cMax = w[C];
        bool found = cMax >= 3277;                                                            // SILK_FIX_CONST(0.2, 14)
        int lag = -1, best = 0;
        if (found)
        {
            int threshold = SMULWB(st[c + CPitchThreshold], cMax), kept = 0;
            for (int k = 0; k < count && w[C + k] > threshold; k++)
            {
                w[srch + k] = (w[srch + k] + MinLag4) << 1;
                kept = k + 1;
            }
            // the lags at 8 kHz around those, and around these the ones the contours reach
            for (int k = 0; k < CompMax - CompMin; k++) w[comp + k] = 0;
            for (int k = 0; k < kept; k++) w[comp + w[srch + k] - CompMin] = 1;
            for (int d = CompMax - 1 - CompMin; d >= MinLag8 - CompMin; d--) w[comp + d] += w[comp + d - 1] + w[comp + d - 2];
            count = 0;
            for (int d = MinLag8; d <= MaxLag8; d++)
            {
                if (w[comp + d + 1 - CompMin] > 0)
                {
                    w[srch + count] = d;
                    count++;
                }
            }
            for (int d = CompMax - 1 - CompMin; d >= MinLag8 - CompMin; d--) w[comp + d] += w[comp + d - 1] + w[comp + d - 2] + w[comp + d - 3];
            int compared = 0;
            for (int d = MinLag8; d < CompMax; d++)
            {
                if (w[comp + d - CompMin] > 0)
                {
                    w[comp + compared] = d - 2;
                    compared++;
                }
            }

            // stage 2: these lags at 8 kHz for each subframe, then the contours over them
            for (int k = 0; k < subframes * Stride8; k++) w[C + k] = 0;
            for (int k = 0; k < subframes; k++)
            {
                int target = frame8 + 160 + k * Sub8, energyTarget = Dot(w, target, target, Sub8) + 1;
                for (int j = 0; j < compared; j++)
                {
                    int d = w[comp + j], cross = Dot(w, target, target - d, Sub8);
                    if (cross > 0)
                        w[C + k * Stride8 + d - (MinLag8 - 2)] = (short)DIV32_varQ(cross, energyTarget + Dot(w, target - d, target - d, Sub8), 14);
                }
            }
            int bestBiased = int.MinValue, bestValue = int.MinValue, previousLog = 0;
            if (previous > 0)
            {
                previous = fs == 12 ? (previous << 1) / 3 : fs == 16 ? previous >> 1 : previous;
                previousLog = LIN2LOG(previous);
            }
            bool four = subframes == 4;
            int size = four ? 11 : 3, book = four ? T.LagsStage2 : T.LagsStage210Ms, searched = four && fs == 8 && complexity > 0 ? 11 : 3;
            for (int k = 0; k < count; k++)
            {
                int d = w[srch + k], value = int.MinValue, which = 0;
                for (int j = 0; j < searched; j++)
                {
                    int sum = 0;
                    for (int s = 0; s < subframes; s++) sum += w[C + s * Stride8 + d + tab[book + s * size + j] - (MinLag8 - 2)];
                    if (sum > value)
                    {
                        value = sum;
                        which = j;
                    }
                }
                int lagLog = LIN2LOG(d), biased = value - (SMULBB(subframes * 1638, lagLog) >> 7);   // PE_SHORTLAG_BIAS
                if (previous > 0)
                {
                    int delta = lagLog - previousLog;
                    delta = SMULBB(delta, delta) >> 7;
                    int bias = SMULBB(subframes * 1638, correlation) >> 15;                   // PE_PREVLAG_BIAS
                    biased -= bias * delta / (delta + 64);
                }
                if (biased > bestBiased && value > SMULBB(subframes, threshold2) && tab[T.LagsStage2 + which] <= MinLag8)
                {
                    bestBiased = biased;
                    bestValue = value;
                    lag = d;
                    best = which;
                }
            }
            found = lag != -1;
            correlation = found ? bestValue / subframes << 2 : 0;
            if (found && fs > 8)
            {
                // stage 3: the lags around the best one at SILK's own rate
                int minLag = 2 * fs, maxLag = 18 * fs - 1, sub = 5 * fs;
                lag = LIMIT(fs == 12 ? (lag * 3) >> 1 : lag << 1, minLag, maxLag);
                int start = IMAX(lag - 2, minLag), end = IMIN(lag + 2, maxLag), lagNew = lag;
                int wide = four ? 34 : 12, lags = four ? T.LagsStage3 : T.LagsStage310Ms, range = four ? T.LagRange3 + 8 * complexity : T.LagRange310Ms;
                int contours = four ? (complexity == 0 ? 16 : complexity == 1 ? 24 : 34) : 12;
                int crosses = C, energies = C + 4 * 24;
                // silk_P_Ana_calc_corr_st3, silk_P_Ana_calc_energy_st3: for every shift a contour can ask for
                for (int k = 0; k < subframes; k++)
                {
                    int target = frame + 4 * sub + k * sub, low = tab[range + 2 * k], high = tab[range + 2 * k + 1], basis = target - start - low, e = 0;
                    for (int j = 0; j <= high - low; j++)
                    {
                        if (j == 0) e = Dot(w, basis, basis, sub);
                        else e = ADD_SAT32(e - w[basis + sub - j] * w[basis + sub - j], w[basis - j] * w[basis - j]);
                        w[energies + k * 24 + j] = e;
                        w[crosses + k * 24 + j] = Dot(w, target, basis - j, sub);
                    }
                }
                int bias = 1638 / lag, first = frame + 20 * fs, energyTarget = Dot(w, first, first, subframes * sub) + 1;   // PE_FLATCONTOUR_BIAS
                best = 0;
                bestValue = int.MinValue;
                for (int d = start; d <= end; d++)
                {
                    for (int j = 0; j < contours; j++)
                    {
                        int cross = 0, e = energyTarget;
                        for (int k = 0; k < subframes; k++)
                        {
                            int at = k * 24 + tab[lags + k * wide + j] - tab[range + 2 * k] + d - start;
                            cross += w[crosses + at];
                            e += w[energies + at];
                        }
                        int value = cross > 0 ? SMULWB(DIV32_varQ(cross, e, 14), 32767 - bias * j) : 0;
                        if (value > bestValue && d + tab[T.LagsStage3 + j] <= maxLag)
                        {
                            bestValue = value;
                            lagNew = d;
                            best = j;
                        }
                    }
                }
                for (int k = 0; k < subframes; k++) w[pitch + k] = LIMIT(lagNew + tab[lags + k * wide + best], minLag, 18 * fs);
                lagIndex = lagNew - minLag;
                contour = best;
            }
            else if (found)
            {
                for (int k = 0; k < subframes; k++) w[pitch + k] = LIMIT(lag + tab[book + k * size + best], MinLag8, 18 * 8);
                lagIndex = lag - MinLag8;
                contour = best;
            }
        }
        else correlation = 0;
        return found;
    }

    private static int Dot(ArrayView<int> w, int a, int b, int len)
    {
        int sum = 0;
        for (int k = 0; k < len; k++) sum += w[a + k] * w[b + k];
        return sum;
    }

    // silk_insertion_sort_decreasing_int16: the largest count values of the len at w[a] in order at its start, where they were at w[idx]
    private static void SortDecreasing(ArrayView<int> w, int a, int idx, int len, int count)
    {
        for (int k = 0; k < len; k++)
        {
            int value = w[a + k];
            if (k < count || value > w[a + count - 1])
            {
                int j = IMIN(k, count - 1) - 1;
                while (j >= 0 && value > w[a + j])
                {
                    w[a + j + 1] = w[a + j];
                    w[idx + j + 1] = w[idx + j];
                    j--;
                }
                w[a + j + 1] = value;
                w[idx + j + 1] = k;
            }
        }
    }

    // silk_resampler_down2 from a clean state
    private static void Down2(ArrayView<int> w, int x, int y, int len)
    {
        int s0 = 0, s1 = 0;
        for (int k = 0; k < len >> 1; k++)
        {
            int v = w[x + 2 * k] << 10, d = v - s0, f = SMLAWB(d, d, 39809 - 65536), sum = s0 + f;
            s0 = v + f;
            v = w[x + 2 * k + 1] << 10;
            f = SMULWB(v - s1, 9872);
            sum += s1 + f;
            s1 = v + f;
            w[y + k] = SAT16(RSHIFT_ROUND(sum, 11));
        }
    }

    // silk_resampler_down2_3 from a clean state; its batches of 480 samples are a whole number of its steps of three, so that one run gives the same
    private static void Down2To3(ArrayView<int> w, int x, int y, int len, ArrayView<int> tab, int buf)
    {
        int s0 = 0, s1 = 0, a0 = tab[T.Coefs2To3Lq], a1 = tab[T.Coefs2To3Lq + 1], c2 = tab[T.Coefs2To3Lq + 2], c3 = tab[T.Coefs2To3Lq + 3], c4 = tab[T.Coefs2To3Lq + 4],
            c5 = tab[T.Coefs2To3Lq + 5];
        for (int k = 0; k < 4; k++) w[buf + k] = 0;
        for (int k = 0; k < len; k++)
        {
            int v = s0 + (w[x + k] << 8);
            w[buf + 4 + k] = v;
            v <<= 2;
            s0 = SMLAWB(s1, v, a0);
            s1 = SMULWB(v, a1);
        }
        for (int k = 0; k < len / 3; k++)
        {
            int b = buf + 3 * k, v0 = w[b], v1 = w[b + 1], v2 = w[b + 2], v3 = w[b + 3], v4 = w[b + 4];
            w[y + 2 * k] = SAT16(RSHIFT_ROUND(SMLAWB(SMLAWB(SMLAWB(SMULWB(v0, c2), v1, c3), v2, c5), v3, c4), 6));
            w[y + 2 * k + 1] = SAT16(RSHIFT_ROUND(SMLAWB(SMLAWB(SMLAWB(SMULWB(v1, c4), v2, c5), v3, c3), v4, c2), 6));
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// How a channel's quantization noise is to be shaped (libopus silk/fixed/noise_shape_analysis_FIX.c, warped_autocorrelation_FIX.c, schur64_FIX.c, k2a_Q16_FIX.c,
// LPC_fit.c): a filter and a gain for each 5 ms, from the input around them on a frequency scale that is finer where hearing is; and how the noise follows
// the pitch, the low frequencies and the tilt.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

internal static partial class SilkEncoderGpu
{
    /// <summary>silk_noise_shape_analysis_FIX for channel <paramref name="n"/>.</summary>
    public static void ShapeKernel(Index1D i, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int n)
    {
        if (w[WVars + VActive] != 0) ShapeAnalysis(st, Channel(n), w, tab);
    }

    private static void ShapeAnalysis(ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab)
    {
        int fs = st[c + CFs], subframes = st[c + CNbSubfr], order = st[c + CShapeOrder], win = st[c + CShapeWin], snr = st[c + CSnr], speech = st[c + CSpeechActivity];
        int ix = c + CIndices, corrQ15 = st[c + CLtpCorr], K = WCtrl;
        bool voiced = st[ix + IxSignal] == Voiced;
        int windowed = WScr, corr = WScr + 256, rc = corr + 32, ar = rc + 32, scr = ar + 32;

        // the target ratio of signal to noise, by what the frame is like
        int input = (st[c + CQuality] + st[c + CQuality + 1]) >> 2;
        int coding = SilkSigmoidGpu.SigmQ15(RSHIFT_ROUND(snr - 2560, 4)) >> 1;                // 20 dB
        w[K + KInputQuality] = input;
        w[K + KCodingQuality] = coding;
        int adjusted = snr;
        if (w[WVars + VChannelCbr] == 0)
        {
            int b = 256 - speech;
            b = SMULWB(b << 8, b);
            adjusted = SMLAWB(adjusted, SMULBB(-8, b), SMULWB(16384 + input, coding));        // -BG_SNR_DECR_dB in Q7 >> 5
        }
        adjusted = voiced ? SMLAWB(adjusted, 512, corrQ15) : SMLAWB(adjusted, SMLAWB(3072, -104858, snr), 16384 - input);

        // sparse frames without a pitch take the smaller quantization offset: how much the residual's energy changes every 2 ms
        int offset = 0;
        if (!voiced)
        {
            int len = 2 * fs, segments = 5 * subframes / 2, variation = 0, before = 0;
            for (int k = 0; k < segments; k++)
            {
                SumSqrShift(w, WResPitch + st[c + CLtpMem] + k * len, len, out int energy, out int shift);
                int log = LIN2LOG(energy + (len >> shift));
                if (k > 0) variation += IABS(log - before);
                before = log;
            }
            offset = variation > 77 * (segments - 1) ? 0 : 1;                                 // ENERGY_VARIATION_THRESHOLD_QNT_OFFSET
        }
        st[ix + IxOffset] = offset;

        int strength = SMULWB(w[K + KPredGain], 66), warping = st[c + CWarping];              // FIND_PITCH_WHITE_NOISE_FRACTION
        int expansion = DIV32_varQ(61604, SMLAWW(65536, strength, strength), 16);             // BANDWIDTH_EXPANSION
        bool warped = warping > 0;
        if (warped) warping = SMLAWB(warping, coding, 2621);                                  // 0.01, 18
        int flat = 3 * fs, slope = (win - flat) >> 1, x = c + CXBuf + st[c + CLtpMem] - st[c + CLaShape];
        for (int s = 0; s < subframes; s++)
        {
            SineWindow(st, x, w, windowed, tab, false, slope);
            for (int k = slope; k < slope + flat; k++) w[windowed + k] = st[x + k];
            SineWindow(st, x + slope + flat, w, windowed + slope + flat, tab, true, slope);
            x += st[c + CSubfr];
            int scale = warped ? WarpedAutocorrelation(w, windowed, win, corr, order, warping, scr) : Autocorrelation(w, windowed, win, corr, order);
            w[corr] += IMAX(SMULWB(w[corr] >> 4, 31), 1);                                     // SHAPE_WHITE_NOISE_FRACTION
            int energy = Schur64(w, rc, corr, order, scr);
            for (int k = 0; k < order; k++)
            {
                int r = w[rc + k];
                for (int m = 0; m < (k + 1) >> 1; m++)
                {
                    int t1 = w[ar + m], t2 = w[ar + k - m - 1];
                    w[ar + m] = SMLAWW(t1, t2, r);
                    w[ar + k - m - 1] = SMLAWW(t2, t1, r);
                }
                w[ar + k] = -(r << 8);
            }
            int q = -scale;
            if ((q & 1) != 0)
            {
                q--;
                energy >>= 1;
            }
            int gain = LSHIFT_SAT32(SQRT_APPROX(energy), 16 - (q >> 1));
            if (warped)
            {
                int g = w[ar + order - 1];
                for (int k = order - 2; k >= 0; k--) g = SMLAWB(w[ar + k], g, -warping);
                g = INVERSE32_varQ(SMLAWB(1 << 24, g, warping), 40);
                if (gain < 16384) gain = SMULWW(gain, g);
                else
                {
                    gain = SMULWW(RSHIFT_ROUND(gain, 1), g);
                    gain = gain >= int.MaxValue >> 1 ? int.MaxValue : gain << 1;
                }
            }
            w[K + KGains + s] = gain;
            ExpandBandwidth32(w, ar, order, expansion);
            if (warped)
            {
                LimitWarped(w, ar, warping, order);
                for (int k = 0; k < order; k++) w[K + KAr + s * MaxShapeOrder + k] = SAT16(RSHIFT_ROUND(w[ar + k], 11));
            }
            else FitCoefficients(w, ar, K + KAr + s * MaxShapeOrder, 11, order);
        }

        int factor = LOG2LIN(-SMLAWB(-2048, adjusted, 10486)), floor = LOG2LIN(SMLAWB(2048, 256, 10486));   // 0.16; MIN_QGAIN_DB
        for (int s = 0; s < subframes; s++) w[K + KGains + s] = ADD_POS_SAT32(SMULWW(w[K + KGains + s], factor), floor);

        // low frequencies, tilt and pitch
        strength = 64 * SMLAWB(4096, 4096, st[c + CQuality] - 32768);                         // LOW_FREQ_SHAPING, LOW_QUALITY_LOW_FREQ_SHAPING_DECR
        strength = (strength * speech) >> 8;
        int tilt = -16384, harmonic = 0;                                                      // HP_NOISE_COEF
        for (int s = 0; s < subframes; s++)
        {
            int b = voiced ? 3277 / fs + 49152 / w[K + KPitch + s] : 21299 / fs;
            int low = 16384 - b - SMULWB(strength, voiced ? b : SMULWB(39322, b));
            w[K + KLf + s] = low << 16 | (b - 16384) & 0xFFFF;
        }
        if (voiced)
        {
            tilt -= SMULWB(49152, SMULWB(5872026, speech));                                   // HARM_HP_NOISE_COEF
            harmonic = SMLAWB(19661, 65536 - SMULWB(262144 - (coding << 4), input), 13107);   // HARMONIC_SHAPING, HIGH_RATE_OR_LOW_QUALITY_HARMONIC_SHAPING
            harmonic = SMULWB(harmonic << 1, SQRT_APPROX(corrQ15 << 15));
        }
        int smoothHarmonic = st[c + CHarmSmooth], smoothTilt = st[c + CTiltSmooth];
        for (int s = 0; s < 4; s++)
        {
            smoothHarmonic = SMLAWB(smoothHarmonic, harmonic - smoothHarmonic, 26214);        // SUBFR_SMTH_COEF
            smoothTilt = SMLAWB(smoothTilt, tilt - smoothTilt, 26214);
            w[K + KHarm + s] = RSHIFT_ROUND(smoothHarmonic, 2);
            w[K + KTilt + s] = RSHIFT_ROUND(smoothTilt, 2);
        }
        st[c + CHarmSmooth] = smoothHarmonic;
        st[c + CTiltSmooth] = smoothTilt;
    }

    // silk_warped_autocorrelation_FIX: lags 0 to order of the n values at w[x], where each step of delay is an allpass. Returns the scale. The reference sums
    // state * input << 13 >> 16 (that is state * input >> 3) in 64 bits; here a sum is high * 2^21 + low, and neither part can overflow over 240 values.
    private static int WarpedAutocorrelation(ArrayView<int> w, int x, int n, int r, int order, int warping, int scr)
    {
        int high = scr, low = scr + 32, state = scr + 64;
        for (int k = 0; k <= order; k++)
        {
            w[high + k] = 0;
            w[low + k] = 0;
            w[state + k] = 0;
        }
        for (int t = 0; t < n; t++)
        {
            int input = w[x + t], v = input << 13;
            for (int k = 0; k <= order; k++)
            {
                int old = w[state + k], p = (v >> 16) * input, q = ((v & 0xFFFF) * input) >> 3;
                w[state + k] = v;
                w[high + k] += (p >> 8) + (q >> 21);
                w[low + k] += ((p & 0xFF) << 13) + (q & 0x1FFFFF);
                if (k < order) v = SMLAWB(old, w[state + k + 1] - v, warping);
            }
        }
        for (int k = 0; k <= order; k++)
        {
            w[high + k] += w[low + k] >> 21;
            w[low + k] &= 0x1FFFFF;
        }
        int bits = w[high] > 0 ? 53 - CLZ32(w[high]) : 32 - CLZ32(w[low]);
        int shift = LIMIT(29 - bits, -22, 20);
        for (int k = 0; k <= order; k++)
        {
            int h = w[high + k], l = w[low + k];
            w[r + k] = shift >= 0 ? (shift < 11 ? h << (21 + shift) : 0) + (l << shift) : shift >= -21 ? (h << (21 + shift)) + (l >> -shift) : h >> 1;
        }
        return -(10 + shift);
    }

    // silk_schur64: reflection coefficients in Q16, and what energy is left
    private static int Schur64(ArrayView<int> w, int rc, int corr, int order, int scr)
    {
        int a = scr, b = scr + 32;                                                            // C[k][0], C[k][1]
        for (int k = 0; k <= order; k++)
        {
            w[a + k] = w[corr + k];
            w[b + k] = w[corr + k];
        }
        bool nothing = w[corr] <= 0, unstable = nothing;
        for (int k = 0; k < order; k++)
        {
            int r = 0;
            if (!unstable)
            {
                int next = w[a + k + 1];
                if (IABS(next) >= w[b])
                {
                    unstable = true;
                    r = next > 0 ? -64881 : 64881;                                            // 0.99
                }
                else
                {
                    int r31 = DIV32_varQ(-next, w[b], 31);
                    r = RSHIFT_ROUND(r31, 15);
                    for (int m = 0; m < order - k; m++)
                    {
                        int c1 = w[a + m + k + 1], c2 = w[b + m];
                        w[a + m + k + 1] = c1 + SMMUL(c2 << 1, r31);
                        w[b + m] = c2 + SMMUL(c1 << 1, r31);
                    }
                }
            }
            w[rc + k] = r;
        }
        return nothing ? 0 : IMAX(1, w[b]);
    }

    // limit_warped_coefs: from the warped filter to one whose first coefficient is 1, narrowed until all of its coefficients are below 3.999
    private static void LimitWarped(ArrayView<int> w, int a, int lambda, int order)
    {
        const int Limit = 67092087 >> 4;
        int gain = 0;
        bool done = false;
        for (int pass = 0; pass <= 10 && !done; pass++)
        {
            // to the filter with a leading 1
            for (int k = order - 1; k > 0; k--) w[a + k - 1] = SMLAWB(w[a + k - 1], w[a + k], -lambda);
            gain = DIV32_varQ(SMLAWB(65536, -lambda, lambda), SMLAWB(1 << 24, w[a], lambda), 24);
            int max = -1, at = 0;
            for (int k = 0; k < order; k++)
            {
                int v = SMULWW(gain, w[a + k]), size = IABS(v);
                w[a + k] = v;
                if (size > max)
                {
                    max = size;
                    at = k;
                }
            }
            max >>= 4;
            done = max <= Limit || pass == 10;
            if (!done)
            {
                // back, and narrower
                for (int k = 1; k < order; k++) w[a + k - 1] = SMLAWB(w[a + k - 1], w[a + k], lambda);
                gain = INVERSE32_varQ(gain, 32);
                for (int k = 0; k < order; k++) w[a + k] = SMULWW(gain, w[a + k]);
                int chirp = 64881 - DIV32_varQ(SMULWB(max - Limit, SMLABB(819, 102, pass)), max * (at + 1), 22);
                ExpandBandwidth32(w, a, order, chirp);
            }
        }
    }

    // silk_LPC_fit: the coefficients at a in 16 bits, less by a shift, at y; narrowed if they do not fit
    private static void FitCoefficients(ArrayView<int> w, int a, int y, int shift, int order)
    {
        bool fits = false;
        for (int pass = 0; pass < 10 && !fits; pass++)
        {
            int max = 0, at = 0;
            for (int k = 0; k < order; k++)
            {
                int size = IABS(w[a + k]);
                if (size > max)
                {
                    max = size;
                    at = k;
                }
            }
            max = RSHIFT_ROUND(max, shift);
            fits = max <= 32767;
            if (!fits)
            {
                max = IMIN(max, 163838);
                ExpandBandwidth32(w, a, order, 65470 - ((max - 32767) << 14) / ((max * (at + 1)) >> 2));   // 0.999
            }
        }
        for (int k = 0; k < order; k++)
        {
            int v = RSHIFT_ROUND(w[a + k], shift);
            if (!fits)
            {
                v = SAT16(v);
                w[a + k] = v << shift;
            }
            w[y + k] = v;
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// A channel's predictors (libopus silk/fixed/find_pred_coefs_FIX.c and what it calls): how each 5 ms follow from the sound a pitch period before (LTP), quantized at
// once, and the short filter for what that leaves (LPC, by Burg's method), as line spectral frequencies. If the first half of the frame is predicted better by
// something between the last frame's filter and this one, that is what it gets.
//
// The reference's sums and products of 64 bits are pairs of ints here.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;
using T = SpawnDev.Codecs.Audio.Opus.Silk.SilkEncoderTab;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

internal static partial class SilkEncoderGpu
{
    // what PredictKernel leaves for FilterKernel in the scratch: the filter's input (each subframe with the samples of the filter's length before it), the
    // line spectral frequencies, the inverse gains; then scratch of either
    private const int SLpcIn = WScr, SNlsf = SLpcIn + MaxFrame + 4 * MaxLpc, SLocalGains = SNlsf + MaxLpc, SFree = SLocalGains + 4;

    /// <summary>silk_find_pred_coefs_FIX for channel <paramref name="n"/>, up to silk_find_LPC_FIX.</summary>
    public static void PredictKernel(Index1D i, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int n)
    {
        if (w[WVars + VActive] != 0) FindPredictors(st, Channel(n), w, tab);
    }

    private static void FindPredictors(ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab)
    {
        int subframes = st[c + CNbSubfr], len = st[c + CSubfr], order = st[c + CLpcOrder], ix = c + CIndices, K = WCtrl, inverse = SFree, scr = SFree + 4;
        int least = int.MaxValue >> 6;
        for (int s = 0; s < subframes; s++) least = IMIN(least, w[K + KGains + s]);
        for (int s = 0; s < subframes; s++)
        {
            int g = IMAX(DIV32_varQ(least, w[K + KGains + s], 14), 100);
            w[inverse + s] = g;
            w[SLocalGains + s] = 65536 / g;
        }
        bool voiced = st[ix + IxSignal] == Voiced;
        w[K + KLtpGain] = 0;
        if (voiced)
        {
            FindLtp(w, WResPitch + st[c + CLtpMem], K + KPitch, len, subframes, scr, scr + 100);
            QuantizeLtp(st, c, w, tab, scr, scr + 100, len, subframes);
            // silk_LTP_scale_ctrl_FIX: less of it where a lost packet would hurt for long
            int scale = 0;
            if (w[WVars + VCond] == CodeIndependently)
            {
                int loss = st[c + CLossPercent] * st[c + CFramesPerPacket];
                if (st[c + CLbrrFlag] != 0) loss = 2 + SMULBB(loss, loss) / 100;
                int risk = SMULBB(w[K + KLtpGain], loss);
                if (risk > LOG2LIN(3796 - st[c + CSnr])) scale++;                             // 128 * 7 + 2900
                if (risk > LOG2LIN(4796 - st[c + CSnr])) scale++;
            }
            st[ix + IxLtpScale] = scale;
            w[K + KLtpScale] = scale == 0 ? 15565 : scale == 1 ? 12288 : 8192;                // silk_LTPScales_table_Q14
        }
        else
        {
            for (int k = 0; k < 5 * subframes; k++) w[K + KLtp + k] = 0;
            st[c + CSumLogGain] = 0;
        }

        // the short filter's input: what LTP leaves (silk_LTP_analysis_filter_FIX) or the sound itself, as loud as the noise may be
        int y = SLpcIn;
        for (int s = 0; s < subframes; s++)
        {
            int x = c + CXBuf + st[c + CLtpMem] - order + s * len, lag = x - w[K + KPitch + s], b = K + KLtp + 5 * s, gain = w[inverse + s];
            for (int k = 0; k < len + order; k++)
            {
                int v = st[x + k];
                if (voiced)
                {
                    int sum = 0;
                    for (int j = 0; j < 5; j++) sum += st[lag + k + 2 - j] * w[b + j];
                    v = SAT16(v - RSHIFT_ROUND(sum, 14));
                }
                w[y + k] = SMULWB(gain, v);
            }
            y += len + order;
        }

        bool first = st[c + CFirstFrame] != 0;
        int leastInverse = 10737418;                                                          // 1 / MAX_PREDICTION_POWER_GAIN_AFTER_RESET, 30
        if (!first)
            leastInverse = DIV32_varQ(LOG2LIN(SMLAWB(2048, w[K + KLtpGain], 21845)), SMULWW(10000, SMLAWB(65536, 196608, w[K + KCodingQuality])), 14);
        st[ix + IxInterp] = FindLpc(st, c + CPrevNlsf, w, tab, leastInverse, len + order, subframes, order, st[c + CInterpolate] != 0 && !first && subframes == 4, scr);
    }

    // ---- long term ----

    // silk_find_LTP_FIX with silk_corrMatrix_FIX and silk_corrVector_FIX: for each subframe the correlations of the five samples around the lag with each other
    // (25 at xx) and with the subframe (5 at xt), relative to the energy, in Q17
    private static void FindLtp(ArrayView<int> w, int r, int pitch, int len, int subframes, int xx, int xt)
    {
        for (int s = 0; s < subframes; s++)
        {
            int x = r - w[pitch + s] - 2, m = xx + 25 * s, t = xt + 5 * s;
            SumSqrShift(w, r, len + 5, out int own, out int ownShift);
            SumSqrShift(w, x, len + 4, out int energy, out int shift);
            int all = energy;
            for (int k = 0; k < 4; k++) energy -= (w[x + k] * w[x + k]) >> shift;
            int p1 = x + 4;
            for (int lag = 0; lag < 5; lag++)
            {
                int p2 = p1 - lag, e = energy;
                if (lag > 0) e = ShiftedDot(w, p1, p2, len, shift);
                for (int j = 0; j < 5 - lag; j++)
                {
                    if (j > 0) e += ((w[p1 - j] * w[p2 - j]) >> shift) - ((w[p1 + len - j] * w[p2 + len - j]) >> shift);
                    w[m + 5 * (lag + j) + j] = e;
                    w[m + 5 * j + lag + j] = e;
                }
            }
            int extra = ownShift - shift;
            if (extra > 0)
            {
                for (int k = 0; k < 25; k++) w[m + k] >>= extra;
                all >>= extra;
                shift = ownShift;
            }
            else own >>= -extra;
            int most = IMAX(SMLAWB(1, all, 1966), own);                                       // LTP_CORR_INV_MAX
            for (int k = 0; k < 5; k++) w[t + k] = Ratio17(ShiftedDot(w, p1 - k, r, len, shift), most);
            for (int k = 0; k < 25; k++) w[m + k] = Ratio17(w[m + k], most);
            r += len;
        }
    }

    private static int ShiftedDot(ArrayView<int> w, int a, int b, int len, int shift)
    {
        int sum = 0;
        for (int k = 0; k < len; k++) sum += (w[a + k] * w[b + k]) >> shift;
        return sum;
    }

    // (a << 17) / b for b > 0, by hand: the dividend has 49 bits
    private static int Ratio17(int a, int b)
    {
        uint size = (uint)IABS(a), d = (uint)b, q = size / d, r = size % d;
        for (int k = 0; k < 17; k++)
        {
            r <<= 1;
            q <<= 1;
            if (r >= d)
            {
                r -= d;
                q++;
            }
        }
        return a < 0 ? -(int)q : (int)q;
    }

    // silk_quant_LTP_gains with silk_VQ_WMat_EC: each subframe's filter out of one of three books, the book that costs least for the frame
    private static void QuantizeLtp(ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab, int xx, int xt, int len, int subframes)
    {
        int ix = c + CIndices, least = int.MaxValue, energy = 0, bestSum = 0, gain = 0, kept = SFree + 200;
        for (int book = 0; book < 3; book++)
        {
            int at = (8 << book) - 8, size = 8 << book, sumLog = st[c + CSumLogGain], total = 0;
            energy = 0;
            for (int s = 0; s < subframes; s++)
            {
                int most = LOG2LIN(5333 - sumLog + 896) - 51;                                 // MAX_SUM_LOG_GAIN_DB / 6; a gain_safety of 0.4
                int cost = int.MaxValue, left = int.MaxValue, best = 0, m = xx + 25 * s, t = xt + 5 * s;
                for (int k = 0; k < size; k++)
                {
                    int row = T.LtpVq + 5 * (at + k), rowGain = tab[T.LtpVqGain + at + k], sum1 = 32801;   // 1.001
                    int penalty = IMAX(rowGain - most, 0) << 11;
                    for (int a = 0; a < 5; a++)
                    {
                        int sum2 = -(w[t + a] << 7);
                        for (int b = a + 1; b < 5; b++) sum2 += w[m + 5 * a + b] * tab[row + b];
                        sum2 = (sum2 << 1) + w[m + 6 * a] * tab[row + a];
                        sum1 = SMLAWB(sum1, sum2, tab[row + a]);
                    }
                    if (sum1 >= 0)
                    {
                        int bits = SMULBB(len, LIN2LOG(sum1 + penalty) - (15 << 7)) + (tab[T.LtpGainBits + at + k] << 2);
                        if (bits <= cost)
                        {
                            cost = bits;
                            left = sum1 + penalty;
                            best = k;
                            gain = rowGain;
                        }
                    }
                }
                w[kept + s] = best;
                energy = ADD_POS_SAT32(energy, left);
                total = ADD_POS_SAT32(total, cost);
                sumLog = IMAX(0, sumLog + LIN2LOG(51 + gain) - 896);
            }
            if (total <= least)
            {
                least = total;
                st[ix + IxPer] = book;
                for (int s = 0; s < subframes; s++) st[ix + IxLtp + s] = w[kept + s];
                bestSum = sumLog;
            }
        }
        int from = (8 << st[ix + IxPer]) - 8;
        for (int s = 0; s < subframes; s++)
            for (int k = 0; k < 5; k++) w[WCtrl + KLtp + 5 * s + k] = tab[T.LtpVq + 5 * (from + st[ix + IxLtp + s]) + k] << 7;
        st[c + CSumLogGain] = bestSum;
        // the energy is the last book's, as in the reference
        w[WCtrl + KLtpGain] = SMULBB(-3, LIN2LOG(energy >> (subframes == 2 ? 1 : 2)) - (15 << 7));
    }

    // ---- short term ----

    // silk_find_LPC_FIX: the frequencies at SNlsf. Returns the interpolation's factor in quarters; 4: none.
    private static int FindLpc(ArrayView<int> st, int prev, ArrayView<int> w, ArrayView<int> tab, int leastInverse, int len, int subframes, int order, bool interpolate, int scr)
    {
        int a = scr, half = a + 16, free = half + 16, factor = 4, energy = 0, q = 0;
        for (int pass = 0; pass < (interpolate ? 2 : 1); pass++)
        {
            // the whole frame, then its second half
            Burg(w, SLpcIn + pass * 2 * len, a + 16 * pass, leastInverse, len, pass == 0 ? subframes : 2, order, free, out int e, out int eq);
            if (pass == 0)
            {
                energy = e;
                q = eq;
            }
            else
            {
                // what the first half has left without interpolation
                int shift = eq - q;
                if (shift >= 0) energy -= shift < 32 ? e >> shift : 0;
                else
                {
                    energy = (energy >> -shift) - e;
                    q = eq;
                }
            }
        }
        for (int pass = interpolate ? 0 : 1; pass < 2; pass++)
        {
            if (pass == 0 || factor == 4) FilterToFrequencies(w, tab, SNlsf, pass == 0 ? half : a, order, free);
            if (pass == 0)
            {
                int mixed = free, coefs = mixed + 16, res = coefs + 16;
                for (int k = 3; k >= 0; k--)
                {
                    for (int j = 0; j < order; j++) w[mixed + j] = Between(st[prev + j], w[SNlsf + j], k);
                    FrequenciesToFilter(w, tab, coefs, mixed, order, res);
                    AnalysisFilter(w, SLpcIn, w, res, w, coefs, 2 * len, order);
                    SumSqrShift(w, res + order, len - order, out int e0, out int r0);
                    SumSqrShift(w, res + order + len, len - order, out int e1, out int r1);
                    int shift = r0 - r1, eq = -IMAX(r0, r1);
                    int e = shift >= 0 ? e0 + (e1 >> shift) : (e0 >> -shift) + e1;
                    shift = eq - q;
                    bool lower = shift >= 0 ? e >> shift < energy : -shift < 32 && e < energy >> -shift;
                    if (lower)
                    {
                        energy = e;
                        q = eq;
                        factor = k;
                    }
                }
            }
        }
        return factor;
    }

    // silk_interpolate
    private static int Between(int x0, int x1, int quarters) => x0 + (SMULBB(x1 - x0, quarters) >> 2);

    // the sum of the products of two runs of int16 in 64 bits, shifted right by r (or left by -r) and cut to 32 bits
    private static int WideDot(ArrayView<int> w, int a, int b, int len, int r)
    {
        int high = 0, low = 0;
        for (int k = 0; k < len; k++)
        {
            int p = w[a + k] * w[b + k];
            high += p >> 16;
            low += p & 0xFFFF;
        }
        high += low >> 16;
        low &= 0xFFFF;
        return r > 0 ? (high << (16 - r)) + (low >> r) : ((high << 16) + low) << -r;
    }

    // silk_burg_modified_c: the filter (Q16) for the subframes at x, each len samples with the order's samples first, and the energy that it leaves
    private static void Burg(ArrayView<int> w, int x, int result, int leastInverse, int len, int subframes, int order, int scr, out int energy, out int energyQ)
    {
        const int CondFac = 42950;                                                            // FIND_LPC_COND_FAC, 32
        int firstRow = scr, lastRow = scr + 16, af = scr + 32, caf = scr + 48, cab = scr + 72;
        int high = 0, low = 0;
        for (int k = 0; k < len * subframes; k++)
        {
            int p = w[x + k] * w[x + k];
            high += p >> 16;
            low += p & 0xFFFF;
        }
        high += low >> 16;
        low &= 0xFFFF;
        int bits = high > 0 ? 48 - CLZ32(high) : 32 - CLZ32(low);
        int r = LIMIT(bits - 28, -16, 7);
        int c0 = r > 0 ? (high << (16 - r)) + (low >> r) : ((high << 16) + low) << -r;
        for (int k = 0; k < order; k++)
        {
            int sum = 0;
            for (int s = 0; s < subframes; s++) sum += WideDot(w, x + s * len, x + s * len + k + 1, len - k - 1, r);
            w[firstRow + k] = sum;
            w[lastRow + k] = sum;
        }
        w[caf] = c0 + SMMUL(CondFac, c0) + 1;
        w[cab] = w[caf];
        int inverse = 1 << 30;
        bool reached = false;
        for (int n = 0; n < order && !reached; n++)
        {
            for (int s = 0; s < subframes; s++)
            {
                int p = x + s * len, e = p + len, u = w[p + n], v = w[e - n - 1];
                if (r > -2)
                {
                    int x1 = -(u << (16 - r)), x2 = -(v << (16 - r)), t1 = u << 9, t2 = v << 9;   // QA - 16
                    for (int k = 0; k < n; k++)
                    {
                        int before = w[p + n - k - 1], behind = w[e - n + k], f = w[af + k];
                        w[firstRow + k] = SMLAWB(w[firstRow + k], x1, before);
                        w[lastRow + k] = SMLAWB(w[lastRow + k], x2, behind);
                        t1 = SMLAWB(t1, f, before);
                        t2 = SMLAWB(t2, f, behind);
                    }
                    t1 = -t1 << (7 - r);
                    t2 = -t2 << (7 - r);
                    for (int k = 0; k <= n; k++)
                    {
                        w[caf + k] = SMLAWB(w[caf + k], t1, w[p + n - k]);
                        w[cab + k] = SMLAWB(w[cab + k], t2, w[e - n + k - 1]);
                    }
                }
                else
                {
                    int x1 = -(u << -r), x2 = -(v << -r), t1 = u << 17, t2 = v << 17;
                    for (int k = 0; k < n; k++)
                    {
                        int before = w[p + n - k - 1], behind = w[e - n + k], f = RSHIFT_ROUND(w[af + k], 8);
                        w[firstRow + k] += x1 * before;
                        w[lastRow + k] += x2 * behind;
                        t1 += before * f;
                        t2 += behind * f;
                    }
                    for (int k = 0; k <= n; k++)
                    {
                        w[caf + k] = SMLAWW(w[caf + k], -t1, w[p + n - k] << (-r - 1));
                        w[cab + k] = SMLAWW(w[cab + k], -t2, w[e - n + k - 1] << (-r - 1));
                    }
                }
            }
            int c1 = w[firstRow + n], c2 = w[lastRow + n], num = 0, nrg = w[cab] + w[caf];
            for (int k = 0; k < n; k++)
            {
                int f = w[af + k], lz = IMIN(7, CLZ32(IABS(f)) - 1);
                f <<= lz;
                lz = 7 - lz;
                c1 += SMMUL(w[lastRow + n - k - 1], f) << lz;
                c2 += SMMUL(w[firstRow + n - k - 1], f) << lz;
                num += SMMUL(w[cab + n - k], f) << lz;
                nrg += SMMUL(w[cab + k + 1] + w[caf + k + 1], f) << lz;
            }
            w[caf + n + 1] = c1;
            w[cab + n + 1] = c2;
            num = -(num + c2) << 1;
            int rc = IABS(num) < nrg ? DIV32_varQ(num, nrg, 31) : num > 0 ? int.MaxValue : int.MinValue;
            int next = SMMUL(inverse, (1 << 30) - SMMUL(rc, rc)) << 2;
            if (next <= leastInverse)
            {
                // no more gain than allowed: the coefficient that just gets there, and none behind it
                int t = (1 << 30) - DIV32_varQ(leastInverse, inverse, 30);
                rc = SQRT_APPROX(t);
                if (rc > 0)
                {
                    rc = (rc + t / rc) >> 1 << 16;
                    if (num < 0) rc = -rc;
                }
                next = leastInverse;
                reached = true;
            }
            inverse = next;
            for (int k = 0; k < (n + 1) >> 1; k++)
            {
                int t1 = w[af + k], t2 = w[af + n - k - 1];
                w[af + k] = t1 + (SMMUL(t2, rc) << 1);
                w[af + n - k - 1] = t2 + (SMMUL(t1, rc) << 1);
            }
            w[af + n] = rc >> 6;                                                              // 31 - QA
            if (reached)
            {
                for (int k = n + 1; k < order; k++) w[af + k] = 0;
            }
            else
            {
                for (int k = 0; k <= n + 1; k++)
                {
                    int t1 = w[caf + k], t2 = w[cab + n - k + 1];
                    w[caf + k] = t1 + (SMMUL(t2, rc) << 1);
                    w[cab + n - k + 1] = t2 + (SMMUL(t1, rc) << 1);
                }
            }
        }
        if (reached)
        {
            for (int k = 0; k < order; k++) w[result + k] = -RSHIFT_ROUND(w[af + k], 9);
            for (int s = 0; s < subframes; s++) c0 -= WideDot(w, x + s * len, x + s * len, order, r);
            energy = SMMUL(inverse, c0) << 2;
        }
        else
        {
            int nrg = w[caf], t = 1 << 16;
            for (int k = 0; k < order; k++)
            {
                int f = RSHIFT_ROUND(w[af + k], 9);
                nrg = SMLAWW(nrg, w[caf + k + 1], f);
                t = SMLAWW(t, f, f);
                w[result + k] = -f;
            }
            energy = SMLAWW(nrg, SMMUL(CondFac, c0), -t);
        }
        energyQ = -r;
    }

    // ---- between a filter and its line spectral frequencies ----

    // silk_A2NLSF: the frequencies of the filter at a (Q16, which is narrowed if not all of them are found)
    private static void FilterToFrequencies(ArrayView<int> w, ArrayView<int> tab, int nlsf, int a, int order, int scr)
    {
        int half = order >> 1, P = scr, Q = scr + 12, p = P, root = 0, at = 1, tries = 0, low = 0, lowY = 0, limit = 0;
        bool start = true, going = true;
        while (going)
        {
            if (start)
            {
                // silk_A2NLSF_init: the two polynomials whose zeros take turns
                w[P + half] = 1 << 16;
                w[Q + half] = 1 << 16;
                for (int k = 0; k < half; k++)
                {
                    int u = -w[a + half - k - 1], v = w[a + half + k];
                    w[P + k] = u - v;
                    w[Q + k] = u + v;
                }
                for (int k = half; k > 0; k--)
                {
                    w[P + k - 1] -= w[P + k];
                    w[Q + k - 1] += w[Q + k];
                }
                for (int k = 2; k <= half; k++)
                {
                    for (int j = half; j > k; j--)
                    {
                        w[P + j - 2] -= w[P + j];
                        w[Q + j - 2] -= w[Q + j];
                    }
                    w[P + k - 2] -= w[P + k] << 1;
                    w[Q + k - 2] -= w[Q + k] << 1;
                }
                low = tab[T.CosTab];
                p = P;
                root = 0;
                lowY = Polynomial(w, p, low, half);
                if (lowY < 0)
                {
                    // a zero at 0
                    w[nlsf] = 0;
                    p = Q;
                    lowY = Polynomial(w, p, low, half);
                    root = 1;
                }
                at = 1;
                start = false;
            }
            int high = tab[T.CosTab + at], highY = Polynomial(w, p, high, half);
            if (lowY <= 0 && highY >= limit || lowY >= 0 && highY <= -limit)
            {
                limit = highY == 0 ? 1 : 0;
                int part = -256;
                for (int m = 0; m < 3; m++)
                {
                    int mid = RSHIFT_ROUND(low + high, 1), midY = Polynomial(w, p, mid, half);
                    if (lowY <= 0 && midY >= 0 || lowY >= 0 && midY <= 0)
                    {
                        high = mid;
                        highY = midY;
                    }
                    else
                    {
                        low = mid;
                        lowY = midY;
                        part += 128 >> m;
                    }
                }
                if (IABS(lowY) < 65536)
                {
                    int den = lowY - highY, nom = (lowY << 5) + (den >> 1);
                    if (den != 0) part += nom / den;
                }
                else part += lowY / ((lowY - highY) >> 5);
                w[nlsf + root] = IMIN((at << 8) + part, 32767);
                root++;
                if (root >= order) going = false;
                else
                {
                    p = (root & 1) != 0 ? Q : P;
                    low = tab[T.CosTab + at - 1];
                    lowY = (1 - (root & 2)) << 12;
                }
            }
            else
            {
                at++;
                low = high;
                lowY = highY;
                limit = 0;
                if (at > 128)
                {
                    tries++;
                    if (tries > 16)
                    {
                        // a white spectrum
                        int step = 32768 / (order + 1);
                        for (int k = 0; k < order; k++) w[nlsf + k] = step * (k + 1);
                        going = false;
                    }
                    else
                    {
                        ExpandBandwidth32(w, a, order, 65536 - (1 << tries));
                        start = true;
                    }
                }
            }
        }
    }

    private static int Polynomial(ArrayView<int> w, int p, int x, int order)
    {
        int y = w[p + order];
        x <<= 4;
        for (int k = order - 1; k >= 0; k--) y = SMLAWW(w[p + k], y, x);
        return y;
    }

    // silk_NLSF2A: the filter (Q12) of the frequencies, narrowed until it is stable
    private static void FrequenciesToFilter(ArrayView<int> w, ArrayView<int> tab, int a, int nlsf, int order, int scr)
    {
        int half = order >> 1, cos = scr, P = scr + 16, wide = P + 20, tmp = wide + 16;
        for (int k = 0; k < order; k++)
        {
            int whole = w[nlsf + k] >> 8, part = w[nlsf + k] - (whole << 8), v = tab[T.CosTab + whole], delta = tab[T.CosTab + whole + 1] - v;
            // ordering16 0,15,8,7,4,11,12,3,2,13,10,5,6,9,14,1 and ordering10 0,9,6,3,4,5,8,1,2,7, four bits each
            uint places = order == 16 ? (k < 8 ? 0x3CB478F0u : 0x1E965AD2u) : k < 8 ? 0x18543690u : 0x72u;
            w[cos + (int)(places >> (4 * (k & 7)) & 15u)] = RSHIFT_ROUND((v << 8) + delta * part, 4);
        }
        for (int side = 0; side < 2; side++)
        {
            // silk_NLSF2A_find_poly
            int o = P + 10 * side, f = cos + side;
            w[o] = 1 << 16;
            w[o + 1] = -w[f];
            for (int k = 1; k < half; k++)
            {
                int t = w[f + 2 * k];
                w[o + k + 1] = (w[o + k - 1] << 1) - RoundedProduct16(t, w[o + k]);
                for (int j = k; j > 1; j--) w[o + j] += w[o + j - 2] - RoundedProduct16(t, w[o + j - 1]);
                w[o + 1] -= t;
            }
        }
        for (int k = 0; k < half; k++)
        {
            int p = w[P + k + 1] + w[P + k], q = w[P + 10 + k + 1] - w[P + 10 + k];
            w[wide + k] = -q - p;
            w[wide + order - k - 1] = q - p;
        }
        FitCoefficients(w, wide, a, 5, order);
        for (int k = 0; k < 16 && InversePredictionGain(w, a, order, tmp) == 0; k++)
        {
            ExpandBandwidth32(w, wide, order, 65536 - (2 << k));
            for (int j = 0; j < order; j++) w[a + j] = (short)RSHIFT_ROUND(w[wide + j], 5);
        }
    }

    // a * b, rounded, >> 16
    private static int RoundedProduct16(int a, int b) => SMULWW(a, b) + ((a * b) >> 15 & 1);

    // silk_LPC_inverse_pred_gain_c: 1 over the gain of the filter at a (Q12), Q30; 0 if it is not stable or has too much
    private static int InversePredictionGain(ArrayView<int> w, int a, int order, int t)
    {
        const int Limit = 16773022;                                                           // 0.99975, 24
        int dc = 0, inverse = 1 << 30;
        for (int k = 0; k < order; k++)
        {
            dc += w[a + k];
            w[t + k] = w[a + k] << 12;
        }
        bool good = dc < 4096;
        for (int k = order - 1; k >= 0 && good; k--)
        {
            int f = w[t + k];
            good = f <= Limit && f >= -Limit;
            if (good)
            {
                int rc = -(f << 7), left = (1 << 30) - SMMUL(rc, rc);
                inverse = SMMUL(inverse, left) << 2;
                good = inverse >= 107374;                                                     // 1 / MAX_PREDICTION_POWER_GAIN, 30
                if (good && k > 0)
                {
                    int q = 32 - CLZ32(left), over = INVERSE32_varQ(left, q + 30), wide = 0;
                    for (int j = 0; j < (k + 1) >> 1; j++)
                    {
                        int t1 = w[t + j], t2 = w[t + k - j - 1];
                        w[t + j] = ScaledDifference(t1, t2, rc, over, q, ref wide);
                        w[t + k - j - 1] = ScaledDifference(t2, t1, rc, over, q, ref wide);
                    }
                    good = wide == 0;
                }
            }
        }
        return good ? inverse : 0;
    }

    // (a - (b * rc, rounded, >> 31)) * over, rounded, >> q; wide becomes 1 if that has more than 32 bits
    private static int ScaledDifference(int a, int b, int rc, int over, int q, ref int wide)
    {
        // the product's bits from 2^31 up, and what the bits below add by rounding
        int d = SUB_SAT32(a, (SMMUL(b, rc) << 1) + (int)(((uint)(b * rc) >> 30) + 1 >> 1));
        int high = SMMUL(d, over);
        uint low = (uint)(d * over), half = 1u << (q - 1), sum = low + half;
        if (sum < low) high++;
        int result = high << (32 - q) | (int)(sum >> q);
        if (high >> q != result >> 31) wide = 1;
        return result;
    }
}

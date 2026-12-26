// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// A channel's short filter as the packet has it, and the gains (libopus silk/process_NLSFs.c, NLSF_encode.c, NLSF_VQ.c, NLSF_del_dec_quant.c, NLSF_VQ_weights_laroia.c,
// NLSF_stabilize.c, NLSF_unpack.c, NLSF_decode.c, fixed/residual_energy_FIX.c, fixed/process_gains_FIX.c, gain_quant.c): the frequencies are quantized by a vector of a book and a
// residual with delayed decisions, what the quantized filter leaves gives the gains.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;
using T = SpawnDev.Codecs.Audio.Opus.Silk.SilkEncoderTab;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

internal static partial class SilkEncoderGpu
{
    /// <summary>The rest of silk_find_pred_coefs_FIX (silk_process_NLSFs, silk_residual_energy_FIX) and silk_process_gains_FIX for channel <paramref name="n"/>.</summary>
    public static void FilterKernel(Index1D i, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int n)
    {
        if (w[WVars + VActive] != 0)
        {
            CodeFilter(st, Channel(n), w, tab);
            ProcessGains(st, Channel(n), w);
        }
    }

    private static void CodeFilter(ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab)
    {
        int order = st[c + CLpcOrder], subframes = st[c + CNbSubfr], len = st[c + CSubfr], ix = c + CIndices, prev = c + CPrevNlsf, factor = st[ix + IxInterp];
        int weights = SFree, mixed = weights + 16, mixedWeights = mixed + 16, scr = mixedWeights + 16, K = WCtrl;
        int mu = SMLAWB(3146, -268434, st[c + CSpeechActivity]);                              // 0.003, 20; -0.001, 28
        if (subframes == 2) mu += mu >> 1;
        bool interpolate = st[c + CInterpolate] != 0 && factor < 4;
        LaroiaWeights(w, weights, SNlsf, order);
        if (interpolate)
        {
            for (int k = 0; k < order; k++) w[mixed + k] = Between(st[prev + k], w[SNlsf + k], factor);
            LaroiaWeights(w, mixedWeights, mixed, order);
            int square = (short)(factor * factor << 11);
            for (int k = 0; k < order; k++) w[weights + k] = (short)((w[weights + k] >> 1) + (SMULBB(w[mixedWeights + k], square) >> 16));
        }
        int book = order == 16 ? T.Nlsf + T.NlsfBookInts : T.Nlsf;
        for (int pass = 0; pass < 2; pass++)
        {
            // the frequencies in order and apart, before they are quantized and after
            if (pass == 1) QuantizeFrequencies(st, ix, w, tab, book, weights, order, mu, st[c + CSurvivors], scr);
            Stabilize(w, SNlsf, tab, book + T.CbDeltaMin, order);
        }
        for (int half = 1; half >= 0; half--)
        {
            int a = K + KPred + half * MaxLpc;
            if (half == 1 || interpolate)
            {
                int from = SNlsf;
                if (half == 0)
                {
                    for (int k = 0; k < order; k++) w[mixed + k] = Between(st[prev + k], w[SNlsf + k], factor);
                    from = mixed;
                }
                FrequenciesToFilter(w, tab, a, from, order, scr);
            }
            else
            {
                for (int k = 0; k < order; k++) w[a + k] = w[a + MaxLpc + k];
            }
        }

        // silk_residual_energy_FIX: what the quantized filters leave of each subframe, without the gains that the input was scaled by
        for (int half = 0; half < subframes >> 1; half++)
        {
            AnalysisFilter(w, SLpcIn + 2 * half * (len + order), w, scr, w, K + KPred + half * MaxLpc, 2 * (len + order), order);
            for (int s = 0; s < 2; s++)
            {
                SumSqrShift(w, scr + order + s * (len + order), len, out int energy, out int shift);
                int at = 2 * half + s, gain = w[SLocalGains + at], lz1 = CLZ32(energy) - 1, lz2 = CLZ32(gain) - 1;
                int square = gain << lz2;
                square = SMMUL(square, square);
                w[K + KResNrg + at] = SMMUL(square, energy << lz1);
                w[K + KResNrgQ + at] = -shift + lz1 + 2 * lz2 - 64;
            }
        }
        for (int k = 0; k < order; k++) st[prev + k] = w[SNlsf + k];
    }

    // silk_NLSF_VQ_weights_laroia: frequencies close together matter more
    private static void LaroiaWeights(ArrayView<int> w, int y, int nlsf, int order)
    {
        int before = (1 << 17) / IMAX(w[nlsf], 1);                                            // 15 + NLSF_W_Q
        for (int k = 0; k < order; k++)
        {
            int next = (1 << 17) / IMAX((k + 1 < order ? w[nlsf + k + 1] : 32768) - w[nlsf + k], 1);
            w[y + k] = IMIN(before + next, 32767);
            before = next;
        }
    }

    // silk_NLSF_encode behind its silk_NLSF_stabilize, and silk_NLSF_decode up to its own
    private static void QuantizeFrequencies(ArrayView<int> st, int ix, ArrayView<int> w, ArrayView<int> tab, int book, int weights, int order, int mu, int survivors, int scr)
    {
        int err = scr, first = err + 32, second = first + 32, res = second + 256, adjusted = res + 16, pred = adjusted + 16, rates = pred + 16, free = rates + 16;
        int step = order == 16 ? 9830 : 11796, inverseStep = order == 16 ? 427 : 356;         // 0.15 and 0.18
        // silk_NLSF_VQ: the distances to the book's vectors, and the nearest of them
        for (int v = 0; v < 32; v++)
        {
            int sum = 0, before = 0;
            for (int k = order - 1; k >= 0; k--)
            {
                int at = v * order + k, d = SMULBB(w[SNlsf + k] - (tab[book + T.CbNlsfQ8 + at] << 7), tab[book + T.CbWeightQ9 + at]);
                sum += IABS(d - (before >> 1));
                before = d;
            }
            w[err + v] = sum;
        }
        // silk_insertion_sort_increasing
        for (int k = 0; k < 32; k++)
        {
            int value = w[err + k];
            if (k < survivors || value < w[err + survivors - 1])
            {
                int j = IMIN(k, survivors - 1) - 1;
                while (j >= 0 && value < w[err + j])
                {
                    w[err + j + 1] = w[err + j];
                    w[first + j + 1] = w[first + j];
                    j--;
                }
                w[err + j + 1] = value;
                w[first + j + 1] = k;
            }
        }
        int least = 0, best = 0, icdf = book + T.CbIcdf + (st[ix + IxSignal] >> 1) * 32;
        for (int s = 0; s < survivors; s++)
        {
            int v = w[first + s];
            for (int k = 0; k < order; k++)
            {
                int weight = tab[book + T.CbWeightQ9 + v * order + k];
                w[res + k] = SMULBB(w[SNlsf + k] - (tab[book + T.CbNlsfQ8 + v * order + k] << 7), weight) >> 14;
                w[adjusted + k] = (short)DIV32_varQ(w[weights + k], SMULBB(weight, weight), 21);
            }
            UnpackBook(tab, book, w, rates, pred, v, order);
            int cost = QuantizeResidual(w, second + 16 * s, res, adjusted, pred, rates, tab, book + T.CbEcRates, step, inverseStep, mu, order, free);
            int prob = (v == 0 ? 256 : tab[icdf + v - 1]) - tab[icdf + v];
            cost = SMLABB(cost, (8 << 7) - LIN2LOG(prob), mu >> 2);
            if (s == 0 || cost < least)
            {
                least = cost;
                best = s;
            }
        }
        int vector = w[first + best];
        st[ix + IxNlsf] = vector;
        for (int k = 0; k < order; k++) st[ix + IxNlsf + 1 + k] = w[second + 16 * best + k];

        // silk_NLSF_decode
        UnpackBook(tab, book, w, rates, pred, vector, order);
        int o = 0;
        for (int k = order - 1; k >= 0; k--)
        {
            int p = SMULBB(o, w[pred + k]) >> 8, index = st[ix + IxNlsf + 1 + k];
            o = SMLAWB(p, (index << 10) + (index > 0 ? -102 : index < 0 ? 102 : 0), step);    // NLSF_QUANT_LEVEL_ADJ
            int at = vector * order + k;
            w[SNlsf + k] = LIMIT((short)o * (1 << 14) / tab[book + T.CbWeightQ9 + at] + (tab[book + T.CbNlsfQ8 + at] << 7), 0, 32767);
        }
    }

    // silk_NLSF_unpack: the rates' table and the predictor for each frequency of a vector of the book
    private static void UnpackBook(ArrayView<int> tab, int book, ArrayView<int> w, int rates, int pred, int vector, int order)
    {
        for (int k = 0; k < order; k++)
        {
            int entry = tab[book + T.CbEcSel + (vector * order + k) / 2] >> (4 * (k & 1));
            w[rates + k] = (entry >> 1 & 7) * 9;
            w[pred + k] = tab[book + T.CbPredQ8 + k + (entry & 1) * (order - 1)];
        }
    }

    // A level of the residual, Q10: the whole steps nearer to 0 by NLSF_QUANT_LEVEL_ADJ
    private static int Level(int index, int step) => SMULBB((index << 10) + (index > 0 ? -102 : index < 0 ? 102 : 0), step) >> 16;

    // silk_NLSF_del_dec_quant: each residual from the last to the first by the two levels around it, the four cheapest ways so far go on. Returns the cost.
    private static int QuantizeResidual(ArrayView<int> w, int result, int x, int weights, int pred, int rates, ArrayView<int> tab, int rateTable, int step, int inverseStep, int mu, int order, int scr)
    {
        const int States = 4;
        int ind = scr, before = ind + States * 16, cost = before + 8, low = cost + 8, high = low + 4, sorted = high + 4, states = 1;
        w[cost] = 0;
        w[before] = 0;
        for (int k = order - 1; k >= 0; k--)
        {
            int table = rateTable + w[rates + k], input = w[x + k], weight = w[weights + k];
            for (int j = 0; j < states; j++)
            {
                int p = SMULBB(w[pred + k], w[before + j]) >> 8;
                int index = LIMIT(SMULBB(inverseStep, input - p) >> 16, -10, 9);              // NLSF_QUANT_MAX_AMPLITUDE_EXT
                w[ind + 16 * j + k] = index;
                int so = w[cost + j];
                for (int more = 0; more < 2; more++)
                {
                    int l = index + more, level = (short)(Level(l, step) + p), d = input - level;
                    int rate = l > 4 ? 108 + 43 * l : l < -4 ? 108 - 43 * l : IABS(l) == 4 ? 280 : tab[table + l + 4];
                    w[before + j + more * states] = level;
                    w[cost + j + more * states] = SMLABB(so + SMULBB(d, d) * weight, mu, rate);
                }
            }
            if (states <= States / 2)
            {
                for (int j = 0; j < states; j++) w[ind + 16 * (j + states) + k] = w[ind + 16 * j + k] + 1;
                states <<= 1;
                for (int j = states; j < States; j++) w[ind + 16 * j + k] = w[ind + 16 * (j - states) + k];
            }
            else
            {
                // the cheaper of each pair first
                for (int j = 0; j < States; j++)
                {
                    int a = w[cost + j], b = w[cost + j + States];
                    bool swap = a > b;
                    w[low + j] = swap ? b : a;
                    w[high + j] = swap ? a : b;
                    w[sorted + j] = swap ? j + States : j;
                    if (swap)
                    {
                        w[cost + j] = b;
                        w[cost + j + States] = a;
                        int t = w[before + j];
                        w[before + j] = w[before + j + States];
                        w[before + j + States] = t;
                    }
                }
                // and while the best of the second ones is better than the worst of the first ones it takes that one's place
                bool going = true;
                while (going)
                {
                    int least = int.MaxValue, most = 0, from = 0, to = 0;
                    for (int j = 0; j < States; j++)
                    {
                        if (least > w[high + j])
                        {
                            least = w[high + j];
                            from = j;
                        }
                        if (most < w[low + j])
                        {
                            most = w[low + j];
                            to = j;
                        }
                    }
                    going = least < most;
                    if (going)
                    {
                        w[sorted + to] = w[sorted + from] ^ States;
                        w[cost + to] = w[cost + from + States];
                        w[before + to] = w[before + from + States];
                        w[low + to] = 0;
                        w[high + from] = int.MaxValue;
                        for (int m = k; m < order; m++) w[ind + 16 * to + m] = w[ind + 16 * from + m];
                    }
                }
                for (int j = 0; j < States; j++) w[ind + 16 * j + k] += w[sorted + j] >> 2;
            }
        }
        int end = 0, total = int.MaxValue;
        for (int j = 0; j < 2 * States; j++)
        {
            if (total > w[cost + j])
            {
                total = w[cost + j];
                end = j;
            }
        }
        for (int k = 0; k < order; k++) w[result + k] = w[ind + 16 * (end & 3) + k];
        w[result] += end >> 2;
        return total;
    }

    // silk_NLSF_stabilize: the frequencies moved apart to the least distances at delta (in the tables), first the two that are closest
    private static void Stabilize(ArrayView<int> w, int f, ArrayView<int> tab, int delta, int order)
    {
        bool stable = false;
        for (int pass = 0; pass < 20 && !stable; pass++)
        {
            int least = w[f] - tab[delta], at = 0;
            for (int k = 1; k <= order; k++)
            {
                int d = (k < order ? w[f + k] : 32768) - (w[f + k - 1] + tab[delta + k]);
                if (d < least)
                {
                    least = d;
                    at = k;
                }
            }
            stable = least >= 0;
            if (!stable)
            {
                if (at == 0) w[f] = tab[delta];
                else if (at == order) w[f + order - 1] = 32768 - tab[delta + order];
                else
                {
                    int half = tab[delta + at] >> 1, low = half, high = 32768 - half;
                    for (int k = 0; k < at; k++) low += tab[delta + k];
                    for (int k = order; k > at; k--) high -= tab[delta + k];
                    int center = LIMIT(RSHIFT_ROUND(w[f + at - 1] + w[f + at], 1), low, high);
                    w[f + at - 1] = center - half;
                    w[f + at] = center - half + tab[delta + at];
                }
            }
        }
        if (!stable)
        {
            // still not: in order, then apart from the first up and from the last down
            for (int k = 1; k < order; k++)
            {
                int value = w[f + k], j = k - 1;
                while (j >= 0 && value < w[f + j])
                {
                    w[f + j + 1] = w[f + j];
                    j--;
                }
                w[f + j + 1] = value;
            }
            w[f] = IMAX(w[f], tab[delta]);
            for (int k = 1; k < order; k++) w[f + k] = IMAX(w[f + k], SAT16(w[f + k - 1] + tab[delta + k]));
            w[f + order - 1] = IMIN(w[f + order - 1], 32768 - tab[delta + order]);
            for (int k = order - 2; k >= 0; k--) w[f + k] = IMIN(w[f + k], w[f + k + 1] - tab[delta + k + 1]);
        }
    }

    // ---- gains ----

    // silk_process_gains_FIX
    private static void ProcessGains(ArrayView<int> st, int c, ArrayView<int> w)
    {
        int subframes = st[c + CNbSubfr], ix = c + CIndices, K = WCtrl, ltpGain = w[K + KLtpGain];
        bool voiced = st[ix + IxSignal] == Voiced;
        int less = voiced ? -SilkSigmoidGpu.SigmQ15(RSHIFT_ROUND(ltpGain - 1536, 4)) : 0;     // 12 dB
        int most = LOG2LIN(SMULWB(8894 - st[c + CSnr], 21627)) / st[c + CSubfr];              // 21 + 16 / 0.33; 0.33
        for (int s = 0; s < subframes; s++)
        {
            int gain = w[K + KGains + s], q = w[K + KResNrgQ + s], part = SMULWW(w[K + KResNrg + s], most);
            if (voiced) gain = SMLAWB(gain, gain, less);
            if (q > 0) part = RSHIFT_ROUND(part, q);
            else part = part >= int.MaxValue >> -q ? int.MaxValue : part << -q;
            int square = ADD_SAT32(part, SMMUL(gain, gain));
            if (square < 32767) gain = LSHIFT_SAT32(IMIN(SQRT_APPROX(SMLAWW(part << 16, gain, gain)), int.MaxValue >> 8), 8);
            else gain = LSHIFT_SAT32(IMIN(SQRT_APPROX(square), 32767), 16);
            w[K + KGains + s] = gain;
            w[K + KGainsUnq + s] = gain;
        }
        w[K + KLastGainPrev] = st[c + CLastGain];
        QuantizeGains(st, c, ix, w, K + KGains, w[WVars + VCond] == CodeConditionally, subframes);
        if (voiced) st[ix + IxOffset] = ltpGain + (st[c + CTilt] >> 8) > 128 ? 0 : 1;
        w[K + KLambda] = 1229 + SMULBB(-50, st[c + CStates]) + SMULWB(-52428, st[c + CSpeechActivity]) + SMULWB(-409, w[K + KInputQuality]) + SMULWB(-818, w[K + KCodingQuality])
            + SMULWB(52429, QuantizationOffset(st[ix + IxSignal], st[ix + IxOffset]));        // LAMBDA_*
    }

    // silk_gains_quant: the gains' indices at ix, the gains as they are then, and the last one's index in the state
    private static void QuantizeGains(ArrayView<int> st, int c, int ix, ArrayView<int> w, int gains, bool conditional, int subframes)
    {
        const int Offset = 2090, Scale = 2251, InverseScale = 1907825;
        int last = st[c + CLastGain];
        for (int s = 0; s < subframes; s++)
        {
            int index = SMULWB(Scale, LIN2LOG(w[gains + s]) - Offset);
            if (index < last) index++;
            index = LIMIT(index, 0, 63);
            if (s == 0 && !conditional)
            {
                index = LIMIT(index, last - 4, 63);
                last = index;
            }
            else
            {
                // big steps up count double
                int big = 8 + last;                                                           // 2 * MAX_DELTA_GAIN_QUANT - N_LEVELS_QGAIN
                index -= last;
                if (index > big) index = big + ((index - big + 1) >> 1);
                index = LIMIT(index, -4, 36);
                last = index > big ? IMIN(last + (index << 1) - big, 63) : last + index;
                index += 4;
            }
            st[ix + IxGains + s] = index;
            w[gains + s] = LOG2LIN(IMIN(SMULWB(InverseScale, last) + Offset, 3967));
        }
        st[c + CLastGain] = last;
    }
}

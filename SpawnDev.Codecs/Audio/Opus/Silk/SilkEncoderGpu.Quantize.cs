// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// A channel's samples as pulses, and as many bits as there may be (libopus silk/fixed/encode_frame_FIX.c, NSQ.c, NSQ_del_dec.c): the noise shaping quantizer, plain or with
// delayed decisions, once for the redundant copy that the next packet will carry and up to seven times for the frame, with other gains until its size fits.
//
// Two kernels, one for each quantizer, so that a shader has only one of them. What a pass needs from before is in the state view until the frame is done: a pass works on copies in the
// work view.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using SpawnDev.Codecs.Audio.Opus.Celt;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

internal static partial class SilkEncoderGpu
{
    // the quantizers' scratch: the predictor's input (sLTP_Q15), the scaled input of a subframe, then what only delayed decisions have
    private const int QLtp = WScr, QX = QLtp + 2 * MaxFrame, QGain = QX + MaxSubframe, QSample = QGain + Delay, QStates = QSample + 4 * 14, QLoop = QStates + 4 * DInts;
    // the search for the gains: each subframe's gain factor so far, its pulses, whether it is settled; the gains during the redundant copy; the range coder of the best size so far
    private const int LFactor = QLoop, LSum = LFactor + 4, LLock = LSum + 4, LGains = LLock + 4, LEnc = LGains + 4, QTree = LEnc + 16;

    // NSQ_del_dec_struct
    private const int Delay = 40;                                                             // DECISION_DELAY
    private const int DLpc = 0, DRand = DLpc + MaxSubframe + MaxLpc, DQ = DRand + Delay, DXq = DQ + Delay, DPred = DXq + Delay, DShape = DPred + Delay, DAr = DShape + Delay,
        DLf = DAr + MaxShapeOrder, DDiff = DLf + 1, DSeed = DDiff + 1, DSeedInit = DSeed + 1, DRd = DSeedInit + 1, DInts = DRd + 1;

    // the search's own values
    private struct GainSearch
    {
        public int Pass, Going, Fresh, Bits, MaxBits, Cbr, Margin, Factor, GainsId, FoundLower, LowerId, LowerBits, LowerFactor, LowerLastGain, FoundUpper, UpperId, UpperBits, UpperFactor;
        public int Seed, PrevLagIndex, PrevSignal;
    }

    /// <summary>
    /// The rest of silk_encode_frame_FIX for channel <paramref name="n"/> of frame <paramref name="block"/>, with silk_NSQ: for complexities whose silk_setup_complexity has one state and
    /// no warping (0 and 1).
    /// </summary>
    public static void QuantizeKernel(Index1D i, ArrayView<int> ctl, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, ArrayView<byte> output, int block, int n)
    {
        int c = Channel(n);
        if (w[WVars + VActive] != 0)
        {
            var enc = LoadEnc(w, WEnc);
            var g = BeginSearch(st, c, w);
            while (g.Going != 0)
            {
                BeginPass(ref g, st, c, w, block);
                if (g.Fresh != 0) Quantize(st, c, w, g.Pass < 0 ? c + CIndicesLbrr + block * IxInts : c + CIndices, g.Pass < 0 ? c + CPulsesLbrr + block * MaxFrame : c + CPulses);
                EndPass(ref g, ref enc, ctl, st, c, w, tab, output);
            }
            EndSearch(ref enc, st, c, w);
        }
        EndChannel(st, c, block, n == ctl[(int)Ctl.ChannelsInternal] - 1);
    }

    /// <summary><see cref="QuantizeKernel"/> with silk_NSQ_del_dec, for the complexities from 2 on.</summary>
    public static void QuantizeDelayedKernel(Index1D i, ArrayView<int> ctl, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, ArrayView<byte> output, int block, int n)
    {
        int c = Channel(n);
        if (w[WVars + VActive] != 0)
        {
            var enc = LoadEnc(w, WEnc);
            var g = BeginSearch(st, c, w);
            while (g.Going != 0)
            {
                BeginPass(ref g, st, c, w, block);
                if (g.Fresh != 0) QuantizeDelayed(st, c, w, g.Pass < 0 ? c + CIndicesLbrr + block * IxInts : c + CIndices, g.Pass < 0 ? c + CPulsesLbrr + block * MaxFrame : c + CPulses);
                EndPass(ref g, ref enc, ctl, st, c, w, tab, output);
            }
            EndSearch(ref enc, st, c, w);
        }
        EndChannel(st, c, block, n == ctl[(int)Ctl.ChannelsInternal] - 1);
    }

    // ---- the search for the gains ----

    private static GainSearch BeginSearch(ArrayView<int> st, int c, ArrayView<int> w)
    {
        GainSearch g = default;
        // the redundant copy goes first: LBRR_SPEECH_ACTIVITY_THRES
        g.Pass = st[c + CLbrrEnabled] != 0 && st[c + CSpeechActivity] > 77 ? -1 : 0;
        g.Going = 1;
        g.MaxBits = w[WVars + VChannelMaxBits];
        g.Cbr = w[WVars + VChannelCbr];
        g.Margin = g.Cbr != 0 ? 5 : g.MaxBits / 4;
        g.Factor = 256;
        g.LowerId = -1;
        g.UpperId = -1;
        g.GainsId = GainsId(st, c + CIndices, st[c + CNbSubfr]);
        g.Seed = st[c + CIndices + IxSeed];
        g.PrevLagIndex = st[c + CEcPrevLag];
        g.PrevSignal = st[c + CEcPrevSignal];
        for (int k = 0; k < 4; k++) w[LLock + k] = 0;
        return g;
    }

    // silk_gains_ID
    private static int GainsId(ArrayView<int> st, int ix, int subframes)
    {
        int id = 0;
        for (int s = 0; s < subframes; s++) id = st[ix + IxGains + s] + (id << 8);
        return id;
    }

    private static void BeginPass(ref GainSearch g, ArrayView<int> st, int c, ArrayView<int> w, int block)
    {
        int ix = c + CIndices, subframes = st[c + CNbSubfr], gains = WCtrl + KGains;
        if (g.Pass < 0)
        {
            // silk_LBRR_encode_FIX up to its quantizer: the frame's own indices with a greater gain
            int copy = c + CIndicesLbrr + block * IxInts;
            bool first = block == 0 || st[c + CLbrrFlags + IMAX(block - 1, 0)] == 0;
            st[c + CLbrrFlags + block] = 1;
            for (int k = 0; k < IxInts; k++) st[copy + k] = st[ix + k];
            if (first)
            {
                st[c + CLbrrPrevGain] = st[c + CLastGain];
                st[copy + IxGains] = IMIN(st[copy + IxGains] + st[c + CLbrrGainIncrease], 63);
            }
            // silk_gains_dequant
            int last = st[c + CLbrrPrevGain];
            for (int s = 0; s < subframes; s++)
            {
                w[LGains + s] = w[gains + s];
                int index = st[copy + IxGains + s];
                if (s == 0 && w[WVars + VCond] != CodeConditionally) last = IMAX(index, last - 16);
                else
                {
                    int step = index - 4, big = 8 + last;
                    last += step > big ? (step << 1) - big : step;
                }
                last = LIMIT(last, 0, 63);
                w[gains + s] = LOG2LIN(IMIN(SMULWB(1907825, last) + 2090, 3967));
            }
            st[c + CLbrrPrevGain] = last;
        }
        // gains that have been tried have their size already
        g.Fresh = g.GainsId == g.LowerId || g.GainsId == g.UpperId ? 0 : 1;
        if (g.Fresh != 0)
        {
            for (int k = 0; k < NInts; k++) w[WNsq + k] = st[c + CNsq + k];
            if (g.Pass >= 0)
            {
                st[ix + IxSeed] = g.Seed;
                st[c + CEcPrevLag] = g.PrevLagIndex;
                st[c + CEcPrevSignal] = g.PrevSignal;
            }
        }
        else g.Bits = g.GainsId == g.LowerId ? g.LowerBits : g.UpperBits;
    }

    private static void EndPass(ref GainSearch g, ref OpusRangeEncoderGpuState enc, ArrayView<int> ctl, ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab, ArrayView<byte> output)
    {
        const int LastPass = 6;
        int ix = c + CIndices, subframes = st[c + CNbSubfr], len = st[c + CSubfr], frame = st[c + CFrame], gains = WCtrl + KGains, before = w[WCtrl + KLastGainPrev];
        int outAt = ctl[(int)Ctl.OutAt], cond = w[WVars + VCond];
        if (g.Pass < 0)
        {
            for (int s = 0; s < subframes; s++) w[gains + s] = w[LGains + s];
            g.Pass = 0;
        }
        else
        {
            if (g.Fresh != 0)
            {
                bool again = true;
                for (int attempt = 0; attempt < 2 && again; attempt++)
                {
                    enc = LoadEnc(w, WEnc);
                    if (attempt == 1)
                    {
                        // nothing has fitted: the last frame's gains and no pulses at all
                        st[c + CLastGain] = before;
                        for (int s = 0; s < subframes; s++) st[ix + IxGains + s] = 4;
                        if (cond != CodeConditionally) st[ix + IxGains] = before;
                        st[c + CEcPrevLag] = g.PrevLagIndex;
                        st[c + CEcPrevSignal] = g.PrevSignal;
                        for (int k = 0; k < frame; k++) st[c + CPulses + k] = 0;
                    }
                    int count = 0;
                    ListIndices(st, c, ix, w, tab, cond, false, ref count);
                    ListPulses(st, c, ix, c + CPulses, w, tab, ref count);
                    WriteSymbols(ref enc, output, outAt, (uint)ctl[(int)Ctl.Storage], w, count);
                    g.Bits = OpusRangeEncoderGpu.Tell(ref enc);
                    again = g.Pass == LastPass && g.FoundLower == 0 && g.Bits > g.MaxBits;
                }
            }
            bool over = g.Bits > g.MaxBits, done = g.Cbr == 0 && g.Pass == 0 && !over;
            if (!done && g.Pass == LastPass)
            {
                if (g.FoundLower != 0 && (g.GainsId == g.LowerId || over))
                {
                    // back to the largest size that fitted
                    int from = w[WEnc];
                    enc = LoadEnc(w, LEnc);
                    for (int k = from; k < (int)enc.Offs; k++) output[outAt + k] = (byte)w[WBytes + k - from];
                    for (int k = 0; k < NInts; k++) w[WNsq + k] = w[WNsqLower + k];
                    st[c + CLastGain] = g.LowerLastGain;
                }
                done = true;
            }
            else if (!done)
            {
                if (over)
                {
                    if (g.FoundLower == 0 && g.Pass >= 2)
                    {
                        // greater gains alone do not do it: more weight on the rate
                        w[WCtrl + KLambda] += w[WCtrl + KLambda] >> 1;
                        g.FoundUpper = 0;
                        g.UpperId = -1;
                    }
                    else
                    {
                        g.FoundUpper = 1;
                        g.UpperBits = g.Bits;
                        g.UpperFactor = g.Factor;
                        g.UpperId = g.GainsId;
                    }
                }
                else if (g.Bits < g.MaxBits - g.Margin)
                {
                    g.FoundLower = 1;
                    g.LowerBits = g.Bits;
                    g.LowerFactor = g.Factor;
                    if (g.GainsId != g.LowerId)
                    {
                        g.LowerId = g.GainsId;
                        int from = w[WEnc];
                        SaveEnc(w, LEnc, ref enc);
                        for (int k = from; k < (int)enc.Offs; k++) w[WBytes + k - from] = output[outAt + k];
                        for (int k = 0; k < NInts; k++) w[WNsqLower + k] = w[WNsq + k];
                        g.LowerLastGain = st[c + CLastGain];
                    }
                }
                else done = true;
            }
            if (!done) NextGains(ref g, st, c, w, over, subframes, len, gains, before, cond);
            g.Going = done ? 0 : 1;
        }
    }

    private static void NextGains(ref GainSearch g, ArrayView<int> st, int c, ArrayView<int> w, bool over, int subframes, int len, int gains, int before, int cond)
    {
        if (g.FoundLower == 0 && over)
        {
            // a subframe whose pulses no longer get fewer keeps its best gain
            for (int s = 0; s < subframes; s++)
            {
                int sum = 0;
                for (int k = 0; k < len; k++) sum += IABS(st[c + CPulses + s * len + k]);
                if (g.Pass == 0 || sum < w[LSum + s] && w[LLock + s] == 0)
                {
                    w[LSum + s] = sum;
                    w[LFactor + s] = g.Factor;
                }
                else w[LLock + s] = 1;
            }
        }
        if ((g.FoundLower & g.FoundUpper) == 0) g.Factor = over ? IMIN(1024, g.Factor * 3 / 2) : IMAX(64, g.Factor * 4 / 5);
        else
        {
            // between the two, but not nearer to one of them than a quarter
            int range = g.UpperFactor - g.LowerFactor, low = g.LowerFactor + (range >> 2), high = g.UpperFactor - (range >> 2);
            g.Factor = g.LowerFactor + range * (g.MaxBits - g.LowerBits) / (g.UpperBits - g.LowerBits);
            if (g.Factor > low) g.Factor = low;
            else if (g.Factor < high) g.Factor = high;
        }
        for (int s = 0; s < subframes; s++)
            w[gains + s] = LSHIFT_SAT32(SMULWB(w[WCtrl + KGainsUnq + s], w[LLock + s] != 0 ? w[LFactor + s] : g.Factor), 8);
        st[c + CLastGain] = before;
        QuantizeGains(st, c, c + CIndices, w, gains, cond == CodeConditionally, subframes);
        g.GainsId = GainsId(st, c + CIndices, subframes);
        g.Pass++;
    }

    private static void EndSearch(ref OpusRangeEncoderGpuState enc, ArrayView<int> st, int c, ArrayView<int> w)
    {
        for (int k = 0; k < NInts; k++) st[c + CNsq + k] = w[WNsq + k];
        SaveEnc(w, WEnc, ref enc);
        ShiftInput(st, c);
        st[c + CPrevLag] = w[WCtrl + KPitch + st[c + CNbSubfr] - 1];
        st[c + CPrevSignal] = st[c + CIndices + IxSignal];
        st[c + CFirstFrame] = 0;
        w[WVars + VBytes] = (OpusRangeEncoderGpu.Tell(ref enc) + 7) >> 3;
    }

    // ---- the quantizers ----

    // What both do before a subframe (silk_nsq_scale_states, silk_LPC_analysis_filter for the long term predictor): the input by the gain, the past by the gain's change. Returns
    // that change (Q16) for the rest of the quantizer's memory; 0: none.
    private static int BeginSubframe(ArrayView<int> st, int c, ArrayView<int> w, int s, int a, int lag, bool voiced, bool rewhiten, int shpAt, int ltpAt, int delay)
    {
        int len = st[c + CSubfr], mem = st[c + CLtpMem], order = st[c + CLpcOrder], gain = w[WCtrl + KGains + s], x = c + CXBuf + mem + s * len;
        int inverse = INVERSE32_varQ(IMAX(gain, 1), 47), inverse26 = RSHIFT_ROUND(inverse, 5);
        for (int k = 0; k < len; k++) w[QX + k] = SMULWW(st[x + k], inverse26);
        if (rewhiten)
        {
            // the past by the new short filter
            int start = mem - lag - order - 2;
            AnalysisFilter(w, WNsq + NXq + start + s * len, w, QLtp + start, w, a, mem - start, order);
            if (s == 0) inverse = SMULWB(inverse, w[WCtrl + KLtpScale]) << 2;
            for (int k = mem - lag - 2; k < mem; k++) w[QLtp + k] = SMULWB(inverse, w[QLtp + k]);
        }
        int before = w[WNsq + NPrevGain], change = 0;
        if (gain != before)
        {
            change = DIV32_varQ(before, gain, 16);
            for (int k = shpAt - mem; k < shpAt; k++) w[WNsq + NShp + k] = SMULWW(change, w[WNsq + NShp + k]);
            if (voiced && !rewhiten)
                for (int k = ltpAt - lag - 2; k < ltpAt - delay; k++) w[QLtp + k] = SMULWW(change, w[QLtp + k]);
            w[WNsq + NPrevGain] = gain;
        }
        return change;
    }

    // The two levels around a residual (Q10) and what they cost: rate by lambda and distortion, Q20
    private static void Levels(int r, int offset, int lambda, out int q1, out int q2, out int cost1, out int cost2)
    {
        int d = r - offset, q = d >> 10;
        if (lambda > 2048)
        {
            // more towards 0 at low rates
            int dead = lambda / 2 - 512;
            q = d > dead ? (d - dead) >> 10 : d < -dead ? (d + dead) >> 10 : d < 0 ? -1 : 0;
        }
        q1 = (q << 10) + offset + (q > 0 ? -80 : q < 0 ? 80 : 0);                             // QUANT_LEVEL_ADJUST_Q10
        q2 = q == 0 ? offset + 944 : q == -1 ? offset : q1 + 1024;
        int d1 = r - q1, d2 = r - q2;
        cost1 = SMULBB(q < 0 ? -q1 : q1, lambda) + SMULBB(d1, d1);
        cost2 = SMULBB(q < -1 ? -q2 : q2, lambda) + SMULBB(d2, d2);
    }

    // xq and sLTP_shp_Q14 move on by a frame
    private static void EndFrame(ArrayView<int> st, int c, ArrayView<int> w)
    {
        int frame = st[c + CFrame], mem = st[c + CLtpMem];
        w[WNsq + NLagPrev] = w[WCtrl + KPitch + st[c + CNbSubfr] - 1];
        for (int k = 0; k < mem; k++)
        {
            w[WNsq + NXq + k] = w[WNsq + NXq + frame + k];
            w[WNsq + NShp + k] = w[WNsq + NShp + frame + k];
        }
    }

    // silk_NSQ_c
    private static void Quantize(ArrayView<int> st, int c, ArrayView<int> w, int ix, int pulses)
    {
        const int N = WNsq, K = WCtrl, Lpc = WNsq + NLpc, Shp = WNsq + NShp, Ar = WNsq + NAr;
        int len = st[c + CSubfr], mem = st[c + CLtpMem], order = st[c + CLpcOrder], shapeOrder = st[c + CShapeOrder], lambda = w[K + KLambda];
        bool voiced = st[ix + IxSignal] == Voiced;
        int offset = QuantizationOffset(st[ix + IxSignal], st[ix + IxOffset]), interpolated = st[ix + IxInterp] == 4 ? 0 : 1;
        int seed = st[ix + IxSeed], lag = w[N + NLagPrev], shpAt = mem, ltpAt = mem, diff = w[N + NDiff], lf = w[N + NLfAr];
        for (int s = 0; s < st[c + CNbSubfr]; s++)
        {
            int a = K + KPred + (s >> 1 | 1 - interpolated) * MaxLpc, b = K + KLtp + 5 * s, shape = K + KAr + MaxShapeOrder * s;
            int harmonic = w[K + KHarm + s], tilt = w[K + KTilt + s], lfShape = w[K + KLf + s], gain = w[K + KGains + s] >> 6;
            bool rewhiten = voiced && (s & (3 - (interpolated << 1))) == 0;
            if (voiced) lag = w[K + KPitch + s];
            if (rewhiten) ltpAt = mem;
            int change = BeginSubframe(st, c, w, s, a, lag, voiced, rewhiten, shpAt, ltpAt, 0);
            if (change != 0)
            {
                lf = SMULWW(change, lf);
                diff = SMULWW(change, diff);
                for (int k = 0; k < MaxLpc; k++) w[Lpc + k] = SMULWW(change, w[Lpc + k]);
                for (int k = 0; k < MaxShapeOrder; k++) w[Ar + k] = SMULWW(change, w[Ar + k]);
            }
            for (int k = 0; k < len; k++)
            {
                seed = RAND(seed);
                int lpc = order >> 1, ltp = 0;
                for (int j = 0; j < order; j++) lpc = SMLAWB(lpc, w[Lpc + 15 + k - j], w[a + j]);
                if (voiced)
                {
                    ltp = 2;
                    for (int j = 0; j < 5; j++) ltp = SMLAWB(ltp, w[QLtp + ltpAt - lag + 2 - j], w[b + j]);
                }
                // the noise so far: its spectrum, its low frequencies, and what is a pitch period behind
                int ar = shapeOrder >> 1, carry = diff;
                for (int j = 0; j < shapeOrder; j++)
                {
                    int t = w[Ar + j];
                    w[Ar + j] = carry;
                    ar = SMLAWB(ar, carry, w[shape + j]);
                    carry = t;
                }
                ar = SMLAWB(ar << 1, lf, tilt);
                int low = SMLAWT(SMULWB(w[Shp + shpAt - 1], lfShape), lf, lfShape), p = (lpc << 2) - ar - low;
                if (lag > 0)
                {
                    int h = SMULWB(ADD_SAT32(w[Shp + shpAt - lag + 1], w[Shp + shpAt - lag - 1]), harmonic >> 2);
                    h = SMLAWB(h, w[Shp + shpAt - lag], harmonic >> 1) << 1;
                    p = RSHIFT_ROUND(ltp - h + (p << 1), 3);
                }
                else p = RSHIFT_ROUND(p, 2);
                int r = w[QX + k] - p;
                if (seed < 0) r = -r;
                Levels(LIMIT(r, -(31 << 10), 30 << 10), offset, lambda, out int q1, out int q2, out int cost1, out int cost2);
                if (cost2 < cost1) q1 = q2;
                int pulse = RSHIFT_ROUND(q1, 10), exc = q1 << 4;
                st[pulses + s * len + k] = pulse;
                if (seed < 0) exc = -exc;
                exc += ltp << 1;
                int xq = exc + (lpc << 4);
                w[N + NXq + mem + s * len + k] = SAT16(RSHIFT_ROUND(SMULWW(xq, gain), 8));
                w[Lpc + 16 + k] = xq;
                diff = xq - (w[QX + k] << 4);
                lf = diff - (ar << 2);
                w[Shp + shpAt] = lf - (low << 2);
                w[QLtp + ltpAt] = exc << 1;
                shpAt++;
                ltpAt++;
                seed += pulse;
            }
            for (int k = 0; k < MaxLpc; k++) w[Lpc + k] = w[Lpc + len + k];
        }
        w[N + NDiff] = diff;
        w[N + NLfAr] = lf;
        EndFrame(st, c, w);
    }

    // silk_NSQ_del_dec_c: two to four ways of quantizing go on side by side, and a sample is decided when the best of them is 'delay' samples further
    private static void QuantizeDelayed(ArrayView<int> st, int c, ArrayView<int> w, int ix, int pulses)
    {
        const int N = WNsq, K = WCtrl, Shp = WNsq + NShp;
        const int PQ = 0, PRd = 1, PXq = 2, PLf = 3, PDiff = 4, PShape = 5, PExc = 6, PInts = 7;   // NSQ_sample_struct, two of them a state
        int len = st[c + CSubfr], mem = st[c + CLtpMem], order = st[c + CLpcOrder], shapeOrder = st[c + CShapeOrder], lambda = w[K + KLambda], warping = st[c + CWarping];
        int states = st[c + CStates], subframes = st[c + CNbSubfr];
        bool voiced = st[ix + IxSignal] == Voiced;
        int offset = QuantizationOffset(st[ix + IxSignal], st[ix + IxOffset]), interpolated = st[ix + IxInterp] == 4 ? 0 : 1;
        int lag = w[N + NLagPrev], shpAt = mem, ltpAt = mem, newest = 0, whole = 0;
        for (int m = 0; m < states; m++)
        {
            int d = QStates + m * DInts;
            for (int k = 0; k < DInts; k++) w[d + k] = 0;
            w[d + DSeed] = (m + st[ix + IxSeed]) & 3;
            w[d + DSeedInit] = w[d + DSeed];
            w[d + DLf] = w[N + NLfAr];
            w[d + DDiff] = w[N + NDiff];
            w[d + DShape] = w[Shp + mem - 1];
            for (int k = 0; k < MaxLpc; k++) w[d + DLpc + k] = w[N + NLpc + k];
            for (int k = 0; k < MaxShapeOrder; k++) w[d + DAr + k] = w[N + NAr + k];
        }
        // no further than the shortest lag, for the predictor takes decided samples only
        int delay = IMIN(Delay, len);
        if (voiced)
            for (int s = 0; s < subframes; s++) delay = IMIN(delay, w[K + KPitch + s] - 3);
        else if (lag > 0) delay = IMIN(delay, lag - 3);

        for (int s = 0; s <= subframes; s++)
        {
            bool end = s == subframes, rewhiten = !end && voiced && (s & (3 - (interpolated << 1))) == 0;
            if (end || rewhiten && s == 2)
            {
                // all samples so far are decided: at the end, and before the past goes through another filter
                int best = 0;
                for (int m = 1; m < states; m++)
                    if (w[QStates + m * DInts + DRd] < w[QStates + best * DInts + DRd]) best = m;
                if (!end)
                    for (int m = 0; m < states; m++)
                        if (m != best) w[QStates + m * DInts + DRd] += int.MaxValue >> 4;
                int d = QStates + best * DInts, last = newest + delay, g = end ? w[K + KGains + subframes - 1] >> 6 : w[K + KGains + 1];
                for (int k = s * len - delay; k < s * len; k++)
                {
                    last = last == 0 ? Delay - 1 : last > Delay ? last - 1 - Delay : last - 1;
                    st[pulses + k] = RSHIFT_ROUND(w[d + DQ + last], 10);
                    w[N + NXq + mem + k] = SAT16(RSHIFT_ROUND(SMULWW(w[d + DXq + last], g), end ? 8 : 14));
                    w[Shp + mem + k] = w[d + DShape + last];
                }
                whole = 0;
                if (end)
                {
                    st[ix + IxSeed] = w[d + DSeedInit];
                    for (int k = 0; k < MaxLpc; k++) w[N + NLpc + k] = w[d + DLpc + k];
                    for (int k = 0; k < MaxShapeOrder; k++) w[N + NAr + k] = w[d + DAr + k];
                    w[N + NLfAr] = w[d + DLf];
                    w[N + NDiff] = w[d + DDiff];
                }
            }
            if (!end)
            {
                int a = K + KPred + (s >> 1 | 1 - interpolated) * MaxLpc, b = K + KLtp + 5 * s, shape = K + KAr + MaxShapeOrder * s;
                int harmonic = w[K + KHarm + s], tilt = w[K + KTilt + s], lfShape = w[K + KLf + s], gain = w[K + KGains + s] >> 6;
                if (voiced) lag = w[K + KPitch + s];
                if (rewhiten) ltpAt = mem;
                int change = BeginSubframe(st, c, w, s, a, lag, voiced, rewhiten, shpAt, ltpAt, delay);
                if (change != 0)
                {
                    for (int m = 0; m < states; m++)
                    {
                        int d = QStates + m * DInts;
                        w[d + DLf] = SMULWW(change, w[d + DLf]);
                        w[d + DDiff] = SMULWW(change, w[d + DDiff]);
                        for (int k = 0; k < MaxLpc; k++) w[d + DLpc + k] = SMULWW(change, w[d + DLpc + k]);
                        for (int k = 0; k < MaxShapeOrder; k++) w[d + DAr + k] = SMULWW(change, w[d + DAr + k]);
                        for (int k = 0; k < Delay; k++)
                        {
                            w[d + DPred + k] = SMULWW(change, w[d + DPred + k]);
                            w[d + DShape + k] = SMULWW(change, w[d + DShape + k]);
                        }
                    }
                }
                for (int k = 0; k < len; k++)
                {
                    int ltp = 0, behind = 0, x = w[QX + k];
                    if (voiced)
                    {
                        ltp = 2;
                        for (int j = 0; j < 5; j++) ltp = SMLAWB(ltp, w[QLtp + ltpAt - lag + 2 - j], w[b + j]);
                        ltp <<= 1;
                    }
                    if (lag > 0)
                    {
                        behind = SMULWB(ADD_SAT32(w[Shp + shpAt - lag + 1], w[Shp + shpAt - lag - 1]), harmonic >> 2);
                        behind = ltp - (SMLAWB(behind, w[Shp + shpAt - lag], harmonic >> 1) << 2);
                    }
                    for (int m = 0; m < states; m++)
                    {
                        int d = QStates + m * DInts, seed = RAND(w[d + DSeed]), lpc = order >> 1;
                        w[d + DSeed] = seed;
                        for (int j = 0; j < order; j++) lpc = SMLAWB(lpc, w[d + DLpc + 15 + k - j], w[a + j]);
                        lpc <<= 4;
                        // the noise's spectrum by a filter of allpasses
                        int lf = w[d + DLf], ar = shapeOrder >> 1, now = w[d + DAr], v = SMLAWB(w[d + DDiff], now, warping);
                        for (int j = 0; j < shapeOrder; j++)
                        {
                            int next = j + 1 < shapeOrder ? w[d + DAr + j + 1] : 0, t = SMLAWB(now, next - v, warping);
                            w[d + DAr + j] = v;
                            ar = SMLAWB(ar, v, w[shape + j]);
                            now = next;
                            v = t;
                        }
                        ar = SMLAWB(ar << 1, lf, tilt) << 2;
                        int low = SMLAWT(SMULWB(w[d + DShape + newest], lfShape), lf, lfShape) << 2;
                        int r = x - RSHIFT_ROUND(SUB_SAT32(behind + lpc, ADD_SAT32(ar, low)), 4);
                        if (seed < 0) r = -r;
                        Levels(LIMIT(r, -(31 << 10), 30 << 10), offset, lambda, out int q1, out int q2, out int cost1, out int cost2);
                        cost1 >>= 10;
                        cost2 >>= 10;
                        for (int more = 0; more < 2; more++)
                        {
                            // the better one first
                            bool one = cost1 < cost2 == (more == 0);
                            int p = QSample + (2 * m + more) * PInts, q = one ? q1 : q2, exc = q << 4;
                            if (seed < 0) exc = -exc;
                            exc += ltp;
                            int xq = exc + lpc, diff = xq - (x << 4);
                            w[p + PQ] = q;
                            w[p + PRd] = w[d + DRd] + (one ? cost1 : cost2);
                            w[p + PXq] = xq;
                            w[p + PDiff] = diff;
                            w[p + PLf] = diff - ar;
                            w[p + PShape] = SUB_SAT32(diff - ar, low);
                            w[p + PExc] = exc;
                        }
                    }
                    newest = newest == 0 ? Delay - 1 : newest - 1;
                    int last = newest + delay;
                    if (last >= Delay) last -= Delay;
                    int best = 0;
                    for (int m = 1; m < states; m++)
                        if (w[QSample + 2 * m * PInts + PRd] < w[QSample + 2 * best * PInts + PRd]) best = m;
                    // a way that has decided the oldest sample in another way than the best one is out
                    int state = w[QStates + best * DInts + DRand + last];
                    for (int m = 0; m < states; m++)
                    {
                        if (w[QStates + m * DInts + DRand + last] != state)
                        {
                            w[QSample + 2 * m * PInts + PRd] += int.MaxValue >> 4;
                            w[QSample + (2 * m + 1) * PInts + PRd] += int.MaxValue >> 4;
                        }
                    }
                    // the best second choice takes the worst first one's place
                    int worst = 0, second = 0;
                    for (int m = 1; m < states; m++)
                    {
                        if (w[QSample + 2 * m * PInts + PRd] > w[QSample + 2 * worst * PInts + PRd]) worst = m;
                        if (w[QSample + (2 * m + 1) * PInts + PRd] < w[QSample + (2 * second + 1) * PInts + PRd]) second = m;
                    }
                    if (w[QSample + (2 * second + 1) * PInts + PRd] < w[QSample + 2 * worst * PInts + PRd])
                    {
                        int from = QStates + second * DInts, to = QStates + worst * DInts;
                        if (from != to)
                        {
                            for (int j = k; j < k + MaxLpc; j++) w[to + DLpc + j] = w[from + DLpc + j];
                            for (int j = DRand; j < DInts; j++) w[to + j] = w[from + j];
                        }
                        for (int j = 0; j < PInts; j++) w[QSample + 2 * worst * PInts + j] = w[QSample + (2 * second + 1) * PInts + j];
                    }
                    if (whole > 0 || k >= delay)
                    {
                        int d = QStates + best * DInts, at = s * len + k - delay;
                        st[pulses + at] = RSHIFT_ROUND(w[d + DQ + last], 10);
                        w[N + NXq + mem + at] = SAT16(RSHIFT_ROUND(SMULWW(w[d + DXq + last], w[QGain + last]), 8));
                        w[Shp + shpAt - delay] = w[d + DShape + last];
                        w[QLtp + ltpAt - delay] = w[d + DPred + last];
                    }
                    shpAt++;
                    ltpAt++;
                    for (int m = 0; m < states; m++)
                    {
                        int d = QStates + m * DInts, p = QSample + 2 * m * PInts;
                        w[d + DLf] = w[p + PLf];
                        w[d + DDiff] = w[p + PDiff];
                        w[d + DLpc + 16 + k] = w[p + PXq];
                        w[d + DXq + newest] = w[p + PXq];
                        w[d + DQ + newest] = w[p + PQ];
                        w[d + DPred + newest] = w[p + PExc] << 1;
                        w[d + DShape + newest] = w[p + PShape];
                        w[d + DSeed] += RSHIFT_ROUND(w[p + PQ], 10);
                        w[d + DRand + newest] = w[d + DSeed];
                        w[d + DRd] = w[p + PRd];
                    }
                    w[QGain + newest] = gain;
                }
                for (int m = 0; m < states; m++)
                    for (int k = 0; k < MaxLpc; k++) w[QStates + m * DInts + DLpc + k] = w[QStates + m * DInts + DLpc + len + k];
                whole++;
            }
        }
        EndFrame(st, c, w);
    }
}

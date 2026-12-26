// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The first stages of a SILK frame: its samples at SILK's own rate, the redundant copies of the last packet's frames, the bits this frame may take, left and right
// to middle and side, and how much of it is speech (libopus silk/enc_API.c, resampler.c, HP_variable_cutoff.c, stereo_*.c, VAD.c, ana_filt_bank_1.c).
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using SpawnDev.Codecs.Audio.Opus.Celt;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;
using T = SpawnDev.Codecs.Audio.Opus.Silk.SilkEncoderTab;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

internal static partial class SilkEncoderGpu
{
    // ---- the samples ----

    /// <summary>The samples of frame <paramref name="block"/> at SILK's rate, into each channel's input buffer.</summary>
    public static void InputKernel(Index1D i, ArrayView<int> ctl, ArrayView<short> pcm, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int block)
    {
        int c0 = Channel(0), c1 = Channel(1);
        int channelsApi = ctl[(int)Ctl.ChannelsApi], channels = ctl[(int)Ctl.ChannelsInternal], frame = st[c0 + CFrame];
        int samples = frame * (ctl[(int)Ctl.ApiRate] / 1000) / st[c0 + CFs];
        int at = ctl[(int)Ctl.PcmAt] + block * samples * channelsApi, x = WScr + 64, y = x + 1024;
        // stereo to mono: for the first frame the side's resampler still runs along, and the frame is the middle of both
        bool fade = channelsApi == 2 && channels == 1 && st[EPrevChannelsInternal] == 2 && block == 0;
        if (channels == 2 && st[EPrevChannelsInternal] == 1 && block == 0)
            for (int k = 0; k < RsInts; k++) st[c1 + CResampler + k] = st[c0 + CResampler + k];
        int runs = channels == 2 || fade ? 2 : 1;
        for (int n = 0; n < runs; n++)
        {
            int c = Channel(n);
            for (int k = 0; k < samples; k++)
                w[x + k] = channelsApi == 1 ? pcm[at + k] : channels == 2 ? pcm[at + 2 * k + n] : RSHIFT_ROUND(pcm[at + 2 * k] + pcm[at + 2 * k + 1], 1);
            Resample(st, c + CResampler, tab, w, x, y, samples, y + 512);
            for (int k = 0; k < frame; k++) st[c + CInput + 2 + k] = w[y + k];
        }
        if (fade)
            for (int k = 0; k < frame; k++) st[c0 + CInput + 2 + k] = (st[c0 + CInput + 2 + k] + st[c1 + CInput + 2 + k]) >> 1;
    }

    // ---- the last packet's frames once more ----

    /// <summary>
    /// The redundant copies (LBRR) of the last packet's frames at the start of this one, before its first frame. It is only needed if the last packet was coded with them:
    /// without it <see cref="DecideKernel"/> writes that there are none.
    /// </summary>
    public static void RedundancyKernel(Index1D i, ArrayView<int> ctl, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, ArrayView<byte> output)
    {
        int c0 = Channel(0), c1 = Channel(1), channels = ctl[(int)Ctl.ChannelsInternal], frames = st[c0 + CFramesPerPacket];
        int outAt = ctl[(int)Ctl.OutAt];
        uint storage = (uint)ctl[(int)Ctl.Storage];
        var enc = LoadEnc(w, WEnc);
        // room for the flags of voice activity and redundancy, which are known at the end
        OpusRangeEncoderGpu.EncodeBin(ref enc, output, outAt, storage, 0, 256u >> (frames + 1) * channels, 8);
        int before = OpusRangeEncoderGpu.Tell(ref enc);
        int count = 0;
        for (int n = 0; n < channels; n++)
        {
            int c = Channel(n), symbol = 0;
            for (int k = 0; k < frames; k++) symbol |= st[c + CLbrrFlags + k] << k;
            st[c + CLbrrFlag] = symbol != 0 ? 1 : 0;
            if (symbol != 0 && frames > 1)
                Put(w, ref count, tab, T.LbrrFlags + (frames == 3 ? 3 : 0), symbol - 1);
        }
        for (int k = 0; k < frames; k++)
        {
            for (int n = 0; n < channels; n++)
            {
                int c = Channel(n);
                if (st[c + CLbrrFlags + k] != 0)
                {
                    if (channels == 2 && n == 0) ListStereo(st, w, tab, k, st[c1 + CLbrrFlags + k] == 0, ref count);
                    int cond = k > 0 && st[c + CLbrrFlags + k - 1] != 0 ? CodeConditionally : CodeIndependently;
                    int ix = c + CIndicesLbrr + k * IxInts;
                    ListIndices(st, c, ix, w, tab, cond, true, ref count);
                    ListPulses(st, c, ix, c + CPulsesLbrr + k * MaxFrame, w, tab, ref count);
                    WriteSymbols(ref enc, output, outAt, storage, w, count);
                    count = 0;
                }
            }
        }
        for (int n = 0; n < channels; n++)
            for (int k = 0; k < 3; k++) st[Channel(n) + CLbrrFlags + k] = 0;
        w[WVars + VLbrrBits] = OpusRangeEncoderGpu.Tell(ref enc) - before;
        w[WVars + VLbrrDone] = 1;
        SaveEnc(w, WEnc, ref enc);
    }

    // ---- what the frame gets ----

    /// <summary>For frame <paramref name="block"/>: the high pass filter's frequency for the Opus layer, the bits, middle and side, and the voice activity of each channel.</summary>
    public static void DecideKernel(Index1D i, ArrayView<int> ctl, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, ArrayView<byte> output, int block)
    {
        int c0 = Channel(0), c1 = Channel(1), channels = ctl[(int)Ctl.ChannelsInternal], prefill = ctl[(int)Ctl.Prefill], outAt = ctl[(int)Ctl.OutAt];
        int frames = st[c0 + CFramesPerPacket], bitRate = ctl[(int)Ctl.BitRate], payload = prefill != 0 ? 10 : ctl[(int)Ctl.PayloadMs];
        uint storage = (uint)ctl[(int)Ctl.Storage];
        var enc = LoadEnc(w, WEnc);
        if (block == 0 && prefill == 0 && w[WVars + VLbrrDone] == 0)
        {
            OpusRangeEncoderGpu.EncodeBin(ref enc, output, outAt, storage, 0, 256u >> (frames + 1) * channels, 8);
            for (int n = 0; n < channels; n++) st[Channel(n) + CLbrrFlag] = 0;
        }

        VariableHighPass(st, c0);

        int bits = bitRate * payload / 1000;
        if (prefill == 0)
        {
            // the frames after a packet's first one take the redundancy for nothing: that is what the reference does
            int used = block == 0 ? w[WVars + VLbrrBits] : 0;
            st[EBitsUsedLbrr] = used < 10 ? 0 : st[EBitsUsedLbrr] < 10 ? used : (st[EBitsUsedLbrr] + used) / 2;
            bits -= st[EBitsUsedLbrr];
        }
        bits /= frames;
        int target = SMULBB(bits, payload == 10 ? 100 : 50);
        target -= st[EBitsExceeded] * 1000 / 500;                                             // BITRESERVOIR_DECAY_TIME_MS
        if (prefill == 0 && block > 0)
            target -= (OpusRangeEncoderGpu.Tell(ref enc) - st[EBitsUsedLbrr] - bits * block) * 1000 / 500;
        target = LIMIT(target, bitRate, 5000);
        w[WVars + VTargetRate] = target;

        int frame = st[c0 + CFrame];
        bool side = false;
        if (channels == 2)
        {
            LeftRightToMidSide(st, w, tab, block, target, st[c0 + CSpeechActivity], ctl[(int)Ctl.ToMono] != 0);
            side = st[EMidOnly + block] == 0;
            if (side && st[EPrevOnlyMiddle] == 1) ResetPrediction(st, c1);
            if (!side) st[c1 + CVadFlags + block] = 0;
        }
        else
        {
            for (int k = 0; k < 2; k++)
            {
                st[c0 + CInput + k] = st[EMidTail + k];
                st[EMidTail + k] = st[c0 + CInput + frame + k];
            }
        }
        for (int n = side ? 1 : 0; n >= 0; n--) VoiceActivity(st, Channel(n), w, ctl[(int)Ctl.Activity], block);
        if (channels == 2 && prefill == 0)
        {
            int count = 0;
            ListStereo(st, w, tab, block, st[c1 + CVadFlags + block] == 0, ref count);
            WriteSymbols(ref enc, output, outAt, storage, w, count);
        }
        SaveEnc(w, WEnc, ref enc);
    }

    // silk_HP_variable_cutoff: the Opus layer's high pass filter goes up to the pitch of a voice
    private static void VariableHighPass(ArrayView<int> st, int c)
    {
        if (st[c + CPrevSignal] == Voiced)
        {
            int hzQ16 = (st[c + CFs] * 1000 << 16) / st[c + CPrevLag];
            int logQ7 = LIN2LOG(hzQ16) - (16 << 7), quality = st[c + CQuality];
            logQ7 = SMLAWB(logQ7, SMULWB(-quality << 2, quality), logQ7 - (LIN2LOG(60 << 16) - (16 << 7)));
            int delta = logQ7 - (st[c + CHpSmooth] >> 8);
            if (delta < 0) delta *= 3;
            delta = LIMIT(delta, -51, 51);                                                    // VARIABLE_HP_MAX_DELTA_FREQ
            int smooth = SMLAWB(st[c + CHpSmooth], SMULBB(st[c + CSpeechActivity], delta), 6554);   // VARIABLE_HP_SMTH_COEF1
            st[c + CHpSmooth] = LIMIT(smooth, LIN2LOG(60) << 8, LIN2LOG(100) << 8);
        }
    }

    // ---- stereo ----

    // silk_stereo_LR_to_MS: the side is what the middle does not predict. x1 and x2 of the reference are the input buffers from their third sample on.
    private static void LeftRightToMidSide(ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int block, int total, int speech, bool toMono)
    {
        int c0 = Channel(0), fs = st[c0 + CFs], frame = st[c0 + CFrame];
        int mid = c0 + CInput, x2 = Channel(1) + CInput, side = WScr, low = WScr + 384;       // low: LP_mid, LP_side, HP_mid, HP_side
        for (int k = 0; k < frame + 2; k++)
        {
            int l = st[mid + k], r = st[x2 + k];
            st[mid + k] = RSHIFT_ROUND(l + r, 1);
            w[side + k] = SAT16(RSHIFT_ROUND(l - r, 1));
        }
        for (int k = 0; k < 2; k++)
        {
            st[mid + k] = st[EMidTail + k];
            w[side + k] = st[ESideTail + k];
            st[EMidTail + k] = st[mid + frame + k];
            st[ESideTail + k] = w[side + frame + k];
        }
        for (int k = 0; k < frame; k++)
        {
            int m = RSHIFT_ROUND(st[mid + k] + st[mid + k + 2] + (st[mid + k + 1] << 1), 2), s = RSHIFT_ROUND(w[side + k] + w[side + k + 2] + (w[side + k + 1] << 1), 2);
            w[low + k] = m;
            w[low + MaxFrame + k] = s;
            w[low + 2 * MaxFrame + k] = (short)(st[mid + k + 1] - m);
            w[low + 3 * MaxFrame + k] = (short)(w[side + k + 1] - s);
        }
        bool ms10 = frame == 10 * fs;
        int smooth = SMULWB(SMULBB(speech, speech), ms10 ? 328 : 655);                        // STEREO_RATIO_SMOOTH_COEF, half of it
        int pred0 = 0, pred1 = 0, ratio0 = 0, ratio1 = 0;
        for (int band = 0; band < 2; band++)
        {
            int p = FindPredictor(w, low + 2 * band * MaxFrame, low + (2 * band + 1) * MaxFrame, st, EMidSideAmp + 2 * band, frame, smooth, out int ratio);
            if (band == 0) { pred0 = p; ratio0 = ratio; }
            else { pred1 = p; ratio1 = ratio; }
        }
        int frac = IMIN(SMLABB(ratio1, ratio0, 3), 1 << 16);

        // the bits of the two, and how wide the sound can be with them
        total = IMAX(total - (ms10 ? 1200 : 600), 1);
        int minMid = SMLABB(2000, fs, 600), frac3 = 3 * frac, width = 1 << 14;
        int rate0 = DIV32_varQ(total, (13 << 16) + frac3, 19), rate1;
        if (rate0 < minMid)
        {
            rate0 = minMid;
            rate1 = total - rate0;
            width = LIMIT(DIV32_varQ((rate1 << 1) - minMid, SMULWB((1 << 16) + frac3, minMid), 16), 0, 1 << 14);
        }
        else rate1 = total - rate0;
        int smoothWidth = (short)SMLAWB(st[ESmoothWidth], width - st[ESmoothWidth], smooth), previous = st[EWidthPrev];
        st[ESmoothWidth] = smoothWidth;

        // form: 0 as wide as it is, 1 narrower, 2 the middle only from here on, 3 the middle and an empty side, 4 the Opus layer wants mono
        int form;
        if (toMono) form = 4;
        else if (previous == 0 && (8 * total < 13 * minMid || SMULWB(frac, smoothWidth) < 819)) form = 2;   // 0.05
        else if (previous != 0 && (8 * total < 11 * minMid || SMULWB(frac, smoothWidth) < 328)) form = 3;   // 0.02
        else form = smoothWidth > 15565 ? 0 : 1;                                              // 0.95
        if (form == 4) { pred0 = 0; pred1 = 0; }
        else if (form != 0)
        {
            pred0 = SMULBB(smoothWidth, pred0) >> 14;
            pred1 = SMULBB(smoothWidth, pred1) >> 14;
        }
        for (int n = 0; n < 2; n++)
        {
            int q = QuantizePredictor(st, tab, EPredIx + 6 * block + 3 * n, n == 0 ? pred0 : pred1);
            if (n == 0) pred0 = q;
            else pred1 = q;
        }
        pred0 -= pred1;
        width = form == 0 ? 1 << 14 : form == 1 ? smoothWidth : 0;
        if (form == 2 || form == 3) { pred0 = 0; pred1 = 0; }
        bool midOnly = form == 2;
        if (midOnly)
        {
            rate0 = total;
            rate1 = 0;
            // the side fades out first
            st[ESilentSide] += frame - 8 * fs;                                                // STEREO_INTERP_LEN_MS
            if (st[ESilentSide] < 5 * fs) midOnly = false;                                    // LA_SHAPE_MS
            else st[ESilentSide] = 10000;                                                     // limit to avoid wrapping around
        }
        else st[ESilentSide] = 0;
        if (!midOnly && rate1 < 1)
        {
            rate1 = 1;
            rate0 = IMAX(1, total - rate1);
        }
        st[EMidOnly + block] = midOnly ? 1 : 0;
        w[WVars + VRates] = rate0;
        w[WVars + VRates + 1] = rate1;

        // the side less its prediction, from the last frame's predictors to these within 8 ms
        int from0 = st[EPredPrev], from1 = st[EPredPrev + 1], steps = 8 * fs, denom = (1 << 16) / steps;
        int delta0 = -RSHIFT_ROUND(SMULBB(pred0 - from0, denom), 16), delta1 = -RSHIFT_ROUND(SMULBB(pred1 - from1, denom), 16);
        int deltaW = SMULWB(width - previous, denom) << 10;
        int p0 = -from0, p1 = -from1, wide = previous << 10;
        for (int k = 0; k < frame; k++)
        {
            if (k < steps)
            {
                p0 += delta0;
                p1 += delta1;
                wide += deltaW;
            }
            else
            {
                p0 = -pred0;
                p1 = -pred1;
                wide = width << 10;
            }
            int sum = (st[mid + k] + st[mid + k + 2] + (st[mid + k + 1] << 1)) << 9;
            sum = SMLAWB(SMULWB(wide, w[side + k + 1]), sum, p0);
            sum = SMLAWB(sum, st[mid + k + 1] << 11, p1);
            st[x2 + k + 1] = SAT16(RSHIFT_ROUND(sum, 8));
        }
        st[EPredPrev] = (short)pred0;
        st[EPredPrev + 1] = (short)pred1;
        st[EWidthPrev] = (short)width;
    }

    // silk_stereo_find_predictor: how much of x is in y (Q13), and how loud what is left of y is beside x (Q14, smoothed)
    private static int FindPredictor(ArrayView<int> w, int x, int y, ArrayView<int> st, int amp, int len, int smooth, out int ratio)
    {
        SumSqrShift(w, x, len, out int nrgX, out int scale1);
        SumSqrShift(w, y, len, out int nrgY, out int scale2);
        int scale = IMAX(scale1, scale2);
        scale += scale & 1;
        nrgY >>= scale - scale2;
        nrgX = IMAX(nrgX >> (scale - scale1), 1);
        int corr = 0;
        for (int k = 0; k < len; k++) corr += (w[x + k] * w[y + k]) >> scale;
        int pred = LIMIT(DIV32_varQ(corr, nrgX, 13), -(1 << 14), 1 << 14);
        int pred2 = SMULWB(pred, pred);
        smooth = IMAX(smooth, IABS(pred2));
        scale >>= 1;
        st[amp] = SMLAWB(st[amp], (SQRT_APPROX(nrgX) << scale) - st[amp], smooth);
        nrgY -= SMULWB(corr, pred) << 4;
        nrgY += SMULWB(nrgX, pred2) << 6;
        st[amp + 1] = SMLAWB(st[amp + 1], (SQRT_APPROX(nrgY) << scale) - st[amp + 1], smooth);
        ratio = LIMIT(DIV32_varQ(st[amp + 1], IMAX(st[amp], 1), 14), 0, 32767);
        return pred;
    }

    // silk_sum_sqr_shift: the energy, and by how much it had to be shifted to leave two bits free
    private static void SumSqrShift(ArrayView<int> v, int x, int len, out int energy, out int shift)
    {
        int shft = 31 - CLZ32(len);
        uint nrg = (uint)len;
        for (int pass = 0; pass < 2; pass++)
        {
            for (int k = 0; k < len; k += 2)
            {
                int a = v[x + k], b = k + 1 < len ? v[x + k + 1] : 0;
                nrg += (uint)(a * a + b * b) >> shft;
            }
            if (pass == 0)
            {
                shft = IMAX(0, shft + 3 - CLZ32((int)nrg));
                nrg = 0;
            }
        }
        // the second pass's own shift is the result
        energy = (int)nrg;
        shift = shft;
    }

    // silk_stereo_quant_pred for one predictor: the levels go up, so the first that is worse than the one before it ends the search
    private static int QuantizePredictor(ArrayView<int> st, ArrayView<int> tab, int ix, int pred)
    {
        int best = int.MaxValue, quantized = 0, at = 0, sub = 0;
        bool done = false;
        for (int k = 0; k < 15 * 5 && !done; k++)
        {
            int level = k / 5, j = k - 5 * level, low = tab[T.StereoPred + level];
            int step = SMULWB(tab[T.StereoPred + level + 1] - low, 6554);                     // 0.5 / STEREO_QUANT_SUB_STEPS
            int value = SMLABB(low, step, 2 * j + 1), error = IABS(pred - value);
            if (error < best)
            {
                best = error;
                quantized = value;
                at = level;
                sub = j;
            }
            else done = true;
        }
        st[ix + 2] = at / 3;
        st[ix] = at - 3 * (at / 3);
        st[ix + 1] = sub;
        return quantized;
    }

    // ---- voice activity ----

    // silk_encode_do_VAD_FIX
    private static void VoiceActivity(ArrayView<int> st, int c, ArrayView<int> w, int activity, int block)
    {
        const int threshold = 13;                                                             // SPEECH_ACTIVITY_DTX_THRES
        SpeechActivity(st, c, w);
        if (activity == 0 && st[c + CSpeechActivity] >= threshold) st[c + CSpeechActivity] = threshold - 1;
        bool speech = st[c + CSpeechActivity] >= threshold;
        if (speech)
        {
            st[c + CNoSpeech] = 0;
            st[c + CInDtx] = 0;
        }
        else
        {
            int count = st[c + CNoSpeech] + 1;
            if (count <= 10) st[c + CInDtx] = 0;                                              // NB_SPEECH_FRAMES_BEFORE_DTX
            else if (count > 30)                                                              // MAX_CONSECUTIVE_DTX more
            {
                count = 10;
                st[c + CInDtx] = 0;
            }
            st[c + CNoSpeech] = count;
        }
        st[c + CIndices + IxSignal] = speech ? Unvoiced : NoActivity;
        st[c + CVadFlags + block] = speech ? 1 : 0;
    }

    // silk_VAD_GetSA_Q8_c: the energies of four bands over a noise floor that follows them slowly
    private static void SpeechActivity(ArrayView<int> st, int c, ArrayView<int> w)
    {
        int va = c + CVad, frame = st[c + CFrame], input = c + CInput + 1, x = WScr;
        int len1 = frame >> 1, len2 = frame >> 2, len3 = frame >> 3;
        // where the bands are: 0 to 1, 1 to 2, 2 to 4 and 4 to 8 kHz
        int at1 = len3 + len2, at2 = at1 + len3, at3 = at2 + len2;
        for (int k = 0; k < frame; k++) w[x + 1024 + k] = st[input + k];
        for (int split = 0; split < 3; split++)
            SplitBands(st, va + VaAna + 2 * split, w, split == 0 ? x + 1024 : x, x, x + (split == 0 ? at3 : split == 1 ? at2 : at1), frame >> split);

        // the lowest band's differences
        w[x + len3 - 1] >>= 1;
        int last = w[x + len3 - 1];
        for (int k = len3 - 1; k > 0; k--)
        {
            w[x + k - 1] >>= 1;
            w[x + k] = (short)(w[x + k] - w[x + k - 1]);
        }
        w[x] = (short)(w[x] - st[va + VaHp]);
        st[va + VaHp] = last;

        int nrg = x + 2048, ratio = nrg + 4;                                                  // Xnrg, NrgToNoiseRatio_Q8
        for (int b = 0; b < 4; b++)
        {
            int sub = (frame >> IMIN(4 - b, 3)) >> 2, at = x + (b == 0 ? 0 : b == 1 ? at1 : b == 2 ? at2 : at3);
            int sum = 0, total = st[va + VaXnrg + b];
            for (int s = 0; s < 4; s++)
            {
                sum = 0;
                for (int k = 0; k < sub; k++)
                {
                    int v = w[at + s * sub + k] >> 3;
                    sum += v * v;
                }
                total = ADD_POS_SAT32(total, s < 3 ? sum : sum >> 1);
            }
            w[nrg + b] = total;
            st[va + VaXnrg + b] = sum;
        }
        NoiseLevels(st, va, w, nrg);

        int squares = 0, tilt = 0;
        for (int b = 0; b < 4; b++)
        {
            int level = st[va + VaNl + b], xnrg = w[nrg + b], speech = xnrg - level, r = 256;
            if (speech > 0)
            {
                r = xnrg < 0x800000 ? (xnrg << 8) / (level + 1) : xnrg / ((level >> 8) + 1);
                int snr = LIN2LOG(r) - 8 * 128;
                squares = SMLABB(squares, snr, snr);
                if (speech < 1 << 20) snr = SMULWB(SQRT_APPROX(speech) << 6, snr);
                tilt = SMLAWB(tilt, b == 0 ? 30000 : b == 1 ? 6000 : -12000, snr);            // tiltWeights
            }
            w[ratio + b] = r;
        }
        squares /= 4;
        int snrDb = (short)(3 * SQRT_APPROX(squares));
        int activity = SilkSigmoidGpu.SigmQ15(SMULWB(45000, snrDb) - 128);                    // VAD_SNR_FACTOR_Q16, VAD_NEGATIVE_OFFSET_Q5
        st[c + CTilt] = (SilkSigmoidGpu.SigmQ15(tilt) - 16384) << 1;
        int loud = 0;
        for (int b = 0; b < 4; b++) loud += (b + 1) * ((w[nrg + b] - st[va + VaNl + b]) >> 4);
        if (frame == 20 * st[c + CFs]) loud >>= 1;
        if (loud <= 0) activity >>= 1;
        else if (loud < 16384) activity = SMULWB(32768 + SQRT_APPROX(loud << 16), activity);
        st[c + CSpeechActivity] = IMIN(activity >> 7, 255);

        int smooth = SMULWB(4096, SMULWB(activity, activity));                                // VAD_SNR_SMOOTH_COEF_Q18
        if (frame == 10 * st[c + CFs]) smooth >>= 1;
        for (int b = 0; b < 4; b++)
        {
            int r = st[va + VaRatio + b];
            r = SMLAWB(r, w[ratio + b] - r, smooth);
            st[va + VaRatio + b] = r;
            int snr = 3 * (LIN2LOG(r) - 8 * 128);
            st[c + CQuality + b] = SilkSigmoidGpu.SigmQ15((snr - 16 * 128) >> 4);
        }
    }

    // silk_VAD_GetNoiseLevels
    private static void NoiseLevels(ArrayView<int> st, int va, ArrayView<int> w, int nrg)
    {
        int minCoef = 0;
        if (st[va + VaCounter] < 1000)
        {
            minCoef = 32767 / ((st[va + VaCounter] >> 4) + 1);
            st[va + VaCounter]++;
        }
        for (int b = 0; b < 4; b++)
        {
            int level = st[va + VaNl + b], energy = ADD_POS_SAT32(w[nrg + b], st[va + VaBias + b]), inverse = int.MaxValue / energy, coef;
            if (energy > level << 3) coef = 1024 >> 3;                                        // VAD_NOISE_LEVEL_SMOOTH_COEF_Q16
            else if (energy < level) coef = 1024;
            else coef = SMULWB(SMULWW(inverse, level), 1024 << 1);
            coef = IMAX(coef, minCoef);
            st[va + VaInvNl + b] = SMLAWB(st[va + VaInvNl + b], inverse - st[va + VaInvNl + b], coef);
            st[va + VaNl + b] = IMIN(int.MaxValue / st[va + VaInvNl + b], 0x00FFFFFF);
        }
    }

    // silk_ana_filt_bank_1: n samples to a lower and an upper band of half as many each; the lower one may take the input's place
    private static void SplitBands(ArrayView<int> st, int s, ArrayView<int> w, int x, int low, int high, int n)
    {
        int s0 = st[s], s1 = st[s + 1], half = n >> 1;
        for (int k = 0; k < half; k++)
        {
            int v = w[x + 2 * k] << 10, y = v - s0, d = SMLAWB(y, y, -24290), a = s0 + d;
            s0 = v + d;
            v = w[x + 2 * k + 1] << 10;
            y = v - s1;
            d = SMULWB(y, 5394 << 1);
            int b = s1 + d;
            s1 = v + d;
            w[low + k] = SAT16(RSHIFT_ROUND(b + a, 11));
            w[high + k] = SAT16(RSHIFT_ROUND(b - a, 11));
        }
        st[s] = s0;
        st[s + 1] = s1;
    }
}

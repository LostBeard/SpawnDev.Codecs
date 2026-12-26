// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// What a SILK frame writes (libopus silk/encode_indices.c, encode_pulses.c, shell_coder.c, code_signs.c, stereo_encode_pred.c). The symbols go into a list in the work view first,
// each as the two values of its inverse CDF, and one loop codes the list: a kernel then has the range coder once and not at thirty places, which is what a WebGPU pipeline's build
// time goes by.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using SpawnDev.Codecs.Audio.Opus.Celt;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;
using T = SpawnDev.Codecs.Audio.Opus.Silk.SilkEncoderTab;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

internal static partial class SilkEncoderGpu
{
    // scratch after the quantizers' own: a codebook vector's tables, the pulses' amounts, their sums from the start of a block, each block's sum and halvings, then the list. The longest
    // frame has 20 blocks of 16 pulses with up to 7 halvings: some 3000 symbols.
    private const int YRates = QTree, YPred = YRates + MaxLpc, YAmount = YPred + MaxLpc, YUpTo = YAmount + MaxFrame, YSum = YUpTo + 17, YHalved = YSum + 20, YList = YHalved + 20;

    // symbol s of the inverse CDF at 'at'; 256 stands for the first symbol's upper end
    private static void Put(ArrayView<int> w, ref int count, ArrayView<int> tab, int at, int s)
    {
        w[YList + count] = (s > 0 ? tab[at + s - 1] : 256) << 8 | tab[at + s];
        count++;
    }

    private static void WriteSymbols(ref OpusRangeEncoderGpuState enc, ArrayView<byte> output, int outAt, uint storage, ArrayView<int> w, int count)
    {
        for (int k = 0; k < count; k++)
        {
            int symbol = w[YList + k];
            OpusRangeEncoderGpu.EncodeIcdfValues(ref enc, output, outAt, storage, (uint)(symbol >> 8), (uint)(symbol & 255));
        }
    }

    // silk_stereo_encode_pred, and silk_stereo_encode_mid_only where the side has no other sign of being there
    private static void ListStereo(ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int block, bool midOnly, ref int count)
    {
        int ix = EPredIx + 6 * block;
        Put(w, ref count, tab, T.StereoJoint, 5 * st[ix + 2] + st[ix + 5]);
        for (int k = 0; k < 4; k++) Put(w, ref count, tab, (k & 1) == 0 ? T.Uniform3 : T.Uniform5, st[ix + (k < 2 ? k : k + 1)]);
        if (midOnly) Put(w, ref count, tab, T.StereoMidOnly, st[EMidOnly + block]);
    }

    // silk_encode_indices for the indices at ix, the frame's own or a redundant copy's
    private static void ListIndices(ArrayView<int> st, int c, int ix, ArrayView<int> w, ArrayView<int> tab, int cond, bool redundant, ref int count)
    {
        int signal = st[ix + IxSignal], type = 2 * signal + st[ix + IxOffset], subframes = st[c + CNbSubfr], fs = st[c + CFs], order = st[c + CLpcOrder];
        bool active = redundant || type >= 2;
        Put(w, ref count, tab, active ? T.TypeOffsetVad : T.TypeOffsetNoVad, active ? type - 2 : type);

        // gains
        int first = st[ix + IxGains];
        if (cond == CodeConditionally) Put(w, ref count, tab, T.DeltaGain, first);
        else
        {
            Put(w, ref count, tab, T.Gain + 8 * signal, first >> 3);
            Put(w, ref count, tab, T.Uniform8, first & 7);
        }
        for (int s = 1; s < subframes; s++) Put(w, ref count, tab, T.DeltaGain, st[ix + IxGains + s]);

        // line spectral frequencies
        int book = T.Nlsf + (order == MaxLpc ? T.NlsfBookInts : 0), vector = st[ix + IxNlsf];
        Put(w, ref count, tab, book + T.CbIcdf + (signal >> 1) * 32, vector);
        UnpackBook(tab, book, w, YRates, YPred, vector, order);
        for (int k = 0; k < order; k++)
        {
            int level = st[ix + IxNlsf + 1 + k];
            Put(w, ref count, tab, book + T.CbEcIcdf + w[YRates + k], LIMIT(level, -4, 4) + 4);
            if (IABS(level) >= 4) Put(w, ref count, tab, T.NlsfExt, IABS(level) - 4);
        }
        if (subframes == 4) Put(w, ref count, tab, T.NlsfInterpolation, st[ix + IxInterp]);

        if (signal == Voiced)
        {
            // pitch: as a difference, or by itself with the lower part in steps of the rate
            int lag = st[ix + IxLag];
            bool whole = true;
            if (cond == CodeConditionally && st[c + CEcPrevSignal] == Voiced)
            {
                int delta = lag - st[c + CEcPrevLag];
                whole = delta < -8 || delta > 11;
                Put(w, ref count, tab, T.PitchDelta, whole ? 0 : delta + 9);
            }
            if (whole)
            {
                int half = fs >> 1, high = lag / half;
                Put(w, ref count, tab, T.PitchLag, high);
                Put(w, ref count, tab, fs == 8 ? T.Uniform4 : fs == 12 ? T.Uniform6 : T.Uniform8, lag - high * half);
            }
            st[c + CEcPrevLag] = lag;
            int contour = fs == 8 ? (subframes == 4 ? T.PitchContourNb : T.PitchContour10MsNb) : subframes == 4 ? T.PitchContour : T.PitchContour10Ms;
            Put(w, ref count, tab, contour, st[ix + IxContour]);

            // the long term predictor: books of 8, 16 and 32
            int per = st[ix + IxPer];
            Put(w, ref count, tab, T.LtpPerIndex, per);
            for (int s = 0; s < subframes; s++) Put(w, ref count, tab, T.LtpGain + (per == 0 ? 0 : per == 1 ? 8 : 24), st[ix + IxLtp + s]);
            if (cond == CodeIndependently) Put(w, ref count, tab, T.LtpScale, st[ix + IxLtpScale]);
        }
        st[c + CEcPrevSignal] = signal;
        Put(w, ref count, tab, T.Uniform4, st[ix + IxSeed]);
    }

    // silk_encode_pulses with silk_shell_encoder and silk_encode_signs
    private static void ListPulses(ArrayView<int> st, int c, int ix, int pulses, ArrayView<int> w, ArrayView<int> tab, ref int count)
    {
        int frame = st[c + CFrame], blocks = (frame + 15) >> 4, signal = st[ix + IxSignal], half = signal >> 1;
        for (int b = 0; b < blocks; b++)
        {
            for (int k = 16 * b; k < 16 * b + 16; k++) w[YAmount + k] = k < frame ? IABS(st[pulses + k]) : 0;
            // halve until every node of the block's tree has as many pulses at most as its table knows
            int halved = 0;
            bool over = true;
            while (over)
            {
                SumUp(w, b);
                over = false;
                for (int level = 0; level < 4; level++)
                    for (int k = 0; k < 16; k += 2 << level)
                        if (w[YUpTo + k + (2 << level)] - w[YUpTo + k] > tab[T.MaxPulses + level]) over = true;
                if (over)
                {
                    halved++;
                    for (int k = 16 * b; k < 16 * b + 16; k++) w[YAmount + k] >>= 1;
                }
            }
            w[YHalved + b] = halved;
            w[YSum + b] = w[YUpTo + 16];
        }

        // the cheapest of the tables for the blocks' sums; 17 says that a block has been halved
        int rate = 0, least = int.MaxValue;
        for (int r = 0; r < 9; r++)
        {
            int cost = tab[T.RateLevelsBits + 9 * half + r];
            for (int b = 0; b < blocks; b++) cost += tab[T.PulsesPerBlockBits + 18 * r + (w[YHalved + b] > 0 ? 17 : w[YSum + b])];
            if (cost < least)
            {
                least = cost;
                rate = r;
            }
        }
        Put(w, ref count, tab, T.RateLevels + 9 * half, rate);
        for (int b = 0; b < blocks; b++)
            for (int k = 0; k <= w[YHalved + b]; k++)
                Put(w, ref count, tab, T.PulsesPerBlock + 18 * (k == 0 ? rate : 9), k < w[YHalved + b] ? 17 : w[YSum + b]);

        // where a block's pulses are: how many of a node's are in its first half, the nodes from the top down and from left to right
        for (int b = 0; b < blocks; b++)
        {
            if (w[YSum + b] > 0)
            {
                SumUp(w, b);
                for (int k = 0; k < 16; k += 2)
                {
                    for (int level = 3; level >= 0; level--)
                    {
                        if ((k & ((2 << level) - 1)) == 0)
                        {
                            int all = w[YUpTo + k + (2 << level)] - w[YUpTo + k];
                            if (all > 0) Put(w, ref count, tab, T.Shell + 152 * level + tab[T.ShellOffsets + all], w[YUpTo + k + (1 << level)] - w[YUpTo + k]);
                        }
                    }
                }
            }
        }

        // the bits that the halvings have taken
        for (int b = 0; b < blocks; b++)
            for (int k = 0; k < (w[YHalved + b] > 0 ? 16 : 0); k++)
                for (int bit = w[YHalved + b] - 1; bit >= 0; bit--)
                    Put(w, ref count, tab, T.Lsb, (16 * b + k < frame ? IABS(st[pulses + 16 * b + k]) : 0) >> bit & 1);

        // signs: two symbols of which the table has the first one's end only
        int signs = T.Sign + 7 * (2 * signal + st[ix + IxOffset]);
        for (int b = 0; b < blocks; b++)
        {
            int sum = w[YSum + b], end = tab[signs + IMIN(sum & 31, 6)];
            for (int k = 16 * b; k < (sum > 0 ? IMIN(16 * b + 16, frame) : 0); k++)
            {
                int pulse = st[pulses + k];
                if (pulse != 0)
                {
                    w[YList + count] = pulse > 0 ? end << 8 : 256 << 8 | end;
                    count++;
                }
            }
        }
    }

    // a block's amounts from its start up to each of them
    private static void SumUp(ArrayView<int> w, int block)
    {
        int sum = 0;
        w[YUpTo] = 0;
        for (int k = 0; k < 16; k++)
        {
            sum += w[YAmount + 16 * block + k];
            w[YUpTo + 1 + k] = sum;
        }
    }
}

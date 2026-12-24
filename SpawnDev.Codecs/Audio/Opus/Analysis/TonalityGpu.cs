// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// libopus 1.5.2's tonality analysis (src/analysis.c, src/mlp.c, as a fixed-point build has it): every 20 ms of the input say how tonal the sound is, how far its bandwidth goes, and by a
// small neural net how likely it is music and whether anybody speaks. The encoder uses it at complexity 10. The floats are SoftFloat's, so that the numbers, and with them the encoder's
// choices, are libopus's on every backend.
//
// Five kernels for 20 ms: Input (one thread: mix down, to 24 kHz, 720 samples together), Spectrum (one thread: window and FFT), Bins (one thread for each of 240 bins), Bands (one thread:
// energies, bandwidth, the net's 25 features) and Neurons (one thread for each, layer by layer).

using ILGPU;
using SpawnDev.Codecs.Audio.Opus.Celt;
using System.Runtime.CompilerServices;
using static SpawnDev.Codecs.Audio.Opus.SoftFloat;
using T = SpawnDev.Codecs.Audio.Opus.Analysis.TonalityTables;

namespace SpawnDev.Codecs.Audio.Opus.Analysis;

/// <summary>The kernels of the tonality analysis.</summary>
internal static class TonalityGpu
{
    /// <summary>The analysis's step in samples at 24 kHz, and what it looks at: the last 10 ms once more, then the step.</summary>
    public const int Step = 480, BufferSize = 720;
    private const int Bins = 240, Bands = 18, Frames = 8, SkipBands = 9;

    // ---- the state view (TonalityAnalysisState); zeroes are a new one ----
    private const int SAngle = 0, SDelta = SAngle + Bins, SDelta2 = SDelta + Bins, SInput = SDelta2 + Bins, SPrevTonal = SInput + BufferSize, SEnergy = SPrevTonal + Bands,
        SLogE = SEnergy + Frames * Bands, SLow = SLogE + Frames * Bands, SHigh = SLow + Bands, SMean = SHigh + Bands, SMem = SMean + Bands + 1, SCmean = SMem + 32, SStd = SCmean + 8,
        SRnn = SStd + 9, SResampler = SRnn + 24, SPrevTonality = SResampler + 3, SPrevBandwidth = SPrevTonality + 1, STracker = SPrevBandwidth + 1, SLowCount = STracker + 1,
        SECount = SLowCount + 1, SCount = SECount + 1, SHighPassed = SCount + 1;
    /// <summary>Ints of the state view.</summary>
    public const int StateInts = SHighPassed + 1;

    // ---- the work view: nothing in it lasts from one step to the next ----
    private const int WRaw = 0, WFft = WRaw + BufferSize, WTonal = WFft + 2 * Step, WTonal2 = WTonal + Bins, WNoise = WTonal2 + Bins, WEnergy = WNoise + Bins, WHighPassed = WEnergy + Bins,
        WSilent = WHighPassed + 1, WFeatures = WSilent + 1, WLayer0 = WFeatures + 25, WGates = WLayer0 + 32, WOut = WGates + 48, WLogE = WOut + 24, WLog2 = WLogE + Bands,
        WBand = WLog2 + Bands + 1, WLeakFrom = WBand + Bands, WLeakTo = WLeakFrom + Bands + 1, WMasked = WLeakTo + Bands + 1, WCepstrum = WMasked + Bands + 1;
    /// <summary>Ints of the work view.</summary>
    public const int WorkInts = WCepstrum + 8;

    /// <summary>What a step finds (libopus AnalysisInfo), as ints; floats as their bits.</summary>
    public enum Info
    {
        /// <summary>0: nothing yet; 1: valid; 2: these 20 ms are silent, take the last step's.</summary>
        Valid, Tonality, TonalitySlope, Noisiness, Activity, Music, Speech, Bandwidth, MaxPitchRatio,
        /// <summary>19 of them, in 1/64.</summary>
        LeakBoost, Count = LeakBoost + 19
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static SoftFloat F(ArrayView<int> v, int at) => new(v[at]);

    // ---- the input ----

    /// <summary>downmix_and_resample into the buffer. If it gets full, the work view has its 720 samples and the energy above 12 kHz, and the buffer begins again with the last 240.</summary>
    public static void InputKernel(Index1D _, ArrayView<short> pcm, ArrayView<int> st, ArrayView<int> w, OpusEncoderGpu.HeardPart p)
    {
        int first = p.Full != 0 ? BufferSize - p.Filled : p.Length;
        var high = F(st, SHighPassed) + From(Resample(pcm, st, p, p.Offset, first, SInput + p.Filled));
        if (p.Full != 0)
        {
            int loudest = 0;
            for (int k = 0; k < BufferSize; k++)
            {
                w[WRaw + k] = st[SInput + k];
                loudest |= st[SInput + k];
            }
            for (int k = 0; k < Bins; k++) st[SInput + k] = st[SInput + BufferSize - Bins + k];
            w[WSilent] = loudest == 0 ? 1 : 0;
            w[WHighPassed] = high.Bits;
            high = From(Resample(pcm, st, p, p.Offset + first, p.Length - first, SInput + Bins));
        }
        st[SHighPassed] = high.Bits;
    }

    // Returns the energy above 12 kHz, for 48 kHz input
    private static int Resample(ArrayView<short> pcm, ArrayView<int> st, OpusEncoderGpu.HeardPart p, int offset, int length, int outAt)
    {
        int scale = p.First == p.Second ? 4096 : 2048, s0 = st[SResampler], s1 = st[SResampler + 1], s2 = st[SResampler + 2];
        long energy = 0;
        int from = p.Rate == 48000 ? offset * 2 : p.Rate == 16000 ? offset * 2 / 3 : offset;
        for (int k = 0; k < length; k++)
        {
            if (p.Rate == 24000) st[outAt + k] = Mixed(pcm, p, from + k) * scale;
            else
            {
                // silk_resampler_down2_hp; 16 kHz goes up threefold first
                int a = Mixed(pcm, p, from + (p.Rate == 48000 ? 2 * k : 2 * k / 3)) * scale, b = Mixed(pcm, p, from + (p.Rate == 48000 ? 2 * k + 1 : (2 * k + 1) / 3)) * scale;
                int x = Q15(19904, a - s0), sum = s0 + x;
                s0 = a + x;
                int high = sum;
                x = Q15(4936, b - s1);
                sum += s1 + x;
                s1 = b + x;
                x = Q15(4936, -b - s2);
                high += s2 + x;
                s2 = -b + x;
                energy += (long)high * high;
                st[outAt + k] = sum >> 1;
            }
        }
        st[SResampler] = s0;
        st[SResampler + 1] = s1;
        st[SResampler + 2] = s2;
        return p.Rate == 48000 ? (int)(energy >> 32) : 0;
    }

    private static int Mixed(ArrayView<short> pcm, OpusEncoderGpu.HeardPart p, int sample)
    {
        int at = sample * p.Stride;
        return p.First == p.Second ? pcm[at + p.First] : pcm[at + p.First] + pcm[at + p.Second];
    }

    private static int Q15(int a, int b) => (int)(((long)a * b) >> 15);

    // ---- the spectrum ----

    /// <summary>The buffer under its window through the 480-point FFT.</summary>
    public static void SpectrumKernel(Index1D _, ArrayView<int> w, ArrayView<int> tab, CeltModeGpu mode)
    {
        if (w[WSilent] != 0) return;
        for (int k = 0; k < Step; k++)
        {
            var win = F(tab, T.Window + (k < Bins ? k : Step - 1 - k));
            int to = WFft + 2 * CeltMdctGpu.Bitrev(mode, 0, k);
            w[to] = Scaled((win * From(w[WRaw + k])).Truncated());
            w[to + 1] = Scaled((win * From(w[WRaw + Bins + k])).Truncated());
        }
        CeltMdctGpu.FftImpl(mode, 0, w, WFft);
    }

    // opus_fft's scale, 1 / 480
    private static int Scaled(int x) => (int)(((long)17476 * x) >> 16) >> 7;

    /// <summary>For bin <paramref name="i"/>: its energy, and how steady its phase turns from one half of the step to the next.</summary>
    public static void BinsKernel(Index1D i, ArrayView<int> st, ArrayView<int> w)
    {
        int n = i;
        if (w[WSilent] != 0 || n == 0) return;
        int p = WFft + 2 * n, q = WFft + 2 * (Step - n);
        SoftFloat pr = From(w[p]), pi = From(w[p + 1]), qr = From(w[q]), qi = From(w[q + 1]);
        w[WEnergy + n] = (pr * pr + qr * qr + pi * pi + qi * qi).Bits;

        const float Turn = (float)(.5f / 3.141592653), Sharp = 40f * 16f * (float)(3.141592653 * 3.141592653 * 3.141592653 * 3.141592653);
        var angle = Turn * Atan2(pi - qi, pr + qr);
        var delta = angle - F(st, SAngle + n);
        var delta2 = delta - F(st, SDelta + n);
        var angleB = Turn * Atan2(qr - pr, pi + qi);
        var deltaB = angleB - angle;
        var delta2B = deltaB - delta;
        var a = delta2 - From(delta2.Rounded());
        var b = delta2B - From(delta2B.Rounded());
        w[WNoise + n] = (Abs(a) + Abs(b)).Bits;
        a *= a;
        a *= a;
        b *= b;
        b *= b;
        var mean = .25f * (F(st, SDelta2 + n) + a + 2f * b);
        w[WTonal + n] = (1f / (1f + Sharp * mean) - .015f).Bits;
        w[WTonal2 + n] = (1f / (1f + Sharp * b) - .015f).Bits;
        st[SAngle + n] = angleB.Bits;
        st[SDelta + n] = deltaB.Bits;
        st[SDelta2 + n] = b.Bits;
    }

    // fast_atan2f
    private static SoftFloat Atan2(SoftFloat y, SoftFloat x)
    {
        const float A = 0.43157974f, B = 0.67848403f, C = 0.08595542f, Quarter = 3.141592653f / 2;
        SoftFloat x2 = x * x, y2 = y * y, xy = x * y;
        bool steep = x2 < y2;
        SoftFloat large = steep ? y2 : x2, small = steep ? x2 : y2;
        var r = (steep ? -xy : xy) * (large + A * small) / ((large + B * small) * (large + C * small));
        r += y < 0f ? -Quarter : Quarter;
        var flat = r - (xy < 0f ? -Quarter : Quarter);
        return x2 + y2 < 1e-18f ? 0f : steep ? r : flat;
    }

    // ---- the bands ----

    /// <summary>What the bins say together: the step's <see cref="Info"/> but for the net's two, and the net's features.</summary>
    public static void BandsKernel(Index1D _, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, ArrayView<int> info, int infoAt, int rate, int lsbDepth)
    {
        if (w[WSilent] != 0)
        {
            info[infoAt + (int)Info.Valid] = 2;
            return;
        }
        int count = st[SCount], newest = st[SECount];
        SoftFloat alpha = 1f / From(IMin(10, 1 + count)), alphaE = 1f / From(IMin(25, 1 + count)), alphaE2 = count <= 1 ? 1f : 1f / From(IMin(100, 1 + count));

        // a peak of the second half's tonality counts if a neighbour has it too
        var left = F(w, WTonal2 + 1);
        for (int i = 2; i < Bins - 1; i++)
        {
            var here = F(w, WTonal2 + i);
            var peak = Min(here, Max(left, F(w, WTonal2 + i + 1)));
            w[WTonal + i] = (.9f * Max(F(w, WTonal + i), peak - .1f)).Bits;
            left = here;
        }

        // 2^-54: the FFT's input has 27 bits behind the point
        const float Unit = 1f / (1 << 27) * (1f / (1 << 27));
        SoftFloat low1 = 2f * From(w[WFft]), low2 = 2f * From(w[WFft + 1]);
        var sum = low1 * low1 + low2 * low2;
        for (int i = 1; i < 4; i++) sum += F(w, WEnergy + i);
        w[WLog2] = (Half * Log(Unit * sum + 1e-10f)).Bits;

        SoftFloat noisiness = 0f, loudness = 0f, relative = 0f, stationarity = 0f, tonality = 0f, mostTonal = 0f, slope = 0f;
        for (int b = 0; b < Bands; b++)
        {
            SoftFloat e = 0f, tonal = 0f, noise = 0f;
            for (int i = tab[T.Bands + b]; i < tab[T.Bands + b + 1]; i++)
            {
                var bin = Unit * F(w, WEnergy + i);
                e += bin;
                tonal += bin * Max(0f, F(w, WTonal + i));
                noise += bin * 2f * (.5f - F(w, WNoise + i));
            }
            w[WBand + b] = e.Bits;
            st[SEnergy + newest * Bands + b] = e.Bits;
            noisiness += noise / (1e-15f + e);
            loudness += Sqrt(e + 1e-10f);
            var log = Log(e + 1e-10f);
            w[WLogE + b] = log.Bits;
            w[WLog2 + b + 1] = (Half * log).Bits;
            st[SLogE + newest * Bands + b] = log.Bits;

            // the range the band has moved in, slowly closing
            SoftFloat low = count == 0 ? log : F(st, SLow + b), high = count == 0 ? log : F(st, SHigh + b);
            if (Wider(high, low))
            {
                if (high - log > log - low) high -= .01f;
                else low += .01f;
            }
            if (log > high)
            {
                high = log;
                low = Max(high - 15f, low);
            }
            else if (log < low)
            {
                low = log;
                high = Min(low + 15f, high);
            }
            st[SLow + b] = low.Bits;
            st[SHigh + b] = high.Bits;
            relative += (log - low) / (1e-5f + (high - low));

            SoftFloat roots = 0f, squares = 0f;
            for (int k = 0; k < Frames; k++)
            {
                var past = F(st, SEnergy + k * Bands + b);
                roots += Sqrt(past);
                squares += past;
            }
            var steady = Min(.99f, roots / SqrtPlus1Em15(8f * squares));
            steady *= steady;
            steady *= steady;
            stationarity += steady;
            var band = Max(tonal / (1e-15f + e), steady * F(st, SPrevTonal + b));
            st[SPrevTonal + b] = band.Bits;
            tonality += band;
            if (b >= Bands - SkipBands) tonality -= F(st, SPrevTonal + b - Bands + SkipBands);
            mostTonal = Max(mostTonal, (1f + .03f * From(b - Bands)) * tonality);
            slope += band * From(b - 8);
        }

        Leakage(w, tab, info, infoAt + (int)Info.LeakBoost);
        var variability = Variability(st);
        int bandwidth = Bandwidth(st, w, tab, info, infoAt, alphaE2, rate, lsbDepth);

        var decibels = 20f * Log10(loudness);
        var tracker = Max(F(st, STracker) - .003f, decibels);
        st[STracker] = tracker.Bits;
        var quiet = F(st, SLowCount) * (1f - alphaE);
        if (decibels < tracker - 30f) quiet += alphaE;
        st[SLowCount] = quiet.Bits;

        stationarity /= 18f;
        relative = count < 10 ? .5f : relative / 18f;
        noisiness /= 18f;
        var activity = noisiness + (1f - noisiness) * relative;
        tonality = Max(mostTonal / 9f, F(st, SPrevTonality) * .8f);
        st[SPrevTonality] = tonality.Bits;
        slope /= 64f;
        st[SECount] = newest == Frames - 1 ? 0 : newest + 1;
        count = IMin(count + 1, 10000);
        st[SCount] = count;
        st[SPrevBandwidth] = bandwidth;

        Cepstrum(st, w, tab, count, alpha);
        w[WFeatures + 18] = (variability - .78f).Bits;
        w[WFeatures + 20] = (tonality - .154723f).Bits;
        w[WFeatures + 21] = (activity - .724643f).Bits;
        w[WFeatures + 22] = (stationarity - .743717f).Bits;
        w[WFeatures + 23] = (slope + .069216f).Bits;
        w[WFeatures + 24] = (quiet - .067930f).Bits;

        info[infoAt + (int)Info.Tonality] = tonality.Bits;
        info[infoAt + (int)Info.TonalitySlope] = slope.Bits;
        info[infoAt + (int)Info.Noisiness] = noisiness.Bits;
        info[infoAt + (int)Info.Activity] = activity.Bits;
        info[infoAt + (int)Info.Bandwidth] = bandwidth;
        info[infoAt + (int)Info.Valid] = 1;
    }

    private const float Half = .5f * 1.442695f;                                               // of a natural logarithm: log2 of the amplitude

    private static int IMin(int a, int b) => a < b ? a : b;

    // high > low + 7.5 without rounding the sum
    private static bool Wider(SoftFloat high, SoftFloat low)
    {
        var sum = low + 7.5f;
        var back = sum - low;
        var rest = low - (sum - back) + (7.5f - back);
        return high > sum || (high >= sum && rest < 0f);
    }

    // How much of what neighbouring bands leak into each other needs more bits
    private static void Leakage(ArrayView<int> w, ArrayView<int> tab, ArrayView<int> info, int boostAt)
    {
        const float Offset = 2.5f;
        SoftFloat from = F(w, WLog2), to = from - Offset;
        w[WLeakFrom] = from.Bits;
        w[WLeakTo] = to.Bits;
        for (int b = 1; b <= Bands; b++)
        {
            SoftFloat fall = .5f * From(tab[T.Bands + b] - tab[T.Bands + b - 1]), log = F(w, WLog2 + b);
            from = Min(from + fall, log);
            to = Max(to - fall, log - Offset);
            w[WLeakFrom + b] = from.Bits;
            w[WLeakTo + b] = to.Bits;
        }
        from = F(w, WLeakFrom + Bands - 1);
        to = F(w, WLeakTo + Bands - 1);
        for (int b = Bands - 2; b >= 0; b--)
        {
            var fall = .5f * From(tab[T.Bands + b + 1] - tab[T.Bands + b]);
            from = Min(from + fall, F(w, WLeakFrom + b));
            to = Max(to - fall, F(w, WLeakTo + b));
            w[WLeakFrom + b] = from.Bits;
            w[WLeakTo + b] = to.Bits;
        }
        for (int b = 0; b <= Bands; b++)
        {
            var log = F(w, WLog2 + b);
            var boost = Max(0f, F(w, WLeakTo + b) - log) + Max(0f, log - (F(w, WLeakFrom + b) + Offset));
            info[boostAt + b] = IMin(255, ((128f * boost).Truncated() + 1) >> 1);              // floor(0.5 + 64 * boost)
        }
    }

    // How far apart the last eight spectra are, each from the one closest to it
    private static SoftFloat Variability(ArrayView<int> st)
    {
        SoftFloat sum = 0f;
        for (int i = 0; i < Frames; i++)
        {
            SoftFloat least = 1e15f;
            for (int j = 0; j < Frames; j++)
            {
                SoftFloat distance = 0f;
                for (int k = 0; k < Bands; k++)
                {
                    var d = F(st, SLogE + i * Bands + k) - F(st, SLogE + j * Bands + k);
                    distance += d * d;
                }
                if (j != i) least = Min(least, distance);
            }
            sum += least;
        }
        return Sqrt(sum / 8f / 18f);
    }

    // The highest band with something in it that a lower one does not mask; 20 is above 12 kHz
    private static int Bandwidth(ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, ArrayView<int> info, int infoAt, SoftFloat alphaE2, int rate, int lsbDepth)
    {
        int bandwidth = 0, before = st[SPrevBandwidth];
        SoftFloat mask = 0f, most = 0f, below = 0f, above = 0f;
        var floor = 5.7e-4f / From(1 << (lsbDepth > 8 ? lsbDepth - 8 : 0));
        floor *= floor;
        for (int b = 0; b < Bands; b++)
        {
            int start = tab[T.Bands + b];
            SoftFloat e = F(w, WBand + b), width = From(tab[T.Bands + b + 1] - start);
            most = Max(most, e);
            if (start < 64) below += e;
            else above += e;
            var mean = Max((1f - alphaE2) * F(st, SMean + b), e);
            st[SMean + b] = mean.Bits;
            if (e * 1e9f > most && (Max(e, mean) > 3f * floor * width || e > floor * width)) bandwidth = b + 1;
            w[WMasked + b] = e < (before >= b + 1 ? (SoftFloat).01f : .05f) * mask ? 1 : 0;
            mask = Max(.05f * mask, e);
        }
        if (rate == 48000)
        {
            const float Scale = 256f * (1f / 32767) * (1f / 32767);
            SoftFloat e = F(w, WHighPassed) * (1f / (60 * 60)) * Scale, ratio = before == 20 ? 10f : 30f;
            above += e;
            var mean = Max((1f - alphaE2) * F(st, SMean + Bands), e);
            st[SMean + Bands] = mean.Bits;
            if (Max(e, mean) > 3f * ratio * floor * 160f || e > ratio * floor * 160f) bandwidth = 20;
            w[WMasked + Bands] = e < (before == 20 ? (SoftFloat).01f : .05f) * mask ? 1 : 0;
        }
        else w[WMasked + Bands] = 0;
        info[infoAt + (int)Info.MaxPitchRatio] = (above > below ? below / above : 1f).Bits;
        if (bandwidth == 20 && w[WMasked + Bands] != 0) bandwidth -= 2;
        else if (bandwidth > 0 && bandwidth <= Bands && w[WMasked + bandwidth - 1] != 0) bandwidth--;
        return st[SCount] <= 2 ? 20 : bandwidth;
    }

    // The net's features 0 to 19: the spectrum's cepstrum, how it changes, and how much it does
    private static void Cepstrum(ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, int count, SoftFloat alpha)
    {
        for (int i = 0; i < 8; i++)
        {
            SoftFloat sum = 0f, middle = 0f;
            for (int b = 0; b < 16; b++)
            {
                var dct = F(tab, T.Dct + i * 16 + b);
                sum += dct * F(w, WLogE + b);
                middle += dct * .5f * (F(st, SHigh + b) + F(st, SLow + b));
            }
            w[WCepstrum + i] = sum.Bits;
            // for now where the net's outputs go
            w[WOut + i] = middle.Bits;
        }
        for (int i = 0; i < 4; i++)
        {
            SoftFloat c = F(w, WCepstrum + i), m0 = F(st, SMem + i), m1 = F(st, SMem + i + 8), m2 = F(st, SMem + i + 16), m3 = F(st, SMem + i + 24), mean = F(st, SCmean + i);
            w[WFeatures + i] = (-.12299f * (c + m3) + .49195f * (m0 + m2) + .69693f * m1 - 1.4349f * mean).Bits;
            st[SCmean + i] = ((1f - alpha) * mean + alpha * c).Bits;
            w[WFeatures + 4 + i] = (.63246f * (c - m3) + .31623f * (m0 - m2)).Bits;
            if (i < 3) w[WFeatures + 8 + i] = (.53452f * (c + m3) - .26726f * (m0 + m2) - .53452f * m1).Bits;
        }
        for (int i = 0; i < 9; i++)
        {
            SoftFloat std = F(st, SStd + i), f = F(w, WFeatures + i);
            if (count > 5) std = (1f - alpha) * std + alpha * f * f;
            st[SStd + i] = std.Bits;
            w[WFeatures + 11 + i] = (Sqrt(std) - F(tab, T.StdBias + i)).Bits;
        }
        for (int i = 0; i < 4; i++) w[WFeatures + i] = (F(w, WCepstrum + i) - F(w, WOut + i)).Bits;
        for (int i = 0; i < 8; i++)
        {
            st[SMem + i + 24] = st[SMem + i + 16];
            st[SMem + i + 16] = st[SMem + i + 8];
            st[SMem + i + 8] = st[SMem + i];
            st[SMem + i] = w[WCepstrum + i];
        }
    }

    // ---- the net ----

    /// <summary>The net's passes for <see cref="NeuronsKernel"/>, and how many neurons each has.</summary>
    public const int Pass0 = 32, PassGates = 48, PassState = 24, PassOut = 2;

    /// <summary>
    /// Neuron <paramref name="i"/> of pass <paramref name="pass"/>: 0 the first layer, 1 the GRU's update (24) and reset gates (24), 2 its new states, 3 the outputs. The states go to
    /// the state view with pass 3, by its first thread.
    /// </summary>
    public static void NeuronsKernel(Index1D i, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab, ArrayView<int> info, int infoAt, int pass)
    {
        if (w[WSilent] != 0) return;
        int n = i;
        int bias = pass == 0 ? T.Bias0 + n : pass == 1 ? T.Bias1 + n : pass == 2 ? T.Bias1 + 48 + n : T.Bias2 + n;
        int weights = pass == 0 ? T.Weights0 + n : pass == 1 ? T.Weights1 + n : pass == 2 ? T.Weights1 + 48 + n : T.Weights2 + n;
        int stride = pass == 0 ? 32 : pass == 3 ? 2 : 72, inputs = pass == 0 ? 25 : pass == 3 ? 24 : 32, from = pass == 0 ? WFeatures : pass == 3 ? WOut : WLayer0;
        var sum = From(tab[bias]);
        for (int k = 0; k < inputs; k++) sum += From(tab[weights + k * stride]) * F(w, from + k);
        if (pass == 1 || pass == 2)
        {
            int recurrent = T.Recurrent1 + (pass == 1 ? n : 48 + n);
            for (int k = 0; k < 24; k++)
            {
                var state = F(st, SRnn + k);
                sum += From(tab[recurrent + k * 72]) * (pass == 2 ? state * F(w, WGates + 24 + k) : state);
            }
        }
        sum *= 1f / 128;
        bool sigmoid = pass == 1 || pass == 3;
        var y = Tansig(sigmoid ? .5f * sum : sum);
        if (sigmoid) y = .5f + .5f * y;
        if (pass == 0) w[WLayer0 + n] = y.Bits;
        else if (pass == 1) w[WGates + n] = y.Bits;
        else if (pass == 2)
        {
            var z = F(w, WGates + n);
            w[WOut + n] = (z * F(st, SRnn + n) + (1f - z) * y).Bits;
        }
        else
        {
            info[infoAt + (n == 0 ? (int)Info.Music : (int)Info.Speech)] = y.Bits;
            if (n == 0)
                for (int k = 0; k < 24; k++) st[SRnn + k] = w[WOut + k];
        }
    }

    // tansig_approx
    private static SoftFloat Tansig(SoftFloat x)
    {
        var x2 = x * x;
        var num = (.60863042f * x2 + 96.39235687f) * x2 + 952.52801514f;
        var den = (11.88600922f * x2 + 413.36801147f) * x2 + 952.72399902f;
        return Max(-1f, Min(1f, num * x / den));
    }
}

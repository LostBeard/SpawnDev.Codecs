// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The Vorbis encoder on the accelerator: a port of libvorbis 1.3.7 (BSD-3-Clause), from the samples to the packets (Plans/PLAN-Vorbis-Encoder.md has the order of the kernels). Everything is
// computed in the order in which libvorbis computes it, in float where it has float, so a backend that rounds like a CPU and does not fuse operations gets its very packets.
//
// This file: the views, the arithmetic that all of them share, and the part before there are blocks: the prediction of the sound beyond its ends (lpc.c, block.c), the envelope (envelope.c) and
// the cut into long and short blocks (vorbis_analysis_blockout).
//
// The views:
//   it, ft   the tables (VorbisEncoderTab)
//   pcm      the samples, a channel after the other, each PcmStride long. All positions in it are relative to its start; Cut says by how much everything moves down after a segment.
//   e        the envelope: energies, decays, amplitudes
//   b        the encoder's state (State), the marks and triggers of the envelope, a record for each block (Record)
//   f        everything float there is of a block and channel, in sections of `lines x channels` floats, and working memory
//   q        everything int there is of them: posts, floor curves and then the residue, classes, sizes, packets, working memory

using ILGPU;
using ILGPU.Algorithms;
using T = SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderTab;

namespace SpawnDev.Codecs.Audio.Vorbis;

/// <summary>The kernels of <see cref="VorbisEncoderGpu"/>.</summary>
internal static partial class VorbisEncoderKernels
{
    // the start of the view b
    public const int SBlocks = 0,           // the blocks that Cut has made
        SLines = 1,                         // their lines, of one channel
        SEnd = 2,                           // why it stopped: one of the next three
        SDrop = 3,                          // how far the samples move down now
        SWords = 4,                         // the packets of the segment, in words
        // kept from one segment to the next
        SPreviousLong = 8, SLong = 9, SStretch = 10, SCursor = 11, SMark = 12, SSteps = 13, SArrived = 14, SEof = 15, SAvgReservoir = 16, SLimitReservoir = 18, SAverage = 19, StateInts = 32;

    public const int Full = 0, Starved = 1, Finished = 2;

    // a record
    public const int RStart = 0,            // the block's first sample
        RFlags = 1,                         // 1: long, 2: the one before it, 4: the one after it, 8 and 16: its kind (impulse, padding, transition, long), 32: the last one
        RLines = 2,                         // the lines of the blocks before it
        RAdvance = 3,                       // by how many samples the position goes on after it
        RVariant = 4, RBytes = 5, RWord = 6, RecordInts = 8;

    // the sections of the view f
    public const int FMdct = 0, FLogFft = 1, FLogMdct = 2, FNoise = 3, FTone = 4, FMask = 5;

    public const int Piece = 1024;          // the sound is cut as if it came in pieces of this size, as from libvorbis's encoder_example.c
    public const int Step = 64;             // searchstep
    public const int StepsBefore = 16;      // how many earlier amplitudes the view e keeps before a segment's
    public const int PostStride = 66;       // 0 or 1 for a silent floor or a curve, then up to 65 posts
    private const int MinStretch = 2, MaxStretch = 12;

    // ---- arithmetic ----

    // scales.h todB, by the bits of the float
    private static float ToDb(float x) => (Interop.FloatAsInt(x) & 0x7fffffff) * 7.17711438e-7f - 764.6161886f;

    // (float)(x + .345), the sum in double there: .345 is the float .345f and a rest, and the error of the float sum is known exactly
    private static float Plus345(float x)
    {
        const float a = .345f;
        const float rest = (float)(.345 - (double).345f);
        float s = x + a, z = s - x, error = (x - (s - z)) + (a - z);
        return s + (error + rest);
    }

    // rint(sqrt(x)) for x >= 0, the root in double there. The integer below the root decides together with the exact distance of x from the square halfway to the next one; the largest
    // integers, whose squares a float does not hold, only get the float's root.
    private static int RoundRoot(float x)
    {
        float root = XMath.Sqrt(x);
        if (!(root < 2048f)) return (int)(root + .5f);
        int k = (int)root;
        float beyond = x - (k * k + k);
        return beyond > .25f ? k + 1 : beyond == .25f ? k + (k & 1) : k;
    }

    // ---- MDCT (mdct.c mdct_forward) ----

    // The n samples at x (they are left alone) to n / 2 lines at o; w: n floats of working memory. All in f; `block`: which block size, in the tables.
    private static void Mdct(ArrayView<int> it, ArrayView<float> ft, ArrayView<float> f, int block, int x, int w, int o)
    {
        int n = it[block + T.BlockN], log2 = it[block + T.BlockLog2], trig = it[block + T.BlockTrig], bitrev = it[block + T.BlockBitRev];
        int n2 = n >> 1, n4 = n >> 2, n8 = n >> 3, u = w + n2;
        {
            int x0 = x + n2 + n4, x1 = x0 + 1, t = trig + n2;
            for (int i = 0; i < n2; i += 2)
            {
                if (i == n8) x1 = x + 1;
                if (i == n2 - n8) x0 = x + n;
                x0 -= 4;
                t -= 2;
                float a0 = f[x0 + 2], a1 = f[x0], b0 = f[x1], b1 = f[x1 + 2];
                if (i >= n8) { b0 = -b0; b1 = -b1; }
                if (i >= n2 - n8) { a0 = -a0; a1 = -a1; }
                float r0 = a0 + b0, r1 = a1 + b1, t0 = ft[t], t1 = ft[t + 1];
                f[u + i] = r1 * t1 + r0 * t0;
                f[u + i + 1] = r1 * t0 - r0 * t1;
                x1 += 4;
            }
        }

        // mdct_butterflies: halves of halves down to 32 points
        for (int points = n2, by = 4; points > 32; points >>= 1, by <<= 1)
            for (int part = 0; part < n2; part += points)
            {
                int x1 = u + part + points - 2, x2 = x1 - (points >> 1), t = trig;
                for (int k = 0; k < points >> 1; k += 2, x1 -= 2, x2 -= 2, t += by)
                {
                    float a0 = f[x1], a1 = f[x1 + 1], b0 = f[x2], b1 = f[x2 + 1], r0 = a0 - b0, r1 = a1 - b1, t0 = ft[t], t1 = ft[t + 1];
                    f[x1] = a0 + b0;
                    f[x1 + 1] = a1 + b1;
                    f[x2] = r1 * t1 + r0 * t0;
                    f[x2 + 1] = r1 * t0 - r0 * t1;
                }
            }
        for (int part = 0; part < n2; part += 32) Butterfly32(f, u + part);

        // mdct_bitreverse: from the upper half to both ends of the lower one
        {
            int w0 = w, w1 = u, t = trig + n, bit = bitrev;
            for (int k = 0; k < n8; k++, w0 += 2, w1 -= 2, t += 2, bit += 2)
            {
                int x0 = u + it[bit], x1 = u + it[bit + 1];
                float a0 = f[x0], a1 = f[x0 + 1], b0 = f[x1], b1 = f[x1 + 1], t0 = ft[t], t1 = ft[t + 1];
                float r0 = a1 - b1, r1 = a0 + b0, r2 = r1 * t0 + r0 * t1, r3 = r1 * t1 - r0 * t0;
                r0 = (a1 + b1) * .5f;
                r1 = (a0 - b0) * .5f;
                f[w0] = r0 + r2;
                f[w1 - 2] = r0 - r2;
                f[w0 + 1] = r1 + r3;
                f[w1 - 1] = r3 - r1;
            }
        }
        float scale = 4f / n;
        for (int i = 0, t = trig + n2; i < n4; i++, t += 2)
        {
            float a = f[w + 2 * i], c = f[w + 2 * i + 1], t0 = ft[t], t1 = ft[t + 1];
            f[o + i] = (a * t0 + c * t1) * scale;
            f[o + n2 - 1 - i] = (a * t1 - c * t0) * scale;
        }
    }

    private const float Cos3 = .38268343236508977175f, Cos2 = .70710678118654752441f, Cos1 = .92387953251128675613f;

    // mdct_butterfly_32
    private static void Butterfly32(ArrayView<float> f, int x)
    {
        // each line of it: the difference of a pair with the one 16 floats on goes through a rotation to the lower place, the sum stays in the upper one
        for (int k = 14; k >= 0; k -= 2)
        {
            float l0 = f[x + k], l1 = f[x + k + 1], h0 = f[x + 16 + k], h1 = f[x + 17 + k], r0, r1;
            f[x + 16 + k] = h0 + l0;
            f[x + 17 + k] = h1 + l1;
            if (k == 14) { l0 = h0 - l0; l1 = h1 - l1; }
            else if (k == 12) { r0 = h0 - l0; r1 = h1 - l1; l0 = r0 * Cos1 - r1 * Cos3; l1 = r0 * Cos3 + r1 * Cos1; }
            else if (k == 10) { r0 = h0 - l0; r1 = h1 - l1; l0 = (r0 - r1) * Cos2; l1 = (r0 + r1) * Cos2; }
            else if (k == 8) { r0 = h0 - l0; r1 = h1 - l1; l0 = r0 * Cos3 - r1 * Cos1; l1 = r1 * Cos3 + r0 * Cos1; }
            else if (k == 6) { r0 = h0 - l0; r1 = l1 - h1; l0 = r1; l1 = r0; }
            else if (k == 4) { r0 = l0 - h0; r1 = l1 - h1; l0 = r1 * Cos1 + r0 * Cos3; l1 = r1 * Cos3 - r0 * Cos1; }
            else if (k == 2) { r0 = l0 - h0; r1 = l1 - h1; l0 = (r1 + r0) * Cos2; l1 = (r1 - r0) * Cos2; }
            else { r0 = l0 - h0; r1 = l1 - h1; l0 = r1 * Cos3 + r0 * Cos1; l1 = r1 * Cos1 - r0 * Cos3; }
            f[x + k] = l0;
            f[x + k + 1] = l1;
        }
        for (int half = x; half <= x + 16; half += 16)
        {
            // mdct_butterfly_16
            float a0 = f[half], a1 = f[half + 1], a2 = f[half + 2], a3 = f[half + 3], a4 = f[half + 4], a5 = f[half + 5], a6 = f[half + 6], a7 = f[half + 7];
            float b0 = f[half + 8], b1 = f[half + 9], b2 = f[half + 10], b3 = f[half + 11], b4 = f[half + 12], b5 = f[half + 13], b6 = f[half + 14], b7 = f[half + 15];
            float r0 = a1 - b1, r1 = a0 - b0;
            b0 += a0;
            b1 += a1;
            a0 = (r0 + r1) * Cos2;
            a1 = (r0 - r1) * Cos2;
            r0 = a3 - b3;
            r1 = b2 - a2;
            b2 += a2;
            b3 += a3;
            a2 = r0;
            a3 = r1;
            r0 = b4 - a4;
            r1 = b5 - a5;
            b4 += a4;
            b5 += a5;
            a4 = (r0 - r1) * Cos2;
            a5 = (r0 + r1) * Cos2;
            r0 = b6 - a6;
            r1 = b7 - a7;
            b6 += a6;
            b7 += a7;
            a6 = r0;
            a7 = r1;
            Butterfly8(f, half, a0, a1, a2, a3, a4, a5, a6, a7);
            Butterfly8(f, half + 8, b0, b1, b2, b3, b4, b5, b6, b7);
        }
    }

    // mdct_butterfly_8
    private static void Butterfly8(ArrayView<float> f, int x, float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7)
    {
        float r0 = x6 + x2, r1 = x6 - x2, r2 = x4 + x0, r3 = x4 - x0;
        f[x + 6] = r0 + r2;
        f[x + 4] = r0 - r2;
        r0 = x5 - x1;
        r2 = x7 - x3;
        f[x] = r1 + r0;
        f[x + 2] = r1 - r0;
        r0 = x5 + x1;
        r1 = x7 + x3;
        f[x + 3] = r2 + r3;
        f[x + 1] = r2 - r3;
        f[x + 7] = r1 + r0;
        f[x + 5] = r1 - r0;
    }

    // ---- the sound beyond its ends ----

    /// <summary>
    /// vorbis_lpc_from_data and vorbis_lpc_predict, a thread a channel: the sound goes on past one of its ends as <paramref name="order"/> samples before each predict it. The sound's samples are
    /// <paramref name="count"/> from <paramref name="from"/> on in the direction <paramref name="by"/> (-1: the prediction goes back in time), and <paramref name="more"/> are made after them.
    /// d: 2 x 33 doubles a channel.
    /// </summary>
    public static void ExtendKernel(Index1D index, ArrayView<int> it, ArrayView<float> pcm, ArrayView<double> d, int from, int by, int count, int more, int order)
    {
        int channel = index, at = channel * it[T.PcmStride] + from, aut = channel * 66, lpc = aut + 33;
        for (int j = 0; j <= order; j++)
        {
            double sum = 0;
            for (int i = j; i < count; i++) sum += (double)pcm[at + by * i] * pcm[at + by * (i - j)];
            d[aut + j] = sum;
        }
        double error = d[aut] * (1.0 + 1e-10), least = 1e-9 * d[aut] + 1e-10;
        int known = 0;
        for (; known < order && !(error < least); known++)
        {
            double r = -d[aut + known + 1];
            for (int j = 0; j < known; j++) r -= d[lpc + j] * d[aut + known - j];
            r /= error;
            d[lpc + known] = r;
            int half = known / 2;
            for (int j = 0; j < half; j++)
            {
                double low = d[lpc + j], high = d[lpc + known - 1 - j];
                d[lpc + j] = low + r * high;
                d[lpc + known - 1 - j] = high + r * low;
            }
            if ((known & 1) != 0) d[lpc + half] += d[lpc + half] * r;
            error *= 1.0 - r * r;
        }
        for (; known < order; known++) d[lpc + known] = 0;
        double damp = .99;
        for (int j = 0; j < order; j++)
        {
            d[lpc + j] *= damp;
            damp *= .99;
        }
        for (int i = count; i < count + more; i++)
        {
            float y = 0;
            for (int j = order; j > 0; j--) y -= pcm[at + by * (i - j)] * (float)d[lpc + j - 1];
            pcm[at + by * i] = y;
        }
    }

    /// <summary>A thread a sample: from the caller's interleaved samples to the encoder's channels.</summary>
    public static void TakeKernel(Index1D index, ArrayView<int> it, ArrayView<float> samples, ArrayView<float> pcm, int from, int to)
    {
        int n = index, channels = it[T.Channels], i = n / channels, c = n - i * channels;
        pcm[c * it[T.PcmStride] + to + i] = samples[from + n];
    }

    /// <summary>A thread a channel: samples and amplitudes move down by <paramref name="drop"/> samples, <paramref name="count"/> of them from there on. It goes upwards, so what it reads is still there.</summary>
    public static void MoveKernel(Index1D index, ArrayView<int> it, ArrayView<float> pcm, ArrayView<float> e, int drop, int count)
    {
        int channel = index, at = channel * it[T.PcmStride], steps = drop / Step, kept = StepsBefore + count / Step;
        for (int i = 0; i < count; i++) pcm[at + i] = pcm[at + drop + i];
        for (int band = 0; band < T.EnvelopeBands; band++)
        {
            int amp = it[T.EAmp] + (channel * T.EnvelopeBands + band) * (it[T.StepStride] + StepsBefore);
            for (int k = 0; k < kept; k++) e[amp + k] = e[amp + steps + k];
        }
    }

    // ---- the envelope (envelope.c _ve_amp) ----

    /// <summary>A thread for each step of 64 samples and channel, from <paramref name="first"/> on, the steps from <paramref name="start"/>: the energies of the lines 2 to 29 in dB / 2, and near DC.</summary>
    public static void EnvelopeSpectrumKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<float> pcm, ArrayView<float> e, int first, int start)
    {
        int slot = index, channels = it[T.Channels], n = first + slot, step = start + n / channels, c = n % channels, x = it[T.EScratch] + slot * 256;
        int from = c * it[T.PcmStride] + step * Step, window = it[T.EnvelopeF] + T.EfWindow, line = c * it[T.StepStride] + step;
        for (int i = 0; i < 128; i++) e[x + i] = pcm[from + i] * ft[window + i];
        Mdct(it, ft, e, T.Block + 2 * T.BlockStride, x, x + 128, x);
        float v0 = e[x], v1 = e[x + 1], v2 = e[x + 2];
        e[it[T.EDecay] + line] = (float)(v0 * v0 + .7 * v1 * v1 + .2 * v2 * v2);                          // in double from the second product on, as there
        for (int k = 0; k < T.EnergyLines; k++)
        {
            float re = e[x + 2 * (T.FirstEnergyLine + k)], im = e[x + 2 * (T.FirstEnergyLine + k) + 1];
            e[it[T.EEnergy] + line * T.EnergyLines + k] = ToDb(re * re + im * im) * .5f;
        }
    }

    /// <summary>A thread a channel, step by step: the sum of the last 15 steps near DC decides how low the higher lines may count. It starts anew every 15 steps, as there.
    /// Its state is behind the amplitudes.</summary>
    public static void NearDcKernel(Index1D index, ArrayView<int> it, ArrayView<float> e, int start, int end)
    {
        const int near = 15;
        int channel = index, state = it[T.EScratch] - (it[T.Channels] - channel) * NearDcFloats, line = it[T.EDecay] + channel * it[T.StepStride];
        float acc = e[state + near], partial = e[state + near + 1];
        int at = (int)e[state + near + 2];
        for (int step = start; step < end; step++)
        {
            float energy = e[line + step], decay;
            if (at == 0)
            {
                decay = acc = partial + energy;
                partial = energy;
            }
            else
            {
                decay = acc += energy;
                partial += energy;
            }
            acc -= e[state + at];
            e[state + at] = energy;
            at = at + 1 == near ? 0 : at + 1;
            e[line + step] = ToDb(decay * (1f / (near + 1))) * .5f - 15f;
        }
        e[state + near] = acc;
        e[state + near + 1] = partial;
        e[state + near + 2] = at;
    }

    public const int NearDcFloats = 18;

    /// <summary>A thread for each step and channel: the amplitudes of the seven bands.</summary>
    public static void EnvelopeBandsKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<float> e, int first, int start)
    {
        int channels = it[T.Channels], n = first + index, step = start + n / channels, c = n % channels, line = c * it[T.StepStride] + step, energy = it[T.EEnergy] + line * T.EnergyLines;
        int tables = it[T.EnvelopeF], amp = it[T.EAmp], stride = it[T.StepStride] + StepsBefore;
        float least = ft[tables + T.EfMinEnergy], decay = e[it[T.EDecay] + line];
        for (int i = 0; i < T.FirstEnergyLine; i++) decay -= 8f;
        // the lines are lifted to the decay, which falls by 8 dB a line; the bands overlap, so it is done once for all
        for (int k = 0; k < T.EnergyLines; k++, decay -= 8f)
        {
            float v = e[energy + k];
            if (v < decay) v = decay;
            if (v < least) v = least;
            e[energy + k] = v;
        }
        for (int band = 0; band < T.EnvelopeBands; band++)
        {
            int begin = band == 0 ? 2 : band == 1 ? 4 : band == 2 ? 6 : band == 3 ? 9 : band == 4 ? 13 : band == 5 ? 17 : 22, lines = band == 0 ? 4 : band == 1 ? 5 : band == 2 ? 6 : 8;
            float acc = 0;
            for (int i = 0; i < lines; i++) acc += e[energy + begin - T.FirstEnergyLine + i] * ft[tables + T.EfBands + band * 8 + i];
            e[amp + (c * T.EnvelopeBands + band) * stride + StepsBefore + step] = acc * ft[tables + T.EfTotals + band];
        }
    }

    /// <summary>
    /// A thread a step: whether the sound rises or falls there. How many steps before it are looked at, 2 to 12, depends on when it last rose, which only Cut knows: here is the answer for each
    /// of the eleven, two bits (1: it rises, 2: it falls).
    /// </summary>
    public static void TriggersKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<float> e, ArrayView<int> b, int start)
    {
        int step = start + index, channels = it[T.Channels], tables = it[T.EnvelopeF], stride = it[T.StepStride] + StepsBefore, found = 0;
        float penalty = ft[tables + T.EfPenalty];
        for (int c = 0; c < channels; c++)
            for (int band = 0; band < T.EnvelopeBands; band++)
            {
                int at = it[T.EAmp] + (c * T.EnvelopeBands + band) * stride + StepsBefore + step;
                float now = e[at], before = e[at - 1], rise = ft[tables + T.EfPre + band], fall = ft[tables + T.EfPost + band];
                float postMax = now > before ? now : before, postMin = now < before ? now : before, preMax = -99999f, preMin = 99999f;
                for (int s = 1; s <= MaxStretch; s++)
                {
                    float v = e[at - 1 - s];
                    if (v > preMax) preMax = v;
                    if (v < preMin) preMin = v;
                    if (s < MinStretch) continue;
                    float p = penalty - (s - MinStretch);
                    if (p < 0f) p = 0f;
                    int bits = (postMax - preMax > rise + p ? 1 : 0) | (postMin - preMin < fall - p ? 2 : 0);
                    found |= bits << 2 * (s - MinStretch);
                }
            }
        b[it[T.BTriggers] + step] = found;
    }

    // ---- the cut into blocks (envelope.c _ve_envelope_search, _ve_envelope_mark; block.c vorbis_analysis_blockout) ----

    /// <summary>
    /// One thread. The samples up to <paramref name="have"/> are there; <paramref name="complete"/>: no more will come. Once it has starved then, the host predicts the samples after the end and
    /// calls again with <paramref name="end"/>, where the sound ends (else 0). Afterwards the state and the marks are relative to the samples from SDrop on; the records are not.
    /// </summary>
    public static void CutKernel(Index1D index, ArrayView<int> it, ArrayView<int> b, int have, int complete, int end)
    {
        int n0 = it[T.Block + T.BlockN], n1 = it[T.Block + T.BlockStride + T.BlockN], marks = it[T.BMarks], triggers = it[T.BTriggers], records = it[T.BRecords];
        int mostBlocks = it[T.MaxBlocks], mostLines = it[T.Lines];
        int previous = b[SPreviousLong], isLong = b[SLong], stretch = b[SStretch], cursor = b[SCursor], mark = b[SMark], steps = b[SSteps], arrived = b[SArrived], eof = b[SEof];
        int origin = 0, count = 0, lines = 0, why = Starved;
        if (end > 0)
        {
            eof = end;
            arrived = have;
        }
        bool run = eof >= 0;
        if (!run) why = Finished;
        while (run)
        {
            int centre = origin + n1 / 2, size = isLong != 0 ? n1 : n0;
            if (count == mostBlocks || lines + size / 2 > mostLines)
            {
                why = Full;
                break;
            }

            // the marks of the steps that have arrived
            int last = arrived / Step - 4;
            for (; steps < last; steps++)
            {
                stretch = stretch + 1 > 2 * MaxStretch ? 2 * MaxStretch : stretch + 1;
                int looks = stretch / 2 > MinStretch ? stretch / 2 : MinStretch, trigger = b[triggers + steps] >> 2 * (looks - MinStretch) & 3;
                b[marks + steps + 2] = 0;
                if ((trigger & 1) != 0)
                {
                    b[marks + steps] = 1;
                    b[marks + steps + 1] = 1;
                    stretch = -1;
                }
                if ((trigger & 2) != 0)
                {
                    b[marks + steps] = 1;
                    if (steps > 0) b[marks + steps - 1] = 1;
                }
            }

            // the size of the next block: -1 if that is still open
            int next = -1, test = centre + size / 4 + n1 / 2 + n0 / 4;
            for (int j = cursor; j < (steps - 1) * Step; j += Step)
            {
                if (j >= test)
                {
                    next = 1;
                    break;
                }
                cursor = j;
                if (b[marks + j / Step] != 0 && j > centre)
                {
                    mark = j;
                    next = 0;
                    break;
                }
            }
            bool open = next < 0 && eof == 0;
            if (next < 0 || n0 == n1) next = 0;
            int nextSize = next != 0 ? n1 : n0, nextCentre = centre + size / 4 + nextSize / 4;
            if (open || arrived < nextCentre + nextSize / 2)
            {
                // the next piece
                if (eof == 0 && arrived + Piece <= have) arrived += Piece;
                else if (eof == 0 && complete != 0 && arrived < have) arrived = have;
                else run = false;
                continue;
            }

            int kind = previous != 0 && next != 0 ? 3 : 2;
            if (isLong == 0)
            {
                int begin = centre - n0 / 2, stop = centre + n0 / 2;
                bool marked = mark >= begin && mark < stop;
                for (int i = begin / Step; i < stop / Step; i++) marked |= b[marks + i] != 0;
                kind = marked ? 0 : 1;
            }
            int record = records + count * RecordInts, advance = 0, flags = isLong | previous << 1 | next << 2 | kind << 3;
            if (eof != 0 && centre >= eof)
            {
                flags |= 32;
                eof = -1;
                why = Finished;
                run = false;
            }
            else
            {
                advance = nextCentre - centre;
                origin += advance;
                if (eof != 0 && nextCentre >= eof) advance -= nextCentre - eof;
                previous = isLong;
                isLong = next;
            }
            b[record + RStart] = centre - size / 2;
            b[record + RFlags] = flags;
            b[record + RLines] = lines;
            b[record + RAdvance] = advance;
            lines += size / 2;
            count++;
        }

        // everything moves down
        int gone = origin / Step, kept = have / Step - gone;
        for (int i = 0; i < steps + 2 - gone; i++) b[marks + i] = b[marks + gone + i];
        for (int i = 0; i < kept; i++) b[triggers + i] = b[triggers + gone + i];
        b[SBlocks] = count;
        b[SLines] = lines;
        b[SEnd] = why;
        b[SDrop] = origin;
        b[SPreviousLong] = previous;
        b[SLong] = isLong;
        b[SStretch] = stretch;
        b[SCursor] = cursor - origin;
        b[SMark] = mark >= origin ? mark - origin : -1;
        b[SSteps] = steps - gone;
        b[SArrived] = arrived - origin;
        b[SEof] = eof > 0 ? eof - origin : eof;
    }
}

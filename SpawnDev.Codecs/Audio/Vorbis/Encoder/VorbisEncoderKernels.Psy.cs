// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The first half of libvorbis's mapping0_forward (BSD-3-Clause), a thread for a block and channel: the windowed samples to the MDCT's lines and to the levels of a real FFT (smallft.c), and what
// the ear does not hear beside them (psy.c): the noise mask, the tone mask, and both together as the curve that the floor has to follow.

using ILGPU;
using T = SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderTab;

namespace SpawnDev.Codecs.Audio.Vorbis;

internal static partial class VorbisEncoderKernels
{
    // Where a thread's lines start in every section of f and q
    private static int LinesOf(ArrayView<int> it, ArrayView<int> b, int record, int channel)
        => b[record + RLines] * it[T.Channels] + channel * (it[T.Block + (b[record + RFlags] & 1) * T.BlockStride + T.BlockN] >> 1);

    /// <summary>Threads: blocks x channels, from <paramref name="first"/> on. Window, MDCT, FFT; the levels in dB of both, and the FFT's loudest one.</summary>
    public static void TransformKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<float> pcm, ArrayView<float> f, int first)
    {
        int slot = index, n = first + slot, channels = it[T.Channels], block = n / channels, c = n - block * channels, record = it[T.BRecords] + block * RecordInts, flags = b[record + RFlags];
        int isLong = flags & 1, previous = isLong & flags >> 1, next = isLong & flags >> 2, size = T.Block + isLong * T.BlockStride, left = T.Block + previous * T.BlockStride,
            right = T.Block + next * T.BlockStride;
        int bn = it[size + T.BlockN], half = bn >> 1, lines = it[T.Lines] * channels, at = LinesOf(it, b, record, c), x = it[T.FScratch] + slot * it[T.FScratchStride], w = x + bn;

        // _vorbis_apply_window
        {
            int ln = it[left + T.BlockN], rn = it[right + T.BlockN], leftWindow = it[left + T.BlockWindow], rightWindow = it[right + T.BlockWindow];
            int leftBegin = bn / 4 - ln / 4, leftEnd = leftBegin + ln / 2, rightBegin = half + bn / 4 - rn / 4, rightEnd = rightBegin + rn / 2, from = c * it[T.PcmStride] + b[record + RStart];
            for (int i = 0; i < bn; i++)
            {
                float v = 0;
                if (i >= leftBegin && i < rightEnd)
                {
                    v = pcm[from + i];
                    if (i < leftEnd) v *= ft[leftWindow + i - leftBegin];
                    else if (i >= rightBegin) v *= ft[rightWindow + rightEnd - 1 - i];
                }
                f[x + i] = v;
            }
        }
        Mdct(it, ft, f, size, x, w, FMdct * lines + at);
        int r = Fft(it, ft, f, size, x, w);

        float scale = Plus345(ToDb(4f / bn)), loudest = Plus345(scale + ToDb(f[r]));
        f[FLogFft * lines + at] = loudest;
        for (int i = 1; i < half; i++)
        {
            float re = f[r + 2 * i - 1], im = f[r + 2 * i], level = Plus345(scale + .5f * ToDb(re * re + im * im));
            f[FLogFft * lines + at + i] = level;
            if (level > loudest) loudest = level;
        }
        f[it[T.FAmp] + n] = loudest > 0f ? 0f : loudest;
        for (int i = 0; i < half; i++) f[FLogMdct * lines + at + i] = Plus345(ToDb(f[FMdct * lines + at + i]));
    }

    // drftf1 for a power of two: the real FFT of the n floats at x, with n more at w. Returns which of the two has the result: the sum, then real and imaginary part of each line, at last the
    // real part of the highest.
    private static int Fft(ArrayView<int> it, ArrayView<float> ft, ArrayView<float> f, int block, int x, int w)
    {
        int n = it[block + T.BlockN], log2 = it[block + T.BlockLog2], twiddles = it[block + T.BlockTwiddle], l2 = n, iw = n;
        while (l2 > 1)
        {
            int ip = l2 == 2 ? 2 : 4, l1 = l2 / ip, ido = n / l2;
            iw -= (ip - 1) * ido;
            if (ip == 4) Radix4(ft, f, ido, l1, x, w, twiddles + iw - 1);
            else Radix2(ft, f, ido, l1, x, w, twiddles + iw - 1);
            (x, w) = (w, x);
            l2 = l1;
        }
        return x;
    }

    // dradf2
    private static void Radix2(ArrayView<float> ft, ArrayView<float> f, int ido, int l1, int cc, int ch, int wa)
    {
        int t0 = l1 * ido;
        for (int k = 0; k < l1; k++)
        {
            int t1 = cc + k * ido, t2 = t1 + t0, to = ch + 2 * k * ido;
            f[to] = f[t1] + f[t2];
            f[to + 2 * ido - 1] = f[t1] - f[t2];
            for (int i = 2; i < ido; i += 2)
            {
                float w0 = ft[wa + i - 2], w1 = ft[wa + i - 1], re = f[t2 + i - 1], im = f[t2 + i], tr2 = w0 * re + w1 * im, ti2 = w0 * im - w1 * re, a = f[t1 + i], c = f[t1 + i - 1];
                int mirrored = to + 2 * ido - i;
                f[to + i] = a + ti2;
                f[mirrored] = ti2 - a;
                f[to + i - 1] = c + tr2;
                f[mirrored - 1] = c - tr2;
            }
            if ((ido & 1) == 0)
            {
                f[to + ido] = -f[t2 + ido - 1];
                f[to + ido - 1] = f[t1 + ido - 1];
            }
        }
    }

    // dradf4
    private static void Radix4(ArrayView<float> ft, ArrayView<float> f, int ido, int l1, int cc, int ch, int wa)
    {
        const float root = .70710678118654752f;
        int t0 = l1 * ido, wa2 = wa + ido, wa3 = wa2 + ido;
        for (int k = 0; k < l1; k++)
        {
            int c0 = cc + k * ido, c1 = c0 + t0, c2 = c1 + t0, c3 = c2 + t0, to = ch + 4 * k * ido, middle = to + 2 * ido;
            {
                float a = f[c0], b = f[c1], c = f[c2], d = f[c3], tr1 = b + d, tr2 = a + c;
                f[to] = tr1 + tr2;
                f[to + 4 * ido - 1] = tr2 - tr1;
                f[middle - 1] = a - c;
                f[middle] = d - b;
            }
            for (int i = 2; i < ido; i += 2)
            {
                float w0 = ft[wa + i - 2], w1 = ft[wa + i - 1], re = f[c1 + i - 1], im = f[c1 + i], cr2 = w0 * re + w1 * im, ci2 = w0 * im - w1 * re;
                w0 = ft[wa2 + i - 2];
                w1 = ft[wa2 + i - 1];
                re = f[c2 + i - 1];
                im = f[c2 + i];
                float cr3 = w0 * re + w1 * im, ci3 = w0 * im - w1 * re;
                w0 = ft[wa3 + i - 2];
                w1 = ft[wa3 + i - 1];
                re = f[c3 + i - 1];
                im = f[c3 + i];
                float cr4 = w0 * re + w1 * im, ci4 = w0 * im - w1 * re;
                float tr1 = cr2 + cr4, tr4 = cr4 - cr2, ti1 = ci2 + ci4, ti4 = ci2 - ci4;
                re = f[c0 + i - 1];
                im = f[c0 + i];
                float ti2 = im + ci3, ti3 = im - ci3, tr2 = re + cr3, tr3 = re - cr3;
                int up = to + i, down = middle - i, up2 = up + 2 * ido, down2 = down + 2 * ido;
                f[up - 1] = tr1 + tr2;
                f[up] = ti1 + ti2;
                f[down - 1] = tr3 - ti4;
                f[down] = tr4 - ti3;
                f[up2 - 1] = ti4 + tr3;
                f[up2] = tr4 + ti3;
                f[down2 - 1] = tr2 - tr1;
                f[down2] = ti1 - ti2;
            }
            if ((ido & 1) == 0)
            {
                float a = f[c0 + ido - 1], b = f[c1 + ido - 1], c = f[c2 + ido - 1], d = f[c3 + ido - 1], ti1 = -root * (b + d), tr1 = root * (b - d);
                f[to + ido - 1] = tr1 + a;
                f[to + 3 * ido - 1] = a - tr1;
                f[to + ido] = ti1 - c;
                f[to + 3 * ido] = ti1 + c;
            }
        }
    }

    /// <summary>One thread, block after block: the loudest level so far, which falls by 6 dB a second (_vp_ampmax_decay). Its state is the first two floats.</summary>
    public static void PeaksKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<float> f)
    {
        int channels = it[T.Channels], blocks = b[SBlocks], peaks = it[T.FPeak];
        float rate = ft[it[T.BitrateF] + T.BfRate], all = f[peaks], last = f[peaks + 1];
        for (int k = 0; k < blocks; k++)
        {
            int half = it[T.Block + (b[it[T.BRecords] + k * RecordInts + RFlags] & 1) * T.BlockStride + T.BlockN] >> 1;
            if (last > all) all = last;
            all += half / rate * -6f;
            if (all < -9999f) all = -9999f;
            last = all;
            for (int c = 0; c < channels; c++)
            {
                float level = f[it[T.FAmp] + k * channels + c];
                if (level > last) last = level;
            }
            f[peaks + 2 + k] = last;
        }
        f[peaks] = all;
        f[peaks + 1] = last;
    }

    /// <summary>Threads: blocks x channels. _vp_noisemask: a line through the levels around each line, twice, the second time through what is above the first.</summary>
    public static void NoiseKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<float> f, int first)
    {
        int slot = index, i0 = first + slot, channels = it[T.Channels], block = i0 / channels, record = it[T.BRecords] + block * RecordInts, flags = b[record + RFlags];
        int psy = T.Psy + (flags >> 3 & 3) * T.PsyStride, n = it[T.Block + (flags & 1) * T.BlockStride + T.BlockN] >> 1, lines = it[T.Lines] * channels, at = LinesOf(it, b, record, i0 - block * channels);
        int level = FLogMdct * lines + at, mask = FNoise * lines + at, sumN = it[T.FScratch] + slot * it[T.FScratchStride], sumX = sumN + n, sumXx = sumX + n, sumY = sumXx + n, sumXy = sumY + n,
            work = sumXy + n, bark = it[psy + T.PsyBark], compand = it[psy + T.PsyFloats] + T.PfCompand;
        for (int pass = 0; pass < 2; pass++)
        {
            // bark_noise_hybridmp
            int from = pass == 0 ? level : work, fixedWindow = pass == 0 ? -1 : it[psy + T.PsyWindowFixed];
            float offset = pass == 0 ? 140f : 0f, tN = 0, tX = 0, tXx = 0, tY = 0, tXy = 0;
            for (int i = 0; i < n; i++)
            {
                float y = f[from + i] + offset, x = i;
                if (y < 1f) y = 1f;
                float w = i == 0 ? y * y * .5f : y * y;
                tN += w;
                if (i == 0) tX += w;
                else
                {
                    tX += w * x;
                    tXx += w * x * x;
                }
                tY += w * y;
                if (i != 0) tXy += w * x * y;
                f[sumN + i] = tN;
                f[sumX + i] = tX;
                f[sumXx + i] = tXx;
                f[sumY + i] = tY;
                f[sumXy + i] = tXy;
            }
            // The window goes past the lowest line at first (its lower part is mirrored there), then it is within the lines, and at the end the last line fit goes on. The second time through
            // is with a window of a fixed width, and only lowers the mask.
            float a = 0, s = 0, d = 1;
            for (int way = 0; way < 2; way++)
            {
                if (way == 1 && fixedWindow <= 0) break;
                int phase = 0;
                for (int i = 0; i < n; i++)
                {
                    int lo, hi;
                    if (way == 0)
                    {
                        int window = it[bark + i];
                        lo = window >> 16;
                        hi = window & 0xffff;
                    }
                    else
                    {
                        hi = i + fixedWindow / 2;
                        lo = hi - fixedWindow;
                    }
                    if (phase == 0 && (lo >= 0 || (way == 0 && -lo >= n) || hi >= n)) phase = 1;
                    if (phase == 1 && (lo < 0 || (way == 0 && lo >= n) || hi >= n)) phase = 2;
                    if (phase < 2)
                    {
                        int low = phase == 0 ? -lo : lo;
                        float sign = phase == 0 ? 1f : -1f;
                        // the sums of odd powers change their sign in the mirror, the others are added there
                        tN = f[sumN + hi] + sign * f[sumN + low];
                        tX = f[sumX + hi] - f[sumX + low];
                        tXx = f[sumXx + hi] + sign * f[sumXx + low];
                        tY = f[sumY + hi] + sign * f[sumY + low];
                        tXy = f[sumXy + hi] - f[sumXy + low];
                        a = tY * tXx - tX * tXy;
                        s = tN * tXy - tX * tY;
                        d = tN * tXx - tX * tX;
                    }
                    float r = (a + i * s) / d;
                    if (way == 0)
                    {
                        if (r < 0f) r = 0f;
                        f[mask + i] = r - offset;
                    }
                    else if (r - offset < f[mask + i]) f[mask + i] = r - offset;
                }
            }
            // after the first pass: what is above it; after the second: that line again, and more by how far it is below the sound
            for (int i = 0; i < n; i++)
            {
                float v = f[level + i];
                if (pass == 0) f[work + i] = v - f[mask + i];
                else
                {
                    float below = f[mask + i];
                    int dB = below > 0f ? below >= 39f ? 39 : (int)below : 0;
                    if (below > 0f && dB < 39 && below - dB >= .5f) dB++;              // (int)(below + .5) with the sum in double
                    f[mask + i] = v - f[work + i] + ft[compand + dB];
                }
            }
        }
    }

    /// <summary>Threads: blocks x channels. _vp_tonemask: every peak of the FFT masks what is around it by a curve for its level and place, over the threshold of hearing.</summary>
    public static void ToneKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<float> f, int first)
    {
        const float none = -9999f;
        int slot = index, i0 = first + slot, channels = it[T.Channels], block = i0 / channels, record = it[T.BRecords] + block * RecordInts, flags = b[record + RFlags];
        int psy = T.Psy + (flags >> 3 & 3) * T.PsyStride, n = it[T.Block + (flags & 1) * T.BlockStride + T.BlockN] >> 1, lines = it[T.Lines] * channels, at = LinesOf(it, b, record, i0 - block * channels);
        int level = FLogFft * lines + at, mask = FTone * lines + at, floats = it[psy + T.PsyFloats], octave = it[psy + T.PsyOctave], firstOc = it[psy + T.PsyFirstOc], total = it[psy + T.PsyOctaveLines],
            shift = it[psy + T.PsyShiftOc], by = it[psy + T.PsyEighthLines];
        int seed = it[T.FScratch] + slot * it[T.FScratchStride], places = seed + total, amps = places + total;

        for (int i = 0; i < total; i++) f[seed + i] = none;
        float att = f[it[T.FAmp] + i0] + ft[floats + T.PfAthAdjAtt], limit = ft[floats + T.PfAthMaxAtt];
        if (att < limit) att = limit;
        for (int i = 0; i < n; i++) f[mask + i] = ft[floats + T.PfAth + i] + att;

        // seed_loop: the lines of an eighth of an octave together
        float boost = ft[floats + T.PfMaxCurveDb] - f[it[T.FPeak] + 2 + block];
        for (int i = 0; i < n; i++)
        {
            float max = f[level + i];
            int oc = it[octave + i];
            while (i + 1 < n && it[octave + i + 1] == oc)
            {
                i++;
                float v = f[level + i];
                if (v > max) max = v;
            }
            if (!(max + 6f > f[mask + i])) continue;
            int band = oc >> shift;
            if (band >= VorbisEncoderSetup.Bands) band = VorbisEncoderSetup.Bands - 1;
            if (band < 0) band = 0;
            // seed_curve. The product's float is never a whole number above the double one's, for any level from 30 dB on
            int choice = (int)((max + boost - 30f) * .1f);
            if (choice < 0) choice = 0;
            if (choice > T.Levels - 1) choice = T.Levels - 1;
            int curve = floats + T.PfCurves + (band * T.Levels + choice) * T.CurveStride, post = (int)ft[curve], end = (int)ft[curve + 1];
            for (int to = oc - firstOc + (post - 16) * by - (by >> 1); post < end && to < total; post++, to += by)
                if (to > 0)
                {
                    float v = max + ft[curve + 2 + post];
                    if (f[seed + to] < v) f[seed + to] = v;
                }
        }

        // seed_chase: each seed holds for an eighth of an octave, unless a higher one comes before
        int stack = 0;
        for (int i = 0; i < total; i++)
        {
            float v = f[seed + i];
            while (stack > 1 && !(v < f[amps + stack - 1]) && i < (int)f[places + stack - 1] + by && f[amps + stack - 1] <= f[amps + stack - 2] && i < (int)f[places + stack - 2] + by) stack--;
            f[places + stack] = i;
            f[amps + stack] = v;
            stack++;
        }
        for (int i = 0, to = 0; i < stack; i++)
        {
            float v = f[amps + i];
            int end = i < stack - 1 && f[amps + i + 1] > v ? (int)f[places + i + 1] : (int)f[places + i] + by + 1;
            if (end > total) end = total;
            for (; to < end; to++) f[seed + to] = v;
        }

        // max_seeds: from the eighths of octaves back to lines
        {
            int line = 0, pos = it[octave] - firstOc - (by >> 1);
            float most = ft[floats + T.PfToneAbsLimit], least;
            while (line + 1 < n)
            {
                least = f[seed + pos];
                int end = (it[octave + line] + it[octave + line + 1] >> 1) - firstOc;
                if (least > most) least = most;
                while (pos + 1 <= end)
                {
                    pos++;
                    float v = f[seed + pos];
                    if ((v > none && v < least) || least == none) least = v;
                }
                end = pos + firstOc;
                for (; line < n && it[octave + line] <= end; line++)
                    if (f[mask + line] < least) f[mask + line] = least;
            }
            least = f[seed + total - 1];
            for (; line < n; line++)
                if (f[mask + line] < least) f[mask + line] = least;
        }
    }

    /// <summary>
    /// Threads: blocks x channels x curves. _vp_offset_and_mix: the louder of both masks. With a held bitrate there are three curves, for few, middle and many bits. The middle one also makes
    /// the lines a little quieter where noise masks them.
    /// </summary>
    public static void MixKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<float> f, int first)
    {
        int i0 = first + index, curves = it[T.MaskCurves], channels = it[T.Channels], curve = i0 % curves, k = i0 / curves, block = k / channels, record = it[T.BRecords] + block * RecordInts;
        int flags = b[record + RFlags], psy = T.Psy + (flags >> 3 & 3) * T.PsyStride, n = it[T.Block + (flags & 1) * T.BlockStride + T.BlockN] >> 1, lines = it[T.Lines] * channels;
        int at = LinesOf(it, b, record, k - block * channels), select = curves == 1 ? 1 : curve, floats = it[psy + T.PsyFloats], offset = floats + T.PfAth + (1 + select) * n;
        float toneAtt = ft[floats + T.PfToneMasterAtt + select], most = ft[floats + T.PfNoiseMaxSupp];
        for (int i = 0; i < n; i++)
        {
            float v = f[FNoise * lines + at + i] + ft[offset + i], tone = f[FTone * lines + at + i] + toneAtt;
            if (v > most) v = most;
            f[(FMask + curve) * lines + at + i] = v > tone ? v : tone;
            if (select != 1) continue;

            // 1 - (v - corner) * .005 * mix in double there. The product of the float v - corner with the slope in two floats, its error by Dekker's halves, and the error of the difference.
            const float corner = -17.2f;
            v -= f[FLogMdct * lines + at + i];
            int slope = floats + T.PfMix + (v > corner ? 0 : 4);
            float d = v - corner, high = ft[slope], big = 4097f * d, d1 = big - (big - d), d2 = d - d1, h1 = ft[slope + 2], h2 = ft[slope + 3];
            float p = d * high, error = ((d1 * h1 - p) + d1 * h2 + d2 * h1) + d2 * h2, s = 1f - p, rest = 1f - s - p, de = s + (rest - (error + d * ft[slope + 1]));
            if (v > corner && de < 0f) de = 0.0001f;
            f[FMdct * lines + at + i] *= de;
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// libvorbis's floor 1 (floor1.c, BSD-3-Clause): the curve of the masks as straight lines between a few posts, and those posts as the numbers that a packet has of them.

using ILGPU;
using T = SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderTab;

namespace SpawnDev.Codecs.Audio.Vorbis;

internal static partial class VorbisEncoderKernels
{
    // What a fit needs of a segment between two posts (lsfit_acc): the sums over the lines whose sound is above the mask, and over the others
    private const int AXa = 0, AYa = 1, AX2a = 2, AY2a = 3, AXya = 4, AAn = 5, AXb = 6, AYb = 7, AX2b = 8, AY2b = 9, AXyb = 10, ABn = 11, FitInts = 12;
    /// <summary>The ints of working memory that a thread of <see cref="FitKernel"/> takes: 65 segments, and five values for each of the 65 posts.</summary>
    public const int FitScratch = 65 * FitInts + 5 * 65;

    // vorbis_dBquant
    private static int DbQuant(float x)
    {
        int i = (int)(x * 7.3142857f + 1023.5f);
        return i > 1023 ? 1023 : i < 0 ? 0 : i;
    }

    // render_point
    private static int Point(int x0, int x1, int y0, int y1, int x)
    {
        y0 &= 0x7fff;
        y1 &= 0x7fff;
        int dy = y1 - y0, off = (dy < 0 ? -dy : dy) * (x - x0) / (x1 - x0);
        return dy < 0 ? y0 - off : y0 + off;
    }

    // post_Y
    private static int PostY(int a, int b) => a < 0 ? b : b < 0 ? a : a + b >> 1;

    // rint of a double, limited to what a post can be
    private static int RoundPost(double v)
    {
        if (!(v > 0.0)) return 0;
        if (v >= 1023.0) return 1023;
        int whole = (int)v;
        double rest = v - whole;
        return rest > .5 || (rest == .5 && (whole & 1) != 0) ? whole + 1 : whole;
    }

    /// <summary>Threads: blocks x channels x curves. floor1_fit: q[QPosts + 66 x thread] gets whether there is a curve, and its posts; 0x8000 marks one that lies where the line goes anyway.</summary>
    public static void FitKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<float> f, ArrayView<int> q, int first)
    {
        int slot = index, i0 = first + slot, curves = it[T.MaskCurves], channels = it[T.Channels], curve = i0 % curves, k0 = i0 / curves, block = k0 / channels, c = k0 - block * channels;
        int record = it[T.BRecords] + block * RecordInts, flags = b[record + RFlags], lines = it[T.Lines] * channels, at = LinesOf(it, b, record, c), map = it[T.Block + (flags & 1) * T.BlockStride + T.BlockMapping];
        int floor = it[T.Floors] + it[map + T.MapFloor + it[map + T.MapMux + c]] * T.FloorInts, n = it[floor + T.FloorN], posts = it[floor + T.FloorPosts], floats = it[floor + T.FloorFloats];
        int sound = FLogMdct * lines + at, mask = (FMask + curve) * lines + at, to = it[T.QPosts] + i0 * PostStride;
        int fits = it[T.QScratch] + slot * it[T.QScratchStride], low = fits + 65 * FitInts, high = low + 65, before = high + 65, after = before + 65, seen = after + 65;
        float atten = ft[floats + T.FfAtten], maxOver = ft[floats + T.FfMaxOver], maxUnder = ft[floats + T.FfMaxUnder], maxErr = ft[floats + T.FfMaxErr], weightOf = ft[floats + T.FfWeight];

        // accumulate_fit
        int heard = 0;
        for (int s = 0; s < posts - 1; s++)
        {
            int xa = 0, ya = 0, x2a = 0, y2a = 0, xya = 0, na = 0, xb = 0, yb = 0, x2b = 0, y2b = 0, xyb = 0, nb = 0, end = it[floor + T.FloorSorted + s + 1];
            if (end >= n) end = n - 1;
            for (int i = it[floor + T.FloorSorted + s]; i <= end; i++)
            {
                float m = f[mask + i];
                int v = DbQuant(m);
                if (v == 0) continue;
                if (f[sound + i] + atten >= m)
                {
                    xa += i;
                    ya += v;
                    x2a += i * i;
                    y2a += v * v;
                    xya += i * v;
                    na++;
                }
                else
                {
                    xb += i;
                    yb += v;
                    x2b += i * i;
                    y2b += v * v;
                    xyb += i * v;
                    nb++;
                }
            }
            int fit = fits + s * FitInts;
            q[fit + AXa] = xa;
            q[fit + AYa] = ya;
            q[fit + AX2a] = x2a;
            q[fit + AY2a] = y2a;
            q[fit + AXya] = xya;
            q[fit + AAn] = na;
            q[fit + AXb] = xb;
            q[fit + AYb] = yb;
            q[fit + AX2b] = x2b;
            q[fit + AY2b] = y2b;
            q[fit + AXyb] = xyb;
            q[fit + ABn] = nb;
            heard += na;
        }
        q[to] = heard != 0 ? 1 : 0;
        if (heard == 0) return;

        for (int i = 0; i < posts; i++)
        {
            q[low + i] = -200;
            q[high + i] = -200;
            q[before + i] = 0;
            q[after + i] = 1;
            q[seen + i] = -1;
        }
        // The first line is through everything (i = 1); then each post may part the line that it is on into two, if that line is too far from the mask
        for (int i = 1; i < posts; i++)
        {
            int middle = it[floor + T.FloorReverse + i], ln = 0, hn = 1, lowest = 0, highest = posts - 1, ly = 0, hy = 0;
            bool part = true;
            if (i > 1)
            {
                ln = q[before + middle];
                hn = q[after + middle];
                if (q[seen + ln] == hn) continue;
                q[seen + ln] = hn;
                lowest = it[floor + T.FloorReverse + ln];
                highest = it[floor + T.FloorReverse + hn];
                ly = PostY(q[low + ln], q[high + ln]);
                hy = PostY(q[low + hn], q[high + hn]);

                // inspect_error
                int x0 = it[floor + T.FloorPost + ln], x1 = it[floor + T.FloorPost + hn], dy = hy - ly, adx = x1 - x0, slope = dy / adx, sy = dy < 0 ? slope - 1 : slope + 1;
                int ady = (dy < 0 ? -dy : dy) - (slope < 0 ? -slope : slope) * adx, y = ly, err = 0, mse = 0;
                bool bad = false;
                for (int x = x0; x < x1; x++)
                {
                    if (x > x0)
                    {
                        err += ady;
                        if (err >= adx)
                        {
                            err -= adx;
                            y += sy;
                        }
                        else y += slope;
                    }
                    float m = f[mask + x];
                    int v = DbQuant(m);
                    mse += (y - v) * (y - v);
                    if (f[sound + x] + atten >= m && (v != 0 || x == x0) && (y + maxOver < v || y - maxUnder > v))
                    {
                        bad = true;
                        break;
                    }
                }
                part = bad || (!(maxOver * maxOver / adx > maxErr) && !(maxUnder * maxUnder / adx > maxErr) && mse / adx > maxErr);
            }
            if (!part) continue;

            // fit_line over the segments of one side, then of the other; for the first line there is only one
            int l0 = 0, l1 = 0, h0 = 0, h1 = 0;
            bool none0 = false, none1 = false;
            for (int side = 0; side < 2; side++)
            {
                if (i == 1 && side == 1) break;
                int from = side == 0 ? lowest : middle, until = side == 0 && i > 1 ? middle : highest;
                double xb = 0, yb = 0, x2b = 0, y2b = 0, xyb = 0, bn = 0;
                for (int s = from; s < until; s++)
                {
                    int fit = fits + s * FitInts, an = q[fit + AAn], other = q[fit + ABn];
                    double weight = (other + an) * weightOf / (an + 1) + 1.0;
                    xb += q[fit + AXb] + q[fit + AXa] * weight;
                    yb += q[fit + AYb] + q[fit + AYa] * weight;
                    x2b += q[fit + AX2b] + q[fit + AX2a] * weight;
                    xyb += q[fit + AXyb] + q[fit + AXya] * weight;
                    bn += other + an * weight;
                }
                double denominator = bn * x2b - xb * xb;
                int y0 = 0, y1 = 0;
                bool none = !(denominator > 0.0);
                if (!none)
                {
                    double a = (yb * x2b - xyb * xb) / denominator, s = (bn * xyb - xb * yb) / denominator;
                    y0 = RoundPost(a + s * it[floor + T.FloorSorted + from]);
                    y1 = RoundPost(a + s * it[floor + T.FloorSorted + until]);
                }
                if (side == 0) { l0 = y0; l1 = y1; none0 = none; }
                else { h0 = y0; h1 = y1; none1 = none; }
            }
            if (i == 1)
            {
                q[low] = l0;
                q[high] = l0;
                q[low + 1] = l1;
                q[high + 1] = l1;
                continue;
            }
            if (none0)
            {
                l0 = ly;
                l1 = h0;
            }
            if (none1)
            {
                h0 = l1;
                h1 = hy;
            }
            if (none0 && none1) continue;
            q[high + ln] = l0;
            if (ln == 0) q[low + ln] = l0;
            q[low + i] = l1;
            q[high + i] = h0;
            q[low + hn] = h1;
            if (hn == 1) q[high + hn] = h1;
            if (l1 < 0 && h0 < 0) continue;
            for (int j = middle - 1; j >= 0 && q[after + j] == hn; j--) q[after + j] = i;
            for (int j = middle + 1; j < posts && q[before + j] == ln; j++) q[before + j] = i;
        }

        q[to + 1] = PostY(q[low], q[high]);
        q[to + 2] = PostY(q[low + 1], q[high + 1]);
        for (int i = 2; i < posts; i++)
        {
            int ln = it[floor + T.FloorLow + i], hn = it[floor + T.FloorHigh + i], v = PostY(q[low + i], q[high + i]);
            int predicted = Point(it[floor + T.FloorPost + ln], it[floor + T.FloorPost + hn], q[to + 1 + ln], q[to + 1 + hn], it[floor + T.FloorPost + i]);
            q[to + 1 + i] = v >= 0 && predicted != v ? v : predicted | 0x8000;
        }
    }

    /// <summary>
    /// Threads: blocks x channels. floor1_interpolate_fit and the first half of floor1_encode for a variant of the packet, 0 (few bits) to 14, or for the one that <see cref="ChooseKernel"/> has
    /// taken (-1): q[QFloor + 66 x thread] gets whether there is a floor and the numbers to write, q[line] the curve as places in the table of its 256 steps.
    /// </summary>
    public static void PostsKernel(Index1D index, ArrayView<int> it, ArrayView<int> b, ArrayView<int> q, int first, int variant)
    {
        const int half = VorbisEncoderSetup.Blobs / 2;
        int slot = index, i0 = first + slot, channels = it[T.Channels], block = i0 / channels, c = i0 - block * channels, record = it[T.BRecords] + block * RecordInts, size = b[record + RFlags] & 1;
        int map = it[T.Block + size * T.BlockStride + T.BlockMapping], floor = it[T.Floors] + it[map + T.MapFloor + it[map + T.MapMux + c]] * T.FloorInts, posts = it[floor + T.FloorPosts];
        int n = it[T.Block + size * T.BlockStride + T.BlockN] >> 1, at = LinesOf(it, b, record, c), to = it[T.QFloor] + i0 * PostStride, post = it[T.QScratch] + slot * it[T.QScratchStride];
        int curves = it[T.MaskCurves], raw = it[T.QPosts] + i0 * curves * PostStride;
        if (variant < 0) variant = b[record + RVariant];

        // between which curves it is, and how far from the first
        int from = 0, until = 0, del = 0;
        if (curves == 3)
        {
            from = variant < half ? 0 : variant < 2 * half ? 1 : 2;
            del = (variant - from * half) * 65536 / half;
            until = del == 0 ? from : from + 1;
        }
        // the outer curves are only there if the middle one is
        int found = q[raw + from * PostStride] & q[raw + until * PostStride] & q[raw + (curves == 3 ? PostStride : 0)];
        q[it[T.QNonzero] + i0] = found;
        q[to] = found;
        if (found == 0)
        {
            for (int i = 0; i < n; i++) q[at + i] = 0;
            return;
        }

        int mult = it[floor + T.FloorMult], quantQ = it[floor + T.FloorQuantQ];
        for (int i = 0; i < posts; i++)
        {
            int v = q[raw + from * PostStride + 1 + i];
            if (del != 0)
            {
                int w = q[raw + until * PostStride + 1 + i];
                v = ((65536 - del) * (v & 0x7fff) + del * (w & 0x7fff) + 32768 >> 16) | (v & w & 0x8000);
            }
            int y = v & 0x7fff;
            y = mult == 1 ? y >> 2 : mult == 2 ? y >> 3 : mult == 3 ? y / 12 : y >> 4;
            q[post + i] = y | v & 0x8000;
        }
        q[to + 1] = q[post];
        q[to + 2] = q[post + 1];
        for (int i = 2; i < posts; i++)
        {
            int ln = it[floor + T.FloorLow + i], hn = it[floor + T.FloorHigh + i], v = q[post + i];
            int predicted = Point(it[floor + T.FloorPost + ln], it[floor + T.FloorPost + hn], q[post + ln], q[post + hn], it[floor + T.FloorPost + i]);
            if ((v & 0x8000) != 0 || predicted == v)
            {
                q[post + i] = predicted | 0x8000;
                q[to + 1 + i] = 0;
                continue;
            }
            int room = quantQ - predicted < predicted ? quantQ - predicted : predicted;
            v -= predicted;
            q[to + 1 + i] = v < 0 ? v < -room ? room - v - 1 : -1 - (v << 1) : v >= room ? v + room : v << 1;
            q[post + ln] &= 0x7fff;
            q[post + hn] &= 0x7fff;
        }

        // render_line0
        int lx = 0, ly = q[post] * mult;
        for (int j = 1; j < posts; j++)
        {
            int current = it[floor + T.FloorForward + j], hy = q[post + current];
            if ((hy & 0x8000) != 0) continue;
            hy *= mult;
            int hx = it[floor + T.FloorPost + current], dy = hy - ly, adx = hx - lx, slope = dy / adx, sy = dy < 0 ? slope - 1 : slope + 1;
            int ady = (dy < 0 ? -dy : dy) - (slope < 0 ? -slope : slope) * adx, y = ly, err = 0, end = hx < n ? hx : n;
            for (int x = lx; x < end; x++)
            {
                if (x > lx)
                {
                    err += ady;
                    if (err >= adx)
                    {
                        err -= adx;
                        y += sy;
                    }
                    else y += slope;
                }
                q[at + x] = y;
            }
            lx = hx;
            ly = hy;
        }
        for (int x = lx; x < n; x++) q[at + x] = ly;
    }
}

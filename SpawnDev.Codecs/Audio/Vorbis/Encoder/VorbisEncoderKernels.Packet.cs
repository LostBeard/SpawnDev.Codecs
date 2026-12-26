// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The second half of libvorbis's mapping0_forward (BSD-3-Clause), a thread for a block: the lines over their floor as whole numbers, in pairs of channels as one and a difference
// (_vp_couple_quantize_normalize), those in classes and codewords (res0.c), all of it in a packet; and with a held bitrate the choice between fifteen of them (bitrate.c).

using ILGPU;
using ILGPU.Algorithms;
using T = SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderTab;

namespace SpawnDev.Codecs.Audio.Vorbis;

internal static partial class VorbisEncoderKernels
{
    /// <summary>The packets of a block with a held bitrate: 0 has the fewest bits. Without one there is only the one in the middle.</summary>
    public const int Variants = VorbisEncoderSetup.Blobs, MiddleVariant = Variants / 2;

    /// <summary>Threads: blocks. The lines become whole numbers in q; needs 3 x channels x partition floats, and channels x (partition + 1) + partition ints of working memory.</summary>
    public static void QuantizeKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<float> f, ArrayView<int> q, int first, int variant)
    {
        int slot = index, block = first + slot, channels = it[T.Channels], record = it[T.BRecords] + block * RecordInts, flags = b[record + RFlags], size = flags & 1;
        if (variant < 0) variant = b[record + RVariant];
        int psy = T.Psy + (flags >> 3 & 3) * T.PsyStride, n = it[T.Block + size * T.BlockStride + T.BlockN] >> 1, map = it[T.Block + size * T.BlockStride + T.BlockMapping], steps = it[map + T.MapSteps];
        int partition = it[psy + T.PsyNormalPartition], normalStart = it[psy + T.PsyNormalStart], limit = it[T.PointLimit + size * 16 + variant], lowpass = it[T.SlidingLowpass + size * 16 + variant];
        int points = T.CouplingPoints + (size * Variants + variant) * 2, at = b[record + RLines] * channels, nonzero = it[T.QNonzero] + block * channels;
        float before = ft[points], behind = ft[points + 1], threshold = ft[it[psy + T.PsyFloats] + T.PfNormalThreshold];
        int raw = it[T.FScratch] + slot * it[T.FScratchStride], quant = raw + channels * partition, floor = quant + channels * partition;
        int flag = it[T.QScratch] + slot * it[T.QScratchStride], order = flag + channels * partition, there = order + partition;

        for (int i = 0; i < n; i += partition)
        {
            int count = n - i < partition ? n - i : partition;
            for (int c = 0; c < channels; c++) q[there + c] = q[nonzero + c];
            // each channel by itself, then the pairs in their order; a channel can be in several
            for (int u = 0; u < channels + steps; u++)
            {
                bool pair = u >= channels;
                int k = pair ? it[map + T.MapMag + u - channels] : u, mine = k * partition, to = at + k * n + i;
                if (!pair)
                {
                    bool silent = q[there + k] == 0;
                    for (int j = 0; j < count; j++)
                    {
                        float curve = silent ? 1e-5f : ft[T.FromDb + q[to + j]], v = silent ? 0f : f[FMdct * it[T.Lines] * channels + to + j], size2 = v < 0f ? -v : v;
                        f[raw + mine + j] = v < 0f ? -(v * v) : v * v;
                        f[quant + mine + j] = v * v;
                        f[floor + mine + j] = silent ? 1e-10f : curve * curve;
                        q[flag + mine + j] = silent || size2 / curve < (j >= limit - i ? behind : before) ? 0 : 1;
                        if (silent) q[to + j] = 0;
                    }
                    if (silent) continue;
                }
                else
                {
                    int a = it[map + T.MapAng + u - channels], other = a * partition, too = at + a * n + i;
                    if ((q[there + k] | q[there + a]) == 0) continue;
                    q[there + k] = 1;
                    q[there + a] = 1;
                    for (int j = 0; j < count; j++)
                    {
                        if (j < lowpass - i)
                        {
                            float m = f[raw + mine + j], s = f[raw + other + j], am = m < 0f ? -m : m, bs = s < 0f ? -s : s;
                            if ((q[flag + mine + j] | q[flag + other + j]) != 0)
                            {
                                // without loss: the larger one, and the difference
                                f[raw + mine + j] = am + bs;
                                f[quant + mine + j] += f[quant + other + j];
                                q[flag + mine + j] = 1;
                                q[flag + other + j] = 1;
                                int x = q[to + j], y = q[too + j], ax = x < 0 ? -x : x, ay = y < 0 ? -y : y, angle;
                                if (ax > ay) angle = x > 0 ? x - y : y - x;
                                else
                                {
                                    angle = y > 0 ? x - y : y - x;
                                    x = y;
                                }
                                if (angle >= (x < 0 ? -x : x) * 2)
                                {
                                    angle = -angle;
                                    x = -x;
                                }
                                q[to + j] = x;
                                q[too + j] = angle;
                            }
                            else
                            {
                                // in one channel, both from the same place; the first one is made again below
                                float sum = m + s;
                                if (j < limit - i)
                                {
                                    f[raw + mine + j] = sum;
                                    f[quant + mine + j] = sum < 0f ? -sum : sum;
                                }
                                else
                                {
                                    f[quant + mine + j] = am + bs;
                                    f[raw + mine + j] = sum < 0f ? -(am + bs) : am + bs;
                                }
                                f[raw + other + j] = 0f;
                                f[quant + other + j] = 0f;
                                q[flag + other + j] = 1;
                                q[too + j] = 0;
                            }
                        }
                        float both = f[floor + mine + j] + f[floor + other + j];
                        f[floor + mine + j] = both;
                        f[floor + other + j] = both;
                    }
                }

                // noise_normalize: values that would be 0 give their energy to the largest of them, which become 1
                int start = normalStart - i, small = 0;
                float acc = 0;
                for (int j = 0; j < count; j++)
                {
                    if (pair && q[flag + mine + j] != 0) continue;
                    float ve = f[quant + mine + j] / f[floor + mine + j];
                    if (j >= start && ve < .25f && (!pair || j >= limit - i))
                    {
                        acc += ve;
                        float v = f[quant + mine + j];
                        int place = small++;
                        while (place > 0 && f[quant + mine + q[order + place - 1]] < v)
                        {
                            q[order + place] = q[order + place - 1];
                            place--;
                        }
                        q[order + place] = j;
                        continue;
                    }
                    int whole = RoundRoot(ve);
                    q[to + j] = f[raw + mine + j] < 0f ? -whole : whole;
                    if (j >= start) f[quant + mine + j] = whole * whole * f[floor + mine + j];
                }
                for (int s = 0; s < small; s++)
                {
                    int j = q[order + s];
                    bool one = acc >= threshold;
                    q[to + j] = !one ? 0 : (int)Interop.FloatAsInt(f[raw + mine + j]) < 0 ? -1 : 1;
                    f[quant + mine + j] = one ? f[floor + mine + j] : 0f;
                    if (one) acc -= 1f;
                }
            }
        }
        for (int s = 0; s < steps; s++)
        {
            int m = nonzero + it[map + T.MapMag + s], a = nonzero + it[map + T.MapAng + s];
            if ((q[m] | q[a]) == 0) continue;
            q[m] = 1;
            q[a] = 1;
        }
    }

    // How many of a submap's channels have something in them
    private static int Heard(ArrayView<int> it, ArrayView<int> q, int map, int submap, int nonzero)
    {
        int heard = 0;
        for (int v = it[map + T.MapFirst + submap]; v < it[map + T.MapFirst + submap + 1]; v++) heard += q[nonzero + it[map + T.MapOrder + v]];
        return heard;
    }

    /// <summary>Threads: blocks. res1_class and res2_class: the class of each partition of the residue, by its largest values and their sum.</summary>
    public static void ClassifyKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<int> q, int first)
    {
        int block = first + index, channels = it[T.Channels], record = it[T.BRecords] + block * RecordInts, size = b[record + RFlags] & 1;
        int half = it[T.Block + size * T.BlockStride + T.BlockN] >> 1, map = it[T.Block + size * T.BlockStride + T.BlockMapping], at = b[record + RLines] * channels, nonzero = it[T.QNonzero] + block * channels;
        for (int submap = 0; submap < it[map + T.MapSubmaps]; submap++)
        {
            if (Heard(it, q, map, submap, nonzero) == 0) continue;
            int res = it[T.Residues] + it[map + T.MapResidue + submap] * T.ResInts, firstOf = it[map + T.MapFirst + submap], inIt = it[map + T.MapFirst + submap + 1] - firstOf;
            int grouping = it[res + T.ResGrouping], begin = it[res + T.ResBegin], partitions = (it[res + T.ResEnd] - begin) / grouping, classes = it[res + T.ResClasses];
            bool together = it[res + T.ResType] == 2;
            float scale = ft[it[res + T.ResScale]];
            int lines = together ? (grouping + inIt - 1) / inIt : grouping, from = together ? begin / inIt : begin;
            for (int v = 0; v < (together ? 1 : inIt); v++)
            {
                if (!together && q[nonzero + it[map + T.MapOrder + firstOf + v]] == 0) continue;
                for (int p = 0; p < partitions; p++)
                {
                    int most = 0, second = 0;
                    for (int c = v; c < (together ? inIt : v + 1); c++)
                    {
                        int line = at + it[map + T.MapOrder + firstOf + c] * half + from + p * lines;
                        for (int j = 0; j < lines; j++)
                        {
                            int x = q[line + j];
                            if (x < 0) x = -x;
                            if (!together)
                            {
                                if (x > most) most = x;
                                second += x;
                            }
                            else if (c == 0)
                            {
                                if (x > most) most = x;
                            }
                            else if (x > second) second = x;
                        }
                    }
                    if (!together) second = (int)(second * scale);
                    int k = 0;
                    for (; k < classes - 1; k++)
                    {
                        int limit = it[res + T.ResMetric2 + k];
                        if (most <= it[res + T.ResMetric1 + k] && (together ? second <= limit : limit < 0 || second < limit)) break;
                    }
                    q[it[T.QClass] + at + (firstOf + v) * half + p] = k;
                }
            }
        }
    }

    // ---- the packet ----

    private struct BitWriter
    {
        public int At, Used;
        public uint Word;
    }

    private static void Put(ArrayView<int> q, ref BitWriter w, uint value, int bits)
    {
        w.Word |= value << w.Used;
        int used = w.Used + bits;
        if (used >= 32)
        {
            q[w.At++] = (int)w.Word;
            w.Word = w.Used == 0 ? 0 : value >> 32 - w.Used;
            used -= 32;
        }
        w.Used = used;
    }

    // vorbis_book_encode
    private static void PutWord(ArrayView<int> it, ArrayView<int> q, ref BitWriter w, int book, int entry)
    {
        if (entry >= 0 && entry < it[book + T.BookEntries]) Put(q, ref w, (uint)it[it[book + T.BookCodes] + entry], it[it[book + T.BookLengths] + entry]);
    }

    /// <summary>Threads: blocks. The packet of a variant (-1: the one that <see cref="ChooseKernel"/> has taken) in the block's part of q[QBits..], and its bytes in q[QSize + 15 x block + variant].</summary>
    public static void WriteKernel(Index1D index, ArrayView<int> it, ArrayView<int> b, ArrayView<int> q, int first, int variant)
    {
        int block = first + index, channels = it[T.Channels], record = it[T.BRecords] + block * RecordInts, flags = b[record + RFlags], size = flags & 1, books = it[T.Books];
        if (variant < 0) variant = b[record + RVariant];
        int half = it[T.Block + size * T.BlockStride + T.BlockN] >> 1, map = it[T.Block + size * T.BlockStride + T.BlockMapping], at = b[record + RLines] * channels, nonzero = it[T.QNonzero] + block * channels;
        int start = it[T.QBits] + b[record + RLines] * it[T.QWordsPerLine];
        var w = new BitWriter { At = start };
        // 0 for sound, the mode, and for a long block the sizes of its neighbours
        Put(q, ref w, (uint)(size << 1 | (size != 0 ? (flags >> 1 & 3) << 1 + it[T.ModeBits] : 0)), 1 + it[T.ModeBits] + 2 * size);

        // the second half of floor1_encode
        for (int c = 0; c < channels; c++)
        {
            int post = it[T.QFloor] + (block * channels + c) * PostStride, floor = it[T.Floors] + it[map + T.MapFloor + it[map + T.MapMux + c]] * T.FloorInts, bits = it[floor + T.FloorQuantBits];
            bool there = q[post] != 0;
            Put(q, ref w, there ? 1u | (uint)q[post + 1] << 1 | (uint)q[post + 2] << 1 + bits : 0u, there ? 1 + 2 * bits : 1);
            if (!there) continue;
            post += 3;
            for (int p = 0; p < it[floor + T.FloorPartitions]; p++)
            {
                int k = it[floor + T.FloorClass + p], dim = it[floor + T.FloorClassDim + k], subBits = it[floor + T.FloorClassSubs + k], choice = 0;
                if (subBits != 0)
                    for (int d = 0; d < dim; d++)
                        for (int s = 0; s < 1 << subBits; s++)
                        {
                            int book = it[floor + T.FloorSubBook + k * 8 + s], entries = book < 0 ? 1 : it[books + book * T.BookStride + T.BookEntries];
                            if (q[post + d] >= entries) continue;
                            choice |= s << d * subBits;
                            break;
                        }
                // the choice of books, then each value by its own
                for (int d = subBits != 0 ? -1 : 0; d < dim; d++)
                {
                    int book = d < 0 ? it[floor + T.FloorClassBook + k] : it[floor + T.FloorSubBook + k * 8 + (choice >> d * subBits & (1 << subBits) - 1)];
                    if (book >= 0) PutWord(it, q, ref w, books + book * T.BookStride, d < 0 ? choice : q[post + d]);
                }
                post += dim;
            }
        }

        // _01forward for each submap: channel by channel, or all of them as one vector
        for (int submap = 0; submap < it[map + T.MapSubmaps]; submap++)
        {
            if (Heard(it, q, map, submap, nonzero) == 0) continue;
            int res = it[T.Residues] + it[map + T.MapResidue + submap] * T.ResInts, firstOf = it[map + T.MapFirst + submap], inIt = it[map + T.MapFirst + submap + 1] - firstOf;
            int grouping = it[res + T.ResGrouping], begin = it[res + T.ResBegin], partitions = (it[res + T.ResEnd] - begin) / grouping, classes = it[res + T.ResClasses];
            int phrases = books + it[res + T.ResPhraseBook] * T.BookStride, inWord = it[phrases + T.BookDim], stages = it[res + T.ResStages];
            bool together = it[res + T.ResType] == 2;
            int vectors = together ? 1 : inIt, apart = together ? inIt : 1;
            for (int stage = 0; stage < stages; stage++)
                for (int p = 0; p < partitions; p++)
                {
                    if (stage == 0 && p % inWord == 0)
                        for (int v = 0; v < vectors; v++)
                        {
                            if (!together && q[nonzero + it[map + T.MapOrder + firstOf + v]] == 0) continue;
                            int word = 0;
                            for (int k = 0; k < inWord; k++) word = word * classes + (p + k < partitions ? q[it[T.QClass] + at + (firstOf + v) * half + p + k] : 0);
                            PutWord(it, q, ref w, phrases, word);
                        }
                    for (int v = 0; v < vectors; v++)
                    {
                        if (!together && q[nonzero + it[map + T.MapOrder + firstOf + v]] == 0) continue;
                        int id = it[res + T.ResPartBooks + q[it[T.QClass] + at + (firstOf + v) * half + p] * 8 + stage];
                        if (id < 0) continue;
                        // _encodepart
                        int book = books + id * T.BookStride, dim = it[book + T.BookDim];
                        for (int e = begin + p * grouping, end = e + grouping / dim * dim; e < end; e += dim)
                            PutWord(it, q, ref w, book, Nearest(it, q, book, dim, at, map + T.MapOrder + firstOf + v, half, apart, e));
                    }
                }
        }
        q[w.At] = (int)w.Word;
        q[it[T.QSize] + block * Variants + variant] = (w.At - start) * 4 + (w.Used + 7 >> 3);
    }

    // Where element e of a residue vector is
    private static int Element(ArrayView<int> it, int at, int order, int half, int apart, int e) => at + it[order + e % apart] * half + e / apart;

    // local_book_besterror: the entry closest to `dim` values, which are left with what it is off by
    private static int Nearest(ArrayView<int> it, ArrayView<int> q, int book, int dim, int at, int order, int half, int apart, int e)
    {
        int min = it[book + T.BookMin], delta = it[book + T.BookDelta], values = it[book + T.BookQuantVals], lengths = it[book + T.BookLengths], zero = values >> 1, entry = 0;
        for (int o = dim - 1; o >= 0; o--)
        {
            int v = (q[Element(it, at, order, half, apart, e + o)] - min + (delta >> 1)) / delta, m = v < zero ? (zero - v << 1) - 1 : v - zero << 1;
            entry = entry * values + (m < 0 ? 0 : m >= values ? values - 1 : m);
        }
        bool direct = it[lengths + entry] > 0;
        if (!direct)
        {
            // an entry that is not used: the closest of all that are. Entry i has the digits of i as its values: 0, -1, 1, -2, 2 ..
            int best = -1;
            for (int i = 0; i < it[book + T.BookEntries]; i++)
            {
                if (it[lengths + i] <= 0) continue;
                int error = 0;
                for (int o = 0, rest = i; o < dim; o++, rest /= values)
                {
                    int off = Digit(rest % values) * delta - q[Element(it, at, order, half, apart, e + o)];
                    error += off * off;
                }
                if (best != -1 && error >= best) continue;
                best = error;
                entry = i;
            }
        }
        for (int o = 0, rest = entry; o < dim; o++, rest /= values)
        {
            int to = Element(it, at, order, half, apart, e + o);
            q[to] -= direct ? (q[to] - min + (delta >> 1)) / delta * delta + min : Digit(rest % values) * delta;
        }
        return entry;
    }

    private static int Digit(int m) => (m & 1) != 0 ? -(m + 1 >> 1) : m >> 1;

    // ---- a held bitrate ----

    // rint for what is small
    private static int RoundEven(double v)
    {
        int whole = (int)v;
        double rest = v - whole;
        if (rest > .5 || (rest == .5 && (whole & 1) != 0)) return whole + 1;
        if (rest < -.5 || (rest == -.5 && (whole & 1) != 0)) return whole - 1;
        return whole;
    }

    /// <summary>One thread, block after block (vorbis_bitrate_addblock): which of the fifteen packets, and how many bytes of it, or of zeroes behind it, keep the bitrate.</summary>
    public static void ChooseKernel(Index1D index, ArrayView<int> it, ArrayView<float> ft, ArrayView<int> b, ArrayView<int> q)
    {
        int rates = it[T.BitrateF], room = it[T.ReservoirBits], desired = it[T.DesiredFill];
        double slewLimit = (double)ft[rates + T.BfSlewLimit] + ft[rates + T.BfSlewLimit + 1] + ft[rates + T.BfSlewLimit + 2], rate = ft[rates + T.BfRate];
        double average = (double)Interop.IntAsFloat((uint)b[SAverage]) + Interop.IntAsFloat((uint)b[SAverage + 1]) + Interop.IntAsFloat((uint)b[SAverage + 2]);
        long filled = (long)b[SAvgReservoir + 1] << 32 | (uint)b[SAvgReservoir];
        int limits = b[SLimitReservoir];
        for (int block = 0; block < b[SBlocks]; block++)
        {
            int record = it[T.BRecords] + block * RecordInts, size = b[record + RFlags] & 1, times = size != 0 ? it[T.ShortPerLong] : 1, sizes = it[T.QSize] + block * Variants;
            int least = it[T.BitsPerShortMin] * times, most = it[T.BitsPerShortMax] * times, target = it[T.BitsPerShortAvg] * times, samples = it[T.Block + size * T.BlockStride + T.BlockN] >> 1;
            int choice = RoundEven(average), bits = q[sizes + choice] * 8;
            if (target > 0)
            {
                if (filled + (bits - target) > desired)
                    while (choice > 0 && bits > target && filled + (bits - target) > desired) bits = q[sizes + --choice] * 8;
                else if (filled + (bits - target) < desired)
                    while (choice + 1 < Variants && bits < target && filled + (bits - target) < desired) bits = q[sizes + ++choice] * 8;
                double slew = (double)RoundEven(choice - average) / samples * rate;
                if (slew < -slewLimit) slew = -slewLimit;
                if (slew > slewLimit) slew = slewLimit;
                average += slew / rate * samples;
                choice = RoundEven(average);
                bits = q[sizes + choice] * 8;
            }
            if (it[T.BitsPerShortMin] > 0 && bits < least)
                while (limits - (least - bits) < 0)
                {
                    if (++choice >= Variants) break;
                    bits = q[sizes + choice] * 8;
                }
            if (it[T.BitsPerShortMax] > 0 && bits > most)
                while (limits + (bits - most) > room)
                {
                    if (--choice < 0) break;
                    bits = q[sizes + choice] * 8;
                }
            int bytes;
            if (choice < 0)
            {
                // even the smallest is too large: cut off
                choice = 0;
                int largest = (most + (room - limits)) / 8;
                bytes = q[sizes];
                if (bytes > largest) bytes = largest;
            }
            else
            {
                if (choice >= Variants) choice = Variants - 1;
                int smallest = (least - limits + 7) / 8;
                bytes = q[sizes + choice];
                if (bytes < smallest) bytes = smallest;
            }
            bits = bytes * 8;
            if (it[T.BitsPerShortMin] > 0 || it[T.BitsPerShortMax] > 0)
            {
                if (most > 0 && bits > most) limits += bits - most;
                else if (least > 0 && bits < least) limits += bits - least;
                else if (limits > desired)
                {
                    limits = most > 0 ? limits + (bits - most) : desired;
                    if (limits < desired) limits = desired;
                }
                else
                {
                    limits = least > 0 ? limits + (bits - least) : desired;
                    if (limits > desired) limits = desired;
                }
            }
            if (target > 0) filled += bits - target;
            b[record + RVariant] = choice;
            b[record + RBytes] = bytes;
        }
        float a0 = (float)average, a1 = (float)(average - a0), a2 = (float)(average - a0 - a1);
        b[SAverage] = (int)Interop.FloatAsInt(a0);
        b[SAverage + 1] = (int)Interop.FloatAsInt(a1);
        b[SAverage + 2] = (int)Interop.FloatAsInt(a2);
        b[SAvgReservoir] = (int)filled;
        b[SAvgReservoir + 1] = (int)(filled >> 32);
        b[SLimitReservoir] = limits;
    }

    /// <summary>One thread: where each packet begins among all, in words.</summary>
    public static void PlaceKernel(Index1D index, ArrayView<int> it, ArrayView<int> b, ArrayView<int> q)
    {
        int words = 0;
        for (int block = 0; block < b[SBlocks]; block++)
        {
            int record = it[T.BRecords] + block * RecordInts;
            if (it[T.MaskCurves] == 1)
            {
                b[record + RVariant] = MiddleVariant;
                b[record + RBytes] = q[it[T.QSize] + block * Variants + MiddleVariant];
            }
            b[record + RWord] = words;
            words += b[record + RBytes] + 3 >> 2;
        }
        b[SWords] = words;
    }

    /// <summary>Threads: blocks. The packets one after another; what a held bitrate wants to have behind one is 0.</summary>
    public static void GatherKernel(Index1D index, ArrayView<int> it, ArrayView<int> b, ArrayView<int> q, ArrayView<int> packets)
    {
        int block = index, record = it[T.BRecords] + block * RecordInts, from = it[T.QBits] + b[record + RLines] * it[T.QWordsPerLine];
        int has = q[it[T.QSize] + block * Variants + b[record + RVariant]] + 3 >> 2, words = b[record + RBytes] + 3 >> 2;
        for (int i = 0; i < words; i++) packets[b[record + RWord] + i] = i < has ? q[from + i] : 0;
    }
}

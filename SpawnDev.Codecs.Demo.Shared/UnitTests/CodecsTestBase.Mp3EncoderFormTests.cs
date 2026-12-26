// Tests for what the MP3 encoder chooses after its quantizers (the scalefactors' form, the reservoir of files with a variable bit rate), and for its header options.
//
// Truth: the sound. With a variable bit rate the quantizers know nothing of what comes after them, so a file with the scalefactors left as they are and frames that each hold their own
// data, and one with every saving, have to decode to the same samples, bit for bit, by Mp3DecoderGpu (which is bit-exact with minimp3) and, on the desktop, by FFmpeg with its error
// detection on. The files' own fields then say that every saving was really used: scalefac_scale, preflag, scfsi, MPEG-2's three partitions, main_data_begin.
//
// What can fail: scalefactors shared with a granule of another block type; a band whose values are all zero and whose scalefactor is free; the step or the pre-emphasis of one granule
// used for the other; a frame that reaches back further than a decoder's buffer; the CRC's bytes counted as sound.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A frame's header and side info: the header's bits, its size and place, whether its CRC is right (true without one), and each granule-channel's fields.</summary>
    private sealed record Mp3Form(int At, int Size, bool Lsf, bool Crc, bool CrcRight, int Private, int Mode, int Extension, int Copyright, int Original, int Emphasis, int MainDataBegin,
        int[] Shared, (int Bits, int Compress, int Block, int Preflag, int Scale, int Mixed)[] Units);

    /// <summary>The frames of an MP3 with a tag and an Info frame (left out).</summary>
    private static List<Mp3Form> Mp3Forms(byte[] f)
    {
        var frames = new List<Mp3Form>();
        int p = f[0] == 'I' ? 10 + (f[6] << 21 | f[7] << 14 | f[8] << 7 | f[9]) : 0;
        for (int number = 0; p + 4 <= f.Length; number++)
        {
            True(f[p] == 0xFF && (f[p + 1] & 0xE6) == 0xE2, $"no Layer III frame at {p}");
            int version = f[p + 1] >> 3 & 3, index = f[p + 2] >> 4, rate = new[] { 44100, 48000, 32000 }[f[p + 2] >> 2 & 3] >> (version == 3 ? 0 : (version == 2 ? 1 : 2));
            bool lsf = version != 3, crc = (f[p + 1] & 1) == 0;
            int size = (lsf ? 72000 : 144000) * Mp3Tables.BitratesKbps[(lsf ? 16 : 0) + index] / rate + (f[p + 2] >> 1 & 1), mode = f[p + 3] >> 6, channels = mode == 3 ? 1 : 2;
            int side = lsf ? (channels == 1 ? 9 : 17) : (channels == 1 ? 17 : 32), at = p;
            p += size;
            if (number == 0) continue;   // the Info frame
            bool right = true;
            if (crc)
            {
                int sum = 0xFFFF;
                for (int i = 0; i < side + 2; i++)
                    for (int k = 7; k >= 0; k--)
                    {
                        int bit = f[at + (i < 2 ? 2 + i : 4 + i)] >> k & 1;
                        sum = ((sum >> 15 ^ bit) != 0 ? sum << 1 ^ 0x8005 : sum << 1) & 0xFFFF;
                    }
                right = sum == (f[at + 4] << 8 | f[at + 5]);
            }
            long place = (at + (crc ? 6 : 4)) * 8L;
            int read(int n)
            {
                int v = 0;
                for (; n > 0; n--, place++) v = v << 1 | f[place >> 3] >> (7 - (int)(place & 7)) & 1;
                return v;
            }
            int back = read(lsf ? 8 : 9);
            read(lsf ? (channels == 1 ? 1 : 2) : (channels == 1 ? 5 : 3));
            var shared = new int[channels];
            for (int c = 0; c < channels && !lsf; c++) shared[c] = read(4);
            var units = new (int, int, int, int, int, int)[(lsf ? 1 : 2) * channels];
            for (int u = 0; u < units.Length; u++)
            {
                int bits = read(12), block = 0, mixed = 0;
                read(17);
                int compress = read(lsf ? 9 : 4);
                if (read(1) != 0)
                {
                    block = read(2);
                    mixed = read(1);
                    read(19);
                }
                else read(22);
                int preflag = lsf ? 0 : read(1), scale = read(1);
                read(1);
                units[u] = (bits, compress, block, preflag, scale, mixed);
            }
            frames.Add(new(at, size, lsf, crc, right, f[at + 2] & 1, mode, f[at + 3] >> 4 & 3, f[at + 3] >> 3 & 1, f[at + 3] >> 2 & 1, f[at + 3] & 3, back, shared, units));
        }
        Equal(f.Length, p, "the last frame ends with the file");
        return frames;
    }

    /// <summary>Tones that come and go, drum hits and noise that fades: long, short and changing blocks, bands with nothing in them.</summary>
    private static float[] Mp3FormSound(int rate, int channels, int seconds = 3)
    {
        var (hits, _) = Mp3Transients(rate, channels, 5);
        var tones = Mp3TestTone(rate * seconds, channels, rate, 9);
        var random = new Random(11);
        double low = 0;
        for (int i = 0; i < rate * seconds; i++)
        {
            double t = (double)i / rate, noise = random.NextDouble() - 0.5;
            low += 0.1 * (noise - low);
            for (int c = 0; c < channels; c++)
            {
                int at = i * channels + c;
                double v = tones[at] * (0.6 + 0.4 * Math.Sin(2 * Math.PI * (0.7 + 0.2 * c) * t)) + (at < hits.Length ? hits[at] : 0) + 0.8 * low * Math.Max(0, Math.Sin(2 * Math.PI * 0.4 * t + c));
                tones[at] = (float)(t % 1.5 < 0.1 ? 0 : 0.7 * v);
            }
        }
        return tones;
    }

    /// <summary>The decoded samples have to be the same bits.</summary>
    private static async Task Mp3SameSoundAsync(Mp3DecoderGpu decoder, byte[] expected, byte[] actual, string what)
    {
        var a = await decoder.DecodeAsync(expected);
        var b = await decoder.DecodeAsync(actual);
        Equal(0, a.LostFrames + b.LostFrames, $"{what}: lost frames");
        var (max, differ, first) = Mp3Diff(a.Interleaved, b.Interleaved);
        True(differ == 0, $"{what}: {differ} of {a.Interleaved.Length} samples differ, the first at {first}, by up to {max}");
        if (OperatingSystem.IsBrowser() || !FfmpegOracle.IsAvailable()) return;
        (max, differ, first) = Mp3Diff(FfmpegOracle.DecodeFloat(expected, ".mp3"), FfmpegOracle.DecodeFloat(actual, ".mp3"));
        True(differ == 0, $"{what}: by FFmpeg {differ} samples differ, the first at {first}, by up to {max}");
    }

    /// <summary>
    /// The finest quality from <paramref name="quality"/> on at which every frame fits the highest bit rate, with the scalefactors as the quantizers leave them (their longest form). Only then do two
    /// files of other forms have the same sound: a frame over it is quantized again to what there is. Such frames have to be at the highest rate, or have a granule near its limit of 4095 bits.
    /// </summary>
    private static async Task<int> Mp3QualityThatFitsAsync(Mp3EncoderGpu enc, float[] sound, int channels, int rate, int quality, Mp3EncodeOptions options)
    {
        int top = (rate < 32000 ? 72000 * 160 : 144000 * 320) / rate;
        for (; ; quality++)
        {
            enc.PlainScalefactors = true;
            byte[] file = await enc.EncodeAsync(sound, channels, rate, options with { VbrQuality = quality });
            enc.PlainScalefactors = false;
            long over = enc.LastRequantFrames;
            if (over == 0) return quality;
            int largest = Mp3Forms(file).Count(f => f.Size == top || f.Units.Any(u => u.Bits > 3600));
            Console.WriteLine($"[report] {rate} Hz {channels} ch V{quality}: {over} frames quantized again, {largest} at a limit");
            True(over <= largest && quality < 9, $"{rate} Hz {channels} ch V{quality}: {over} frames were quantized again, but only {largest} are at a limit");
        }
    }

    /// <summary>
    /// The kernels that choose the scalefactors' form, on scalefactors of every kind that quantizers can leave (long, short and mixed blocks, either step, with and without the pre-emphasis, bands without
    /// values), against a search on the host over every form that ISO/IEC 11172-3 and 13818-3 have: what a band with values gets amplified by stays, and no form has fewer bits.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_PackedScalefactors_LeastBitsOfEveryForm()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            foreach (int rate in new[] { 44100, 32000, 22050, 12000 })
            {
                bool lsf = rate < 32000;
                const int channels = 2, frames = 400;
                int units = (lsf ? 1 : 2) * channels * frames, r = Mp3Tables.BandRateIndex(rate);
                var random = new Random(rate);
                int[] longs = Mp3Tables.LongBandWidths[(r * 22)..(r * 22 + 22)], shorts = Mp3Tables.ShortBandWidths[(r * 13)..(r * 13 + 13)];
                // a granule's bands, long and short ones: where their lines begin, and MPEG-1's bands of the first length
                (int[] Starts, int Count, int Half) bands(int kind)
                {
                    var starts = new List<int> { 0 };
                    int mixedLongs = lsf ? 6 : 8;
                    foreach (int w in longs.Take(kind == 0 ? 21 : (kind == 1 ? 0 : mixedLongs))) starts.Add(starts[^1] + w);
                    int count = kind == 0 ? 21 : (kind == 1 ? 36 : mixedLongs + 27), half = kind == 0 ? 11 : (kind == 1 ? 18 : mixedLongs + 9);
                    foreach (int w in shorts.Take(12).Skip(kind == 1 ? 0 : 3)) for (int k = 0; k < 3 && kind != 0; k++) starts.Add(starts[^1] + w);
                    return (starts.ToArray(), count, half);
                }
                var side = new int[units * Mp3EncodeKernels.SideInts];
                var ix = new int[units * 576];
                var kinds = new int[units];
                var need = new int[units][];   // per band, in the finer step; -1: any
                for (int u = 0; u < units; u++)
                {
                    int s = u * Mp3EncodeKernels.SideInts, kind = kinds[u] = random.Next(10) switch { < 5 => 0, < 7 => 1, _ => 2 };
                    var (starts, count, half) = bands(kind);
                    side[s + Mp3EncodeKernels.SBlockType] = kind == 0 ? new[] { 0, 1, 3 }[random.Next(3)] : 2;
                    side[s + Mp3EncodeKernels.SMixed] = kind == 2 ? 1 : 0;
                    int scale = random.Next(4) == 0 ? 1 : 0, style = random.Next(4), high = random.Next(1, 16);
                    double empty = new[] { 0, 0.2, 0.9 }[random.Next(3)];
                    side[s + Mp3EncodeKernels.SScfScale] = scale;
                    need[u] = new int[count];
                    int before = !lsf && u % 4 >= 2 && kinds[u - 2] == 0 && kind == 0 ? random.Next(16) : 0;   // groups like the first granule's
                    if (before != 0) scale = side[s + Mp3EncodeKernels.SScfScale] = side[s - 2 * Mp3EncodeKernels.SideInts + Mp3EncodeKernels.SScfScale];
                    for (int b = 0; b < count; b++)
                    {
                        int most = b < half ? 15 : 7, v = random.Next(Math.Min(high, most) + 1);
                        if (style == 0) v &= ~1;
                        if (style == 1 && kind == 0) v = Math.Min(most, Mp3Tables.Pretab[b] + (v & 1));
                        if ((before >> (b < 6 ? 0 : (b < 11 ? 1 : (b < 16 ? 2 : 3))) & 1) != 0) v = side[s - 2 * Mp3EncodeKernels.SideInts + Mp3EncodeKernels.SScf + b];
                        side[s + Mp3EncodeKernels.SScf + b] = v;
                        bool any = random.NextDouble() >= empty;
                        if (any) ix[u * 576 + random.Next(starts[b], starts[b + 1])] = random.Next(1, 9);
                        need[u][b] = any ? v << scale : -1;
                    }
                    side[s + Mp3EncodeKernels.SPart2] = 77;
                    side[s + Mp3EncodeKernels.SPart23] = 77 + random.Next(3900);
                }
                int[] input = (int[])side.Clone();

                using var dTables = acc.Allocate1D(Mp3EncoderGpu.IntTables(rate));
                using var dIx = acc.Allocate1D(ix);
                using var dSide = acc.Allocate1D(side);
                using var dWork = acc.Allocate1D<int>(units * Mp3EncodeKernels.WorkInts);
                dWork.View.MemSet(0x5A);
                var pack = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(
                    lsf ? Mp3EncodeKernels.PackScalefactorsLsfKernel : Mp3EncodeKernels.PackScalefactorsKernel);
                pack(lsf ? units : units / 2, dIx.View, dSide.View, dTables.View, dWork.View, channels, 0, 0);
                await acc.SynchronizeAsync();
                side = await dSide.View.CopyToHostAsync();

                // the scalefactor that amplifies as asked: null if none does
                static int? written(int amplify, int b, int scale, int pre)
                {
                    int v = amplify - (pre * Mp3Tables.Pretab[Math.Min(b, 21)] << scale);
                    return amplify < 0 ? -1 : (v < 0 || (v >> scale << scale) != v ? null : v >> scale);
                }
                static bool holds(int v, int length) => v < 1 << length;
                int scales = 0, pres = 0, shares = 0;
                var ways = new int[3];
                void check(int u, int least, int p2)
                {
                    int s = u * Mp3EncodeKernels.SideInts, scale = side[s + Mp3EncodeKernels.SScfScale], pre = side[s + Mp3EncodeKernels.SPreflag];
                    int rest = input[s + Mp3EncodeKernels.SPart23] - 77;
                    scales += scale;
                    pres += pre;
                    for (int b = 0; b < need[u].Length; b++)
                        if (need[u][b] >= 0 && side[s + Mp3EncodeKernels.SScf + b] + pre * Mp3Tables.Pretab[Math.Min(b, 21)] << scale != need[u][b])
                            failures.Add($"{rate} Hz, unit {u}, kind {kinds[u]}, band {b}: amplified by {side[s + Mp3EncodeKernels.SScf + b] + pre * Mp3Tables.Pretab[Math.Min(b, 21)] << scale}, not {need[u][b]}");
                    if (pre != 0 && kinds[u] != 0) failures.Add($"{rate} Hz, unit {u}: pre-emphasis in short blocks");
                    if (side[s + Mp3EncodeKernels.SPart23] != rest + side[s + Mp3EncodeKernels.SPart2] || side[s + Mp3EncodeKernels.SRequant] != 0) failures.Add($"{rate} Hz, unit {u}: the granule's bits");
                    if (p2 != least) failures.Add($"{rate} Hz, unit {u}, kind {kinds[u]}: {p2} bits, the least are {least}");
                }
                if (lsf)
                {
                    int[][][] parts = [[[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]], [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]], [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]]];
                    static int[] lengths(int c) => c < 400 ? [(c >> 4) / 5, (c >> 4) % 5, c >> 2 & 3, c & 3] : (c < 500 ? [(c - 400 >> 2) / 5, (c - 400 >> 2) % 5, c & 3, 0] : [(c - 500) / 3, (c - 500) % 3, 0, 0]);
                    // the bits of a compress with these scalefactors; null if it does not hold them
                    int? cost(int kind, int c, int?[] values)
                    {
                        int[] part = parts[c < 400 ? 0 : (c < 500 ? 1 : 2)][kind], length = lengths(c);
                        int bits = 0;
                        for (int k = 0, b = 0; k < 4; k++)
                            for (int n = 0; n < part[k]; n++, b++)
                            {
                                if (values[b] is not { } v || !holds(v, length[k])) return null;
                                bits += length[k];
                            }
                        return bits;
                    }
                    for (int u = 0; u < units; u++)
                    {
                        int least = int.MaxValue, s = u * Mp3EncodeKernels.SideInts, compress = side[s + Mp3EncodeKernels.SScfCompress];
                        for (int scale = 0; scale < 2; scale++)
                            foreach (int pre in new[] { 0, 1 })
                            {
                                var values = need[u].Select((a, b) => written(a, b, scale, kinds[u] == 0 ? pre : 0)).ToArray();
                                for (int c = pre * 500; c < (pre == 0 ? 500 : 512); c++) least = Math.Min(least, cost(kinds[u], c, values) ?? int.MaxValue);
                            }
                        int? own = cost(kinds[u], compress, need[u].Select((_, b) => (int?)side[s + Mp3EncodeKernels.SScf + b]).ToArray());
                        if (own != side[s + Mp3EncodeKernels.SPart2] || kinds[u] == 0 && side[s + Mp3EncodeKernels.SPreflag] != (compress >= 500 ? 1 : 0)) failures.Add($"{rate} Hz, unit {u}: the lengths of {compress} give {own} bits, not {side[s + Mp3EncodeKernels.SPart2]}");
                        ways[compress < 400 ? 0 : (compress < 500 ? 1 : 2)]++;
                        check(u, least, side[s + Mp3EncodeKernels.SPart2]);
                    }
                }
                else
                {
                    static int group(int b) => b < 6 ? 0 : (b < 11 ? 1 : (b < 16 ? 2 : 3));
                    // the bits of a granule's own scalefactors with a compress, or int.MaxValue
                    int cost(int kind, int c, int?[] values, int taken)
                    {
                        int half = bands(kind).Half, bits = 0;
                        for (int b = 0; b < values.Length; b++)
                        {
                            if ((taken >> group(b) & 1) != 0) continue;
                            int length = b < half ? Mp3Tables.Slen1[c] : Mp3Tables.Slen2[c];
                            if (values[b] is not { } v || !holds(v, length)) return int.MaxValue;
                            bits += length;
                        }
                        return bits;
                    }
                    int cheapest(int kind, int?[] values, int taken) => Enumerable.Range(0, 16).Min(c => cost(kind, c, values, taken));
                    for (int f = 0; f < frames; f++)
                        for (int channel = 0; channel < channels; channel++)
                        {
                            int u0 = 4 * f + channel, u1 = u0 + 2, s0 = u0 * Mp3EncodeKernels.SideInts, s1 = u1 * Mp3EncodeKernels.SideInts;
                            bool sharable = kinds[u0] == 0 && kinds[u1] == 0;
                            long least = long.MaxValue;
                            for (int form = 0; form < 16; form++)
                            {
                                if (kinds[u0] != 0 && (form & 4) != 0 || kinds[u1] != 0 && (form & 8) != 0) continue;
                                var v0 = need[u0].Select((a, b) => written(a, b, form & 1, form >> 2 & 1)).ToArray();
                                var v1 = need[u1].Select((a, b) => written(a, b, form >> 1 & 1, form >> 3)).ToArray();
                                if (v0.Contains(null) || v1.Contains(null)) continue;
                                for (int taken = 0; taken < (sharable ? 16 : 1); taken++)
                                {
                                    var first = (int?[])v0.Clone();
                                    bool same = true;
                                    for (int b = 0; b < v1.Length && taken != 0; b++)
                                        if ((taken >> group(b) & 1) != 0)
                                        {
                                            same &= v0[b] < 0 || v1[b] < 0 || v0[b] == v1[b];
                                            first[b] = Math.Max(v0[b]!.Value, v1[b]!.Value);
                                        }
                                    if (same) least = Math.Min(least, (long)cheapest(kinds[u0], first, 0) + cheapest(kinds[u1], v1, taken));
                                }
                            }
                            int share = side[s1 + Mp3EncodeKernels.SShare];
                            shares += share != 0 ? 1 : 0;
                            int?[] own(int s, int u) => need[u].Select((_, b) => (int?)side[s + Mp3EncodeKernels.SScf + b]).ToArray();
                            if (side[s0 + Mp3EncodeKernels.SShare] != 0 || share != 0 && (!sharable || Enumerable.Range(0, 21).Any(b => (share >> group(b) & 1) != 0 && side[s0 + Mp3EncodeKernels.SScf + b] != side[s1 + Mp3EncodeKernels.SScf + b])))
                                failures.Add($"{rate} Hz, unit {u1}: shares {share} with a granule that has others");
                            int p0 = cost(kinds[u0], side[s0 + Mp3EncodeKernels.SScfCompress], own(s0, u0), 0), p1 = cost(kinds[u1], side[s1 + Mp3EncodeKernels.SScfCompress], own(s1, u1), share);
                            if (p0 != side[s0 + Mp3EncodeKernels.SPart2] || p1 != side[s1 + Mp3EncodeKernels.SPart2]) failures.Add($"{rate} Hz, units {u0} and {u1}: the lengths give {p0} and {p1} bits, not {side[s0 + Mp3EncodeKernels.SPart2]} and {side[s1 + Mp3EncodeKernels.SPart2]}");
                            check(u0, (int)least, side[s0 + Mp3EncodeKernels.SPart2] + side[s1 + Mp3EncodeKernels.SPart2]);
                            check(u1, 0, 0);
                        }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType} {rate} Hz: of {units} granules {scales} have the coarse step, {pres} the pre-emphasis, {shares} share, partitions {string.Join("/", ways)}");
                if (scales < 20 || pres < 5 || (lsf ? ways.Min() < 5 : shares < 20)) failures.Add($"{rate} Hz: a form is hardly used");
            }
            True(failures.Count == 0, $"{failures.Count}:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Every saving after the quantizers leaves the sound as it is, and each is used.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_Vbr_PackedScalefactorsAndReservoir_SameSoundSmallerFile()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            int shares = 0, preflags = 0, second = 0, third = 0, smaller = 0;
            foreach (var (rate, channels, finest) in new[] { (44100, 2, 2), (44100, 2, 6), (48000, 1, 4), (32000, 2, 9), (22050, 2, 2), (16000, 1, 5), (8000, 2, 3) })
            {
                float[] sound = Mp3FormSound(rate, channels);
                int quality = await Mp3QualityThatFitsAsync(enc, sound, channels, rate, finest, new Mp3EncodeOptions { BitReservoir = false });
                string name = $"{rate} Hz {channels} ch V{quality}";
                var alone = new Mp3EncodeOptions { VbrQuality = quality, BitReservoir = false };
                enc.PlainScalefactors = true;
                byte[] plain = await enc.EncodeAsync(sound, channels, rate, alone);
                long requantized = enc.LastRequantFrames;
                enc.PlainScalefactors = false;
                byte[] packed = await enc.EncodeAsync(sound, channels, rate, alone), all = await enc.EncodeAsync(sound, channels, rate, alone with { BitReservoir = true });
                Equal(0L, requantized + enc.LastRequantFrames, $"{name}: a sound that fits every frame");
                var before = Mp3Forms(plain);
                var after = Mp3Forms(packed);
                var frames = Mp3Forms(all);
                int bitsBefore = before.Sum(f => f.Units.Sum(u => u.Bits)), bitsAfter = after.Sum(f => f.Units.Sum(u => u.Bits)), limit = rate < 32000 ? 255 : 511;
                int sharing = frames.Sum(f => f.Shared.Count(s => s != 0)), pre = frames.Sum(f => f.Units.Count(u => u.Preflag != 0)), scaled = frames.Sum(f => f.Units.Count(u => u.Scale != 0));
                int[] kinds = { 0, 0, 0 };
                foreach (var u in frames.Where(f => f.Lsf).SelectMany(f => f.Units)) kinds[u.Compress < 400 ? 0 : (u.Compress < 500 ? 1 : 2)]++;
                Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {plain.Length} bytes, packed {packed.Length}, with the reservoir {all.Length} ({100.0 * all.Length / plain.Length:F1} %); main data {bitsBefore} to {bitsAfter} bits; "
                    + $"of {frames.Sum(f => f.Units.Length)} granules {sharing} share, {pre} pre-emphasis, {scaled} scale; partitions {string.Join("/", kinds)}");
                shares += sharing;
                preflags += pre;
                second += kinds[1];
                third += kinds[2];
                Equal(bitsAfter, frames.Sum(f => f.Units.Sum(u => u.Bits)), $"{name}: the reservoir changes no granule");
                if (bitsAfter > bitsBefore) failures.Add($"{name}: the scalefactors got larger");
                if (bitsAfter < bitsBefore) smaller++;
                if (all.Length > 0.98 * packed.Length) failures.Add($"{name}: {all.Length} bytes with the reservoir, {packed.Length} without");
                if (before.Concat(after).Any(f => f.MainDataBegin != 0)) failures.Add($"{name}: reaches back without the reservoir");
                if (frames.Any(f => f.MainDataBegin > limit || f.MainDataBegin + f.Size > 1440)) failures.Add($"{name}: reaches back too far");
                if (frames.Any(f => !f.Lsf && f.Units.Any(u => u.Block == 2) && Enumerable.Range(0, channels).Any(c => f.Shared[c] != 0 && (f.Units[c].Block == 2 || f.Units[channels + c].Block == 2))))
                    failures.Add($"{name}: short blocks that share scalefactors");
                await Mp3SameSoundAsync(dec, plain, packed, $"{name}, packed");
                await Mp3SameSoundAsync(dec, plain, all, $"{name}, packed, with the reservoir");
            }
            True(failures.Count == 0, string.Join("\n", failures));
            // the coarse step needs scalefactors that are all even, which music hardly has: Mp3EncoderGpu_PackedScalefactors_LeastBitsOfEveryForm has it
            // the forms themselves: Mp3EncoderGpu_PackedScalefactors_LeastBitsOfEveryForm; a quiet file may have nothing to save
            True(shares > 0 && preflags > 0 && smaller >= 4, $"{shares} share, {preflags} pre-emphasis, partitions {second} and {third}; {smaller} files got smaller");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The header's bits, the CRC and the channel modes are in the file, and none but the channel mode changes the sound.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_HeaderOptions_AreInTheFileAndKeepTheSound()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            foreach (var (rate, channels) in new[] { (44100, 2), (24000, 1), (11025, 2) })
            {
                float[] sound = Mp3FormSound(rate, channels, 1);
                var usual = new Mp3EncodeOptions { VbrQuality = 4 };
                byte[] without = await enc.EncodeAsync(sound, channels, rate, usual);
                foreach (var o in new[] { usual with { Crc = true }, usual with { Copyright = true, Original = false }, usual with { PrivateBit = true, Emphasis = Mp3Emphasis.CcittJ17, Crc = true },
                    usual with { Emphasis = Mp3Emphasis.Microseconds50_15, BitReservoir = false } })
                {
                    byte[] file = await enc.EncodeAsync(sound, channels, rate, o);
                    foreach (var f in Mp3Forms(file))
                    {
                        True(f.Crc == o.Crc && f.CrcRight, $"{rate} Hz, frame at {f.At}: CRC {f.Crc}, right {f.CrcRight}");
                        Equal((o.PrivateBit ? 1 : 0, o.Copyright ? 1 : 0, o.Original ? 1 : 0, (int)o.Emphasis), (f.Private, f.Copyright, f.Original, f.Emphasis), $"{rate} Hz, frame at {f.At}: header");
                        Equal(channels == 1 ? 3 : 1, f.Mode, "mode");
                    }
                    await Mp3SameSoundAsync(dec, without, file, $"{rate} Hz {channels} ch, {o}");
                }
                // a constant bit rate with a CRC: every frame keeps its size
                var constant = Mp3Forms(await enc.EncodeAsync(sound, channels, rate, new Mp3EncodeOptions { BitrateKbps = 48, Crc = true }));
                True(constant.All(f => f.CrcRight && f.Size - (rate < 32000 ? 72000 : 144000) * 48 / rate is 0 or 1), $"{rate} Hz: 48 kbps with a CRC");
            }
            // the channel modes, on a sound whose channels are much alike in its first half only
            {
                const int rate = 44100;
                float[] sound = Mp3TestTone(rate * 2, 2, rate, 21);
                for (int i = 0; i < rate; i++) sound[2 * i + 1] = 0.98f * sound[2 * i];
                foreach (var mode in Enum.GetValues<Mp3ChannelMode>())
                {
                    byte[] file = await enc.EncodeAsync(sound, 2, rate, new Mp3EncodeOptions { ChannelMode = mode, BitrateKbps = 192 });
                    var frames = Mp3Forms(file);
                    int midSide = frames.Count(f => f.Extension == 2);
                    var heard = await dec.DecodeAsync(file);
                    double snr = AlignedSnr(sound, heard.Interleaved, 2, 1).Snr;
                    Console.WriteLine($"[report] {acc.AcceleratorType} {mode}: {midSide} of {frames.Count} frames mid / side, {snr:F1} dB");
                    True(frames.All(f => f.Mode == mode switch { Mp3ChannelMode.Stereo => 0, Mp3ChannelMode.DualChannel => 2, _ => 1 }), $"{mode}: the header's mode");
                    True(mode switch { Mp3ChannelMode.Joint => midSide > frames.Count / 3 && midSide < 2 * frames.Count / 3, Mp3ChannelMode.MidSide => midSide == frames.Count, _ => midSide == 0 }, $"{mode}: {midSide} frames mid / side");
                    True(snr > 15, $"{mode}: {snr:F1} dB");
                }
                True(new Mp3EncodeOptions { MidSide = false } == new Mp3EncodeOptions { ChannelMode = Mp3ChannelMode.Stereo } && new Mp3EncodeOptions().MidSide, "MidSide is short for a channel mode");
                await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(sound, 2, rate, new Mp3EncodeOptions { ChannelMode = (Mp3ChannelMode)4 }), "no such channel mode");
                await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(sound, 2, rate, new Mp3EncodeOptions { Emphasis = (Mp3Emphasis)2 }), "the reserved emphasis");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Noise that needs more than the highest bit rate at times: the reservoir helps out there, and no frame reaches back further than a decoder's
    /// buffer. FFmpeg and our decoder hear the same number of samples.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_VbrOverTheTopRate_ReservoirHelps()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            const int rate = 48000;
            var random = new Random(3);
            var sound = new float[2 * rate * 2];
            // quiet noise, then bursts of loud noise (10 ms each: steady noise does not need so much) for a few frames, again and again
            for (int i = 0; i < sound.Length; i++) sound[i] = (float)((i / 2 % 14000 < 9000 ? 0.01 : (i / 2 / 480 % 2 == 0 ? 0.98 : 0)) * (2 * random.NextDouble() - 1));
            var snr = new Dictionary<bool, double>();
            foreach (bool reservoir in new[] { false, true })
            {
                byte[] file = await enc.EncodeAsync(sound, 2, rate, new Mp3EncodeOptions { VbrQuality = 0, BitReservoir = reservoir });
                var frames = Mp3Forms(file);
                True(enc.LastRequantFrames > 0, "some frames need more than 320 kbps");
                True(frames.All(f => f.MainDataBegin <= 511 && f.MainDataBegin + f.Size <= 1440 && (reservoir || f.MainDataBegin == 0)), "how far frames reach back");
                var heard = await dec.DecodeAsync(file);
                Equal(0, heard.LostFrames, "lost frames");
                snr[reservoir] = AlignedSnr(sound, heard.Interleaved, 2, 1).Snr;
                Console.WriteLine($"[report] {acc.AcceleratorType} reservoir {reservoir}: {file.Length} bytes, {enc.LastRequantFrames} of {frames.Count} frames over the top, {snr[reservoir]:F2} dB");
                if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable()) Equal(sound.Length, FfmpegOracle.DecodeFloat(file, ".mp3").Length, "FFmpeg's samples");
            }
            True(snr[true] >= snr[false] - 0.05, $"{snr[true]:F2} dB with the reservoir, {snr[false]:F2} without");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>An average bit rate is met within 1 %, at every kind of rate; silence takes what it needs.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_AverageBitRate_IsMet()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (rate, channels, wanted) in new[] { (44100, 2, 64), (44100, 2, 131), (44100, 2, 245), (48000, 1, 96), (22050, 2, 50), (8000, 1, 16) })
            {
                float[] sound = Mp3FormSound(rate, channels);
                byte[] file = await enc.EncodeAsync(sound, channels, rate, new Mp3EncodeOptions { AverageKbps = wanted });
                var frames = Mp3Forms(file);
                double kbps = frames.Sum(f => (long)f.Size) * 8.0 * rate / ((double)frames.Count * (rate < 32000 ? 576 : 1152)) / 1000;
                var heard = await dec.DecodeAsync(file);
                int passes = enc.LastAveragePasses;
                Console.WriteLine($"[report] {acc.AcceleratorType} {rate} Hz {channels} ch, {wanted} kbps wanted: {kbps:F1} after {passes} passes, {AlignedSnr(sound, heard.Interleaved, channels, 1).Snr:F1} dB");
                if (Math.Abs(kbps / wanted - 1) > 0.01) failures.Add($"{rate} Hz {channels} ch: {kbps:F1} kbps, wanted {wanted}");
                if (heard.LostFrames != 0 || heard.Interleaved.Length != sound.Length) failures.Add($"{rate} Hz {channels} ch, {wanted} kbps: {heard.LostFrames} frames lost, {heard.Interleaved.Length} of {sound.Length} samples");
                if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable()) Equal(sound.Length, FfmpegOracle.DecodeFloat(file, ".mp3").Length, "FFmpeg's samples");
            }
            var silence = Mp3Forms(await enc.EncodeAsync(new float[44100 * 2], 2, 44100, new Mp3EncodeOptions { AverageKbps = 128 }));
            True(silence.All(f => f.Size == 144000 * 32 / 44100) && enc.LastAveragePasses < 8, $"silence: {silence.Sum(f => f.Size)} bytes in {silence.Count} frames, {enc.LastAveragePasses} passes");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(new float[100], 1, 44100, new Mp3EncodeOptions { AverageKbps = 128, VbrQuality = 2 }), "both kinds of a variable bit rate");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[100], 1, 22050, new Mp3EncodeOptions { AverageKbps = 161 }), "161 kbps with MPEG-2");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[100], 1, 44100, new Mp3EncodeOptions { AverageKbps = 7 }), "7 kbps");
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Free format: at a bit rate that also has a number the file is the usual one but for that number, and any other rate decodes, better with more bits.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_FreeFormat_DecodesAtAnyBitRate()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            foreach (var (rate, channels, known, others) in new[] { (44100, 2, 128, new[] { 57, 100, 333, 640 }), (24000, 1, 48, new[] { 23, 61, 200 }) })
            {
                float[] sound = Mp3FormSound(rate, channels, 2);
                var usual = new Mp3EncodeOptions { BitrateKbps = known, WriteInfoFrame = false, WriteId3 = false };
                byte[] numbered = await enc.EncodeAsync(sound, channels, rate, usual), free = await enc.EncodeAsync(sound, channels, rate, usual with { FreeFormat = true });
                Equal(numbered.Length, free.Length, "the same frames");
                int differ = 0, frames = 0;
                long size = (rate < 32000 ? 72000L : 144000L) * known;
                for (long at = 0; at < numbered.Length; at = ++frames * size / rate)
                {
                    Equal(numbered[at + 2] & 15, free[at + 2], $"frame {frames}: no number");
                    free[at + 2] = numbered[at + 2];
                }
                for (int i = 0; i < free.Length; i++) differ += free[i] != numbered[i] ? 1 : 0;
                Equal(0, differ, $"{rate} Hz: bytes that differ besides the number");
                double before = 0;
                foreach (int kbps in others)
                {
                    byte[] file = await enc.EncodeAsync(sound, channels, rate, new Mp3EncodeOptions { BitrateKbps = kbps, FreeFormat = true });
                    var heard = await dec.DecodeAsync(file);
                    double snr = heard.Interleaved.Length == sound.Length ? AlignedSnr(sound, heard.Interleaved, channels, 1).Snr : AlignedSnr(sound, heard.Interleaved, channels, 1200).Snr;
                    Console.WriteLine($"[report] {acc.AcceleratorType} {rate} Hz {channels} ch, {kbps} kbps: {file.Length} bytes, {heard.LostFrames} frames lost, {heard.Interleaved.Length} of {sound.Length} samples, {snr:F1} dB");
                    Equal(0, heard.LostFrames, $"{kbps} kbps: lost frames");
                    True(heard.Interleaved.Length >= sound.Length && snr > before, $"{kbps} kbps: {heard.Interleaved.Length} samples, {snr:F1} dB after {before:F1}");
                    before = snr;
                }
            }
            foreach (int kbps in new[] { 7, 10, 641 })
                await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[100], 2, 44100, new Mp3EncodeOptions { BitrateKbps = kbps, FreeFormat = true }), $"{kbps} kbps");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[100], 2, 32000, new Mp3EncodeOptions { BitrateKbps = 600, FreeFormat = true }), "frames of 2700 bytes");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Full hits right out of silence, variable bit rate: a window's gain is large there and its mask far below its largest value. The values have to stay within the 8206 that a file can hold (a mask
    /// that asks for more was taken for one that no step fulfils, and the granule came out thousands of times too fine).
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Mp3EncoderGpu_Vbr_HitsOutOfSilence_StayWithinTheFormat()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (rate, channels) in new[] { (32000, 2), (44100, 1), (22050, 1) })
            {
                // a hit every 0.13 s, each at another place of its granule; between them nothing, or next to nothing
                var random = new Random(rate);
                var sound = new float[rate * channels];
                for (int hit = 0; hit < 7; hit++)
                {
                    int start = (int)((hit + 0.5) * 0.13 * rate) + 97 * hit, length = rate / 100;
                    for (int i = 0; i < length; i++)
                        for (int c = 0; c < channels; c++)
                            sound[(start + i) * channels + c] = (float)(0.95 * Math.Exp(-8.0 * i / length) * (hit % 2 == 0 ? Math.Sin(i * (0.3 + 0.2 * hit)) : random.NextDouble() * 2 - 1));
                }
                if (channels == 2) for (int i = 0; i < sound.Length; i++) sound[i] += (float)(random.NextDouble() - 0.5) * 2e-5f;
                foreach (int quality in new[] { 0, 1, 5, 9 })
                {
                    string name = $"{rate} Hz {channels} ch V{quality}";
                    byte[] file = await enc.EncodeAsync(sound, channels, rate, new Mp3EncodeOptions { VbrQuality = quality });
                    int shorts = Mp3Forms(file).SelectMany(f => f.Units).Count(u => u.Block == 2);
                    var heard = await dec.DecodeAsync(file);
                    double snr = AlignedSnr(sound, heard.Interleaved, channels, 1).Snr, agree = double.NaN;
                    if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
                    {
                        agree = AlignedSnr(heard.Interleaved, FfmpegOracle.DecodeFloat(file, ".mp3"), channels, 1).Snr;
                        if (!(agree > 80)) failures.Add($"{name}: FFmpeg's sound is {agree:F1} dB from ours");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {file.Length} bytes, {snr:F1} dB, {shorts} short granules, {enc.LastRequantFrames} frames quantized again; FFmpeg and Mp3DecoderGpu agree to {agree:F1} dB");
                    if (heard.LostFrames != 0 || shorts == 0 || snr < 12 - quality) failures.Add($"{name}: {heard.LostFrames} frames lost, {shorts} short granules, {snr:F1} dB");
                }
            }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Mixed blocks: every granule beside an attack says so and none without the option; Mp3DecoderGpu and FFmpeg decode the same sound from them, as near to the source as from plain
    /// short blocks (a wrong window, alias or band in the two lowest subbands, where the bass is, would cost tens of dB); the scalefactors' smallest form changes no sample.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_MixedBlocks_DecodeAsWellAsPlainOnes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (rate, channels, kbps) in new[] { (44100, 2, 256), (48000, 1, 160), (32000, 2, 192), (22050, 2, 144), (16000, 1, 80), (12000, 1, 64), (8000, 1, 48) })
            {
                float[] sound = Mp3FormSound(rate, channels, 2);
                for (int i = 0; i < sound.Length; i++) sound[i] = 0.7f * sound[i] + 0.25f * (float)Math.Sin(2 * Math.PI * 110 * (i / channels) / rate);
                foreach (var options in new[] { new Mp3EncodeOptions { BitrateKbps = kbps }, new Mp3EncodeOptions { VbrQuality = 1 } })
                {
                    string name = $"{rate} Hz {channels} ch {(options.VbrQuality is null ? $"{kbps} kbps" : "V1")}";
                    byte[] plain = await enc.EncodeAsync(sound, channels, rate, options), file = await enc.EncodeAsync(sound, channels, rate, options with { MixedBlocks = true });
                    var units = Mp3Forms(file).SelectMany(f => f.Units).ToArray();
                    int shorts = units.Count(u => u.Block == 2), switched = units.Count(u => u.Block != 0), mixed = units.Count(u => u.Mixed != 0);
                    if (Mp3Forms(plain).Any(f => f.Units.Any(u => u.Mixed != 0))) failures.Add($"{name}: mixed blocks without the option");
                    if (shorts == 0 || mixed != (rate == 8000 ? 0 : switched)) failures.Add($"{name}: {shorts} short, {switched} switched and {mixed} mixed granules");
                    var before = await dec.DecodeAsync(plain);
                    var heard = await dec.DecodeAsync(file);
                    double old = AlignedSnr(sound, before.Interleaved, channels, 1).Snr, snr = AlignedSnr(sound, heard.Interleaved, channels, 1).Snr, agree = double.NaN;
                    if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
                    {
                        agree = AlignedSnr(heard.Interleaved, FfmpegOracle.DecodeFloat(file, ".mp3"), channels, 1).Snr;
                        if (!(agree > 80)) failures.Add($"{name}: FFmpeg's sound is {agree:F1} dB from ours");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {plain.Length} bytes and {old:F1} dB with plain short blocks, {file.Length} and {snr:F1} with mixed ones ({shorts} short of {units.Length} granules); FFmpeg and Mp3DecoderGpu agree to {agree:F1} dB");
                    // a hit's bass in one long window takes more bits than in three short ones, and at a constant rate that is quality
                    if (heard.LostFrames != 0 || snr < old - 2.5) failures.Add($"{name}: {heard.LostFrames} frames lost, {snr:F1} dB after {old:F1}");
                    if (options.VbrQuality is null) continue;
                    var fits = options with { MixedBlocks = true };
                    // at the lower rates a frame's 160 kbps do not hold two channels of a hit's noise at any quality
                    int some = rate < 32000 ? 1 : channels;
                    float[] part = some == channels ? sound : sound.Where((_, i) => i % channels == 0).ToArray();
                    fits = fits with { VbrQuality = await Mp3QualityThatFitsAsync(enc, part, some, rate, 1, fits) };
                    byte[] packed = await enc.EncodeAsync(part, some, rate, fits);
                    enc.PlainScalefactors = true;
                    byte[] loose = await enc.EncodeAsync(part, some, rate, fits);
                    enc.PlainScalefactors = false;
                    await Mp3SameSoundAsync(dec, loose, packed, $"{name}, at V{fits.VbrQuality}");
                }
            }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The amplitude of a tone in one channel, between two times.</summary>
    private static double Mp3Tone(float[] sound, int channels, int channel, int rate, double hz, double from, double to)
    {
        double re = 0, im = 0;
        int a = (int)(from * rate), b = Math.Min((int)(to * rate), sound.Length / channels);
        for (int i = a; i < b; i++)
        {
            double window = 1 - Math.Cos(2 * Math.PI * (i - a) / (b - a)), v = sound[i * channels + channel] * window;
            re += v * Math.Cos(2 * Math.PI * hz * i / rate);
            im += v * Math.Sin(2 * Math.PI * hz * i / rate);
        }
        return 2 * Math.Sqrt(re * re + im * im) / (b - a);
    }

    /// <summary>
    /// Intensity stereo: a tone in each high band at its own place between left and right comes back there, at its loudness (MPEG-1 has a place every 15 degrees of atan(right / left), MPEG-2 every 3 dB:
    /// half a step, and a little for the quantizer), by Mp3DecoderGpu and by FFmpeg, which agree; the low tones, one in each channel, stay apart; the file with a variable bit rate gets smaller.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_IntensityStereo_KeepsLoudnessAndPlace()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (rate, kbps, from) in new[] { (44100, 64, 5000), (48000, 96, 6000), (32000, 48, 4000), (22050, 40, 3000), (16000, 32, 2500), (8000, 24, 1200) })
            {
                // Two low tones, each in one channel, one in both with a quarter of a wave between them, and high ones from the left to the right; drum hits in the last second. (The tone in both, at 950 Hz: without it the right (or side) channel
                // would end in MPEG-2's first seven bands, whose mark for "no direction" has less than 5 bits. FFmpeg 8.1 takes that for a direction, against ISO/IEC 13818-3.)
                int n = rate * 3;
                double[] high = rate switch { >= 44100 => new[] { 5600.0, 7000, 8600, 10500, 12800 }, 32000 => new[] { 4700.0, 5900, 7300, 9100 }, 22050 => new[] { 3500.0, 4300, 5300, 6700 }, 16000 => new[] { 2900.0, 3600, 4500, 5600 }, _ => new[] { 1500.0, 1900, 2400, 2900 } };
                if (rate == 48000) high = new[] { 6900.0, 8300, 10200, 12700 };
                double[] left = { 0.05, 0.035, 0.02, 0.008, 0.05 }, right = { 0.006, 0.035, 0.05, 0.05, 0.02 };
                var (hits, _) = Mp3Transients(rate, 2, 3);
                var sound = new float[n * 2];
                for (int i = 0; i < n; i++)
                {
                    double t = 2 * Math.PI * i / rate, l = 0.2 * Math.Sin(300 * t) + 0.04 * Math.Sin(950 * t), r = 0.2 * Math.Sin(470 * t) + 0.04 * Math.Cos(950 * t);
                    for (int k = 0; k < high.Length; k++)
                    {
                        double tone = Math.Sin(high[k] * t);
                        l += left[k] * tone;
                        r += right[k] * tone;
                    }
                    int hit = i - 2 * rate;
                    if (hit >= 0) { l *= 0.05; r *= 0.05; }   // the hits have to stand out for short blocks
                    sound[i * 2] = (float)(l + (hit >= 0 ? 0.6 * hits[hit * 2] : 0));
                    sound[i * 2 + 1] = (float)(r + (hit >= 0 ? 0.2 * hits[hit * 2 + 1] : 0));
                }
                byte[] whole = await enc.EncodeAsync(sound, 2, rate, new Mp3EncodeOptions { VbrQuality = 4 });
                foreach (var options in new[] { new Mp3EncodeOptions { BitrateKbps = kbps }, new Mp3EncodeOptions { VbrQuality = 4 }, new Mp3EncodeOptions { VbrQuality = 3, ChannelMode = Mp3ChannelMode.MidSide }, new Mp3EncodeOptions { VbrQuality = 5, MixedBlocks = true } })
                {
                    string name = $"{rate} Hz {(options.VbrQuality is null ? $"{kbps} kbps" : $"V{options.VbrQuality}")} {options.ChannelMode}{(options.MixedBlocks ? " mixed" : "")} from {from} Hz";
                    byte[] file = await enc.EncodeAsync(sound, 2, rate, options with { IntensityStereoFrom = from });
                    var frames = Mp3Forms(file);
                    if (frames.Any(f => (f.Extension & 1) == 0)) failures.Add($"{name}: {frames.Count(f => (f.Extension & 1) == 0)} of {frames.Count} frames without intensity stereo");
                    if (options.ChannelMode == Mp3ChannelMode.MidSide && frames.Any(f => f.Extension != 3)) failures.Add($"{name}: frames without mid / side");
                    if (frames.All(f => f.Units.All(u => u.Block != 2))) failures.Add($"{name}: no short blocks");
                    var heard = await dec.DecodeAsync(file);
                    var decoded = new List<(string By, float[] Sound)> { ("Mp3DecoderGpu", heard.Interleaved) };
                    double agree = double.NaN;
                    if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
                    {
                        decoded.Add(("FFmpeg", FfmpegOracle.DecodeFloat(file, ".mp3")));
                        agree = AlignedSnr(heard.Interleaved, decoded[1].Sound, 2, 1).Snr;
                        if (!(agree > 80)) failures.Add($"{name}: FFmpeg's sound is {agree:F1} dB from ours");
                    }
                    if (heard.LostFrames != 0) failures.Add($"{name}: {heard.LostFrames} frames lost");
                    double worst = 0;
                    foreach (var (by, samples) in decoded)
                    {
                        for (int k = 0; k < high.Length; k++)
                        {
                            double l = Mp3Tone(samples, 2, 0, rate, high[k], 0.2, 1.8), r = Mp3Tone(samples, 2, 1, rate, high[k], 0.2, 1.8);
                            double loudness = 10 * Math.Log10((l * l + r * r) / (left[k] * left[k] + right[k] * right[k])), place = (Math.Atan2(r, l) - Math.Atan2(right[k], left[k])) * 180 / Math.PI;
                            worst = Math.Max(worst, Math.Abs(place));
                            if (Math.Abs(loudness) > 1.5 || Math.Abs(place) > (rate < 32000 ? 6 : 8.5)) failures.Add($"{name}, {by}: {high[k]} Hz is {loudness:F1} dB too loud and {place:F1} degrees from its place");
                        }
                        double own = Mp3Tone(samples, 2, 0, rate, 300, 0.2, 1.8), other = Mp3Tone(samples, 2, 1, rate, 300, 0.2, 1.8);
                        if (Math.Abs(own - 0.2) > 0.025 || other > 0.01) failures.Add($"{name}, {by}: the low tone of the left channel is {own:F3} there and {other:F3} in the right");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {file.Length} bytes (V4 without: {whole.Length}); high tones up to {worst:F1} degrees from their place; FFmpeg and Mp3DecoderGpu agree to {agree:F1} dB");
                    if (options.VbrQuality == 4 && file.Length >= whole.Length) failures.Add($"{name}: {file.Length} bytes, without {whole.Length}");
                    if (options.VbrQuality is null) continue;
                    enc.PlainScalefactors = true;
                    byte[] loose = await enc.EncodeAsync(sound, 2, rate, options with { IntensityStereoFrom = from });
                    enc.PlainScalefactors = false;
                    await Mp3SameSoundAsync(dec, loose, file, name);
                }
            }
            // frames that cannot hold the directions do without, silence has them, and what makes no sense is refused
            var small = Mp3Forms(await enc.EncodeAsync(Mp3FormSound(22050, 2, 1), 2, 22050, new Mp3EncodeOptions { BitrateKbps = 16, IntensityStereoFrom = 3000 }));
            True(small.All(f => (f.Extension & 1) == 0), "16 kbps at 22050 Hz: directions in frames of 52 bytes");
            byte[] silent = await enc.EncodeAsync(new float[44100 * 2], 2, 44100, new Mp3EncodeOptions { BitrateKbps = 32, IntensityStereoFrom = 0 });
            var nothing = await dec.DecodeAsync(silent);
            True(nothing.LostFrames == 0 && nothing.Interleaved.All(v => v == 0) && Mp3Forms(silent).All(f => (f.Extension & 1) != 0), "silence with directions from the lowest band on");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(new float[100], 2, 44100, new Mp3EncodeOptions { MidSide = false, IntensityStereoFrom = 5000 }), "intensity stereo without joint stereo");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(new float[100], 2, 44100, new Mp3EncodeOptions { IntensityStereoFrom = -1 }), "a negative frequency");
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

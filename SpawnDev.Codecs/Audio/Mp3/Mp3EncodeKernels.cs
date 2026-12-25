// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The MP3 (MPEG-1/2/2.5 Layer III) encoder's kernels, written from ISO/IEC 11172-3 / 13818-3 (no LAME code):
//   * Analysis: the polyphase filterbank (2.4.3.2 / C.1.3: 512-tap window C[i], 64 partial sums, 32-band matrixing),
//     one thread per (channel, time slot, band);
//   * Attack / BlockType: transient detection per granule (both channels jointly) and the block type sequence
//     (long 0, start 1, short 2, stop 3), one thread per granule;
//   * Mdct: frequency inversion of the odd bands, the block type's window and 36 -> 18 MDCT (long, start, stop) or
//     three 12 -> 6 MDCTs (short, stored in the decoder's order: short band, window, frequency), one thread per
//     (channel, granule, band); AliasReduce: the encoder's 8 butterflies between neighbouring bands (not for short
//     blocks), one thread each;
//   * Quantize: one thread per (granule, channel): the global gain that fits the granule's bit budget (binary search),
//     big_values / count1 regions, region split and Huffman tables by least bits;
//   * WriteGranule: one thread per (granule, channel): the granule's Huffman bits into its slot;
//   * PackScalefactors: one thread per (frame, channel): the same scalefactors in the form with the fewest bits
//     (scalefac_scale, preflag, scfsi; MPEG-2's three partitions);
//   * VbrLayout (VBR): one thread: each frame's bit rate, the smallest that holds it with the help of the bit reservoir;
//   * ReservoirBudget (CBR): one thread: every granule's bit budget from its frame's perceptual entropy and the bit
//     reservoir; MainData: one thread: each frame's main_data_begin from the bits really used;
//   * WriteFrame: one thread per frame: header, side info, the granules' bits (into earlier frames' unused bytes when
//     main_data_begin reaches back).
//   * Intensity stereo (an option): the highest bands have one sound for both channels and a direction for each group, in the place of the right channel's scalefactors.
//   * Mixed blocks (an option): the two lowest subbands of a short granule, and of the start and stop granules beside it,
//     keep the long window; its groups are 8 long bands (MPEG-2: 6), then the (short band, window) pairs from short band 3 on.
//
// A granule's "groups" are its scalefactor bands: 22 long bands, or for a short granule the 39 (short band, window)
// pairs in the decoder's order (group q = short band * 3 + window), 36 of them with scalefactors (short band 12 has
// none).

using ILGPU;
using ILGPU.Algorithms;

namespace SpawnDev.Codecs.Audio.Mp3;

/// <summary>Kernels of the MP3 encoder (see the file header).</summary>
public static class Mp3EncodeKernels
{
    /// <summary>Per-(granule, channel) side info ints.</summary>
    public const int SPart23 = 0, SBigValues = 1, SGlobalGain = 2, SScfCompress = 3, STable0 = 4, STable1 = 5, STable2 = 6,
        SRegion0 = 7, SRegion1 = 8, SCount1Table = 9, SBudget = 10, SScfScale = 11, SScf = 12, SRequant = 51, SBlockType = 52,
        SSubGain = 53, SPart2 = 56, SPreflag = 57, SShare = 58, SMixed = 59, SHold = 60, SPos = 61, SideInts = 100;

    // intensity stereo, in the right channel's unit: SHold, the most bits that its scalefactors with the directions need (0: none has a direction); from SPos on, per group, the direction + 1,
    // or 0 for a group that both channels have. In a unit's work view a direction d is -8 - d, one that says "none" (MPEG-2: all ones) NoDirection.
    private const int NoDirection = -4;

    /// <summary>Allowed-noise floats per (granule, channel) (one per group: 22 long, 39 short).</summary>
    public const int XStride = 39;

    /// <summary>The VBR layout's meta view (longs): total bytes of the audio frames, frames with granules to quantize again, the reservoir's bytes.</summary>
    public const int VAudioBytes = 0, VRequantFrames = 1, VReservoir = 2, VMeta = 3;

    /// <summary>
    /// A frame and the bytes before it that its main data reaches back to: no more than this. It is the largest frame there is (320 kbps at 32 kHz, 160 kbps at 8 kHz), so every decoder
    /// has room for it.
    /// </summary>
    public const int DecoderBytes = 1440;

    /// <summary><see cref="WriteFrameKernel"/>'s header bits: CRC, private, copyright, original; from <see cref="HEmphasis"/> on the emphasis, from <see cref="HMode"/> on the channel mode.</summary>
    public const int HCrc = 1, HPrivate = 2, HCopyright = 4, HOriginal = 8, HEmphasis = 4, HMode = 6;

    /// <summary>The psychoacoustic constants view (floats): per long band the Bark centre [0..22) and the threshold of
    /// hearing as an MDCT energy [22..44); the same per short band [44..57), [57..70).</summary>
    public const int PBark = 0, PAth = 22, PSBark = 44, PSAth = 57, PsyConsts = 70;

    /// <summary>The psychoacoustic model's scratch floats per unit: group energies (39), tonalities (39).</summary>
    public const int ScratchFloats = 78;

    /// <summary>Ints of the quantizer's per-unit work view: group-over flags (39), best scalefactors (36), and what the next launch goes on with (7).</summary>
    public const int WorkInts = 82;

    // what a granule's outer loop goes on with in the next launch, after those 75
    private const int WPhase = 75, WIter = 76, WGainMin = 77, WOver = 78, WOverDb = 79, WGain = 80, WScale = 81;
    private const int Amplifying = 0, Choosing = 1, Finished = 2;

    /// <summary>The most iterations of the outer loop.</summary>
    private const int OuterIterations = 64;

    /// <summary>Launches of <see cref="QuantizeKernel"/> that finish every granule: the outer loop's, and one for what follows it.</summary>
    public static int QuantizeLaunches(int iterations) => (OuterIterations + iterations - 1) / iterations + 1;

    /// <summary>A granule's block type, with <see cref="MixedShort"/> for a short one with mixed blocks: which groups it has.</summary>
    private static int Kind(ArrayView<int> side, long s) => (side[s + SBlockType] == 2) & (side[s + SMixed] != 0) ? MixedShort : side[s + SBlockType];

    /// <summary>
    /// Largest scalefactor of a group: long bands 15 in 0..10, 7 in 11..20 (4 / 3 bits), none in band 21; short groups 15
    /// in short bands 0..5, 7 in 6..11 (MPEG-1 slen1 / slen2; MPEG-2 partitions of 9 values, slen1 / slen2 up to 4 bits,
    /// slen3 / slen4 up to 3), none in short band 12. Mixed: 15 in the long bands and short bands 3..5.
    /// </summary>
    private static int ScfMax(ArrayView<int> tables, int bt, int q) => q < Quarter(tables, bt, 2) ? 15 : (q < Quarter(tables, bt, 4) ? 7 : 0);

    /// <summary>Groups of a granule: 22 long bands, 39 (short band, window) pairs, or a mixed one's 38 (MPEG-2: 36).</summary>
    private static int Groups(ArrayView<int> tables, int bt) => bt == 2 ? 39 : (bt == MixedShort ? tables[IMixedLong] + 30 : 22);

    /// <summary>Groups with a scalefactor: 21 long, 36 short, 35 mixed (MPEG-2: 33).</summary>
    private static int ScfCount(ArrayView<int> tables, int bt) => Quarter(tables, bt, 4);

    /// <summary>
    /// First scalefactor of a granule's four quarters: a long one's that two granules can share (scfsi), a short one's, a mixed one's (its long bands are the first). Up to the third
    /// quarter MPEG-1's first length holds, then the second.
    /// </summary>
    private static int Quarter(ArrayView<int> tables, int bt, int k) => bt == 2 ? 9 * k : (k == 0 ? 0 : (bt == MixedShort ? tables[IMixedLong] + 9 * k - 9 : 5 * k + 1));

    /// <summary>First line of group q (q = Groups gives 576).</summary>
    private static int GroupLo(ArrayView<int> tables, int bt, int q) => tables[(bt == 2 ? IGroup : (bt == MixedShort ? IMixed : IBounds)) + q];

    /// <summary>What the subblock gain of a group's window amplifies, as a power of two; long bands have none.</summary>
    private static float WindowGain(ArrayView<int> side, long s, ArrayView<int> tables, int bt, int q)
    {
        int from = bt == 2 ? 0 : (bt == MixedShort ? tables[IMixedLong] : 39);
        return q >= from ? 2f * side[s + SSubGain + (q - from) % 3] : 0f;
    }

    /// <summary>Bytes of one granule's main-data slot (part2_3_length is at most 4095 bits).</summary>
    public const int SlotBytes = 512;

    /// <summary>The constants view (floats): C window [0..512), M matrix 32 x 64 [512..2560), MDCT cos 18 x 36
    /// [2560..3208), long window sin 36 [3208..3244), cs 8 [3244..3252), ca 8 [3252..3260), start window 36
    /// [3260..3296), stop window 36 [3296..3332), short window 12 [3332..3344), short MDCT cos 6 x 12 [3344..3416).</summary>
    public const int FWin = 0, FMat = 512, FCos = 2560, FSin = 3208, FCs = 3244, FCa = 3252, FStart = 3260, FStop = 3296,
        FShortWin = 3332, FShortCos = 3344,
        FPow43 = 3416,   // q^(4/3) for q = 0..8206 (the dequantizer's power, exact from the host)
        FloatConsts = 3416 + 8207;

    /// <summary>The int tables view: Huffman codes [0..8192) (32 x 256), lengths [8192..16384), linbits [16384..16416),
    /// max value [16416..16448), count1 codes [16448..16480), count1 lengths [16480..16512), long band bounds of the
    /// stream's rate [16512..16535), short band bounds within one window [16535..16549), the 39 short groups' first
    /// lines in a granule (+ 576) [16549..16589), the pre-emphasis of the long bands [16589..16611), the
    /// first lines of a mixed granule's groups (+ 576) [16611..16651) and how many of them are long bands.</summary>
    public const int IHCode = 0, IHLen = 8192, ILinbits = 16384, IMax = 16416, IC1Code = 16448, IC1Len = 16480, IBounds = 16512,
        IShort = 16535, IGroup = 16549, IPretab = 16589, IMixed = 16611, IMixedLong = 16651, IntConsts = 16652;

    /// <summary>What <see cref="Kind"/> calls a short granule with mixed blocks.</summary>
    private const int MixedShort = 4;

    // ------------------------------------------------------------------ math through Exp2 / Log2 only
    // CUDA maps Exp2 / Log2 to native instructions; WebGPU / WebGL compute Log2 in software (SpawnDev.ILGPU, 1 ulp): keep
    // logarithms out of per-value loops. Log, Log10, Exp and Pow need ILGPU.Algorithms on CUDA.

    private static float PowP(float a, float b) => a <= 0 ? 0 : XMath.Exp2(b * XMath.Log2(a));
    private static float Ln(float x) => XMath.Log2(x) * 0.6931472f;
    private static float Lg10(float x) => XMath.Log2(x) * 0.30103f;
    private static float Exp(float x) => XMath.Exp2(x * 1.442695f);
    private static float Exp10(float x) => XMath.Exp2(x * 3.321928f);

    // ------------------------------------------------------------------ analysis filterbank

    /// <summary>
    /// One thread per (channel, slot, i in 0..63): the partial sum Y[i] = sum_j C[i + 64 j] * X[i + 64 j] of time slot t,
    /// where X[m] = input[32 t + 31 - m] of the channel (zero outside the input). y[(c * slots + t) * 64 + i].
    /// </summary>
    public static void PolyphaseKernel(Index1D index, ArrayView<float> pcm, ArrayView<float> consts, ArrayView<float> y,
        int channels, long samples, int slots, long first)
    {
        long id = first + index;
        int i = (int)(id % 64);
        long rest = id / 64;
        long t = rest % slots;
        int c = (int)(rest / slots);
        long newest = 32L * t + 31;
        float acc = 0;
        for (int j = 0; j < 8; j++)
        {
            int m = i + 64 * j;
            long n = newest - m;
            if (n >= 0 && n < samples) acc += consts[FWin + m] * pcm[n * channels + c];
        }
        y[id] = acc;
    }

    /// <summary>One thread per (channel, slot, band k): S[k] = sum_i M[k][i] * Y[i]; sub[(c * slots + t) * 32 + k].</summary>
    public static void MatrixKernel(Index1D index, ArrayView<float> y, ArrayView<float> consts, ArrayView<float> sub, long first)
    {
        long id = first + index;
        int k = (int)(id % 32);
        long ct = id / 32;
        float s = 0;
        for (int i = 0; i < 64; i++) s += consts[FMat + k * 64 + i] * y[ct * 64 + i];
        sub[id] = s;
    }

    // ------------------------------------------------------------------ window switching

    /// <summary>
    /// One thread per granule: whether its signal holds an attack (both channels together, so mid / side keeps working).
    /// Granule g's MDCT window spans input samples about 576 (g - 1) - 225 .. 576 (g + 1) - 225 (subband slot t's newest
    /// sample is 32 t + 31, its 512-tap window centred 256 earlier); its three short windows cover the middle
    /// 576 g - 608 .. 576 g + 160, a start window before them reaches 576 g - 416 and a stop window after them starts at
    /// 576 g - 32. So an attack at [576 g - 416, 576 g + 160) belongs to granule g. Energies of 128-sample blocks at a hop
    /// of 64 (block m = samples [64 m, 64 m + 128), centre 64 m + 64): block m is an attack when its energy is over 8 times
    /// the mean of the four blocks of the 512 samples before it (m - 2, -4, -6, -8) and above a floor of about -70 dBFS,
    /// either in the signal or in its first difference (a high-pass that catches a click over a loud bass note). Blocks
    /// whose history starts before the input (m &lt; 8) are not judged. attack[g] = 1 / 0.
    /// </summary>
    public static void AttackKernel(Index1D index, ArrayView<float> pcm, ArrayView<int> attack, int channels, long samples, int first)
    {
        int g = first + index;
        float floor = 1.3e-5f * channels;
        int found = 0;
        // a block whose history reaches before the input is not judged: the zeros there are padding, not a quiet passage
        // (and pre-echo before sample 0 falls in the decoder delay that gapless decoding trims)
        for (long m = XMath.Max(9L * g - 7, 8L); m <= 9L * g + 1 && found == 0; m++)
        {
            BlockEnergy(pcm, channels, samples, 64 * m, out float e, out float d);
            float pe = 0, pd = 0;
            for (int j = 2; j <= 8; j += 2)
            {
                BlockEnergy(pcm, channels, samples, 64 * (m - j), out float ej, out float dj);
                pe += ej;
                pd += dj;
            }
            pe *= 0.25f;
            pd *= 0.25f;
            if ((e > floor && e > 8f * pe) || (d > floor && d > 8f * pd)) found = 1;
        }
        attack[g] = found;
    }

    /// <summary>Energy of samples [start, start + 128) over the channels (zero outside the input), and of the first difference.</summary>
    private static void BlockEnergy(ArrayView<float> pcm, int channels, long samples, long start, out float e, out float d)
    {
        e = 0;
        d = 0;
        for (long n = start; n < start + 128; n++)
        {
            if (n < 0 || n >= samples) continue;
            for (int c = 0; c < channels; c++)
            {
                float x = pcm[n * channels + c];
                float prev = n > 0 ? pcm[(n - 1) * channels + c] : 0f;
                e += x * x;
                d += (x - prev) * (x - prev);
            }
        }
    }

    /// <summary>
    /// One thread per granule: the block type of every channel (side[SBlockType]). Short (2) where an attack is, and
    /// between two attacks (a granule there could be neither a start nor a stop); start (1) before a short granule, stop
    /// (3) after one, long (0) elsewhere. The window halves of neighbours then always match (the right half of a start or
    /// a short granule is short, of a stop or a long granule long). With <paramref name="mixed"/> 1 all of them have mixed blocks.
    /// </summary>
    public static void BlockTypeKernel(Index1D index, ArrayView<int> attack, ArrayView<int> side, int granules, int channels, int first, int mixed)
    {
        int g = first + index;
        int bt = IsShort(attack, g, granules) ? 2
            : IsShort(attack, g + 1, granules) ? 1
            : IsShort(attack, g - 1, granules) ? 3 : 0;
        for (int c = 0; c < channels; c++)
        {
            side[((long)g * channels + c) * SideInts + SBlockType] = bt;
            side[((long)g * channels + c) * SideInts + SMixed] = bt != 0 ? mixed : 0;
        }
    }

    private static bool IsShort(ArrayView<int> attack, int g, int granules)
    {
        if (g < 0 || g >= granules) return false;
        if (attack[g] != 0) return true;
        return g > 0 && g + 1 < granules && attack[g - 1] != 0 && attack[g + 1] != 0;
    }

    // ------------------------------------------------------------------ MDCT

    /// <summary>Subband sample i (0..35) of granule g's window: slot (g - 1) * 18 + i, odd bands' odd samples inverted.</summary>
    private static float WindowSample(ArrayView<float> sub, int c, int slots, int sb, int g, int i)
    {
        int t = (g - 1) * 18 + i;
        if (t < 0) return 0;
        float v = sub[((long)c * slots + t) * 32 + sb];
        return (sb & 1) != 0 && (i & 1) != 0 ? -v : v;   // frequency inversion (time index within the granule: i % 18)
    }

    /// <summary>
    /// One thread per (channel, granule, band): the 36 subband samples of granules g - 1 and g (zeros before the first),
    /// odd bands' odd time samples inverted, then by the granule's block type: the long (0), start (1) or stop (3) window
    /// and the 36 -> 18 MDCT into xr[unit * 576 + band * 18 + k]; or (short, 2) three 12-point MDCTs over samples
    /// 6 + 6 w .. 17 + 6 w with the short sine window, X_w[k] = sum z_w[i] cos(pi / 24 (2 i + 7)(2 k + 1)) / 3, whose
    /// frequency f = band * 6 + k goes to the decoder's order: short band, window, frequency.
    /// </summary>
    public static void MdctKernel(Index1D index, ArrayView<float> sub, ArrayView<float> consts, ArrayView<float> xr, ArrayView<int> side,
        ArrayView<int> tables, int granules, int slots, int channels, long first)
    {
        long id = first + index;
        int sb = (int)(id % 32);
        long rest = id / 32;
        int g = (int)(rest % granules);
        int c = (int)(rest / granules);
        long unit = (long)g * channels + c;
        long outAt = unit * 576;
        int bt = side[unit * SideInts + SBlockType];
        // mixed blocks: the two lowest subbands have the long window
        if ((side[unit * SideInts + SMixed] != 0) & (sb < 2)) bt = 0;
        if (bt != 2)
        {
            int win = bt == 1 ? FStart : bt == 3 ? FStop : FSin;
            for (int k = 0; k < 18; k++)
            {
                float acc = 0;
                for (int i = 0; i < 36; i++) acc += WindowSample(sub, c, slots, sb, g, i) * consts[win + i] * consts[FCos + k * 36 + i];
                xr[outAt + sb * 18 + k] = acc;
            }
            return;
        }
        for (int w = 0; w < 3; w++)
        {
            for (int k = 0; k < 6; k++)
            {
                float acc = 0;
                for (int i = 0; i < 12; i++)
                    acc += WindowSample(sub, c, slots, sb, g, 6 + 6 * w + i) * consts[FShortWin + i] * consts[FShortCos + k * 12 + i];
                int f = sb * 6 + k;
                int sfb = 0;
                while (sfb < 12 && tables[IShort + sfb + 1] <= f) sfb++;
                xr[outAt + tables[IGroup + sfb * 3 + w] + f - tables[IShort + sfb]] = acc;
            }
        }
    }

    /// <summary>
    /// One thread per (channel-granule, boundary sb 0..30, butterfly i 0..7): the encoder's alias reduction (long, start
    /// and stop granules; a short granule has none, one with mixed blocks that between its two long subbands).
    /// </summary>
    public static void AliasReduceKernel(Index1D index, ArrayView<float> xr, ArrayView<float> consts, ArrayView<int> side, long first)
    {
        long id = first + index;
        int i = (int)(id % 8);
        long rest = id / 8;
        int sb = (int)(rest % 31);
        long cg = rest / 31;
        if ((side[cg * SideInts + SBlockType] == 2) & ((sb != 0) | (side[cg * SideInts + SMixed] == 0))) return;
        long a = cg * 576 + sb * 18 + 17 - i, b = cg * 576 + (sb + 1) * 18 + i;
        float bu = xr[a], bd = xr[b];
        float cs = consts[FCs + i], ca = consts[FCa + i];
        xr[a] = bu * cs + bd * ca;
        xr[b] = bd * cs - bu * ca;
    }

    // ------------------------------------------------------------------ frame layout (CBR)

    /// <summary>
    /// One thread per frame (and one more for the end): the frame's byte offset f * coeff * kbps / rate (a padding byte
    /// where the running total needs it), its bit rate index and padding bit, and the bit budget of each of its
    /// granule-channels: the frame's main data shared by perceptual entropy (SplitBudget). <paramref name="before"/>: frames before the first of these, which the padding
    /// counts from (a stream's later parts).
    /// </summary>
    public static void FrameLayoutKernel(Index1D index, ArrayView<long> frameOffsets, ArrayView<int> frameInfo, ArrayView<int> side,
        ArrayView<float> pe, long frames, long num, int sampleRate, int bitrateIndex, int sideBytes, int granulesPerFrame, int channels,
        long baseOffset, long before)
    {
        long f = index;
        long t0 = (before + f) * num / sampleRate;
        frameOffsets[f] = baseOffset + t0 - before * num / sampleRate;
        if (f >= frames) return;
        long size = (before + f + 1) * num / sampleRate - t0;
        frameInfo[f * 2] = bitrateIndex;
        frameInfo[f * 2 + 1] = (int)(size - num / sampleRate);
        SplitBudget(side, pe, f * granulesPerFrame * channels, granulesPerFrame * channels, (int)((size - 4 - sideBytes) * 8));
    }

    /// <summary>
    /// Share <paramref name="bits"/> among the <paramref name="count"/> granule-channels from unit <paramref name="u0"/> by
    /// perceptual entropy (weight PE + a quarter of their mean PE + 1, so a near-silent one keeps a little), at most 4095
    /// each: what a capped one cannot take goes to the others by their weights.
    /// </summary>
    private static void SplitBudget(ArrayView<int> side, ArrayView<float> pe, long u0, int count, int bits)
    {
        float mean = 0;
        for (int u = 0; u < count; u++) mean += pe[u0 + u];
        mean /= count;
        int left = bits;   // but for what the directions of intensity stereo need
        for (int u = 0; u < count; u++) left -= side[(u0 + u) * SideInts + SHold];
        float weights = 0;
        for (int u = 0; u < count; u++)
        {
            weights += pe[u0 + u] + 0.25f * mean + 1f;
            side[(u0 + u) * SideInts + SBudget] = -1;   // not yet assigned
        }
        // assign in rounds: a unit whose share reaches the cap takes 4095 and leaves the round's rest to the others
        for (int round = 0; round < count && left > 0 && weights > 0; round++)
        {
            bool capped = false;
            for (int u = 0; u < count; u++)
            {
                long s = (u0 + u) * SideInts;
                if (side[s + SBudget] >= 0) continue;
                float wgt = pe[u0 + u] + 0.25f * mean + 1f;
                if (left * (wgt / weights) >= 4095f)
                {
                    side[s + SBudget] = 4095;
                    left -= 4095;
                    weights -= wgt;
                    capped = true;
                }
            }
            if (!capped) break;
        }
        int given = 0, lastOpen = -1;
        for (int u = 0; u < count; u++)
        {
            long s = (u0 + u) * SideInts;
            if (side[s + SBudget] >= 0) continue;
            int b = weights > 0 ? (int)(XMath.Max(left, 0) * ((pe[u0 + u] + 0.25f * mean + 1f) / weights)) : 0;
            side[s + SBudget] = b;
            given += b;
            lastOpen = u;
        }
        // rounding remainder to the last open unit
        if (lastOpen >= 0)
        {
            long s = (u0 + lastOpen) * SideInts;
            side[s + SBudget] = XMath.Min(4095, side[s + SBudget] + XMath.Max(left, 0) - given);
        }
        for (int u = 0; u < count; u++)
        {
            long s = (u0 + u) * SideInts;
            side[s + SBudget] = XMath.Min(4095, side[s + SBudget] + side[s + SHold]);
        }
    }

    // ------------------------------------------------------------------ psychoacoustic model (MDCT domain)

    /// <summary>
    /// One thread per (granule, channel): the noise each long scalefactor band may carry (xmin, in MDCT energy), from the
    /// granule's own spectrum. Band energies; tonality from the spectral flatness of a band's lines (white noise sits
    /// near -5.5 dB, a tone far below); energy spread across bands with Schroeder's spreading function in Bark; the
    /// threshold below the spread energy by ISO model 2's offsets (18 dB under tonal maskers, 6 dB under noise); never
    /// below the threshold of hearing. <paramref name="quality"/> scales the result (1 = the model's threshold).
    /// A short granule gets the same per (short band, window): each window's threshold comes from its own spectrum only,
    /// so the quiet window before an attack keeps a low threshold (the pre-echo it may carry). xmin[unit * XStride + q].
    /// <paramref name="scratch"/> holds ScratchFloats per unit (group energies, tonalities).
    /// </summary>
    public static void PsyKernel(Index1D i0, ArrayView<float> xr, ArrayView<int> tables, ArrayView<int> side, ArrayView<float> psy,
        ArrayView<float> scratch, ArrayView<float> xmin, float quality, int first)
    {
        int index = first + i0;
        long at = (long)index * 576;
        long so = (long)index * ScratchFloats;
        long xo = (long)index * XStride;
        int bt = Kind(side, (long)index * SideInts), groups = Groups(tables, bt);
        for (int q = 0; q < groups; q++)
        {
            int lo = GroupLo(tables, bt, q), hi = GroupLo(tables, bt, q + 1);
            float e = 0, logSum = 0;
            for (int i = lo; i < hi; i++)
            {
                float v = xr[at + i] * xr[at + i];
                e += v;
                logSum += Ln(v + 1e-30f);
            }
            int n = hi - lo;
            float sfmDb = 10f * Lg10(Exp(logSum / n) / (e / n + 1e-30f) + 1e-30f);
            scratch[so + q] = e;
            scratch[so + 39 + q] = XMath.Clamp((sfmDb + 5.5f) / -25f, 0f, 1f);
        }
        // long: 22 bands, one "window"; short: 13 bands in each of 3 windows (group = band * 3 + window); mixed: its long bands, then its short ones by themselves
        for (int part = 0; part < (bt == MixedShort ? 2 : 1); part++)
        {
            bool inShort = (bt == 2) | (part == 1);
            int from = part == 1 ? 3 : 0, bands = inShort ? 13 : (bt == MixedShort ? tables[IMixedLong] : 22), windows = inShort ? 3 : 1;
            int barkAt = inShort ? PSBark : PBark, athAt = inShort ? PSAth : PAth, at0 = part == 1 ? tables[IMixedLong] - 9 : 0;
            for (int w = 0; w < windows; w++)
            {
                for (int b = from; b < bands; b++)
                {
                    float zb = psy[barkAt + b];
                    float spread = 0, toneWeighted = 0;
                    for (int j = from; j < bands; j++)
                    {
                        float ej = scratch[so + at0 + j * windows + w];
                        if (ej <= 0) continue;
                        float dz = zb - psy[barkAt + j] + 0.474f;
                        float sfDb = 15.81f + 7.5f * dz - 17.5f * XMath.Sqrt(1f + dz * dz);
                        if (sfDb < -60f) continue;
                        float wt = ej * Exp10(sfDb / 10f);
                        spread += wt;
                        toneWeighted += wt * scratch[so + 39 + at0 + j * windows + w];
                    }
                    float t = spread > 0 ? toneWeighted / spread : 0;
                    float offsetDb = 18f * t + 6f * (1 - t);
                    float thr = spread * Exp10(-offsetDb / 10f);
                    xmin[xo + at0 + b * windows + w] = XMath.Max(thr, psy[athAt + b]) * quality;
                }
            }
            // pre-echo control between short windows: a window's noise spreads over all of its 384 samples, the part before
            // an attack included, so it may not exceed twice the previous window's allowed noise; backward masking covers a
            // little pre-echo, so the window's own threshold drops by at most 15 dB (an onset from digital silence does not
            // demand lossless coding)
            for (int w = 1; w < windows; w++)
                for (int b = from; b < bands; b++)
                {
                    float own = xmin[xo + at0 + b * windows + w];
                    xmin[xo + at0 + b * windows + w] = XMath.Max(XMath.Min(own, 2f * xmin[xo + at0 + b * windows + w - 1]), own * (1f / 32f));
                }
        }
        for (int q = groups; q < XStride; q++) xmin[xo + q] = 0;
    }

    /// <summary>One thread per group: the noise it may carry for an average bit rate, a multiple of the model's.</summary>
    public static void ScaleMasksKernel(Index1D i, ArrayView<float> model, ArrayView<float> xmin, float factor, long first) => xmin[first + i] = model[first + i] * factor;

    // ------------------------------------------------------------------ Info / Xing frame (gapless + seek data)

    /// <summary>InfoFrameKernel's parameter view (longs).</summary>
    public const int InfoVersion = 0, InfoRate = 1, InfoBitrate = 2, InfoChannels = 3, InfoSide = 4, InfoBytes = 5, InfoFrames = 6,
        InfoTotal = 7, InfoVbr = 8, InfoDelay = 9, InfoPadding = 10, InfoNum = 11, InfoHz = 12, InfoParams = 13;

    /// <summary>The CRC-16 the Info frame's extension carries (polynomial 0x8005 bit-reversed, initial 0).</summary>
    private static int Crc16Step(int crc, int b, ArrayView<int> table) => ((crc >> 8) ^ table[(crc ^ b) & 0xFF]) & 0xFFFF;

    /// <summary>Bytes of a CRC segment.</summary>
    public const int CrcSegment = 1024;

    /// <summary>
    /// The CRC-16 of the audio frames, first pass: thread = a segment of <see cref="CrcSegment"/> bytes from <paramref name="start"/> on, each by itself. The
    /// segments end where the file does, and the first may start before the audio (<paramref name="from"/>): zeros in front change nothing.
    /// </summary>
    public static void MusicCrcKernel(Index1D i, ArrayView<byte> output, ArrayView<int> table, ArrayView<int> segments, long start, long from)
    {
        int index = i;
        long at = start + (long)index * CrcSegment;
        int crc = 0;
        for (int k = 0; k < CrcSegment; k++) crc = Crc16Step(crc, at + k < from ? 0 : output[at + k], table);
        segments[index] = crc;
    }

    /// <summary>Second pass: one thread appends the segments to the CRC in state[0], which a segment of zeros takes to what <paramref name="shift"/> says (<see cref="CrcShiftTable"/>).</summary>
    public static void MusicCrcJoinKernel(Index1D _, ArrayView<int> segments, ArrayView<int> shift, ArrayView<int> state, int count)
    {
        int crc = state[0];
        for (int i = 0; i < count; i++) crc = shift[crc & 0xFF] ^ shift[256 + (crc >> 8)] ^ segments[i];
        state[0] = crc;
    }

    /// <summary>
    /// One thread: <paramref name="total"/>[0], the CRC of a stream's audio so far, with the next <paramref name="bytes"/>, whose own is <paramref name="part"/>[0]: the CRC of so many zeros after
    /// what came before (whole segments by <paramref name="shift"/>, the rest one by one), and the part's.
    /// </summary>
    public static void MusicCrcAppendKernel(Index1D _, ArrayView<int> total, ArrayView<int> part, ArrayView<int> shift, ArrayView<int> table, long bytes)
    {
        int crc = total[0], segments = (int)(bytes / CrcSegment), rest = (int)(bytes % CrcSegment);
        for (int i = 0; i < segments; i++) crc = shift[crc & 0xFF] ^ shift[256 + (crc >> 8)];
        for (int i = 0; i < rest; i++) crc = Crc16Step(crc, 0, table);
        total[0] = crc ^ part[0];
    }

    /// <summary>One thread per byte: to[at + i] = from[start + i].</summary>
    public static void MoveBytesKernel(Index1D i, ArrayView<byte> from, ArrayView<byte> to, long start, long at) => to[at + i] = from[start + i];

    /// <summary>What a CRC becomes over <see cref="CrcSegment"/> zero bytes: the part of its low byte (256 entries), and of its high byte. A CRC is linear, so the bits' parts add up.</summary>
    public static int[] CrcShiftTable()
    {
        var bits = new int[16];
        for (int b = 0; b < 16; b++)
        {
            int c = 1 << b;
            for (int k = 0; k < 8 * CrcSegment; k++) c = (c & 1) != 0 ? (c >> 1) ^ 0xA001 : c >> 1;
            bits[b] = c;
        }
        var t = new int[512];
        for (int v = 0; v < 256; v++)
            for (int b = 0; b < 8; b++)
                if ((v >> b & 1) != 0) { t[v] ^= bits[b]; t[256 + v] ^= bits[8 + b]; }
        return t;
    }

    /// <summary>
    /// One thread: the Info frame at output[0..infoBytes): an MPEG frame header (the stream's version, rate and channel
    /// layout; stereo or mono mode, no CRC, original 0) and zeroed side info, then at +sideBytes + 4: "Info" (constant
    /// bit rate) or "Xing" (variable), flags 0x0F, the audio frame count, the byte count (Info frame included), the
    /// 100-entry seek table (entry i: 256 * end of audio frame floor(i * frames / 100) / bytes, entry 0 = 0), quality 0;
    /// then the LAME-format extension: a 9-byte encoder string, encoder delay / padding (12 + 12 bits), the music length
    /// (= the byte count), the CRC-16 of the audio frames (state[0]) and the CRC-16 of the frame's first 190 bytes (this field 0, and what a shorter frame does not have).
    /// </summary>
    public static void InfoFrameKernel(Index1D _, ArrayView<byte> output, ArrayView<long> frameOffsets, ArrayView<byte> encoderName,
        ArrayView<int> table, ArrayView<int> state, ArrayView<long> p)
    {
        int version = (int)p[InfoVersion], rateIndex = (int)p[InfoRate], bitrateIndex = (int)p[InfoBitrate];
        int channels = (int)p[InfoChannels], sideBytes = (int)p[InfoSide], infoBytes = (int)p[InfoBytes];
        long frames = p[InfoFrames], totalBytes = p[InfoTotal];
        int vbr = (int)p[InfoVbr], delay = (int)p[InfoDelay], padding = (int)p[InfoPadding];
        for (int i = 0; i < infoBytes; i++) output[i] = 0;
        output[0] = 0xFF;
        output[1] = (byte)(0xE0 | (version << 3) | (1 << 1) | 1);       // layer III, no CRC
        output[2] = (byte)((bitrateIndex << 4) | (rateIndex << 2));
        output[3] = (byte)(channels == 1 ? 0xC0 : 0x00);
        int x = 4 + sideBytes;
        if (vbr != 0) { output[x] = (byte)'X'; output[x + 1] = (byte)'i'; output[x + 2] = (byte)'n'; output[x + 3] = (byte)'g'; }
        else { output[x] = (byte)'I'; output[x + 1] = (byte)'n'; output[x + 2] = (byte)'f'; output[x + 3] = (byte)'o'; }
        PutBe32(output, x + 4, 0x0F);
        PutBe32(output, x + 8, (uint)frames);
        PutBe32(output, x + 12, (uint)totalBytes);
        for (int i = 0; i < 100; i++)
        {
            long v = 0;
            if (i > 0)
            {
                long j = (long)i * frames / 100;
                // a constant bit rate's frames lie where its bytes a frame say
                v = (vbr != 0 ? frameOffsets[j + 1] : infoBytes + (j + 1) * p[InfoNum] / p[InfoHz]) * 256 / totalBytes;
                if (v > 255) v = 255;
            }
            output[x + 16 + i] = (byte)v;
        }
        PutBe32(output, x + 116, 0);                                       // quality
        int e = x + 120;
        for (int i = 0; i < 9; i++) output[e + i] = encoderName[i];
        output[e + 21] = (byte)(delay >> 4);
        output[e + 22] = (byte)(((delay & 15) << 4) | ((padding >> 8) & 15));
        output[e + 23] = (byte)padding;
        PutBe32(output, e + 28, (uint)totalBytes);
        int music = state[0];
        output[e + 32] = (byte)(music >> 8);
        output[e + 33] = (byte)music;
        int crc = 0;
        for (int i = 0; i < 190; i++) crc = Crc16Step(crc, i < infoBytes ? output[i] : 0, table);   // (as others have it: a shorter frame goes on with zeros)
        output[e + 34] = (byte)(crc >> 8);
        output[e + 35] = (byte)crc;
    }

    private static void PutBe32(ArrayView<byte> o, long at, uint v)
    {
        o[at] = (byte)(v >> 24); o[at + 1] = (byte)(v >> 16); o[at + 2] = (byte)(v >> 8); o[at + 3] = (byte)v;
    }

    // ------------------------------------------------------------------ perceptual entropy

    /// <summary>
    /// One thread per (granule, channel): the perceptual entropy of the granule, sum over its groups (long bands or short
    /// band-windows) of width * log2(1 + energy / allowed noise): an estimate of the bits it needs to keep its noise
    /// under the masks.
    /// </summary>
    public static void PerceptualEntropyKernel(Index1D i0, ArrayView<float> xr, ArrayView<float> xmin, ArrayView<int> tables,
        ArrayView<int> side, ArrayView<float> pe, int first)
    {
        int index = first + i0;
        long at = (long)index * 576;
        int bt = Kind(side, (long)index * SideInts);
        float total = 0;
        for (int b = 0; b < Groups(tables, bt); b++)
        {
            int lo = GroupLo(tables, bt, b), hi = GroupLo(tables, bt, b + 1);
            float e = 0;
            for (int i = lo; i < hi; i++) e += xr[at + i] * xr[at + i];
            float allowed = xmin[(long)index * XStride + b];
            if (allowed > 0 && e > allowed) total += (hi - lo) * XMath.Log2(1f + e / allowed);
        }
        pe[index] = total;
    }

    // ------------------------------------------------------------------ mid / side stereo

    /// <summary>
    /// One thread per frame (stereo): mid / side when it concentrates the energy, i.e. when the smaller of the mid and side
    /// energies is below 40 % of the smaller of left and right (identical or opposite channels give a near-empty mid or side;
    /// independent channels of equal power do not). Then, for every granule of the frame, M = (L + R) / sqrt 2 and
    /// S = (L - R) / sqrt 2 in place, and each band's allowed noise becomes the smaller of the left and right masks.
    /// <paramref name="mode"/>: 0 never, 1 where it does, 2 always. ms[f] = 1 when the frame is coded mid / side. Both channels of a granule share its block type, so the coefficients
    /// and groups line up.
    /// </summary>
    public static void MidSideKernel(Index1D fIndex, ArrayView<float> xr, ArrayView<float> xmin, ArrayView<int> side, ArrayView<int> ms,
        ArrayView<int> tables, int granulesPerFrame, int mode, int first)
    {
        int f = first + fIndex;
        float el = 0, er = 0, em = 0, es = 0;
        for (int g = 0; g < granulesPerFrame; g++)
        {
            long unit = (long)(f * granulesPerFrame + g) * 2, l = unit * 576, r = l + 576;
            int bt = Kind(side, unit * SideInts);
            for (int bnd = 0; bnd < Groups(tables, bt); bnd++)
            {
                int hi = side[(unit + 1) * SideInts + SPos + bnd] != 0 ? 0 : GroupLo(tables, bt, bnd + 1);
                for (int i = GroupLo(tables, bt, bnd); i < hi; i++)
                {
                    float a = xr[l + i], b = xr[r + i];
                    el += a * a; er += b * b;
                    em += (a + b) * (a + b) * 0.5f;
                    es += (a - b) * (a - b) * 0.5f;
                }
            }
        }
        bool useMs = (mode == 2) | ((mode == 1) & (XMath.Min(em, es) < 0.4f * XMath.Min(el, er)));
        ms[f] = useMs ? 1 : 0;
        if (!useMs) return;
        const float k = 0.70710678f;
        for (int g = 0; g < granulesPerFrame; g++)
        {
            long unit = (long)(f * granulesPerFrame + g) * 2;
            long l = unit * 576, r = l + 576;
            int bt = Kind(side, unit * SideInts);
            for (int bnd = 0; bnd < Groups(tables, bt); bnd++)
            {
                if (side[(unit + 1) * SideInts + SPos + bnd] == 0)
                {
                    int hi = GroupLo(tables, bt, bnd + 1);
                    for (int i = GroupLo(tables, bt, bnd); i < hi; i++)
                    {
                        float a = xr[l + i], b = xr[r + i];
                        xr[l + i] = (a + b) * k;
                        xr[r + i] = (a - b) * k;
                    }
                    float m = XMath.Min(xmin[unit * XStride + bnd], xmin[(unit + 1) * XStride + bnd]);
                    xmin[unit * XStride + bnd] = m;
                    xmin[(unit + 1) * XStride + bnd] = m;
                }
            }
        }
    }

    // ------------------------------------------------------------------ intensity stereo

    /// <summary>
    /// One thread per granule of a stereo sound, before the choice of mid / side: from long band <paramref name="fromLong"/> (0..20) or short band <paramref name="fromShort"/> (0..11) on,
    /// each group's two channels become one, L + R (L - R where that is louder), in the left, with a direction that divides it again. The sound has the energy of both, the direction
    /// their proportion: MPEG-1 the nearest of seven angles (tan), MPEG-2 / 2.5 the nearest of 15 steps of 3 dB. The allowed noise is what neither channel hears after the division. The highest
    /// group has no scalefactor and takes its direction from the one below, so those two are one.
    /// </summary>
    public static void IntensityKernel(Index1D i0, ArrayView<float> xr, ArrayView<float> xmin, ArrayView<int> side, ArrayView<int> tables, int fromLong, int fromShort, int lsf, int first)
    {
        long unit = ((long)first + (int)i0) * 2, l = unit * 576, s = (unit + 1) * SideInts, xl = unit * XStride, xr0 = xl + XStride;
        int bt = Kind(side, s), count = ScfCount(tables, bt), step = HasShort(bt) ? 3 : 1, longs = tables[IMixedLong];
        int from = bt == 2 ? 3 * fromShort : (bt == MixedShort ? (fromShort >= 3 ? longs + 3 * (fromShort - 3) : XMath.Min(fromLong, longs)) : fromLong);
        int hold = 0;
        for (int b = 0; b < count; b++) hold += lsf == 0 ? 3 : (NoneMayBeIn(LsfPart(Directed, bt, b), bt, from) ? 5 : 4);
        side[s + SHold] = hold;
        for (int b = from; b < count; b++)
        {
            int parts = b + step >= count ? 2 : 1;   // with the group that has no scalefactor
            float el = 0, er = 0, sum = 0, difference = 0;
            for (int part = 0; part < parts; part++)
            {
                int hi = GroupLo(tables, bt, b + part * step + 1);
                for (int i = GroupLo(tables, bt, b + part * step); i < hi; i++)
                {
                    float x = xr[l + i], y = xr[l + 576 + i];
                    el += x * x;
                    er += y * y;
                    sum += (x + y) * (x + y);
                    difference += (x - y) * (x - y);
                }
            }
            int direction = lsf != 0 ? Steps(el, er) : Angle(el, er);
            float toLeft = lsf != 0 ? StepGain(direction, 1) : AngleGain(direction), toRight = lsf != 0 ? StepGain(direction, 0) : AngleGain(6 - direction);
            float loud = XMath.Max(sum, difference), sign = sum >= difference ? 1f : -1f;
            float scale = loud > 0 ? XMath.Sqrt((el + er) / ((toLeft * toLeft + toRight * toRight) * loud)) : 0f;
            for (int part = 0; part < parts; part++)
            {
                int q = b + part * step, hi = GroupLo(tables, bt, q + 1);
                for (int i = GroupLo(tables, bt, q); i < hi; i++)
                {
                    xr[l + i] = (xr[l + i] + sign * xr[l + 576 + i]) * scale;
                    xr[l + 576 + i] = 0;
                }
                float left = toLeft > 0 ? xmin[xl + q] / (toLeft * toLeft) : float.MaxValue, right = toRight > 0 ? xmin[xr0 + q] / (toRight * toRight) : float.MaxValue;
                xmin[xl + q] = XMath.Min(left, right);
                side[s + SPos + q] = direction + 1;
            }
        }
    }

    /// <summary>MPEG-2: whether a part of the lengths that go up to 5 bits (the second and the third) begins with a group below <paramref name="from"/>, which may have to say that it has no direction.</summary>
    private static bool NoneMayBeIn(int part, int bt, int from) =>
        (part == 1 & from > (bt == 2 ? 12 : (bt == MixedShort ? 6 : 7))) | (part == 2 & from > (bt == 2 ? 24 : (bt == MixedShort ? 21 : 14)));

    /// <summary>MPEG-1's direction for the energies of left and right: 0 (right) to 6 (left), left / right = tan(direction pi / 12).</summary>
    private static int Angle(float el, float er) =>
        (el > 0.01733238f * er ? 1 : 0) + (el > 0.171572875f * er ? 1 : 0) + (el > 0.58879071f * er ? 1 : 0) + (el > 1.69839637f * er ? 1 : 0) + (el > 5.82842712f * er ? 1 : 0) + (el > 57.6954805f * er ? 1 : 0);

    /// <summary>What MPEG-1's direction gives the left channel: tan / (1 + tan).</summary>
    private static float AngleGain(int direction) =>
        direction == 0 ? 0f : (direction == 1 ? 0.21132487f : (direction == 2 ? 0.3660254f : (direction == 3 ? 0.5f : (direction == 4 ? 0.6339746f : (direction == 5 ? 0.78867513f : 1f)))));

    /// <summary>MPEG-2's direction: 0 both alike, 2 n: the right channel 3 n dB softer, 2 n - 1: the left one; n up to 7.</summary>
    private static int Steps(float el, float er)
    {
        float loud = XMath.Max(el, er), soft = XMath.Min(el, er), at = 0.70710678f;
        int n = 0;
        for (int k = 0; k < 7; k++)
        {
            n += soft < loud * at ? 1 : 0;
            at *= 0.5f;
        }
        return n == 0 ? 0 : (er <= el ? 2 * n : 2 * n - 1);
    }

    /// <summary>What MPEG-2's direction gives a channel: the one that is not the softer has 1.</summary>
    private static float StepGain(int direction, int left) => (direction & 1) == left ? XMath.Exp2(-0.5f * ((direction + 1) >> 1)) : 1f;

    // ------------------------------------------------------------------ quantization + bit counting

    // The quantizer: nint(|x| ^ (3/4) * k ^ (3/4) - 0.0946) with k = 2^(log2 k) the step (global gain, scalefactor, subblock
    // gain: all powers of two). |x| ^ (3/4) is computed once per value (ThreeQuarterPowerKernel, xr34), k ^ (3/4) once per
    // (gain, group), and the dequantizer's q ^ (4/3) comes from a table (FPow43): no logarithm per value. The loops below
    // run per value for every gain and scalefactor tried; a logarithm there is one native instruction on CUDA but an
    // accurate software log on WebGPU / WebGL (SpawnDev.ILGPU's 1-ulp _f32_log2), which made the WebGPU encode ~10x CUDA's.
    private static int Quant34(float x34, float k34)
    {
        float v = x34 * k34 - 0.0946f;
        return v <= 0 ? 0 : (int)(v + 0.5f);
    }

    /// <summary>One thread per value: xr34 = |xr| ^ (3/4) (after the mid / side pass, which rewrites xr).</summary>
    public static void ThreeQuarterPowerKernel(Index1D index, ArrayView<float> xr, ArrayView<float> xr34, long first)
    {
        long i = first + index;
        xr34[i] = PowP(XMath.Abs(xr[i]), 0.75f);
    }

    /// <summary>Bits of the pairs [from, to) (sample indices) with table t (0 = all zero).</summary>
    private static int PairBits(ArrayView<int> ix, long at, int from, int to, int t, ArrayView<int> tables)
    {
        if (t == 0) return 0;
        int lin = tables[ILinbits + t];
        int bits = 0;
        for (int i = from; i < to; i += 2)
        {
            int x = XMath.Abs(ix[at + i]), y = XMath.Abs(ix[at + i + 1]);
            int cx = x > 15 ? 15 : x, cy = y > 15 ? 15 : y;
            bits += tables[IHLen + t * 256 + cx * 16 + cy];
            if (x != 0) bits++;
            if (y != 0) bits++;
            if (lin > 0 && x >= 15) bits += lin;
            if (lin > 0 && y >= 15) bits += lin;
        }
        return bits;
    }

    /// <summary>
    /// The table with the fewest bits for pairs [from, to) whose largest value is <paramref name="max"/>; bits out. The
    /// candidates in order: tables 1..15 (when max &lt;= 15; not 4 or 14, not one whose largest value is under max), then
    /// in each escape group (16..23, 24..31, codes shared) the one with the fewest linbits that reaches max; the first
    /// with the fewest bits wins. One loop with one PairBits call: in WGSL every call site is a copy of the callee (the
    /// browser compilers inline them all), and this function's copies were most of QuantizeKernel's 620k characters.
    /// </summary>
    private static int BestTable(ArrayView<int> ix, long at, int from, int to, int max, ArrayView<int> tables, out int bits)
    {
        bits = 0;
        if (from >= to || max == 0) return 0;
        int best = -1, bestBits = int.MaxValue;
        for (int k = 0; k < 17; k++)
        {
            int t = TableOf(k, max, tables);
            if (t < 0) continue;
            int b = PairBits(ix, at, from, to, t, tables);
            if (b < bestBits) { bestBits = b; best = t; }
        }
        bits = bestBits;
        return best;
    }

    private static int MaxAbs(ArrayView<int> ix, long at, int from, int to)
    {
        int m = 0;
        for (int i = from; i < to; i++) m = XMath.Max(m, XMath.Abs(ix[at + i]));
        return m;
    }

    /// <summary>
    /// Regions of a quantized granule: big_values (pairs) and the count1 end (samples); count1 bits with the better
    /// table out.
    /// </summary>
    private static void Regions(ArrayView<int> ix, long at, ArrayView<int> tables, out int bigValues, out int count1End,
        out int count1Table, out int count1Bits)
    {
        int last = 575;
        while (last >= 0 && ix[at + last] == 0) last--;
        // count1 region: quadruples of |v| <= 1 going down from the last non-zero value
        int end = last < 0 ? 0 : ((last >> 2) + 1) << 2;
        if (end > 576) end = 576;
        int start = end;
        while (start >= 4)
        {
            bool small = true;
            for (int i = start - 4; i < start; i++) small &= XMath.Abs(ix[at + i]) <= 1;
            if (!small) break;
            start -= 4;
        }
        // big_values must cover pairs; start is a multiple of 4 so it is even
        bigValues = start / 2;
        if (bigValues > 288) { bigValues = 288; }
        count1End = end;
        int ba = 0, bb = 0;
        for (int q = start; q < end; q += 4)
        {
            int v = XMath.Abs(ix[at + q]), w = XMath.Abs(ix[at + q + 1]), x = XMath.Abs(ix[at + q + 2]), y = XMath.Abs(ix[at + q + 3]);
            int code = v * 8 + w * 4 + x * 2 + y;
            int signs = v + w + x + y;
            ba += tables[IC1Len + code] + signs;
            bb += tables[IC1Len + 16 + code] + signs;
        }
        count1Table = bb < ba ? 1 : 0;
        count1Bits = bb < ba ? bb : ba;
    }

    /// <summary>
    /// The end of region 0 of a window-switched granule (implicit in the bitstream): the first 8 long bands (start /
    /// stop) or the first 9 (short band, window) groups (short); region 1 is the rest of big_values. Decoders do not agree where
    /// it ends in MPEG-2's mixed granules (after 36 lines, or after eight groups), so there it is everything, and region 1 has the
    /// same table.
    /// </summary>
    private static int SwitchedRegion0End(ArrayView<int> tables, int bt) => OneTable(tables, bt) ? 576 : ((bt == 2) | (bt == MixedShort) ? tables[IGroup + 9] : tables[IBounds + 8]);

    private static bool OneTable(ArrayView<int> tables, int bt) => (bt == MixedShort) & (tables[IMixedLong] == 6);

    /// <summary>
    /// Huffman bits of a granule's big values with a fixed region split (region0_count and region1_count 7) and the best tables; window-switched granules
    /// (block types 1, 2, 3): their implicit two regions. What the inner loop counts at each gain; the split the file gets is <see cref="BestSplit"/>'s.
    /// </summary>
    private static int BigValueBits(ArrayView<int> ix, long at, ArrayView<int> tables, int bigValues, int bt)
    {
        int end = bigValues * 2, bits = 0;
        int e0 = XMath.Min(bt != 0 ? SwitchedRegion0End(tables, bt) : tables[IBounds + 8], end), e1 = bt != 0 ? end : XMath.Min(tables[IBounds + 16], end);
        for (int reg = 0; reg < 3; reg++)
        {
            int from = reg == 0 ? 0 : reg == 1 ? e0 : e1;
            int to = reg == 0 ? e0 : reg == 1 ? e1 : end;
            BestTable(ix, at, from, to, MaxAbs(ix, at, from, to), tables, out int x);
            bits += x;
        }
        return bits;
    }

    /// <summary>Ints of <see cref="BestSplit"/>'s sums per unit: a row for each band and one after the last, each of <see cref="SplitColumns"/>.</summary>
    public const int SplitInts = 23 * SplitColumns;
    // a row: the bits of tables 1..15 and of the two escape groups' codes, and the values that need linbits, all of the bands before it; the band's largest value
    private const int SplitColumns = 19, SplitEscapes = 17, SplitMax = 18;

    /// <summary>
    /// The region split of a granule with the fewest Huffman bits and its tables: a long granule's best (region0_count, region1_count), the first of equals;
    /// a window-switched one's two implicit regions. Regions end where bands do, so each band is counted once with every table (into
    /// <paramref name="sums"/>, <see cref="SplitInts"/> from <paramref name="sumsAt"/> on) and a region's bits are a difference, instead of
    /// counting every value again, with every table, for each of about 125 splits.
    /// </summary>
    private static int BestSplit(ArrayView<int> ix, long at, ArrayView<int> tables, int bigValues, int bt, ArrayView<int> sums, long sumsAt,
        out int region0, out int region1, out int t0, out int t1, out int t2)
    {
        int end = bigValues * 2;
        region0 = 0; region1 = 0; t0 = 0; t1 = 0; t2 = 0;
        if (end == 0) return 0;
        bool switched = bt != 0;
        int bands = switched ? 2 : 22;
        for (int k = 0; k <= SplitEscapes; k++) sums[sumsAt + k] = 0;
        for (int b = 0; b < bands; b++)
        {
            long row = sumsAt + b * SplitColumns;
            int from = b == 0 ? 0 : switched ? SwitchedRegion0End(tables, bt) : tables[IBounds + b], to = switched ? (b == 0 ? SwitchedRegion0End(tables, bt) : end) : tables[IBounds + b + 1];
            from = XMath.Min(from, end);
            to = XMath.Min(to, end);
            int max = 0, escapes = 0;
            for (int i = from; i < to; i++)
            {
                int v = XMath.Abs(ix[at + i]);
                max = XMath.Max(max, v);
                if (v >= 15) escapes++;
            }
            sums[row + SplitMax] = max;
            sums[row + SplitColumns + SplitEscapes] = sums[row + SplitEscapes] + escapes;
            for (int k = 0; k < SplitEscapes; k++)
            {
                int t = k < 15 ? k + 1 : 16 + (k - 15) * 8, bits = 0;
                // a table that cannot code the band codes no region with it either: its sum is never read across the band (zeros cost bits too)
                if (k >= 15 || tables[IMax + t] >= max)
                    for (int i = from; i < to; i += 2)
                    {
                        int x = XMath.Abs(ix[at + i]), y = XMath.Abs(ix[at + i + 1]);
                        bits += tables[IHLen + t * 256 + XMath.Min(x, 15) * 16 + XMath.Min(y, 15)] + (x != 0 ? 1 : 0) + (y != 0 ? 1 : 0);
                    }
                sums[row + SplitColumns + k] = sums[row + k] + bits;
            }
        }
        int best = int.MaxValue, r0Hi = switched ? 0 : 15, r1Hi = switched ? 0 : 7;
        for (int r0 = 0; r0 <= r0Hi; r0++)
            for (int r1 = 0; r1 <= r1Hi; r1++)
            {
                if (!switched && r0 + r1 + 2 > 22) break;
                int bits = 0, a0 = 0, a1 = 0, a2 = 0;
                for (int reg = 0; reg < 3; reg++)
                {
                    int lo = reg == 0 ? 0 : reg == 1 ? r0 + 1 : r0 + r1 + 2, hi = reg == 0 ? r0 + 1 : reg == 1 ? r0 + r1 + 2 : bands;
                    int a = BestTableOfBands(sums, sumsAt, lo, hi, tables, out int x);
                    bits += x;
                    if (reg == 0) a0 = a; else if (reg == 1) a1 = a; else a2 = a;
                }
                if (bits < best)
                {
                    best = bits;
                    if (!switched) { region0 = r0; region1 = r1; }
                    t0 = a0; t1 = OneTable(tables, bt) ? a0 : a1; t2 = a2;
                }
            }
        return best;
    }

    /// <summary><see cref="BestTable"/> for the bands [lo, hi) of <see cref="BestSplit"/>'s sums: the same candidates in the same order.</summary>
    private static int BestTableOfBands(ArrayView<int> sums, long sumsAt, int lo, int hi, ArrayView<int> tables, out int bits)
    {
        bits = 0;
        int max = 0;
        for (int b = lo; b < hi; b++) max = XMath.Max(max, sums[sumsAt + b * SplitColumns + SplitMax]);
        if (max == 0) return 0;
        long first = sumsAt + lo * SplitColumns, after = sumsAt + hi * SplitColumns;
        int escapes = sums[after + SplitEscapes] - sums[first + SplitEscapes];
        int best = -1, bestBits = int.MaxValue;
        for (int k = 0; k < SplitEscapes; k++)
        {
            int t = TableOf(k, max, tables);
            if (t < 0) continue;
            int b = sums[after + k] - sums[first + k] + (k < 15 ? 0 : tables[ILinbits + t] * escapes);
            if (b < bestBits) { bestBits = b; best = t; }
        }
        bits = bestBits;
        return best;
    }

    /// <summary>Candidate <paramref name="k"/> (0..16) of <see cref="BestTable"/> for values up to <paramref name="max"/>; -1: none.</summary>
    private static int TableOf(int k, int max, ArrayView<int> tables)
    {
        int t = -1;
        if (k < 15)
        {
            int c = k + 1;
            if ((max <= 15) & (c != 4) & (c != 14) && tables[IMax + c] >= max) t = c;
        }
        else
        {
            int grp = 16 + (k - 15) * 8;
            for (int u = grp; u < grp + 8; u++)
                if (max - 15 < (1 << tables[ILinbits + u]) || (max <= 15 && u == grp)) { t = u; break; }
        }
        return t;
    }

    /// <summary>
    /// The fewest bits (part2) that a granule's scalefactors take with its scalefac_scale; -1 when they do not fit. <see cref="PackScalefactorsKernel"/> and
    /// <see cref="PackScalefactorsLsfKernel"/> write them, with these bits or fewer.
    /// </summary>
    private static int ScfBits(ArrayView<int> side, long s, ArrayView<int> tables, int lsf)
    {
        int bt = Kind(side, s), count = ScfCount(tables, bt), half = Quarter(tables, bt, 2), best = -1;
        if (side[s + SHold] != 0)
        {
            // with directions among them: MPEG-1's have 3 bits, MPEG-2's up to 4, as every scalefactor
            int most = 0;
            for (int b = 0; b < half; b++) most = XMath.Max(most, side[s + SScf + b]);
            return side[s + SHold] + (lsf == 0 & most > 7 ? half : 0);
        }
        // MPEG-1: as they are, or less the pre-emphasis (preflag); MPEG-2 / 2.5: the three ways to divide them, the last one with the pre-emphasis
        for (int way = 0; way < (lsf != 0 ? 3 : 2); way++)
        {
            int m1 = 0, m2 = 0, m3 = 0, m4 = 0, least = 0;
            bool pre = (way == (lsf != 0 ? 2 : 1)) & !HasShort(bt);
            for (int b = 0; b < count; b++)
            {
                int v = side[s + SScf + b] - (pre ? tables[IPretab + b] : 0), part = lsf != 0 ? LsfPart(way, bt, b) : (b < half ? 0 : 1);
                least = XMath.Min(least, v);
                if (part == 0) m1 = XMath.Max(m1, v);
                else if (part == 1) m2 = XMath.Max(m2, v);
                else if (part == 2) m3 = XMath.Max(m3, v);
                else m4 = XMath.Max(m4, v);
            }
            int bits = lsf != 0 ? LsfBits(way, bt, m1, m2, m3, m4, out _) : LeastLengths(m1, m2, half, count - half, out _);
            if ((least >= 0) & (bits >= 0) & ((best < 0) | (bits < best))) best = bits;
        }
        return best;
    }

    /// <summary>Whether a granule has short bands (all, or all but the lowest).</summary>
    private static bool HasShort(int bt) => (bt == 2) | (bt == MixedShort);

    /// <summary>MPEG-1: the scalefac_compress with the fewest bits whose two lengths hold <paramref name="max1"/> in each of the first <paramref name="count1"/> scalefactors and <paramref name="max2"/> in the others; -1: none does.</summary>
    private static int LeastLengths(int max1, int max2, int count1, int count2, out int compress)
    {
        int best = -1;
        compress = 0;
        for (int c = 0; c < 16; c++)
        {
            int s1 = Slen1(c), s2 = Slen2(c), bits = count1 * s1 + count2 * s2;
            if (((1 << s1) > max1) & ((1 << s2) > max2) & ((best < 0) | (bits < best)))
            {
                best = bits;
                compress = c;
            }
        }
        return best;
    }

    /// <summary>
    /// MPEG-2 / 2.5: which of up to four parts scalefactor <paramref name="b"/> is in (ISO/IEC 13818-3, nr_of_sfb_block without intensity stereo). Way 0: 6, 5, 5, 5 long bands, 9, 9, 9, 9
    /// short ones, or 6, 9, 9, 9 mixed; 1: 6, 5, 7, 3 or 9, 9, 12, 6 or 6, 9, 12, 6; 2: 11, 10 or 18, 18 or 15, 18. <see cref="Directed"/>, for scalefactors with directions among them:
    /// 7, 7, 7 or 12, 12, 12 or 6, 15, 12 (the table for intensity stereo has two more ways, which leave the highest bands without bits).
    /// </summary>
    private static int LsfPart(int way, int bt, int b)
    {
        bool sh = bt == 2, mixed = bt == MixedShort;
        if (way == Directed) return b < (sh ? 12 : (mixed ? 6 : 7)) ? 0 : (b < (sh ? 24 : (mixed ? 21 : 14)) ? 1 : 2);
        int second = sh ? 9 : 6, third = sh ? 18 : (mixed ? 15 : 11), fourth = way == 0 ? (sh ? 27 : (mixed ? 24 : 16)) : (sh ? 30 : (mixed ? 27 : 18));
        return way == 2 ? (b < third ? 0 : 1) : (b < second ? 0 : (b < third ? 1 : (b < fourth ? 2 : 3)));
    }

    private const int Directed = 3;

    /// <summary>MPEG-2 / 2.5: the bits of the scalefactors with these maxima in the parts of a way, and scalefac_compress; -1 when they do not fit.</summary>
    private static int LsfBits(int way, int bt, int m1, int m2, int m3, int m4, out int compress)
    {
        int l1 = BitsFor(m1), l2 = BitsFor(m2), l3 = BitsFor(m3), l4 = BitsFor(m4), bits;
        int first = bt == 2 ? 9 : 6, next = HasShort(bt) ? 9 : 5;
        bool fits = way == 2 ? (l1 <= 3) & (l2 <= 2) & (l3 == 0) & (l4 == 0) : (l1 <= 4) & (l2 <= 4) & (l3 <= 3) & (l4 <= (way == 0 ? 3 : 0));
        if (way == Directed)
        {
            fits = (l1 <= 4) & (l2 <= 5) & (l3 <= 5);
            compress = ((l1 * 6 + l2) * 6 + l3) << 1 | 1;   // steps of 3 dB
            bits = (bt == 2 ? 12 : first + (bt == MixedShort ? 0 : 1)) * l1 + (bt == 2 ? 12 : (bt == MixedShort ? 15 : 7)) * l2 + (bt == 2 | bt == MixedShort ? 12 : 7) * l3;
        }
        else if (way == 0)
        {
            compress = ((l1 * 5 + l2) << 4) + (l3 << 2) + l4;
            bits = first * l1 + next * (l2 + l3 + l4);
        }
        else if (way == 1)
        {
            compress = 400 + ((l1 * 5 + l2) << 2) + l3;
            bits = first * l1 + next * l2 + (HasShort(bt) ? 12 : 7) * l3;
        }
        else
        {
            compress = 500 + 3 * l1 + l2;
            bits = (first + next) * l1 + 2 * next * l2;
        }
        return fits ? bits : -1;
    }

    /// <summary>MPEG-2 / 2.5: the length of a part's scalefactors.</summary>
    private static int LsfLength(int compress, int way, int part)
    {
        if (way == Directed) return part == 0 ? (compress >> 1) / 36 : (part == 1 ? (compress >> 1) / 6 % 6 : (compress >> 1) % 6);
        if (compress >= 500) return part == 0 ? (compress - 500) / 3 : (part == 1 ? (compress - 500) % 3 : 0);
        bool second = compress >= 400;
        int two = second ? (compress - 400) >> 2 : compress >> 4;
        return part == 0 ? two / 5 : (part == 1 ? two % 5 : (part == 2 ? (second ? compress & 3 : compress >> 2 & 3) : (second ? 0 : compress & 3)));
    }

    private static int BitsFor(int v)
    {
        int n = 0;
        while ((1 << n) <= v) n++;
        return n;
    }

    private static int Slen1(int c) => c < 4 ? 0 : c == 4 ? 3 : c < 8 ? 1 : c < 11 ? 2 : c < 14 ? 3 : 4;
    private static int Slen2(int c) => c < 4 ? c : c == 4 ? 0 : c < 8 ? c - 4 : c < 11 ? c - 7 : c < 14 ? c - 10 : c - 12;

    /// <summary>
    /// The factor the quantizer applies to group q: 2^(multiplier * scalefactor) with multiplier 0.5 or 1 (scalefac_scale),
    /// times 2^(2 * subblock_gain) of the group's window in a short granule (the decoder's step is 2^((global_gain - 210
    /// - 8 subblock_gain) / 4) 2^(-multiplier * scalefactor)).
    /// </summary>
    private static float AmpLog2(ArrayView<int> side, long s, ArrayView<int> tables, int bt, int q)
    {
        float e = q < ScfCount(tables, bt) ? (side[s + SScfScale] != 0 ? 1f : 0.5f) * side[s + SScf + q] : 0f;
        return e + WindowGain(side, s, tables, bt, q);
    }

    /// <summary>Quantize the granule at gain g with the current scalefactors into ix.</summary>
    private static void QuantizeAll(ArrayView<float> xr, ArrayView<float> xr34, ArrayView<int> ix, long at, ArrayView<int> side, long s,
        ArrayView<int> tables, int g)
    {
        int bt = Kind(side, s);
        float stepInvLog2 = -(g - 210) / 4f;
        for (int b = 0; b < Groups(tables, bt); b++)
        {
            float k34 = XMath.Exp2(0.75f * (stepInvLog2 + AmpLog2(side, s, tables, bt, b)));
            int lo = GroupLo(tables, bt, b), hi = GroupLo(tables, bt, b + 1);
            for (int i = lo; i < hi; i++) ix[at + i] = Quant34(xr34[at + i], k34) * (xr[at + i] < 0 ? -1 : 1);
        }
    }

    /// <summary>Inner loop: the smallest gain in [lo, 255] whose Huffman bits fit; -1 when none does.</summary>
    private static int InnerLoop(ArrayView<float> xr, ArrayView<float> xr34, ArrayView<int> ix, long at, ArrayView<int> side, long s,
        ArrayView<int> tables, int lo, int huffBudget)
    {
        int bt = Kind(side, s);
        int hi = 255, found = -1;
        while (lo <= hi)
        {
            int g = (lo + hi) >> 1;
            QuantizeAll(xr, xr34, ix, at, side, s, tables, g);
            Regions(ix, at, tables, out int bv, out _, out _, out int c1Bits);
            int bits = BigValueBits(ix, at, tables, bv, bt) + c1Bits;
            if (bits <= huffBudget && MaxAbs(ix, at, 0, 576) <= 8206) { found = g; hi = g - 1; }
            else lo = g + 1;
        }
        return found;
    }

    /// <summary>The smallest global gain that keeps every value within the escape range (8206) before amplification; -1 for
    /// a silent granule.</summary>
    private static int MinGain(ArrayView<float> xr, long at)
    {
        float maxAbs = 0;
        for (int i = 0; i < 576; i++) maxAbs = XMath.Max(maxAbs, XMath.Abs(xr[at + i]));
        if (maxAbs < 1e-20f) return -1;
        // the smallest gain that keeps every value within the escape range (8206), before amplification
        float need = 4f * XMath.Log2(maxAbs / PowP(8206.5f + 0.0946f, 4f / 3f));
        return XMath.Clamp((int)XMath.Ceiling(210 + need), 0, 255);
    }

    /// <summary>
    /// The subblock gains of a short granule (zero otherwise): the three windows of an attack differ by tens of dB, more
    /// than scalefactors reach (22.5 dB in short bands 0..5, 10.5 dB in 6..11 at scalefac_scale 0). Each window needs a
    /// step whose square is about its finest group's allowed noise per line (xmin / width), counting only groups whose
    /// energy is over their allowed noise (a group under it is coded as zeros and needs no step at all: a silent band at
    /// the threshold of hearing must not amplify the window); a window needing a finer step than the coarsest window by a
    /// power ratio R gets subblock_gain floor(log2(R) / 4) (amplitude 2^(2 sbg) = R^(1/2)), 0..7, and the scalefactors
    /// handle the rest. A window with no such group gets 0.
    /// </summary>
    private static void SetSubblockGains(ArrayView<float> xr, long at, ArrayView<int> side, long s, ArrayView<int> tables,
        ArrayView<float> xmin, long xo)
    {
        int bt = Kind(side, s), from = bt == MixedShort ? tables[IMixedLong] : 0;   // a mixed granule's long bands have no window
        for (int w = 0; w < 3; w++) side[s + SSubGain + w] = 0;
        if (!HasShort(bt)) return;
        float n0 = float.MaxValue, n1 = float.MaxValue, n2 = float.MaxValue, most0 = 0, most1 = 0, most2 = 0;
        for (int q = from; q < Groups(tables, bt); q++)
        {
            int lo = GroupLo(tables, bt, q), hi = GroupLo(tables, bt, q + 1);
            float e = 0, max = 0;
            for (int i = lo; i < hi; i++)
            {
                e += xr[at + i] * xr[at + i];
                max = XMath.Max(max, XMath.Abs(xr[at + i]));
            }
            int w = (q - from) % 3;
            if (w == 0) most0 = XMath.Max(most0, max);
            else if (w == 1) most1 = XMath.Max(most1, max);
            else most2 = XMath.Max(most2, max);
            if (e <= xmin[xo + q]) continue;
            float perLine = xmin[xo + q] / (hi - lo);
            if (w == 0) n0 = XMath.Min(n0, perLine);
            else if (w == 1) n1 = XMath.Min(n1, perLine);
            else n2 = XMath.Min(n2, perLine);
        }
        // no window can have a finer step than the one that makes its largest value LargestValue; a group that needs it finer has its scalefactor for that
        if (n0 < float.MaxValue) n0 = XMath.Max(n0, FinestNoise(most0));
        if (n1 < float.MaxValue) n1 = XMath.Max(n1, FinestNoise(most1));
        if (n2 < float.MaxValue) n2 = XMath.Max(n2, FinestNoise(most2));
        // the coarsest need among the windows that have one
        float top = 0;
        if (n0 < float.MaxValue) top = XMath.Max(top, n0);
        if (n1 < float.MaxValue) top = XMath.Max(top, n1);
        if (n2 < float.MaxValue) top = XMath.Max(top, n2);
        if (!(top > 0)) return;
        side[s + SSubGain + 0] = SubblockGain(top, n0);
        side[s + SSubGain + 1] = SubblockGain(top, n1);
        side[s + SSubGain + 2] = SubblockGain(top, n2);
    }

    /// <summary>A value's noise at the finest step it can have: there it is <see cref="LargestValue"/>, and a step 4/3 of its share in that.</summary>
    private static float FinestNoise(float value)
    {
        float step = value * (4f / 3f / LargestValue);
        return step * step * (1f / 12f);
    }

    /// <summary>floor(log2(top / need) / 4) in 0..7; 0 for a window with no group to code.</summary>
    private static int SubblockGain(float top, float need) =>
        need >= float.MaxValue ? 0 : need > 0 ? XMath.Clamp((int)XMath.Floor(XMath.Log2(top / need) / 4f), 0, 7) : 7;

    /// <summary>A silent (or budget-less) granule: no values, no scalefactors.</summary>
    private static void ZeroGranule(ArrayView<int> ix, long at, ArrayView<int> side, long s)
    {
        for (int i = 0; i < 576; i++) ix[at + i] = 0;
        side[s + SPart23] = 0; side[s + SPart2] = 0; side[s + SBigValues] = 0; side[s + SGlobalGain] = 0; side[s + SScfCompress] = 0;
        side[s + STable0] = 0; side[s + STable1] = 0; side[s + STable2] = 0; side[s + SRegion0] = 0; side[s + SRegion1] = 0;
        side[s + SCount1Table] = 0;
        for (int w = 0; w < 3; w++) side[s + SSubGain + w] = 0;
    }

    /// <summary>
    /// One thread per (granule, channel): ISO 11172-3 Annex C's two loops. The inner loop finds the smallest global gain
    /// whose bits (scalefactors + Huffman) fit side[SBudget]; the outer loop measures the noise in each group (long band,
    /// or short band of one window) against its allowed noise xmin and amplifies (scalefactor + 1) every group over it,
    /// switching to scalefac_scale 1 when a scalefactor would overflow, until no group is over or nothing can be
    /// amplified. The iteration with the fewest groups over (then the least noise above the masks) is kept; ix and the
    /// side info written.
    /// An iteration quantizes the granule and counts its bits again and again, one value after another, and there may be 64. So a launch does at most
    /// <paramref name="iterations"/>, and the next goes on (<see cref="QuantizeLaunches"/>; <paramref name="launch"/> 0 starts).
    /// <paramref name="work"/>: <see cref="WorkInts"/> for each of the file's <paramref name="units"/>, then <see cref="SplitInts"/> for each thread of a launch.
    /// </summary>
    public static void QuantizeKernel(Index1D i0, ArrayView<float> xr, ArrayView<float> xr34, ArrayView<float> consts, ArrayView<int> ix,
        ArrayView<int> side, ArrayView<int> tables, ArrayView<float> xmin, ArrayView<int> work, int lsf, int requantOnly, int first,
        int launch, int iterations, int units)
    {
        int index = first + i0;
        long at = (long)index * 576;
        long s = (long)index * SideInts;
        if (requantOnly != 0 && side[s + SRequant] == 0) return;
        long xo = (long)index * XStride;
        long wo = (long)index * WorkInts;   // [0..39) group over its mask, [39..75) the best iteration's scalefactors
        int bt = Kind(side, s);
        int groups = Groups(tables, bt), nScf = ScfCount(tables, bt);
        int budget = XMath.Min(side[s + SBudget], 4095);
        if (launch == 0)
        {
            side[s + SScfScale] = 0;
            side[s + SPreflag] = 0;
            side[s + SShare] = 0;
            for (int b = 0; b < 39; b++) side[s + SScf + b] = 0;
            SetSubblockGains(xr, at, side, s, tables, xmin, xo);
            int least = MinGain(xr, at);
            if (least < 0 || budget <= 0)
            {
                ZeroGranule(ix, at, side, s);
                work[wo + WPhase] = Finished;
                return;
            }
            work[wo + WPhase] = Amplifying;
            work[wo + WIter] = 0;
            work[wo + WGainMin] = least;
            work[wo + WOver] = int.MaxValue;
            work[wo + WOverDb] = (int)Interop.FloatAsInt(float.MaxValue);
            work[wo + WGain] = 255;
            work[wo + WScale] = 0;
            for (int b = 0; b < nScf; b++) work[wo + 39 + b] = 0;
        }
        int phase = work[wo + WPhase];
        if (phase == Finished) return;

        // best iteration so far: (groups over, noise above the masks in dB), its gain, scalefac_scale and scalefactors
        int gMin = work[wo + WGainMin], bestOver = work[wo + WOver], bestGain = work[wo + WGain], bestScale = work[wo + WScale];
        float bestOverDb = Interop.IntAsFloat((uint)work[wo + WOverDb]);
        int iter = work[wo + WIter], end = XMath.Min(iter + iterations, OuterIterations);
        bool ended = false;   // left by a break: no iteration follows
        for (; phase == Amplifying && iter < end; iter++)
        {
            ended = true;
            int part2 = ScfBits(side, s, tables, lsf);
            if (part2 < 0) break;
            int g = InnerLoop(xr, xr34, ix, at, side, s, tables, gMin, budget - part2);
            if (g < 0) break;
            QuantizeAll(xr, xr34, ix, at, side, s, tables, g);
            // noise per group against its mask
            float stepLog2 = (g - 210) / 4f;
            int over = 0;
            float overDb = 0;
            for (int b = 0; b < groups; b++)
            {
                float inv = XMath.Exp2(stepLog2 - AmpLog2(side, s, tables, bt, b));   // step / amplification (powers of two)
                int lo = GroupLo(tables, bt, b), hi = GroupLo(tables, bt, b + 1);
                float noise = 0;
                for (int i = lo; i < hi; i++)
                {
                    float q = consts[FPow43 + XMath.Abs(ix[at + i])] * inv;
                    float d = XMath.Abs(xr[at + i]) - q;
                    noise += d * d;
                }
                float allowed = xmin[xo + b];
                bool isOver = noise > allowed;
                if (isOver)
                {
                    over++;
                    overDb += 10f * Lg10(noise / allowed);
                }
                work[wo + b] = isOver ? 1 : 0;
            }
            if (over < bestOver || (over == bestOver && overDb < bestOverDb))
            {
                bestOver = over; bestOverDb = overDb; bestGain = g; bestScale = side[s + SScfScale];
                for (int b = 0; b < nScf; b++) work[wo + 39 + b] = side[s + SScf + b];
            }
            if (over == 0) break;
            // amplify every group over its mask
            bool overflow = false, amplified = false;
            for (int b = 0; b < nScf; b++)
            {
                if (work[wo + b] == 0) continue;
                side[s + SScf + b]++;
                amplified = true;
                if (side[s + SScf + b] > ScfMax(tables, bt, b)) overflow = true;
            }
            if (!amplified) break;
            if (overflow)
            {
                if (side[s + SScfScale] != 0) break;
                // scalefac_scale 1 doubles the step of every scalefactor: halve them (rounding up keeps the amplification)
                side[s + SScfScale] = 1;
                for (int b = 0; b < nScf; b++) side[s + SScf + b] = (side[s + SScf + b] + 1) >> 1;
            }
            ended = false;
        }
        if (phase == Amplifying)
        {
            work[wo + WPhase] = ended | iter >= OuterIterations ? Choosing : Amplifying;
            work[wo + WIter] = iter;
            work[wo + WOver] = bestOver;
            work[wo + WOverDb] = (int)Interop.FloatAsInt(bestOverDb);
            work[wo + WGain] = bestGain;
            work[wo + WScale] = bestScale;
            return;
        }
        work[wo + WPhase] = Finished;
        // the best iteration, then the best region split and tables
        side[s + SScfScale] = bestScale;
        for (int b = 0; b < nScf; b++) side[s + SScf + b] = work[wo + 39 + b];
        int p2 = ScfBits(side, s, tables, lsf);
        if (p2 < 0)
        {
            // cannot happen for a kept iteration; fall back to no scalefactors
            side[s + SScfScale] = 0;
            for (int b = 0; b < nScf; b++) side[s + SScf + b] = 0;
            p2 = 0;
            bestGain = XMath.Max(InnerLoop(xr, xr34, ix, at, side, s, tables, gMin, budget), 0);
        }
        int gain = bestGain;
        bool plainTried = false;
        while (true)
        {
            QuantizeAll(xr, xr34, ix, at, side, s, tables, gain);
            Regions(ix, at, tables, out int bv, out _, out int c1t, out int c1Bits);
            int bits = BestSplit(ix, at, tables, bv, bt, work, (long)units * WorkInts + (long)(int)i0 * SplitInts, out int r0, out int r1, out int t0, out int t1, out int t2) + c1Bits;
            if (bits + p2 > budget && gain == 255)
            {
                // the budget is a hard bound (the frame layout and the reservoir rely on it): still over at the coarsest
                // gain (amplified groups), so drop the amplification; when even that does not fit, an empty granule
                if (plainTried)
                {
                    ZeroGranule(ix, at, side, s);
                    return;
                }
                plainTried = true;
                side[s + SScfScale] = 0;
                for (int b = 0; b < 39; b++) side[s + SScf + b] = 0;
                for (int w = 0; w < 3; w++) side[s + SSubGain + w] = 0;
                p2 = 0;
                int plain = InnerLoop(xr, xr34, ix, at, side, s, tables, gMin, budget);
                if (plain < 0)
                {
                    ZeroGranule(ix, at, side, s);
                    return;
                }
                gain = plain;
                continue;
            }
            if (bits + p2 <= budget)
            {
                side[s + SPart23] = bits + p2;
                side[s + SBigValues] = bv;
                side[s + SGlobalGain] = gain;
                side[s + SPart2] = p2;
                side[s + STable0] = t0; side[s + STable1] = t1; side[s + STable2] = t2;
                side[s + SRegion0] = r0; side[s + SRegion1] = r1;
                side[s + SCount1Table] = c1t;
                return;
            }
            gain++;
        }
    }

    // ------------------------------------------------------------------ the scalefactors' form

    /// <summary>
    /// What a unit's scalefactors amplify, in steps of 2^(1/2), into its work view: -1 for a band whose values are all 0, where any scalefactor will do.
    /// With intensity stereo a decoder takes every scalefactor above the right channel's last value (in each window) for a direction: those groups get theirs, or <paramref name="none"/>, or -1 where
    /// the left channel (the unit before) has no value either.
    /// </summary>
    private static void Amplifications(ArrayView<int> ix, ArrayView<int> side, ArrayView<int> tables, ArrayView<int> work, int unit, int none)
    {
        long at = (long)unit * 576, s = (long)unit * SideInts, w = (long)unit * WorkInts;
        int bt = Kind(side, s), scale = side[s + SScfScale], pre = side[s + SPreflag], last0 = -1, last1 = -1, last2 = -1;
        for (int b = 0; b < ScfCount(tables, bt); b++)
        {
            int any = 0;
            for (int i = GroupLo(tables, bt, b); i < GroupLo(tables, bt, b + 1); i++) any |= ix[at + i];
            work[w + b] = any == 0 ? -1 : side[s + SScf + b] + (pre != 0 ? tables[IPretab + b] : 0) << scale;
            if (any != 0)
            {
                if ((bt != 2) | (b % 3 == 0)) last0 = b;
                if ((bt != 2) | (b % 3 == 1)) last1 = b;
                if ((bt != 2) | (b % 3 == 2)) last2 = b;
            }
        }
        for (int b = 0; b < (side[s + SHold] != 0 ? ScfCount(tables, bt) : 0); b++)
        {
            int direction = side[s + SPos + b] - 1, any = 0;
            for (int i = GroupLo(tables, bt, b); i < GroupLo(tables, bt, b + 1); i++) any |= ix[at - 576 + i];
            if (b > (b % 3 == 0 ? last0 : (b % 3 == 1 ? last1 : last2))) work[w + b] = direction >= 0 ? -8 - direction : (any != 0 ? none : -1);
        }
    }

    /// <summary>The scalefactor that amplifies a band as <see cref="Amplifications"/> found, or its direction: -1 if any does, -2 if none does with this scale (0, 1) and pre-emphasis.</summary>
    private static int Written(ArrayView<int> work, long w, ArrayView<int> tables, int b, int scale, int pre)
    {
        int amplify = work[w + b], v = amplify - (pre != 0 ? tables[IPretab + b] << scale : 0);
        return amplify <= -8 ? -8 - amplify : amplify < 0 ? -1 : ((v < 0) | ((v & scale) != 0) ? -2 : v >> scale);
    }

    /// <summary>
    /// MPEG-1, one thread per (frame, channel), after the quantizers: writes the scalefactors of the frame's two granules with the fewest bits. What they amplify stays: only their form is
    /// chosen. Either step (scalefac_scale), with or without the pre-emphasis (preflag), groups of bands that the second granule takes over from the first (scfsi), any scalefactor for bands
    /// whose values are all 0. side[SRequant] = 1 when a granule needs more than its 4095 bits (variable bit rate).
    /// <paramref name="plain"/> (for tests): as the quantizers left them. It may run again after more quantizing.
    /// </summary>
    public static void PackScalefactorsKernel(Index1D i0, ArrayView<int> ix, ArrayView<int> side, ArrayView<int> tables, ArrayView<int> work, int channels, int first, int plain)
    {
        int index = first + i0;
        int u0 = index / channels * 2 * channels + index % channels, u1 = u0 + channels;
        long s0 = (long)u0 * SideInts, s1 = (long)u1 * SideInts, w0 = (long)u0 * WorkInts, w1 = (long)u1 * WorkInts;
        long found = w1 + 39;   // per group: the first granule's largest, the same if the group is shared, the second granule's largest
        Amplifications(ix, side, tables, work, u0, -8 - 7);
        Amplifications(ix, side, tables, work, u1, -8 - 7);
        int bt0 = Kind(side, s0), bt1 = Kind(side, s1), half0 = Quarter(tables, bt0, 2), count0 = ScfCount(tables, bt0), scfs1 = ScfCount(tables, bt1);
        bool sh0 = HasShort(bt0), sh1 = HasShort(bt1);
        int own = side[s0 + SScfScale] | side[s1 + SScfScale] << 1;
        int rest0 = side[s0 + SPart23] - side[s0 + SPart2], rest1 = side[s1 + SPart23] - side[s1 + SPart2];
        int best = int.MaxValue, bestForm = 0, bestShared = 0, best0 = 0, best1 = 0, compress0 = 0, compress1 = 0;
        for (int form = 0; form < 16; form++)
        {
            int scale0 = form & 1, scale1 = form >> 1 & 1, pre0 = form >> 2 & 1, pre1 = form >> 3 & 1, sharable = 0;
            bool fits = !((sh0 & (pre0 != 0)) | (sh1 & (pre1 != 0))) & ((plain == 0) | (form == own));
            for (int k = 0; (k < 4) & fits; k++)
            {
                int m0 = 0, both = 0, m1 = 0;
                bool same = !sh0 & !sh1 & (plain == 0);
                for (int b = Quarter(tables, bt0, k); b < Quarter(tables, bt0, k + 1); b++)
                {
                    int v = Written(work, w0, tables, b, scale0, pre0);
                    fits &= v != -2;
                    m0 = XMath.Max(m0, v);
                }
                for (int b = Quarter(tables, bt1, k); b < Quarter(tables, bt1, k + 1); b++)
                {
                    int v = Written(work, w1, tables, b, scale1, pre1), v0 = same ? Written(work, w0, tables, b, scale0, pre0) : -1;
                    fits &= v != -2;
                    m1 = XMath.Max(m1, v);
                    same &= (v < 0) | (v0 < 0) | (v == v0);
                }
                both = XMath.Max(m0, m1);
                work[found + 3 * k] = m0;
                work[found + 3 * k + 1] = both;
                work[found + 3 * k + 2] = m1;
                sharable |= same ? 1 << k : 0;
            }
            for (int shared = 0; (shared < 16) & fits; shared++)
            {
                if ((shared & ~sharable) == 0)
                {
                    int low0 = 0, high0 = 0, low1 = 0, high1 = 0, count1 = 0, count2 = 0;
                    for (int k = 0; k < 4; k++)
                    {
                        int taken = shared >> k & 1, v0 = work[found + 3 * k + taken], v1 = taken != 0 ? 0 : work[found + 3 * k + 2];
                        int count = taken != 0 ? 0 : Quarter(tables, bt1, k + 1) - Quarter(tables, bt1, k);
                        if (k < 2) { low0 = XMath.Max(low0, v0); low1 = XMath.Max(low1, v1); count1 += count; }
                        else { high0 = XMath.Max(high0, v0); high1 = XMath.Max(high1, v1); count2 += count; }
                    }
                    int bits0 = LeastLengths(low0, high0, half0, count0 - half0, out int c0), bits1 = LeastLengths(low1, high1, count1, count2, out int c1);
                    if ((bits0 >= 0) & (bits1 >= 0))
                    {
                        // a granule has 4095 bits: one that needs more is the last choice
                        int cost = bits0 + bits1 + ((rest0 + bits0 > 4095) | (rest1 + bits1 > 4095) ? 1 << 20 : 0);
                        if (cost < best)
                        {
                            best = cost;
                            bestForm = form;
                            bestShared = shared;
                            best0 = bits0;
                            best1 = bits1;
                            compress0 = c0;
                            compress1 = c1;
                        }
                    }
                }
            }
        }
        for (int b = 0; b < 36; b++)
        {
            int v0 = b < count0 ? Written(work, w0, tables, b, bestForm & 1, bestForm >> 2 & 1) : 0;
            int v1 = b < scfs1 ? Written(work, w1, tables, b, bestForm >> 1 & 1, bestForm >> 3 & 1) : 0;
            int group = b < 6 ? 0 : (b < 11 ? 1 : (b < 16 ? 2 : 3));
            bool taken = (bestShared >> group & 1) != 0;
            v0 = v0 < 0 ? (taken ? XMath.Max(v1, 0) : 0) : v0;
            v1 = taken ? v0 : XMath.Max(v1, 0);
            side[s0 + SScf + b] = v0;
            side[s1 + SScf + b] = v1;
        }
        side[s0 + SScfScale] = bestForm & 1;
        side[s1 + SScfScale] = bestForm >> 1 & 1;
        side[s0 + SPreflag] = bestForm >> 2 & 1;
        side[s1 + SPreflag] = bestForm >> 3 & 1;
        side[s0 + SShare] = 0;
        side[s1 + SShare] = bestShared;
        side[s0 + SScfCompress] = compress0;
        side[s1 + SScfCompress] = compress1;
        side[s0 + SPart2] = best0;
        side[s1 + SPart2] = best1;
        side[s0 + SPart23] = rest0 + best0;
        side[s1 + SPart23] = rest1 + best1;
        side[s0 + SRequant] = rest0 + best0 > 4095 ? 1 : 0;
        side[s1 + SRequant] = rest1 + best1 > 4095 ? 1 : 0;
    }

    /// <summary>
    /// MPEG-2 / 2.5, one thread per (granule, channel): as <see cref="PackScalefactorsKernel"/>. A frame has one granule there, so nothing is shared, but there are three ways to divide the
    /// scalefactors into parts of their own lengths (<see cref="LsfPart"/>); the third comes with the pre-emphasis.
    /// </summary>
    public static void PackScalefactorsLsfKernel(Index1D i0, ArrayView<int> ix, ArrayView<int> side, ArrayView<int> tables, ArrayView<int> work, int channels, int first, int plain)
    {
        int unit = first + i0;
        long s = (long)unit * SideInts, w = (long)unit * WorkInts;
        Amplifications(ix, side, tables, work, unit, NoDirection);
        int bt = Kind(side, s), own = side[s + SScfScale], rest = side[s + SPart23] - side[s + SPart2], count = ScfCount(tables, bt);
        bool sh = HasShort(bt), directed = side[s + SHold] != 0;
        int best = int.MaxValue, bestForm = 0, compress = 0;
        for (int form = 0; form < 6; form++)
        {
            int scale = form & 1, way = directed ? Directed : form >> 1, pre = (way == 2) & !sh ? 1 : 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0;
            bool fits = ((plain == 0) | (form == own)) & (!directed | (form < 2));
            for (int b = 0; (b < count) & fits; b++)
            {
                int v = Written(work, w, tables, b, scale, pre), part = LsfPart(way, bt, b);
                fits &= v != -2;
                // all ones are no direction, so a direction has a length that gives it a 0. FFmpeg takes all ones for a direction unless they are 5 bits, which the first part cannot have.
                if (work[w + b] <= -8) v++;
                else if (work[w + b] == NoDirection) v = part == 0 ? 1 : 16;
                if (part == 0) m1 = XMath.Max(m1, v);
                else if (part == 1) m2 = XMath.Max(m2, v);
                else if (part == 2) m3 = XMath.Max(m3, v);
                else m4 = XMath.Max(m4, v);
            }
            int bits = LsfBits(way, bt, m1, m2, m3, m4, out int c);
            if (fits & (bits >= 0) & (bits < best))
            {
                best = bits;
                bestForm = form;
                compress = c;
            }
        }
        int bestPre = (bestForm >> 1 == 2) & !sh ? 1 : 0;
        for (int b = 0; b < count; b++)
            side[s + SScf + b] = work[w + b] == NoDirection ? (1 << LsfLength(compress, Directed, LsfPart(Directed, bt, b))) - 1 : XMath.Max(Written(work, w, tables, b, bestForm & 1, bestPre), 0);
        side[s + SScfScale] = bestForm & 1;
        side[s + SPreflag] = bestPre;
        side[s + SShare] = 0;
        side[s + SScfCompress] = compress;
        side[s + SPart2] = best;
        side[s + SPart23] = rest + best;
        side[s + SRequant] = rest + best > 4095 ? 1 : 0;
    }

    // ------------------------------------------------------------------ variable bit rate

    /// <summary>The largest value a table codes: 15 and 13 bits more.</summary>
    private const int LargestValue = 8206;

    /// <summary>
    /// The smallest global gain with which no group has a value over <see cref="LargestValue"/> before its scalefactor amplifies it; -1 for a silent granule. Unlike <see cref="MinGain"/> with
    /// the subblock gains, which multiply a window by up to 2^14.
    /// </summary>
    private static int MinGainOfGroups(ArrayView<float> xr, long at, ArrayView<int> side, long s, ArrayView<int> tables)
    {
        int bt = Kind(side, s);
        float most = 0;
        for (int b = 0; b < Groups(tables, bt); b++)
        {
            float max = 0;
            for (int i = GroupLo(tables, bt, b); i < GroupLo(tables, bt, b + 1); i++) max = XMath.Max(max, XMath.Abs(xr[at + i]));
            most = XMath.Max(most, max * XMath.Exp2(WindowGain(side, s, tables, bt, b)));
        }
        if (most < 1e-20f) return -1;
        return XMath.Clamp((int)XMath.Ceiling(210 + 4f * XMath.Log2(most / PowP(LargestValue, 4f / 3f))), 0, 255);   // half a value away from rounding up to the next
    }

    /// <summary>Noise of a group at gain g with amplification amp; float.MaxValue when a value leaves the escape range.</summary>
    private static float BandNoise(ArrayView<float> xr, ArrayView<float> xr34, ArrayView<float> consts, long at, int lo, int hi, float kLog2)
    {
        float k34 = XMath.Exp2(0.75f * kLog2);
        float back = XMath.Exp2(-kLog2);   // dequantization: |ix|^(4/3) / k
        float noise = 0;
        for (int i = lo; i < hi; i++)
        {
            int q = Quant34(xr34[at + i], k34);
            if (q > LargestValue) return float.MaxValue;
            float d = XMath.Abs(xr[at + i]) - consts[FPow43 + q] * back;
            noise += d * d;
        }
        return noise;
    }

    /// <summary>
    /// At gain g: the smallest scalefactor of each group whose noise is within its mask (written to side), and whether
    /// every group found one. Where the mask asks for more than <see cref="LargestValue"/> steps, the largest scalefactor that keeps the values in that range is as good as it gets, at any gain.
    /// </summary>
    private static bool FitScalefactors(ArrayView<float> xr, ArrayView<float> xr34, ArrayView<float> consts, long at, ArrayView<int> side,
        long s, ArrayView<int> tables, ArrayView<float> xmin, long xo, int g, bool commitBest)
    {
        int bt = Kind(side, s);
        float stepInvLog2 = -(g - 210) / 4f;
        bool all = true;
        for (int b = 0; b < Groups(tables, bt); b++)
        {
            int lo = GroupLo(tables, bt, b), hi = GroupLo(tables, bt, b + 1);
            int max = ScfMax(tables, bt, b);
            float sub = WindowGain(side, s, tables, bt, b);   // the window's subblock gain (log2 amplitude)
            int chosen = -1;
            for (int sf = 0; sf <= max; sf++)
            {
                float noise = BandNoise(xr, xr34, consts, at, lo, hi, stepInvLog2 + 0.5f * sf + sub);
                if (noise >= float.MaxValue) { chosen = XMath.Max(sf - 1, 0); break; }
                if (noise <= xmin[xo + b]) { chosen = sf; break; }
            }
            if (chosen < 0) { all = false; chosen = max; }
            if (b < ScfCount(tables, bt) && commitBest) side[s + SScf + b] = chosen;
        }
        return all;
    }

    /// <summary>
    /// One thread per (granule, channel), variable bit rate: the coarsest global gain at which every group's noise can be
    /// kept within its mask by a scalefactor (binary search; scalefac_scale 0), those scalefactors, then the best region
    /// split and tables. (A granule that needs more than 4095 bits is found by the kernels that write the scalefactors.)
    /// </summary>
    public static void VbrQuantizeKernel(Index1D i0, ArrayView<float> xr, ArrayView<float> xr34, ArrayView<float> consts, ArrayView<int> ix,
        ArrayView<int> side, ArrayView<int> tables, ArrayView<float> xmin, ArrayView<int> work, int lsf, int first, int units)
    {
        int index = first + i0;
        long at = (long)index * 576;
        long s = (long)index * SideInts;
        long xo = (long)index * XStride;
        int bt = Kind(side, s);
        side[s + SScfScale] = 0;
        side[s + SRequant] = 0;
        side[s + SPreflag] = 0;
        side[s + SShare] = 0;
        for (int b = 0; b < 39; b++) side[s + SScf + b] = 0;
        SetSubblockGains(xr, at, side, s, tables, xmin, xo);
        int gMin = MinGainOfGroups(xr, at, side, s, tables);
        if (gMin < 0)
        {
            ZeroGranule(ix, at, side, s);
            return;
        }
        // the largest gain that still satisfies every mask (coarser gains need fewer bits)
        int lo = gMin, hi = 255, best = gMin;
        while (lo <= hi)
        {
            int g = (lo + hi) >> 1;
            if (FitScalefactors(xr, xr34, consts, at, side, s, tables, xmin, xo, g, false)) { best = g; lo = g + 1; }
            else hi = g - 1;
        }
        FitScalefactors(xr, xr34, consts, at, side, s, tables, xmin, xo, best, true);
        QuantizeAll(xr, xr34, ix, at, side, s, tables, best);
        int p2 = ScfBits(side, s, tables, lsf);
        Regions(ix, at, tables, out int bv, out _, out int c1t, out int c1Bits);
        int bits = BestSplit(ix, at, tables, bv, bt, work, (long)units * WorkInts + (long)(int)i0 * SplitInts, out int r0, out int r1, out int t0, out int t1, out int t2) + c1Bits;
        side[s + SPart23] = bits + p2;
        side[s + SBigValues] = bv;
        side[s + SGlobalGain] = best;
        side[s + SPart2] = p2;
        side[s + STable0] = t0; side[s + STable1] = t1; side[s + STable2] = t2;
        side[s + SRegion0] = r0; side[s + SRegion1] = r1;
        side[s + SCount1Table] = c1t;
    }

    /// <summary>
    /// One thread: each frame's bit rate, the smallest with which its own main-data area and what the frames before it left unused (the bit reservoir, up to
    /// <paramref name="maxBack"/> bytes) hold its granules, and offsets after the Info frame. A granule over 4095 bits gets those as its budget, and when even the highest rate does not hold
    /// a frame, its granules share what there is by their needs: both have SRequant = 1 for the re-quantization pass. meta[VAudioBytes] = the audio bytes.
    /// A launch does <paramref name="count"/> frames from <paramref name="first"/> on, and goes on from the meta the one before it left.
    /// </summary>
    public static void VbrLayoutKernel(Index1D _, ArrayView<int> side, ArrayView<long> frameOffsets, ArrayView<int> frameInfo,
        ArrayView<long> meta, ArrayView<int> bitrates, int first, int count, int sampleRate, int coeff, int sideBytes, int granulesPerFrame,
        int channels, long baseOffset, int maxBack)
    {
        long offset = first == 0 ? baseOffset : baseOffset + meta[VAudioBytes];
        int units = granulesPerFrame * channels, reservoir = first == 0 ? 0 : (int)meta[VReservoir];
        long requantFrames = first == 0 ? 0 : meta[VRequantFrames];
        for (int f = first; f < first + count; f++)
        {
            frameOffsets[f] = offset;
            int bits = 0, hold = 0, rest = 0;   // hold: the bits for directions, which no granule can do without
            bool requant = false;
            for (int u = 0; u < units; u++)
            {
                long su = ((long)f * units + u) * SideInts;
                bits += XMath.Min(side[su + SPart23], 4095);
                hold += side[su + SHold];
                rest += XMath.Max(XMath.Min(side[su + SPart23], 4095) - side[su + SHold], 0);
                requant |= side[su + SRequant] != 0;
            }
            int need = (bits + 7) / 8, idx = 0, size = 0, back = 0, room = -1;
            for (int k = 1; k <= 14; k++)
            {
                if (room < need)
                {
                    idx = k;
                    size = (int)((long)coeff * bitrates[k] / sampleRate);
                    back = XMath.Min(reservoir, XMath.Max(DecoderBytes - size, 0));
                    room = back + size - 4 - sideBytes;
                }
            }
            frameInfo[f * 2] = idx;
            frameInfo[f * 2 + 1] = 0;
            bool tooMuch = room < need;
            if (tooMuch | requant)
            {
                requantFrames++;
                for (int u = 0; u < units; u++)
                {
                    long su = ((long)f * units + u) * SideInts;
                    int own = XMath.Max(XMath.Min(side[su + SPart23], 4095) - side[su + SHold], 0);
                    side[su + SBudget] = tooMuch ? side[su + SHold] + (int)((long)own * (room * 8 - hold) / XMath.Max(rest, 1)) : 4095;
                    if (tooMuch) side[su + SRequant] = 1;
                }
            }
            reservoir = XMath.Min(maxBack, room - XMath.Min(need, room));
            offset += size;
        }
        frameOffsets[first + count] = offset;
        meta[VAudioBytes] = offset - baseOffset;
        meta[VRequantFrames] = requantFrames;
        meta[VReservoir] = reservoir;
    }

    // ------------------------------------------------------------------ bit writing

    private static void PutBits(ArrayView<byte> buf, long baseByte, ref int bitPos, uint value, int n)
    {
        for (int k = n - 1; k >= 0; k--)
        {
            if (((value >> k) & 1) != 0)
            {
                long at = baseByte + (bitPos >> 3);
                buf[at] = (byte)(buf[at] | (0x80 >> (bitPos & 7)));
            }
            bitPos++;
        }
    }

    /// <summary>One thread per (granule, channel): the Huffman-coded values into slot[index * SlotBytes] (zeroed first).</summary>
    public static void WriteGranuleKernel(Index1D i0, ArrayView<int> ix, ArrayView<int> side, ArrayView<int> tables, ArrayView<byte> slots,
        int lsf, int first)
    {
        int index = first + i0;
        long at = (long)index * 576;
        long s = (long)index * SideInts;
        long slot = (long)index * SlotBytes;
        for (int i = 0; i < SlotBytes; i++) slots[slot + i] = 0;
        int bitPos = 0;
        // part2: the scalefactors of long bands 0..20 (but for the groups taken over from the granule before), or of short groups 0..35 (short band * 3 + window)
        int bt = Kind(side, s), half = Quarter(tables, bt, 2);
        int compress = side[s + SScfCompress], shared = side[s + SShare], way = side[s + SHold] != 0 ? Directed : (compress < 400 ? 0 : (compress < 500 ? 1 : 2));
        for (int b = 0; b < ScfCount(tables, bt); b++)
        {
            int n;
            if (lsf == 0)
            {
                n = b < half ? Slen1(compress) : Slen2(compress);
                if ((shared >> (b < 6 ? 0 : (b < 11 ? 1 : (b < 16 ? 2 : 3))) & 1) != 0) n = 0;
            }
            else n = LsfLength(compress, way, LsfPart(way, bt, b));
            PutBits(slots, slot, ref bitPos, (uint)side[s + SScf + b], n);
        }
        int bv = side[s + SBigValues];
        int end = bv * 2;
        int b0, b1;
        if (bt != 0)
        {
            b0 = XMath.Min(SwitchedRegion0End(tables, bt), end);
            b1 = end;
        }
        else
        {
            b0 = XMath.Min(tables[IBounds + XMath.Min(side[s + SRegion0] + 1, 22)], end);
            b1 = XMath.Min(tables[IBounds + XMath.Min(side[s + SRegion0] + side[s + SRegion1] + 2, 22)], end);
        }
        for (int i = 0; i < end; i += 2)
        {
            int t = i < b0 ? side[s + STable0] : i < b1 ? side[s + STable1] : side[s + STable2];
            if (t == 0) continue;
            int lin = tables[ILinbits + t];
            int x = ix[at + i], y = ix[at + i + 1];
            int ax = XMath.Abs(x), ay = XMath.Abs(y);
            int cx = ax > 15 ? 15 : ax, cy = ay > 15 ? 15 : ay;
            PutBits(slots, slot, ref bitPos, (uint)tables[IHCode + t * 256 + cx * 16 + cy], tables[IHLen + t * 256 + cx * 16 + cy]);
            if (lin > 0 && ax >= 15) PutBits(slots, slot, ref bitPos, (uint)(ax - 15), lin);
            if (ax != 0) PutBits(slots, slot, ref bitPos, x < 0 ? 1u : 0u, 1);
            if (lin > 0 && ay >= 15) PutBits(slots, slot, ref bitPos, (uint)(ay - 15), lin);
            if (ay != 0) PutBits(slots, slot, ref bitPos, y < 0 ? 1u : 0u, 1);
        }
        // count1
        int last = 575;
        while (last >= 0 && ix[at + last] == 0) last--;
        int c1End = last < 0 ? 0 : XMath.Min(576, ((last >> 2) + 1) << 2);
        int tbl = side[s + SCount1Table];
        for (int q = end; q < c1End; q += 4)
        {
            int v = ix[at + q], w = ix[at + q + 1], x = ix[at + q + 2], y = ix[at + q + 3];
            int code = (v != 0 ? 8 : 0) + (w != 0 ? 4 : 0) + (x != 0 ? 2 : 0) + (y != 0 ? 1 : 0);
            PutBits(slots, slot, ref bitPos, (uint)tables[IC1Code + tbl * 16 + code], tables[IC1Len + tbl * 16 + code]);
            if (v != 0) PutBits(slots, slot, ref bitPos, v < 0 ? 1u : 0u, 1);
            if (w != 0) PutBits(slots, slot, ref bitPos, w < 0 ? 1u : 0u, 1);
            if (x != 0) PutBits(slots, slot, ref bitPos, x < 0 ? 1u : 0u, 1);
            if (y != 0) PutBits(slots, slot, ref bitPos, y < 0 ? 1u : 0u, 1);
        }
    }

    /// <summary>
    /// One thread per frame: header and side info at out[frameOffsets[f]], the granules' bits from mainDataBegin[f] bytes
    /// before the frame's own main-data area (MainDataKernel); frameInfo[f] = (bitrate index, padding).
    /// <paramref name="lsf"/> = MPEG-2/2.5; <paramref name="sideBytes"/>: with the two of the CRC, if the frames have one; <paramref name="header"/>: see <see cref="HCrc"/>. The output is zeroed before (unused bytes are the stuffing); frames' main data
    /// never share a byte, so the threads write disjoint bytes.
    /// </summary>
    public static void WriteFrameKernel(Index1D i0, ArrayView<int> side, ArrayView<byte> slots, ArrayView<long> frameOffsets,
        ArrayView<int> frameInfo, ArrayView<int> mainDataBegin, ArrayView<byte> output, ArrayView<int> ms, int channels, int lsf,
        int version, int rateIndex, int sideBytes, int first, int header)
    {
        int f = first + i0;
        long baseByte = frameOffsets[f];
        int mdb = mainDataBegin[f];
        int bitPos = 0;
        int granules = lsf != 0 ? 1 : 2;
        // header
        PutBits(output, baseByte, ref bitPos, 0x7FF, 11);
        PutBits(output, baseByte, ref bitPos, (uint)version, 2);    // 3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5
        PutBits(output, baseByte, ref bitPos, 1, 2);                // layer III
        PutBits(output, baseByte, ref bitPos, (header & HCrc) != 0 ? 0u : 1u, 1);   // protection
        PutBits(output, baseByte, ref bitPos, (uint)frameInfo[f * 2], 4);
        PutBits(output, baseByte, ref bitPos, (uint)rateIndex, 2);
        PutBits(output, baseByte, ref bitPos, (uint)frameInfo[f * 2 + 1], 1);
        PutBits(output, baseByte, ref bitPos, (header & HPrivate) != 0 ? 1u : 0u, 1);
        PutBits(output, baseByte, ref bitPos, (uint)(header >> HMode & 3), 2);   // stereo, joint stereo, dual channel, mono
        PutBits(output, baseByte, ref bitPos, channels == 2 ? (ms[f] != 0 ? 2u : 0u) | (side[((long)f * granules * 2 + 1) * SideInts + SHold] != 0 ? 1u : 0u) : 0u, 2);   // mode extension: mid / side, intensity
        PutBits(output, baseByte, ref bitPos, (header & HCopyright) != 0 ? 1u : 0u, 1);
        PutBits(output, baseByte, ref bitPos, (header & HOriginal) != 0 ? 1u : 0u, 1);
        PutBits(output, baseByte, ref bitPos, (uint)(header >> HEmphasis & 3), 2);
        if ((header & HCrc) != 0) bitPos += 16;                     // the CRC comes last
        // side info
        if (lsf == 0)
        {
            PutBits(output, baseByte, ref bitPos, (uint)mdb, 9);    // main_data_begin
            PutBits(output, baseByte, ref bitPos, 0, channels == 1 ? 5 : 3);
            for (int c = 0; c < channels; c++)
            {
                // scfsi: the groups that the second granule takes over, the lowest bands first
                int shared = side[(((long)f * 2 + 1) * channels + c) * SideInts + SShare];
                PutBits(output, baseByte, ref bitPos, (uint)((shared & 1) << 3 | (shared & 2) << 1 | (shared & 4) >> 1 | shared >> 3), 4);
            }
        }
        else
        {
            PutBits(output, baseByte, ref bitPos, (uint)mdb, 8);
            PutBits(output, baseByte, ref bitPos, 0, channels == 1 ? 1 : 2);
        }
        for (int g = 0; g < granules; g++)
        {
            for (int c = 0; c < channels; c++)
            {
                long s = (((long)f * granules + g) * channels + c) * SideInts;
                PutBits(output, baseByte, ref bitPos, (uint)side[s + SPart23], 12);
                PutBits(output, baseByte, ref bitPos, (uint)side[s + SBigValues], 9);
                PutBits(output, baseByte, ref bitPos, (uint)side[s + SGlobalGain], 8);
                PutBits(output, baseByte, ref bitPos, (uint)side[s + SScfCompress], lsf != 0 ? 9 : 4);
                int bt = side[s + SBlockType];
                if (bt != 0)
                {
                    // window_switching_flag, block_type, mixed_block_flag, two table_selects, three subblock_gains
                    PutBits(output, baseByte, ref bitPos, 1, 1);
                    PutBits(output, baseByte, ref bitPos, (uint)bt, 2);
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + SMixed], 1);
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + STable0], 5);
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + STable1], 5);
                    for (int w = 0; w < 3; w++) PutBits(output, baseByte, ref bitPos, (uint)side[s + SSubGain + w], 3);
                }
                else
                {
                    PutBits(output, baseByte, ref bitPos, 0, 1);    // window_switching_flag
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + STable0], 5);
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + STable1], 5);
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + STable2], 5);
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + SRegion0], 4);
                    PutBits(output, baseByte, ref bitPos, (uint)side[s + SRegion1], 3);
                }
                if (lsf == 0) PutBits(output, baseByte, ref bitPos, (uint)side[s + SPreflag], 1);
                PutBits(output, baseByte, ref bitPos, (uint)side[s + SScfScale], 1);   // scalefac_scale
                PutBits(output, baseByte, ref bitPos, (uint)side[s + SCount1Table], 1);
            }
        }
        if ((header & HCrc) != 0)
        {
            // over the header's last two bytes and the side info
            uint crc = 0xFFFF;
            for (int i = 0; i < sideBytes; i++)
            {
                crc ^= (uint)output[baseByte + (i < 2 ? 2 + i : 4 + i)] << 8;
                for (int bit = 0; bit < 8; bit++) crc = (crc << 1 ^ ((crc & 0x8000) != 0 ? 0x8005u : 0u)) & 0xFFFF;
            }
            output[baseByte + 4] = (byte)(crc >> 8);
            output[baseByte + 5] = (byte)crc;
        }
        // main data: the granules in order, from mdb bytes before the frame's own main-data area (in the unused tail of
        // earlier frames' areas: the bit reservoir); the stream of main-data areas is addressed as one virtual byte run
        long area = AreaStart(frameOffsets, f, sideBytes);
        long vbit = (area - mdb) * 8;
        int k = f;   // the frame whose area holds the current virtual byte
        while (k > 0 && AreaStart(frameOffsets, k, sideBytes) > (vbit >> 3)) k--;
        for (int g = 0; g < granules; g++)
        {
            for (int c = 0; c < channels; c++)
            {
                long gi = ((long)f * granules + g) * channels + c;
                int bits = side[gi * SideInts + SPart23];
                long slot = gi * SlotBytes;
                for (int b = 0; b < bits; b++, vbit++)
                {
                    long vbyte = vbit >> 3;
                    while (AreaStart(frameOffsets, k + 1, sideBytes) <= vbyte) k++;
                    int bit = (slots[slot + (b >> 3)] >> (7 - (b & 7))) & 1;
                    if (bit != 0)
                    {
                        long o = frameOffsets[k] + 4 + sideBytes + (vbyte - AreaStart(frameOffsets, k, sideBytes));
                        output[o] = (byte)(output[o] | (0x80 >> (int)(vbit & 7)));
                    }
                }
            }
        }
    }

    /// <summary>
    /// Where frame f's main-data area (the bytes after its header and side info) starts in the run of all frames' areas:
    /// the bytes of the frames before it minus their headers and side info. f = frames gives the run's length.
    /// </summary>
    private static long AreaStart(ArrayView<long> frameOffsets, int f, int sideBytes) =>
        frameOffsets[f] - frameOffsets[0] - (long)f * (4 + sideBytes);

    // ------------------------------------------------------------------ bit reservoir

    /// <summary>
    /// One thread, constant bit rate with the bit reservoir: the bit budget of every granule-channel, frame by frame.
    /// A frame's demand is its perceptual entropy relative to the stream's mean frame PE, as a share of its own main-data
    /// bits (a quiet frame at least half of them). It may spend its own area plus the reservoir R the frames before it
    /// left (planned, at most <paramref name="maxBack"/> bytes: main_data_begin's reach, 511 MPEG-1 / 255 MPEG-2 / 2.5),
    /// and must spend enough that no more than maxBack bytes stay unused (bytes past the reach are lost). The encoder sees
    /// the whole stream, so a run of demanding frames shares the reservoir by excess demand (looking up to 8 frames
    /// ahead) rather than its first frame draining it, and a frame that needs less saves only what the demanding frames
    /// ahead will lack (a steady passage keeps an even split; the end of the stream leaves nothing unspent); at most 4095
    /// bits per granule-channel. The frame's bits go to its granule-channels by PE (SplitBudget). The next frame's R is
    /// what this frame's budgets leave, rounded to whole bytes. The quantizers use at most their budgets, so the real
    /// reservoir (MainDataKernel) is never smaller than the plan.
    /// A launch does <paramref name="count"/> frames from <paramref name="first"/> on, with R in state[0] between them. What each frame wants over its own
    /// bits is in <paramref name="excess"/> already (<see cref="FrameExcessKernel"/>).
    /// </summary>
    public static void ReservoirBudgetKernel(Index1D _, ArrayView<int> side, ArrayView<float> pe, ArrayView<long> frameOffsets, ArrayView<long> excess,
        ArrayView<long> state, int frames, int first, int count, int granulesPerFrame, int channels, int sideBytes, int maxBack)
    {
        int units = granulesPerFrame * channels;
        long reservoir = first == 0 ? 0 : state[0];   // bytes
        for (int f = first; f < first + count; f++)
        {
            long own = AreaStart(frameOffsets, f + 1, sideBytes) - AreaStart(frameOffsets, f, sideBytes);
            long u0 = (long)f * units;
            long over = excess[f];
            // the frames ahead (up to 8): the excess demand of the run that continues from here, and of all of them
            long runExcess = XMath.Max(over, 0L), ahead = 0;
            bool inRun = over > 0;
            for (int j = f + 1; j < frames && j < f + 8; j++)
            {
                long e = excess[j];
                if (e <= 0) inRun = false;
                else
                {
                    ahead += e;
                    if (inRun) runExcess += e;
                }
            }
            reservoir = Spend(side, pe, u0, units, own, over, runExcess, ahead, reservoir, maxBack);
        }
        state[0] = reservoir;
    }

    /// <summary>
    /// A frame's bits, shared among its granule-channels, and the reservoir's bytes after it. <paramref name="own"/>: the bytes of its own area; <paramref name="over"/>: the bits it wants over
    /// those; <paramref name="runExcess"/>: what it and the demanding frames right behind it want over theirs; <paramref name="ahead"/>: what all demanding frames of the next few do.
    /// </summary>
    private static long Spend(ArrayView<int> side, ArrayView<float> pe, long u0, int units, long own, long over, long runExcess, long ahead, long reservoir, int maxBack)
    {
        long want;
        if (over > 0)
        {
            // a run of demanding frames starts or continues here: it cannot refill the reservoir, so the frames of the
            // run share what is in it by their excess demand instead of the first taking it all
            want = own * 8 + XMath.Min(over, reservoir * 8 * over / runExcess);
        }
        else
        {
            // a frame that needs less saves only what the demanding frames ahead will lack: with nothing ahead to
            // spend it on (a steady passage, the end of the stream) it keeps its own bits
            long lacking = XMath.Max(ahead - reservoir * 8, 0L);
            want = own * 8 - XMath.Min(-over, lacking);
        }
        long available = (reservoir + own) * 8;
        long bits = XMath.Clamp(want, XMath.Max(available - (long)maxBack * 8, 0L), available);
        long hold = 0;
        for (int u = 0; u < units; u++) hold += side[(u0 + u) * SideInts + SHold];
        bits = XMath.Max(XMath.Min(bits, (long)units * 4095), hold);
        SplitBudget(side, pe, u0, units, (int)bits);
        long used = 0;
        for (int u = 0; u < units; u++) used += side[(u0 + u) * SideInts + SBudget];
        return XMath.Min((long)maxBack, reservoir + own - (used + 7) / 8);
    }

    /// <summary>Frames after a frame that the plan of the bit reservoir looks at.</summary>
    public const int FramesAhead = 7;

    /// <summary>What a stream's bit reservoir carries from launch to launch: its bytes, and the perceptual entropy of the frames so far in sixteenths.</summary>
    public const int BReservoir = 0, BEntropy = 1, BudgetLongs = 2;

    /// <summary>
    /// <see cref="ReservoirBudgetKernel"/> for a sound that comes in parts. The mean frame is not that of the whole sound, which nobody knows yet, but of the frames up to the
    /// <see cref="FramesAhead"/>th after this one, so a frame gets the same bits however the sound was divided. <paramref name="before"/>: frames before the run's first;
    /// <paramref name="frames"/>: those of the run, whose last <see cref="FramesAhead"/> are only looked at unless the sound ends there. <paramref name="state"/> is 0 at the start.
    /// </summary>
    public static void StreamBudgetKernel(Index1D _, ArrayView<int> side, ArrayView<float> pe, ArrayView<long> frameOffsets, ArrayView<long> state, long before, int frames, int first, int count,
        int granulesPerFrame, int channels, int sideBytes, int maxBack)
    {
        int units = granulesPerFrame * channels;
        long reservoir = state[BReservoir], entropy = state[BEntropy];
        for (int f = first; f < first + count; f++)
        {
            int end = XMath.Min(f + FramesAhead + 1, frames);
            // the total has all frames up to the one before the last that this one looks at
            for (int j = before + f == 0 ? 0 : f + FramesAhead; j < end; j++) entropy += (long)(FrameEntropy(pe, j, units) * 16f);
            float mean = (int)(entropy / (before + end)) / 16f;
            long over = 0, runExcess = 0, ahead = 0;
            bool inRun = true;
            for (int j = f; j < end; j++)
            {
                long area = AreaStart(frameOffsets, j + 1, sideBytes) - AreaStart(frameOffsets, j, sideBytes);
                long e = Wanted(FrameEntropy(pe, j, units), area, mean) - area * 8;
                if (e <= 0) inRun = false;
                if (j == f) over = e;
                else ahead += XMath.Max(e, 0L);
                if (inRun) runExcess += e;
            }
            long own = AreaStart(frameOffsets, f + 1, sideBytes) - AreaStart(frameOffsets, f, sideBytes);
            reservoir = Spend(side, pe, (long)f * units, units, own, over, runExcess, ahead, reservoir, maxBack);
        }
        state[BReservoir] = reservoir;
        state[BEntropy] = entropy;
    }

    /// <summary>A frame's perceptual entropy: that of its granule-channels together.</summary>
    private static float FrameEntropy(ArrayView<float> pe, int f, int units)
    {
        float sum = 0;
        for (int u = 0; u < units; u++) sum += pe[(long)f * units + u];
        return sum;
    }

    /// <summary>One thread: the perceptual entropy of the units from <paramref name="first"/> on added to total[0], in their order (so its rounding is the same however many a launch does).</summary>
    public static void EntropyTotalKernel(Index1D _, ArrayView<float> pe, ArrayView<float> total, int first, int count)
    {
        float sum = first == 0 ? 0 : total[0];
        for (int u = first; u < first + count; u++) sum += pe[u];
        total[0] = sum;
    }

    /// <summary>One thread per frame: the bits it wants (<see cref="Wanted"/>) over those of its own main-data area.</summary>
    public static void FrameExcessKernel(Index1D i, ArrayView<float> pe, ArrayView<long> frameOffsets, ArrayView<float> total, ArrayView<long> excess, int frames,
        int units, int sideBytes)
    {
        int f = i;
        long own = AreaStart(frameOffsets, f + 1, sideBytes) - AreaStart(frameOffsets, f, sideBytes);
        excess[f] = Wanted(FrameEntropy(pe, f, units), own, total[0] / frames) - own * 8;
    }

    /// <summary>
    /// A frame's wanted bits: its main-data bits scaled by its PE over the mean frame PE, at least half of them. Ratios
    /// within a factor 2^(1/4) of 1 count as 1 and larger deviations shrink by that factor (continuous): a stationary
    /// signal's PE wanders by a few dB from frame to frame, and moving bits on that noise only costs quality (an even
    /// split is best for a steady signal).
    /// </summary>
    private static long Wanted(float framePe, long own, float meanFrame)
    {
        float ratio = meanFrame > 0 ? framePe / meanFrame : 1f;
        const float Zone = 1.18920712f;   // 2^(1/4)
        ratio = ratio > Zone ? ratio / Zone : ratio < 1f / Zone ? ratio * Zone : 1f;
        return (long)(own * 8 * XMath.Max(ratio, 0.5f));
    }

    /// <summary>
    /// One thread, after quantization: each frame's main_data_begin from the bits the granules really used. Frame f's main
    /// data starts where the previous frame's ended (rounded up to a byte), at most maxBack bytes before its own area, and at most <see cref="DecoderBytes"/> with the frame
    /// (0 = no reservoir: every frame holds its own main data). A launch does <paramref name="count"/> frames from
    /// <paramref name="first"/> on, with that end in state[0] between them; <paramref name="moved"/>: so many bytes later the run begins that it now counts from (a stream's next part).
    /// </summary>
    public static void MainDataKernel(Index1D _, ArrayView<int> side, ArrayView<long> frameOffsets, ArrayView<int> mainDataBegin, ArrayView<long> state,
        int first, int count, int granulesPerFrame, int channels, int sideBytes, int maxBack, long moved)
    {
        int units = granulesPerFrame * channels;
        long end = first == 0 ? 0 : state[0] - moved;   // virtual byte where the previous frame's main data ended
        for (int f = first; f < first + count; f++)
        {
            long area = AreaStart(frameOffsets, f, sideBytes);
            long size = frameOffsets[f + 1] - frameOffsets[f], reach = XMath.Min((long)maxBack, XMath.Max(DecoderBytes - size, 0L));
            long start = XMath.Max(end, area - reach);
            mainDataBegin[f] = (int)(area - start);
            long bits = 0;
            for (int u = 0; u < units; u++) bits += side[((long)f * units + u) * SideInts + SPart23];
            end = start + (bits + 7) / 8;
        }
        state[0] = end;
    }
}

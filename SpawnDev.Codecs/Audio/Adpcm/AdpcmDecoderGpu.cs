// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// ADPCM as sound files have it: Microsoft's (WAV format 2), IMA's in the blocks of WAV (format 0x11, 4 or 3 bits a sample) and in Apple's packets (AIFC and CAF, "ima4"), and IMA's in the blocks
// of games: the Xbox's (format 0x69) and Duck's DK4 and DK3 (0x61 and 0x62). One thread decodes one block of one channel.
//
// Written from the public descriptions (IMA's Recommended Practices for Enhancing Digital Audio Compatibility, Microsoft's Multimedia Data Standards Update, Apple's QuickTime File Format), and
// checked against what ffmpeg 8.1 plays (measured as a black box, 2026-12-23: the same samples).
//
// The blocks of games follow MultimediaWiki's descriptions, corrected by measuring what ffmpeg plays, but for the rounding: ffmpeg takes (2 code + 1) step / 8 there, and IMA's own sum of a step's
// half, quarter and eighth, each of them rounded down, is what the Xbox's players have (vgmstream) and what comes closer to the samples in the block headers of a DK3 file of Duck's own encoder
// (the median distance behind a block is 13 against 18; for DK4 there is no difference to speak of). A block of either sounds up to some 1/1000 of full scale different, no more.
// Where the sum of DK3's two channels leaves the 16 bits it is cut off here; in ffmpeg it wraps around.
//
// Apple's packets hang together: a packet's header has only the upper 9 bits of the sample before it. When that sample is less than 128 away and the step is the same, decoding goes on from the
// sample itself; the header alone would be up to 127 off for the whole packet. The steps do not depend on the samples, so what a packet makes of the sample before it is an addition and a limit:
//     last = min(max(before + sum, low), high)
// Every packet finds its three numbers for itself, one thread a channel goes through them to find where each packet begins, and then all packets decode at once.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Adpcm;

/// <summary>The kinds of ADPCM.</summary>
internal enum AdpcmKind
{
    /// <summary>Microsoft's.</summary>
    Microsoft,
    /// <summary>IMA's in the blocks of WAV.</summary>
    Ima,
    /// <summary>IMA's in Apple's packets.</summary>
    ImaApple,
    /// <summary>IMA's in the blocks of the Xbox: as in WAV, but a block's last code does not play.</summary>
    ImaXbox,
    /// <summary>IMA's in Duck's DK4 blocks: the channels take turns code by code, a byte's upper one first.</summary>
    DuckDk4,
    /// <summary>IMA's in Duck's DK3 blocks: the sum of two channels, and at half its rate what they are apart.</summary>
    DuckDk3,
}

/// <summary>How a track's samples lie in its blocks.</summary>
/// <param name="Kind">Whose it is.</param>
/// <param name="Bits">Bits a sample: 4, or 3 with <see cref="AdpcmKind.Ima"/>.</param>
/// <param name="BlockBytes">A block with all its channels.</param>
/// <param name="Coefficients">Microsoft's: the pairs that a block chooses from.</param>
internal sealed record AdpcmLayout(AdpcmKind Kind, int Bits, int BlockBytes, int[] Coefficients)
{
    /// <summary>The bytes in front of a block's codes, all channels'.</summary>
    public int HeaderBytes(int channels) => Kind switch
    {
        AdpcmKind.Microsoft => 7 * channels,
        AdpcmKind.ImaApple => 2 * channels,
        AdpcmKind.DuckDk3 => 16,
        _ => 4 * channels,
    };

    /// <summary>The samples of each channel in <paramref name="bytes"/> bytes of a block, which may be cut off.</summary>
    public int SamplesIn(int bytes, int channels)
    {
        int codes = bytes - HeaderBytes(channels);
        if (codes < 0) return 0;
        return Kind switch
        {
            AdpcmKind.Microsoft => 2 + codes * 2 / channels,
            AdpcmKind.Ima => 1 + codes / (Bits == 3 ? 12 * channels : 4 * channels) * (Bits == 3 ? 32 : 8),   // the channels take turns in words of 32 bits
            AdpcmKind.ImaXbox => codes / (4 * channels) * 8,   // the header's sample is one of them
            AdpcmKind.DuckDk4 => 1 + codes * 2 / channels,
            AdpcmKind.DuckDk3 => codes * 2 / 3 * 2,
            _ => bytes == BlockBytes ? 64 : 0,
        };
    }

    /// <summary>Whether such blocks can be: they hold more than their headers.</summary>
    public bool IsValid(int channels) => channels > 0 && BlockBytes > HeaderBytes(channels) && Kind switch
    {
        AdpcmKind.Microsoft => Bits == 4 && Coefficients.Length >= 2,
        AdpcmKind.Ima => Bits is 3 or 4,
        AdpcmKind.ImaXbox or AdpcmKind.DuckDk4 => Bits == 4,
        AdpcmKind.DuckDk3 => Bits == 4 && channels == 2,
        _ => Bits == 4 && BlockBytes == 34 * channels,
    };
}

/// <summary>What the kernels know of the blocks in the buffer.</summary>
public struct AdpcmBlocks
{
    /// <summary>Channels.</summary>
    public int Channels;
    /// <summary>Bytes of a block.</summary>
    public int BlockBytes;
    /// <summary>Bits a sample.</summary>
    public int Bits;
    /// <summary>Blocks in the buffer.</summary>
    public int Count;
    /// <summary>Samples of each channel in a block.</summary>
    public int Samples;
    /// <summary>And in the last one, which may be cut off.</summary>
    public int LastSamples;
    /// <summary>Microsoft's: pairs of coefficients.</summary>
    public int Pairs;
}

/// <summary>Decodes ADPCM.</summary>
internal sealed class AdpcmDecoderGpu
{
    // the table: 89 steps of IMA's, 9 factors of Microsoft's by a code's magnitude, then the pairs of coefficients
    private const int Factors = 89, Pairs = Factors + 9;

    internal static readonly int[] Table =
    [
        7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
        494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
        10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
        230, 230, 230, 230, 307, 409, 512, 614, 768,
    ];

    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<float>, AdpcmBlocks>? _microsoft, _ima, _dk4, _dk3;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>>? _effects;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _starts;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int>? _apple;

    public AdpcmDecoderGpu(Accelerator accelerator) => _acc = accelerator;

    /// <summary>Builds the kernels of <paramref name="kind"/>.</summary>
    public async Task EnsureAsync(AdpcmKind kind)
    {
        if (kind == AdpcmKind.Microsoft)
            _microsoft ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<float>, AdpcmBlocks>(MicrosoftKernel));
        else if (kind is AdpcmKind.Ima or AdpcmKind.ImaXbox)
            _ima ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<float>, AdpcmBlocks>(ImaKernel));
        else if (kind == AdpcmKind.DuckDk4)
            _dk4 ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<float>, AdpcmBlocks>(Dk4Kernel));
        else if (kind == AdpcmKind.DuckDk3)
            _dk3 ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<float>, AdpcmBlocks>(Dk3Kernel));
        else
            await KernelLoadBatch.RunAsync(_acc, async () =>
            {
                _effects ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(EffectsKernel);
                _starts ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(StartsKernel);
                _apple ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int>(AppleKernel);
            });
    }

    /// <summary>The interleaved samples of <paramref name="data"/>, about <paramref name="chunk"/> to a piece.</summary>
    public async Task<List<float[]>> DecodeAsync(byte[] data, AdpcmLayout layout, int channels, int chunk = 1 << 20)
    {
        if (!layout.IsValid(channels)) throw new InvalidDataException($"ADPCM of {layout.Bits} bits in blocks of {layout.BlockBytes} bytes for {channels} channels.");
        await EnsureAsync(layout.Kind);
        var parts = new List<float[]>();
        int size = layout.BlockBytes, each = layout.SamplesIn(size, channels), whole = data.Length / size;
        int last = layout.SamplesIn(data.Length - whole * size, channels), blocks = whole + (last > 0 ? 1 : 0);
        if (blocks == 0) return parts;
        int most = (int)Math.Clamp((long)chunk / ((long)each * channels), 1, blocks);
        using var raw = _acc.Allocate1D<byte>((long)most * size);
        using var samples = _acc.Allocate1D<float>((long)most * each * channels);
        using var table = _acc.Allocate1D<int>(Pairs + layout.Coefficients.Length);
        int[] numbers = [.. Table, .. layout.Coefficients];
        table.View.CopyFromCPU(numbers);
        bool apple = layout.Kind == AdpcmKind.ImaApple;
        using var effects = _acc.Allocate1D<int>(apple ? 4L * most * channels : 1);
        using var starts = _acc.Allocate1D<int>(apple ? (long)most * channels : 1);
        using var state = _acc.Allocate1D<int>(2 * channels);   // each channel's last sample and step
        if (apple) state.View.CopyFromCPU(Enumerable.Repeat(-1, 2 * channels).ToArray());   // no step: nothing came before
        for (int first = 0; first < blocks; first += most)
        {
            int count = Math.Min(most, blocks - first), at = first * size;
            var shape = new AdpcmBlocks
            {
                Channels = channels,
                BlockBytes = size,
                Bits = layout.Bits,
                Count = count,
                Samples = each,
                LastSamples = first + count > whole ? last : each,
                Pairs = layout.Coefficients.Length / 2,
            };
            DeviceTransfer.Upload(raw.View, data.AsSpan(at, Math.Min(count * size, data.Length - at)));
            int threads = count * channels;
            if (apple)
            {
                _effects!(threads, raw.View, table.View, effects.View);
                _starts!(channels, raw.View, effects.View, starts.View, state.View, channels, count);
                _apple!(threads, raw.View, table.View, starts.View, samples.View, channels);
            }
            else (layout.Kind switch { AdpcmKind.Microsoft => _microsoft, AdpcmKind.DuckDk4 => _dk4, AdpcmKind.DuckDk3 => _dk3, _ => _ima })!(threads, raw.View, table.View, samples.View, shape);
            parts.Add(await samples.View.SubView(0, ((long)(count - 1) * each + shape.LastSamples) * channels).CopyToHostAsync());
        }
        return parts;
    }

    private static int Limited(int value) => IntrinsicMath.Clamp(value, -32768, 32767);

    private static int Int16(ArrayView<byte> data, int at) => (short)(data[at] | data[at + 1] << 8);

    /// <summary>
    /// A channel of a block: the number of its pair of coefficients, its step, its second sample and its first, for all channels in turn; then codes of 4 bits, the upper ones first, the
    /// channels in turn. The next sample is foretold from the two before it, in 1/256; the division rounds towards zero.
    /// </summary>
    private static void MicrosoftKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<float> samples, AdpcmBlocks blocks)
    {
        int channels = blocks.Channels, block = i / channels, c = i - block * channels, at = block * blocks.BlockBytes;
        int to = block * blocks.Samples * channels + c, count = block == blocks.Count - 1 ? blocks.LastSamples : blocks.Samples;
        int pair = Pairs + 2 * IntrinsicMath.Min(data[at + c], blocks.Pairs - 1), a = table[pair], b = table[pair + 1];
        int step = Int16(data, at + channels + 2 * c), before = Int16(data, at + 3 * channels + 2 * c), second = Int16(data, at + 5 * channels + 2 * c);
        samples[to] = second * (1f / 32768f);
        samples[to + channels] = before * (1f / 32768f);
        int codes = at + 7 * channels;
        for (int n = 2; n < count; n++)
        {
            int k = (n - 2) * channels + c, code = data[codes + (k >> 1)] >> ((k & 1) == 0 ? 4 : 0) & 15;
            if (code >= 8) code -= 16;
            int sample = Limited((before * a + second * b) / 256 + code * step);
            step = IntrinsicMath.Clamp(table[Factors + (code < 0 ? -code : code)] * step >> 8, 16, int.MaxValue / 768);   // the largest that the next factor leaves an integer
            second = before;
            before = sample;
            samples[to + n * channels] = sample * (1f / 32768f);
        }
    }

    /// <summary>What a code adds: a half, a quarter ... of twice the step by its bits, and the rest of the step's shift; its highest bit is the sign.</summary>
    internal static int Difference(int code, int step, int bits)
    {
        int d = step >> (bits - 1);
        for (int k = 0; k < bits - 1; k++)
            if ((code >> (bits - 2 - k) & 1) != 0) d += step >> k;
        return (code >> (bits - 1) & 1) != 0 ? -d : d;
    }

    /// <summary>The step's number behind a code.</summary>
    internal static int NextStep(int index, int code, int bits)
    {
        int half = 1 << (bits - 2), size = code & (2 * half - 1);
        // 4 bits: -1 four times, 2, 4, 6, 8; 3 bits: -1 twice, 1, 2
        int change = size < half ? -1 : (size - half + 1) * (bits == 4 ? 2 : 1);
        return IntrinsicMath.Clamp(index + change, 0, 88);
    }

    /// <summary>A channel of a block: its first sample and its step, for all channels in turn; then codes, the lowest bits first, the channels in turn with 8 codes of 4 bits or 32 of 3.</summary>
    private static void ImaKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<float> samples, AdpcmBlocks blocks)
    {
        int channels = blocks.Channels, bits = blocks.Bits, block = i / channels, c = i - block * channels, at = block * blocks.BlockBytes;
        int to = block * blocks.Samples * channels + c, count = block == blocks.Count - 1 ? blocks.LastSamples : blocks.Samples;
        int sample = Int16(data, at + 4 * c), index = IntrinsicMath.Min((int)data[at + 4 * c + 2], 88);
        samples[to] = sample * (1f / 32768f);
        int words = bits == 3 ? 3 : 1, turn = bits == 3 ? 32 : 8, codes = at + 4 * channels + 4 * c;
        for (int n = 1; n < count; n++)
        {
            int k = n - 1, group = k / turn, bit = (k - group * turn) * bits, low = bit >> 3;
            int from = codes + 4 * channels * words * group;   // the channel's words of this turn are 4 * channels bytes apart
            int code = data[from + (low >> 2) * 4 * channels + (low & 3)];
            if ((bit & 7) + bits > 8) code |= data[from + (low + 1 >> 2) * 4 * channels + (low + 1 & 3)] << 8;
            code = code >> (bit & 7) & (1 << bits) - 1;
            sample = Limited(sample + Difference(code, table[index], bits));
            index = NextStep(index, code, bits);
            samples[to + n * channels] = sample * (1f / 32768f);
        }
    }

    /// <summary>A channel of a block of Duck's DK4: its first sample and its step, for all channels in turn; then codes, a byte's upper one first, the channels in turn.</summary>
    private static void Dk4Kernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<float> samples, AdpcmBlocks blocks)
    {
        int channels = blocks.Channels, block = i / channels, c = i - block * channels, at = block * blocks.BlockBytes;
        int to = block * blocks.Samples * channels + c, count = block == blocks.Count - 1 ? blocks.LastSamples : blocks.Samples;
        int sample = Int16(data, at + 4 * c), index = IntrinsicMath.Min((int)data[at + 4 * c + 2], 88), codes = at + 4 * channels;
        samples[to] = sample * (1f / 32768f);
        for (int n = 1; n < count; n++)
        {
            int k = (n - 1) * channels + c, code = data[codes + (k >> 1)] >> ((k & 1) == 0 ? 4 : 0) & 15;
            sample = Limited(sample + Difference(code, table[index], 4));
            index = NextStep(index, code, 4);
            samples[to + n * channels] = sample * (1f / 32768f);
        }
    }

    /// <summary>
    /// A channel of a block of Duck's DK3. Its header has 10 bytes that do not matter, the sum's first value, that of the difference, and the numbers of their steps. Three codes, a byte's lower one
    /// first, make two samples of each channel: the sum's, the difference's, and the sum's once more. Both threads of a block follow both.
    /// </summary>
    private static void Dk3Kernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<float> samples, AdpcmBlocks blocks)
    {
        int block = i / 2, c = i - 2 * block, at = block * blocks.BlockBytes, to = 2 * block * blocks.Samples + c, count = block == blocks.Count - 1 ? blocks.LastSamples : blocks.Samples;
        int sum = Int16(data, at + 10), apart = Int16(data, at + 12), sumIndex = IntrinsicMath.Min((int)data[at + 14], 88), apartIndex = IntrinsicMath.Min((int)data[at + 15], 88);
        for (int n = 0; n < count; n++)
        {
            int k = (n >> 1) * 3 + ((n & 1) << 1), code = data[at + 16 + (k >> 1)] >> ((k & 1) << 2) & 15;
            sum = Limited(sum + Difference(code, table[sumIndex], 4));
            sumIndex = NextStep(sumIndex, code, 4);
            if ((n & 1) == 0)
            {
                int other = data[at + 16 + (k + 1 >> 1)] >> ((k + 1 & 1) << 2) & 15;
                apart = Limited(apart + Difference(other, table[apartIndex], 4));
                apartIndex = NextStep(apartIndex, other, 4);
            }
            samples[to + 2 * n] = Limited(c == 0 ? sum + apart : sum - apart) * (1f / 32768f);
        }
    }

    /// <summary>The header of a packet of Apple's: the most significant byte first, 9 bits of the sample, 7 of the step's number.</summary>
    private static int AppleHeader(ArrayView<byte> data, int packet) => data[34 * packet] << 8 | data[34 * packet + 1];

    /// <summary>What packet <paramref name="i"/> makes of the sample before it: the sum, the two limits, and the number of its last step.</summary>
    private static void EffectsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> effects)
    {
        int packet = i, index = IntrinsicMath.Min(AppleHeader(data, packet) & 127, 88), sum = 0, low = -32768, high = 32767;
        for (int n = 0; n < 64; n++)
        {
            int code = data[34 * packet + 2 + (n >> 1)] >> ((n & 1) << 2) & 15, d = Difference(code, table[index], 4);
            sum += d;
            low = Limited(low + d);
            high = Limited(high + d);
            index = NextStep(index, code, 4);
        }
        effects[4 * packet] = sum;
        effects[4 * packet + 1] = low;
        effects[4 * packet + 2] = high;
        effects[4 * packet + 3] = index;
    }

    /// <summary>One thread a channel: the sample from which each of its packets goes on.</summary>
    private static void StartsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> effects, ArrayView<int> starts, ArrayView<int> state, int channels, int count)
    {
        int c = i, sample = state[2 * c], index = state[2 * c + 1];
        for (int k = 0; k < count; k++)
        {
            int packet = k * channels + c, header = AppleHeader(data, packet), said = (short)(header & 0xFF80), off = sample - said;
            if (index != IntrinsicMath.Min(header & 127, 88) || off <= -128 || off >= 128) sample = said;
            starts[packet] = sample;
            sample = IntrinsicMath.Min(IntrinsicMath.Max(sample + effects[4 * packet], effects[4 * packet + 1]), effects[4 * packet + 2]);
            index = effects[4 * packet + 3];
        }
        state[2 * c] = sample;
        state[2 * c + 1] = index;
    }

    /// <summary>The 64 samples of a packet; the packets of the channels take turns.</summary>
    private static void AppleKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> starts, ArrayView<float> samples, int channels)
    {
        int packet = i, block = packet / channels, to = block * 64 * channels + packet - block * channels;
        int sample = starts[packet], index = IntrinsicMath.Min(AppleHeader(data, packet) & 127, 88);
        for (int n = 0; n < 64; n++)
        {
            int code = data[34 * packet + 2 + (n >> 1)] >> ((n & 1) << 2) & 15;
            sample = Limited(sample + Difference(code, table[index], 4));
            index = NextStep(index, code, 4);
            samples[to + n * channels] = sample * (1f / 32768f);
        }
    }
}

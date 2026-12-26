// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The codecs of telephones as sound files have them: ITU-T G.726 (16, 24, 32 and 40 kbit/s; at 32 it is G.721, at 24 and 40 the older G.723), ITU-T G.722 (64 kbit/s, two bands), GSM 06.10 (full
// rate, 13 kbit/s), and the ADPCM of Yamaha, Dialogic (OKI's) and Creative.
//
// Written from the ITU's and ETSI's descriptions with the help of Sun's G.72x sources ("provided for unrestricted use"), libgsm (Jutta Degener and Carsten Bormann, TU Berlin: "any use of this
// software is permitted provided that this notice is not removed") and the G.722 decoder of WebRTC (public domain contributions). Checked with scripts/audio/make_telephone_fixtures.py: G.726
// against all 40 of the ITU's test sequences for decoders that begin at rest, GSM against libgsm, G.722 and Yamaha's against what ffmpeg 8.1 plays. ffmpeg's G.726 differs from the ITU's in the
// last bits, and its own GSM decoder where values are cut off at 16 bits; there the standards count.
//
// Such a stream has no places to begin at: every sample needs the filters' state behind the one before it. But the filters forget, on purpose, so that both ends of a line agree again after an
// error, and because they count in integers they come to exactly the same state, after some thousand samples. So the stream is cut into segments, one thread each:
//     1. Every segment is decoded from a guess of its start: the state at rest (the first one: the true state).
//     2. Every segment whose start is not what the segment before it ended with is decoded again, from that.
//     3. That is repeated until no segment changes. Then each begins where the one before it ended, so the samples are those that one thread would find.
// It takes 3 or 4 rounds as a rule. A stream that never forgets would take as many rounds as it has segments, and be as slow as with one thread, but not wrong.
// In Yamaha's ADPCM only the step forgets; the sample is a sum. The steps do not depend on it, so what a segment makes of the sample before it is an addition and a limit, as with Apple's packets
// (AdpcmDecoderGpu), and one thread a channel goes through the segments for that. Dialogic's and Creative's are in TelephoneDecoderGpu.Dialogic.cs.

using System.Numerics;
using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Adpcm;

/// <summary>The codecs of telephones, by how a file stores them.</summary>
internal enum TelephoneKind
{
    /// <summary>G.722: a byte for two samples.</summary>
    G722,
    /// <summary>G.726, a byte's highest bits first (WAV).</summary>
    G726,
    /// <summary>G.726, a byte's lowest bits first (AU, AIFC).</summary>
    G726LowFirst,
    /// <summary>Yamaha's ADPCM: 4 bits a sample, a byte's lower ones first, the channels in turn.</summary>
    Yamaha,
    /// <summary>Dialogic's ADPCM, which is OKI's: 4 bits a sample, a byte's upper ones first, the channels in turn.</summary>
    Dialogic,
    /// <summary>Creative's ADPCM: 4 bits a sample, a byte's upper ones first, the channels in turn.</summary>
    Creative,
    /// <summary>GSM 06.10: 160 samples in 33 bytes, the highest bits first, behind 4 bits of 1101.</summary>
    Gsm,
    /// <summary>GSM 06.10 as Microsoft stores it: 320 samples in 65 bytes, the lowest bits first.</summary>
    GsmMicrosoft,
}

/// <summary>How a telephone codec's stream lies in the file.</summary>
/// <param name="Kind">Which.</param>
/// <param name="Bits">G.726: bits a sample, 2 to 5.</param>
internal sealed record TelephoneLayout(TelephoneKind Kind, int Bits = 4)
{
    /// <summary>Whether the channels take turns code by code, 4 bits each.</summary>
    private bool InTurn => Kind is TelephoneKind.Yamaha or TelephoneKind.Dialogic or TelephoneKind.Creative;

    /// <summary>The smallest piece that ends with a byte: its bytes, and its samples of each channel.</summary>
    public (int Bytes, int Samples) Unit(int channels) => Kind switch
    {
        TelephoneKind.G722 => (1, 2),
        TelephoneKind.Yamaha or TelephoneKind.Dialogic or TelephoneKind.Creative => (channels, 2),
        TelephoneKind.Gsm => (33, 160),
        TelephoneKind.GsmMicrosoft => (65, 320),
        _ => (Bits, 8),
    };

    /// <summary>The samples of each channel in <paramref name="bytes"/> bytes; a frame that is cut off has none.</summary>
    public long SamplesIn(long bytes, int channels)
    {
        var (size, samples) = Unit(channels);
        return Kind is TelephoneKind.G726 or TelephoneKind.G726LowFirst ? bytes * 8 / Bits : (InTurn ? bytes * 2 / channels : bytes / size * samples);
    }

    /// <summary>Whether there is such a stream: all but the kinds of ADPCM have one channel.</summary>
    public bool IsValid(int channels) => Bits is >= 2 and <= 5 && (channels == 1 || InTurn && channels > 0);
}

/// <summary>What the kernels know of the segments in the buffer.</summary>
public struct TelephoneSegments
{
    /// <summary>Segments in the buffer.</summary>
    public int Count;
    /// <summary>Bytes of a segment.</summary>
    public int Bytes;
    /// <summary>Samples of each channel in a segment.</summary>
    public int Samples;
    /// <summary>And in the last one.</summary>
    public int LastSamples;
    /// <summary>Bits a sample.</summary>
    public int Bits;
    /// <summary>1: a byte's lowest bits come first.</summary>
    public int LowFirst;
    /// <summary>Channels.</summary>
    public int Channels;
}

/// <summary>Decodes G.722, G.726, GSM 06.10 and the ADPCM of Yamaha, Dialogic and Creative.</summary>
internal sealed partial class TelephoneDecoderGpu
{
    private const int LowLog = 180, HighLog = 196, LowStep = 200, LowFull = 216, HighStep = 280, Scale = 284, Mirror = 316, Areas = 328, AreaLeast = 336, AreaOffset = 344, AreaBits = 352, Gains = 360, Mantissas = 364, Yamaha = 372, Dialogic = 380;
    internal static readonly int[] Table =
    [
        // G.726 with 2 bits: by code the logarithm of the difference, how the step follows it, and how fast
        116, 365, 365, 116, -704, 14048, 14048, -704, 0, 3584, 3584, 0,
        // G.726 with 3 bits: by code the logarithm of the difference, how the step follows it, and how fast
        -2048, 135, 273, 373, 373, 273, 135, -2048, -128, 960, 4384, 18624, 18624, 4384, 960, -128, 0, 512, 1024, 3584, 3584, 1024, 512, 0,
        // G.726 with 4 bits: by code the logarithm of the difference, how the step follows it, and how fast
        -2048, 4, 135, 213, 273, 323, 373, 425, 425, 373, 323, 273, 213, 135, 4, -2048, -384, 576, 1312, 2048, 3584, 6336, 11360, 35904, 35904, 11360, 6336, 3584, 2048, 1312, 576, -384, 0,
        0, 0, 512, 512, 512, 1536, 3584, 3584, 1536, 512, 512, 512, 0, 0, 0,
        // G.726 with 5 bits: by code the logarithm of the difference, how the step follows it, and how fast
        -2048, -66, 28, 104, 169, 224, 274, 318, 358, 395, 429, 459, 488, 514, 539, 566, 566, 539, 514, 488, 459, 429, 395, 358, 318, 274, 224, 169, 104, 28, -66, -2048, 448, 448, 768, 1248,
        1280, 1312, 1856, 3200, 4512, 5728, 7008, 8960, 11456, 14080, 16928, 22272, 22272, 16928, 14080, 11456, 8960, 7008, 5728, 4512, 3200, 1856, 1312, 1280, 1248, 768, 448, 448, 0, 0, 0,
        0, 0, 512, 512, 512, 512, 512, 1024, 1536, 2048, 2560, 3072, 3072, 3072, 3072, 2560, 2048, 1536, 1024, 512, 512, 512, 512, 512, 0, 0, 0, 0, 0,
        // G.722, low band: what a code adds to the logarithm of the step
        -60, 3042, 1198, 538, 334, 172, 58, -30, 3042, 1198, 538, 334, 172, 58, -30, -60,
        // high band
        798, -214, 798, -214,
        // low band: the difference by the upper 4 bits, and by all 6
        0, -20456, -12896, -8968, -6288, -4240, -2584, -1200, 20456, 12896, 8968, 6288, 4240, 2584, 1200, 0,
        -136, -136, -136, -136, -24808, -21904, -19008, -16704, -14984, -13512, -12280, -11192, -10232, -9360, -8576, -7856, -7192, -6576, -6000, -5456, -4944, -4464, -4008, -3576, -3168,
        -2776, -2400, -2032, -1688, -1360, -1040, -728, 24808, 21904, 19008, 16704, 14984, 13512, 12280, 11192, 10232, 9360, 8576, 7856, 7192, 6576, 6000, 5456, 4944, 4464, 4008, 3576, 3168,
        2776, 2400, 2032, 1688, 1360, 1040, 728, 432, 136, -432, -136,
        // high band: the difference
        -7408, -1616, 7408, 1616,
        // both: 2048 times 2 to the power of k / 32
        2048, 2093, 2139, 2186, 2233, 2282, 2332, 2383, 2435, 2489, 2543, 2599, 2656, 2714, 2774, 2834, 2896, 2960, 3025, 3091, 3158, 3228, 3298, 3371, 3444, 3520, 3597, 3676, 3756, 3838,
        3922, 4008,
        // the filter that puts the bands together
        3, -11, 12, 32, -210, 951, 3876, -805, 362, -156, 53, -11,
        // GSM: 32768 * 8 / A, the smallest code and 2 B of the 8 logarithms of area ratios, and their bits
        13107, 13107, 13107, 13107, 19223, 17476, 31454, 29708,
        -32, -32, -16, -16, -8, -8, -4, -4,
        0, 0, 4096, -5120, 188, -3584, -682, -2288,
        6, 6, 5, 5, 4, 4, 3, 3,
        // the four gains of the long-term prediction, the eight mantissas of a block's largest value
        3277, 11469, 21299, 32767,
        18431, 20479, 22527, 24575, 26623, 28671, 30719, 32767,
        // Yamaha's and Creative's ADPCM: how the step follows a code, in 1/256
        230, 230, 230, 230, 307, 409, 512, 614,
        // Dialogic's 49 steps, a part of IMA's
        16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
        876, 963, 1060, 1166, 1282, 1411, 1552,
    ];

    // a state's integers; the first one is 1, so that no state is equal to a buffer of zeros
    private const int G726Ints = 25, G722Band = 22, G722Ints = 1 + 2 * G722Band + 24, GsmInts = 139, YamahaInts = 2, CreativeInts = 3;

    private delegate void Round(Index1D threads, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> ends, ArrayView<int> next, ArrayView<int> starts, ArrayView<int> redone,
        ArrayView<float> samples, TelephoneSegments shape);

    private readonly Accelerator _acc;
    private Round? _g726, _g722, _gsm, _creative;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, TelephoneSegments>? _yamahaSteps;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _sumStarts;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, TelephoneSegments>? _yamaha;

    public TelephoneDecoderGpu(Accelerator accelerator) => _acc = accelerator;

    /// <summary>About how many samples a thread decodes in a launch. A stream's memory is mostly shorter than this.</summary>
    internal int SegmentSamples { get; init; } = 8192;

    /// <summary>Launches that decoded, in the last call; the last one of each piece finds nothing to do.</summary>
    internal int Rounds { get; private set; }

    /// <summary>Builds the kernels of <paramref name="kind"/>.</summary>
    public Task EnsureAsync(TelephoneKind kind) => KernelLoadBatch.RunAsync(_acc, async () =>
    {
        async Task<Round> load(Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, TelephoneSegments> kernel)
        {
            var built = await _acc.LoadAutoGroupedStreamKernelAsync(kernel);
            return new Round(built);
        }
        if (kind == TelephoneKind.G722) _g722 ??= await load(G722Kernel);
        else if (kind is TelephoneKind.Gsm or TelephoneKind.GsmMicrosoft) _gsm ??= await load(GsmKernel);
        else if (kind == TelephoneKind.Creative) _creative ??= await load(CreativeKernel);
        else if (kind is TelephoneKind.G726 or TelephoneKind.G726LowFirst) _g726 ??= await load(G726Kernel);
        else if (kind == TelephoneKind.Dialogic)
        {
            _dialogicSteps ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, TelephoneSegments>(DialogicStepsKernel);
            _sumStarts ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(SumStartsKernel);
            _dialogicSums ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, TelephoneSegments>(DialogicSumsKernel);
            _dialogic ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, TelephoneSegments>(DialogicKernel);
        }
        else
        {
            _yamahaSteps ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                TelephoneSegments>(YamahaStepsKernel);
            _sumStarts ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(SumStartsKernel);
            _yamaha ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, TelephoneSegments>(YamahaKernel);
        }
    });

    /// <summary>The state of a decoder at rest.</summary>
    private static int[] AtRest(TelephoneKind kind)
    {
        int[] state = new int[Ints(kind)];
        state[0] = 1;
        if (kind == TelephoneKind.Yamaha) state[1] = 127;
        else if (kind == TelephoneKind.Creative) state[2] = 511;
        else if (kind == TelephoneKind.G722) (state[1 + 3], state[1 + G722Band + 3]) = (32, 8);   // the bands' steps
        else if (kind is TelephoneKind.Gsm or TelephoneKind.GsmMicrosoft) state[137] = 40;       // the last lag
        else if (kind is TelephoneKind.G726 or TelephoneKind.G726LowFirst)
        {
            (state[1], state[2]) = (34816, 544);
            state.AsSpan(17, 8).Fill(32);   // zeros as the filters store them
        }
        return state;
    }

    private static int Ints(TelephoneKind kind) => kind switch
    {
        TelephoneKind.Yamaha => YamahaInts,
        TelephoneKind.Creative => CreativeInts,
        TelephoneKind.Dialogic => 1,
        TelephoneKind.G722 => G722Ints,
        TelephoneKind.Gsm or TelephoneKind.GsmMicrosoft => GsmInts,
        _ => G726Ints,
    };

    /// <summary>The interleaved samples of <paramref name="data"/>, about <paramref name="chunk"/> to a piece.</summary>
    public async Task<List<float[]>> DecodeAsync(byte[] data, TelephoneLayout layout, int channels, int chunk = 1 << 22)
    {
        if (!layout.IsValid(channels)) throw new InvalidDataException($"{layout.Kind} with {layout.Bits} bits a sample and {channels} channels.");
        await EnsureAsync(layout.Kind);
        Rounds = 0;
        var parts = new List<float[]>();
        bool yamaha = layout.Kind == TelephoneKind.Yamaha, dialogic = layout.Kind == TelephoneKind.Dialogic, sums = yamaha || dialogic;
        var (unitBytes, unitSamples) = layout.Unit(channels);
        // no longer than the stream: a small file can claim 65535 channels
        int units = Math.Max(1, Math.Min(SegmentSamples / unitSamples, (data.Length + unitBytes - 1) / unitBytes)), bytes = units * unitBytes, each = units * unitSamples, size = Ints(layout.Kind);
        long total = layout.SamplesIn(data.Length, channels);
        if (total == 0) return parts;
        int segments = (int)((total + each - 1) / each), most = (int)Math.Clamp(chunk / ((long)each * channels), 1, segments);
        long slots = (long)(most + 1) * channels;
        using var raw = _acc.Allocate1D<byte>((long)most * bytes);
        using var samples = _acc.Allocate1D<float>((long)most * each * channels);
        using var table = _acc.Allocate1D<int>(Table.Length);
        using var endsA = _acc.Allocate1D<int>(slots * size);
        using var endsB = _acc.Allocate1D<int>(slots * size);
        using var starts = _acc.Allocate1D<int>(slots * size);
        using var redone = _acc.Allocate1D<int>(slots);
        using var effects = _acc.Allocate1D<int>(sums ? 4 * slots : 1);
        using var firsts = _acc.Allocate1D<int>(sums ? slots : 1);
        using var carried = _acc.Allocate1D<int>(channels);        // Yamaha's and Dialogic's: each channel's last sample
        using var carriedSteps = _acc.Allocate1D<int>(channels);   // Dialogic's: and the number of its last step
        table.View.CopyFromCPU(Table);
        carried.View.MemSetToZero();
        carriedSteps.View.MemSetToZero();
        int[] rest = AtRest(layout.Kind), before = [.. Enumerable.Repeat(rest, channels).SelectMany(s => s)];
        for (int first = 0; first < segments; first += most)
        {
            int count = Math.Min(most, segments - first), threads = count * channels;
            long at = (long)first * bytes;
            var shape = new TelephoneSegments
            {
                Count = count,
                Bytes = bytes,
                Samples = each,
                LastSamples = first + count == segments ? (int)(total - (long)(segments - 1) * each) : each,
                Bits = layout.Bits,
                LowFirst = layout.Kind is TelephoneKind.G726LowFirst or TelephoneKind.GsmMicrosoft ? 1 : 0,
                Channels = channels,
            };
            DeviceTransfer.Upload(raw.View, data.AsSpan((int)at, (int)Math.Min((long)count * bytes, data.Length - at)));
            if (dialogic)
            {
                _dialogicSteps!(threads, raw.View, effects.View, shape);
                _sumStarts!(channels, effects.View, starts.View, carriedSteps.View, channels, count);
                _dialogicSums!(threads, raw.View, table.View, starts.View, effects.View, shape);
                _sumStarts!(channels, effects.View, firsts.View, carried.View, channels, count);
                _dialogic!(threads, raw.View, table.View, starts.View, firsts.View, samples.View, shape);
                parts.Add(await samples.View.SubView(0, ((long)(count - 1) * each + shape.LastSamples) * channels).CopyToHostAsync());
                continue;
            }
            int[] guesses = [.. before, .. Enumerable.Repeat(rest, threads).SelectMany(s => s)];
            var (ends, next) = (endsA.View, endsB.View);
            ends.SubView(0, guesses.Length).CopyFromCPU(guesses);
            next.SubView(0, guesses.Length).CopyFromCPU(guesses);
            starts.View.MemSetToZero();   // decoded from nothing yet
            while (true)
            {
                if (yamaha) _yamahaSteps!(threads, raw.View, table.View, ends, next, starts.View, redone.View, effects.View, shape);
                else (layout.Kind switch { TelephoneKind.G722 => _g722, TelephoneKind.Gsm or TelephoneKind.GsmMicrosoft => _gsm, TelephoneKind.Creative => _creative, _ => _g726 })!(
                    threads, raw.View, table.View, ends, next, starts.View, redone.View, samples.View, shape);
                (ends, next) = (next, ends);
                int[] again = await redone.View.SubView(0, threads).CopyToHostAsync();
                if (again.AsSpan().IndexOf(1) < 0) break;
                Rounds++;
            }
            if (yamaha)
            {
                _sumStarts!(channels, effects.View, firsts.View, carried.View, channels, count);
                _yamaha!(threads, raw.View, table.View, starts.View, firsts.View, samples.View, shape);
            }
            if (first + count < segments) before = await ends.SubView((long)threads * size, channels * size).CopyToHostAsync();
            parts.Add(await samples.View.SubView(0, ((long)(count - 1) * each + shape.LastSamples) * channels).CopyToHostAsync());
        }
        return parts;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Limited(int value) => IntrinsicMath.Clamp(value, -32768, 32767);

    /// <summary>
    /// Whether slot <paramref name="slot"/> is to be decoded: its start is not the one that it was decoded from. Keeps the start; if there is nothing to do, the end stays as well.
    /// <paramref name="ends"/>: by slot the state that its segment begins with, which is how the segment <paramref name="step"/> slots before it ended.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Begins(int slot, int step, int size, ArrayView<int> ends, ArrayView<int> next, ArrayView<int> starts, ArrayView<int> redone)
    {
        int differ = 0;
        for (int k = 0; k < size; k++)
        {
            int now = ends[slot * size + k];
            if (now != starts[slot * size + k]) differ = 1;
            starts[slot * size + k] = now;
        }
        redone[slot] = differ;
        if (differ == 0)
            for (int k = 0; k < size; k++) next[(slot + step) * size + k] = ends[(slot + step) * size + k];
        return differ != 0;
    }

    /// <summary><paramref name="bits"/> bits (up to 8) at bit <paramref name="bit"/> behind byte <paramref name="at"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Field(ArrayView<byte> data, int at, int bit, int bits, int lowFirst)
    {
        int from = at + (bit >> 3), skip = bit & 7, one = data[from], two = 0;
        if (skip + bits > 8) two = data[from + 1];
        int value = lowFirst != 0 ? (two << 8 | one) >> skip : (one << 8 | two) >> (16 - skip - bits);
        return value & (1 << bits) - 1;
    }

    // ---- G.726 ----

    /// <summary>A value of 15 bits as the filters store it: 4 bits of exponent, 6 of mantissa, and 1024 less if it is negative.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Floating(int size, bool negative)
    {
        int exponent = size == 0 ? 0 : 32 - BitOperations.LeadingZeroCount((uint)size);
        return (size == 0 ? 32 : (exponent << 6) + (size << 6 >> exponent)) - (negative ? 1024 : 0);
    }

    /// <summary>A coefficient times a stored value: the product of two mantissas of 6 bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Product(int coefficient, int stored)
    {
        int size = coefficient > 0 ? coefficient : -coefficient & 0x1FFF;
        int exponent = (size == 0 ? 0 : 32 - BitOperations.LeadingZeroCount((uint)size)) - 6;
        int mantissa = size == 0 ? 32 : (exponent >= 0 ? size >> exponent : size << -exponent);
        int shift = exponent + (stored >> 6 & 15) - 13, product = mantissa * (stored & 63) + 48 >> 4;
        int value = shift >= 0 ? product << shift & 0x7FFF : product >> -shift;
        return (coefficient ^ stored) < 0 ? -value : value;
    }

    /// <summary>
    /// G.726. The next sample is foretold from the last 6 differences and the last 2 samples (coefficients 0 to 5, and 6 and 7); a code says how far off that is, by the logarithm, relative to a
    /// step that follows the sound quickly for speech and slowly for the tones of modems. The coefficients follow the signs alone.
    /// </summary>
    private static void G726Kernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> ends, ArrayView<int> next, ArrayView<int> starts, ArrayView<int> redone,
        ArrayView<float> samples, TelephoneSegments shape)
    {
        var c = LocalMemory.Allocate<int>(8);
        var f = LocalMemory.Allocate<int>(8);
        int slot = i, from = slot * G726Ints;
        if (Begins(slot, 1, G726Ints, ends, next, starts, redone))
        {
            int at = slot * shape.Bytes, to = slot * shape.Samples, count = slot == shape.Count - 1 ? shape.LastSamples : shape.Samples;
            int slow = ends[from + 1], fast = ends[from + 2], shortly = ends[from + 3], longer = ends[from + 4], speed = ends[from + 5], tone = ends[from + 6];
            int sign1 = ends[from + 7], sign2 = ends[from + 8];
            for (int k = 0; k < 8; k++)
            {
                c[k] = ends[from + 9 + k];
                f[k] = ends[from + 17 + k];
            }
            int bits = shape.Bits, codes = 1 << bits, rows = 3 * (codes - 4), leak = bits == 5 ? 9 : 8;
            for (int n = 0; n < count; n++)
            {
                int code = Field(data, at, n * bits, bits, shape.LowFirst), sum = 0, zeros = 0;
                for (int k = 0; k < 8; k++)
                {
                    sum += Product(c[k] >> 2, f[k]);
                    if (k == 5) zeros = sum;
                }
                zeros = (short)zeros >> 1;
                int foretold = (short)sum >> 1;

                // the step: between the slow one and the fast one
                int step = slow >> 6, apart = fast - step, weight = speed >> 2;
                step = speed >= 256 ? fast : step + (apart > 0 ? apart * weight >> 6 : apart * weight + 63 >> 6);

                int log = table[rows + code] + (step >> 2), size = log < 0 ? 0 : 128 + (log & 127) << 7 >> 14 - (log >> 7 & 15);
                bool negative = code >= codes >> 1;
                int sample = (short)(negative ? foretold - size : foretold + size), rest = (short)(sample + zeros - foretold);
                samples[to + n] = Limited(sample * 4) * (1f / 32768f);

                // a leap behind a tone: everything begins again
                int whole = slow >> 15, limit = whole > 9 ? 31 << 10 : 32 + (slow >> 10 & 31) << whole;
                bool leap = tone != 0 && size > limit + (limit >> 1) >> 1;
                fast = IntrinsicMath.Clamp(step + (table[rows + codes + code] - step >> 5), 544, 5120);
                slow += fast + (-slow >> 6);

                int sign = rest < 0 ? 1 : 0, a1 = c[6], a2 = c[7];
                bool turned = sign != sign1;
                a2 -= a2 >> 7;
                if (rest != 0)
                {
                    int lean = turned ? a1 : -a1;
                    lean = lean < -8191 ? -256 : (lean > 8191 ? 255 : lean >> 5);
                    a2 = IntrinsicMath.Clamp(a2 + lean + (sign != sign2 ? -128 : 128), -12288, 12288);
                }
                a1 -= a1 >> 8;
                if (rest != 0) a1 += turned ? -192 : 192;
                a1 = IntrinsicMath.Clamp(a1, a2 - 15360, 15360 - a2);
                if (leap)
                {
                    a1 = 0;
                    a2 = 0;
                }
                c[6] = a1;
                c[7] = a2;
                for (int k = 5; k >= 0; k--)
                {
                    int b = c[k] - (c[k] >> leak);
                    if (size != 0) b += negative == f[k] < 0 ? 128 : -128;
                    c[k] = leap ? 0 : (short)b;
                    f[k] = k > 0 ? f[IntrinsicMath.Max(k - 1, 0)] : Floating(size, negative);
                }
                f[7] = f[6];
                f[6] = sample > -32768 ? Floating(IntrinsicMath.Abs(sample), sample < 0) : -992;
                sign2 = sign1;
                sign1 = sign;
                tone = !leap && a2 < -11776 ? 1 : 0;

                int pace = table[rows + 2 * codes + code];
                shortly += pace - shortly >> 5;
                longer += (pace << 2) - longer >> 7;
                bool changing = step < 1536 | tone != 0 | IntrinsicMath.Abs((shortly << 2) - longer) >= longer >> 3;
                speed = leap ? 256 : speed + ((changing ? 512 : 0) - speed >> 4);
            }
            int end = from + G726Ints;
            next[end] = 1;
            next[end + 1] = slow;
            next[end + 2] = fast;
            next[end + 3] = shortly;
            next[end + 4] = longer;
            next[end + 5] = speed;
            next[end + 6] = tone;
            next[end + 7] = sign1;
            next[end + 8] = sign2;
            for (int k = 0; k < 8; k++)
            {
                next[end + 9 + k] = c[k];
                next[end + 17 + k] = f[k];
            }
        }
    }

    // ---- G.722 ----

    // a band's integers: what is foretold, the part of it from the differences, the step's logarithm and the step, the last 2 samples, the 2 coefficients for them, the last 2 sums of
    // difference and foretold part, the last 6 differences and the 6 coefficients for them
    private const int Foretold = 0, Zeros = 1, StepLog = 2, Step = 3, Last = 4, Poles = 6, Partly = 8, Differences = 10, ForDifferences = 16;

    /// <summary>
    /// G.722. A byte has 6 bits for the sound below 4 kHz and 2 for that above, each foretold as in G.726 but with plain integers; the two bands' samples are put together by a filter of 24 taps.
    /// </summary>
    private static void G722Kernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> ends, ArrayView<int> next, ArrayView<int> starts, ArrayView<int> redone,
        ArrayView<float> samples, TelephoneSegments shape)
    {
        var v = LocalMemory.Allocate<int>(2 * G722Band);
        var x = LocalMemory.Allocate<int>(32);   // a ring
        int slot = i, from = slot * G722Ints + 1;
        if (Begins(slot, 1, G722Ints, ends, next, starts, redone))
        {
            int at = slot * shape.Bytes, to = slot * shape.Samples, bytes = (slot == shape.Count - 1 ? shape.LastSamples : shape.Samples) >> 1, head = 0;
            for (int k = 0; k < 2 * G722Band; k++) v[k] = ends[from + k];
            for (int k = 0; k < 24; k++) x[k] = ends[from + 2 * G722Band + k];
            for (int n = 0; n < bytes; n++)
            {
                int code = data[at + n], low = 0, high = 0;
                for (int band = 0; band < 2; band++)
                {
                    int o = band * G722Band, coarse = band == 0 ? code >> 2 & 15 : code >> 6, step = v[o + Step];
                    int d = step * table[(band == 0 ? LowStep : HighStep) + coarse] >> 15;
                    // what is heard; the low band's has all 6 bits, the predictor goes by 4 of them
                    int heard = IntrinsicMath.Clamp(v[o + Foretold] + (band == 0 ? step * table[LowFull + (code & 63)] >> 15 : d), -16384, 16383);
                    if (band == 0) low = heard;
                    else high = heard;
                    int log = IntrinsicMath.Clamp((v[o + StepLog] * 127 >> 7) + table[(band == 0 ? LowLog : HighLog) + coarse], 0, band == 0 ? 18432 : 22528);
                    int shift = (band == 0 ? 8 : 10) - (log >> 11), scale = table[Scale + (log >> 6 & 31)];
                    v[o + StepLog] = log;
                    v[o + Step] = (shift < 0 ? scale << -shift : scale >> shift) << 2;

                    int sample = Limited(v[o + Foretold] + d), partly = Limited(v[o + Zeros] + d), sign = partly >> 15;
                    bool same1 = sign == v[o + Partly] >> 15, same2 = sign == v[o + Partly + 1] >> 15;
                    int lean = Limited(v[o + Poles] * 4);
                    if (same1) lean = IntrinsicMath.Min(-lean, 32767);
                    int a2 = IntrinsicMath.Clamp((same2 ? 128 : -128) + (lean >> 7) + (v[o + Poles + 1] * 32512 >> 15), -12288, 12288);
                    int a1 = IntrinsicMath.Clamp((same1 ? 192 : -192) + (v[o + Poles] * 32640 >> 15), a2 - 15360, 15360 - a2);
                    v[o + Poles] = a1;
                    v[o + Poles + 1] = a2;
                    int zeros = 0, side = d >> 15;
                    for (int k = 5; k >= 0; k--)
                    {
                        int old = v[o + Differences + k], b = v[o + ForDifferences + k] * 32640 >> 15;
                        if (d != 0) b += old >> 15 == side ? 128 : -128;
                        b = Limited(b);
                        int now = k > 0 ? v[o + Differences + IntrinsicMath.Max(k - 1, 0)] : d;
                        v[o + ForDifferences + k] = b;
                        v[o + Differences + k] = now;
                        zeros += b * Limited(2 * now) >> 15;
                    }
                    zeros = Limited(zeros);
                    int poles = Limited((a1 * Limited(2 * sample) >> 15) + (a2 * Limited(2 * v[o + Last]) >> 15));
                    v[o + Last + 1] = v[o + Last];
                    v[o + Last] = sample;
                    v[o + Partly + 1] = v[o + Partly];
                    v[o + Partly] = partly;
                    v[o + Zeros] = zeros;
                    v[o + Foretold] = Limited(poles + zeros);
                }
                head += 2;
                x[head + 22 & 31] = low + high;
                x[head + 23 & 31] = low - high;
                int even = 0, odd = 0;
                for (int k = 0; k < 12; k++)
                {
                    even += x[head + 2 * k & 31] * table[Mirror + k];
                    odd += x[head + 2 * k + 1 & 31] * table[Mirror + 11 - k];
                }
                samples[to + 2 * n] = Limited(odd >> 11) * (1f / 32768f);
                samples[to + 2 * n + 1] = Limited(even >> 11) * (1f / 32768f);
            }
            int end = from + G722Ints;
            next[end - 1] = 1;
            for (int k = 0; k < 2 * G722Band; k++) next[end + k] = v[k];
            for (int k = 0; k < 24; k++) next[end + 2 * G722Band + k] = x[head + k & 31];
        }
    }

    // ---- GSM 06.10 ----

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Rounded(int a, int b) => a * b + 16384 >> 15;

    /// <summary>
    /// GSM 06.10. A frame of 160 samples has the logarithms of 8 area ratios, from which a lattice filter comes, and 4 blocks of 40: each repeats what was <c>lag</c> samples before, by one of 4
    /// gains, and adds 13 pulses, 3 samples apart. State: 120 samples before the filter, 8 of the filter's, the last frame's 8 ratios, the last lag and the last sample.
    /// </summary>
    private static void GsmKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> ends, ArrayView<int> next, ArrayView<int> starts, ArrayView<int> redone,
        ArrayView<float> samples, TelephoneSegments shape)
    {
        var d = LocalMemory.Allocate<int>(280);
        var v = LocalMemory.Allocate<int>(9);
        var old = LocalMemory.Allocate<int>(8);
        var ratios = LocalMemory.Allocate<int>(8);
        var r = LocalMemory.Allocate<int>(8);
        int slot = i, from = slot * GsmInts;
        if (Begins(slot, 1, GsmInts, ends, next, starts, redone))
        {
            int to = slot * shape.Samples, frames = (slot == shape.Count - 1 ? shape.LastSamples : shape.Samples) / 160, low = shape.LowFirst;
            for (int k = 0; k < 120; k++) d[k] = ends[from + 1 + k];
            for (int k = 0; k < 8; k++)
            {
                v[k] = ends[from + 121 + k];
                old[k] = ends[from + 129 + k];
            }
            int lag = ends[from + 137], last = ends[from + 138];
            for (int frame = 0; frame < frames; frame++)
            {
                // Microsoft's: two frames of 260 bits in 65 bytes; else 33 bytes with 4 bits in front
                int at = slot * shape.Bytes + (low != 0 ? (frame >> 1) * 65 : frame * 33), bit = low != 0 ? (frame & 1) * 260 : 4;
                for (int k = 0; k < 8; k++)
                {
                    int width = table[AreaBits + k], code = Field(data, at, bit, width, low);
                    bit += width;
                    ratios[k] = Limited(2 * Rounded(table[Areas + k], Limited((code + table[AreaLeast + k] << 10) - table[AreaOffset + k])));
                }
                for (int block = 0; block < 4; block++)
                {
                    int newLag = Field(data, at, bit, 7, low), gain = table[Gains + Field(data, at, bit + 7, 2, low)], grid = Field(data, at, bit + 9, 2, low);
                    int largest = Field(data, at, bit + 11, 6, low);
                    bit += 17;
                    int exponent = largest > 15 ? (largest >> 3) - 1 : 0, mantissa = largest - (exponent << 3);
                    if (mantissa == 0)
                    {
                        exponent = -4;
                        mantissa = 15;
                    }
                    for (int k = 0; k < 3; k++)
                        if (mantissa <= 7)
                        {
                            mantissa = mantissa << 1 | 1;
                            exponent--;
                        }
                    int factor = table[Mantissas + mantissa - 8], shift = 6 - exponent, half = shift > 0 ? 1 << IntrinsicMath.Max(shift - 1, 0) : 0;
                    if (newLag >= 40 & newLag <= 120) lag = newLag;
                    int start = 120 + 40 * block, pulse = 0;
                    for (int k = 0; k < 40; k++)
                    {
                        int add = 0;
                        if (k == grid + 3 * pulse & pulse < 13)
                        {
                            add = Limited(Rounded(factor, 2 * Field(data, at, bit, 3, low) - 7 << 12) + half) >> shift;
                            bit += 3;
                            pulse++;
                        }
                        d[start + k] = Limited(add + Rounded(gain, d[start + k - lag]));
                    }
                }
                for (int k = 0; k < 160; k++)
                {
                    // the filter goes over from the last frame's in three steps
                    if (k == 0 | k == 13 | k == 27 | k == 40)
                        for (int n = 0; n < 8; n++)
                        {
                            int p = old[n], q = ratios[n], mixed = q;
                            if (k == 0) mixed = Limited(Limited((p >> 2) + (q >> 2)) + (p >> 1));
                            else if (k == 13) mixed = Limited((p >> 1) + (q >> 1));
                            else if (k == 27) mixed = Limited(Limited((p >> 2) + (q >> 2)) + (q >> 1));
                            int size = IntrinsicMath.Min(IntrinsicMath.Abs(mixed), 32767);
                            size = size < 11059 ? size << 1 : (size < 20070 ? size + 11059 : IntrinsicMath.Min((size >> 2) + 26112, 32767));
                            r[n] = mixed < 0 ? -size : size;
                        }
                    int s = d[120 + k];
                    for (int n = 7; n >= 0; n--)
                    {
                        int before = v[n];
                        s = Limited(s - Rounded(r[n], before));
                        v[n + 1] = Limited(before + Rounded(r[n], s));
                    }
                    v[0] = s;
                    last = Limited(s + Rounded(last, 28180));
                    samples[to + frame * 160 + k] = (Limited(2 * last) & ~7) * (1f / 32768f);
                }
                for (int k = 0; k < 120; k++) d[k] = d[160 + k];
                for (int k = 0; k < 8; k++) old[k] = ratios[k];
            }
            int end = from + GsmInts;
            next[end] = 1;
            for (int k = 0; k < 120; k++) next[end + 1 + k] = d[k];
            for (int k = 0; k < 8; k++)
            {
                next[end + 121 + k] = v[k];
                next[end + 129 + k] = old[k];
            }
            next[end + 137] = lag;
            next[end + 138] = last;
        }
    }

    // ---- Yamaha's ADPCM ----

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int YamahaCode(ArrayView<byte> data, int at, int k) => data[at + (k >> 1)] >> ((k & 1) << 2) & 15;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Difference(int code, int step)
    {
        int d = (2 * (code & 7) + 1) * step >> 3;
        return code >= 8 ? -d : d;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int YamahaStep(ArrayView<int> table, int code, int step) => IntrinsicMath.Clamp(step * table[Yamaha + (code & 7)] >> 8, 127, 24576);

    /// <summary>The steps of a segment of one channel: its last one, and what the segment makes of the sample before it.</summary>
    private static void YamahaStepsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> ends, ArrayView<int> next, ArrayView<int> starts, ArrayView<int> redone,
        ArrayView<int> effects, TelephoneSegments shape)
    {
        int slot = i, channels = shape.Channels, segment = slot / channels, c = slot - segment * channels;
        if (Begins(slot, channels, YamahaInts, ends, next, starts, redone))
        {
            int step = ends[2 * slot + 1], sum = 0, low = -32768, high = 32767, count = segment == shape.Count - 1 ? shape.LastSamples : shape.Samples;
            for (int n = 0; n < count; n++)
            {
                int code = YamahaCode(data, segment * shape.Bytes, n * channels + c), d = Difference(code, step);
                sum += d;
                low = Limited(low + d);
                high = Limited(high + d);
                step = YamahaStep(table, code, step);
            }
            effects[4 * slot] = sum;
            effects[4 * slot + 1] = low;
            effects[4 * slot + 2] = high;
            next[2 * (slot + channels)] = 1;
            next[2 * (slot + channels) + 1] = step;
        }
    }

    /// <summary>One thread a channel: the sample from which each of its segments goes on.</summary>
    private static void SumStartsKernel(Index1D i, ArrayView<int> effects, ArrayView<int> firsts, ArrayView<int> carried, int channels, int count)
    {
        int c = i, sample = carried[c];
        for (int k = 0; k < count; k++)
        {
            int slot = k * channels + c;
            firsts[slot] = sample;
            sample = IntrinsicMath.Min(IntrinsicMath.Max(sample + effects[4 * slot], effects[4 * slot + 1]), effects[4 * slot + 2]);
        }
        carried[c] = sample;
    }

    /// <summary>The samples of a segment of one channel.</summary>
    private static void YamahaKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> starts, ArrayView<int> firsts, ArrayView<float> samples, TelephoneSegments shape)
    {
        int slot = i, channels = shape.Channels, segment = slot / channels, c = slot - segment * channels, sample = firsts[slot], step = starts[2 * slot + 1];
        int to = segment * shape.Samples * channels + c, count = segment == shape.Count - 1 ? shape.LastSamples : shape.Samples;
        for (int n = 0; n < count; n++)
        {
            int code = YamahaCode(data, segment * shape.Bytes, n * channels + c);
            sample = Limited(sample + Difference(code, step));
            step = YamahaStep(table, code, step);
            samples[to + n * channels] = sample * (1f / 32768f);
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Writes ADPCM as sound files have it: Microsoft's and IMA's in the blocks of WAV, IMA's in Apple's packets. The formats: see AdpcmDecoderGpu.
//
// A code decides how the ones after it can sound, so the nearest code for each sample is not the best one for all. The search follows several ways through the codes at once (each a decoder's state and
// its error so far), tries the three codes around the nearest for each, and keeps the best. After every 64 samples the best way is written and the others end: that costs less than 0.15 dB, needs no
// memory that grows with a block, and one launch can stop there for the next to go on.
//
// Every block of a channel is a thread's. Apple's packets go on from each other without an end, so a thread takes 64 of them. Its first packet starts from a multiple of 128, which is all that a header
// can say, and decoders take the header's word for it unless the sample before it is less than 128 away and the step is the same: so the thread before it ends on another step or further away. All starts
// are known before the search begins.
//
// Integers only, so every accelerator writes the same bytes. They are what scripts/audio/make_adpcm_encoder_fixtures.py writes, whose files ffmpeg 8.1 decodes to the samples that the search foresaw.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Adpcm;

/// <summary>What the encoder's kernels know of the sound in the buffer.</summary>
public struct AdpcmSound
{
    /// <summary>0 Microsoft's, 1 IMA's, 2 IMA's in Apple's packets (<see cref="AdpcmKind"/>).</summary>
    public int Kind;
    /// <summary>Channels.</summary>
    public int Channels;
    /// <summary>Bits a code.</summary>
    public int Bits;
    /// <summary>Bytes of a block with all its channels.</summary>
    public int BlockBytes;
    /// <summary>Samples of each channel in a block.</summary>
    public int Each;
    /// <summary>Blocks that hang together, a thread's.</summary>
    public int Joined;
    /// <summary>Blocks in the buffer.</summary>
    public int Blocks;
    /// <summary>Groups of joined blocks whose starts are known: those in the buffer, and the one after them if there is one.</summary>
    public int Starts;
    /// <summary>Ways that the search follows.</summary>
    public int Ways;
}

/// <summary>Encodes ADPCM.</summary>
internal sealed class AdpcmEncoderGpu
{
    /// <summary>Blocks of Apple's (packets of 64 samples) that a thread does.</summary>
    public const int ApplePackets = 64;

    /// <summary>The most ways the search follows.</summary>
    public const int MostWays = 16;

    // the table is the decoder's: 89 steps, 9 factors, pairs of coefficients
    private const int Factors = 89, Pairs = Factors + 9, PairCount = 7;

    /// <summary>The coefficients every Microsoft file has, in 1/256.</summary>
    public static readonly int[] Coefficients = [256, 0, 512, -256, 0, 0, 192, 64, 240, 0, 460, -208, 392, -232];

    // a start: the pair's number, the step (or its number), the sample before the first code, the one before that; then the search's state: the two samples, the step
    private const int StartInts = 8, StartPair = 0, StartStep = 1, StartBefore = 2, StartSecond = 3, NowBefore = 4, NowSecond = 5, NowStep = 6;

    // the codes of 64 samples: Apple's header, then 8 codes a word, the first one lowest
    private const int Window = 64, WindowInts = 9;

    // the errors are the samples' squares added up, less the best way's: a way further behind than this is as good as lost
    private const int FarBehind = 0x3FFFFFFF;

    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<float>, ArrayView<int>, int, int>? _targets;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, AdpcmSound>? _starts;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AdpcmSound, int, int>? _search;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, AdpcmSound, int>? _bytes;

    public AdpcmEncoderGpu(Accelerator accelerator) => _acc = accelerator;

    /// <summary>Builds the kernels.</summary>
    public Task EnsureAsync() => KernelLoadBatch.TogetherAsync(_acc,
        async () => _targets ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<int>, int, int>(TargetsKernel),
        async () => _starts ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, AdpcmSound>(StartsKernel),
        async () => _search ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AdpcmSound, int, int>(SearchKernel),
        async () => _bytes ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, AdpcmSound, int>(BytesKernel));

    /// <summary>Blocks of <paramref name="layout"/> that <paramref name="frames"/> samples of each channel need.</summary>
    public static long Blocks(AdpcmLayout layout, int channels, long frames)
    {
        int each = layout.SamplesIn(layout.BlockBytes, channels);
        return (frames + each - 1) / each;
    }

    /// <summary>
    /// Writes the blocks of a sound into <paramref name="file"/> from <paramref name="to"/> on. <paramref name="upload"/> brings interleaved samples to the accelerator (where, the first one, how many); without
    /// it they are in <paramref name="onDevice"/>. A round does about <paramref name="samples"/> of them, all channels'. The last block goes on with the last sample.
    /// </summary>
    public async Task EncodeAsync(int frames, int channels, AdpcmLayout layout, int ways, int samples, Action<ArrayView1D<float, Stride1D.Dense>, int, int>? upload, ArrayView<float> onDevice, byte[] file, int to)
    {
        await EnsureAsync();
        bool apple = layout.Kind == AdpcmKind.ImaApple;
        var s = new AdpcmSound
        {
            Kind = (int)layout.Kind,
            Channels = channels,
            Bits = layout.Bits,
            BlockBytes = layout.BlockBytes,
            Each = layout.SamplesIn(layout.BlockBytes, channels),
            Joined = apple ? ApplePackets : 1,
            Ways = ways,
        };
        int blocks = (int)Blocks(layout, channels, frames), joined = (blocks + s.Joined - 1) / s.Joined;
        int most = (int)Math.Clamp(samples / ((long)s.Each * s.Joined * channels), 1, joined);     // groups of joined blocks a round
        int round = most * s.Joined * s.Each, ahead = apple && most < joined ? Window : 0;       // samples of each channel, and what the next round's start needs
        int windows = (Coded(s) + Window - 1) / Window, together = Math.Max(1, 256 / ways);      // of 64 samples: a thread's, and those of a launch
        using var part = _acc.Allocate1D<float>(upload != null ? (long)Math.Min(round + ahead, frames) * channels : 1);
        using var targets = _acc.Allocate1D<int>((long)(round + ahead) * channels);
        using var table = _acc.Allocate1D<int>(Pairs + Coefficients.Length);
        using var starts = _acc.Allocate1D<int>((long)(most + 1) * channels * StartInts);
        using var codes = _acc.Allocate1D<int>((long)most * channels * windows * WindowInts);
        using var bytes = _acc.Allocate1D<byte>((long)most * s.Joined * s.BlockBytes + 3 & ~3L);
        int[] numbers = [.. AdpcmDecoderGpu.Table, .. Coefficients];
        table.View.CopyFromCPU(numbers);
        var pacer = new LaunchPacer(_acc);
        for (int first = 0; first < joined; first += most)
        {
            int groups = Math.Min(most, joined - first), at = first * s.Joined * s.Each;
            bool more = apple && first + groups < joined;
            s.Blocks = Math.Min(groups * s.Joined, blocks - first * s.Joined);
            s.Starts = groups + (more ? 1 : 0);
            int wanted = s.Blocks * s.Each + (more ? Window : 0), have = Math.Min(wanted, frames - at);
            upload?.Invoke(part.View.SubView(0, have * channels), at * channels, have * channels);
            _targets!(wanted * channels, upload != null ? part.View.SubView(0, have * channels) : onDevice.SubView((long)at * channels, have * channels), targets.View, have, channels);
            _starts!(s.Starts * channels, targets.View, table.View, starts.View, s);
            await pacer.LaunchedAsync(nameof(_starts));
            for (int window = 0; window < windows; window += together)
            {
                _search!(groups * channels, targets.View, table.View, starts.View, codes.View, s, window, Math.Min(window + together, windows));
                await pacer.LaunchedAsync(nameof(_search));
            }
            int size = s.Blocks * s.BlockBytes;
            _bytes!((size + 3) / 4, starts.View, codes.View, bytes.View, s, size);
            (await DeviceTransfer.DownloadAsync(bytes.View, size)).CopyTo(file, to + (long)first * s.Joined * s.BlockBytes);
        }
    }

    /// <summary>The codes of a channel in a group of joined blocks: Microsoft's blocks have two samples in front of them, IMA's one.</summary>
    private static int Coded(AdpcmSound s) => s.Joined * s.Each - (s.Kind == 0 ? 2 : (s.Kind == 1 ? 1 : 0));

    private static int Limited(int value) => IntrinsicMath.Clamp(value, -32768, 32767);

    /// <summary>One thread a sample: its nearest 16 bits. Behind the end the last ones go on.</summary>
    private static void TargetsKernel(Index1D i, ArrayView<float> samples, ArrayView<int> targets, int frames, int channels)
    {
        int frame = i / channels, c = i - frame * channels;
        targets[i] = SoundFileEncoderGpu.Integer(samples[IntrinsicMath.Min(frame, frames - 1) * channels + c], 16, 0f);
    }

    /// <summary>The sample that Microsoft's blocks foretell from the two before it, in 1/256, rounded towards zero; IMA's is the one before.</summary>
    private static int Foretold(int kind, int before, int second, int a, int b) => kind == 0 ? (before * a + second * b) / 256 : before;

    /// <summary>
    /// The code nearest to <paramref name="off"/>, the sample less the foretold one; with <paramref name="beside"/> = -1 or 1 the one next to it on that side. It can be the same: at the largest codes.
    /// </summary>
    private static int Near(int kind, int bits, ArrayView<int> table, int off, int step, int beside)
    {
        int size = off < 0 ? -off : off, code;
        if (kind == 0)
        {
            int q = (size + (step >> 1)) / step;
            code = IntrinsicMath.Clamp((off < 0 ? -q : q) + beside, -8, 7) & 15;
        }
        else
        {
            // sign and size; below the smallest one there is the smallest of the other sign
            int most = (1 << (bits - 1)) - 1, m = IntrinsicMath.Min(most, size * (most + 1 >> 1) / table[step]) + beside;
            bool less = (off < 0) != (m < 0);
            code = IntrinsicMath.Clamp(m, 0, most) | (less ? most + 1 : 0);
        }
        return code;
    }

    /// <summary>What a decoder makes of a code: the sample, and the step (IMA's: its number) for the next one.</summary>
    private static void Decode(int kind, int bits, ArrayView<int> table, int code, int foretold, int step, out int sample, out int next)
    {
        if (kind == 0)
        {
            int c = code >= 8 ? code - 16 : code;
            sample = Limited(foretold + c * step);
            next = IntrinsicMath.Clamp(table[Factors + (c < 0 ? -c : c)] * step >> 8, 16, int.MaxValue / 768);
        }
        else
        {
            sample = Limited(foretold + AdpcmDecoderGpu.Difference(code, table[step], bits));
            next = AdpcmDecoderGpu.NextStep(step, code, bits);
        }
    }

    /// <summary>
    /// One thread a channel of a group of joined blocks: how it starts. Tries every pair of coefficients with four steps (Microsoft's), or eight steps, with the nearest code for each sample, and takes
    /// the one with the least error over the block (IMA's: its first 256 samples; Apple's: the first packet).
    /// </summary>
    private static void StartsKernel(Index1D i, ArrayView<int> targets, ArrayView<int> table, ArrayView<int> starts, AdpcmSound s)
    {
        int group = i / s.Channels, c = i - group * s.Channels, stride = s.Channels, at = group * s.Joined * s.Each * stride + c;
        bool microsoft = s.Kind == 0;
        int from = microsoft ? 2 : (s.Kind == 1 ? 1 : 0), count = microsoft ? s.Each - 2 : (s.Kind == 1 ? IntrinsicMath.Min(s.Each - 1, 256) : Window);
        int t0 = targets[at], before = microsoft ? targets[at + stride] : t0, second = microsoft ? t0 : 0;
        int number = 0;     // IMA's: of the step nearest above the mean change of the first samples
        if (s.Kind == 2) before = IntrinsicMath.Clamp(t0 + 64 >> 7 << 7, -32768, 32640);
        if (!microsoft)
        {
            int mean = 0;
            for (int k = 0; k < 8; k++) mean += IntrinsicMath.Abs(targets[at + (k + 1) * stride] - targets[at + k * stride]);
            mean >>= 3;
            for (int k = 0; k < 88; k++) number += table[k] < mean ? 1 : 0;
        }
        uint bestLow = uint.MaxValue, bestHigh = uint.MaxValue;
        int bestPair = 0, bestStep = 0, off = 0;
        for (int run = 0; run < (microsoft ? 4 * PairCount : 8); run++)
        {
            int pair = microsoft ? run >> 2 : 0, a = table[Pairs + 2 * pair], b = table[Pairs + 2 * pair + 1], step;
            if (microsoft)
            {
                if ((run & 3) == 0)
                {
                    // how far the pair is off over the first samples
                    int look = IntrinsicMath.Min(count, 16);
                    off = 0;
                    for (int k = 0; k < look; k++)
                        off += IntrinsicMath.Abs(targets[at + (k + 2) * stride] - Foretold(0, targets[at + (k + 1) * stride], targets[at + k * stride], a, b));
                    off /= look;
                }
                step = IntrinsicMath.Clamp(2 * off >> (run & 3), 16, 32767);
            }
            else step = IntrinsicMath.Clamp(number + (run - 4) * 3, 0, 88);
            int now = before, last = second, d = step;
            uint low = 0, high = 0;     // the squares' sum
            for (int n = 0; n < count; n++)
            {
                int t = targets[at + (from + n) * stride], foretold = Foretold(s.Kind, now, last, a, b);
                Decode(s.Kind, s.Bits, table, Near(s.Kind, s.Bits, table, t - foretold, d, 0), foretold, d, out int sample, out int next);
                uint error = (uint)IntrinsicMath.Abs(t - sample), square = error * error;
                low += square;
                high += low < square ? 1u : 0u;
                last = microsoft ? now : 0;
                now = sample;
                d = next;
            }
            if ((high < bestHigh) | ((high == bestHigh) & (low < bestLow)))
            {
                bestHigh = high;
                bestLow = low;
                bestPair = pair;
                bestStep = step;
            }
        }
        int to = i * StartInts;
        starts[to + StartPair] = bestPair;
        starts[to + StartStep] = bestStep;
        starts[to + StartBefore] = before;
        starts[to + StartSecond] = second;
        starts[to + NowBefore] = before;
        starts[to + NowSecond] = second;
        starts[to + NowStep] = bestStep;
    }

    // the search's memory: for each way the last two samples, the step and the error, once more for the ways after a sample with the way they come from and their code; then those of 64 samples, 4 a word
    private const int Before = 0, Second = MostWays, Step = 2 * MostWays, Error = 3 * MostWays, NewBefore = 4 * MostWays, NewSecond = 5 * MostWays, NewStep = 6 * MostWays, NewError = 7 * MostWays,
        NewCode = 8 * MostWays, Trail = 9 * MostWays, SearchInts = Trail + Window * MostWays / 4;

    /// <summary>One thread a channel of a group of joined blocks: its codes in the windows of 64 samples from <paramref name="from"/> to <paramref name="end"/>, from the state that the launch before left.</summary>
    private static void SearchKernel(Index1D i, ArrayView<int> targets, ArrayView<int> table, ArrayView<int> starts, ArrayView<int> codes, AdpcmSound s, int from, int end)
    {
        var m = LocalMemory.Allocate<int>(SearchInts);
        int group = i / s.Channels, c = i - group * s.Channels, stride = s.Channels, start = i * StartInts;
        bool microsoft = s.Kind == 0, apple = s.Kind == 2;
        int skip = microsoft ? 2 : (apple ? 0 : 1), windows = (Coded(s) + Window - 1) / Window;
        int count = IntrinsicMath.Min(s.Joined, s.Blocks - group * s.Joined) * s.Each - skip;
        int at = (group * s.Joined * s.Each + skip) * stride + c, to = i * windows * WindowInts;
        int a = table[Pairs + 2 * starts[start + StartPair]], b = table[Pairs + 2 * starts[start + StartPair] + 1];
        // what the end must not look like: the start of Apple's next packet
        int following = apple & (group + 1 < s.Starts) ? start + s.Channels * StartInts : -1;
        int avoidStep = following >= 0 ? starts[IntrinsicMath.Max(following, 0) + StartStep] : -1, avoidSample = following >= 0 ? starts[IntrinsicMath.Max(following, 0) + StartBefore] : 0;
        m[Before] = starts[start + NowBefore];
        m[Second] = starts[start + NowSecond];
        m[Step] = starts[start + NowStep];
        m[Error] = 0;
        int ways = 1, stop = IntrinsicMath.Min(end * Window, count);
        for (int n = from * Window; n < stop; n++)
        {
            int w = n & Window - 1, window = to + (n >> 6) * WindowInts, t = targets[at + n * stride], found = 0;
            if (w == 0) codes[window] = m[Before] & 0xFF80 | m[Step];
            bool last = (avoidStep >= 0) & (n == count - 1);
            for (int way = 0; way < ways; way++)
            {
                int before = m[Before + way], step = m[Step + way], behind = m[Error + way], foretold = Foretold(s.Kind, before, m[Second + way], a, b);
                for (int k = 0; k < (last ? 16 : 3); k++)
                {
                    int code = last ? k : Near(s.Kind, s.Bits, table, t - foretold, step, 1 - k);   // the larger first: where samples are cut off at full scale, it leaves the larger step
                    Decode(s.Kind, s.Bits, table, code, foretold, step, out int sample, out int next);
                    int d = IntrinsicMath.Min(IntrinsicMath.Abs(t - sample), 32767), error = behind + d * d, second = microsoft ? before : 0;
                    // two ways that end alike are one
                    int same = -1;
                    for (int p = 0; p < found; p++)
                        if ((m[NewBefore + p] == sample) & (m[NewStep + p] == next) & (m[NewSecond + p] == second)) same = p;
                    int bound = same >= 0 ? m[NewError + IntrinsicMath.Max(same, 0)] : (found < s.Ways ? int.MaxValue : m[NewError + s.Ways - 1]);
                    bool taken = last & (next == avoidStep) & (IntrinsicMath.Abs(sample - avoidSample) < 128);
                    if (!taken & (error < bound))
                    {
                        int p = same >= 0 ? same : IntrinsicMath.Min(found, s.Ways - 1);
                        if ((same < 0) & (found < s.Ways)) found++;
                        int above = p > 0 ? m[NewError + IntrinsicMath.Max(p - 1, 0)] : -1;
                        while (above > error)
                        {
                            m[NewBefore + p] = m[NewBefore + p - 1];
                            m[NewSecond + p] = m[NewSecond + p - 1];
                            m[NewStep + p] = m[NewStep + p - 1];
                            m[NewError + p] = above;
                            m[NewCode + p] = m[NewCode + p - 1];
                            p--;
                            above = p > 0 ? m[NewError + IntrinsicMath.Max(p - 1, 0)] : -1;
                        }
                        m[NewBefore + p] = sample;
                        m[NewSecond + p] = second;
                        m[NewStep + p] = next;
                        m[NewError + p] = error;
                        m[NewCode + p] = way << 4 | code;
                    }
                }
            }
            ways = found;
            int best = m[NewError];
            for (int p = 0; p < ways; p++)
            {
                m[Before + p] = m[NewBefore + p];
                m[Second + p] = m[NewSecond + p];
                m[Step + p] = m[NewStep + p];
                m[Error + p] = IntrinsicMath.Min(m[NewError + p] - best, FarBehind);
                int place = Trail + w * (MostWays / 4) + (p >> 2), shift = (p & 3) << 3;
                m[place] = (shift == 0 ? 0 : m[place]) | m[NewCode + p] << shift;
            }
            if ((w == Window - 1) | (n == count - 1))
            {
                // the best way backwards; the others end here
                int way = 0, word = 0;
                for (int z = w; z >= 0; z--)
                {
                    int entry = m[Trail + z * (MostWays / 4) + (way >> 2)] >> ((way & 3) << 3) & 255;
                    word |= (entry & 15) << ((z & 7) << 2);
                    way = entry >> 4;
                    if ((z & 7) == 0)
                    {
                        codes[window + 1 + (z >> 3)] = word;
                        word = 0;
                    }
                }
                ways = 1;
            }
        }
        starts[start + NowBefore] = m[Before];
        starts[start + NowSecond] = m[Second];
        starts[start + NowStep] = m[Step];
    }

    /// <summary>One thread four bytes, so that each writes whole words: the blocks as the file has them.</summary>
    private static void BytesKernel(Index1D i, ArrayView<int> starts, ArrayView<int> codes, [ExclusiveWordWrites] ArrayView<byte> bytes, AdpcmSound s, int size)
    {
        int windows = (Coded(s) + Window - 1) / Window, channels = s.Channels;
        for (int k = 0; k < 4; k++)
        {
            int place = 4 * i + k, block = place / s.BlockBytes, o = place - block * s.BlockBytes, group = block / s.Joined;
            int value = 0, c = 0, field = -1, high = 0;     // a number of the header: whose, which, and whether its upper byte
            int n = 0, shift = 0, move = 4, some = 2;       // codes: the first one's number, where it goes, how far on the next one, how many
            bool apart = false;                             // the next code is the next channel's
            if (s.Kind == 0)
            {
                if (o < channels) { c = o; field = StartPair; }
                else if (o < 7 * channels)
                {
                    int rest = o - channels, which = rest / (2 * channels);
                    c = rest - which * 2 * channels >> 1;
                    high = rest & 1;
                    field = StartStep + which;
                }
                else
                {
                    int first = 2 * (o - 7 * channels);
                    n = first / channels;
                    c = first - n * channels;
                    shift = 4;
                    move = -4;
                    apart = true;
                }
            }
            else if (s.Kind == 1)
            {
                int rest = o - 4 * channels, words = s.Bits == 3 ? 3 : 1, turn = rest >= 0 ? rest / (4 * channels * words) : 0, inside = rest >= 0 ? rest - turn * 4 * channels * words : o;
                int word = inside / (4 * channels), left = inside - word * 4 * channels, b = 4 * word + (left & 3);
                c = left >> 2;
                if (rest < 0)
                {
                    field = b < 2 ? StartBefore : StartStep;
                    high = b & 1;
                }
                else if (s.Bits == 4) n = turn * 8 + 2 * b;
                else
                {
                    // 32 codes of 3 bits in 12 bytes: a byte has parts of up to four
                    int code = 8 * b / 3;
                    n = turn * 32 + code;
                    shift = 3 * code - 8 * b;
                    move = 3;
                    some = IntrinsicMath.Min(4, 32 - code);
                }
            }
            else
            {
                c = o / 34;
                o -= 34 * c;
                n = (block - group * s.Joined) * Window + 2 * (o - 2);
            }
            int unit = group * channels + c;
            if ((s.Kind == 2) & (o < 2)) value = codes[(unit * windows + block - group * s.Joined) * WindowInts] >> (o == 0 ? 8 : 0);
            else if (field >= 0) value = starts[unit * StartInts + field] >> (high << 3);
            else
                for (int q = 0; q < some; q++)
                {
                    int whose = apart ? (c + q) % channels : c, number = apart ? n + (c + q) / channels : n + q;
                    int code = codes[((group * channels + whose) * windows + (number >> 6)) * WindowInts + 1 + ((number & 63) >> 3)] >> ((number & 7) << 2) & 15;
                    int by = shift + q * move;
                    value |= by >= 0 ? code << IntrinsicMath.Max(by, 0) : code >> IntrinsicMath.Max(-by, 0);
                }
            bytes[place] = (byte)(place < size ? value : 0);
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The ADPCM of Dialogic's telephone cards, which is that of OKI's chips (WAV formats 0x10 and 0x17), and of Creative's sound cards (0x200), as streams without blocks.
//
// Dialogic's is written from its application note "Dialogic ADPCM Algorithm" (00-1366-001). The note leaves open how a step's half, quarter and eighth are rounded. Rounded one by one, the speech
// of a real file drifts away from zero, by 800 of 2048 in 5 seconds; as one product, (2 code + 1) step / 8, it stays within 1 of zero from beginning to end. So its writer had the product, and so
// has ffmpeg. Creative's is written from MultimediaWiki's description; that begins with a step of 511 and that the leak rounds down was measured with ffmpeg 8.1 as a black box. Both play the same
// samples as there.
//
// Dialogic's needs no guessing: not only the samples are a sum with limits, but the numbers of the steps are one as well. So what a segment makes of the step's number is an addition and a limit,
// one thread a channel goes through the segments for that, and then the same is done for the samples, now with the right steps. Creative's step is multiplied and rounded, and its sample leaks
// away by 1/128 each time. Both forget, so its segments are decoded in rounds, like G.726.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Adpcm;

internal sealed partial class TelephoneDecoderGpu
{
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, TelephoneSegments>? _dialogicSteps;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, TelephoneSegments>? _dialogicSums;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, TelephoneSegments>? _dialogic;

    /// <summary>Code <paramref name="k"/> behind byte <paramref name="at"/>, a byte's upper one first.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int UpperFirst(ArrayView<byte> data, int at, int k) => data[at + (k >> 1)] >> ((k & 1) == 0 ? 4 : 0) & 15;

    /// <summary>How far a code moves the step's number: 1 back, or 2, 4, 6 or 8 on.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int DialogicChange(int code) => (code & 4) == 0 ? -1 : 2 * (code & 3) + 2;

    /// <summary>What a segment of one channel makes of the step's number before it: the sum of the changes, and the two limits.</summary>
    private static void DialogicStepsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> effects, TelephoneSegments shape)
    {
        int slot = i, channels = shape.Channels, segment = slot / channels, c = slot - segment * channels, sum = 0, low = 0, high = 48;
        int count = segment == shape.Count - 1 ? shape.LastSamples : shape.Samples;
        for (int n = 0; n < count; n++)
        {
            int change = DialogicChange(UpperFirst(data, segment * shape.Bytes, n * channels + c));
            sum += change;
            low = IntrinsicMath.Clamp(low + change, 0, 48);
            high = IntrinsicMath.Clamp(high + change, 0, 48);
        }
        effects[4 * slot] = sum;
        effects[4 * slot + 1] = low;
        effects[4 * slot + 2] = high;
    }

    /// <summary>And of the sample before it, given the step's number: samples have 12 bits.</summary>
    private static void DialogicSumsKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> steps, ArrayView<int> effects, TelephoneSegments shape)
    {
        int slot = i, channels = shape.Channels, segment = slot / channels, c = slot - segment * channels, index = steps[slot], sum = 0, low = -2048, high = 2047;
        int count = segment == shape.Count - 1 ? shape.LastSamples : shape.Samples;
        for (int n = 0; n < count; n++)
        {
            int code = UpperFirst(data, segment * shape.Bytes, n * channels + c), d = Difference(code, table[Dialogic + index]);
            sum += d;
            low = IntrinsicMath.Clamp(low + d, -2048, 2047);
            high = IntrinsicMath.Clamp(high + d, -2048, 2047);
            index = IntrinsicMath.Clamp(index + DialogicChange(code), 0, 48);
        }
        effects[4 * slot] = sum;
        effects[4 * slot + 1] = low;
        effects[4 * slot + 2] = high;
    }

    /// <summary>The samples of a segment of one channel.</summary>
    private static void DialogicKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> steps, ArrayView<int> firsts, ArrayView<float> samples, TelephoneSegments shape)
    {
        int slot = i, channels = shape.Channels, segment = slot / channels, c = slot - segment * channels, sample = firsts[slot], index = steps[slot];
        int to = segment * shape.Samples * channels + c, count = segment == shape.Count - 1 ? shape.LastSamples : shape.Samples;
        for (int n = 0; n < count; n++)
        {
            int code = UpperFirst(data, segment * shape.Bytes, n * channels + c);
            sample = IntrinsicMath.Clamp(sample + Difference(code, table[Dialogic + index]), -2048, 2047);
            index = IntrinsicMath.Clamp(index + DialogicChange(code), 0, 48);
            samples[to + n * channels] = sample * (1f / 2048f);
        }
    }

    /// <summary>Creative's: 254/256 of the sample before, rounded down, and the difference. A state is a 1, the last sample and the step.</summary>
    private static void CreativeKernel(Index1D i, ArrayView<byte> data, ArrayView<int> table, ArrayView<int> ends, ArrayView<int> next, ArrayView<int> starts, ArrayView<int> redone,
        ArrayView<float> samples, TelephoneSegments shape)
    {
        int slot = i, channels = shape.Channels, segment = slot / channels, c = slot - segment * channels;
        if (Begins(slot, channels, CreativeInts, ends, next, starts, redone))
        {
            int sample = ends[CreativeInts * slot + 1], step = ends[CreativeInts * slot + 2];
            int to = segment * shape.Samples * channels + c, count = segment == shape.Count - 1 ? shape.LastSamples : shape.Samples;
            for (int n = 0; n < count; n++)
            {
                int code = UpperFirst(data, segment * shape.Bytes, n * channels + c);
                sample = Limited((sample * 254 >> 8) + Difference(code, step));
                step = IntrinsicMath.Clamp(step * table[Yamaha + (code & 7)] >> 8, 511, 32767);
                samples[to + n * channels] = sample * (1f / 32768f);
            }
            int end = CreativeInts * (slot + channels);
            next[end] = 1;
            next[end + 1] = sample;
            next[end + 2] = step;
        }
    }
}

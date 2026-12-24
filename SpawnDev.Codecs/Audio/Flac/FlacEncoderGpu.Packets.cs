// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// FLAC from float samples, and FLAC frames for containers: each frame a packet, for Matroska and MP4 (SoundTrackEncoder) and for Ogg (RFC 9639, section 10.1).

using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Flac;

/// <summary>
/// A FLAC stream in pieces: the 34 bytes of its STREAMINFO, its other metadata blocks with their headers (VORBIS_COMMENT first, the last one marked as the last), and its frames. A seek table is
/// not among them: its places are those of a FLAC file.
/// </summary>
internal sealed record FlacPacketStream(byte[] StreamInfo, IReadOnlyList<byte[]> MetadataBlocks, int BlockSize, IReadOnlyList<byte[]> Frames);

public sealed partial class FlacEncoderGpu
{
    // samples of all channels that become integers in one launch
    private const int IntegersChunk = 1 << 20;

    /// <summary>
    /// Encodes interleaved float PCM (full scale -1 to 1) to a complete FLAC file. Each sample becomes the nearest integer of <paramref name="bitsPerSample"/> bits (halves away from
    /// zero, cut at full scale): 24 keep every sample that came from 24 bits or fewer.
    /// </summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<float> interleaved, int channels, int sampleRate, int bitsPerSample = 16, FlacEncodeOptions? options = null)
    {
        var plan = MakePlan(interleaved.Length, channels, sampleRate, bitsPerSample, options);
        using var input = await IntegersAsync(interleaved, bitsPerSample);
        using var output = _accelerator.Allocate1D<byte>(plan.Bound);
        long length = await EncodeCoreAsync(input.View.SubView(0, interleaved.Length), plan, output.View);
        return await DeviceTransfer.DownloadAsync(output.View, length);
    }

    /// <summary>
    /// Encodes interleaved integer PCM (as <see cref="EncodeAsync(ReadOnlyMemory{int}, int, int, int, FlacEncodeOptions?)"/>) to an Ogg file (.oga) with the same frames, a packet each.
    /// <paramref name="serial"/>: the serial number of the Ogg stream; <paramref name="pageDurationUs"/>: the sound in a page in microseconds, 0: as much as fits. The options'
    /// padding and seek points are for FLAC files only.
    /// </summary>
    public async Task<byte[]> EncodeOggAsync(ReadOnlyMemory<int> interleaved, int channels, int sampleRate, int bitsPerSample, FlacEncodeOptions? options = null, uint serial = 0,
        long pageDurationUs = 1_000_000)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(pageDurationUs);
        using var input = _accelerator.Allocate1D<int>(Math.Max(1, interleaved.Length));
        if (interleaved.Length > 0) input.View.SubView(0, interleaved.Length).CopyFromCPU(ref MemoryMarshal.GetReference(interleaved.Span), interleaved.Length);
        return Ogg(await EncodePacketsAsync(input.View.SubView(0, interleaved.Length), channels, sampleRate, bitsPerSample, options), interleaved.Length / channels, sampleRate, serial, pageDurationUs);
    }

    /// <summary>Encodes interleaved float PCM (as <see cref="EncodeAsync(ReadOnlyMemory{float}, int, int, int, FlacEncodeOptions?)"/>) to an Ogg file (.oga).</summary>
    public async Task<byte[]> EncodeOggAsync(ReadOnlyMemory<float> interleaved, int channels, int sampleRate, int bitsPerSample = 16, FlacEncodeOptions? options = null, uint serial = 0,
        long pageDurationUs = 1_000_000)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(pageDurationUs);
        return Ogg(await EncodePacketsAsync(interleaved, channels, sampleRate, bitsPerSample, options), interleaved.Length / channels, sampleRate, serial, pageDurationUs);
    }

    private static byte[] Ogg(FlacPacketStream flac, long samples, int sampleRate, uint serial, long pageDurationUs)
    {
        using var file = new MemoryStream();
        var pages = new OggPager(file, serial, sampleRate, pageDurationUs);
        // 0x7F "FLAC", version 1.0 of the mapping, the number of further header packets (0: more than two bytes can say), then the start of a FLAC file up to its STREAMINFO
        int more = flac.MetadataBlocks.Count > 0xFFFF ? 0 : flac.MetadataBlocks.Count;
        byte[] first = [0x7F, .. "FLAC"u8, 1, 0, (byte)(more >> 8), (byte)more, .. "fLaC"u8, 0, 0, 0, 34, .. flac.StreamInfo];
        pages.WriteHeaders(first);
        pages.WriteHeaders(last: flac.Frames.Count == 0, flac.MetadataBlocks.ToArray());
        for (int k = 0; k < flac.Frames.Count; k++)
        {
            long start = (long)k * flac.BlockSize;
            pages.Write(flac.Frames[k], Math.Min(samples, start + flac.BlockSize), start);
        }
        pages.Finish();
        return file.ToArray();
    }

    /// <summary>Encodes interleaved float PCM to the pieces a container needs. The options' padding and seek points are not used.</summary>
    internal async Task<FlacPacketStream> EncodePacketsAsync(ReadOnlyMemory<float> interleaved, int channels, int sampleRate, int bitsPerSample, FlacEncodeOptions? options)
    {
        using var input = await IntegersAsync(interleaved, bitsPerSample);
        return await EncodePacketsAsync(input.View.SubView(0, interleaved.Length), channels, sampleRate, bitsPerSample, options);
    }

    private async Task<FlacPacketStream> EncodePacketsAsync(ArrayView1D<int, Stride1D.Dense> interleaved, int channels, int sampleRate, int bitsPerSample, FlacEncodeOptions? options)
    {
        var o = (options ?? new FlacEncodeOptions()) with { Padding = 0, SeekPoints = null, SeekPointInterval = null, SeekPlaceholders = 0 };
        var plan = MakePlan(interleaved.Length, channels, sampleRate, bitsPerSample, o);
        using var output = _accelerator.Allocate1D<byte>(plan.Bound);
        using var offsets = _accelerator.Allocate1D<long>(Math.Max(1, plan.Frames));
        long length = await EncodeCoreAsync(interleaved, plan, output.View, offsets.View);
        byte[] file = await DeviceTransfer.DownloadAsync(output.View, length);
        long[] at = await offsets.CopyToHostAsync();   // of the frames, after the header
        int header = plan.Header.Length;
        const int InfoAt = 8, InfoEnd = InfoAt + 34;   // STREAMINFO: behind "fLaC" and the block's header
        var frames = new List<byte[]>(plan.Frames);
        for (int k = 0; k < plan.Frames; k++)
        {
            int from = checked((int)(header + at[k])), to = checked((int)(k + 1 < plan.Frames ? header + at[k + 1] : length));
            frames.Add(file.AsSpan(from, to - from).ToArray());
        }
        var blocks = new List<byte[]>();
        for (int b = 0; b < plan.Blocks.Count; b++)
        {
            var one = new List<byte>();
            FlacBlocks.Append(one, plan.Blocks[b].Type, last: b == plan.Blocks.Count - 1, plan.Blocks[b].Contents);
            blocks.Add(one.ToArray());
        }
        return new FlacPacketStream(file[InfoAt..InfoEnd], blocks, plan.Block, frames);
    }

    /// <summary>The samples as integers of <paramref name="bits"/> bits, on the accelerator (a buffer of at least one).</summary>
    private async Task<MemoryBuffer1D<int, Stride1D.Dense>> IntegersAsync(ReadOnlyMemory<float> samples, int bits)
    {
        if (bits is < 4 or > 32) throw new ArgumentOutOfRangeException(nameof(bits), "FLAC carries 4..32 bits per sample.");
        var a = _accelerator;
        var integers = a.Allocate1D<int>(Math.Max(1, samples.Length));
        try
        {
            if (samples.Length == 0) return integers;
            var toIntegers = KernelLoadBatch.Keep(a, "FlacEncoder.ToIntegers", await KernelLoadBatch.RunAsync(a,
                () => a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<int>, int>(ToIntegersKernel)));
            using var floats = a.Allocate1D<float>(samples.Length);
            floats.View.CopyFromCPU(ref MemoryMarshal.GetReference(samples.Span), samples.Length);
            var pacer = new LaunchPacer(a);
            for (int at = 0; at < samples.Length; at += IntegersChunk)
            {
                int n = Math.Min(IntegersChunk, samples.Length - at);
                toIntegers(n, floats.View.SubView(at, n), integers.View.SubView(at, n), bits);
                await pacer.LaunchedAsync();
            }
            await a.SynchronizeAsync();   // the floats are freed here
            return integers;
        }
        catch
        {
            integers.Dispose();
            throw;
        }
    }

    /// <summary>One thread a sample: the nearest integer of <paramref name="bits"/> bits, halves away from zero, cut at full scale.</summary>
    private static void ToIntegersKernel(Index1D i, ArrayView<float> floats, ArrayView<int> integers, int bits)
    {
        float full = 1L << (bits - 1);
        int least = -1 << (bits - 1), most = ~least;
        float value = floats[i] * full;
        int whole;
        // above 25 bits "full - 1" is full scale itself, which no float below it reaches
        if (value >= full - 1) whole = most;
        else if (value <= -full) whole = least;
        else
        {
            whole = (int)value;
            float rest = value - whole;   // exact
            if (rest >= 0.5f) whole++;
            if (rest <= -0.5f) whole--;
        }
        integers[i] = whole;
    }
}

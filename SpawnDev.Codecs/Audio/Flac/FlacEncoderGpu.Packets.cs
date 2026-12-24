// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// FLAC frames for containers: each frame a packet, for Matroska and MP4 (SoundTrackEncoder) and for Ogg (RFC 9639, section 10.1).

using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Flac;

/// <summary>A FLAC stream in pieces: the 34 bytes of its STREAMINFO, its VORBIS_COMMENT block with the block's header (the last one of the stream), and its frames.</summary>
internal sealed record FlacPacketStream(byte[] StreamInfo, byte[] CommentBlock, int BlockSize, IReadOnlyList<byte[]> Frames);

public sealed partial class FlacEncoderGpu
{
    /// <summary>
    /// Encodes interleaved integer PCM (as <see cref="EncodeAsync(ReadOnlyMemory{int}, int, int, int, FlacEncodeOptions?)"/>) to an Ogg file (.oga) with the same frames, a packet each.
    /// <paramref name="serial"/>: the serial number of the Ogg stream; <paramref name="pageDurationUs"/>: the sound in a page in microseconds, 0: as much as fits. The options'
    /// padding is for FLAC files only.
    /// </summary>
    public async Task<byte[]> EncodeOggAsync(ReadOnlyMemory<int> interleaved, int channels, int sampleRate, int bitsPerSample, FlacEncodeOptions? options = null, uint serial = 0,
        long pageDurationUs = 1_000_000)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(pageDurationUs);
        using var input = _accelerator.Allocate1D<int>(Math.Max(1, interleaved.Length));
        if (interleaved.Length > 0) input.View.SubView(0, interleaved.Length).CopyFromCPU(ref MemoryMarshal.GetReference(interleaved.Span), interleaved.Length);
        var flac = await EncodePacketsAsync(input.View.SubView(0, interleaved.Length), channels, sampleRate, bitsPerSample, options);
        using var file = new MemoryStream();
        var pages = new OggPager(file, serial, sampleRate, pageDurationUs);
        // 0x7F "FLAC", version 1.0 of the mapping, one more header packet, then the start of a FLAC file up to its STREAMINFO
        byte[] first = [0x7F, .. "FLAC"u8, 1, 0, 0, 1, .. "fLaC"u8, 0, 0, 0, 34, .. flac.StreamInfo];
        pages.WriteHeaders(first);
        pages.WriteHeaders(last: flac.Frames.Count == 0, flac.CommentBlock);
        long samples = interleaved.Length / channels;
        for (int k = 0; k < flac.Frames.Count; k++)
        {
            long start = (long)k * flac.BlockSize;
            pages.Write(flac.Frames[k], Math.Min(samples, start + flac.BlockSize), start);
        }
        pages.Finish();
        return file.ToArray();
    }

    /// <summary>Encodes interleaved integer PCM on the accelerator to the pieces a container needs. The options' padding is not used.</summary>
    internal async Task<FlacPacketStream> EncodePacketsAsync(ArrayView1D<int, Stride1D.Dense> interleaved, int channels, int sampleRate, int bitsPerSample, FlacEncodeOptions? options)
    {
        var o = (options ?? new FlacEncodeOptions()) with { Padding = 0 };
        var plan = MakePlan(interleaved.Length, channels, sampleRate, bitsPerSample, o);
        using var output = _accelerator.Allocate1D<byte>(plan.Bound);
        using var offsets = _accelerator.Allocate1D<long>(Math.Max(1, plan.Frames));
        long length = await EncodeCoreAsync(interleaved, plan, o, output.View, offsets.View);
        byte[] file = await DeviceTransfer.DownloadAsync(output.View, length);
        long[] at = await offsets.CopyToHostAsync();   // of the frames, after the header
        int header = plan.Header.Length;
        const int InfoAt = 8, InfoEnd = InfoAt + 34;   // behind "fLaC" and the block's header
        var frames = new List<byte[]>(plan.Frames);
        for (int k = 0; k < plan.Frames; k++)
        {
            int from = checked((int)(header + at[k])), to = checked((int)(k + 1 < plan.Frames ? header + at[k + 1] : length));
            frames.Add(file.AsSpan(from, to - from).ToArray());
        }
        return new FlacPacketStream(file[InfoAt..InfoEnd], file[InfoEnd..header], plan.Block, frames);
    }
}

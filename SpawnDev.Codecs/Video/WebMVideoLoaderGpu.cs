// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One call from a WebM file to what ComfyUI's LoadVideo -> GetVideoComponents gives: RGB frames (float32, H x W x 3 per
// frame, bit-exact with ComfyUI for VP9), the frame rate, and the audio. The host demuxes and sequences; the decode and
// the colour conversion run on the accelerator, one readback per frame (a whole clip in one device buffer would exceed
// WebGPU's binding limits).
//
// Measured against ComfyUI as a black box (Plans/PLAN-ComfyUI-Video-IO.md): frames are YUV -> 16-bit RGB with bilinear
// chroma (YuvToRgbGpu: any chroma format and bit depth, by the matrix and range the frame headers name, as ffmpeg does; the
// container's Colour element does not count) times 1/65535, alpha dropped; audio is the Opus track decoded with the pre-skip (CodecDelay)
// and the end padding (DiscardPadding) trimmed. Our Opus decoder is libopus-exact; ComfyUI's ffmpeg uses its own Opus
// decoder, which differs by at most about 1.5e-5.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video;

/// <summary>Decoded audio: interleaved float PCM.</summary>
/// <param name="SampleRate">Samples per second per channel.</param>
/// <param name="Channels">Channel count.</param>
/// <param name="Samples">Interleaved samples (<c>frames * Channels</c>).</param>
public sealed record LoadedAudio(int SampleRate, int Channels, float[] Samples);

/// <summary>
/// Where a load's time went (wall clock, milliseconds; VideoLoaderGpu's AV1 and IVF paths). Kernel builds happen on an
/// accelerator's first use of a decoder (in a browser: every fresh page); each frame's time is its decode, the YUV -> RGB
/// conversion and the frame's read back (the read back waits for the accelerator, so the times are complete).
/// </summary>
/// <param name="VideoKernelsMs">Building the video decoder's and the converter's kernels.</param>
/// <param name="FrameMs">Per decoded frame: decode + convert + read back.</param>
/// <param name="AudioKernelsMs">Building the audio decoder's kernels (0 without decoded audio).</param>
/// <param name="AudioMs">Decoding the audio after its kernels are built.</param>
/// <param name="DemuxMs">Reading the container.</param>
/// <param name="TotalMs">The whole load.</param>
public sealed record LoadTimings(double VideoKernelsMs, IReadOnlyList<double> FrameMs, double AudioKernelsMs, double AudioMs, double DemuxMs, double TotalMs)
{
    /// <summary>One line: kernels, frames (count, sum, first, median), audio, demux, total.</summary>
    public override string ToString()
    {
        var sorted = FrameMs.OrderBy(x => x).ToList();
        double median = sorted.Count > 0 ? sorted[sorted.Count / 2] : 0;
        return $"video kernels {VideoKernelsMs:F0} ms, {FrameMs.Count} frames {FrameMs.Sum():F0} ms (first {(FrameMs.Count > 0 ? FrameMs[0] : 0):F0}, " +
            $"median {median:F1}), audio kernels {AudioKernelsMs:F0} ms, audio {AudioMs:F0} ms, demux {DemuxMs:F0} ms, total {TotalMs:F0} ms";
    }
}

/// <summary>A loaded video.</summary>
/// <param name="Width">Picture width.</param>
/// <param name="Height">Picture height.</param>
/// <param name="FrameRate">Frames per second.</param>
/// <param name="Frames">One float32 array per frame, <c>Height * Width * 3</c> (R, G, B in [0, 1]).</param>
/// <param name="Audio">The first audio track, or null.</param>
public sealed record LoadedVideo(int Width, int Height, double FrameRate, IReadOnlyList<float[]> Frames, LoadedAudio? Audio)
{
    /// <summary>
    /// The first audio track when its codec does not decode here (AAC in MP4: SpawnDev.MultiMedia's decoder takes it), with
    /// what a decoder needs; <see cref="Audio"/> is null then.
    /// </summary>
    public UndecodedAudio? UndecodedAudio { get; init; }

    /// <summary>Bits per sample of the decoded video (8, 10 or 12): ComfyUI's GetVideoComponents bit_depth.</summary>
    public int BitDepth { get; init; } = 8;

    /// <summary>
    /// The stream's transfer_characteristics (ISO 23091-4 / H.273: 1 BT.709, 2 unspecified, 13 sRGB, 16 PQ, 18 HLG ...): what
    /// ComfyUI's GetVideoComponents maps to its color_space ("sRGB" when unspecified). From the AV1 sequence header; for VP9 (whose
    /// bitstream carries none) the container's: the Matroska Colour element's or the MP4 vpcC box's, else 2.
    /// </summary>
    public int TransferCharacteristics { get; init; } = 2;

    /// <summary>Where the load's time went (VideoLoaderGpu's AV1 and IVF paths; null on the VP9 WebM path).</summary>
    public LoadTimings? Timings { get; init; }
}

/// <summary>One packet of an undecoded audio track.</summary>
/// <param name="Data">The stored bytes.</param>
/// <param name="Pts">Presentation time in <see cref="UndecodedAudio.Timescale"/> units: negative for the encoder priming.</param>
/// <param name="Duration">Duration in the same units.</param>
public sealed record UndecodedAudioPacket(byte[] Data, long Pts, long Duration);

/// <summary>An audio track left for another decoder.</summary>
/// <param name="Codec">The codec: the MP4 sample entry ("mp4a" = AAC) or the Matroska CodecID ("A_AAC", ...).</param>
/// <param name="Config">The decoder configuration: the AAC AudioSpecificConfig (from esds), or the Matroska CodecPrivate.</param>
/// <param name="SampleRate">Samples per second (the sample entry's rate).</param>
/// <param name="Channels">Channel count.</param>
/// <param name="Timescale">Units per second of the packet times.</param>
/// <param name="PrimingSamples">Samples to drop from the start (the edit list's media time: the encoder delay), in Timescale units.</param>
/// <param name="Packets">The packets in decode order.</param>
public sealed record UndecodedAudio(string Codec, byte[]? Config, int SampleRate, int Channels, long Timescale, long PrimingSamples,
    IReadOnlyList<UndecodedAudioPacket> Packets);

/// <summary>
/// The pictures a loader has so far: each one a decoder shows is converted to float RGB on the accelerator and read back (a whole clip in one device buffer would exceed
/// WebGPU's binding limits).
/// </summary>
internal sealed class LoadedPictures : IDisposable
{
    private readonly Accelerator _acc;
    private readonly YuvToRgbGpu _rgb;
    private MemoryBuffer1D<float, Stride1D.Dense>? _buffer;

    /// <summary><paramref name="rgb"/>'s kernels must be loaded before the first picture comes.</summary>
    public LoadedPictures(Accelerator accelerator, YuvToRgbGpu rgb) => (_acc, _rgb) = (accelerator, rgb);

    /// <summary>One array a picture, <c>Height * Width * 3</c>.</summary>
    public List<float[]> Frames { get; } = new();
    /// <summary>The last picture's size and bits a sample.</summary>
    public int Width { get; private set; }
    public int Height { get; private set; }
    public int BitDepth { get; private set; } = 8;

    /// <summary>A VP9 decoder's picture.</summary>
    public Task AddAsync(Vp9PictureFormat f, ArrayView<byte> planes)
        => AddAsync(planes, f.Width, f.Height, ChromaSamplingExtensions.From(f.SubsamplingX, f.SubsamplingY), f.BitDepth, f.MatrixCoefficients, f.FullRange);

    /// <summary>An AV1 decoder's picture. One without chroma comes with grey planes, which any YUV matrix leaves grey.</summary>
    public Task AddAsync(Av1PictureFormat f, ArrayView<byte> planes)
        => AddAsync(planes, f.Width, f.Height, ChromaSamplingExtensions.From(f.SubsamplingX, f.SubsamplingY), f.BitDepth, f.Monochrome ? 2 : f.MatrixCoefficients, f.FullRange);

    private async Task AddAsync(ArrayView<byte> planes, int width, int height, ChromaSampling chroma, int bitDepth, int matrix, bool fullRange)
    {
        if (!YuvToRgbGpu.Knows(matrix))
            throw new NotSupportedException($"matrix_coefficients {matrix}: BT.601, BT.709, FCC, SMPTE 240M, BT.2020 and RGB planes load.");
        long values = (long)width * height * 3;
        if (_buffer == null || _buffer.Length < values) { _buffer?.Dispose(); _buffer = _acc.Allocate1D<float>(values); }   // the last picture has been read back
        _rgb.Convert(planes, width, height, chroma, bitDepth, matrix, fullRange, _buffer.View);
        Frames.Add(await _buffer.View.SubView(0, values).CopyToHostAsync());
        (Width, Height, BitDepth) = (width, height, bitDepth);
    }

    /// <summary>Releases the device buffer; the pictures stay.</summary>
    public void Dispose() => _buffer?.Dispose();
}

/// <summary>Loads WebM files the way ComfyUI's LoadVideo does (VP9 video, Opus audio).</summary>
public sealed class WebMVideoLoaderGpu
{
    private readonly Accelerator _acc;
    private readonly YuvToRgbGpu _rgb;

    /// <summary>A loader on <paramref name="accelerator"/>. Compiles nothing until the first load.</summary>
    public WebMVideoLoaderGpu(Accelerator accelerator)
    {
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _rgb = new YuvToRgbGpu(accelerator);
    }

    /// <summary>Decode <paramref name="file"/> (a WebM / Matroska file with a VP9 video track).</summary>
    public async Task<LoadedVideo> LoadAsync(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
        var tracks = mkv.Tracks.ToList();
        var video = tracks.FirstOrDefault(t => t.IsVideo) ?? throw new InvalidDataException("No video track.");
        if (video.CodecId != "V_VP9")
            throw new NotSupportedException($"Video codec {video.CodecId}: only VP9 decodes every frame so far (AV1 / VP8: keyframes only).");
        var audio = tracks.FirstOrDefault(t => t.IsAudio);
        var frames = mkv.Frames.ToList();
        ulong scaleNs = mkv.SegmentInfo.TimestampScaleNs;

        // video
        await _rgb.EnsureKernelsAsync();
        using var pictures = new LoadedPictures(_acc, _rgb);
        using (var dec = new Vp9DecoderGpu(_acc))
            foreach (var f in frames.Where(f => f.TrackNumber == video.TrackNumber))
                if (await dec.DecodePacketOnDeviceAsync(f.Data) is { } shown) await pictures.AddAsync(shown.Format, shown.Planes);

        // frame rate: the track's DefaultDuration, else the mean spacing of the frame timestamps
        double fps = 0;
        if (video.DefaultDurationNs is > 0 and var dd) fps = RateFromDuration(dd);
        else
        {
            var ts = frames.Where(f => f.TrackNumber == video.TrackNumber).Select(f => f.Timestamp).ToList();
            if (ts.Count > 1 && ts[^1] > ts[0]) fps = (ts.Count - 1) * 1e9 / ((ts[^1] - ts[0]) * (double)scaleNs);
        }

        LoadedAudio? sound = null;
        if (audio != null) sound = await DecodeAudioAsync(audio, frames.Where(f => f.TrackNumber == audio.TrackNumber).ToList());
        // VP9 carries no transfer characteristics: ffmpeg (ComfyUI's color_space) takes the container's Colour tag
        return new LoadedVideo(pictures.Width, pictures.Height, fps, pictures.Frames, sound)
        {
            BitDepth = pictures.BitDepth,
            TransferCharacteristics = video.ColourTransferCharacteristics is { } tc and <= 255 ? (int)tc : 2,
        };
    }

    /// <summary>
    /// The frame rate a DefaultDuration (whole nanoseconds, truncated by the muxer) stands for: the fraction p / q with
    /// the smallest q (up to 1001) whose duration truncates to it, so 41666666 ns gives exactly 24 and 33366666 ns
    /// 30000 / 1001, as ffmpeg (ComfyUI's LoadVideo) reports. Checked with ffprobe on 24, 25, 30000/1001, 24000/1001,
    /// 60, 15, 12.5, 50 and 8 fps; 60000/1001 differs by 5e-6 fps (ffmpeg reports 19001/317 there, from its own
    /// timestamp analysis).
    /// </summary>
    internal static double RateFromDuration(ulong durationNs)
    {
        for (long q = 1; q <= 1001; q++)
        {
            long p = (long)Math.Round(1e9 * q / durationNs);
            for (long pp = p - 1; pp <= p + 1; pp++)
                if (pp > 0 && (ulong)(1_000_000_000L * q / pp) == durationNs) return (double)pp / q;
        }
        return 1e9 / durationNs;
    }

    private async Task<LoadedAudio?> DecodeAudioAsync(MatroskaTrack track, List<MatroskaFrame> blocks)
    {
        if (track.CodecId != "A_OPUS") throw new NotSupportedException($"Audio codec {track.CodecId}: only Opus so far.");
        var head = track.CodecPrivate;
        if (head == null || head.Length < 19 || System.Text.Encoding.ASCII.GetString(head, 0, 8) != "OpusHead")
            throw new InvalidDataException("Opus track without an OpusHead.");
        int channels = head[9];
        int preSkip = head[10] | head[11] << 8;
        if (head[18] != 0 || channels < 1 || channels > 2) throw new NotSupportedException("Opus with more than 2 channels (mapping family > 0).");
        using var dec = new OpusDecoderGpu(_acc, 48000, channels);
        var pcm = new List<float>();
        long discardEnd = 0;
        foreach (var b in blocks)
        {
            pcm.AddRange(await dec.DecodePacketAsync(b.Data));
            if (b.DiscardPaddingNs is > 0 and var ns) discardEnd = (ns * 48000 + 500_000_000) / 1_000_000_000;
        }
        long total = pcm.Count / channels;
        long keep = Math.Max(0, total - preSkip - discardEnd);
        var samples = pcm.GetRange(preSkip * channels, (int)keep * channels).ToArray();
        return new LoadedAudio(48000, channels, samples);
    }
}

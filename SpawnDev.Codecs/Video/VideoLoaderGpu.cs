// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One call from a video file to what ComfyUI's LoadVideo -> GetVideoComponents gives (RGB float frames, frame rate,
// audio): VP8, VP9 and AV1 in WebM / Matroska, MP4 (plain or fragmented) and IVF. The container and codec are sniffed from
// the bytes. Every codec uses the same YUV -> RGB conversion (YuvToRgbGpu: 16-bit RGB, bilinear chroma) with
// the matrix and range the stream itself names (swscale's default BT.601 when it names none): every float equal to ComfyUI's
// LoadVideo on Lore's fixtures (untagged SVT clips, ComfyUI-written BT.709 8 and 10-bit), and to ffmpeg's bilinear swscale,
// which ComfyUI uses, for every other chroma format, bit depth, matrix and range. Two things are not ffmpeg's: planes of G, B and
// R give exactly the values they stand for (swscale is up to 1/255 off), and pictures without chroma keep their range
// (swscale takes every grey picture as full range, so black becomes dark grey). Audio (SoundLoaderGpu): Opus, Vorbis, MP3, FLAC and PCM; what does not decode here (AAC)
// comes back undecoded for SpawnDev.MultiMedia (LoadedVideo.UndecodedAudio).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video;

/// <summary>Loads video files the way ComfyUI's LoadVideo does: WebM / Matroska, MP4 or IVF with VP8, VP9 or AV1.</summary>
public sealed class VideoLoaderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly YuvToRgbGpu _rgb;
    // one warmed decoder of each kind the loads have met: HeldDecoder says why
    private readonly HeldDecoder<Av1DecoderGpu> _av1 = new();
    private readonly HeldDecoder<Vp9DecoderGpu> _vp9 = new();
    private readonly HeldDecoder<Vp8DecoderGpu> _vp8 = new();
    private readonly SoundLoaderGpu _sounds;

    /// <summary>Decoders this loader has started to build to hold their kernels (the tests' probe: one of each kind).</summary>
    internal int HeldBuilds => _av1.Builds + _vp9.Builds + _vp8.Builds + _sounds.HeldBuilds;

    /// <summary>
    /// How large a frame may be (<see cref="DecodeLimits.MaxPixels"/>), and how much a load may give (<see cref="DecodeLimits.MaxOutputBytes"/>: 12 bytes a pixel for all frames together, and 4 a sample
    /// of the sound; by default there is no bound for the frames, 8 GB for the sound). More is refused with a <see cref="DecodeLimitException"/>.
    /// </summary>
    public DecodeLimits Limits
    {
        get => _limits;
        set => _limits = _sounds.Limits = value;
    }
    private DecodeLimits _limits = DecodeLimits.Default;

    /// <summary>
    /// A loader on <paramref name="accelerator"/>. Compiles nothing until the first load (or <see cref="WarmUpAsync"/>); keep
    /// it for the accelerator's lifetime: it holds the kernels it built, so later loads build none. Dispose to release them.
    /// </summary>
    public VideoLoaderGpu(Accelerator accelerator)
    {
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _rgb = new YuvToRgbGpu(accelerator);
        _sounds = new SoundLoaderGpu(accelerator);
    }

    /// <summary>
    /// Builds the kernels of what ComfyUI writes (the AV1 and VP9 decoders, the YUV -> RGB converter, the Opus decoder) without
    /// loading anything, so a later <see cref="LoadAsync"/> spends its time decoding: call it ahead of time (in a browser,
    /// while the page is idle). A load that starts meanwhile waits for the kernels it needs and builds none twice. VP8 and the other sound codecs build theirs on the first load
    /// that has them. The accelerator keeps the built kernels; <see cref="LoadedVideo.Timings"/> shows what a load still spent on them.
    /// </summary>
    public async Task WarmUpAsync()
    {
        // One decoder after another, the likeliest first (each builds its pipelines in parallel): built all at once they slow each
        // other down, and a load that came right after waited for kernels it does not use (Chrome: AV1 25 s alone, 32 s beside the
        // others). A load never waits for this order: it starts what it needs itself.
        await Task.WhenAll(_rgb.EnsureKernelsAsync(), HoldAsync(Codec.Av1));
        await _sounds.HoldOpusAsync();
        await HoldAsync(Codec.Vp9);
    }

    /// <summary>
    /// <see cref="WarmUpAsync()"/>, then with <paramref name="everyTool"/> also the AV1 parser with every tool, last: streams with
    /// rare tools (screen recordings, for example) otherwise build it on their first load, in a browser for tens of seconds.
    /// </summary>
    public async Task WarmUpAsync(bool everyTool)
    {
        await WarmUpAsync();
        if (everyTool && _av1.Build is { } held) await (await held).WarmUpAsync(everyTool: true);
    }

    private enum Codec { Vp8, Vp9, Av1 }

    private Task HoldAsync(Codec codec) => codec switch
    {
        Codec.Av1 => _av1.EnsureAsync(() => new Av1DecoderGpu(_acc), d => d.WarmUpAsync()),
        Codec.Vp9 => _vp9.EnsureAsync(() => new Vp9DecoderGpu(_acc), d => d.WarmUpAsync()),
        _ => _vp8.EnsureAsync(() => new Vp8DecoderGpu(_acc), d => d.WarmUpAsync()),
    };

    /// <summary>Releases the decoders that keep the kernels built.</summary>
    public void Dispose()
    {
        // finished builds are released before this returns, a running one when it ends
        _av1.Dispose();
        _vp9.Dispose();
        _vp8.Dispose();
        _sounds.Dispose();
    }

    internal static bool IsMatroska(byte[] file) => file.Length >= 4 && file[0] == 0x1A && file[1] == 0x45 && file[2] == 0xDF && file[3] == 0xA3;

    /// <summary>What a file holds.</summary>
    /// <param name="Codec">The first video track's codec.</param>
    /// <param name="Packets">Its packets in decode order.</param>
    /// <param name="FrameRate">Frames per second.</param>
    /// <param name="Transfer">The transfer characteristics the container names, else 2: they count for a codec that has none of its own.</param>
    /// <param name="Sound">The first sound track when it decodes here.</param>
    /// <param name="Undecoded">The first sound track when it does not.</param>
    private sealed record Source(Codec Codec, IReadOnlyList<byte[]> Packets, double FrameRate, int Transfer = 2, SoundTrack? Sound = null, UndecodedAudio? Undecoded = null)
    {
        /// <summary>The size to show the pictures at when the file names one, and the degrees to turn them clockwise.</summary>
        public (int Width, int Height)? Display { get; init; }
        public int Rotation { get; init; }
        /// <summary>The file ends before the film does.</summary>
        public bool CutOff { get; init; }
    }

    /// <summary>The size the file asks for; for VP8, whose key frames have hints of their own, those when the file has none or only the coded size.</summary>
    private static (int Width, int Height) DisplayOf(Source source, int width, int height)
    {
        if (source.Display is { Width: > 0, Height: > 0 } said && said != (width, height)) return said;
        if (source.Codec != Codec.Vp8 || source.Packets.Count == 0 || source.Packets[0].Length < 10) return (width, height);
        var tag = Vp8.Vp8FrameTagParser.Parse(source.Packets[0]);
        return tag.IsKeyFrame ? (Vp8.Vp8KeyFrameHeader.Shown(width, tag.HorizontalScale ?? 0), Vp8.Vp8KeyFrameHeader.Shown(height, tag.VerticalScale ?? 0)) : (width, height);
    }

    /// <summary>Decode <paramref name="file"/>: frames as H x W x 3 floats in [0, 1], the frame rate, the first audio track.</summary>
    public async Task<LoadedVideo> LoadAsync(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var total = System.Diagnostics.Stopwatch.StartNew();
        var source = IsMatroska(file) ? OpenMatroska(file)
            : file.Length >= 8 && file[4] == (byte)'f' && file[5] == (byte)'t' && file[6] == (byte)'y' && file[7] == (byte)'p' ? OpenMp4(file)
            : file.Length >= 4 && file[0] == (byte)'D' && file[1] == (byte)'K' && file[2] == (byte)'I' && file[3] == (byte)'F' ? OpenIvf(file)
            : throw new NotSupportedException("Unknown container: not WebM / Matroska, MP4 or IVF.");
        double demux = total.Elapsed.TotalMilliseconds;
        // Everything the load needs is started here (not awaited: the decode awaits each part): the video's kernels, the longest builds, before the sound's. Measured cold in
        // SpawnGen (RTX 2060, alternating runs of one session, first frames): 81 s for an MP4 with AAC and 108 s for a WebM with Opus, against 82 s and 111 s with every
        // decoder of the warm-up queued at once.
        _ = HoldAsync(source.Codec);
        _ = _sounds.HoldAsync(source.Sound);

        using var pictures = new LoadedPictures(_acc, _rgb) { Limits = Limits };
        var frameMs = new List<double>();
        double kernels = await DecodeAsync(source, pictures, frameMs);
        await pictures.MakeOneSizeAsync();
        LoadedAudio? sound = null;
        double soundKernels = 0, soundMs = 0;
        if (source.Sound != null) (sound, soundKernels, soundMs) = await _sounds.DecodeAsync(source.Sound);
        return new LoadedVideo(pictures.Width, pictures.Height, source.FrameRate, pictures.Frames, sound)
        {
            UndecodedAudio = source.Undecoded,
            DisplaySize = DisplayOf(source, pictures.Width, pictures.Height),
            Rotation = source.Rotation,
            IsCutOff = source.CutOff,
            BitDepth = pictures.BitDepth,
            TransferCharacteristics = pictures.TransferCharacteristics ?? source.Transfer,
            Timings = new LoadTimings(kernels, frameMs, soundKernels, soundMs, demux, total.Elapsed.TotalMilliseconds),
        };
    }

    /// <summary>Every picture the source shows into <paramref name="pictures"/>, each one's time (the read back makes it complete) into <paramref name="frameMs"/>; returns the kernels' time.</summary>
    private async Task<double> DecodeAsync(Source source, LoadedPictures pictures, List<double> frameMs)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await _rgb.EnsureKernelsAsync();
        await HoldAsync(source.Codec);
        double kernels = 0;
        // decode: false for a packet that shows nothing
        async Task EachAsync(Func<byte[], Task<bool>> decode)
        {
            kernels = sw.Elapsed.TotalMilliseconds;
            sw.Restart();
            foreach (byte[] packet in source.Packets)
            {
                if (!await decode(packet)) continue;
                frameMs.Add(sw.Elapsed.TotalMilliseconds);   // since the previous frame: includes packets that show nothing
                sw.Restart();
            }
        }
        switch (source.Codec)
        {
            case Codec.Av1:
            {
                using var dec = new Av1DecoderGpu(_acc) { Limits = Limits };
                await dec.WarmUpAsync();
                await EachAsync(async packet =>
                {
                    if (await dec.DecodePacketOnDeviceAsync(packet) is not { } shown) return false;
                    await pictures.AddAsync(shown.Format, shown.Planes);
                    return true;
                });
                break;
            }
            case Codec.Vp9:
            {
                using var dec = new Vp9DecoderGpu(_acc) { Limits = Limits };
                await dec.WarmUpAsync();
                await EachAsync(async packet =>
                {
                    if (await dec.DecodePacketOnDeviceAsync(packet) is not { } shown) return false;
                    await pictures.AddAsync(shown.Format, shown.Planes);
                    return true;
                });
                await dec.ThrowIfDamagedAsync();   // once for all frames: whether the data of one ended early
                break;
            }
            default:
            {
                using var dec = new Vp8DecoderGpu(_acc) { Limits = Limits };
                await dec.WarmUpAsync();
                await EachAsync(async packet =>
                {
                    if (await dec.DecodePacketOnDeviceAsync(packet) is not { } shown) return false;
                    await pictures.AddAsync(shown.Format, shown.Planes);
                    return true;
                });
                break;
            }
        }
        return kernels;
    }

    private Source OpenMatroska(byte[] file)
    {
        var mkv = new MatroskaContainer(new MemoryStream(file, writable: false)) { Limits = Limits };
        var tracks = mkv.Tracks.ToList();
        var video = tracks.FirstOrDefault(t => t.IsVideo) ?? throw new InvalidDataException("No video track.");
        var codec = video.CodecId switch
        {
            "V_AV1" => Codec.Av1,
            "V_VP9" => Codec.Vp9,
            "V_VP8" => Codec.Vp8,
            _ => throw new NotSupportedException($"Video codec {video.CodecId}: VP8, VP9 and AV1 load."),
        };
        var frames = mkv.Frames.ToList();
        var blocks = frames.Where(f => f.TrackNumber == video.TrackNumber).ToList();
        if (mkv.IsCutOff && blocks.Count == 0) throw new InvalidDataException("The file ends before the film's first whole frame.");
        ulong scaleNs = mkv.SegmentInfo.TimestampScaleNs;
        // the frame rate: the track's DefaultDuration, else the mean spacing of the frames
        double fps = video.DefaultDurationNs is > 0 and var each ? WebMVideoLoaderGpu.RateFromDuration(each) : MeanRate(blocks.Select(b => b.Timestamp).ToList(), 1e9 / scaleNs);
        // AV1's packets start with what the CodecPrivate holds of the stream
        var packets = codec == Codec.Av1 ? Av1Packets.ReadFile(file).ToList() : blocks.Select(b => b.Data).ToList();
        var audio = tracks.FirstOrDefault(t => t.IsAudio);
        if (mkv.IsCutOff && audio != null && !frames.Any(f => f.TrackNumber == audio.TrackNumber)) audio = null;   // the pictures are there, the sound has not begun
        var (sound, undecoded) = audio == null ? default : SoundTrack.FromMatroska(audio, frames.Where(f => f.TrackNumber == audio.TrackNumber).ToList(), scaleNs);
        // VP8 and VP9 carry no transfer characteristics: ffmpeg (ComfyUI's color_space) takes the container's Colour tag
        return new Source(codec, packets, fps, video.ColourTransferCharacteristics is { } tc and <= 255 ? (int)tc : 2, sound, undecoded)
        {
            Display = MatroskaDisplay(video),
            CutOff = mkv.IsCutOff,
            // (degrees counterclockwise there)
            Rotation = video.PoseRoll is { } roll && double.IsFinite(roll) && roll % 90 == 0 ? (int)((360 - roll % 360) % 360) : 0,
        };
    }

    /// <summary>In pixels as the file has it; of an aspect ratio, or centimetres and inches, the shape at the picture's height.</summary>
    private static (int, int)? MatroskaDisplay(MatroskaTrack video)
    {
        double w = video.DisplayWidth ?? video.PixelWidth ?? 0, h = video.DisplayHeight ?? video.PixelHeight ?? 0;
        if (w <= 0 || h <= 0 || w > int.MaxValue || h > int.MaxValue) return null;
        if ((video.DisplayUnit ?? 0) == 0 || video.PixelHeight is not { } height) return ((int)w, (int)h);
        return ((int)Math.Clamp(Math.Round(w * height / h), 1, int.MaxValue), (int)height);
    }

    private static Source OpenMp4(byte[] file)
    {
        var tracks = Mp4Demuxer.Read(file);
        var video = tracks.FirstOrDefault(t => t.Handler == "vide") ?? throw new InvalidDataException("No video track.");
        if (video.IsCutOff && video.Samples.Count == 0) throw new InvalidDataException("The file ends before the film's first whole frame.");
        var codec = video.SampleEntry switch
        {
            "av01" => Codec.Av1,
            "vp09" => Codec.Vp9,
            "vp08" => Codec.Vp8,
            _ => throw new NotSupportedException($"MP4 video '{video.SampleEntry}': VP8, VP9 and AV1 load from MP4."),
        };
        // the average frame rate: frames over the track's duration
        long duration = video.Samples.Sum(s => s.Duration);
        double fps = duration > 0 ? video.Samples.Count * (double)video.Timescale / duration : 0;
        // a VP8 or VP9 sample is one frame or a superframe, as an IVF frame (ISO/IEC 14496-12 + the VP codec ISO binding)
        var packets = codec == Codec.Av1 ? Av1Packets.ReadFile(file).ToList() : video.Samples.Select(s => s.Data).ToList();
        // VP8's and VP9's own headers have no transfer characteristics; ffmpeg takes the vpcC box's (behind its version, flags, profile, level, depth and primaries)
        int transfer = video.SampleEntryBoxes.TryGetValue("vpcC", out var vpcC) && vpcC.Length > 8 && vpcC[0] == 1 ? vpcC[8] : 2;
        var audio = tracks.FirstOrDefault(t => t.Handler == "soun");
        bool cutOff = video.IsCutOff || audio?.IsCutOff == true;
        if (audio is { IsCutOff: true, Samples.Count: 0 }) audio = null;   // the pictures are there, the sound has not begun
        var (sound, undecoded) = audio == null ? default : SoundTrack.FromMp4(audio);
        // the track header's size, unless the pixels' shape (pasp) says something else: that wins, as in ffmpeg
        var size = video.DisplaySize;
        (int, int)? display = size is { Width: > 0, Height: > 0 } ? ((int)Math.Max(1, Math.Round(size.Width)), (int)Math.Max(1, Math.Round(size.Height))) : null;
        if (video.SampleEntryBoxes.TryGetValue("pasp", out var pasp) && pasp.Length >= 8)
        {
            double ratio = System.Buffers.Binary.BinaryPrimitives.ReadUInt32BigEndian(pasp) / (double)System.Buffers.Binary.BinaryPrimitives.ReadUInt32BigEndian(pasp.AsSpan(4));
            double header = size.Width * video.Height / (size.Height * video.Width);
            if (double.IsFinite(ratio) && ratio > 0 && !(Math.Abs(header - ratio) <= 0.01 * ratio)) display = ((int)Math.Clamp(Math.Round(video.Width * ratio), 1, int.MaxValue), video.Height);
        }
        return new Source(codec, packets, fps, transfer, sound, undecoded) { Display = display, Rotation = video.Rotation, CutOff = cutOff };
    }

    private static Source OpenIvf(byte[] file)
    {
        var header = IvfReader.ParseHeader(file);
        var codec = header.FourCc switch
        {
            "AV01" => Codec.Av1,
            "VP90" => Codec.Vp9,
            "VP80" => Codec.Vp8,
            _ => throw new NotSupportedException($"IVF FourCC {header.FourCc}: VP8, VP9 and AV1 load."),
        };
        var frames = IvfReader.EnumerateFrames(file).ToList();
        // The header has the clock of the frames' times. That is the frame rate where every frame takes a tick, as libvpx and libaom write it; ffmpeg copies a WebM's milliseconds.
        double clock = header.TimeScale > 0 ? header.FrameRate / (double)header.TimeScale : 0;
        var times = frames.Select(f => f.Pts).Distinct().ToList();   // a hidden frame may share the time of the next one
        long steps = times.Count - 1, ticks = steps > 0 ? times[^1] - times[0] : 0;
        return new Source(codec, frames.Select(f => f.Data.ToArray()).ToList(), ticks > 0 && ticks != steps ? clock * steps / ticks : clock);
    }

    /// <summary>
    /// The samples (48 kHz) an MP4 Opus track plays: its sample table's durations past the pre-skip (a writer shortens the last
    /// packet's duration to where the sound ends), and no more than its edit list's segment (Encapsulation of Opus in ISO Base Media File
    /// Format, 4.4), whose length counts the movie's ticks, often milliseconds: one that is less than a tick shorter is the same length, rounded. ffmpeg plays the padding
    /// behind the end too. -1: everything the packets decode to.
    /// </summary>
    internal static long Mp4OpusLength(Mp4Track audio, byte[] dOps)
    {
        if (dOps.Length < 4 || audio.Timescale == 0) return -1;
        long preSkip = dOps[2] << 8 | dOps[3];   // dOps: Version, OutputChannelCount, PreSkip (big-endian)
        long length = audio.Samples.Sum(s => s.Duration) * 48000 / audio.Timescale - preSkip;
        var edit = audio.Edits.FirstOrDefault(e => e.MediaTime >= 0);
        if (audio.Edits.Count > 0 && edit.SegmentDuration > 0 && audio.MovieTimescale > 0)
        {
            long segment = (edit.SegmentDuration * 48000 + audio.MovieTimescale / 2) / audio.MovieTimescale;
            if (length - segment >= 48000.0 / audio.MovieTimescale) length = segment;
        }
        return Math.Max(0, length);
    }

    private static double MeanRate(List<long> ticks, double ticksPerSecond)
        => ticks.Count > 1 && ticks[^1] > ticks[0] ? (ticks.Count - 1) * ticksPerSecond / (ticks[^1] - ticks[0]) : 0;

    /// <summary>
    /// An esds box's objectTypeIndication (0x40 MPEG-4 audio, 0x69 and 0x6B MP3 ...; 0 without one) and DecoderSpecificInfo (AAC's AudioSpecificConfig; null without one):
    /// ES_Descriptor (tag 3) / DecoderConfigDescriptor (tag 4) / DecoderSpecificInfo (tag 5), ISO 14496-1 descriptors with expandable sizes.
    /// </summary>
    internal static (int ObjectType, byte[]? Config) DecoderConfig(byte[] esds)
    {
        int p = 4;   // version / flags
        static int Size(byte[] d, ref int p)
        {
            int size = 0;
            for (int i = 0; i < 4 && p < d.Length; i++) { int b = d[p++]; size = size << 7 | (b & 0x7F); if ((b & 0x80) == 0) break; }
            return size;
        }
        if (p >= esds.Length || esds[p++] != 3) return default;
        Size(esds, ref p);
        if (p + 3 > esds.Length) return default;
        int flags = esds[p + 2];
        p += 3;                                   // ES_ID, flags
        if ((flags & 0x80) != 0) p += 2;          // dependsOn_ES_ID
        if ((flags & 0x40) != 0 && p < esds.Length) p += 1 + esds[p];   // URL
        if ((flags & 0x20) != 0) p += 2;          // OCR_ES_Id
        if (p >= esds.Length || esds[p++] != 4) return default;
        Size(esds, ref p);
        if (p >= esds.Length) return default;
        int type = esds[p];
        p += 13;                                  // objectTypeIndication, streamType, bufferSize, max / avg bitrate
        if (p >= esds.Length || esds[p++] != 5) return (type, null);
        int len = Size(esds, ref p);
        return (type, p + len <= esds.Length ? esds.AsSpan(p, len).ToArray() : null);
    }

    /// <summary>The OpusHead (RFC 7845) an MP4 'dOps' box stands for (its fields are big endian, OpusHead's little).</summary>
    internal static byte[] OpusHeadFromDOps(byte[] dOps)
    {
        if (dOps.Length < 11 || dOps[0] != 0) throw new InvalidDataException("MP4: unsupported dOps.");
        int mapping = dOps[10] == 0 ? 0 : 2 + dOps[1];       // streams, stereo streams, one byte a channel
        if (dOps.Length < 11 + mapping) throw new InvalidDataException("MP4: a dOps without its channel mapping.");
        var head = new byte[19 + mapping];
        System.Text.Encoding.ASCII.GetBytes("OpusHead").CopyTo(head, 0);
        head[8] = 1;
        head[9] = dOps[1];                                   // channels
        head[10] = dOps[3]; head[11] = dOps[2];              // pre-skip
        head[12] = dOps[7]; head[13] = dOps[6]; head[14] = dOps[5]; head[15] = dOps[4];   // input sample rate
        head[16] = dOps[9]; head[17] = dOps[8];              // output gain
        head[18] = dOps[10];                                 // channel mapping family
        dOps.AsSpan(11, mapping).CopyTo(head.AsSpan(19));
        return head;
    }
}

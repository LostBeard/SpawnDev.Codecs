// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One call from a video file to what ComfyUI's LoadVideo -> GetVideoComponents gives (RGB float frames, frame rate,
// audio), for the containers and codecs ComfyUI writes: WebM / Matroska (VP9, AV1), MP4 (AV1; plain or fragmented) and
// IVF (VP9, AV1). The container and codec are sniffed from the bytes. WebM with VP9 is WebMVideoLoaderGpu's path
// (bit-exact with ComfyUI); AV1 uses the same YUV -> RGB conversion (Yuv420ToRgb16Gpu: 16-bit RGB, bilinear chroma) with
// the stream's matrix (BT.709 when tagged, else swscale's default BT.601) at 8 or 10 bits: every float equal to ComfyUI's
// LoadVideo on Lore's fixtures (untagged SVT clips, ComfyUI-written BT.709 8 and 10-bit). Other layouts throw until
// ComfyUI's output for them is measured. Audio that does not decode here (AAC in MP4) comes back undecoded for
// SpawnDev.MultiMedia (LoadedVideo.UndecodedAudio).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video;

/// <summary>Loads video files the way ComfyUI's LoadVideo does: WebM / Matroska, MP4 or IVF with VP9 or AV1.</summary>
public sealed class VideoLoaderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Yuv420ToRgb16Gpu _rgb;
    // Kernel holders. ILGPU's kernel caches hold kernels WEAKLY: once a load's decoder is disposed, a collection drops its
    // kernels and the next load builds them again (measured on CUDA: 4.5 - 8 s a load after a 24 s warm-up; minutes in a
    // browser). One warmed instance of each decoder lives as long as the loader, so each load's own decoder (a fresh
    // stream state) finds every kernel in the cache.
    // Held as the BUILD, not the finished decoder: a load that comes while a warm-up is still building joins it (Lore,
    // 2026-12-16: a WebM load during a warm-up built the Opus kernels a second time, 84 s in Chrome on an RTX 2060).
    private Task<Av1DecoderGpu>? _holdAv1;
    private Task<Vp9DecoderGpu>? _holdVp9;
    private Task<OpusDecoderGpu>? _holdOpus;

    /// <summary>Decoders this loader has started to build to hold their kernels (the tests' probe: one of each kind).</summary>
    internal int HeldBuilds { get; private set; }

    /// <summary>
    /// A loader on <paramref name="accelerator"/>. Compiles nothing until the first load (or <see cref="WarmUpAsync"/>); keep
    /// it for the accelerator's lifetime: it holds the kernels it built, so later loads build none. Dispose to release them.
    /// </summary>
    public VideoLoaderGpu(Accelerator accelerator)
    {
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _rgb = new Yuv420ToRgb16Gpu(accelerator);
    }

    /// <summary>
    /// Builds every kernel a load can use (the AV1 and VP9 decoders, the YUV -> RGB converter, the Opus decoder) without
    /// loading anything, so a later <see cref="LoadAsync"/> spends its time decoding: call it ahead of time (in a browser,
    /// while the page is idle). A load that starts meanwhile waits for the kernels it needs and builds none twice. The accelerator keeps the built kernels; <see cref="LoadedVideo.Timings"/> shows what a load
    /// still spent on them.
    /// </summary>
    public async Task WarmUpAsync()
    {
        // One decoder after another, the likeliest first (each builds its pipelines in parallel): built all at once they slow each
        // other down, and a load that came right after waited for kernels it does not use (Chrome: AV1 25 s alone, 32 s beside the
        // others). A load never waits for this order: it starts what it needs itself.
        await Task.WhenAll(_rgb.EnsureKernelsAsync(), HoldAv1Async());
        await HoldOpusAsync();
        await HoldVp9Async();
    }

    /// <summary>
    /// <see cref="WarmUpAsync()"/>, then with <paramref name="everyTool"/> also the AV1 parser with every tool, last: streams with
    /// rare tools (screen recordings, for example) otherwise build it on their first load, in a browser for tens of seconds.
    /// </summary>
    public async Task WarmUpAsync(bool everyTool)
    {
        await WarmUpAsync();
        if (everyTool && _holdAv1 is { } held) await (await held).WarmUpAsync(everyTool: true);
    }

    private Task HoldAv1Async() => Hold(ref _holdAv1, () => new Av1DecoderGpu(_acc), d => d.WarmUpAsync());
    private Task HoldVp9Async() => Hold(ref _holdVp9, () => new Vp9DecoderGpu(_acc), d => d.WarmUpAsync());
    private Task HoldOpusAsync() => Hold(ref _holdOpus, () => new OpusDecoderGpu(_acc, 48000, 2), d => d.WarmUpAsync());

    /// <summary>
    /// Starts everything an AV1 load needs (not awaited: the decode awaits each part): the video's kernels, the longest builds,
    /// before the sound's. Measured cold in SpawnGen (RTX 2060, alternating runs of one session, first frames): 81 s for an MP4 with
    /// AAC and 108 s for a WebM with Opus, against 82 s and 111 s with every decoder of the warm-up queued at once.
    /// </summary>
    private void StartAv1Load(bool opus)
    {
        _ = HoldAv1Async();
        if (opus) _ = HoldOpusAsync();
    }

    /// <summary>The held decoder's build: the running or finished one, or a new one when there is none or the last one failed.</summary>
    private Task Hold<T>(ref Task<T>? held, Func<T> create, Func<T, Task> warmUp) where T : class, IDisposable
    {
        if (held == null || held.IsFaulted || held.IsCanceled)
        {
            HeldBuilds++;
            held = BuildAsync(create, warmUp);
        }
        return held;
    }

    private static async Task<T> BuildAsync<T>(Func<T> create, Func<T, Task> warmUp) where T : class, IDisposable
    {
        var decoder = create();
        try { await warmUp(decoder); }
        catch { decoder.Dispose(); throw; }
        return decoder;
    }

    /// <summary>Disposes a held decoder, after its build when that is still running (a failed build disposed its own).</summary>
    private static async Task ReleaseAsync<T>(Task<T>? held) where T : class, IDisposable
    {
        if (held == null) return;
        T decoder;
        try { decoder = await held; }
        catch { return; }
        decoder.Dispose();
    }

    /// <summary>Releases the decoders that keep the kernels built.</summary>
    public void Dispose()
    {
        // finished builds are released before this returns, a running one when it ends
        _ = ReleaseAsync(_holdAv1); _holdAv1 = null;
        _ = ReleaseAsync(_holdVp9); _holdVp9 = null;
        _ = ReleaseAsync(_holdOpus); _holdOpus = null;
    }

    private enum Kind { Matroska, Mp4, Ivf }

    private static Kind Sniff(byte[] file)
    {
        if (file.Length >= 4 && file[0] == 0x1A && file[1] == 0x45 && file[2] == 0xDF && file[3] == 0xA3) return Kind.Matroska;
        if (file.Length >= 8 && file[4] == (byte)'f' && file[5] == (byte)'t' && file[6] == (byte)'y' && file[7] == (byte)'p') return Kind.Mp4;
        if (file.Length >= 4 && file[0] == (byte)'D' && file[1] == (byte)'K' && file[2] == (byte)'I' && file[3] == (byte)'F') return Kind.Ivf;
        throw new NotSupportedException("Unknown container: not WebM / Matroska, MP4 or IVF.");
    }

    /// <summary>Decode <paramref name="file"/>: frames as H x W x 3 floats in [0, 1], the frame rate, the first audio track.</summary>
    public async Task<LoadedVideo> LoadAsync(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var total = System.Diagnostics.Stopwatch.StartNew();
        var t = new TimingSink();
        var v = await LoadCoreAsync(file, t);
        return v.Timings == null && t.Used ? v with { Timings = t.Finish(total.Elapsed.TotalMilliseconds) } : v;
    }

    /// <summary>Stage times of one load (host stopwatches; the frame read backs make them complete).</summary>
    private sealed class TimingSink
    {
        public bool Used;
        public double VideoKernels, AudioKernels, Audio, Demux;
        public readonly List<double> Frames = new();
        public LoadTimings Finish(double total) => new(VideoKernels, Frames, AudioKernels, Audio, Demux, total);
    }

    private async Task<LoadedVideo> LoadCoreAsync(byte[] file, TimingSink t)
    {
        var demux = System.Diagnostics.Stopwatch.StartNew();
        switch (Sniff(file))
        {
            case Kind.Matroska:
            {
                var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
                var tracks = mkv.Tracks.ToList();
                var video = tracks.FirstOrDefault(t => t.IsVideo) ?? throw new InvalidDataException("No video track.");
                if (video.CodecId == "V_VP9")
                {
                    await Task.WhenAll(HoldVp9Async(), tracks.Any(tr => tr.IsAudio) ? HoldOpusAsync() : Task.CompletedTask);
                    return await new WebMVideoLoaderGpu(_acc).LoadAsync(file);
                }
                t.Used = true;
                if (video.CodecId != "V_AV1") throw new NotSupportedException($"Video codec {video.CodecId}: VP9 and AV1 load.");
                StartAv1Load(opus: tracks.FirstOrDefault(tr => tr.IsAudio)?.CodecId == "A_OPUS");
                var frames = mkv.Frames.ToList();
                double fps = video.DefaultDurationNs is > 0 and var dd
                    ? WebMVideoLoaderGpu.RateFromDuration(dd)
                    : MeanRate(frames.Where(f => f.TrackNumber == video.TrackNumber).Select(f => (long)f.Timestamp).ToList(),
                        1e9 / mkv.SegmentInfo.TimestampScaleNs);
                var packets = Av1Packets.ReadFile(file).ToList();
                t.Demux = demux.Elapsed.TotalMilliseconds;
                var (w, h, pictures, bits, transfer) = await DecodeAv1Async(packets, t);
                LoadedAudio? sound = null;
                var audio = tracks.FirstOrDefault(t => t.IsAudio);
                if (audio != null)
                {
                    if (audio.CodecId != "A_OPUS") throw new NotSupportedException($"Audio codec {audio.CodecId}: only Opus so far.");
                    var blocks = frames.Where(f => f.TrackNumber == audio.TrackNumber).ToList();
                    long discardEnd = 0;
                    foreach (var b in blocks)
                        if (b.DiscardPaddingNs is > 0 and var ns) discardEnd = (ns * 48000 + 500_000_000) / 1_000_000_000;
                    sound = await DecodeOpusAsync(audio.CodecPrivate, blocks.Select(b => b.Data), discardEnd, t);
                }
                return new LoadedVideo(w, h, fps, pictures, sound) { BitDepth = bits, TransferCharacteristics = transfer };
            }
            case Kind.Mp4:
            {
                t.Used = true;
                var tracks = Mp4Demuxer.Read(file);
                var video = tracks.FirstOrDefault(t => t.Handler == "vide") ?? throw new InvalidDataException("No video track.");
                bool vp9 = video.SampleEntry == "vp09";
                if (!vp9 && video.SampleEntry != "av01") throw new NotSupportedException($"MP4 video '{video.SampleEntry}': AV1 and VP9 load from MP4.");
                bool opus = tracks.FirstOrDefault(tr => tr.Handler == "soun")?.SampleEntry == "Opus";
                if (vp9) { _ = HoldVp9Async(); if (opus) _ = HoldOpusAsync(); }
                else StartAv1Load(opus);
                // the average frame rate: frames over the track's duration
                long total = video.Samples.Sum(s => s.Duration);
                double fps = total > 0 ? video.Samples.Count * (double)video.Timescale / total : 0;
                int w, h, bits = 8, transfer = 2;   // VP9: 8 bits, transfer unspecified (LoadedVideo's defaults)
                List<float[]> pictures;
                if (vp9)
                {
                    // a VP9 sample is one frame or a superframe, as an IVF frame (ISO/IEC 14496-12 + the VP9 codec ISO binding)
                    t.Demux = demux.Elapsed.TotalMilliseconds;
                    (w, h, pictures) = await DecodeVp9Async(video.Samples.Select(s => s.Data), t);
                }
                else
                {
                    var packets = Av1Packets.ReadFile(file).ToList();
                    t.Demux = demux.Elapsed.TotalMilliseconds;
                    (w, h, pictures, bits, transfer) = await DecodeAv1Async(packets, t);
                }
                LoadedAudio? sound = null;
                UndecodedAudio? undecoded = null;
                var audio = tracks.FirstOrDefault(t => t.Handler == "soun");
                if (audio != null)
                {
                    if (audio.SampleEntry == "Opus" && audio.SampleEntryBoxes.TryGetValue("dOps", out var dOps))
                        sound = await DecodeOpusAsync(OpusHeadFromDOps(dOps), audio.Samples.Select(s => s.Data), 0, t, Mp4OpusLength(audio, dOps));
                    else
                    {
                        // not a Codecs codec (ComfyUI writes AAC into MP4): handed over undecoded, with the encoder delay
                        // (the first non-empty edit's media time) and each packet's presentation time
                        long priming = audio.Edits.FirstOrDefault(e => e.MediaTime >= 0).MediaTime;
                        byte[]? config = audio.SampleEntryBoxes.TryGetValue("esds", out var esds) ? AudioSpecificConfig(esds) : null;
                        undecoded = new UndecodedAudio(audio.SampleEntry, config, audio.SampleRate, audio.Channels, audio.Timescale, priming,
                            audio.Samples.Select(s => new UndecodedAudioPacket(s.Data, s.DecodeTime - priming, s.Duration)).ToList());
                    }
                }
                return new LoadedVideo(w, h, fps, pictures, sound) { UndecodedAudio = undecoded, BitDepth = bits, TransferCharacteristics = transfer };
            }
            default:
            {
                t.Used = true;
                var header = IvfReader.ParseHeader(file);
                double fps = header.TimeScale > 0 ? header.FrameRate / (double)header.TimeScale : 0;
                if (header.FourCc == "VP90")
                {
                    var vpackets = Vp9Packets.ReadFile(file).ToList();
                    t.Demux = demux.Elapsed.TotalMilliseconds;
                    var (vw, vh, vpics) = await DecodeVp9Async(vpackets, t);
                    return new LoadedVideo(vw, vh, fps, vpics, null);
                }
                if (header.FourCc != "AV01") throw new NotSupportedException($"IVF FourCC {header.FourCc}: VP9 and AV1 load.");
                var packets = Av1Packets.ReadFile(file).ToList();
                t.Demux = demux.Elapsed.TotalMilliseconds;
                var (w, h, pictures, bits, transfer) = await DecodeAv1Async(packets, t);
                return new LoadedVideo(w, h, fps, pictures, null) { BitDepth = bits, TransferCharacteristics = transfer };
            }
        }
    }

    /// <summary>
    /// The samples (48 kHz) an MP4 Opus track plays: its sample table's durations past the pre-skip (a writer shortens the last
    /// packet's duration to where the sound ends), and no more than its edit list's segment (Encapsulation of Opus in ISO Base Media File
    /// Format, 4.4). -1: everything the packets decode to.
    /// </summary>
    internal static long Mp4OpusLength(Mp4Track audio, byte[] dOps)
    {
        if (dOps.Length < 4 || audio.Timescale == 0) return -1;
        long preSkip = dOps[2] << 8 | dOps[3];   // dOps: Version, OutputChannelCount, PreSkip (big-endian)
        long length = audio.Samples.Sum(s => s.Duration) * 48000 / audio.Timescale - preSkip;
        var edit = audio.Edits.FirstOrDefault(e => e.MediaTime >= 0);
        if (audio.Edits.Count > 0 && edit.SegmentDuration > 0 && audio.MovieTimescale > 0)
            length = Math.Min(length, (edit.SegmentDuration * 48000 + audio.MovieTimescale / 2) / audio.MovieTimescale);
        return Math.Max(0, length);
    }

    private static double MeanRate(List<long> ticks, double ticksPerSecond)
        => ticks.Count > 1 && ticks[^1] > ticks[0] ? (ticks.Count - 1) * ticksPerSecond / (ticks[^1] - ticks[0]) : 0;

    /// <summary>
    /// The DecoderSpecificInfo (the AAC AudioSpecificConfig) of an esds box: ES_Descriptor (tag 3) / DecoderConfigDescriptor
    /// (tag 4) / DecoderSpecificInfo (tag 5), ISO 14496-1 descriptors with expandable sizes. Null when there is none.
    /// </summary>
    internal static byte[]? AudioSpecificConfig(byte[] esds)
    {
        int p = 4;   // version / flags
        static int Size(byte[] d, ref int p)
        {
            int size = 0;
            for (int i = 0; i < 4 && p < d.Length; i++) { int b = d[p++]; size = size << 7 | (b & 0x7F); if ((b & 0x80) == 0) break; }
            return size;
        }
        if (p >= esds.Length || esds[p++] != 3) return null;
        Size(esds, ref p);
        int flags = esds[p + 2];
        p += 3;                                   // ES_ID, flags
        if ((flags & 0x80) != 0) p += 2;          // dependsOn_ES_ID
        if ((flags & 0x40) != 0) p += 1 + esds[p];   // URL
        if ((flags & 0x20) != 0) p += 2;          // OCR_ES_Id
        if (p >= esds.Length || esds[p++] != 4) return null;
        Size(esds, ref p);
        p += 13;                                  // objectTypeIndication, streamType, bufferSize, max / avg bitrate
        if (p >= esds.Length || esds[p++] != 5) return null;
        int len = Size(esds, ref p);
        return p + len <= esds.Length ? esds.AsSpan(p, len).ToArray() : null;
    }

    /// <summary>The 19-byte OpusHead (RFC 7845) an MP4 'dOps' box stands for (its fields are big endian, OpusHead's little).</summary>
    private static byte[] OpusHeadFromDOps(byte[] dOps)
    {
        if (dOps.Length < 11 || dOps[0] != 0) throw new InvalidDataException("MP4: unsupported dOps.");
        var head = new byte[19];
        System.Text.Encoding.ASCII.GetBytes("OpusHead").CopyTo(head, 0);
        head[8] = 1;
        head[9] = dOps[1];                                   // channels
        head[10] = dOps[3]; head[11] = dOps[2];              // pre-skip
        head[12] = dOps[7]; head[13] = dOps[6]; head[14] = dOps[5]; head[15] = dOps[4];   // input sample rate
        head[16] = dOps[9]; head[17] = dOps[8];              // output gain
        head[18] = dOps[10];                                 // channel mapping family
        return head;
    }

    /// <summary>Every AV1 picture of <paramref name="packets"/> as RGB floats (8-bit 4:2:0).</summary>
    private async Task<(int Width, int Height, List<float[]> Frames, int BitDepth, int Transfer)> DecodeAv1Async(IEnumerable<byte[]> packets, TimingSink t)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await _rgb.EnsureKernelsAsync();
        await HoldAv1Async();
        var pictures = new List<float[]>();
        int width = 0, height = 0, bitDepth = 8, transfer = 2;
        using var dec = new Av1DecoderGpu(_acc);
        await dec.WarmUpAsync();
        t.VideoKernels = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        MemoryBuffer1D<byte, Stride1D.Dense>? planes = null;
        MemoryBuffer1D<float, Stride1D.Dense>? rgb = null;
        try
        {
            foreach (byte[] packet in packets)
            {
                // the largest picture a frame header can describe is known only after parsing it: size the buffer for
                // 4096 x 2304 4:2:0 8-bit first and grow when a picture needs more (the decoder says how much)
                // 4096 x 2304 4:2:0 at 16-bit samples; a larger picture fails in the decoder with a clear message
                planes ??= _acc.Allocate1D<byte>(4096L * 2304 * 3);
                var format = await dec.DecodePacketAsync(packet, planes.View);
                if (format is not { } f) continue;
                if ((f.BitDepth != 8 && f.BitDepth != 10) || f.SubsamplingX != 1 || f.SubsamplingY != 1 || f.Monochrome || f.FullRange)
                    throw new NotSupportedException($"AV1 {f.BitDepth}-bit {(f.Monochrome ? "monochrome" : $"subsampling {f.SubsamplingX}/{f.SubsamplingY}")}" +
                        $"{(f.FullRange ? " full range" : "")}: 8 and 10-bit 4:2:0 studio range load (ComfyUI's conversion of the others is not measured yet).");
                // the matrix swscale uses: the stream's tag, else its default BT.601 (matched with ComfyUI: untagged SVT clips,
                // BT.709-tagged ComfyUI files)
                Yuv420Matrix matrix = f.MatrixCoefficients switch
                {
                    1 => Yuv420Matrix.Bt709,
                    2 or 5 or 6 => Yuv420Matrix.Bt601,
                    _ => throw new NotSupportedException($"AV1 matrix_coefficients {f.MatrixCoefficients}: BT.601 and BT.709 load so far."),
                };
                width = f.Width; height = f.Height; bitDepth = f.BitDepth; transfer = f.TransferCharacteristics;
                long values = (long)f.Width * f.Height * 3;
                if (rgb == null || rgb.Length < values) { rgb?.Dispose(); rgb = _acc.Allocate1D<float>(values); }
                _rgb.ConvertToFloat(planes.View, f.Width, f.Height, rgb.View, matrix, f.BitDepth);
                pictures.Add(await rgb.View.SubView(0, values).CopyToHostAsync());
                t.Frames.Add(sw.Elapsed.TotalMilliseconds);   // since the previous frame: includes packets that show nothing
                sw.Restart();
            }
        }
        finally { planes?.Dispose(); rgb?.Dispose(); }
        return (width, height, pictures, bitDepth, transfer);
    }

    /// <summary>Every VP9 picture of <paramref name="packets"/> as RGB floats (8-bit 4:2:0), as WebMVideoLoaderGpu.</summary>
    private async Task<(int Width, int Height, List<float[]> Frames)> DecodeVp9Async(IEnumerable<byte[]> packets, TimingSink t)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await _rgb.EnsureKernelsAsync();
        await HoldVp9Async();
        var pictures = new List<float[]>();
        int width = 0, height = 0;
        using var dec = new Vp9DecoderGpu(_acc);
        await dec.WarmUpAsync();
        t.VideoKernels = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        MemoryBuffer1D<byte, Stride1D.Dense>? planes = null;
        MemoryBuffer1D<float, Stride1D.Dense>? rgb = null;
        try
        {
            foreach (byte[] packet in packets)
            {
                planes ??= _acc.Allocate1D<byte>(4096L * 2304 * 3 / 2);
                var format = await dec.DecodePacketAsync(packet, planes.View);
                if (format is not { } f) continue;
                if (f.BitDepth != 8 || f.SubsamplingX != 1 || f.SubsamplingY != 1)
                    throw new NotSupportedException("Only 8-bit 4:2:0 VP9 loads so far.");
                width = f.Width; height = f.Height;
                long values = (long)f.Width * f.Height * 3;
                if (rgb == null || rgb.Length < values) { rgb?.Dispose(); rgb = _acc.Allocate1D<float>(values); }
                _rgb.ConvertToFloat(planes.View, f.Width, f.Height, rgb.View);
                pictures.Add(await rgb.View.SubView(0, values).CopyToHostAsync());
                t.Frames.Add(sw.Elapsed.TotalMilliseconds);
                sw.Restart();
            }
        }
        finally { planes?.Dispose(); rgb?.Dispose(); }
        return (width, height, pictures);
    }

    /// <summary>An Opus track: decoded at 48 kHz, the pre-skip and <paramref name="discardEnd"/> trailing samples trimmed.</summary>
    private async Task<LoadedAudio> DecodeOpusAsync(byte[]? head, IEnumerable<byte[]> packets, long discardEnd, TimingSink t, long length = -1)
    {
        if (head == null || head.Length < 19 || System.Text.Encoding.ASCII.GetString(head, 0, 8) != "OpusHead")
            throw new InvalidDataException("Opus track without an OpusHead.");
        int channels = head[9];
        int preSkip = head[10] | head[11] << 8;
        if (head[18] != 0 || channels < 1 || channels > 2) throw new NotSupportedException("Opus with more than 2 channels (mapping family > 0).");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await HoldOpusAsync();
        using var dec = new OpusDecoderGpu(_acc, 48000, channels);
        await dec.WarmUpAsync();
        t.AudioKernels = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        var pcm = new List<float>();
        foreach (var p in packets) pcm.AddRange(await dec.DecodePacketAsync(p));
        t.Audio = sw.Elapsed.TotalMilliseconds;
        long total = pcm.Count / channels;
        long keep = Math.Max(0, total - preSkip - discardEnd);
        if (length >= 0) keep = Math.Min(keep, length);
        return new LoadedAudio(48000, channels, pcm.GetRange(preSkip * channels, (int)keep * channels).ToArray());
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// MP4 (ISO BMFF) muxer for AV1, VP9 and VP8 video and Opus, FLAC and MP3 audio: frames packets an encoder already produced into a caller's Stream.
// Written from the public specifications (ISO/IEC 14496-12, the AV1 ISOBMFF binding, Opus in ISOBMFF) and the layout the
// ffmpeg command line tool writes with -fflags +bitexact, observed as a black box on the fixtures in
// SpawnDev.Codecs.Demo.Shared/TestData/Mp4Mux (scripts/video/make_mp4_mux_fixtures.py). Host-side container work only.
//
// Layout: ftyp (isom, minor 0x200; isom, av01 when a track is AV1, iso2, mp41), free (8), mdat, then moov: mvhd (ms, or MovieTimescale),
// (the av01 sample entry carries av1C, pasp and btrt; vp09 carries vpcC (level from the VP9 level table) and btrt)
// one trak per track (tkhd, edts/elst, mdia: mdhd, hdlr, minf: vmhd / smhd, dinf/dref, stbl: stsd, stts, stss when not
// every sample is a sync sample, stsc, stsz, stco (co64 past 4 GiB), and for Opus sgpd + sbgp 'roll'), udta/meta.
// Packets go into mdat in decode-time order across tracks (ties: the lower track); each run of one track's packets is a
// chunk. btrt: buffer 0, max = avg = floor(bits * timescale / media duration). Opus: timescale 48000, the pre-skip as
// negative decode times and the edit list's media time; roll distance -(80 ms / packet duration), the first packets
// that cannot pre-roll in sample group 0. FLAC and MP3 (sample entries fLaC with dfLa, mp4a with esds): the sample rate as
// timescale, MP3's delay as negative decode times too.
// Payloads by reference (internal, WriteFrameExternal): a packet's payload may be a host prefix plus bytes that stay in an
// accelerator buffer; the output must then be a seekable IExternalPayloadSink (DeviceFileLayout), and the file is
// identical to the one the same bytes written as a span give.

using System.Buffers.Binary;
using System.Text;
using SpawnDev.Codecs.Container;

namespace SpawnDev.Codecs.Container.Mp4;

/// <summary>An AV1 video track for <see cref="Mp4Writer"/>.</summary>
public sealed record Mp4Av1Track
{
    /// <summary>The AV1CodecConfigurationRecord (av1C body: marker / version byte onwards, config OBUs included).</summary>
    public required byte[] Av1C { get; init; }
    /// <summary>The colours to name in the sample entry (a colr box; matrix 0, R, G and B themselves, is of full range, the others of studio range), as the stream itself may. Null: none.</summary>
    public SpawnDev.Codecs.Video.VideoColors? Colors { get; init; }
    /// <summary>Picture width.</summary>
    public required int Width { get; init; }
    /// <summary>Picture height.</summary>
    public required int Height { get; init; }
    /// <summary>Media timescale (ticks per second); <see cref="Mp4Writer.VideoTimescale"/> gives ffmpeg's choice.</summary>
    public required int Timescale { get; init; }
    /// <summary>Pixel aspect ratio (pasp: horizontal spacing, vertical spacing).</summary>
    public (int H, int V) PixelAspect { get; init; } = (1, 1);
    /// <summary>The size to show the picture at, for the track header (tkhd): needed when it is not just the picture's height and the width by <see cref="PixelAspect"/> (null: that).</summary>
    public (int Width, int Height)? DisplaySize { get; init; }
}

/// <summary>
/// A VP9 video track for <see cref="Mp4Writer"/> (vp09 sample entry with a vpcC record, VP Codec ISO media file
/// format binding). Defaults: profile 0, 8-bit, 4:2:0 (chroma subsampling code 1), limited range, colour unspecified.
/// </summary>
public sealed record Mp4Vp9Track
{
    /// <summary>Picture width.</summary>
    public required int Width { get; init; }
    /// <summary>Picture height.</summary>
    public required int Height { get; init; }
    /// <summary>Media timescale (ticks per second); <see cref="Mp4Writer.VideoTimescale"/> gives ffmpeg's choice.</summary>
    public required int Timescale { get; init; }
    /// <summary>VP9 profile (0..3); for a VP8 track the stream's version (0..3).</summary>
    public int Profile { get; init; }
    /// <summary>The sample entry: "vp09", or "vp08" for a VP8 track (the same vpcC record: VP Codec ISO media file format binding).</summary>
    public string SampleEntry { get; init; } = "vp09";
    /// <summary>Level times 10 (10 = 1.0, 21 = 2.1); null: from the picture size and frame rate, as ffmpeg does.</summary>
    public int? Level { get; init; }
    /// <summary>Bits per sample.</summary>
    public int BitDepth { get; init; } = 8;
    /// <summary>vpcC chroma subsampling code (0: 4:2:0 vertical, 1: 4:2:0 colocated, 2: 4:2:2, 3: 4:4:4).</summary>
    public int ChromaSubsampling { get; init; } = 1;
    /// <summary>Full range video.</summary>
    public bool FullRange { get; init; }
    /// <summary>ISO/IEC 23091-2 colour primaries (2 = unspecified).</summary>
    public int ColourPrimaries { get; init; } = 2;
    /// <summary>ISO/IEC 23091-2 transfer characteristics (2 = unspecified).</summary>
    public int TransferCharacteristics { get; init; } = 2;
    /// <summary>ISO/IEC 23091-2 matrix coefficients (2 = unspecified).</summary>
    public int MatrixCoefficients { get; init; } = 2;
    /// <summary>Pixel aspect ratio (horizontal spacing, vertical spacing): a pasp box when it is not 1:1.</summary>
    public (int H, int V) PixelAspect { get; init; } = (1, 1);
    /// <summary>The size to show the picture at, for the track header (tkhd): needed when it is not just the picture's height and the width by <see cref="PixelAspect"/> (null: that).</summary>
    public (int Width, int Height)? DisplaySize { get; init; }
}

/// <summary>An Opus audio track for <see cref="Mp4Writer"/> (timescale 48000).</summary>
public sealed record Mp4OpusTrack
{
    /// <summary>The OpusHead (RFC 7845 identification header, 19+ bytes): channels, pre-skip, input rate, gain, mapping.</summary>
    public required byte[] OpusHead { get; init; }
}

/// <summary>A FLAC audio track for <see cref="Mp4Writer"/> (timescale: the sample rate; a frame is a packet).</summary>
public sealed record Mp4FlacTrack
{
    /// <summary>The 34 bytes of the STREAMINFO metadata block (RFC 9639, 8.2): sample rate, channels, bits per sample.</summary>
    public required byte[] StreamInfo { get; init; }
}

/// <summary>An MP3 audio track for <see cref="Mp4Writer"/> (timescale: the sample rate; a frame is a packet, without a Xing or Info frame).</summary>
public sealed record Mp4Mp3Track
{
    /// <summary>Samples per second.</summary>
    public required int SampleRate { get; init; }
    /// <summary>One or two channels.</summary>
    public required int Channels { get; init; }
}

/// <summary>Writes a video and a sound track into an MP4 file (see the file header for the layout).</summary>
public sealed class Mp4Writer : IDisposable
{
    private sealed class Track
    {
        public Mp4Av1Track? Video;
        public Mp4Vp9Track? Vp9;
        public Mp4OpusTrack? Audio;
        public Mp4FlacTrack? Flac;
        public Mp4Mp3Track? Mp3;
        public bool IsVideo => Video != null || Vp9 != null;
        public int Width => Video?.Width ?? Vp9!.Width;
        public (int H, int V) PixelAspect => Video?.PixelAspect ?? Vp9!.PixelAspect;
        public (int Width, int Height)? DisplaySize => Video != null ? Video.DisplaySize : Vp9!.DisplaySize;
        public int Height => Video?.Height ?? Vp9!.Height;
        public int Timescale;
        public readonly Queue<(byte[] Data, long ExtSource, int ExtLength, long Dts, long Duration, bool Key)> Pending = new();
        public readonly List<int> Sizes = new();
        public readonly List<long> Durations = new();
        public readonly List<int> Sync = new();          // 1-based sample numbers of sync samples
        public readonly List<long> ChunkOffsets = new();
        public readonly List<int> ChunkSamples = new();
        public long FirstDts = long.MinValue;
        public long Bytes;
        public bool AllSync = true;
    }

    private readonly Stream _out;
    private readonly bool _leaveOpen;
    private readonly List<Track> _tracks = new();
    private readonly MemoryStream? _mdatBuffer;   // a stream that cannot seek: mdat is buffered
    private bool _started, _finished;
    private long _mdatStart, _mdatLength;
    private int _lastTrack = -1;

    /// <summary>
    /// The movie's ticks per second: the unit in which the header and the edit lists give the tracks' lengths. 1000 as in ffmpeg's files; a track of 9000 samples at 22050 Hz is 408 ms then,
    /// and a player that follows the edit list leaves out its last four samples. With the sound's sample rate every sample plays. A film too long for 32 bits of these ticks (a day at
    /// 48000) gets milliseconds.
    /// </summary>
    public int MovieTimescale { get; init; } = 1000;

    /// <summary>A writer onto <paramref name="output"/> (any stream; a non-seekable one buffers the media data).</summary>
    public Mp4Writer(Stream output, bool leaveOpen = false)
    {
        _out = output ?? throw new ArgumentNullException(nameof(output));
        _leaveOpen = leaveOpen;
        if (!output.CanSeek) _mdatBuffer = new MemoryStream();
    }

    /// <summary>
    /// The video timescale ffmpeg picks for a frame rate num / den: den-based ticks (num when the rate is whole)... in
    /// ffmpeg's terms the stream time base 1 / rateNum scaled by the smallest power of two that reaches 10000
    /// (10 fps: 10240, 24: 12288, 16: 16384, 30000/1001: 30000).
    /// </summary>
    public static int VideoTimescale(int rateNum, int rateDen)
    {
        if (rateNum <= 0 || rateDen <= 0) throw new ArgumentOutOfRangeException(nameof(rateNum));
        long ts = rateNum;
        while (ts < 10000) ts <<= 1;
        return (int)ts;
    }

    /// <summary>Add an AV1 track; returns its track number (1-based, file order).</summary>
    public int AddVideoTrack(Mp4Av1Track track)
    {
        ArgumentNullException.ThrowIfNull(track);
        if (_started) throw new InvalidOperationException("Add every track before the first frame.");
        if (track.Width <= 0 || track.Height <= 0 || track.Width > 65535 || track.Height > 65535) throw new ArgumentOutOfRangeException(nameof(track));
        if (track.Timescale <= 0) throw new ArgumentOutOfRangeException(nameof(track), "Timescale must be positive.");
        _tracks.Add(new Track { Video = track, Timescale = track.Timescale });
        return _tracks.Count;
    }

    /// <summary>Add a VP9 track; returns its track number (1-based, file order).</summary>
    public int AddVideoTrack(Mp4Vp9Track track)
    {
        ArgumentNullException.ThrowIfNull(track);
        if (_started) throw new InvalidOperationException("Add every track before the first frame.");
        if (track.Width <= 0 || track.Height <= 0 || track.Width > 65535 || track.Height > 65535) throw new ArgumentOutOfRangeException(nameof(track));
        if (track.Timescale <= 0) throw new ArgumentOutOfRangeException(nameof(track), "Timescale must be positive.");
        _tracks.Add(new Track { Vp9 = track, Timescale = track.Timescale });
        return _tracks.Count;
    }

    /// <summary>
    /// The VP9 level (times 10) of a stream: the lowest level of the public VP9 level table whose maximum picture size
    /// and luma sample rate hold <paramref name="width"/> x <paramref name="height"/> at <paramref name="framesPerSecond"/>
    /// (ffmpeg's vpcC level on the fixtures: 64x48@24 10, 360p30 21, 720p30 31, 1080p30 40).
    /// </summary>
    public static int Vp9Level(int width, int height, double framesPerSecond)
    {
        long size = (long)width * height;
        double rate = size * framesPerSecond;
        foreach (var (level, maxSize, maxRate) in Vp9Levels)
            if (size <= maxSize && rate <= maxRate) return level;
        return 62;
    }

    private static readonly (int Level, long MaxSize, double MaxRate)[] Vp9Levels =
    {
        (10, 36864, 829440), (11, 73728, 2764800), (20, 122880, 4608000), (21, 245760, 9216000), (30, 552960, 20736000),
        (31, 983040, 36864000), (40, 2228224, 83558400), (41, 2228224, 160432128), (50, 8912896, 311951360),
        (51, 8912896, 588251136), (52, 8912896, 1176502272), (60, 35651584, 1176502272), (61, 35651584, 2353004544),
        (62, 35651584, 4706009088),
    };

    /// <summary>Add an Opus track; returns its track number (1-based, file order).</summary>
    public int AddAudioTrack(Mp4OpusTrack track)
    {
        ArgumentNullException.ThrowIfNull(track);
        if (_started) throw new InvalidOperationException("Add every track before the first frame.");
        var h = track.OpusHead;
        if (h == null || h.Length < 19 || Encoding.ASCII.GetString(h, 0, 8) != "OpusHead") throw new ArgumentException("Not an OpusHead.", nameof(track));
        if (h[18] == 3) throw new NotSupportedException("MP4 has no place for an Opus track with a demixing matrix (channel mapping family 3); WebM and Matroska do.");
        if (h[18] != 0 && h.Length < 21 + h[9]) throw new ArgumentException("OpusHead channel mapping table missing.", nameof(track));
        _tracks.Add(new Track { Audio = track, Timescale = 48000 });
        return _tracks.Count;
    }

    /// <summary>Add a FLAC track; returns its track number (1-based, file order).</summary>
    public int AddAudioTrack(Mp4FlacTrack track)
    {
        ArgumentNullException.ThrowIfNull(track);
        if (_started) throw new InvalidOperationException("Add every track before the first frame.");
        if (track.StreamInfo is not { Length: 34 }) throw new ArgumentException("A STREAMINFO is 34 bytes.", nameof(track));
        int rate = FlacFormat(track.StreamInfo).Rate;
        if (rate == 0) throw new ArgumentException("The STREAMINFO has no sample rate.", nameof(track));
        _tracks.Add(new Track { Flac = track, Timescale = rate });
        return _tracks.Count;
    }

    /// <summary>Add an MP3 track; returns its track number (1-based, file order).</summary>
    public int AddAudioTrack(Mp4Mp3Track track)
    {
        ArgumentNullException.ThrowIfNull(track);
        if (_started) throw new InvalidOperationException("Add every track before the first frame.");
        if (track.SampleRate is < 8000 or > 48000) throw new ArgumentOutOfRangeException(nameof(track), "MP3 has 8000 to 48000 Hz.");
        if (track.Channels is < 1 or > 2) throw new ArgumentOutOfRangeException(nameof(track), "MP3 has one or two channels.");
        _tracks.Add(new Track { Mp3 = track, Timescale = track.SampleRate });
        return _tracks.Count;
    }

    private static (int Rate, int Channels, int Bits) FlacFormat(byte[] s) =>
        (s[10] << 12 | s[11] << 4 | s[12] >> 4, (s[12] >> 1 & 7) + 1, ((s[12] & 1) << 4 | s[13] >> 4) + 1);

    /// <summary>
    /// Queue one packet of <paramref name="track"/>: decode time and duration in the track's timescale (Opus: 48 kHz
    /// samples, the first packet at -pre-skip; MP3: at minus the delay), <paramref name="key"/> when it is a sync sample. Packets of one track
    /// must come in decode order; tracks may be interleaved any way (the writer orders them by decode time).
    /// </summary>
    public void WriteFrame(int track, ReadOnlySpan<byte> data, long dts, long duration, bool key)
    {
        if (_finished) throw new InvalidOperationException("Finish was called.");
        if (track < 1 || track > _tracks.Count) throw new ArgumentOutOfRangeException(nameof(track));
        if (duration < 0) throw new ArgumentOutOfRangeException(nameof(duration));
        if (!_started) Start();
        _tracks[track - 1].Pending.Enqueue((data.ToArray(), 0, 0, dts, duration, key));
        while (_tracks.All(t => t.Pending.Count > 0)) Emit(Next());
    }

    /// <summary>
    /// As <see cref="WriteFrame"/> for a payload of <paramref name="prefix"/> followed by <paramref name="externalLength"/>
    /// bytes held by reference at <paramref name="externalSource"/> (the output must be a seekable
    /// <see cref="IExternalPayloadSink"/>: media data goes straight to it).
    /// </summary>
    internal void WriteFrameExternal(int track, ReadOnlySpan<byte> prefix, long externalSource, int externalLength, long dts, long duration, bool key)
    {
        if (_finished) throw new InvalidOperationException("Finish was called.");
        if (track < 1 || track > _tracks.Count) throw new ArgumentOutOfRangeException(nameof(track));
        if (duration < 0) throw new ArgumentOutOfRangeException(nameof(duration));
        ArgumentOutOfRangeException.ThrowIfNegative(externalLength);
        if (externalLength > 0 && (_mdatBuffer != null || _out is not IExternalPayloadSink))
            throw new InvalidOperationException("A payload held by reference needs a seekable output that takes one (IExternalPayloadSink).");
        if (!_started) Start();
        _tracks[track - 1].Pending.Enqueue((prefix.ToArray(), externalSource, externalLength, dts, duration, key));
        while (_tracks.All(t => t.Pending.Count > 0)) Emit(Next());
    }

    private int Next()
    {
        int best = -1;
        for (int i = 0; i < _tracks.Count; i++)
        {
            if (_tracks[i].Pending.Count == 0) continue;
            if (best < 0 || Earlier(i, best)) best = i;
        }
        return best;
    }

    /// <summary>Track a's next packet decodes strictly earlier than track b's (exact, across timescales).</summary>
    private bool Earlier(int a, int b)
    {
        var pa = _tracks[a].Pending.Peek(); var pb = _tracks[b].Pending.Peek();
        return (Int128)pa.Dts * _tracks[b].Timescale < (Int128)pb.Dts * _tracks[a].Timescale;
    }

    private void Start()
    {
        if (_tracks.Count == 0) throw new InvalidOperationException("Add a track first.");
        _started = true;
        var head = new MemoryStream();
        // ftyp
        var brands = new List<string> { "isom" };
        if (_tracks.Any(t => t.Video != null)) brands.Add("av01");
        brands.Add("iso2"); brands.Add("mp41");
        Box(head, "ftyp", b => { Str(b, "isom"); U32(b, 0x200); foreach (var s in brands) Str(b, s); });
        Box(head, "free", _ => { });
        _out.Write(head.GetBuffer(), 0, (int)head.Length);
        _mdatStart = _mdatBuffer == null ? _out.Position : head.Length;
        var mdatHead = new byte[8];
        Encoding.ASCII.GetBytes("mdat").CopyTo(mdatHead, 4);
        if (_mdatBuffer == null) _out.Write(mdatHead);
        _mdatLength = 8;
    }

    private void Emit(int index)
    {
        var t = _tracks[index];
        var p = t.Pending.Dequeue();
        long offset = _mdatStart + _mdatLength;
        if (index != _lastTrack)
        {
            t.ChunkOffsets.Add(offset);
            t.ChunkSamples.Add(0);
            _lastTrack = index;
        }
        t.ChunkSamples[^1]++;
        if (t.FirstDts == long.MinValue) t.FirstDts = p.Dts;
        int size = checked(p.Data.Length + p.ExtLength);
        t.Sizes.Add(size);
        t.Durations.Add(p.Duration);
        t.Bytes += size;
        if (p.Key) t.Sync.Add(t.Sizes.Count); else t.AllSync = false;
        if (_mdatBuffer != null) _mdatBuffer.Write(p.Data); else _out.Write(p.Data);
        if (p.ExtLength > 0) ((IExternalPayloadSink)_out).WriteExternal(p.ExtSource, p.ExtLength);
        _mdatLength += size;
    }

    /// <summary>Write every queued packet, the mdat size and the moov.</summary>
    public void Finish()
    {
        if (_finished) return;
        if (!_started) Start();
        while (_tracks.Any(t => t.Pending.Count > 0)) Emit(Next());
        _finished = true;
        bool wide = _mdatLength > uint.MaxValue;
        if (_mdatBuffer == null)
        {
            long end = _out.Position;
            if (wide)
            {
                // the 8-byte free box before mdat becomes room for a 64-bit size
                _out.Position = _mdatStart - 8;
                var h = new byte[16];
                BinaryPrimitives.WriteUInt32BigEndian(h, 1);
                Encoding.ASCII.GetBytes("mdat").CopyTo(h, 4);
                BinaryPrimitives.WriteUInt64BigEndian(h.AsSpan(8), (ulong)(_mdatLength + 8));
                _out.Write(h);
            }
            else
            {
                _out.Position = _mdatStart;
                var h = new byte[4];
                BinaryPrimitives.WriteUInt32BigEndian(h, (uint)_mdatLength);
                _out.Write(h);
            }
            _out.Position = end;
        }
        else
        {
            var h = new byte[wide ? 16 : 8];
            if (wide)
            {
                // replaces the free box already written: not possible on a pipe, so a wide mdat follows the free box
                BinaryPrimitives.WriteUInt32BigEndian(h, 1);
                Encoding.ASCII.GetBytes("mdat").CopyTo(h, 4);
                BinaryPrimitives.WriteUInt64BigEndian(h.AsSpan(8), (ulong)(_mdatLength + 8));
            }
            else
            {
                BinaryPrimitives.WriteUInt32BigEndian(h, (uint)_mdatLength);
                Encoding.ASCII.GetBytes("mdat").CopyTo(h, 4);
            }
            _out.Write(h);
            _mdatBuffer.Position = 0;
            _mdatBuffer.CopyTo(_out);
        }
        var moov = new MemoryStream();
        WriteMoov(moov);
        _out.Write(moov.GetBuffer(), 0, (int)moov.Length);
        _out.Flush();
    }

    private static long Rescale(long value, long from, long to) =>
        (long)(((Int128)value * to + (from / 2)) / from);   // round half up (values are non-negative)

    private void WriteMoov(Stream s)
    {
        if (MovieTimescale <= 0) throw new InvalidOperationException("MovieTimescale must be positive.");
        if (_tracks.Any(t => t.FirstDts > 0)) throw new NotSupportedException("A track starting after time 0 (an empty edit) is not supported.");
        long[] Lengths(int ticks) => _tracks.Select(t => Rescale(t.Durations.Sum() + Math.Min(t.FirstDts, 0), t.Timescale, ticks)).ToArray();
        int timescale = MovieTimescale;
        var durations = Lengths(timescale);
        if (durations.Any(d => d > uint.MaxValue)) durations = Lengths(timescale = 1000);
        long movie = durations.Length == 0 ? 0 : durations.Max();
        Box(s, "moov", m =>
        {
            Full(m, "mvhd", 0, 0, b =>
            {
                U32(b, 0); U32(b, 0); U32(b, (uint)timescale); U32(b, (uint)movie);
                U32(b, 0x00010000); U16(b, 0x0100); Zero(b, 10); Matrix(b); Zero(b, 24);
                U32(b, (uint)_tracks.Count + 1);
            });
            for (int i = 0; i < _tracks.Count; i++) WriteTrak(m, i, durations[i]);
            Box(m, "udta", u => Full(u, "meta", 0, 0, b =>
            {
                Full(b, "hdlr", 0, 0, h => { U32(h, 0); Str(h, "mdir"); Str(h, "appl"); U32(h, 0); U32(h, 0); h.WriteByte(0); });
                Box(b, "ilst", _ => { });
            }));
        });
    }

    private void WriteTrak(Stream m, int index, long duration)
    {
        var t = _tracks[index];
        bool video = t.IsVideo;
        long media = t.Durations.Sum();
        long mediaTime = Math.Max(0, -t.FirstDts);
        Box(m, "trak", k =>
        {
            Full(k, "tkhd", 0, 3, b =>
            {
                U32(b, 0); U32(b, 0); U32(b, (uint)(index + 1)); U32(b, 0); U32(b, (uint)duration);
                Zero(b, 8); U16(b, 0); U16(b, video ? (ushort)0 : (ushort)1); U16(b, video ? (ushort)0 : (ushort)0x0100); U16(b, 0);
                Matrix(b);
                // the size to show: the width with the pixels' shape in it, as ffmpeg writes it
                if (!video) { U32(b, 0); U32(b, 0); }
                else if (t.DisplaySize is var (showWidth, showHeight)) { U32(b, (uint)showWidth << 16); U32(b, (uint)showHeight << 16); }
                else { U32(b, (uint)(((long)t.Width * t.PixelAspect.H * 131072 / t.PixelAspect.V + 1) >> 1)); U32(b, (uint)t.Height << 16); }
            });
            Box(k, "edts", e => Full(e, "elst", 0, 0, b =>
            {
                U32(b, 1); U32(b, (uint)duration); U32(b, (uint)mediaTime); U32(b, 0x00010000);
            }));
            Box(k, "mdia", md =>
            {
                Full(md, "mdhd", 0, 0, b => { U32(b, 0); U32(b, 0); U32(b, (uint)t.Timescale); U32(b, (uint)media); U16(b, 0x55C4); U16(b, 0); });
                Full(md, "hdlr", 0, 0, b =>
                {
                    U32(b, 0); Str(b, video ? "vide" : "soun"); Zero(b, 12);
                    var name = Encoding.ASCII.GetBytes(video ? "VideoHandler" : "SoundHandler");
                    b.Write(name); b.WriteByte(0);
                });
                Box(md, "minf", mi =>
                {
                    if (video) Full(mi, "vmhd", 0, 1, b => Zero(b, 8));
                    else Full(mi, "smhd", 0, 0, b => Zero(b, 4));
                    Box(mi, "dinf", d => Full(d, "dref", 0, 0, b => { U32(b, 1); Full(b, "url ", 0, 1, _ => { }); }));
                    Box(mi, "stbl", st => WriteStbl(st, t, media));
                });
            });
        });
    }

    private void WriteStbl(Stream st, Track t, long media)
    {
        long bitrate = media == 0 ? 0 : (long)((Int128)t.Bytes * 8 * t.Timescale / media);   // truncated
        Full(st, "stsd", 0, 0, b =>
        {
            U32(b, 1);
            if (t.Vp9 is { } p)
            {
                double fps = media == 0 ? 0 : (double)t.Sizes.Count * t.Timescale / media;
                int level = p.Level ?? Vp9Level(p.Width, p.Height, fps);
                Box(b, p.SampleEntry, e =>
                {
                    Zero(e, 6); U16(e, 1); Zero(e, 16);
                    U16(e, (ushort)p.Width); U16(e, (ushort)p.Height);
                    U32(e, 0x00480000); U32(e, 0x00480000); U32(e, 0); U16(e, 1);
                    Zero(e, 32); U16(e, 0x0018); U16(e, 0xFFFF);
                    Full(e, "vpcC", 1, 0, c =>
                    {
                        c.WriteByte((byte)p.Profile); c.WriteByte((byte)level);
                        c.WriteByte((byte)((p.BitDepth << 4) | (p.ChromaSubsampling << 1) | (p.FullRange ? 1 : 0)));
                        c.WriteByte((byte)p.ColourPrimaries); c.WriteByte((byte)p.TransferCharacteristics); c.WriteByte((byte)p.MatrixCoefficients);
                        U16(c, 0);
                    });
                    if (p.PixelAspect != (1, 1)) Box(e, "pasp", c => { U32(c, (uint)p.PixelAspect.H); U32(c, (uint)p.PixelAspect.V); });
                    Btrt(e, bitrate);
                });
            }
            else if (t.Video is { } v)
            {
                Box(b, "av01", e =>
                {
                    Zero(e, 6); U16(e, 1); Zero(e, 16);
                    U16(e, (ushort)v.Width); U16(e, (ushort)v.Height);
                    U32(e, 0x00480000); U32(e, 0x00480000); U32(e, 0); U16(e, 1);
                    Zero(e, 32); U16(e, 0x0018); U16(e, 0xFFFF);
                    Box(e, "av1C", c => c.Write(v.Av1C));
                    if (v.Colors is { } colors)
                        Box(e, "colr", c => { c.Write("nclx"u8); U16(c, (ushort)colors.Primaries); U16(c, (ushort)colors.Transfer); U16(c, (ushort)colors.Matrix); c.WriteByte((byte)(colors.Matrix == 0 ? 0x80 : 0)); });
                    Box(e, "pasp", c => { U32(c, (uint)v.PixelAspect.H); U32(c, (uint)v.PixelAspect.V); });
                    Btrt(e, bitrate);
                });
            }
            else if (t.Flac is { } flac)
            {
                var (rate, channels, bits) = FlacFormat(flac.StreamInfo);
                Box(b, "fLaC", e =>
                {
                    SoundEntry(e, channels, bits, rate);
                    Full(e, "dfLa", 0, 0, c => { U32(c, 0x80000022); c.Write(flac.StreamInfo); });
                    Btrt(e, bitrate);
                });
            }
            else if (t.Mp3 is { } mp3)
            {
                Box(b, "mp4a", e =>
                {
                    SoundEntry(e, mp3.Channels, 16, mp3.SampleRate);
                    // ES_Descriptor (3), in it DecoderConfigDescriptor (4: object type 0x6B, audio stream) and SLConfigDescriptor (6); lengths in four bytes
                    Full(e, "esds", 0, 0, c =>
                    {
                        U32(c, 0x03808080); c.WriteByte(27); U16(c, 1); c.WriteByte(0);
                        U32(c, 0x04808080); c.WriteByte(13); c.WriteByte(0x6B); c.WriteByte(0x15); Zero(c, 3); U32(c, (uint)bitrate); U32(c, (uint)bitrate);
                        U32(c, 0x06808080); c.WriteByte(1); c.WriteByte(2);
                    });
                    Btrt(e, bitrate);
                });
            }
            else
            {
                var h = t.Audio!.OpusHead;
                int channels = h[9];
                Box(b, "Opus", e =>
                {
                    Zero(e, 6); U16(e, 1); Zero(e, 8);
                    U16(e, (ushort)channels); U16(e, 16); U16(e, 0); U16(e, 0); U32(e, 48000u << 16);
                    Box(e, "dOps", c =>
                    {
                        c.WriteByte(0); c.WriteByte((byte)channels);
                        U16(c, BinaryPrimitives.ReadUInt16LittleEndian(h.AsSpan(10)));
                        U32(c, BinaryPrimitives.ReadUInt32LittleEndian(h.AsSpan(12)));
                        U16(c, BinaryPrimitives.ReadUInt16LittleEndian(h.AsSpan(16)));
                        c.WriteByte(h[18]);
                        if (h[18] != 0) c.Write(h, 19, 2 + channels);
                    });
                    Btrt(e, bitrate);
                });
            }
        });
        // stts
        var runs = new List<(int Count, long Delta)>();
        foreach (long d in t.Durations)
            if (runs.Count > 0 && runs[^1].Delta == d) runs[^1] = (runs[^1].Count + 1, d); else runs.Add((1, d));
        Full(st, "stts", 0, 0, b => { U32(b, (uint)runs.Count); foreach (var r in runs) { U32(b, (uint)r.Count); U32(b, (uint)r.Delta); } });
        if (t.IsVideo && !t.AllSync)
            Full(st, "stss", 0, 0, b => { U32(b, (uint)t.Sync.Count); foreach (int n in t.Sync) U32(b, (uint)n); });
        // stsc: a new entry when the samples per chunk change
        var stsc = new List<(int First, int Samples)>();
        for (int c = 0; c < t.ChunkSamples.Count; c++)
            if (stsc.Count == 0 || stsc[^1].Samples != t.ChunkSamples[c]) stsc.Add((c + 1, t.ChunkSamples[c]));
        Full(st, "stsc", 0, 0, b => { U32(b, (uint)stsc.Count); foreach (var e in stsc) { U32(b, (uint)e.First); U32(b, (uint)e.Samples); U32(b, 1); } });
        Full(st, "stsz", 0, 0, b => { U32(b, 0); U32(b, (uint)t.Sizes.Count); foreach (int z in t.Sizes) U32(b, (uint)z); });
        if (t.ChunkOffsets.Any(o => o > uint.MaxValue))
            Full(st, "co64", 0, 0, b => { U32(b, (uint)t.ChunkOffsets.Count); foreach (long o in t.ChunkOffsets) U64(b, (ulong)o); });
        else
            Full(st, "stco", 0, 0, b => { U32(b, (uint)t.ChunkOffsets.Count); foreach (long o in t.ChunkOffsets) U32(b, (uint)o); });
        if (t.Audio != null && t.Durations.Count > 0)
        {
            long frame = t.Durations[0];
            int roll = frame > 0 ? (int)((3840 + frame - 1) / frame) : 0;   // 80 ms of pre-roll, in packets
            Full(st, "sgpd", 1, 0, b => { Str(b, "roll"); U32(b, 2); U32(b, 1); U16(b, (ushort)(short)-roll); });
            int head = Math.Min(roll, t.Sizes.Count), rest = t.Sizes.Count - head;
            Full(st, "sbgp", 0, 0, b =>
            {
                Str(b, "roll");
                U32(b, rest > 0 ? 2u : 1u);
                U32(b, (uint)head); U32(b, 0);
                if (rest > 0) { U32(b, (uint)rest); U32(b, 1); }
            });
        }
    }

    /// <summary>The fields of an AudioSampleEntry. A rate that its 16 bits do not hold is halved until they do, or 65535 if that does not go ("Encapsulation of FLAC in ISO Base Media
    /// File Format", 3.3.1; ffmpeg does the same); the codec's own box has the whole one.</summary>
    private static void SoundEntry(Stream e, int channels, int bits, int rate)
    {
        while (rate > 65535 && rate % 2 == 0) rate /= 2;
        Zero(e, 6); U16(e, 1); Zero(e, 8);
        U16(e, (ushort)channels); U16(e, (ushort)bits); U16(e, 0); U16(e, 0); U32(e, (uint)Math.Min(rate, 65535) << 16);
    }

    private static void Btrt(Stream s, long bitrate) => Box(s, "btrt", b => { U32(b, 0); U32(b, (uint)bitrate); U32(b, (uint)bitrate); });

    internal static void Matrix(Stream b)
    {
        U32(b, 0x00010000); U32(b, 0); U32(b, 0);
        U32(b, 0); U32(b, 0x00010000); U32(b, 0);
        U32(b, 0); U32(b, 0); U32(b, 0x40000000);
    }

    internal static void Box(Stream s, string type, Action<Stream> body)
    {
        var inner = new MemoryStream();
        body(inner);
        U32(s, (uint)(inner.Length + 8));
        Str(s, type);
        s.Write(inner.GetBuffer(), 0, (int)inner.Length);
    }

    internal static void Full(Stream s, string type, byte version, uint flags, Action<Stream> body) =>
        Box(s, type, b => { U32(b, ((uint)version << 24) | (flags & 0xFFFFFF)); body(b); });

    internal static void U16(Stream s, ushort v) { Span<byte> b = stackalloc byte[2]; BinaryPrimitives.WriteUInt16BigEndian(b, v); s.Write(b); }
    internal static void U32(Stream s, uint v) { Span<byte> b = stackalloc byte[4]; BinaryPrimitives.WriteUInt32BigEndian(b, v); s.Write(b); }
    internal static void U64(Stream s, ulong v) { Span<byte> b = stackalloc byte[8]; BinaryPrimitives.WriteUInt64BigEndian(b, v); s.Write(b); }
    internal static void Str(Stream s, string four) => s.Write(Encoding.ASCII.GetBytes(four));
    internal static void Zero(Stream s, int n) { for (int i = 0; i < n; i++) s.WriteByte(0); }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (!_finished && _started) Finish();
        _mdatBuffer?.Dispose();
        if (!_leaveOpen) _out.Dispose();
    }
}

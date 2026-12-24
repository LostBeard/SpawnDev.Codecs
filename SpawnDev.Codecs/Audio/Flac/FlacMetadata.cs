// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The metadata blocks of a FLAC stream (RFC 9639, section 8): reading them (FlacMetadata.Read; FlacDecodeResult.Metadata) and
// writing them (FlacEncodeOptions). No sound is touched here, so this is host work.

using System.Buffers.Binary;
using System.Text;

namespace SpawnDev.Codecs.Audio.Flac;

/// <summary>What a <see cref="FlacPicture"/> shows (the types of ID3v2's APIC frame).</summary>
public enum FlacPictureType
{
#pragma warning disable CS1591 // the names say it
    Other, FileIcon32x32Png, FileIcon, FrontCover, BackCover, LinerNotes, Media, LeadArtist, Artist, Conductor, Band, Composer, Lyricist, RecordingLocation, DuringRecording,
    DuringPerformance, VideoCapture, BrightColoredFish, Illustration, BandLogotype, PublisherLogotype,
#pragma warning restore CS1591
}

/// <summary>A picture in a FLAC file: the file of an image (JPEG, PNG, ...) as it is.</summary>
public sealed record FlacPicture
{
    /// <summary>The media type that says <see cref="Data"/> is the address of a picture (UTF-8 or ASCII), not a picture.</summary>
    public const string LinkMediaType = "-->";
    /// <summary>What it shows. A file holds at most one <see cref="FlacPictureType.FileIcon32x32Png"/> and one <see cref="FlacPictureType.FileIcon"/>.</summary>
    public FlacPictureType Type { get; init; } = FlacPictureType.FrontCover;
    /// <summary>"image/jpeg", "image/png", ... (printable ASCII), or <see cref="LinkMediaType"/>.</summary>
    public required string MediaType { get; init; }
    /// <summary>A text to it.</summary>
    public string Description { get; init; } = "";
    /// <summary>Width in pixels (0: not said).</summary>
    public int Width { get; init; }
    /// <summary>Height in pixels (0: not said).</summary>
    public int Height { get; init; }
    /// <summary>Bits per pixel (0: not said).</summary>
    public int BitsPerPixel { get; init; }
    /// <summary>Colours of a picture with a palette, else 0.</summary>
    public int PaletteColors { get; init; }
    /// <summary>The image file.</summary>
    public required byte[] Data { get; init; }
}

/// <summary>A point of a cue sheet's track. <paramref name="Offset"/>: in samples from the track's start.</summary>
public readonly record struct FlacCueIndex(long Offset, int Number);

/// <summary>A track of a <see cref="FlacCueSheet"/>.</summary>
public sealed record FlacCueTrack
{
    /// <summary>Where the track starts (its first index point), in samples.</summary>
    public required long Offset { get; init; }
    /// <summary>1 to 99 on a CD, 1 to 254 else.</summary>
    public required int Number { get; init; }
    /// <summary>The recording's ISRC (12 letters and digits), or empty.</summary>
    public string Isrc { get; init; } = "";
    /// <summary>False for a track that holds data.</summary>
    public bool IsAudio { get; init; } = true;
    /// <summary>The sound was recorded with pre-emphasis.</summary>
    public bool PreEmphasis { get; init; }
    /// <summary>The index points (at least one): the first with number 0 or 1, then counting up.</summary>
    public IReadOnlyList<FlacCueIndex> Indexes { get; init; } = [];
}

/// <summary>A cue sheet: the tracks of a CD, or places in the sound.</summary>
public sealed record FlacCueSheet
{
    /// <summary>The media catalog number (up to 128 printable ASCII characters; 13 digits for a CD), or empty.</summary>
    public string MediaCatalogNumber { get; init; } = "";
    /// <summary>Samples before the first track on a CD (at least two seconds; 0 when it is none).</summary>
    public long LeadInSamples { get; init; }
    /// <summary>The sheet is that of a CD: 44100 Hz, every place a multiple of 588 samples.</summary>
    public bool IsCompactDisc { get; init; }
    /// <summary>The tracks without the lead-out.</summary>
    public IReadOnlyList<FlacCueTrack> Tracks { get; init; } = [];
    /// <summary>Where the last track ends (the lead-out track's offset), in samples.</summary>
    public required long LeadOutOffset { get; init; }
}

/// <summary>An application's own block. <paramref name="Id"/>: its four characters (Latin-1), registered with IANA; <paramref name="Data"/>: whatever it holds.</summary>
public sealed record FlacApplication(string Id, byte[] Data);

/// <summary>
/// One entry in a FLAC SEEKTABLE. <c>SampleNumber</c> is the first sample in
/// the target frame (or <see cref="PlaceholderSampleNumber"/> for an unused
/// entry); <c>StreamOffset</c> is the frame's byte offset from the start of
/// audio data (not from the file start); <c>FrameSamples</c> is the number of
/// samples per channel in that frame.
/// </summary>
public readonly record struct FlacSeekPoint(ulong SampleNumber, ulong StreamOffset, ushort FrameSamples)
{
    /// <summary>Well-known placeholder value used for unused seek points.</summary>
    public static readonly ulong PlaceholderSampleNumber = ulong.MaxValue;

    /// <summary>True when this entry is a placeholder rather than a real seek point.</summary>
    public bool IsPlaceholder => SampleNumber == PlaceholderSampleNumber;
}

/// <summary>What stands before the sound in a FLAC file.</summary>
public sealed record FlacMetadata
{
    /// <summary>Smallest block in samples per channel (the last block may be smaller).</summary>
    public int MinBlockSize { get; init; }
    /// <summary>Largest block in samples per channel.</summary>
    public int MaxBlockSize { get; init; }
    /// <summary>Smallest frame in bytes (0: not said).</summary>
    public int MinFrameBytes { get; init; }
    /// <summary>Largest frame in bytes (0: not said).</summary>
    public int MaxFrameBytes { get; init; }
    /// <summary>Sample rate in Hz.</summary>
    public int SampleRateHz { get; init; }
    /// <summary>Channel count.</summary>
    public int Channels { get; init; }
    /// <summary>Bits per sample.</summary>
    public int BitsPerSample { get; init; }
    /// <summary>Samples per channel (0: not said).</summary>
    public long TotalSamplesPerChannel { get; init; }
    /// <summary>The MD5 of the samples (16 bytes; all 0: not said).</summary>
    public byte[] Md5 { get; init; } = [];
    /// <summary>The VORBIS_COMMENT vendor string, or null.</summary>
    public string? Vendor { get; init; }
    /// <summary>The VORBIS_COMMENT fields, in order.</summary>
    public IReadOnlyList<KeyValuePair<string, string>> Tags { get; init; } = [];
    /// <summary>The seek table, or null.</summary>
    public IReadOnlyList<FlacSeekPoint>? SeekPoints { get; init; }
    /// <summary>The pictures.</summary>
    public IReadOnlyList<FlacPicture> Pictures { get; init; } = [];
    /// <summary>The cue sheet, or null.</summary>
    public FlacCueSheet? CueSheet { get; init; }
    /// <summary>The applications' blocks.</summary>
    public IReadOnlyList<FlacApplication> Applications { get; init; } = [];
    /// <summary>Bytes of padding, all PADDING blocks together (without the blocks' headers).</summary>
    public int Padding { get; init; }
    /// <summary>Where the first frame starts in the file.</summary>
    public int AudioStart { get; init; }

    /// <summary>The metadata of a FLAC file (an ID3v2 tag before it is skipped). A block that is damaged inside its bounds is left out; the sound does not need it.</summary>
    /// <exception cref="InvalidDataException">The file is no FLAC file, or cut off in the metadata.</exception>
    public static FlacMetadata Read(ReadOnlySpan<byte> f)
    {
        int pos = 0;
        // an ID3v2 tag before the stream (libFLAC skips it too)
        if (f.Length >= 10 && f[0] == 'I' && f[1] == 'D' && f[2] == '3')
        {
            int size = (f[6] & 0x7F) << 21 | (f[7] & 0x7F) << 14 | (f[8] & 0x7F) << 7 | (f[9] & 0x7F);
            pos = 10 + size + ((f[5] & 0x10) != 0 ? 10 : 0);
        }
        if (f.Length < pos + 4 + 38 || !f[pos..].StartsWith("fLaC"u8)) throw new InvalidDataException("Not a FLAC stream (no fLaC marker).");
        pos += 4;
        FlacMetadata? m = null;
        string? vendor = null;
        int padding = 0;
        FlacCueSheet? cue = null;
        List<FlacSeekPoint>? seek = null;
        var tags = new List<KeyValuePair<string, string>>();
        var pictures = new List<FlacPicture>();
        var applications = new List<FlacApplication>();
        while (true)
        {
            if (pos + 4 > f.Length) throw new InvalidDataException("FLAC metadata runs past the end of the file.");
            bool last = (f[pos] & 0x80) != 0;
            int type = f[pos] & 0x7F;
            int len = f[pos + 1] << 16 | f[pos + 2] << 8 | f[pos + 3];
            pos += 4;
            if (pos + len > f.Length) throw new InvalidDataException("FLAC metadata block runs past the end of the file.");
            var b = f.Slice(pos, len);
            switch (type)
            {
                case FlacBlocks.StreamInfo when len >= 34:
                    m = new FlacMetadata
                    {
                        MinBlockSize = b[0] << 8 | b[1], MaxBlockSize = b[2] << 8 | b[3], MinFrameBytes = b[4] << 16 | b[5] << 8 | b[6], MaxFrameBytes = b[7] << 16 | b[8] << 8 | b[9],
                        SampleRateHz = b[10] << 12 | b[11] << 4 | b[12] >> 4, Channels = ((b[12] >> 1) & 7) + 1, BitsPerSample = ((b[12] & 1) << 4 | b[13] >> 4) + 1,
                        TotalSamplesPerChannel = (long)(b[13] & 15) << 32 | BinaryPrimitives.ReadUInt32BigEndian(b[14..]), Md5 = b.Slice(18, 16).ToArray(),
                    };
                    break;
                case FlacBlocks.Padding:
                    padding += len;
                    break;
                case FlacBlocks.Application when len >= 4:
                    applications.Add(new FlacApplication(Encoding.Latin1.GetString(b[..4]), b[4..].ToArray()));
                    break;
                case FlacBlocks.SeekTable when len % 18 == 0:
                    seek ??= new List<FlacSeekPoint>(len / 18);
                    for (int p = 0; p < len; p += 18)
                        seek.Add(new FlacSeekPoint(BinaryPrimitives.ReadUInt64BigEndian(b[p..]), BinaryPrimitives.ReadUInt64BigEndian(b[(p + 8)..]), BinaryPrimitives.ReadUInt16BigEndian(b[(p + 16)..])));
                    break;
                case FlacBlocks.Comment when len >= 8:
                    ReadComment(b, ref vendor, tags);
                    break;
                case FlacBlocks.CueSheet:
                    cue ??= ReadCueSheet(b);
                    break;
                case FlacBlocks.Picture:
                    if (ReadPicture(b) is { } picture) pictures.Add(picture);
                    break;
            }
            pos += len;
            if (last) break;
        }
        if (m is null) throw new InvalidDataException("FLAC stream without STREAMINFO.");
        return m with { Vendor = vendor, Tags = tags, SeekPoints = seek, Pictures = pictures, CueSheet = cue, Applications = applications, Padding = padding, AudioStart = pos };
    }

    /// <summary>A Vorbis comment (little-endian lengths); what comes before a damaged length is kept.</summary>
    private static void ReadComment(ReadOnlySpan<byte> b, ref string? vendor, List<KeyValuePair<string, string>> tags)
    {
        int length = BinaryPrimitives.ReadInt32LittleEndian(b), p = 4;
        if (length < 0 || length > b.Length - p) return;
        vendor = Encoding.UTF8.GetString(b.Slice(p, length));
        p += length;
        if (b.Length - p < 4) return;
        int count = BinaryPrimitives.ReadInt32LittleEndian(b[p..]);
        p += 4;
        for (int i = 0; i < count && b.Length - p >= 4; i++)
        {
            length = BinaryPrimitives.ReadInt32LittleEndian(b[p..]);
            p += 4;
            if (length < 0 || length > b.Length - p) break;
            string field = Encoding.UTF8.GetString(b.Slice(p, length));
            p += length;
            int eq = field.IndexOf('=');
            tags.Add(eq < 0 ? new(field, "") : new(field[..eq], field[(eq + 1)..]));
        }
    }

    private static FlacPicture? ReadPicture(ReadOnlySpan<byte> b)
    {
        if (b.Length < 32) return null;
        uint type = BinaryPrimitives.ReadUInt32BigEndian(b);
        uint media = BinaryPrimitives.ReadUInt32BigEndian(b[4..]);
        if (media > b.Length - 32) return null;
        int p = 8 + (int)media;
        uint text = BinaryPrimitives.ReadUInt32BigEndian(b[p..]);
        if (text > b.Length - 32 - media) return null;
        int d = p + 4 + (int)text;
        uint length = BinaryPrimitives.ReadUInt32BigEndian(b[(d + 16)..]);
        if (length > b.Length - d - 20) return null;
        int Number(ReadOnlySpan<byte> at) => (int)Math.Min(int.MaxValue, BinaryPrimitives.ReadUInt32BigEndian(at));
        return new FlacPicture
        {
            Type = (FlacPictureType)Math.Min(type, int.MaxValue), MediaType = Encoding.Latin1.GetString(b.Slice(8, (int)media)), Description = Encoding.UTF8.GetString(b.Slice(p + 4, (int)text)),
            Width = Number(b[d..]), Height = Number(b[(d + 4)..]), BitsPerPixel = Number(b[(d + 8)..]), PaletteColors = Number(b[(d + 12)..]), Data = b.Slice(d + 20, (int)length).ToArray(),
        };
    }

    private static FlacCueSheet? ReadCueSheet(ReadOnlySpan<byte> b)
    {
        const int Head = 396, Track = 36, Index = 12;
        if (b.Length < Head || b[Head - 1] == 0) return null;
        static string Text(ReadOnlySpan<byte> t) => Encoding.Latin1.GetString(t).TrimEnd('\0');
        int count = b[Head - 1], p = Head;
        var tracks = new List<FlacCueTrack>(count - 1);
        long leadOut = 0;
        for (int t = 0; t < count; t++)
        {
            if (b.Length - p < Track) return null;
            var head = b.Slice(p, Track);
            int points = head[Track - 1];
            p += Track;
            if (b.Length - p < points * Index) return null;
            long offset = BinaryPrimitives.ReadInt64BigEndian(head);
            var indexes = new FlacCueIndex[points];
            for (int i = 0; i < points; i++) indexes[i] = new FlacCueIndex(BinaryPrimitives.ReadInt64BigEndian(b[(p + i * Index)..]), b[p + i * Index + 8]);
            p += points * Index;
            if (t == count - 1) leadOut = offset;
            else
                tracks.Add(new FlacCueTrack
                {
                    Offset = offset, Number = head[8], Isrc = Text(head.Slice(9, 12)), IsAudio = (head[21] & 0x80) == 0, PreEmphasis = (head[21] & 0x40) != 0, Indexes = indexes,
                });
        }
        return new FlacCueSheet
        {
            MediaCatalogNumber = Text(b[..128]), LeadInSamples = BinaryPrimitives.ReadInt64BigEndian(b[128..]), IsCompactDisc = (b[136] & 0x80) != 0, Tracks = tracks, LeadOutOffset = leadOut,
        };
    }
}

/// <summary>Writing FLAC metadata blocks: the contents without the 4 bytes of a block's header, which <see cref="Append"/> puts before them.</summary>
internal static class FlacBlocks
{
    public const int StreamInfo = 0, Padding = 1, Application = 2, SeekTable = 3, Comment = 4, CueSheet = 5, Picture = 6;

    /// <summary>Longest contents of a block: 24 bits.</summary>
    public const int MaxLength = 0xFFFFFF;

    /// <summary>FLAC's default channel layout per channel count (WAVEFORMATEXTENSIBLE masks), index = channels.</summary>
    private static readonly int[] DefaultChannelMasks = { 0, 0x4, 0x3, 0x7, 0x33, 0x607, 0x60F, 0x70F, 0x63F };

    /// <summary>The channel mask has to be written: it is not the layout FLAC takes for the channel count.</summary>
    public static bool NeedsMask(int channels, int? mask) => mask is { } m && m != DefaultChannelMasks[channels];

    public static void Append(List<byte> to, int type, bool last, byte[] contents)
    {
        if (contents.Length > MaxLength) throw new ArgumentException($"A FLAC metadata block holds up to {MaxLength} bytes; one of type {type} needs {contents.Length}.");
        to.Add((byte)(last ? 0x80 | type : type));
        to.Add((byte)(contents.Length >> 16));
        to.Add((byte)(contents.Length >> 8));
        to.Add((byte)contents.Length);
        to.AddRange(contents);
    }

    /// <summary>The blocks of the options in the order they stand in a file: a seek table (to be filled in), comments, pictures, cue sheet, applications, padding.</summary>
    public static List<(int Type, byte[] Contents)> Of(FlacEncodeOptions o, int channels, int seekPoints)
    {
        var blocks = new List<(int, byte[])>();
        if (seekPoints + o.SeekPlaceholders > 0)
        {
            var table = new byte[checked((seekPoints + o.SeekPlaceholders) * 18)];
            for (int p = 0; p < o.SeekPlaceholders; p++) table.AsSpan((seekPoints + p) * 18, 8).Fill(0xFF);
            blocks.Add((SeekTable, table));
        }
        blocks.Add((Comment, CommentOf(o, channels)));
        foreach (var picture in o.Pictures ?? []) blocks.Add((Picture, PictureOf(picture)));
        if (o.Pictures?.Count(p => p.Type == FlacPictureType.FileIcon32x32Png) > 1 || o.Pictures?.Count(p => p.Type == FlacPictureType.FileIcon) > 1)
            throw new ArgumentException("A FLAC file holds at most one picture of each kind of file icon.");
        if (o.CueSheet is { } sheet) blocks.Add((CueSheet, CueSheetOf(sheet)));
        foreach (var application in o.Applications ?? [])
        {
            if (application.Id is not { Length: 4 } id || id.Any(c => c > 255)) throw new ArgumentException($"A FLAC application ID has 4 characters: \"{application.Id}\".");
            blocks.Add((Application, [.. Encoding.Latin1.GetBytes(id), .. application.Data]));
        }
        if (o.Padding > 0) blocks.Add((Padding, new byte[o.Padding]));
        return blocks;
    }

    private static byte[] CommentOf(FlacEncodeOptions o, int channels)
    {
        var fields = new List<byte[]>();
        foreach (var t in o.Tags ?? [])
        {
            if (t.Key.Any(c => c is < ' ' or > '~' or '=')) throw new ArgumentException($"\"{t.Key}\" is not the name of a tag: printable ASCII without '='.");
            fields.Add(Encoding.UTF8.GetBytes(t.Key + "=" + t.Value));
        }
        if (NeedsMask(channels, o.ChannelMask)) fields.Add(Encoding.UTF8.GetBytes("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x" + o.ChannelMask!.Value.ToString("x")));
        var b = new MemoryStream();
        Span<byte> length = stackalloc byte[4];
        void Text(byte[] text, Span<byte> four)
        {
            BinaryPrimitives.WriteInt32LittleEndian(four, text.Length);
            b.Write(four);
            b.Write(text);
        }
        Text(Encoding.UTF8.GetBytes(o.Vendor ?? ""), length);
        BinaryPrimitives.WriteInt32LittleEndian(length, fields.Count);
        b.Write(length);
        foreach (var field in fields) Text(field, length);
        return b.ToArray();
    }

    private static byte[] PictureOf(FlacPicture p)
    {
        if (p.Type is < 0 or > FlacPictureType.PublisherLogotype) throw new ArgumentException($"{(int)p.Type} is not a type of FLAC picture (0 to 20).");
        if (!Printable(p.MediaType)) throw new ArgumentException($"\"{p.MediaType}\" is not a media type: printable ASCII.");
        if (p.Width < 0 || p.Height < 0 || p.BitsPerPixel < 0 || p.PaletteColors < 0) throw new ArgumentException("A FLAC picture's width, height, depth or number of colours is negative.");
        byte[] media = Encoding.ASCII.GetBytes(p.MediaType), text = Encoding.UTF8.GetBytes(p.Description);
        var b = new byte[checked(32 + media.Length + text.Length + p.Data.Length)];
        var at = b.AsSpan();
        void Number(int v, ref Span<byte> to) { BinaryPrimitives.WriteInt32BigEndian(to, v); to = to[4..]; }
        void Bytes(byte[] v, ref Span<byte> to) { v.CopyTo(to); to = to[v.Length..]; }
        Number((int)p.Type, ref at);
        Number(media.Length, ref at); Bytes(media, ref at);
        Number(text.Length, ref at); Bytes(text, ref at);
        Number(p.Width, ref at); Number(p.Height, ref at); Number(p.BitsPerPixel, ref at); Number(p.PaletteColors, ref at);
        Number(p.Data.Length, ref at); Bytes(p.Data, ref at);
        return b;
    }

    private static bool Printable(string text) => text.All(c => c is >= ' ' and <= '~');

    private static byte[] CueSheetOf(FlacCueSheet s)
    {
        static ArgumentException Bad(string what) => new("The cue sheet: " + what);
        bool cd = s.IsCompactDisc;
        void Place(long offset, string what)
        {
            if (offset < 0) throw Bad($"{what} is before the start.");
            if (cd && offset % 588 != 0) throw Bad($"{what} is not a multiple of 588 samples, a CD's unit.");
        }
        if (s.MediaCatalogNumber.Length > 128 || !Printable(s.MediaCatalogNumber)) throw Bad("the media catalog number is up to 128 printable ASCII characters.");
        Place(s.LeadInSamples, "the lead-in's length");
        if (cd && s.LeadInSamples < 2 * 44100) throw Bad("a CD's lead-in lasts at least two seconds.");
        if (!cd && s.LeadInSamples != 0) throw Bad("only a CD has a lead-in.");
        if (s.Tracks.Count > (cd ? 99 : 254)) throw Bad($"{s.Tracks.Count} tracks are too many.");
        if (s.Tracks.Select(t => t.Number).Distinct().Count() != s.Tracks.Count) throw Bad("two tracks have the same number.");
        Place(s.LeadOutOffset, "the lead-out");
        var b = new MemoryStream();
        void Zeros(int n) => b.Write(new byte[n]);
        void Text(string t, int n) { b.Write(Encoding.ASCII.GetBytes(t)); Zeros(n - t.Length); }
        void Long(long v) { var e = new byte[8]; BinaryPrimitives.WriteInt64BigEndian(e, v); b.Write(e); }
        Text(s.MediaCatalogNumber, 128);
        Long(s.LeadInSamples);
        b.WriteByte((byte)(cd ? 0x80 : 0));
        Zeros(258);
        b.WriteByte((byte)(s.Tracks.Count + 1));
        foreach (var t in s.Tracks)
        {
            string name = $"track {t.Number}";
            if (t.Number < 1 || t.Number > (cd ? 99 : 254)) throw Bad($"{name}: the numbers are 1 to {(cd ? 99 : 254)}.");
            Place(t.Offset, name);
            if (t.Isrc.Length != 0 && (t.Isrc.Length != 12 || !t.Isrc.All(char.IsAsciiLetterOrDigit))) throw Bad($"{name}: an ISRC has 12 letters and digits.");
            if (t.Indexes.Count is < 1 or > 255 || (cd && t.Indexes.Count > 100)) throw Bad($"{name} has {t.Indexes.Count} index points.");
            if (t.Indexes[0].Number is not (0 or 1)) throw Bad($"{name}: the first index point has number 0 or 1.");
            if (t.Indexes[^1].Number > 255) throw Bad($"{name}: an index point's number is above 255.");
            Long(t.Offset);
            b.WriteByte((byte)t.Number);
            Text(t.Isrc, 12);
            b.WriteByte((byte)((t.IsAudio ? 0 : 0x80) | (t.PreEmphasis ? 0x40 : 0)));
            Zeros(13);
            b.WriteByte((byte)t.Indexes.Count);
            for (int i = 0; i < t.Indexes.Count; i++)
            {
                if (t.Indexes[i].Number != t.Indexes[0].Number + i) throw Bad($"{name}: the index points' numbers do not count up.");
                Place(t.Indexes[i].Offset, $"{name}, index point {t.Indexes[i].Number}");
                Long(t.Indexes[i].Offset);
                b.WriteByte((byte)t.Indexes[i].Number);
                Zeros(3);
            }
        }
        // the lead-out: a track without index points
        Long(s.LeadOutOffset);
        b.WriteByte((byte)(cd ? 170 : 255));
        Zeros(12 + 1 + 13 + 1);
        return b.ToArray();
    }
}

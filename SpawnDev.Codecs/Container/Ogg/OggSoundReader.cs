// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The sound of an Ogg file: Opus (RFC 7845), Vorbis (Vorbis I specification, appendix A) or FLAC (the Ogg mapping of FLAC 1.1.1). Of streams side by side the first one that decodes
// here; of a chained file (streams one behind the other, such as recordings of a radio station) every link.
//
// What plays, by the specifications and by what ffmpeg 8.1 does with the same files (measured as a black box, 2026-12-23):
//   A page that is damaged (its CRC says so) or missing is left out, and with it the packets that lie partly in it. FLAC's frames have their numbers, so that its decoder puts silence there.
//   Opus drops the pre-skip from what it decodes first, also in a file whose beginning was cut off.
//   The last page of a link (the one that says so) has the sample where the sound ends; what its packets have beyond that is left out, but nothing before that page.
//   Vorbis's first page has the sample where its packets end: if they decode to more, the first of them lie before the beginning and are left out, unless it is the last page too.
//
// ffmpeg keeps to the last two rules for Opus. For Vorbis it plays what lies before the beginning and the padding behind the end of a file of one page, and at a new link half a block more,
// which its decoder makes from the end of the link before. Those samples are not part of the sound. Its Opus decoder goes on at a new link with the state of the old one, and that sounds wrong.

using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Container.Ogg;

/// <summary>Reads the sound tracks of Ogg files.</summary>
internal static class OggSoundReader
{
    /// <summary>The sound's links in order: one, or more in a chained file.</summary>
    public static List<SoundTrack> Read(byte[] file)
    {
        var tracks = new List<SoundTrack>();
        var others = new List<string>();
        Link? open = null;
        bool beginnings = false;   // the streams of a link all begin before the first of them goes on
        foreach (var page in OggPageReader.EnumerateWholePages(file))
        {
            if (page.IsBeginningOfStream)
            {
                if (!beginnings)
                {
                    if (open?.Track() is { } done) tracks.Add(done);
                    open = null;
                    beginnings = true;
                }
                if (open == null)
                {
                    if (Link.CodecOf(page.Payload) is { } codec) open = new Link(codec, page.BitstreamSerial);
                    else others.Add(NameOf(page.Payload));
                }
            }
            else beginnings = false;
            open?.Add(page);
        }
        if (open?.Track() is { } last) tracks.Add(last);
        if (tracks.Count == 0)
            throw others.Count > 0 ? new NotSupportedException($"Ogg with {string.Join(", ", others.Distinct())}: Opus, Vorbis and FLAC load.") : new InvalidDataException("Ogg without a sound.");
        return tracks;
    }

    /// <summary>What a stream that does not decode here calls itself, for the message.</summary>
    private static string NameOf(byte[] first)
    {
        string name = new(first.Take(12).Select(b => (char)b).SkipWhile(c => !char.IsAsciiLetter(c)).TakeWhile(char.IsAsciiLetterOrDigit).ToArray());
        return name.Length > 0 ? name : "an unknown stream";
    }

    /// <summary>One stream of a link: its packets, and where its pages end.</summary>
    private sealed class Link(SoundCodec codec, uint serial)
    {
        private readonly List<byte[]> _packets = [];
        private readonly List<(int Packets, long Granule)> _pages = [];   // packets up to the end of the page; only pages where one ends
        private readonly List<byte> _part = [];
        private uint? _next;
        private bool _ended;

        public static SoundCodec? CodecOf(ReadOnlySpan<byte> first) =>
            first.StartsWith("OpusHead"u8) ? SoundCodec.Opus : first.StartsWith("\u0001vorbis"u8) ? SoundCodec.Vorbis : first.StartsWith("\u007FFLAC"u8) || first.StartsWith("fLaC"u8) ? SoundCodec.Flac : null;

        public void Add(OggPage page)
        {
            if (page.BitstreamSerial != serial) return;
            if (page.PageSequence != _next || !page.IsContinuation) _part.Clear();   // the rest of a packet is missing
            _next = page.PageSequence + 1;
            bool missing = page.IsContinuation && _part.Count == 0;                   // and here its beginning
            int at = 0;
            foreach (byte size in page.SegmentLengths)
            {
                if (!missing) _part.AddRange(page.Payload.AsSpan(at, size));
                at += size;
                if (size == 255) continue;
                if (!missing) _packets.Add(_part.ToArray());
                _part.Clear();
                missing = false;
            }
            if (page.GranulePosition != -1) _pages.Add((_packets.Count, page.GranulePosition));
            _ended |= page.IsEndOfStream;
        }

        public SoundTrack? Track()
        {
            if (_packets.Count == 0) return null;
            byte[] first = _packets[0];
            int headers = 1;
            byte[] config = first;
            switch (codec)
            {
                case SoundCodec.Opus:
                    if (_packets.Count > 1 && _packets[1].AsSpan().StartsWith("OpusTags"u8)) headers = 2;
                    if (first.Length < 19) throw new InvalidDataException("Ogg: a broken OpusHead.");
                    if (OpusLayout.Of(first) == null) throw new NotSupportedException($"Opus with channel mapping family {first[18]} and {first[9]} channels.");
                    break;
                case SoundCodec.Vorbis:
                    // the headers' types are odd: 1, 3 (comments), 5 (setup)
                    while (headers < _packets.Count && _packets[headers] is { Length: > 0 } p && (p[0] & 1) != 0) headers++;
                    var setup = _packets.Take(headers).FirstOrDefault(h => h[0] == 5) ?? throw new InvalidDataException("Ogg: Vorbis without its setup header.");
                    config = Laced(first, _packets.Take(headers).FirstOrDefault(h => h[0] == 3) ?? [], setup);
                    break;
                case SoundCodec.Flac when first[0] == (byte)'f':
                    // before FLAC 1.1.1: a FLAC file in packets as its encoder wrote it, "fLaC", STREAMINFO with its block header, more metadata, frames
                    while (headers < _packets.Count && (_packets[headers].Length == 0 || _packets[headers][0] != 0xFF)) headers++;
                    var blocks = _packets.Take(headers).SelectMany(p => p).Skip(4).Take(38).ToArray();
                    if (blocks.Length < 38 || (blocks[0] & 0x7F) != 0) throw new InvalidDataException("Ogg: FLAC without its STREAMINFO.");
                    config = blocks[4..];
                    break;
                default:
                    // 0x7F "FLAC", version, number of header packets, "fLaC", a block header, STREAMINFO; then more metadata, and frames, which begin with 14 bits of 1
                    if (first.Length < 51) throw new InvalidDataException("Ogg: FLAC without its STREAMINFO.");
                    config = first.AsSpan(17, 34).ToArray();
                    while (headers < _packets.Count && (_packets[headers].Length == 0 || _packets[headers][0] != 0xFF)) headers++;
                    break;
            }
            int count = _packets.Count - headers;
            if (count == 0) return null;

            (int, long)? front = null, tail = null;
            if (codec != SoundCodec.Flac && _pages.Count > 0)
            {
                long end = _pages[^1].Granule;
                var before = _pages.LastOrDefault(p => p.Packets < _packets.Count);   // or (0, 0)
                if (_ended) tail = (Math.Max(0, before.Packets - headers), Math.Max(0, end - before.Granule));
                var begin = _pages.FirstOrDefault(p => p.Packets > headers);
                if (codec == SoundCodec.Vorbis && begin.Packets > 0 && (begin.Packets < _packets.Count || !_ended)) front = (begin.Packets - headers, begin.Granule);
            }
            return new SoundTrack(codec, config, _packets.GetRange(headers, count), codec == SoundCodec.Opus ? 48000 : 0, 0) { Tail = tail, Front = front };
        }

        /// <summary>Vorbis's three headers as a container's track has them: packets less one, the sizes of all but the last in bytes of up to 255, the packets.</summary>
        private static byte[] Laced(byte[] ident, byte[] comments, byte[] setup)
        {
            var all = new List<byte> { 2 };
            foreach (int size in new[] { ident.Length, comments.Length })
            {
                for (int k = 0; k < size / 255; k++) all.Add(255);
                all.Add((byte)(size % 255));
            }
            return [.. all, .. ident, .. comments, .. setup];
        }
    }
}

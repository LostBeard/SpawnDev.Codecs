// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// ISO BMFF (MP4) demuxing: every track with its handler, sample description, timescale, edit list and samples (bytes,
// decode time, duration), from a plain sample table (stts, stsz, stsc, stco / co64) and from fragments (moof / traf /
// tfhd / trun, defaults from mvex / trex). Container metadata only, on the host: the samples are the stored bytes.

namespace SpawnDev.Codecs.Container.Mp4;

/// <summary>One sample of an MP4 track.</summary>
/// <param name="Data">The stored bytes.</param>
/// <param name="DecodeTime">Decode time in the track's timescale.</param>
/// <param name="Duration">Duration in the track's timescale.</param>
public sealed record Mp4Sample(byte[] Data, long DecodeTime, long Duration)
{
    /// <summary>Decoding can start here (the sample table's stss lists such samples, or there is none and all are). Not read from fragments.</summary>
    public bool IsSync { get; init; } = true;
}

/// <summary>One edit of an edit list (elst): <c>MediaTime</c> -1 is an empty edit.</summary>
/// <param name="SegmentDuration">Duration in the movie timescale (mvhd).</param>
/// <param name="MediaTime">Start in the track's timescale, or -1.</param>
public readonly record struct Mp4Edit(long SegmentDuration, long MediaTime);

/// <summary>An MP4 track.</summary>
/// <param name="TrackId">tkhd track_ID.</param>
/// <param name="Handler">hdlr handler type: "vide", "soun", ...</param>
/// <param name="SampleEntry">The first sample description's type: "av01", "vp09", "Opus", "mp4a", ...</param>
/// <param name="SampleEntryBoxes">The sample description's child boxes by type (av1C, vpcC, dOps, esds, colr, ...), payloads.</param>
/// <param name="Timescale">mdhd timescale (units per second).</param>
/// <param name="Width">Visual sample entry width (0 for audio).</param>
/// <param name="Height">Visual sample entry height.</param>
/// <param name="Channels">Audio sample entry channel count (0 for video).</param>
/// <param name="SampleRate">Audio sampling rate: of the srat box, else of the sample entry (which has 16 bits: writers halve a higher rate there; 0 for video).</param>
/// <param name="Edits">The edit list (empty when there is none).</param>
/// <param name="Samples">The samples in decode order.</param>
public sealed record Mp4Track(uint TrackId, string Handler, string SampleEntry, IReadOnlyDictionary<string, byte[]> SampleEntryBoxes,
    uint Timescale, int Width, int Height, int Channels, int SampleRate, IReadOnlyList<Mp4Edit> Edits, IReadOnlyList<Mp4Sample> Samples)
{
    /// <summary>The movie's timescale (mvhd), the unit of <see cref="Mp4Edit.SegmentDuration"/>; 0 when the file has no mvhd.</summary>
    public uint MovieTimescale { get; init; }
    /// <summary>tkhd's duration in the movie's timescale, repeats of the edit list included; <see cref="long.MaxValue"/>: without end.</summary>
    public long Duration { get; init; }
    /// <summary>The edit list is repeated until <see cref="Duration"/> is over (its flag 1).</summary>
    public bool EditListRepeats { get; init; }
    /// <summary>The size a player shows the picture at before it turns it (tkhd), in pixels; (0, 0): not said.</summary>
    public (double Width, double Height) DisplaySize { get; init; }
    /// <summary>The degrees a player turns the picture clockwise, 0, 90, 180 or 270 (tkhd's matrix; one that also mirrors, or turns by another angle, counts as 0).</summary>
    public int Rotation { get; init; }
    /// <summary>The tracks this one refers to, by the kind of reference (tref).</summary>
    public IReadOnlyDictionary<string, uint[]> References { get; init; } = new Dictionary<string, uint[]>();
    /// <summary>Every colr box of the sample description (<see cref="SampleEntryBoxes"/> has one).</summary>
    internal IReadOnlyList<byte[]>? ColourBoxes { get; init; }
}

/// <summary>Reads the tracks of an MP4 file.</summary>
public static class Mp4Demuxer
{
    private readonly record struct Box(string Type, long Start, long End);

    private static uint U32(ReadOnlySpan<byte> d, long at) => (uint)(d[(int)at] << 24 | d[(int)at + 1] << 16 | d[(int)at + 2] << 8 | d[(int)at + 3]);
    private static ulong U64(ReadOnlySpan<byte> d, long at) => (ulong)U32(d, at) << 32 | U32(d, at + 4);
    private static int U16(ReadOnlySpan<byte> d, long at) => d[(int)at] << 8 | d[(int)at + 1];
    private static string Type(ReadOnlySpan<byte> d, long at) => System.Text.Encoding.ASCII.GetString(d.Slice((int)at, 4));

    /// <summary>The boxes in [start, end): type, payload start, end.</summary>
    private static List<Box> Boxes(ReadOnlySpan<byte> d, long start, long end)
    {
        var list = new List<Box>();
        long p = start;
        while (p + 8 <= end)
        {
            long size = U32(d, p);
            string type = Type(d, p + 4);
            long header = 8;
            if (size == 1) { size = (long)U64(d, p + 8); header = 16; }
            else if (size == 0) size = end - p;
            if (size < header || size > end - p) break;   // (not p + size > end: 64-bit sizes near 2^63 would pass, and lead back)
            list.Add(new Box(type, p + header, p + size));
            p += size;
        }
        return list;
    }

    private static Box? Child(ReadOnlySpan<byte> d, Box box, string type)
    {
        foreach (var b in Boxes(d, box.Start, box.End)) if (b.Type == type) return b;
        return null;
    }

    /// <summary>Every track of <paramref name="file"/>, in moov order.</summary>
    public static IReadOnlyList<Mp4Track> Read(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var d = file.AsSpan();
        var top = Boxes(d, 0, file.Length);
        Box? moovBox = null;
        foreach (var b in top) if (b.Type == "moov") { moovBox = b; break; }
        if (moovBox is not { } moov) throw new InvalidDataException("MP4: no moov box.");

        // fragment defaults per track (mvex / trex): duration, size
        var trex = new Dictionary<uint, (uint Duration, uint Size)>();
        if (Child(d, moov, "mvex") is { } mvex)
            foreach (var t in Boxes(d, mvex.Start, mvex.End))
                if (t.Type == "trex") trex[U32(d, t.Start + 4)] = (U32(d, t.Start + 12), U32(d, t.Start + 16));

        uint movieTimescale = Child(d, moov, "mvhd") is { } mvhd ? U32(d, mvhd.Start + (d[(int)mvhd.Start] == 1 ? 20 : 12)) : 0;
        var tracks = new List<Mp4Track>();
        foreach (var trak in Boxes(d, moov.Start, moov.End))
        {
            if (trak.Type != "trak") continue;
            var tkhd = Child(d, trak, "tkhd");
            var mdia = Child(d, trak, "mdia");
            if (tkhd == null || mdia == null) continue;
            bool longHeader = d[(int)tkhd.Value.Start] == 1;
            uint trackId = U32(d, tkhd.Value.Start + (longHeader ? 20 : 12));
            ulong length = longHeader ? U64(d, tkhd.Value.Start + 28) : U32(d, tkhd.Value.Start + 20);
            long duration = length >= long.MaxValue || !longHeader && length == uint.MaxValue ? long.MaxValue : (long)length;
            var mdhd = Child(d, mdia.Value, "mdhd");
            var hdlr = Child(d, mdia.Value, "hdlr");
            uint timescale = mdhd == null ? 1 : U32(d, mdhd.Value.Start + (d[(int)mdhd.Value.Start] == 1 ? 20 : 12));
            string handler = hdlr == null ? "" : Type(d, hdlr.Value.Start + 8);
            var minf = Child(d, mdia.Value, "minf");
            var stbl = minf == null ? null : Child(d, minf.Value, "stbl");
            var stsd = stbl == null ? null : Child(d, stbl.Value, "stsd");
            string entryType = "";
            var entryBoxes = new Dictionary<string, byte[]>();
            var colours = new List<byte[]>();
            int width = 0, height = 0, channels = 0, rate = 0;
            if (stsd != null)
            {
                var entries = Boxes(d, stsd.Value.Start + 8, stsd.Value.End);   // version / flags, entry count
                if (entries.Count > 0)
                {
                    var e = entries[0];
                    entryType = e.Type;
                    long childAt;
                    if (handler is "vide" or "pict" or "auxv")   // (the last two: image sequences and their alpha)
                    {
                        // VisualSampleEntry: 6 reserved, data reference index, 16 pre-defined / reserved, width, height,
                        // resolutions, reserved, frame count, compressor name (32), depth, pre-defined: 78 bytes
                        width = U16(d, e.Start + 24); height = U16(d, e.Start + 26);
                        childAt = e.Start + 78;
                    }
                    else if (handler == "soun")
                    {
                        // AudioSampleEntry (version 0): 6 reserved, data reference index, 8 reserved, channel count,
                        // sample size, pre-defined, reserved, sample rate 16.16: 28 bytes
                        channels = U16(d, e.Start + 16); rate = U16(d, e.Start + 24);
                        childAt = e.Start + 28;
                    }
                    else childAt = e.End;
                    foreach (var c in Boxes(d, childAt, e.End))
                    {
                        entryBoxes[c.Type] = d.Slice((int)c.Start, (int)(c.End - c.Start)).ToArray();
                        if (c.Type == "colr") colours.Add(entryBoxes[c.Type]);
                        if (c.Type == "srat" && c.End - c.Start >= 8) rate = (int)Math.Min(int.MaxValue, U32(d, c.Start + 4));   // (behind version and flags)
                    }
                }
            }
            var show = tkhd.Value.Start + (longHeader ? 52 : 40);   // the matrix (nine numbers), then width and height
            (double Width, double Height) display = default;
            int rotation = 0;
            if (show + 44 <= tkhd.Value.End)
            {
                display = (U32(d, show + 36) / 65536.0, U32(d, show + 40) / 65536.0);
                const int one = 0x10000;
                rotation = ((int)U32(d, show), (int)U32(d, show + 4), (int)U32(d, show + 12), (int)U32(d, show + 16)) switch
                {
                    (0, one, -one, 0) => 90, (-one, 0, 0, -one) => 180, (0, -one, one, 0) => 270, _ => 0,
                };
            }
            var references = new Dictionary<string, uint[]>();
            if (Child(d, trak, "tref") is { } tref)
                foreach (var r in Boxes(d, tref.Start, tref.End))
                {
                    var ids = new uint[(r.End - r.Start) / 4];
                    for (int i = 0; i < ids.Length; i++) ids[i] = U32(d, r.Start + 4L * i);
                    references[r.Type] = ids;
                }
            var edits = new List<Mp4Edit>();
            bool repeats = false;
            if (Child(d, trak, "edts") is { } edts && Child(d, edts, "elst") is { } elst)
            {
                bool v1 = d[(int)elst.Start] == 1;
                repeats = (d[(int)elst.Start + 3] & 1) != 0;
                int count = (int)U32(d, elst.Start + 4);
                long p = elst.Start + 8;
                for (int i = 0; i < count; i++)
                {
                    if (v1) { edits.Add(new Mp4Edit((long)U64(d, p), (long)U64(d, p + 8))); p += 20; }
                    else { edits.Add(new Mp4Edit(U32(d, p), (int)U32(d, p + 4))); p += 12; }
                }
            }
            var samples = new List<Mp4Sample>();
            if (stbl != null) ReadSampleTable(d, stbl.Value, samples);
            trex.TryGetValue(trackId, out var defaults);
            ReadFragments(d, top, trackId, defaults.Duration, defaults.Size, samples);
            tracks.Add(new Mp4Track(trackId, handler, entryType, entryBoxes, timescale, width, height, channels, rate, edits, samples)
            {
                MovieTimescale = movieTimescale, Duration = duration, EditListRepeats = repeats, References = references, ColourBoxes = colours,
                DisplaySize = display, Rotation = rotation,
            });
        }
        return tracks;
    }

    /// <summary>The samples of a plain sample table: sizes (stsz), chunks (stsc, stco / co64), durations (stts).</summary>
    private static void ReadSampleTable(ReadOnlySpan<byte> d, Box stbl, List<Mp4Sample> samples)
    {
        var stsz = Child(d, stbl, "stsz");
        var stsc = Child(d, stbl, "stsc");
        var stco = Child(d, stbl, "stco");
        var co64 = Child(d, stbl, "co64");
        var stts = Child(d, stbl, "stts");
        if (stsz == null || stsc == null || (stco == null && co64 == null)) return;
        uint fixedSize = U32(d, stsz.Value.Start + 4);
        int sampleCount = (int)U32(d, stsz.Value.Start + 8);
        if (sampleCount == 0) return;
        // (a damaged count must not become a huge array)
        if (sampleCount < 0 || sampleCount > (fixedSize != 0 ? d.Length : (stsz.Value.End - stsz.Value.Start - 12) / 4))
            throw new InvalidDataException($"MP4: a sample table with {(uint)sampleCount} samples does not fit the file.");
        // durations from stts (count, delta runs)
        var durations = new long[sampleCount];
        if (stts != null)
        {
            int runs = (int)U32(d, stts.Value.Start + 4), k = 0;
            for (int r = 0; r < runs && k < sampleCount; r++)
            {
                long at = stts.Value.Start + 8 + 8L * r;
                int n = (int)U32(d, at);
                uint delta = U32(d, at + 4);
                for (int i = 0; i < n && k < sampleCount; i++) durations[k++] = delta;
            }
        }
        // samples decoding can start at (count, numbers from 1); without the box every one
        HashSet<int>? sync = null;
        if (Child(d, stbl, "stss") is { } stss)
        {
            sync = new();
            int n = (int)U32(d, stss.Start + 4);
            for (int i = 0; i < n; i++) sync.Add((int)U32(d, stss.Start + 8 + 4L * i) - 1);
        }
        int chunkCount = (int)U32(d, (stco ?? co64)!.Value.Start + 4);
        int stscEntries = (int)U32(d, stsc.Value.Start + 4);
        int sample = 0;
        long time = 0;
        for (int e = 0; e < stscEntries && sample < sampleCount; e++)
        {
            long at = stsc.Value.Start + 8 + 12L * e;
            int firstChunk = (int)U32(d, at) - 1, perChunk = (int)U32(d, at + 4);
            int lastChunk = e + 1 < stscEntries ? (int)U32(d, at + 12) - 1 : chunkCount;
            for (int c = firstChunk; c < lastChunk && sample < sampleCount; c++)
            {
                long offset = stco != null ? U32(d, stco.Value.Start + 8 + 4L * c) : (long)U64(d, co64!.Value.Start + 8 + 8L * c);
                for (int s = 0; s < perChunk && sample < sampleCount; s++, sample++)
                {
                    int size = (int)(fixedSize != 0 ? fixedSize : U32(d, stsz.Value.Start + 12 + 4L * sample));
                    samples.Add(new Mp4Sample(d.Slice((int)offset, size).ToArray(), time, durations[sample]) { IsSync = sync == null || sync.Contains(sample) });
                    time += durations[sample];
                    offset += size;
                }
            }
        }
    }

    /// <summary>The samples of a fragmented file (moof / traf / tfhd / tfdt / trun) for one track.</summary>
    private static void ReadFragments(ReadOnlySpan<byte> d, List<Box> top, uint trackId, uint trexDuration, uint trexSize,
        List<Mp4Sample> samples)
    {
        long time = samples.Count > 0 ? samples[^1].DecodeTime + samples[^1].Duration : 0;
        foreach (var moof in top)
        {
            if (moof.Type != "moof") continue;
            long moofStart = moof.Start - 8;
            foreach (var traf in Boxes(d, moof.Start, moof.End))
            {
                if (traf.Type != "traf") continue;
                var tfhd = Child(d, traf, "tfhd");
                if (tfhd == null || U32(d, tfhd.Value.Start + 4) != trackId) continue;
                uint tf = U32(d, tfhd.Value.Start) & 0xFFFFFF;
                long p = tfhd.Value.Start + 8;
                long baseOffset = moofStart;   // default-base-is-moof (and the usual case)
                if ((tf & 0x1) != 0) { baseOffset = (long)U64(d, p); p += 8; }
                if ((tf & 0x2) != 0) p += 4;   // sample description index
                uint defaultDuration = trexDuration, defaultSize = trexSize;
                if ((tf & 0x8) != 0) { defaultDuration = U32(d, p); p += 4; }
                if ((tf & 0x10) != 0) { defaultSize = U32(d, p); p += 4; }
                if (Child(d, traf, "tfdt") is { } tfdt)
                    time = d[(int)tfdt.Start] == 1 ? (long)U64(d, tfdt.Start + 4) : U32(d, tfdt.Start + 4);
                long next = baseOffset;
                foreach (var trun in Boxes(d, traf.Start, traf.End))
                {
                    if (trun.Type != "trun") continue;
                    uint rf = U32(d, trun.Start) & 0xFFFFFF;
                    int count = (int)U32(d, trun.Start + 4);
                    if (count < 0 || count > d.Length) throw new InvalidDataException($"MP4: a fragment with {(uint)count} samples does not fit the file.");
                    long q = trun.Start + 8;
                    long offset = next;
                    if ((rf & 0x1) != 0) { offset = baseOffset + (int)U32(d, q); q += 4; }
                    if ((rf & 0x4) != 0) q += 4;   // first sample flags
                    for (int s = 0; s < count; s++)
                    {
                        uint duration = defaultDuration, size = defaultSize;
                        if ((rf & 0x100) != 0) { duration = U32(d, q); q += 4; }
                        if ((rf & 0x200) != 0) { size = U32(d, q); q += 4; }
                        if ((rf & 0x400) != 0) q += 4;   // flags
                        if ((rf & 0x800) != 0) q += 4;   // composition offset
                        samples.Add(new Mp4Sample(d.Slice((int)offset, (int)size).ToArray(), time, duration));
                        time += duration;
                        offset += size;
                    }
                    next = offset;
                }
            }
        }
    }
}

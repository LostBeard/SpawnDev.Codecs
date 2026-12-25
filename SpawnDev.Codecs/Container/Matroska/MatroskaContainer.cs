// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Thin facade over SpawnDev.EBML that exposes the pieces of a Matroska /
// WebM document that downstream codec work cares about: doc-type, track
// list, and per-track codec IDs. Block/SimpleBlock frame extraction is a
// separate Phase 1b slice and will live alongside this class.

using System.IO.Compression;
using SpawnDev.EBML;
using SpawnDev.EBML.Elements;
using SpawnDev.EBML.Schemas;

namespace SpawnDev.Codecs.Container.Matroska;

/// <summary>
/// Thin read-only wrapper around a Matroska (.mkv) or WebM (.webm) document.
/// WebM is a strict Matroska profile, so the same parser handles both -
/// check <see cref="IsWebM"/> / <see cref="IsMatroska"/> to distinguish.
/// </summary>
/// <remarks>
/// Backed by <see cref="SpawnDev.EBML.EBMLDocument"/> from the
/// <c>SpawnDev.EBML</c> package, which in turn sits on
/// <c>SpawnDev.PatchStreams</c>. Construction parses the EBML header only;
/// track enumeration and frame extraction happen lazily on demand.
/// </remarks>
public sealed class MatroskaContainer
{
    private readonly EBMLDocument _doc;

    /// <summary>What one packet, or a track's set-up data, may unpack to when the track is compressed (<see cref="DecodeLimits.MaxOutputBytes"/>; zlib makes up to 1032 bytes of one, and layers may follow each other).</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>Parse the container header from <paramref name="stream"/>.</summary>
    /// <param name="stream">Source stream. Not disposed by this class.</param>
    /// <param name="parser">
    /// Optional parser override. If null, a default <see cref="EBMLParser"/>
    /// with the built-in ebml + matroska + webm schemas is used.
    /// </param>
    /// <exception cref="InvalidDataException">Stream is not a valid EBML document.</exception>
    public MatroskaContainer(Stream stream, EBMLParser? parser = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        parser ??= new EBMLParser();
        _length = stream.Length;
        _doc = Read(() => parser.ParseDocument(stream)) ?? throw new InvalidDataException("Stream is not a valid EBML document.");
    }

    private readonly long _length;

    // ------------------------------------------------------------------
    // Damaged files: one kind of error, whatever the element tree throws (it has several, for sizes that go beyond the file)
    // ------------------------------------------------------------------

    private static bool SaysDamage(Exception e) => e is not (InvalidDataException or NotSupportedException or DecodeLimitException or OperationCanceledException or OutOfMemoryException or ObjectDisposedException);

    private static InvalidDataException Damaged(Exception e) => new("Matroska: the file is damaged: " + e.Message, e);

    private static T Read<T>(Func<T> read)
    {
        try { return read(); }
        catch (Exception e) when (SaysDamage(e)) { throw Damaged(e); }
    }

    /// <summary>The items of a walk through the elements, which is done while they are taken.</summary>
    private static IEnumerable<T> Walk<T>(IEnumerable<T> items)
    {
        using var walk = items.GetEnumerator();
        while (true)
        {
            T item;
            try
            {
                if (!walk.MoveNext()) yield break;
                item = walk.Current;
            }
            catch (Exception e) when (SaysDamage(e)) { throw Damaged(e); }
            yield return item;
        }
    }

    /// <summary>A size is what the element says; the file must have so many bytes behind its header before memory is taken for them.</summary>
    private void CheckSize(BinaryElement element)
    {
        if (element.DataSize < 0 || element.DataSize > _length - element.DataOffset)
            throw new InvalidDataException($"Matroska: an element ({element.Name}) says {element.DataSize} bytes, the file ends after {Math.Max(0, _length - element.DataOffset)}.");
    }

    /// <summary>Underlying EBML document (for callers that need path-based access).</summary>
    public EBMLDocument Document => _doc;

    /// <summary>Document type string as declared in /EBML/DocType ("webm" or "matroska").</summary>
    public string? DocType => Read(() => _doc.DocType);

    /// <summary>True when the document's DocType is exactly "webm".</summary>
    public bool IsWebM => string.Equals(DocType, "webm", StringComparison.Ordinal);

    /// <summary>True when the document's DocType is exactly "matroska".</summary>
    public bool IsMatroska => string.Equals(DocType, "matroska", StringComparison.Ordinal);

    /// <summary>
    /// Snapshot of /Segment/Info. Returns default values if the element is
    /// absent; <see cref="MatroskaSegmentInfo.TimestampScaleNs"/> falls back
    /// to the Matroska spec default of 1,000,000 ns/tick (= 1 ms/tick).
    /// </summary>
    public MatroskaSegmentInfo SegmentInfo => Read(ReadSegmentInfo);

    private MatroskaSegmentInfo ReadSegmentInfo()
    {
        var info = _doc.First<MasterElement>("/Segment/Info");
        var scale = info?.First<UintElement>("TimestampScale")?.Data ?? 1_000_000UL;
        var duration = info?.First<FloatElement>("Duration")?.Data;
        return new MatroskaSegmentInfo
        {
            TimestampScaleNs = scale,
            DurationTicks = duration,
            Title = info?.First<StringElement>("Title")?.Data,
            MuxingApp = info?.First<StringElement>("MuxingApp")?.Data,
            WritingApp = info?.First<StringElement>("WritingApp")?.Data,
        };
    }

    /// <summary>
    /// Enumerate every TrackEntry under /Segment/Tracks with its
    /// TrackNumber + TrackType + CodecID. Consumers route frames to the
    /// matching codec by <see cref="MatroskaTrack.CodecId"/>.
    /// </summary>
    public IEnumerable<MatroskaTrack> Tracks => Walk(ReadTracks());

    private IEnumerable<MatroskaTrack> ReadTracks()
    {
        // /Segment is the Matroska body root; /Segment/Tracks holds the
        // TrackEntry list. Either may be absent in pathological files -
        // return nothing in that case rather than throwing so callers
        // can safely walk any input stream.
        var tracksMaster = _doc.First<MasterElement>("/Segment/Tracks");
        if (tracksMaster is null) yield break;
        foreach (var entry in tracksMaster.Find<MasterElement>("TrackEntry"))
        {
            var trackNumber = entry.First<UintElement>("TrackNumber")?.Data;
            var trackType = entry.First<UintElement>("TrackType")?.Data;
            var codecId = entry.First<StringElement>("CodecID")?.Data;
            // A TrackEntry without a codec ID is malformed - skip quietly.
            if (trackNumber is null || trackType is null || codecId is null) continue;
            var codecPrivate = entry.First<BinaryElement>("CodecPrivate");
            var packing = PackingOf(entry);
            bool readable = packing.All(p => p.Algorithm is DeflateAlgorithm or StrippedAlgorithm);   // the track is listed either way; its frames are refused
            var video = entry.First<MasterElement>("Video");
            var audio = entry.First<MasterElement>("Audio");
            var colour = video?.First<MasterElement>("Colour");
            yield return new MatroskaTrack
            {
                TrackNumber = trackNumber.Value,
                TrackType = trackType.Value,
                CodecId = codecId,
                CodecPrivate = codecPrivate == null ? null : readable ? Unpack(ReadBinary(codecPrivate), packing, PrivateScope) : ReadBinary(codecPrivate),
                DefaultDurationNs = entry.First<UintElement>("DefaultDuration")?.Data,
                CodecDelayNs = entry.First<UintElement>("CodecDelay")?.Data,
                SeekPreRollNs = entry.First<UintElement>("SeekPreRoll")?.Data,
                PixelWidth = video?.First<UintElement>("PixelWidth")?.Data,
                PixelHeight = video?.First<UintElement>("PixelHeight")?.Data,
                DisplayWidth = video?.First<UintElement>("DisplayWidth")?.Data,
                DisplayHeight = video?.First<UintElement>("DisplayHeight")?.Data,
                DisplayUnit = video?.First<UintElement>("DisplayUnit")?.Data,
                PoseRoll = video?.First<MasterElement>("Projection")?.First<FloatElement>("ProjectionPoseRoll")?.Data,
                AlphaMode = video?.First<UintElement>("AlphaMode")?.Data,
                ColourMatrixCoefficients = colour?.First<UintElement>("MatrixCoefficients")?.Data,
                ColourTransferCharacteristics = colour?.First<UintElement>("TransferCharacteristics")?.Data,
                ColourPrimaries = colour?.First<UintElement>("Primaries")?.Data,
                ColourRange = colour?.First<UintElement>("Range")?.Data,
                SamplingFrequency = audio?.First<FloatElement>("SamplingFrequency")?.Data,
                Channels = audio?.First<UintElement>("Channels")?.Data,
                BitDepth = audio?.First<UintElement>("BitDepth")?.Data,
            };
        }
    }

    /// <summary>
    /// Enumerate every codec frame in the document in cluster + block order.
    /// Yields one <see cref="MatroskaFrame"/> per SimpleBlock / Block
    /// (or per laced sub-frame when the block uses Xiph / fixed / EBML
    /// lacing). Timestamps are resolved against each enclosing cluster's
    /// Timestamp child.
    /// </summary>
    /// <remarks>
    /// This is the core demux call for downstream codec decoders. Filter
    /// by <see cref="MatroskaFrame.TrackNumber"/> to route packets to the
    /// right codec. Units of the <see cref="MatroskaFrame.Timestamp"/>
    /// field are Matroska ticks - multiply by /Segment/Info/TimestampScale
    /// (ns per tick; 1_000_000 in most WebM files so ticks = ms) to get
    /// nanoseconds. Frames that the file stores without their common first bytes or
    /// compressed with zlib (ContentEncodings, as mkvmerge can write them) come out as they were.
    /// A file that ends too early gives the frames of its whole blocks: the enumeration ends there, without an exception,
    /// and <see cref="IsCutOff"/> says so afterwards.
    /// </remarks>
    /// <exception cref="InvalidDataException">The file is damaged: a size runs past the end of the file, but not that of an element around it.</exception>
    /// <exception cref="NotSupportedException">A track is encrypted, or compressed with bzlib or lzo1x.</exception>
    public IEnumerable<MatroskaFrame> Frames => Walk(ReadFrames());

    /// <summary>
    /// The file ends before the film does, as a stopped download or recording leaves it: its last block, or a cluster or segment with a known size, runs past the end of the file. Only known
    /// once <see cref="Frames"/> has been read to its end; false before. (In a file whose sizes are all unknown, as live recordings have them, only a block that is cut shows it, and a damaged
    /// size of one looks the same.)
    /// </summary>
    public bool IsCutOff { get; private set; }

    /// <summary>Whether an element ends behind the end of the file; null: its size is unknown, it goes on as long as there is something.</summary>
    private bool? RunsPast(BaseElement element) => element.Size == null ? null : element.DataSize > _length - element.DataOffset;

    /// <summary>The end of the file cuts through the element: it runs past it, and so does everything around it whose size is known. Otherwise its size is damaged.</summary>
    private bool CutsThrough(BaseElement element, BaseElement? cluster, BaseElement? segment)
        => RunsPast(element) == true && (cluster == null || RunsPast(cluster) != false) && (segment == null || RunsPast(segment) != false);

    private IEnumerable<MatroskaFrame> ReadFrames()
    {
        IsCutOff = false;
        var segment = _doc.First<MasterElement>("/Segment");
        var packings = new Dictionary<ulong, List<Packing>>();
        foreach (var entry in _doc.First<MasterElement>("/Segment/Tracks")?.Find<MasterElement>("TrackEntry") ?? [])
            if (entry.First<UintElement>("TrackNumber")?.Data is { } number && PackingOf(entry) is { Count: > 0 } packing) packings[number] = packing;
        MatroskaFrame Plain(MatroskaFrame f) => packings.TryGetValue(f.TrackNumber, out var p) ? f with { Data = Unpack(f.Data, p, FrameScope) } : f;
        foreach (var cluster in _doc.Find<MasterElement>("/Segment/Cluster"))
        {
            bool past = RunsPast(cluster) == true;
            if (past && segment != null && RunsPast(segment) == false) throw new InvalidDataException("Matroska: a cluster runs past the end of the file, but the segment around it does not.");
            var timestamp = cluster.First<UintElement>("Timestamp");
            if (timestamp != null && CutsThrough(timestamp, cluster, segment))
            {
                IsCutOff = true;
                yield break;
            }
            long clusterTs = (long)(timestamp?.Data ?? 0UL);
            foreach (var child in cluster.Children)
            {
                if (CutsThrough(child, cluster, segment))
                {
                    IsCutOff = true;
                    yield break;
                }
                // SimpleBlock (id 0xA3) and BlockGroup/Block (id 0xA1)
                // are the two places frame bytes live. We dispatch on
                // element ID rather than name so a future alias doesn't
                // silently break the walk.
                if (child.Id == 0xA3UL && child is BinaryElement simple)
                {
                    foreach (var f in ParseBlockElement(simple, clusterTs, isSimpleBlock: true))
                        yield return Plain(f);
                }
                else if (child.Id == 0xA0UL && child is MasterElement blockGroup)
                {
                    var block = blockGroup.First<BinaryElement>("Block");
                    if (block is null) continue;
                    byte[]? additional = null;
                    var additions = blockGroup.First<MasterElement>("BlockAdditions");
                    if (additions != null)
                        foreach (var more in additions.Find<MasterElement>("BlockMore"))
                        {
                            ulong addId = more.First<UintElement>("BlockAddID")?.Data ?? 1UL;   // default 1
                            var data = more.First<BinaryElement>("BlockAdditional");
                            if (addId == 1 && data != null) { additional = ReadBinary(data); break; }
                        }
                    long? discard = blockGroup.First<IntElement>("DiscardPadding")?.Data;
                    foreach (var f in ParseBlockElement(block, clusterTs, isSimpleBlock: false))
                        yield return additional == null && discard == null ? Plain(f) : Plain(f) with { BlockAdditional = additional, DiscardPaddingNs = discard };
                }
            }
            IsCutOff = past;
        }
        if (segment != null && RunsPast(segment) == true) IsCutOff = true;
    }

    /// <summary>One way a track's data was packed (ContentEncoding): what of it, and ContentCompAlgo with its settings (<see cref="Encrypted"/>: not compressed but encrypted).</summary>
    private readonly record struct Packing(ulong Scope, int Algorithm, byte[] Settings);
    private const int DeflateAlgorithm = 0, StrippedAlgorithm = 3, Encrypted = -1;
    private const ulong FrameScope = 1, PrivateScope = 2;

    /// <summary>A TrackEntry's packings in the order to undo them, the highest ContentEncodingOrder first; empty for almost every file.</summary>
    private List<Packing> PackingOf(MasterElement entry)
        => (entry.First<MasterElement>("ContentEncodings")?.Find<MasterElement>("ContentEncoding") ?? [])
            .OrderByDescending(e => e.First<UintElement>("ContentEncodingOrder")?.Data ?? 0UL)
            .Select(e =>
            {
                var compression = e.First<MasterElement>("ContentCompression");
                var settings = compression?.First<BinaryElement>("ContentCompSettings");
                bool encrypted = (e.First<UintElement>("ContentEncodingType")?.Data ?? 0UL) != 0;
                return new Packing(e.First<UintElement>("ContentEncodingScope")?.Data ?? FrameScope,
                    encrypted ? Encrypted : (int)(compression?.First<UintElement>("ContentCompAlgo")?.Data ?? 0UL), settings == null ? [] : ReadBinary(settings));
            }).ToList();

    /// <summary>The data as it was before <paramref name="packing"/>, for the packings that apply to <paramref name="scope"/>.</summary>
    private byte[] Unpack(byte[] data, List<Packing> packing, ulong scope)
    {
        foreach (var p in packing)
        {
            if ((p.Scope & scope) == 0) continue;
            switch (p.Algorithm)
            {
                case StrippedAlgorithm:
                    data = [.. p.Settings, .. data];
                    break;
                case DeflateAlgorithm:
                {
                    using var inflated = new MemoryStream();
                    using (var zlib = new ZLibStream(new MemoryStream(data, writable: false), CompressionMode.Decompress))
                    {
                        var part = new byte[81920];
                        for (int n; (n = zlib.Read(part, 0, part.Length)) > 0;)
                        {
                            Limits.CheckOutput("Matroska: a compressed packet", inflated.Length + n);
                            inflated.Write(part, 0, n);
                        }
                    }
                    data = inflated.ToArray();
                    break;
                }
                default:
                    throw new NotSupportedException(p.Algorithm == Encrypted ? "Matroska: the track is encrypted." : $"Matroska: ContentCompAlgo {p.Algorithm}: tracks packed with zlib or header stripping are read.");
            }
        }
        return data;
    }

    /// <summary>All bytes of a binary element's body.</summary>
    private byte[] ReadBinary(BinaryElement element)
    {
        CheckSize(element);
        var s = element.Data;
        var buf = new byte[s.Length];
        s.Position = 0;
        int read = 0;
        while (read < buf.Length)
        {
            int got = s.Read(buf, read, buf.Length - read);
            if (got <= 0) break;
            read += got;
        }
        return read == buf.Length ? buf : buf.AsSpan(0, read).ToArray();
    }

    /// <summary>Read the binary element's bytes and hand them to the parser.</summary>
    private IEnumerable<MatroskaFrame> ParseBlockElement(BinaryElement element, long clusterTimestamp, bool isSimpleBlock)
        => MatroskaBlockParser.Parse(ReadBinary(element), clusterTimestamp, isSimpleBlock);
}

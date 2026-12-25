// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The container of an AVIF file (ISO/IEC 23000-22 MIAF on ISO/IEC 23008-12 HEIF, and AOMedia's AV1 Image File Format): the items of the 'meta' box with their
// places, properties and references, and the tracks of an image sequence. Container metadata only, on the host, as for MP4; the coded pictures are located, not read.

using System.Buffers.Binary;
using System.Text;
using SpawnDev.Codecs.Container.Mp4;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>A property of an item: its box.</summary>
internal readonly record struct AvifProperty(string Type, byte[] Data, bool Essential);

/// <summary>An item of the 'meta' box.</summary>
internal sealed class AvifItem
{
    public required uint Id { get; init; }
    public string Type = "", ContentType = "";
    /// <summary>iloc's construction method: 0 = offsets in the file, 1 = in the idat box, 2 = in another item (reference iloc).</summary>
    public int Construction;
    public readonly List<(long Offset, long Length)> Extents = new();
    public readonly List<AvifProperty> Properties = new();
    /// <summary>The items this one refers to, by the kind of reference.</summary>
    public readonly Dictionary<string, List<uint>> References = new();
    /// <summary>For an item that is not in the file but follows from others (the alpha of a sample transform): what it is made of.</summary>
    public AvifItem[]? Parts;

    public byte[]? Property(string type)
    {
        foreach (var p in Properties) if (p.Type == type) return p.Data;
        return null;
    }

    public bool RefersTo(string kind, uint id) => References.TryGetValue(kind, out var ids) && ids.Contains(id);

    /// <summary>ispe: the size of the picture the item gives.</summary>
    public (int Width, int Height) Size
    {
        get
        {
            byte[]? d = Property("ispe");
            if (d is not { Length: >= 12 }) throw AvifFile.Damaged($"item {Id} has no size (ispe)");
            uint w = BinaryPrimitives.ReadUInt32BigEndian(d.AsSpan(4)), h = BinaryPrimitives.ReadUInt32BigEndian(d.AsSpan(8));
            if (w == 0 || h == 0 || (ulong)w * h > int.MaxValue / 4) throw AvifFile.Damaged($"item {Id} is {w}x{h}");
            return ((int)w, (int)h);
        }
    }
}

/// <summary>The colour description of a 'colr' box of type nclx.</summary>
internal readonly record struct AvifNclx(int Primaries, int Transfer, int Matrix, bool FullRange);

/// <summary>What an AVIF file has: read with <see cref="Read"/>.</summary>
internal sealed class AvifFile
{
    private static readonly string[] AlphaTypes = { "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha", "urn:mpeg:hevc:2015:auxid:1" };

    private readonly byte[] _data;
    private readonly Dictionary<uint, AvifItem> _items = new();
    /// <summary>The file names the brand 'tmap', which one with a gain map has to.</summary>
    private bool _saysGainMap;
    /// <summary>The groups of items that stand for each other ('altr'), the preferred one first.</summary>
    private readonly List<uint[]> _alternatives = new();
    private (int Start, int Length) _idat;
    private uint _primary;

    /// <summary>The file is an image sequence and is shown as one (the major brand is avis, as libavif and the browsers decide it, or it has nothing else).</summary>
    public bool Animated => ColorTrack != null && (MajorBrand == "avis" || Primary == null);
    public string MajorBrand = "";
    /// <summary>The item to show, or null when the file has only tracks.</summary>
    public AvifItem? Primary { get; private set; }
    /// <summary>The item with the primary's alpha, or null.</summary>
    public AvifItem? Alpha { get; private set; }
    /// <summary>An item by its number, or null.</summary>
    public AvifItem? Find(uint id) => _items.GetValueOrDefault(id);
    /// <summary>The tracks of an image sequence.</summary>
    public Mp4Track? ColorTrack, AlphaTrack;
    /// <summary>The colours are already multiplied with alpha.</summary>
    public bool Premultiplied { get; private set; }
    /// <summary>The tmap item that makes another picture of the primary with a gain map, and the map; null when there is none that counts (<see cref="FindGainMap"/>).</summary>
    public AvifItem? ToneMapped, GainMap;
    /// <summary>The file also has a gain map: the base picture is what is decoded, unless the caller asks for more.</summary>
    public bool HasGainMap => GainMap != null && !Animated;

    /// <summary>Where the meta box ends.</summary>
    private int _metaEnd;

    private AvifFile(byte[] data) => _data = data;

    // ------------------------------------------------------------------
    // Reading
    // ------------------------------------------------------------------

    /// <summary>Read the container; anything wrong with it is an <see cref="ImageDecodeException"/>.</summary>
    public static AvifFile Read(byte[] data)
    {
        try
        {
            var file = new AvifFile(data);
            file.ReadBoxes();
            return file;
        }
        catch (InvalidDataException e) { throw Damaged(e.Message); }
        // a box that is shorter than what it says it holds
        catch (Exception e) when (e is IndexOutOfRangeException or ArgumentException or OverflowException) { throw Damaged("a box ends too early"); }
    }

    internal static ImageDecodeException Damaged(string what) => new(ImageFormat.Avif, what);

    private readonly record struct Box(string Type, int Start, int End)
    {
        public int Length => End - Start;
    }

    /// <summary>The boxes in a part of the file. <paramref name="top"/>: of the file itself, where the pictures' data may be cut: what is there may be enough for the first layers.</summary>
    private List<Box> Boxes(int start, int end, bool top = false)
    {
        var list = new List<Box>();
        int p = start;
        while (p + 8 <= end)
        {
            long size = U32(p);
            string type = Text(p + 4, 4);
            int header = 8;
            if (size == 1) { size = checked((long)BinaryPrimitives.ReadUInt64BigEndian(_data.AsSpan(p + 8))); header = 16; }
            else if (size == 0) size = end - p;
            if (top && type == "mdat" && size > end - p) size = end - p;
            if (size < header || size > end - p) throw new InvalidDataException($"box '{type}' at {p} has {size} bytes, {end - p} are left");
            list.Add(new Box(type, p + header, p + (int)size));
            p += (int)size;
        }
        return list;
    }

    private uint U32(int at) => BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan(at));
    private int U16(int at) => BinaryPrimitives.ReadUInt16BigEndian(_data.AsSpan(at));
    private string Text(int at, int length) => Encoding.Latin1.GetString(_data, at, length);
    /// <summary>An item number: 16 bits, or 32 in the newer versions of a box.</summary>
    private uint Id(ref int at, bool wide)
    {
        uint id = wide ? U32(at) : (uint)U16(at);
        at += wide ? 4 : 2;
        return id;
    }
    private long Number(ref int at, int bytes)
    {
        ulong v = 0;
        for (int i = 0; i < bytes; i++) v = v << 8 | _data[at++];
        return checked((long)v);
    }
    private string CString(ref int at, int end)
    {
        int zero = Array.IndexOf(_data, (byte)0, at, end - at);
        if (zero < 0) zero = end;
        string s = Text(at, zero - at);
        at = Math.Min(zero + 1, end);
        return s;
    }

    private AvifItem Item(uint id) => _items.TryGetValue(id, out var item) ? item : _items[id] = new AvifItem { Id = id };

    private void ReadBoxes()
    {
        var top = Boxes(0, _data.Length, top: true);
        if (top.Count == 0 || top[0].Type != "ftyp") throw new InvalidDataException("no file type box");
        var brands = new List<string>();
        for (int p = top[0].Start; p + 4 <= top[0].End; p += 4) if (p != top[0].Start + 4) brands.Add(Text(p, 4));
        MajorBrand = brands[0];
        _saysGainMap = brands.Contains("tmap");
        if (!brands.Contains("avif") && !brands.Contains("avis")) throw new InvalidDataException($"brand '{MajorBrand}' without 'avif' or 'avis'");

        foreach (var box in top)
            if (box.Type == "meta") { ReadMeta(box); _metaEnd = box.End; break; }
        if (top.Any(b => b.Type == "moov"))
        {
            var tracks = Mp4Demuxer.Read(_data);
            if (tracks.Any(t => t.IsCutOff)) throw new InvalidDataException("the file ends before the animation's last picture");
            ColorTrack = tracks.FirstOrDefault(t => t.SampleEntry == "av01" && t.Samples.Count > 0 && !t.References.ContainsKey("auxl"));
            if (ColorTrack != null)
            {
                uint id = ColorTrack.TrackId;
                AlphaTrack = tracks.FirstOrDefault(t => t.SampleEntry == "av01" && t.References.TryGetValue("auxl", out var ids) && ids.Contains(id) && IsAlpha(t.SampleEntryBoxes.GetValueOrDefault("auxi")));
                if (AlphaTrack != null) Premultiplied = Animated && ColorTrack.References.TryGetValue("prem", out var prem) && prem.Contains(AlphaTrack.TrackId);
            }
        }
        if (Primary == null && ColorTrack == null) throw new InvalidDataException("no picture: neither a primary item nor an AV1 track");
    }

    private void ReadMeta(Box meta)
    {
        var boxes = Boxes(meta.Start + 4, meta.End);
        var properties = new List<(string Type, byte[] Data)>();   // (shared by the items that have them)
        var links = new List<Box>();
        bool found = false;
        foreach (var box in boxes)
        {
            int p = box.Start + 4, version = _data[box.Start];
            switch (box.Type)
            {
                case "pitm":
                    _primary = Id(ref p, version != 0);
                    found = true;
                    break;
                case "idat":
                    _idat = (box.Start, box.Length);
                    break;
                case "iloc":
                    ReadLocations(p, version);
                    break;
                case "iinf":
                    foreach (var infe in Boxes(p + (version == 0 ? 2 : 4), box.End))
                    {
                        int q = infe.Start + 4, v = _data[infe.Start];
                        if (infe.Type != "infe" || v < 2) continue;
                        var item = Item(Id(ref q, v > 2));
                        item.Type = Text(q + 2, 4);   // behind item_protection_index
                        q += 6;
                        CString(ref q, infe.End);
                        if (item.Type == "mime") item.ContentType = CString(ref q, infe.End);
                    }
                    break;
                case "iref":
                    foreach (var r in Boxes(p, box.End))
                    {
                        int q = r.Start;
                        var from = Item(Id(ref q, version != 0));
                        int count = U16(q);
                        q += 2;
                        if (!from.References.TryGetValue(r.Type, out var to)) from.References[r.Type] = to = new();
                        for (int i = 0; i < count; i++) to.Add(Id(ref q, version != 0));
                    }
                    break;
                case "grpl":
                    foreach (var g in Boxes(box.Start, box.End))
                    {
                        if (g.Type != "altr") continue;
                        int q = g.Start + 8;   // version and flags, the group's number
                        uint entities = U32(q);
                        if (entities > (g.End - q - 4) / 4) throw new InvalidDataException("a group with fewer items than it says");
                        var ids = new uint[entities];
                        for (int i = 0; i < ids.Length; i++) ids[i] = U32(q + 4 + 4 * i);
                        _alternatives.Add(ids);
                    }
                    break;
                case "iprp":
                    foreach (var b in Boxes(box.Start, box.End))
                        if (b.Type == "ipco") properties = Boxes(b.Start, b.End).Select(x => (x.Type, _data.AsSpan(x.Start, x.Length).ToArray())).ToList();
                        else if (b.Type == "ipma") links.Add(b);
                    break;
            }
        }
        foreach (var box in links)
        {
            int p = box.Start + 4;
            bool wideIds = _data[box.Start] != 0, wideIndexes = (_data[box.Start + 3] & 1) != 0;
            uint count = U32(p);
            p += 4;
            for (uint k = 0; k < count; k++)
            {
                var item = Item(Id(ref p, wideIds));
                int n = _data[p++];
                for (int i = 0; i < n; i++)
                {
                    int v = wideIndexes ? U16(p) : _data[p] << 8 & 0x8000 | _data[p] & 0x7F;
                    p += wideIndexes ? 2 : 1;
                    int index = v & 0x7FFF;
                    if (index == 0) continue;
                    if (index > properties.Count) throw new InvalidDataException($"item {item.Id} has property {index} of {properties.Count}");
                    item.Properties.Add(new AvifProperty(properties[index - 1].Type, properties[index - 1].Data, (v & 0x8000) != 0));
                }
            }
        }

        if (!found) return;
        if (!_items.TryGetValue(_primary, out var primary) || primary.Type.Length == 0) throw new InvalidDataException($"the primary item {_primary} is not there");
        Primary = primary;
        Alpha = AlphaOf(primary);
        if (Alpha != null) Premultiplied = primary.RefersTo("prem", Alpha.Id);
        FindGainMap();
        FindSampleTransform();
    }

    /// <summary>The item with another one's alpha, or null.</summary>
    private AvifItem? AlphaOf(AvifItem item)
    {
        if (_items.Values.FirstOrDefault(i => i.RefersTo("auxl", item.Id) && IsAlpha(i.Property("auxC"))) is { } own) return own;
        // a grid whose cells have alpha each, instead of one alpha grid
        if (item.Type != "grid" || !item.References.TryGetValue("dimg", out var cells)) return null;
        var alphas = cells.Select(c => _items.Values.FirstOrDefault(i => i.RefersTo("auxl", c) && IsAlpha(i.Property("auxC")))).ToList();
        if (alphas.Count == 0 || alphas.Any(a => a == null)) return null;
        var grid = new AvifItem { Id = 0, Type = "grid", Construction = item.Construction };
        grid.Extents.AddRange(item.Extents);
        grid.References["dimg"] = alphas.Select(a => a!.Id).ToList();
        grid.Properties.AddRange(item.Properties.Where(p => p.Type == "ispe"));
        return grid;
    }

    /// <summary>Whether a group of alternatives names an item before the primary one.</summary>
    private bool IsPreferred(AvifItem item) => _alternatives.Any(g => Array.IndexOf(g, item.Id) is >= 0 and var at && Array.IndexOf(g, _primary) > at);

    /// <summary>
    /// The gain map, by libavif's rules: the file has the brand tmap, and a tmap item made of the primary and one other item, of a version that is known here, in a group of
    /// alternatives that names it before the primary. Others are left alone, as the format asks of readers that do not know them. Whether the numbers make sense is seen when somebody
    /// wants them.
    /// </summary>
    private void FindGainMap()
    {
        if (!_saysGainMap) return;
        foreach (var item in _items.Values)
        {
            if (item.Type != "tmap" || !item.References.TryGetValue("dimg", out var from) || from.Count != 2 || from[0] != _primary || from[1] == _primary) continue;
            if (!IsPreferred(item) || !_items.TryGetValue(from[1], out var map) || map.Type is not ("av01" or "grid") || item.Extents.Count == 0) continue;
            byte[] data;
            try { data = Data(item); }
            catch (ImageDecodeException) { continue; }
            if (!AvifToneMap.IsKnown(data)) continue;
            (ToneMapped, GainMap) = (item, map);
            return;
        }
    }

    // ------------------------------------------------------------------
    // Sample transforms
    // ------------------------------------------------------------------

    /// <summary>The sato item to show instead of the primary one (or the primary itself), and what is wrong with it, if anything is.</summary>
    private AvifItem? _transformed;
    private ImageDecodeException? _transformedWrong;

    /// <summary>
    /// A sato item that a group of alternatives names before the primary: a reader takes the first entry it can show. One that cannot be computed here (another version, an unknown operator,
    /// inputs of another codec) is passed over like by a reader that does not know sato at all; one of the known form with damaged data is an error for who wants to see it.
    /// </summary>
    private void FindSampleTransform()
    {
        foreach (var item in _items.Values)
        {
            if (item.Type != "sato" || item.Id != _primary && !IsPreferred(item)) continue;
            try { TransformOf(item); }
            catch (NotSupportedException) { continue; }
            catch (ImageDecodeException e) { _transformedWrong = e; }
            _transformed = item;
            return;
        }
    }

    /// <summary>The item to show, its alpha, and whether the colours are multiplied with it. (For still pictures.)</summary>
    /// <param name="primaryOnly">Not the one that is computed from others, though the file prefers it.</param>
    public (AvifItem Item, AvifItem? Alpha, bool Premultiplied) Shown(bool primaryOnly)
    {
        if (_transformed == null || primaryOnly && _transformed != Primary) return (Primary!, Alpha, Premultiplied);
        if (_transformedWrong != null) throw _transformedWrong;
        if (_transformed.Size != Primary!.Size) throw Damaged($"the picture that is computed is {_transformed.Size.Width}x{_transformed.Size.Height}, the primary {Primary.Size.Width}x{Primary.Size.Height}");
        if (AlphaOf(_transformed) is { } own) return (_transformed, own, _transformed.RefersTo("prem", own.Id));
        // its inputs' alpha pictures, computed in the same way
        var inputs = TransformOf(_transformed).Inputs;
        var alphas = inputs.Select(AlphaOf).ToArray();
        if (alphas.All(a => a == null)) return (_transformed, Alpha, Premultiplied);
        if (alphas.Any(a => a == null)) throw Damaged("a sample transform of pictures with alpha and without");
        var alpha = new AvifItem { Id = 0, Type = "sato", Construction = _transformed.Construction, Parts = alphas! };
        alpha.Extents.AddRange(_transformed.Extents);
        alpha.Properties.AddRange(_transformed.Properties.Where(p => p.Type is "ispe" or "pixi"));
        return (_transformed, alpha, inputs[0].RefersTo("prem", alphas[0]!.Id));
    }

    /// <summary>What a sato item computes from what. What is not known here is a <see cref="NotSupportedException"/>, what is wrong an <see cref="ImageDecodeException"/>.</summary>
    public AvifSampleTransform TransformOf(AvifItem item)
    {
        CheckEssential(item);
        byte[] data = Data(item);
        if (!AvifExpression.IsKnown(data)) throw new NotSupportedException("AVIF: a sample transform of another version, or not in 32 bits, is not computed here.");
        AvifItem[] inputs;
        if (item.Parts != null) inputs = item.Parts;
        else
        {
            if (!item.References.TryGetValue("dimg", out var ids) || ids.Count is 0 or > 32) throw Damaged("a sample transform without inputs, or with more than 32");
            inputs = ids.Select(id => _items.TryGetValue(id, out var input) ? input : throw Damaged($"input {id} of a sample transform is not there")).ToArray();
        }
        foreach (var input in inputs)
        {
            if (input.Type is not ("av01" or "grid")) throw new NotSupportedException($"AVIF: a sample transform of items of type '{input.Type}' is not computed here.");
            CheckEssential(input);
            if (input.Size != item.Size) throw Damaged($"input {input.Id} of a sample transform is {input.Size.Width}x{input.Size.Height}, the result {item.Size.Width}x{item.Size.Height}");
        }
        // (its turns and mirrorings are the primary's, as in libavif, which does not take a clean aperture here either)
        if (item != Primary && item.Property("clap") != null) throw new NotSupportedException("AVIF: a sample transform with a clean aperture of its own is not computed here.");
        // pixi: version and flags, how many channels, the bits of each
        if (item.Property("pixi") is not { Length: >= 6 } pixi || pixi[4] == 0 || pixi.Length < 5 + pixi[4]) throw Damaged("a sample transform that does not say its depth (pixi)");
        int depth = pixi[5];
        if (pixi.AsSpan(5, pixi[4]).IndexOfAnyExcept((byte)depth) >= 0) throw Damaged("a sample transform with channels of different depths");
        if (depth is not (8 or 10 or 12 or 16)) throw new NotSupportedException($"AVIF: a sample transform to {depth} bits is not computed here.");
        return new AvifSampleTransform(AvifExpression.Read(data, inputs.Length), inputs, depth);
    }

    /// <summary>The first picture an item is computed from, or the item: what says the chroma format, and what is divided into cells.</summary>
    private AvifItem Plain(AvifItem item) => item.Type != "sato" ? item : item.Parts?[0] ?? (item.References.TryGetValue("dimg", out var ids) && ids.Count > 0 && _items.TryGetValue(ids[0], out var input) ? input : item);

    /// <summary>The cells the shown picture, or the first one it is computed from, is coded in.</summary>
    public (int Columns, int Rows) Grid(AvifItem shown)
    {
        var (columns, rows, _) = Cells(Plain(shown));
        return (columns, rows);
    }

    /// <summary>The numbers of the gain map (call it only when there is one).</summary>
    public AvifToneMap ToneMap
    {
        get
        {
            var tone = ToneMapped!;
            if (tone.Size != Primary!.Size) throw Damaged($"the picture with the gain map is {tone.Size.Width}x{tone.Size.Height}, the base {Primary.Size.Width}x{Primary.Size.Height}");
            foreach (string turn in new[] { "clap", "irot", "imir", "pasp" })
                if (tone.Property(turn) != null) throw Damaged($"'{turn}' belongs to the base picture and its gain map, not to the item made of them");
            return AvifToneMap.Read(Data(tone));
        }
    }

    private void ReadLocations(int p, int version)
    {
        int sizes = U16(p);
        p += 2;
        int offsetSize = sizes >> 12, lengthSize = sizes >> 8 & 15, baseSize = sizes >> 4 & 15, indexSize = version is 1 or 2 ? sizes & 15 : 0;
        if (version > 2 || offsetSize > 8 || lengthSize > 8 || baseSize > 8 || indexSize > 8) throw new InvalidDataException("item locations of an unknown form");
        uint count = Id(ref p, version == 2);
        for (uint k = 0; k < count; k++)
        {
            var item = Item(Id(ref p, version == 2));
            item.Extents.Clear();
            if (version != 0) { item.Construction = U16(p) & 15; p += 2; }
            p += 2;   // data_reference_index: this file
            long at = Number(ref p, baseSize);
            int extents = U16(p);
            p += 2;
            for (int i = 0; i < extents; i++)
            {
                p += indexSize;
                long offset = Number(ref p, offsetSize), length = Number(ref p, lengthSize);
                long start = checked(at + offset);
                _ = checked(start + length);   // (sums of a place and a length are taken without a look from here on)
                item.Extents.Add((start, length));
            }
        }
    }

    /// <summary>Whether an auxC or auxi box (version and flags, then the type) says alpha.</summary>
    private static bool IsAlpha(byte[]? aux)
    {
        if (aux == null || aux.Length < 5) return false;
        int end = Array.IndexOf(aux, (byte)0, 4);
        return AlphaTypes.Contains(Encoding.Latin1.GetString(aux, 4, (end < 0 ? aux.Length : end) - 4));
    }

    // ------------------------------------------------------------------
    // Contents
    // ------------------------------------------------------------------

    /// <summary>The bytes of an item.</summary>
    public byte[] Data(AvifItem item) => Bytes(item, 0);

    /// <summary>The bytes of a coded picture up to the end of <paramref name="layer"/>; all where the file does not say where that is.</summary>
    public byte[] Data(AvifItem item, int? layer) => Bytes(item, 0, layer is { } k && LayerSizes(item) is { } sizes && k < sizes.Count ? sizes.Take(k + 1).Sum(n => (long)n) : long.MaxValue);

    /// <summary>The bytes of each layer of a coded picture but the last one's (a1lx); null: it has no layers to choose from, or does not say.</summary>
    public List<uint>? LayerSizes(AvifItem item)
    {
        // (lsel: the one layer that is meant)
        if (item.Type != "av01" || item.Property("a1lx") is not { Length: >= 7 } d || item.Property("lsel") is { Length: >= 2 } lsel && (lsel[0] & lsel[1]) != 255) return null;
        bool large = (d[0] & 1) != 0;
        if (large && d.Length < 13) return null;
        long whole = item.Extents.Sum(e => e.Length == 0 ? Math.Max(0, _data.Length - e.Offset) : Math.Min(e.Length, int.MaxValue)), sum = 0;
        var sizes = new List<uint>();
        for (int k = 0; k < 3; k++)
        {
            uint n = large ? BinaryPrimitives.ReadUInt32BigEndian(d.AsSpan(1 + 4 * k)) : BinaryPrimitives.ReadUInt16BigEndian(d.AsSpan(1 + 2 * k));
            if (n == 0 || (sum += n) >= whole) break;
            sizes.Add(n);
        }
        return sizes.Count > 0 ? sizes : null;
    }

    /// <summary>The coded pictures of an item: itself, a grid's cells, or those of what it is computed from.</summary>
    private IEnumerable<AvifItem> AllCoded(AvifItem item) => item.Type == "sato" ? TransformOf(item).Inputs.SelectMany(AllCoded) : Cells(item).Cells;

    /// <summary>How much of the file, from its start, each layer of the picture needs (<see cref="AvifFileInfo.LayerEnds"/>).</summary>
    public IReadOnlyList<long>? LayerEnds(bool primaryOnly)
    {
        if (Animated || !_items.Values.Any(i => i.Property("a1lx") != null)) return null;
        var shown = Shown(primaryOnly);
        var items = new[] { shown.Item, shown.Alpha }.Where(i => i != null).SelectMany(i => AllCoded(i!)).Select(i => (Item: i, Sizes: LayerSizes(i))).ToList();
        int layers = 1 + items.Max(i => i.Sizes?.Count ?? 0);
        if (layers == 1) return null;
        var ends = new long[layers];
        for (int k = 0; k < layers; k++)
        {
            ends[k] = _metaEnd;
            foreach (var (item, sizes) in items)
            {
                if (item.Construction == 1) continue;   // (in the meta box)
                long left = sizes != null && k < sizes.Count ? sizes.Take(k + 1).Sum(n => (long)n) : long.MaxValue, end = item.Construction == 0 ? 0 : _data.Length;
                if (item.Construction == 0)
                    foreach (var (offset, size) in item.Extents)
                    {
                        long n = Math.Min(left, size == 0 ? Math.Max(0, _data.Length - offset) : size);
                        if (n > 0) end = Math.Max(end, offset + n);
                        left -= n;
                    }
                ends[k] = Math.Max(ends[k], end);
            }
        }
        return ends;
    }

    /// <summary>The first <paramref name="most"/> bytes of an item (all: when it has no more); <paramref name="depth"/> counts the items around it.</summary>
    private byte[] Bytes(AvifItem item, int depth, long most = long.MaxValue)
    {
        if (depth > 4) throw Damaged("items that contain each other");
        byte[] source = _data;
        int start = 0, length = _data.Length;
        if (item.Construction == 1) (start, length) = _idat;
        else if (item.Construction == 2)
        {
            if (!item.References.TryGetValue("iloc", out var from) || from.Count == 0 || !_items.TryGetValue(from[0], out var outer)) throw Damaged($"item {item.Id} lies in an item that is not there");
            source = Bytes(outer, depth + 1);
            length = source.Length;
        }
        else if (item.Construction != 0) throw Damaged($"item {item.Id} has construction method {item.Construction}");
        var parts = new List<(int At, int Length)>();
        long total = 0;
        foreach (var (offset, size) in item.Extents)
        {
            if (total >= most) break;
            long n = Math.Min(size == 0 ? length - offset : size, most - total);   // (0: all that follows)
            if (offset < 0 || n < 0 || n > length - offset) throw Damaged($"item {item.Id} ends behind the end of the file");
            parts.Add(((int)(start + offset), (int)n));
            total += n;
        }
        if (total == 0 || total > length) throw Damaged($"item {item.Id} has {total} bytes");
        var data = new byte[total];
        int at = 0;
        foreach (var (from, n) in parts)
        {
            Array.Copy(source, from, data, at, n);
            at += n;
        }
        return data;
    }

    /// <summary>The coded pictures an item is made of, row by row: one, or a grid's cells.</summary>
    public (int Columns, int Rows, List<AvifItem> Cells) Cells(AvifItem item)
    {
        CheckEssential(item);
        if (item.Type == "av01") return (1, 1, new List<AvifItem> { item });
        if (item.Type != "grid") throw new NotSupportedException($"AVIF: items of type '{item.Type}' are not decoded here.");
        byte[] grid = Data(item);
        // version 0, flags (1: 32-bit sizes), rows - 1, columns - 1, width, height
        if (grid.Length < 8 || grid[0] != 0) throw Damaged("a grid of an unknown form");
        int rows = grid[2] + 1, columns = grid[3] + 1;
        var (width, height) = item.Size;
        bool wide = (grid[1] & 1) != 0;
        if (wide && grid.Length < 12) throw Damaged("a grid without its size");
        long w = wide ? BinaryPrimitives.ReadUInt32BigEndian(grid.AsSpan(4)) : BinaryPrimitives.ReadUInt16BigEndian(grid.AsSpan(4));
        long h = wide ? BinaryPrimitives.ReadUInt32BigEndian(grid.AsSpan(8)) : BinaryPrimitives.ReadUInt16BigEndian(grid.AsSpan(6));
        if (w != width || h != height) throw Damaged($"a grid of {w}x{h} in an item of {width}x{height}");
        if (!item.References.TryGetValue("dimg", out var ids) || ids.Count != rows * columns) throw Damaged($"a grid of {columns}x{rows} with {ids?.Count ?? 0} cells");
        var cells = new List<AvifItem>();
        foreach (uint id in ids)
        {
            if (!_items.TryGetValue(id, out var cell) || cell.Type != "av01") throw Damaged($"cell {id} of the grid is not an AV1 picture");
            CheckEssential(cell);
            cells.Add(cell);
        }
        return (columns, rows, cells);
    }

    /// <summary>A property a reader must know to show the item: HEIF forbids to show it without.</summary>
    private static void CheckEssential(AvifItem item)
    {
        foreach (var p in item.Properties)
            if (p.Essential && p.Type is not ("ispe" or "pixi" or "av1C" or "colr" or "irot" or "imir" or "clap" or "pasp" or "auxC" or "a1op" or "lsel" or "a1lx" or "clli" or "mdcv" or "cclv" or "amve"))
                throw new NotSupportedException($"AVIF: the property '{p.Type}' is needed to show this file and is not known here.");
    }

    /// <summary>The first item with an av1C box that <paramref name="item"/> is made of: a grid's own properties may lack what its cells say.</summary>
    private AvifItem Coded(AvifItem item)
    {
        item = Plain(item);
        return item.Type == "grid" && item.References.TryGetValue("dimg", out var ids) && ids.Count > 0 && _items.TryGetValue(ids[0], out var cell) ? cell : item;
    }

    /// <summary>The av1C box of the picture that is shown.</summary>
    public byte[] Configuration => (Animated ? ColorTrack!.SampleEntryBoxes.GetValueOrDefault("av1C") : Coded(Primary!).Property("av1C"))
        is { Length: >= 4 } av1C ? av1C : throw Damaged("no AV1 configuration (av1C)");

    public (int Width, int Height) Size
    {
        get
        {
            if (!Animated) return Primary!.Size;
            if (ColorTrack!.Width <= 0 || ColorTrack.Height <= 0) throw Damaged("a track without a size");
            return (ColorTrack.Width, ColorTrack.Height);
        }
    }

    /// <summary>The colr boxes of the picture that is shown.</summary>
    private IEnumerable<byte[]> Colours => Animated ? ColorTrack!.ColourBoxes ?? Array.Empty<byte[]>()
        : Primary!.Properties.Concat(Coded(Primary!).Properties).Where(p => p.Type == "colr").Select(p => p.Data);

    /// <summary>The colour description the container gives; it counts before the one in the AV1 stream.</summary>
    public AvifNclx? Nclx
    {
        get
        {
            return NclxOf(Colours);
        }
    }

    public static AvifNclx? NclxOf(IEnumerable<byte[]> colours)
    {
        foreach (byte[] d in colours)
            if (d.Length >= 11 && Encoding.Latin1.GetString(d, 0, 4) == "nclx")
                return new AvifNclx(d[4] << 8 | d[5], d[6] << 8 | d[7], d[8] << 8 | d[9], (d[10] & 0x80) != 0);
        return null;
    }

    public static byte[]? IccOf(IEnumerable<byte[]> colours)
    {
        foreach (byte[] d in colours)
            if (d.Length > 4 && Encoding.Latin1.GetString(d, 0, 4) is "prof" or "rICC") return d.AsSpan(4).ToArray();
        return null;
    }

    /// <summary>The colr boxes of an item, then those of what it is made of.</summary>
    public IEnumerable<byte[]> ColoursOf(AvifItem item) => item.Properties.Concat(Coded(item).Properties).Where(p => p.Type == "colr").Select(p => p.Data);

    /// <summary>The av1C box of an item's first coded picture.</summary>
    public byte[] ConfigurationOf(AvifItem item) => Coded(item).Property("av1C") is { Length: >= 4 } av1C ? av1C : throw Damaged($"item {item.Id} has no AV1 configuration (av1C)");

    public byte[]? IccProfile
    {
        get
        {
            return IccOf(Colours);
        }
    }

    private AvifItem? Description(Func<AvifItem, bool> kind)
        => _items.Values.FirstOrDefault(i => kind(i) && (Primary == null || i.RefersTo("cdsc", Primary.Id) || !i.References.ContainsKey("cdsc")));

    /// <summary>The TIFF block of the Exif item (what is in front of it is cut off), or null.</summary>
    public byte[]? Exif
    {
        get
        {
            if (Description(i => i.Type == "Exif") is not { } item) return null;
            byte[] d = Data(item);
            if (d.Length < 4) return null;
            long at = 4L + BinaryPrimitives.ReadUInt32BigEndian(d);
            return at < d.Length ? d.AsSpan((int)at).ToArray() : null;
        }
    }

    public byte[]? Xmp => Description(i => i.Type == "mime" && i.ContentType == "application/rdf+xml") is { } item ? Data(item) : null;

    // ------------------------------------------------------------------
    // Transformations: the clean aperture, then the rotation, then the mirroring
    // ------------------------------------------------------------------

    private byte[]? ShownProperty(string type) => Animated ? ColorTrack!.SampleEntryBoxes.GetValueOrDefault(type) : Primary!.Property(type);

    /// <summary>The rotation and mirroring as an EXIF orientation (1 to 8).</summary>
    public int Orientation
    {
        get
        {
            int angle = ShownProperty("irot") is { Length: >= 1 } r ? r[0] & 3 : 0;   // quarter turns against the clock
            int mirror = ShownProperty("imir") is { Length: >= 1 } m ? 1 + (m[0] & 1) : 0;   // 1: top and bottom change places, 2: left and right
            return mirror switch
            {
                0 => angle switch { 1 => 8, 2 => 3, 3 => 6, _ => 1 },
                1 => angle switch { 1 => 5, 2 => 2, 3 => 7, _ => 4 },
                _ => angle switch { 1 => 7, 2 => 4, 3 => 5, _ => 2 },
            };
        }
    }

    /// <summary>The part of the picture a clap box leaves, or null without one.</summary>
    public (int X, int Y, int Width, int Height)? CleanAperture
    {
        get
        {
            if (ShownProperty("clap") is not { } d) return null;
            if (d.Length < 32) throw Damaged("a clean aperture that is too short");
            var (width, height) = Size;
            // each as a fraction: width, height, and how far the centre is from the picture's
            (int At, int Length) Side(int k, int full)
            {
                long n = BinaryPrimitives.ReadUInt32BigEndian(d.AsSpan(8 * k)), nd = BinaryPrimitives.ReadUInt32BigEndian(d.AsSpan(8 * k + 4));
                long o = BinaryPrimitives.ReadInt32BigEndian(d.AsSpan(16 + 8 * k)), od = BinaryPrimitives.ReadUInt32BigEndian(d.AsSpan(20 + 8 * k));
                if (nd == 0 || od == 0 || n % nd != 0) throw Damaged("a clean aperture that is not a whole number of pixels");
                long length = n / nd, twice = 2 * o + (full - length) * od;   // (full - length) / 2 + o / od, times 2 od
                if (length <= 0 || length > full || twice < 0 || twice % (2 * od) != 0 || twice / (2 * od) + length > full) throw Damaged("a clean aperture that is not within the picture's pixels");
                return ((int)(twice / (2 * od)), (int)length);
            }
            var (x, w) = Side(0, width);
            var (y, h) = Side(1, height);
            return (x, y, w, h);
        }
    }

    // ------------------------------------------------------------------
    // Sequences
    // ------------------------------------------------------------------

    public ImageFrameInfo[] Frames()
    {
        var (width, height) = Size;
        if (!Animated) return new[] { new ImageFrameInfo(0, 0, 0, width, height, 0, FrameDispose.None, FrameBlend.Source) };
        var samples = ColorTrack!.Samples;
        long scale = Math.Max(1, (long)ColorTrack.Timescale);
        var frames = new ImageFrameInfo[samples.Count];
        for (int k = 0; k < frames.Length; k++)
            frames[k] = new ImageFrameInfo(k, 0, 0, width, height, (int)Math.Min(int.MaxValue, (samples[k].Duration * 1000 + scale / 2) / scale), FrameDispose.None, FrameBlend.Source);
        return frames;
    }

    /// <summary>How often a sequence plays: 0 = without end, -1 = the file does not say (or has one picture).</summary>
    public int Plays
    {
        get
        {
            if (!Animated) return -1;
            var track = ColorTrack!;
            if (!track.EditListRepeats || track.Edits.Count == 0) return track.Edits.Count > 0 ? 1 : -1;
            long segment = track.Edits[0].SegmentDuration;
            if (track.Duration == long.MaxValue || segment <= 0) return 0;
            return (int)Math.Clamp((track.Duration - 1) / segment + 1, 1, int.MaxValue);
        }
    }
}

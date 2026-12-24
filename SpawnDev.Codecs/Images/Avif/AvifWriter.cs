// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The boxes of an AVIF file (AV1 Image File Format; HEIF, ISO/IEC 23008-12; ISO/IEC 14496-12) in front of its coded pictures: one picture as an item with its
// properties, its alpha as an auxiliary item, EXIF and XMP as items that describe it; a grid as an item that is derived from its cells, which are hidden items; an
// animation as tracks besides, whose first frame is the item.
// Host-side container bookkeeping: no picture data comes here, only where it lies.

using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Video.Av1;
using static SpawnDev.Codecs.Container.Mp4.Mp4Writer;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>
/// A coded picture: where it lies, counted from the first coded picture's start, and whether it needs no other. <paramref name="Header"/>: which of <see cref="AvifStream.Headers"/> it begins
/// with (-1: none, as pictures that need others), <paramref name="HeaderLength"/>: the bytes of that sequence header.
/// </summary>
internal readonly record struct AvifSample(int From, int Length, bool Key, int Header, int HeaderLength);

/// <summary>
/// The coded pictures of the colours or of the alpha: the frames of an animation, or the cells of a grid (1: the picture), each with all its layers behind each other.
/// <paramref name="Headers"/>: the sequence headers they can have, one for each level.
/// </summary>
internal sealed record AvifStream(List<Av1KeyframeFraming.LevelCandidate> Headers, bool Monochrome, List<AvifSample> Samples)
{
    /// <summary>The av1C box, which has the sequence header all pictures of the stream begin with. There once all are coded.</summary>
    public byte[] Configuration { get; set; } = Array.Empty<byte>();
}

/// <summary>
/// How the picture is stored: as a grid of so many coded ones (1, 1: as one), their size, bits a sample and the matrix (H.273). With <paramref name="LowColour"/> it has 16 bits a sample: the
/// coded ones have the upper 12, these others of 8 bits the lower 4, and so has alpha.
/// </summary>
internal readonly record struct AvifStorage(int Columns, int Rows, int CellWidth, int CellHeight, int BitDepth, int Matrix, AvifStream? LowColour = null, AvifStream? LowAlpha = null,
    int Layers = 1)
{
    public int Cells => Columns * Rows;
}

/// <summary>A gain map's pictures in the file, how they are stored, and what it says of them.</summary>
internal sealed record AvifWrittenMap(AvifStorage Storage, AvifStream Stream, AvifEncodeOptions Options, AvifGainMapInfo Info);

internal static class AvifWriter
{
    private const string AlphaType = "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";
    private const int Timescale = 1000;   // milliseconds

    /// <summary>The highest levels (seq_level_idx) of the AVIF profiles: 5.1, and of the Advanced Profile's still pictures 6.0.</summary>
    private const int BaselineLevel = 13, AdvancedLevel = 16;

    /// <summary>The mark of a property an item's reader has to know, in a list of property numbers.</summary>
    private const int Essential = 0x8000;

    /// <summary>
    /// An item, and what it refers to: <paramref name="Reference"/> is the kind, <paramref name="To"/> the items. <paramref name="Parts"/>: where its data lies when that is not in one piece.
    /// </summary>
    private sealed record Item(string Type, string Name, string? ContentType, long At, long Length, List<int> Properties, string? Reference = null, int[]? To = null, bool Hidden = false,
        (long At, long Length)[]? Parts = null);

    /// <summary>
    /// The file up to its first coded picture. <paramref name="coded"/>: the bytes of all of them. <paramref name="delays"/>: each frame's milliseconds, or null for a still picture.
    /// <paramref name="orientation"/>: as EXIF counts it.
    /// </summary>
    public static byte[] Head(int width, int height, AvifStorage storage, AvifStream colour, AvifStream? alpha, long coded, int orientation, IReadOnlyList<int>? delays, AvifEncodeOptions o,
        AvifWrittenMap? map = null)
    {
        byte[] exif = ExifItem(o.Exif), xmp = o.Xmp ?? Array.Empty<byte>();
        // the boxes say where things lie, in numbers of a fixed size: they are as long wherever that is
        byte[] Build(long start) => Boxes(width, height, storage, colour, alpha, coded, start, exif, xmp, orientation, delays, o, map);
        byte[] head = Build(Build(0).Length);
        return head;
    }

    /// <summary>The longest head there can be for <paramref name="pictures"/> frames or cells of a grid (an item with an alpha item each: names, places, references and properties).</summary>
    public static long MaxHead(int pictures, AvifEncodeOptions o) => 4096L + 2L * (o.IccProfile?.Length ?? 0) + (o.Exif?.Length ?? 0) + (o.Xmp?.Length ?? 0) + pictures * 160L;

    /// <summary>The data of a grid item: its rows and columns and the size of what it shows.</summary>
    private static byte[] GridItem(int width, int height, AvifStorage storage) =>
        new byte[] { 0, 0, (byte)(storage.Rows - 1), (byte)(storage.Columns - 1), (byte)(width >> 8), (byte)width, (byte)(height >> 8), (byte)height };

    /// <summary>The Exif item: how far behind the four bytes the TIFF structure starts, and the block.</summary>
    private static byte[] ExifItem(byte[]? exif)
    {
        if (exif == null || exif.Length == 0) return Array.Empty<byte>();
        var item = new byte[4 + exif.Length];
        item[3] = (byte)TiffStart(exif);
        exif.CopyTo(item, 4);
        return item;
    }

    private static int TiffStart(ReadOnlySpan<byte> exif) => exif.StartsWith("Exif\0\0"u8) ? 6 : 0;

    /// <summary>The orientation (1 to 8) in an EXIF block; 1 when it has none.</summary>
    public static int OrientationOf(byte[]? exif)
    {
        if (exif == null) return 1;
        var d = exif.AsSpan(TiffStart(exif));
        bool little = d.StartsWith("II*\0"u8);
        if (d.Length < 8 || !little && !d.StartsWith("MM\0*"u8)) return 1;
        static uint Number(ReadOnlySpan<byte> d, long at, int bytes, bool little)
        {
            uint v = 0;
            for (int i = 0; i < bytes; i++) v = v << 8 | d[(int)at + (little ? bytes - 1 - i : i)];
            return v;
        }
        long table = Number(d, 4, 4, little);
        if (table + 2 > d.Length) return 1;
        int count = (int)Number(d, table, 2, little);
        for (int i = 0; i < count; i++)
        {
            long entry = table + 2 + 12 * i;
            if (entry + 12 > d.Length) return 1;
            if (Number(d, entry, 2, little) != 0x0112 || Number(d, entry + 2, 2, little) != 3) continue;
            return Number(d, entry + 8, 2, little) is >= 1 and <= 8 and uint found ? (int)found : 1;
        }
        return 1;
    }

    private static byte[] Boxes(int width, int height, AvifStorage storage, AvifStream colour, AvifStream? alpha, long coded, long start, byte[] exif, byte[] xmp, int orientation,
        IReadOnlyList<int>? delays, AvifEncodeOptions o, AvifWrittenMap? map)
    {
        var s = new MemoryStream();
        var brands = new List<string> { "avif", "mif1", "miaf" };
        if (delays != null) brands.InsertRange(1, new[] { "avis", "msf1", "iso8" });
        // the AVIF profiles: AV1's main profile (4:2:0, 10 bits at most), or its high one too (4:4:4); 12 bits and 4:2:2 have none
        bool Within(int profile, int level) => new[] { colour, alpha, map?.Stream }.All(s => s == null || s.Configuration[1] >> 5 <= profile && (s.Configuration[1] & 31) <= level);
        if (Within(0, BaselineLevel)) brands.Add("MA1B");
        else if (Within(1, delays == null ? AdvancedLevel : BaselineLevel)) brands.Add("MA1A");
        if (map != null) brands.Add("tmap");
        Box(s, "ftyp", b =>
        {
            Str(b, delays == null ? "avif" : "avis");
            U32(b, 0);
            foreach (string brand in brands) Str(b, brand);
        });

        // the items that are made of others
        var derived = new List<(int Item, int[] Of)>();
        // the properties of the items; those that several have are there once
        var properties = new List<byte[]>();
        int Property(string type, bool essential, bool full, Action<Stream> body)
        {
            var box = new MemoryStream();
            if (full) Full(box, type, 0, 0, body);
            else Box(box, type, body);
            byte[] bytes = box.ToArray();
            int index = properties.FindIndex(p => p.AsSpan().SequenceEqual(bytes));
            if (index < 0)
            {
                index = properties.Count;
                properties.Add(bytes);
            }
            return (essential ? Essential : 0) | (index + 1);
        }
        // a coded picture has its AV1 configuration, one that is no cell (a grid, or the only coded one) how it is turned. What is computed from others is not turned: they are, before that
        List<int> Of(AvifStream stream, bool isAlpha, int w, int h, int bits, bool isCoded, bool isTurned, AvifEncodeOptions? options = null, int? matrix = null, int[]? layerSizes = null)
        {
            int channels = stream.Monochrome ? 1 : 3;
            var list = new List<int>
            {
                Property("ispe", false, true, b => { U32(b, (uint)w); U32(b, (uint)h); }),
                Property("pixi", false, true, b => { b.WriteByte((byte)channels); for (int i = 0; i < channels; i++) b.WriteByte((byte)bits); }),
            };
            if (isCoded) list.Add(Property("av1C", true, false, b => b.Write(stream.Configuration)));
            // (the bytes of each layer but the last: three numbers of two bytes, or of four)
            if (layerSizes != null)
                list.Add(Property("a1lx", false, false, b =>
                {
                    bool large = layerSizes.Any(n => n > ushort.MaxValue);
                    b.WriteByte((byte)(large ? 1 : 0));
                    for (int i = 0; i < 3; i++)
                    {
                        int n = i < layerSizes.Length ? layerSizes[i] : 0;
                        if (large) U32(b, (uint)n); else U16(b, (ushort)n);
                    }
                }));
            if (isAlpha) list.Add(Property("auxC", false, true, b => { Str(b, AlphaType); b.WriteByte(0); }));
            else foreach (var body in Colours(options ?? o, matrix ?? storage.Matrix)) list.Add(Property("colr", false, false, body));
            if (isTurned) foreach (var (type, value) in Turns(orientation)) list.Add(Property(type, true, false, b => b.WriteByte(value)));
            return list;
        }

        // in front of the coded pictures: the grid (one for colours and alpha), the expression that puts 16 bits together (for both too), the gain map's grid and numbers, EXIF, XMP
        byte[] grid = storage.Cells > 1 ? GridItem(width, height, storage) : Array.Empty<byte>(), sum = storage.LowColour != null ? SumItem : Array.Empty<byte>();
        byte[] mapGrid = map is { Storage.Cells: > 1 } ? GridItem(map.Info.Width, map.Info.Height, map.Storage) : Array.Empty<byte>(), tone = map != null ? ToneItem(map.Info) : Array.Empty<byte>();
        long exifAt = start - xmp.Length - exif.Length, toneAt = exifAt - tone.Length, mapGridAt = toneAt - mapGrid.Length, sumAt = mapGridAt - sum.Length, gridAt = sumAt - grid.Length;
        var items = new List<Item>();
        // the item of a coded picture, with all its layers
        Item Coded(AvifStream stream, int k, bool isAlpha, int w, int h, int bits, bool isCell, string? kind, int[]? to, bool hidden)
        {
            var parts = stream.Samples.GetRange(k * storage.Layers, storage.Layers);
            int[]? sizes = storage.Layers == 1 ? null : parts.Take(storage.Layers - 1).Select(p => p.Length).ToArray();
            return new("av01", isAlpha ? "Alpha" : "Color", null, start + parts[0].From, parts[0].Length, Of(stream, isAlpha, w, h, bits, true, !isCell, layerSizes: sizes), kind, to, hidden,
                sizes == null ? null : parts.Select(p => (start + p.From, (long)p.Length)).ToArray());
        }
        // adds the item of a picture, with those of its cells; returns its number
        int Add(AvifStream stream, int bits, int? alphaOf, bool hidden)
        {
            bool isAlpha = alphaOf != null;
            string name = isAlpha ? "Alpha" : "Color";
            string? kind = isAlpha ? "auxl" : null;
            int[]? to = alphaOf is { } owner ? new[] { owner } : null;
            int number = items.Count + 1;
            if (grid.Length == 0)
            {
                items.Add(Coded(stream, 0, isAlpha, width, height, bits, false, kind, to, hidden));
                return number;
            }
            items.Add(new("grid", name, null, gridAt, grid.Length, Of(stream, isAlpha, width, height, bits, false, true), kind, to, hidden));
            derived.Add((number, Enumerable.Range(number + 1, storage.Cells).ToArray()));
            for (int k = 0; k < storage.Cells; k++) items.Add(Coded(stream, k, isAlpha, storage.CellWidth, storage.CellHeight, bits, true, null, null, true));
            return number;
        }
        Add(colour, storage.BitDepth, null, false);
        int? alphaItem = alpha == null ? null : Add(alpha, storage.BitDepth, 1, false);
        int? preferred = null;
        if (storage.LowColour is { } low)
        {
            // the lower bits, and the pictures made of both, which a reader that knows how takes instead of the primary one
            int lowItem = Add(low, 8, null, true);
            int? lowAlphaItem = storage.LowAlpha is { } lowAlpha ? Add(lowAlpha, 8, lowItem, true) : null;
            int Sum(AvifStream stream, int upper, int lower, int? alphaOf)
            {
                items.Add(new("sato", alphaOf != null ? "Alpha" : "Color", null, sumAt, sum.Length, Of(stream, alphaOf != null, width, height, 16, false, false), alphaOf != null ? "auxl" : null,
                    alphaOf is { } owner ? new[] { owner } : null));
                derived.Add((items.Count, new[] { upper, lower }));
                return items.Count;
            }
            preferred = Sum(colour, 1, lowItem, null);
            if (alphaItem is { } upperAlpha) Sum(alpha!, upperAlpha, lowAlphaItem!.Value, preferred);
        }
        if (map != null)
        {
            // the map, hidden, and the picture made of the primary one with it: what a reader that knows how takes on a display it is for
            var (at, stored, info) = (map.Stream.Samples, map.Storage, map.Info);
            int mapItem = items.Count + 1;
            const string mapName = "GMap";
            if (stored.Cells == 1)
                items.Add(new("av01", mapName, null, start + at[0].From, at[0].Length, Of(map.Stream, false, info.Width, info.Height, stored.BitDepth, true, true, map.Options, stored.Matrix), Hidden: true));
            else
            {
                items.Add(new("grid", mapName, null, mapGridAt, mapGrid.Length, Of(map.Stream, false, info.Width, info.Height, stored.BitDepth, false, true, map.Options, stored.Matrix), Hidden: true));
                derived.Add((mapItem, Enumerable.Range(mapItem + 1, stored.Cells).ToArray()));
                var ofCells = Of(map.Stream, false, stored.CellWidth, stored.CellHeight, stored.BitDepth, true, false, map.Options, stored.Matrix);
                foreach (var cell in at) items.Add(new("av01", mapName, null, start + cell.From, cell.Length, ofCells, Hidden: true));
            }
            // (its colours are the second picture's; HDR curves need 10 bits)
            var ofTone = new List<int>
            {
                Property("ispe", false, true, b => { U32(b, (uint)width); U32(b, (uint)height); }),
                Property("pixi", false, true, b => { b.WriteByte(3); for (int i = 0; i < 3; i++) b.WriteByte((byte)Math.Max(storage.BitDepth, info.AlternateTransfer is 16 or 18 ? 10 : 8)); }),
            };
            var ofAlternate = new AvifEncodeOptions { ColorPrimaries = info.AlternatePrimaries, TransferCharacteristics = info.AlternateTransfer, IccProfile = info.AlternateIccProfile };
            foreach (var body in Colours(ofAlternate, 0)) ofTone.Add(Property("colr", false, false, body));
            items.Add(new("tmap", mapName, null, toneAt, tone.Length, ofTone));
            derived.Add((items.Count, new[] { 1, mapItem }));
            preferred = items.Count;
        }
        if (exif.Length > 0) items.Add(new("Exif", "Exif", null, exifAt, exif.Length, new(), "cdsc", new[] { 1 }));
        if (xmp.Length > 0) items.Add(new("mime", "XMP", "application/rdf+xml", start - xmp.Length, xmp.Length, new(), "cdsc", new[] { 1 }));
        if (items.Count > ushort.MaxValue) throw new ArgumentException("The grid has too many cells for one file.", nameof(o));
        Full(s, "meta", 0, 0, m =>
        {
            Full(m, "hdlr", 0, 0, b => { U32(b, 0); Str(b, "pict"); Zero(b, 13); });
            Full(m, "pitm", 0, 0, b => U16(b, 1));
            Full(m, "iloc", 0, 0, b =>
            {
                U16(b, 0x4400);   // offsets and lengths of four bytes, no base
                U16(b, (ushort)items.Count);
                for (int i = 0; i < items.Count; i++)
                {
                    U16(b, (ushort)(i + 1));
                    U16(b, 0);
                    var parts = items[i].Parts ?? new[] { (items[i].At, items[i].Length) };
                    U16(b, (ushort)parts.Length);
                    foreach (var (at, length) in parts)
                    {
                        U32(b, (uint)at);
                        U32(b, (uint)length);
                    }
                }
            });
            Full(m, "iinf", 0, 0, b =>
            {
                U16(b, (ushort)items.Count);
                for (int i = 0; i < items.Count; i++)
                    Full(b, "infe", 2, items[i].Hidden ? 1u : 0u, e =>
                    {
                        U16(e, (ushort)(i + 1));
                        U16(e, 0);
                        Str(e, items[i].Type);
                        Str(e, items[i].Name);
                        e.WriteByte(0);
                        if (items[i].ContentType is not { } content) return;
                        Str(e, content);
                        e.WriteByte(0);
                    });
            });
            if (items.Count > 1)
                Full(m, "iref", 0, 0, b =>
                {
                    void Reference(string kind, int from, int[] to) => Box(b, kind, r => { U16(r, (ushort)from); U16(r, (ushort)to.Length); foreach (int item in to) U16(r, (ushort)item); });
                    foreach (var (item, cells) in derived) Reference("dimg", item, cells);
                    for (int i = 0; i < items.Count; i++)
                        if (items[i].Reference is { } kind) Reference(kind, i + 1, items[i].To!);
                });
            Box(m, "iprp", b =>
            {
                Box(b, "ipco", c => { foreach (byte[] p in properties) c.Write(p); });
                bool many = properties.Count > 127;   // (numbers of 15 bits instead of 7)
                Full(b, "ipma", 0, many ? 1u : 0u, c =>
                {
                    U32(c, (uint)items.Count(i => i.Properties.Count > 0));
                    for (int i = 0; i < items.Count; i++)
                    {
                        if (items[i].Properties.Count == 0) continue;
                        U16(c, (ushort)(i + 1));
                        c.WriteByte((byte)items[i].Properties.Count);
                        foreach (int p in items[i].Properties)
                            if (many) U16(c, (ushort)p); else c.WriteByte((byte)((p & Essential) != 0 ? 0x80 | p : p));
                    }
                });
            });
            // the group of items that show the same, the best first
            if (preferred is { } best) Box(m, "grpl", b => Full(b, "altr", 0, 0, g => { U32(g, (uint)items.Count + 1); U32(g, 2); U32(g, (uint)best); U32(g, 1); }));
        });

        if (delays != null)
        {
            ulong play = (ulong)delays.Sum(d => (long)d), whole = o.LoopCount == 0 ? ulong.MaxValue : play * (ulong)o.LoopCount;
            Box(s, "moov", m =>
            {
                Full(m, "mvhd", 1, 0, b =>
                {
                    U64(b, 0); U64(b, 0); U32(b, Timescale); U64(b, whole);
                    U32(b, 0x00010000); U16(b, 0x0100); Zero(b, 10); Matrix(b); Zero(b, 24);
                    U32(b, alpha == null ? 2u : 3u);
                });
                Track(m, 1, width, height, storage.Matrix, colour, false, start, play, whole, orientation, delays, o);
                if (alpha != null) Track(m, 2, width, height, storage.Matrix, alpha, true, start, play, whole, orientation, delays, o);
            });
        }
        U32(s, (uint)(8 + grid.Length + sum.Length + mapGrid.Length + tone.Length + exif.Length + xmp.Length + coded));
        Str(s, "mdat");
        s.Write(grid);
        s.Write(sum);
        s.Write(mapGrid);
        s.Write(tone);
        s.Write(exif);
        s.Write(xmp);
        return s.ToArray();
    }

    /// <summary>The data of a gain map (ISO 21496-1's first version): what <see cref="AvifToneMap.Read"/> reads. The numbers of one colour count for all when they are the same.</summary>
    internal static byte[] ToneItem(AvifGainMapInfo m)
    {
        var s = new MemoryStream();
        double[][] each = new[] { m.Minimum, m.Maximum, m.Gamma, m.BaseOffset, m.AlternateOffset }.Select(v => new[] { v.Red, v.Green, v.Blue }).ToArray();
        bool same = each.All(v => v[0] == v[1] && v[0] == v[2]);
        s.WriteByte(0);   // the item's version; then that of the smallest reader and of the writer
        U16(s, 0);
        U16(s, 0);
        s.WriteByte((byte)((same ? 0 : 0x80) | (m.UsesBasePrimaries ? 0x40 : 0)));
        Fraction(s, m.BaseHeadroom, false);
        Fraction(s, m.AlternateHeadroom, false);
        for (int c = 0; c < (same ? 1 : 3); c++)
            for (int k = 0; k < 5; k++) Fraction(s, each[k][c], k != 2);
        return s.ToArray();
    }

    /// <summary>A number as a fraction over a power of two: exact when it is one of those with few enough bits, else the nearest that 31 bits hold.</summary>
    private static void Fraction(Stream s, double value, bool signed)
    {
        if (!double.IsFinite(value) || !signed && value < 0 || Math.Abs(value) > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(value), value, "A gain map cannot say this number.");
        uint divisor = 1;
        while (value * divisor != Math.Floor(value * divisor) && divisor < 1u << 30 && Math.Abs(value * divisor * 2) < int.MaxValue) divisor *= 2;
        U32(s, unchecked((uint)(int)Math.Round(value * divisor)));
        U32(s, divisor);
    }

    /// <summary>The data of a sample transform: 32-bit integers, and an expression of five parts in postfix notation: 16, the first picture's sample, times, the second one's, plus.</summary>
    private static byte[] SumItem => new byte[] { 2, 5, 0, 0, 0, 0, 16, 1, 130, 2, 128 };

    /// <summary>The contents of the picture's colr boxes: the ICC profile, and the numbers.</summary>
    private static List<Action<Stream>> Colours(AvifEncodeOptions o, int matrix)
    {
        var list = new List<Action<Stream>>();
        if (o.IccProfile is { Length: > 0 } icc) list.Add(b => { Str(b, "prof"); b.Write(icc); });
        list.Add(b =>
        {
            Str(b, "nclx");
            U16(b, (ushort)o.ColorPrimaries); U16(b, (ushort)o.TransferCharacteristics); U16(b, (ushort)matrix);
            b.WriteByte(0x80);   // full range
        });
        return list;
    }

    /// <summary>An EXIF orientation as quarter turns against the clock (irot), then a mirroring (imir 0: top and bottom change places, 1: left and right).</summary>
    private static List<(string Type, byte Value)> Turns(int orientation) => orientation switch
    {
        2 => new() { ("imir", 1) },
        3 => new() { ("irot", 2) },
        4 => new() { ("imir", 0) },
        5 => new() { ("irot", 1), ("imir", 0) },
        6 => new() { ("irot", 3) },
        7 => new() { ("irot", 3), ("imir", 0) },
        8 => new() { ("irot", 1) },
        _ => new(),
    };

    private static void Track(Stream moov, uint id, int width, int height, int matrix, AvifStream stream, bool isAlpha, long start, ulong play, ulong whole, int orientation,
        IReadOnlyList<int> delays, AvifEncodeOptions o)
    {
        var samples = stream.Samples;
        Box(moov, "trak", k =>
        {
            Full(k, "tkhd", 1, 1, b =>
            {
                U64(b, 0); U64(b, 0); U32(b, id); U32(b, 0); U64(b, whole);
                Zero(b, 16);   // layer, group and volume too
                Matrix(b);
                U32(b, (uint)width << 16); U32(b, (uint)height << 16);
            });
            if (isAlpha) Box(k, "tref", t => Box(t, "auxl", b => U32(b, 1)));
            // the edit is the animation once; flag 1: it repeats until the track's duration is over
            Box(k, "edts", e => Full(e, "elst", 1, o.LoopCount == 1 ? 0u : 1u, b => { U32(b, 1); U64(b, play); U64(b, 0); U32(b, 0x00010000); }));
            Box(k, "mdia", md =>
            {
                Full(md, "mdhd", 1, 0, b => { U64(b, 0); U64(b, 0); U32(b, Timescale); U64(b, play); U16(b, 0x55C4); U16(b, 0); });
                Full(md, "hdlr", 0, 0, b => { U32(b, 0); Str(b, isAlpha ? "auxv" : "pict"); Zero(b, 13); });
                Box(md, "minf", mi =>
                {
                    Full(mi, "vmhd", 0, 1, b => Zero(b, 8));
                    Box(mi, "dinf", d => Full(d, "dref", 0, 0, b => { U32(b, 1); Full(b, "url ", 0, 1, _ => { }); }));
                    Box(mi, "stbl", st =>
                    {
                        Full(st, "stsd", 0, 0, b =>
                        {
                            U32(b, 1);
                            Box(b, "av01", e =>
                            {
                                Zero(e, 6); U16(e, 1); Zero(e, 16);
                                U16(e, (ushort)width); U16(e, (ushort)height);
                                U32(e, 0x00480000); U32(e, 0x00480000); U32(e, 0); U16(e, 1);
                                Zero(e, 32); U16(e, 0x0018); U16(e, 0xFFFF);
                                Box(e, "av1C", c => c.Write(stream.Configuration));
                                if (isAlpha) Full(e, "auxi", 0, 0, c => { Str(c, AlphaType); c.WriteByte(0); });
                                else foreach (var body in Colours(o, matrix)) Box(e, "colr", body);
                                foreach (var (type, value) in Turns(orientation)) Box(e, type, c => c.WriteByte(value));
                                // coding constraints: whether every reference is an intra picture (no), intra blocks in other pictures (yes), references a picture has at most
                                Full(e, "ccst", 0, 0, c => U32(c, 1u << 30 | (samples.All(x => x.Key) ? 0u : 1u) << 26));
                            });
                        });
                        Full(st, "stts", 0, 0, b =>
                        {
                            var runs = new List<(uint Count, uint Delta)>();
                            foreach (int d in delays)
                                if (runs.Count > 0 && runs[^1].Delta == (uint)d) runs[^1] = (runs[^1].Count + 1, (uint)d);
                                else runs.Add((1, (uint)d));
                            U32(b, (uint)runs.Count);
                            foreach (var (count, delta) in runs) { U32(b, count); U32(b, delta); }
                        });
                        if (!samples.All(x => x.Key))
                            Full(st, "stss", 0, 0, b =>
                            {
                                U32(b, (uint)samples.Count(x => x.Key));
                                for (int i = 0; i < samples.Count; i++) if (samples[i].Key) U32(b, (uint)(i + 1));
                            });
                        Full(st, "stsc", 0, 0, b => { U32(b, 1); U32(b, 1); U32(b, 1); U32(b, 1); });   // each frame is a chunk
                        Full(st, "stsz", 0, 0, b => { U32(b, 0); U32(b, (uint)samples.Count); foreach (var x in samples) U32(b, (uint)x.Length); });
                        Full(st, "stco", 0, 0, b => { U32(b, (uint)samples.Count); foreach (var x in samples) U32(b, (uint)(start + x.From)); });
                    });
                });
            });
        });
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The boxes of an AVIF file (AV1 Image File Format; HEIF, ISO/IEC 23008-12; ISO/IEC 14496-12) in front of its coded pictures: one picture as an item with its
// properties, its alpha as an auxiliary item, EXIF and XMP as items that describe it; an animation as tracks besides, whose first frame is the item.
// Host-side container bookkeeping: no picture data comes here, only where it lies.

using SpawnDev.Codecs.Container.Mp4;
using static SpawnDev.Codecs.Container.Mp4.Mp4Writer;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>A coded picture: where it lies, counted from the first coded picture's start, and whether it needs no other.</summary>
internal readonly record struct AvifSample(int From, int Length, bool Key);

/// <summary>The coded pictures of the colours or of the alpha, and their av1C box.</summary>
internal sealed record AvifStream(byte[] Configuration, bool Monochrome, List<AvifSample> Samples);

internal static class AvifWriter
{
    private const string AlphaType = "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";
    private const int Timescale = 1000;   // milliseconds

    /// <summary>The highest level (seq_level_idx) of the AVIF Baseline Profile: 5.1.</summary>
    private const int BaselineLevel = 13;

    private sealed record Item(string Type, string Name, string? ContentType, long At, long Length, List<int> Properties, string? Reference);

    /// <summary>
    /// The file up to its first coded picture. <paramref name="coded"/>: the bytes of all of them. <paramref name="delays"/>: each frame's milliseconds, or null for a still picture.
    /// <paramref name="orientation"/>: as EXIF counts it.
    /// </summary>
    public static byte[] Head(int width, int height, AvifStream colour, AvifStream? alpha, long coded, int orientation, IReadOnlyList<int>? delays, AvifEncodeOptions o)
    {
        byte[] exif = ExifItem(o.Exif), xmp = o.Xmp ?? Array.Empty<byte>();
        // the boxes say where things lie, in numbers of a fixed size: they are as long wherever that is
        byte[] Build(long start) => Boxes(width, height, colour, alpha, coded, start, exif, xmp, orientation, delays, o);
        byte[] head = Build(Build(0).Length);
        return head;
    }

    /// <summary>The longest head there can be for <paramref name="frames"/> pictures.</summary>
    public static long MaxHead(int frames, AvifEncodeOptions o) => 4096L + 2L * (o.IccProfile?.Length ?? 0) + (o.Exif?.Length ?? 0) + (o.Xmp?.Length ?? 0) + frames * 48L;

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

    private static byte[] Boxes(int width, int height, AvifStream colour, AvifStream? alpha, long coded, long start, byte[] exif, byte[] xmp, int orientation,
        IReadOnlyList<int>? delays, AvifEncodeOptions o)
    {
        var s = new MemoryStream();
        var brands = new List<string> { "avif", "mif1", "miaf" };
        if (delays != null) brands.InsertRange(1, new[] { "avis", "msf1", "iso8" });
        if ((colour.Configuration[1] & 31) <= BaselineLevel && (alpha == null || (alpha.Configuration[1] & 31) <= BaselineLevel)) brands.Add("MA1B");
        Box(s, "ftyp", b =>
        {
            Str(b, delays == null ? "avif" : "avis");
            U32(b, 0);
            foreach (string brand in brands) Str(b, brand);
        });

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
            return (essential ? 0x80 : 0) | (index + 1);
        }
        List<int> Of(AvifStream stream, bool isAlpha)
        {
            var list = new List<int>
            {
                Property("ispe", false, true, b => { U32(b, (uint)width); U32(b, (uint)height); }),
                Property("pixi", false, true, b => { b.WriteByte((byte)(stream.Monochrome ? 1 : 3)); for (int i = 0; i < (stream.Monochrome ? 1 : 3); i++) b.WriteByte(8); }),
                Property("av1C", true, false, b => b.Write(stream.Configuration)),
            };
            if (isAlpha) list.Add(Property("auxC", false, true, b => { Str(b, AlphaType); b.WriteByte(0); }));
            else foreach (var body in Colours(o)) list.Add(Property("colr", false, false, body));
            foreach (var (type, value) in Turns(orientation)) list.Add(Property(type, true, false, b => b.WriteByte(value)));
            return list;
        }

        var items = new List<Item> { new("av01", "Color", null, start + colour.Samples[0].From, colour.Samples[0].Length, Of(colour, false), null) };
        if (alpha != null) items.Add(new("av01", "Alpha", null, start + alpha.Samples[0].From, alpha.Samples[0].Length, Of(alpha, true), "auxl"));
        if (exif.Length > 0) items.Add(new("Exif", "Exif", null, start - xmp.Length - exif.Length, exif.Length, new(), "cdsc"));
        if (xmp.Length > 0) items.Add(new("mime", "XMP", "application/rdf+xml", start - xmp.Length, xmp.Length, new(), "cdsc"));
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
                    U16(b, 1);
                    U32(b, (uint)items[i].At);
                    U32(b, (uint)items[i].Length);
                }
            });
            Full(m, "iinf", 0, 0, b =>
            {
                U16(b, (ushort)items.Count);
                for (int i = 0; i < items.Count; i++)
                    Full(b, "infe", 2, 0, e =>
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
                    for (int i = 1; i < items.Count; i++)
                        Box(b, items[i].Reference!, r => { U16(r, (ushort)(i + 1)); U16(r, 1); U16(r, 1); });
                });
            Box(m, "iprp", b =>
            {
                Box(b, "ipco", c => { foreach (byte[] p in properties) c.Write(p); });
                Full(b, "ipma", 0, 0, c =>
                {
                    U32(c, (uint)items.Count(i => i.Properties.Count > 0));
                    for (int i = 0; i < items.Count; i++)
                    {
                        if (items[i].Properties.Count == 0) continue;
                        U16(c, (ushort)(i + 1));
                        c.WriteByte((byte)items[i].Properties.Count);
                        foreach (int p in items[i].Properties) c.WriteByte((byte)p);
                    }
                });
            });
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
                Track(m, 1, width, height, colour, false, start, play, whole, orientation, delays, o);
                if (alpha != null) Track(m, 2, width, height, alpha, true, start, play, whole, orientation, delays, o);
            });
        }
        U32(s, (uint)(8 + exif.Length + xmp.Length + coded));
        Str(s, "mdat");
        s.Write(exif);
        s.Write(xmp);
        return s.ToArray();
    }

    /// <summary>The contents of the picture's colr boxes: the ICC profile, and the numbers.</summary>
    private static List<Action<Stream>> Colours(AvifEncodeOptions o)
    {
        var list = new List<Action<Stream>>();
        if (o.IccProfile is { Length: > 0 } icc) list.Add(b => { Str(b, "prof"); b.Write(icc); });
        list.Add(b =>
        {
            Str(b, "nclx");
            U16(b, (ushort)o.ColorPrimaries); U16(b, (ushort)o.TransferCharacteristics); U16(b, AvifEncoderGpu.Matrix);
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

    private static void Track(Stream moov, uint id, int width, int height, AvifStream stream, bool isAlpha, long start, ulong play, ulong whole, int orientation,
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
                                else foreach (var body in Colours(o)) Box(e, "colr", body);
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

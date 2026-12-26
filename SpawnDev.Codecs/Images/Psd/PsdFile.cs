// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The structure of a PSD / PSB file: header, palette, resources, layer records, and where the samples of every channel are. The host reads only this, piece by piece
// (PsdReader), from a file that may lie on the accelerator; the samples stay where they are.
//
// Written from Adobe's Photoshop File Formats Specification. Where that is silent or wrong the rules are those of psd-tools (MIT licence, Copyright 2019 Kota Yamaguchi):
// which channel is the transparency, when a mask block has the second mask, which blocks of a PSB have 8-byte lengths. No GPL or LGPL code was read.

using System.Buffers.Binary;
using System.Text;

namespace SpawnDev.Codecs.Images.Psd;

/// <summary>Reads a file from its start in pieces of 64 KB; what is skipped is not read.</summary>
internal sealed class PsdReader
{
    private const int Piece = 1 << 16;
    private readonly Func<int, int, Task<byte[]>> _read;
    private byte[] _window = Array.Empty<byte>();
    private int _windowAt;

    /// <summary>A reader of <paramref name="length"/> bytes; <paramref name="read"/> gives (position, count) of them.</summary>
    public PsdReader(int length, Func<int, int, Task<byte[]>> read)
    {
        Length = length;
        _read = read;
    }

    /// <summary>Bytes of the file.</summary>
    public int Length { get; }

    /// <summary>Where the next bytes come from.</summary>
    public int Position { get; private set; }

    /// <summary>Go to <paramref name="position"/>, which <paramref name="end"/> bounds.</summary>
    public void Seek(long position, long end)
    {
        if (position < 0 || position > end || end > Length) throw PsdFile.Damaged("a section that is longer than what is around it");
        Position = (int)position;
    }

    /// <summary>The next <paramref name="count"/> bytes.</summary>
    public async ValueTask<byte[]> TakeAsync(long count)
    {
        if (count < 0 || count > Length - Position) throw PsdFile.Damaged("the file ends too early");
        if (count == 0) return Array.Empty<byte>();
        int n = (int)count;
        if (Position < _windowAt || Position + n > _windowAt + _window.Length)
        {
            int at = Position & ~255;
            int size = Math.Min(Math.Max(Position - at + n, Piece), Length - at);
            _window = await _read(at, size);
            _windowAt = at;
        }
        var bytes = _window.AsSpan(Position - _windowAt, n).ToArray();
        Position += n;
        return bytes;
    }

    /// <summary>A length: 4 bytes, or 8 if <paramref name="wide"/>.</summary>
    public async ValueTask<long> LengthAsync(bool wide)
    {
        var b = await TakeAsync(wide ? 8 : 4);
        long n = wide ? BinaryPrimitives.ReadInt64BigEndian(b) : BinaryPrimitives.ReadUInt32BigEndian(b);
        if (n < 0 || n > Length - Position) throw PsdFile.Damaged("a section that is longer than the file");
        return n;
    }
}

/// <summary>A parsed file.</summary>
internal sealed class PsdFile
{
    // the upper half of MacRoman, which names are in that have no Unicode form
    private const string MacRoman = "\u00c4\u00c5\u00c7\u00c9\u00d1\u00d6\u00dc\u00e1\u00e0\u00e2\u00e4\u00e3\u00e5\u00e7\u00e9\u00e8\u00ea\u00eb\u00ed\u00ec\u00ee\u00ef\u00f1\u00f3\u00f2\u00f4\u00f6\u00f5\u00fa\u00f9\u00fb\u00fc"
        + "\u2020\u00b0\u00a2\u00a3\u00a7\u2022\u00b6\u00df\u00ae\u00a9\u2122\u00b4\u00a8\u2260\u00c6\u00d8\u221e\u00b1\u2264\u2265\u00a5\u00b5\u2202\u2211\u220f\u03c0\u222b\u00aa\u00ba\u03a9\u00e6\u00f8"
        + "\u00bf\u00a1\u00ac\u221a\u0192\u2248\u2206\u00ab\u00bb\u2026\u00a0\u00c0\u00c3\u00d5\u0152\u0153\u2013\u2014\u201c\u201d\u2018\u2019\u00f7\u25ca\u00ff\u0178\u2044\u20ac\u2039\u203a\ufb01\ufb02"
        + "\u2021\u00b7\u201a\u201e\u2030\u00c2\u00ca\u00c1\u00cb\u00c8\u00cd\u00ce\u00cf\u00cc\u00d3\u00d4\uf8ff\u00d2\u00da\u00db\u00d9\u0131\u02c6\u02dc\u00af\u02d8\u02d9\u02da\u00b8\u02dd\u02db\u02c7";

    // blocks whose length has 8 bytes in a PSB
    internal static readonly HashSet<string> Wide = new()
    {
        "LMsk", "Lr16", "Lr32", "Layr", "Mt16", "Mt32", "Mtrn", "Alph", "FMsk", "lnk2", "lnk3", "lnkE", "FEid", "FXid", "FELS", "PxSD", "pths", "extd", "extn", "cinf", "artd",
    };

    public int Version, Width, Height, Channels, Depth;
    public PsdColorMode Mode;
    /// <summary>The palette of an indexed picture: 256 reds, greens, blues.</summary>
    public byte[] Table = Array.Empty<byte>();
    public readonly List<PsdResource> Resources = new();
    public readonly List<PsdLayerInfo> Layers = new();
    /// <summary>The merged picture's transparency: a channel, or an entry of the palette; -1: none.</summary>
    public int Transparency = -1, TransparentEntry = -1;
    public PsdCompression Compression;
    /// <summary>Where the merged picture's data begins, behind the compression word.</summary>
    public int MergedAt;
    private bool _negativeCount, _saysTransparent;

    public static ImageDecodeException Damaged(string what) => new(ImageFormat.Psd, what);

    /// <summary>Colour channels of the document's mode. (Several inks are no picture that could be shown without knowing them: the first one stands for all.)</summary>
    public int Colours => Mode switch { PsdColorMode.Rgb or PsdColorMode.Lab => 3, PsdColorMode.Cmyk => 4, _ => 1 };

    /// <summary>Colours of the merged picture lie on white where it is transparent.</summary>
    public bool Matted => Transparency >= 0 && Mode is PsdColorMode.Rgb or PsdColorMode.Grayscale;

    /// <summary>Bytes of a row of a channel <paramref name="width"/> pixels wide.</summary>
    public int RowBytes(int width) => checked((int)(((long)width * Depth + 7) / 8));

    private byte[]? Resource(int id) => Resources.FirstOrDefault(r => r.Id == id)?.Data;

    private static int I32(byte[] b, int at) => BinaryPrimitives.ReadInt32BigEndian(b.AsSpan(at));
    private static int U16(byte[] b, int at) => BinaryPrimitives.ReadUInt16BigEndian(b.AsSpan(at));
    private static string Key(byte[] b, int at) => Encoding.Latin1.GetString(b, at, 4);

    private static string Mac(byte[] b, int at, int count)
    {
        var s = new StringBuilder(count);
        for (int i = 0; i < count; i++) s.Append(b[at + i] < 128 ? (char)b[at + i] : MacRoman[b[at + i] - 128]);
        return s.ToString();
    }

    /// <summary>
    /// Read a file's structure. <paramref name="words"/> gives the 16-bit words at many positions at once (the compression of every channel of every layer; they are all
    /// over the file).
    /// </summary>
    public static async Task<PsdFile> ReadAsync(PsdReader r, Func<int[], Task<int[]>> words)
    {
        var f = new PsdFile();
        var head = await r.TakeAsync(Math.Min(26, r.Length));
        if (head.Length < 4 || Key(head, 0) != "8BPS") throw Damaged("not a Photoshop file");
        if (head.Length < 26) throw Damaged("the file ends too early");
        f.Version = U16(head, 4);
        if (f.Version is not (1 or 2)) throw Damaged($"unknown version {f.Version}");
        (f.Channels, f.Height, f.Width, f.Depth, f.Mode) = (U16(head, 12), I32(head, 14), I32(head, 18), U16(head, 22), (PsdColorMode)U16(head, 24));
        int side = f.Version == 1 ? 30000 : 300000;
        if (f.Width < 1 || f.Height < 1 || f.Width > side || f.Height > side) throw Damaged($"invalid size {f.Width}x{f.Height}");
        if (!Enum.IsDefined(f.Mode)) throw Damaged($"unknown colour mode {(int)f.Mode}");
        if (f.Channels < f.Colours || f.Channels > 56) throw Damaged($"{f.Channels} channels for {f.Mode}");
        bool depthFits = f.Mode switch
        {
            PsdColorMode.Bitmap => f.Depth == 1,
            PsdColorMode.Indexed => f.Depth == 8,
            _ => f.Depth is 8 or 16 or 32,
        };
        if (!depthFits) throw Damaged($"{f.Depth} bits a sample for {f.Mode}");

        var table = await r.TakeAsync(await r.LengthAsync(false));
        if (f.Mode == PsdColorMode.Indexed)
        {
            if (table.Length < 768) throw Damaged("the palette is too short");
            f.Table = table;
        }
        f.ReadResources(await r.TakeAsync(await r.LengthAsync(false)));

        bool psb = f.Version == 2;
        long length = await r.LengthAsync(psb);
        long end = r.Position + length;
        if (length > 0) await f.ReadLayersAndMasksAsync(r, end);
        r.Seek(end, r.Length);

        int compression = U16(await r.TakeAsync(2), 0);
        if (compression > 3) throw Damaged($"unknown compression {compression}");
        f.Compression = (PsdCompression)compression;
        f.MergedAt = r.Position;

        await f.ReadCompressionsAsync(words);
        f.FindTransparency();
        f.FindGroups();
        return f;
    }

    private void ReadResources(byte[] b)
    {
        int p = 0;
        while (p + 12 <= b.Length)
        {
            string signature = Key(b, p);
            if (signature is not ("8BIM" or "MeSa" or "AgHg" or "PHUT" or "DCSR")) throw Damaged("the resources are damaged");
            int id = U16(b, p + 4), name = b[p + 6];
            int data = p + 6 + (name + 2 & ~1);
            if (data + 4 > b.Length) throw Damaged("the resources are damaged");
            int length = I32(b, data);
            if (length < 0 || length > b.Length - data - 4) throw Damaged("the resources are damaged");
            Resources.Add(new PsdResource(id, Mac(b, p + 7, name), b.AsSpan(data + 4, length).ToArray()));
            p = data + 4 + length + (length & 1);
        }
    }

    private async Task ReadLayersAndMasksAsync(PsdReader r, long end)
    {
        bool psb = Version == 2;
        long length = await r.LengthAsync(psb);
        long after = r.Position + length;
        if (length > 0) await ReadLayersAsync(r, after);
        r.Seek(after, end);

        // the mask of the whole document's overlay; some programs leave it out
        if (end - r.Position < 4) return;
        var next = await r.TakeAsync(4);
        if (Key(next, 0) is "8BIM" or "8B64") r.Seek(r.Position - 4, end);
        else
        {
            long mask = BinaryPrimitives.ReadUInt32BigEndian(next);
            if (mask > end - r.Position) return;
            r.Seek(r.Position + mask, end);
        }

        while (end - r.Position >= 12)
        {
            var (key, size) = await BlockAsync(r, end);
            if (key == null) return;
            long data = r.Position;
            if (key is "Lr16" or "Lr32" or "Layr" && size > 0)
            {
                Layers.Clear();
                await ReadLayersAsync(r, data + size);
            }
            else if (key is "Mtrn" or "Mt16" or "Mt32") _saysTransparent = true;
            r.Seek(Math.Min(data + (size + 3 & ~3L), end), end);
        }
    }

    /// <summary>The head of a block: its key and the length of its data; no key: something else begins here.</summary>
    private async ValueTask<(string? Key, long Length)> BlockAsync(PsdReader r, long end)
    {
        var head = await r.TakeAsync(8);
        if (Key(head, 0) is not ("8BIM" or "8B64"))
        {
            r.Seek(r.Position - 8, end);
            return (null, 0);
        }
        string key = Key(head, 4);
        long length = await r.LengthAsync(Version == 2 && Wide.Contains(key));
        if (length > end - r.Position) throw Damaged($"the block {key} is longer than what is around it");
        return (key, length);
    }

    private async Task ReadLayersAsync(PsdReader r, long end)
    {
        bool psb = Version == 2;
        int count = (short)U16(await r.TakeAsync(2), 0);
        _negativeCount = count < 0;
        count = Math.Abs(count);
        var channels = new List<(int Id, long Length)[]>(Math.Min(count, 1024));
        for (int k = 0; k < count; k++)
        {
            if (r.Position >= end) throw Damaged("the list of the layers ends too early");
            var head = await r.TakeAsync(18);
            int top = I32(head, 0), left = I32(head, 4), n = U16(head, 16);
            long height = (long)I32(head, 8) - top, width = (long)I32(head, 12) - left;
            if (n > 64) throw Damaged($"layer {k} has {n} channels");
            if (width > 300000 || height > 300000) throw Damaged($"layer {k} is {width}x{height}");
            if (width <= 0 || height <= 0) width = height = 0;
            int each = psb ? 10 : 6;
            var list = await r.TakeAsync(n * each);
            var of = new (int Id, long Length)[n];
            for (int c = 0; c < n; c++)
            {
                of[c] = ((short)U16(list, c * each), psb ? BinaryPrimitives.ReadInt64BigEndian(list.AsSpan(c * each + 2)) : BinaryPrimitives.ReadUInt32BigEndian(list.AsSpan(c * each + 2)));
                if (of[c].Length < 0 || of[c].Length > r.Length) throw Damaged($"a channel of layer {k} is longer than the file");
            }
            channels.Add(of);
            var rest = await r.TakeAsync(12);
            if (Key(rest, 0) != "8BIM") throw Damaged($"layer {k} is damaged");
            string blend = Key(rest, 4);
            int flags = rest[10];
            var layer = new PsdLayerInfo
            {
                Index = k, Name = "", Left = left, Top = top, Width = (int)width, Height = (int)height, BlendKey = blend, Blend = PsdFormat.BlendMode(blend), Opacity = rest[8],
                Clipped = rest[9] != 0, TransparencyProtected = (flags & 1) != 0, Visible = (flags & 2) == 0, Channels = Array.Empty<PsdChannelInfo>(), Blocks = Array.Empty<string>(),
            };
            long extra = await r.LengthAsync(false);
            long after = r.Position + extra;
            if (after > end) throw Damaged($"layer {k} is damaged");
            Layers.Add(extra == 0 ? layer : await ReadExtraAsync(r, after, layer, of.Any(c => c.Id == -3)));
            r.Seek(after, end);
        }

        // the channels' data, one after the other
        long at = r.Position;
        for (int k = 0; k < count; k++)
        {
            var infos = new PsdChannelInfo[channels[k].Length];
            for (int c = 0; c < infos.Length; c++)
            {
                var (id, length) = channels[k][c];
                if (at + length > end) throw Damaged($"the data of layer {k} ends too early");
                infos[c] = new PsdChannelInfo(id, length >= 2 ? PsdCompression.Raw : null, length) { At = length >= 2 ? (int)at + 2 : 0 };
                at += length;
            }
            Layers[k] = Layers[k] with { Channels = infos };
        }
    }

    private static PsdMaskInfo Mask(byte[] b, int rectangle, int colour, int flags)
    {
        int top = I32(b, rectangle), left = I32(b, rectangle + 4);
        long height = (long)I32(b, rectangle + 8) - top, width = (long)I32(b, rectangle + 12) - left;
        if (width > 300000 || height > 300000) throw Damaged($"a mask of {width}x{height}");
        if (width <= 0 || height <= 0) width = height = 0;
        return new PsdMaskInfo(left, top, (int)width, (int)height, (byte)colour, (flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0, (flags & 8) != 0);
    }

    private async Task<PsdLayerInfo> ReadExtraAsync(PsdReader r, long end, PsdLayerInfo layer, bool joined)
    {
        var mask = await r.TakeAsync(Math.Min(await r.LengthAsync(false), end - r.Position));
        if (mask.Length >= 18)
        {
            int p = 18;
            var drawn = Mask(mask, 0, mask[16], mask[17]);
            // (the length alone does not tell whether there is a second mask: parameters can be as long)
            if (joined && mask.Length >= 36)
            {
                layer = layer with { JoinedMask = Mask(mask, 20, mask[19], mask[18]) };
                p = 36;
            }
            if ((mask[17] & 16) != 0 && p < mask.Length)
            {
                int which = mask[p++];
                int? Byte(int bit) => (which & bit) != 0 && p + 1 <= mask.Length ? mask[p++] : null;
                double? Double(int bit)
                {
                    if ((which & bit) == 0 || p + 8 > mask.Length) return null;
                    p += 8;
                    return BinaryPrimitives.ReadDoubleBigEndian(mask.AsSpan(p - 8));
                }
                int? density = Byte(1);
                double? feather = Double(2);
                int? vectorDensity = Byte(4);
                double? vectorFeather = Double(8);
                drawn = drawn with { Density = density, Feather = feather, VectorDensity = vectorDensity, VectorFeather = vectorFeather };
            }
            layer = layer with { Mask = drawn };
        }
        long ranges = await r.LengthAsync(false);
        r.Seek(r.Position + ranges, end);
        if (r.Position >= end) return layer;

        int length = (await r.TakeAsync(1))[0];
        var name = await r.TakeAsync(Math.Min(length + 4 & ~3, end - r.Position + 1) - 1);
        layer = layer with { Name = Mac(name, 0, Math.Min(length, name.Length)) };

        var blocks = new List<string>();
        while (end - r.Position >= 12)
        {
            var (key, size) = await BlockAsync(r, end);
            if (key == null) break;
            long data = r.Position;
            blocks.Add(key);
            if (key == "luni" && size >= 4)
            {
                var text = await r.TakeAsync(size);
                int units = Math.Min(Math.Max(I32(text, 0), 0), (text.Length - 4) / 2);
                layer = layer with { Name = Encoding.BigEndianUnicode.GetString(text, 4, units * 2).TrimEnd('\0') };
            }
            else if (key is "lsct" or "lsdk" && size >= 4 && layer.Kind == PsdLayerKind.Layer)
            {
                var section = await r.TakeAsync(Math.Min(size, 12));
                int kind = I32(section, 0);
                if (kind is >= 1 and <= 3) layer = layer with { Kind = (PsdLayerKind)kind };
                // a group's blend mode is here: for "pass through" the layer record says "normal"
                if (kind is 1 or 2 && section.Length == 12 && Key(section, 4) == "8BIM") layer = layer with { BlendKey = Key(section, 8), Blend = PsdFormat.BlendMode(Key(section, 8)) };
            }
            else if (key == "iOpa" && size >= 1) layer = layer with { FillOpacity = (await r.TakeAsync(1))[0] };
            else if (key == "lyid" && size >= 4) layer = layer with { Id = I32(await r.TakeAsync(4), 0) };
            r.Seek(data + size, end);
        }
        return layer with { Blocks = blocks };
    }

    private async Task ReadCompressionsAsync(Func<int[], Task<int[]>> words)
    {
        var at = Layers.SelectMany(l => l.Channels).Where(c => c.Compression != null).Select(c => c.At - 2).ToArray();
        var found = at.Length == 0 ? at : await words(at);
        int next = 0;
        for (int k = 0; k < Layers.Count; k++)
        {
            var layer = Layers[k];
            var channels = layer.Channels.ToArray();
            for (int c = 0; c < channels.Length; c++)
            {
                if (channels[c].Compression == null) continue;
                int word = found[next++];
                if (word > 3) throw Damaged($"layer {k} has the unknown compression {word}");
                channels[c] = channels[c] with { Compression = (PsdCompression)word };
            }
            bool Has(int id) => layer.Width > 0 && channels.Any(c => c.Id == id && c.Length > 2);
            Layers[k] = layer with { Channels = channels, HasPixels = Enumerable.Range(0, Colours).All(Has), HasAlpha = Has(-1) };
        }
    }

    private void FindTransparency()
    {
        if (Mode == PsdColorMode.Indexed && Resource(1047) is { Length: >= 2 } entry && U16(entry, 0) < 256) TransparentEntry = U16(entry, 0);
        if (Mode == PsdColorMode.Multichannel || Channels <= Colours) return;
        var ids = Resource(1053) is { } b ? Enumerable.Range(0, b.Length / 4).Select(i => I32(b, i * 4)).ToList() : new List<int>();
        // a file of a program that writes no layers and does not say what its channels are: the one behind the colours is transparency
        bool silent = Layers.Count == 0 && ids.Count == 0 && Channels == Colours + 1 && Resource(1007) == null && Resource(1077) == null;
        if (_negativeCount) Transparency = Colours;
        else if (ids.Contains(0)) Transparency = Channels - ids.Count + ids.IndexOf(0) is var at && at >= Colours ? at : -1;
        else if (_saysTransparent || silent) Transparency = Colours;
    }

    private void FindGroups()
    {
        // from the top: a group's upper end, its layers, its lower end
        var open = new Stack<int>();
        for (int k = Layers.Count - 1; k >= 0; k--)
        {
            var kind = Layers[k].Kind;
            int group = open.Count > 0 ? open.Peek() : -1;
            Layers[k] = Layers[k] with { Group = group };
            if (kind == PsdLayerKind.GroupEnd && open.Count > 0) open.Pop();
            if (kind is PsdLayerKind.OpenGroup or PsdLayerKind.ClosedGroup) open.Push(k);
        }
    }

    public ImageInfo Info => new(ImageFormat.Psd, Width, Height, Transparency >= 0 || TransparentEntry >= 0, Depth);

    public PsdFileInfo Facts => new(Info, Mode, Channels, Transparency, Version == 2, Resource(1057) is not { Length: >= 5 } version || version[4] != 0, Layers);

    public PsdMetadata Metadata
    {
        get
        {
            var r = Resource(1005) is { Length: >= 16 } b ? b : null;
            return new PsdMetadata(Resource(1039), Resource(1058), Resource(1060), r == null ? 0 : (uint)I32(r, 0) / 65536.0, r == null ? 0 : (uint)I32(r, 8) / 65536.0, Resources);
        }
    }
}

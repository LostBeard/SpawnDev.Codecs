// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What the PSD writer does on the host: it checks the document, lists the pictures and channels in the file's order, and builds everything of the
// file that is not pixels: header, colour mode data, resources, layer records, blocks.
//
// Written from Adobe's Photoshop File Formats Specification; where it is silent or wrong, from Photoshop's own files (psd-tools' test files, MIT):
// the order inside a mask's block, the blend mode of a group, which lengths a PSB has with 8 bytes, what an empty 32-bit document has as its colour
// mode data.

using System.Text;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;

namespace SpawnDev.Codecs.Images.Psd;

public sealed partial class PsdEncoderGpu
{
    /// <summary>One picture that planes come from: a layer, a mask, the merged picture, a further channel.</summary>
    private sealed class Source
    {
        public int Width, Height;
        /// <summary>Samples a pixel in the input, planes in the file, bytes of a row of a plane in the file.</summary>
        public int Components, Planes, RowBytes;
        /// <summary>Which sample of a pixel is the first plane, and the one that is transparency when the colours are laid over white (-1: they are not).</summary>
        public int Rotate, Matte = -1;
        /// <summary>The first plane's place among the lengths of the layers' channels; -1: a picture of the merged image.</summary>
        public int Slot = -1;
        public ReadOnlyMemory<byte> Managed;
        public ArrayView1D<byte, Stride1D.Dense>? Device;
        /// <summary>The pixels on the accelerator, while their batch is coded.</summary>
        public ArrayView<byte> View;
        public long InputBytes;
        public long PlaneBytes => (long)RowBytes * Height;
    }

    /// <summary>A checked document: its pictures and channels.</summary>
    private sealed class Shape
    {
        public bool Large;
        public int Depth, SampleBytes, Colours, Level, MergedChannels, Slots;
        public PsdCompression LayerCompression, MergedCompression;
        /// <summary>The pictures in the file's order: the layers', then those of the merged image.</summary>
        public readonly List<Source> Sources = new();
        /// <summary>Every layer's channels: number, and the place among the lengths; -1: without data.</summary>
        public readonly List<List<(int Id, int Slot)>> Channels = new();
        /// <summary>The places of all layers' channels in the file's order.</summary>
        public readonly List<int> FileChannels = new();

        /// <summary>Bytes of an entry in a list of row lengths.</summary>
        public int RowEntry => Large ? 4 : 2;

        public PsdCompression CompressionOf(Source s) => s.Slot < 0 ? MergedCompression : LayerCompression;

        /// <summary>Bytes of all layers' channels with their compression words.</summary>
        public long ChannelBytes(long[] lengths) => 2L * FileChannels.Count + lengths.Sum();

        /// <summary>The most that a plane can take.</summary>
        public long MaxPlane(Source s) => CompressionOf(s) switch
        {
            PsdCompression.Raw => s.PlaneBytes,
            PsdCompression.Rle => (RowEntry + MaxRow(s.RowBytes)) * s.Height,
            _ => ZlibCompressorGpu.GetMaxCompressedSize((int)s.PlaneBytes),
        };

        /// <summary>The compression words of the layers' channels, the first of which is at <paramref name="at"/>: pairs of place and value.</summary>
        public int[] Words(long[] lengths, long at)
        {
            var words = new int[2 * FileChannels.Count];
            for (int c = 0; c < FileChannels.Count; c++)
            {
                int slot = FileChannels[c];
                words[2 * c] = Checked(at, "The file");
                words[2 * c + 1] = slot < 0 ? 0 : (int)LayerCompression;
                at += 2 + (slot < 0 ? 0 : lengths[slot]);
            }
            return words;
        }
    }

    private static int Checked(long v, string what) =>
        v is < 0 or > int.MaxValue ? throw new ArgumentException($"{what} would be larger than 2 GB, more than the writer can do.") : (int)v;

    /// <summary>Worst case of the length of a packed row of n bytes.</summary>
    private static long MaxRow(int n) => (long)n + (n + 127) / 128;

    // ------------------------------------------------------------------ checks

    private static Shape Describe(PsdDocument document)
    {
        ArgumentNullException.ThrowIfNull(document);
        const string name = nameof(document);
        int side = document.LargeDocument ? PsdFormat.MaxLargeSide : PsdFormat.MaxSide;
        if (document.Width < 1 || document.Width > side) throw new ArgumentOutOfRangeException(name, $"Width {document.Width} is not in 1..{side}.");
        if (document.Height < 1 || document.Height > side) throw new ArgumentOutOfRangeException(name, $"Height {document.Height} is not in 1..{side}.");
        if (document.Layers is null || document.Channels is null || document.Blocks is null || document.Resources is null)
            throw new ArgumentException("A list of the document is null.", name);
        if (document.Layers.Count > PsdFormat.MaxLayers) throw new ArgumentException($"{document.Layers.Count} layers; the writer takes at most {PsdFormat.MaxLayers}.", name);
        if (document.CompressionLevel is < 0 or > DeflateGpu.LevelHuffmanOnly)
            throw new ArgumentOutOfRangeException(name, $"CompressionLevel {document.CompressionLevel} is not in 0..{DeflateGpu.LevelHuffmanOnly}.");
        if (!(document.DotsPerInch > 0 && document.DotsPerInch < 32768)) throw new ArgumentOutOfRangeException(name, $"DotsPerInch {document.DotsPerInch} is not more than 0 and less than 32768.");

        var mode = document.ColorMode;
        int depth = mode == PsdColorMode.Bitmap ? 1 : document.BitDepth;
        var (colours, depths, layered) = mode switch
        {
            PsdColorMode.Rgb => (3, 32, true),
            PsdColorMode.Grayscale => (1, 32, true),
            PsdColorMode.Cmyk => (4, 16, true),
            PsdColorMode.Lab => (3, 16, true),
            PsdColorMode.Duotone => (1, 8, true),
            PsdColorMode.Indexed => (1, 8, false),
            PsdColorMode.Bitmap => (1, 1, false),
            PsdColorMode.Multichannel => (0, 16, false),
            _ => throw new ArgumentOutOfRangeException(name, $"Colour mode {mode} is not one of Photoshop's."),
        };
        if (mode != PsdColorMode.Bitmap && (depth is not (8 or 16 or 32) || depth > depths))
            throw new ArgumentOutOfRangeException(name, $"{mode} documents have {(depths == 8 ? "8" : depths == 16 ? "8 or 16" : "8, 16 or 32")} bits a sample, not {depth}.");
        var shape = new Shape
        {
            Large = document.LargeDocument, Depth = depth, SampleBytes = Math.Max(1, depth / 8), Colours = colours, Level = document.CompressionLevel,
            LayerCompression = document.LayerCompression ?? (depth > 8 ? PsdCompression.ZipPrediction : PsdCompression.Rle),
            MergedCompression = document.CompositeCompression ?? (depth > 8 ? PsdCompression.Raw : PsdCompression.Rle),
        };
        if (!Enum.IsDefined(shape.LayerCompression) || !Enum.IsDefined(shape.MergedCompression)) throw new ArgumentOutOfRangeException(name, "A compression that Photoshop does not have.");
        if (depth == 1 && shape.MergedCompression == PsdCompression.ZipPrediction) throw new ArgumentException("A bitmap has no differences to predict: take Zip.", name);
        if (!layered && document.Layers.Count > 0) throw new ArgumentException($"{mode} documents have no layers.", name);

        Source Add(string what, int width, int height, int components, int planes, (ReadOnlyMemory<byte> Managed, ArrayView1D<byte, Stride1D.Dense>? Device) pixels)
        {
            long need = (long)width * height * components * shape.SampleBytes;
            if (need > int.MaxValue - 4096) throw new ArgumentException($"{what}: {width}x{height} is too large for the PSD writer.", name);
            long length = pixels.Device is { } device ? device.Length : pixels.Managed.Length;
            if (length < need)
                throw new ArgumentException($"{what}: the {(pixels.Device != null ? "accelerator view holds" : "pixels hold")} {length} bytes; {width}x{height} with {components} x {shape.SampleBytes} bytes a pixel needs {need}.", name);
            var s = new Source
            {
                Width = width, Height = height, Components = components, Planes = planes, RowBytes = depth == 1 ? (width + 7) / 8 : width * shape.SampleBytes,
                Managed = pixels.Managed, Device = pixels.Device, InputBytes = need,
            };
            shape.Sources.Add(s);
            return s;
        }

        // ---- the layers, lowest first: a group's lower end, what is in it, its upper end ----
        int inside = 0;
        for (int i = 0; i < document.Layers.Count; i++)
        {
            var l = document.Layers[i] ?? throw new ArgumentException($"Layer {i} is null.", name);
            string what = $"Layer {i}";
            if (l.Name is null) throw new ArgumentException($"{what}: Name is null.", name);
            CheckBlocks(l.Blocks, what);
            PsdFormat.BlendKey(l.Blend);
            bool group = l.Kind is PsdLayerKind.OpenGroup or PsdLayerKind.ClosedGroup, empty = l.Width == 0 && l.Height == 0;
            if (!Enum.IsDefined(l.Kind)) throw new ArgumentOutOfRangeException(name, $"{what}: kind {l.Kind}.");
            if (l.Blend == PsdBlendMode.PassThrough && !group) throw new ArgumentException($"{what}: only a group can pass through.", name);
            if (l.Kind == PsdLayerKind.GroupEnd) inside++;
            if (group && --inside < 0) throw new ArgumentException($"{what}: the upper end of a group without a lower one before it.", name);
            var pixels = Pixels(what, l.Rgba, l.RgbaView, l.Samples, l.SamplesView);
            var channels = new List<(int, int)>();
            if (empty)
            {
                if (pixels.Device != null || !pixels.Managed.IsEmpty) throw new ArgumentException($"{what} has pixels, but no width and height.", name);
                for (int c = -1; c < colours; c++) channels.Add((c, -1));
            }
            else
            {
                if (l.Kind != PsdLayerKind.Layer) throw new ArgumentException($"{what}: an end of a group has no pixels.", name);
                CheckRectangle(what, l.Left, l.Top, l.Width, l.Height, side);
                var s = Add(what, l.Width, l.Height, colours + 1, colours + (l.HasAlpha ? 1 : 0), pixels);
                s.Rotate = l.HasAlpha ? colours : 0;
                s.Slot = shape.Slots;
                for (int c = l.HasAlpha ? -1 : 0; c < colours; c++) channels.Add((c, shape.Slots++));
            }
            if (l.JoinedMask != null && l.Mask == null) throw new ArgumentException($"{what}: JoinedMask is for a layer that has a Mask too.", name);
            foreach (var (id, mask) in new[] { (-2, l.Mask), (-3, l.JoinedMask) })
            {
                if (mask == null) continue;
                var m = mask.Info ?? throw new ArgumentException($"{what}: a mask without Info.", name);
                if (m.Density is < 0 or > 255 || m.VectorDensity is < 0 or > 255 || m.Feather is < 0 or double.NaN || m.VectorFeather is < 0 or double.NaN)
                    throw new ArgumentOutOfRangeException(name, $"{what}: a mask's density is 0 to 255, its feather not negative.");
                if (m.Width == 0 && m.Height == 0)
                {
                    channels.Add((id, -1));
                    continue;
                }
                CheckRectangle($"{what}, mask", m.Left, m.Top, m.Width, m.Height, side);
                Add($"{what}, mask", m.Width, m.Height, 1, 1, (mask.Samples, mask.SamplesView)).Slot = shape.Slots;
                channels.Add((id, shape.Slots++));
            }
            shape.Channels.Add(channels);
            foreach (var (_, slot) in channels) shape.FileChannels.Add(slot);
        }
        if (inside > 0) throw new ArgumentException($"{inside} groups have a lower end, but no upper one.", name);

        // ---- the merged picture and further channels ----
        var merged = document.Composite;
        if (mode == PsdColorMode.Multichannel)
        {
            if (document.Channels.Count == 0) throw new ArgumentException("A multichannel document has its channels in Channels.", name);
            if (merged is { HasAlpha: true } || merged != null && (merged.RgbaView != null || merged.SamplesView != null || !merged.Rgba.IsEmpty || !merged.Samples.IsEmpty))
                throw new ArgumentException("A multichannel document has its channels in Channels, no Composite.", name);
        }
        else
        {
            ArgumentNullException.ThrowIfNull(merged);
            if (merged.HasAlpha && !layered) throw new ArgumentException($"{mode} documents have no transparency.", name);
            var s = Add("Composite", document.Width, document.Height, layered ? colours + 1 : 1, colours + (merged.HasAlpha ? 1 : 0), Pixels("Composite", merged.Rgba, merged.RgbaView, merged.Samples, merged.SamplesView));
            if (merged.HasAlpha && mode is (PsdColorMode.Rgb or PsdColorMode.Grayscale)) s.Matte = colours;
        }
        if (mode == PsdColorMode.Bitmap && document.Channels.Count > 0) throw new ArgumentException("A bitmap has no further channels.", name);
        for (int i = 0; i < document.Channels.Count; i++)
        {
            var c = document.Channels[i] ?? throw new ArgumentException($"Channel {i} is null.", name);
            if (c.Name is null || c.Color is null || c.Color.Count > 4) throw new ArgumentException($"Channel {i} needs a name and a colour of up to four numbers.", name);
            if (c.Opacity is < 0 or > 100 || c.ColorSpace is < 0 or > 65535 || !Enum.IsDefined(c.Kind)) throw new ArgumentOutOfRangeException(name, $"Channel {i}: opacity {c.Opacity}, colour space {c.ColorSpace}, kind {c.Kind}.");
            Add($"Channel {i}", document.Width, document.Height, 1, 1, (c.Samples, c.SamplesView));
        }
        shape.MergedChannels = shape.Sources.Where(s => s.Slot < 0).Sum(s => s.Planes);
        if (shape.MergedChannels > PsdFormat.MaxChannels) throw new ArgumentException($"{shape.MergedChannels} channels; a file has at most {PsdFormat.MaxChannels}.", name);

        // ---- the rest ----
        CheckBlocks(document.Blocks, "The document");
        if (document.Resources.Any(r => r is null || r.Data is null || r.Name is null || r.Id is < 0 or > 65535)) throw new ArgumentException("A resource needs a number, a name (which may be empty) and data.", name);
        if (mode == PsdColorMode.Indexed)
        {
            if (document.Palette.Length is 0 or > 768 || document.Palette.Length % 3 != 0) throw new ArgumentException($"An indexed picture needs a Palette of 1 to 256 colours of 3 bytes; it has {document.Palette.Length} bytes.", name);
            if (document.TransparentIndex is < 0 or > 255) throw new ArgumentOutOfRangeException(name, $"TransparentIndex {document.TransparentIndex} is not in 0..255.");
            if (document.ColorModeData != null) throw new ArgumentException("The colour mode data of an indexed picture is its Palette.", name);
        }
        else if (!document.Palette.IsEmpty || document.TransparentIndex != null) throw new ArgumentException("Palette and TransparentIndex are for indexed pictures.", name);
        // (a PSD has the length of a packed row in 16 bits)
        foreach (var s in shape.Sources)
            if (!shape.Large && shape.CompressionOf(s) == PsdCompression.Rle && MaxRow(s.RowBytes) > 65535)
                throw new ArgumentException($"Rows of {s.RowBytes} bytes can be too long for run lengths in a PSD: write a PSB (LargeDocument) or take another compression.", name);
        return shape;

        (ReadOnlyMemory<byte> Managed, ArrayView1D<byte, Stride1D.Dense>? Device) Pixels(string what, ReadOnlyMemory<byte> rgba, ArrayView1D<byte, Stride1D.Dense>? rgbaView, ReadOnlyMemory<byte> samples, ArrayView1D<byte, Stride1D.Dense>? samplesView)
        {
            if (rgbaView == null && rgba.IsEmpty) return (samples, samplesView);
            if (samplesView != null || !samples.IsEmpty) throw new ArgumentException($"{what} has its pixels twice, in Rgba and in Samples.", name);
            if (mode != PsdColorMode.Rgb || depth != 8) throw new ArgumentException($"{what}: Rgba is for RGB documents of 8 bits; {mode} with {depth} bits takes Samples.", name);
            return (rgba, rgbaView);
        }

        static void CheckRectangle(string what, int left, int top, int width, int height, int side)
        {
            if (width < 1 || width > side || height < 1 || height > side) throw new ArgumentOutOfRangeException(name, $"{what}: {width}x{height} is not in 1..{side}.");
            if ((long)left + width > int.MaxValue || (long)top + height > int.MaxValue) throw new ArgumentOutOfRangeException(name, $"{what}: the right or lower edge is no 32-bit number.");
        }

        static void CheckBlocks(IReadOnlyList<PsdBlock> blocks, string what)
        {
            if (blocks is null || blocks.Any(b => b is null || b.Data is null || b.Key is not { Length: 4 } || b.Key.Any(c => c is < ' ' or > '~')))
                throw new ArgumentException($"{what}: a block needs a key of four ASCII characters and data.", name);
        }
    }

    // ------------------------------------------------------------------ metadata

    /// <summary>What Photoshop writes as the colour mode data of a new 32-bit document (how it shows more light than a screen has).</summary>
    private const string HdrToning = "68647274000000033f000000000000020000000800440065006600610075006c00740000000200020000000000ff00ff010100000000000000004180000000000001000000003f800000"
        + "686472610000000600000000000000000000000000000000000000003f800000000000000000";

    /// <summary>
    /// The bytes of the file before the first layer's first compression word, and those between the last channel and the merged picture's data (its
    /// compression word included). The first ones are as many whatever the <paramref name="lengths"/> of the channels are.
    /// </summary>
    private static (byte[] Head, byte[] Tail) BuildMetadata(PsdDocument document, Shape shape, long[] lengths)
    {
        BigEndian w = new(shape.Large), tail = new(shape.Large), blocks = new(shape.Large);
        w.Text("8BPS");
        w.U16(shape.Large ? 2 : 1);
        w.Zero(6);
        w.U16(shape.MergedChannels);
        w.I32(document.Height);
        w.I32(document.Width);
        w.U16(shape.Depth);
        w.U16((int)document.ColorMode);
        byte[] colours = document.ColorMode == PsdColorMode.Indexed ? Table(document.Palette.Span) : document.ColorModeData ?? (shape.Depth == 32 ? Convert.FromHexString(HdrToning) : Array.Empty<byte>());
        w.I32(colours.Length);
        w.Bytes(colours);
        byte[] resources = BuildResources(document);
        w.I32(resources.Length);
        w.Bytes(resources);

        // the layers and masks
        bool boxed = shape.Depth > 8, transparent = document.Composite is { HasAlpha: true };
        if (boxed && transparent) blocks.Block(shape.Depth == 16 ? "Mt16" : "Mt32", Array.Empty<byte>(), 4);
        foreach (var b in document.Blocks) blocks.Block(b.Key, b.Data, 4);
        int layers = document.Layers.Count, size = shape.Large ? 8 : 4;
        if (layers == 0 && blocks.Length == 0) w.Size(0);
        else if (layers == 0)
        {
            w.Size(size + 4 + blocks.Length);
            w.Size(0);
            w.I32(0);     // the global mask: none
            tail.Bytes(blocks.ToArray());
        }
        else
        {
            var records = new BigEndian(shape.Large);
            for (int k = 0; k < layers; k++) Record(records, document.Layers[k], shape.Channels[k], lengths);
            long info = 2 + records.Length + shape.ChannelBytes(lengths);
            // (a multiple of 4 bytes, as in Photoshop's files: the length of the list counts the zeros at its end, the length of a block does not)
            int pad = (int)(-info & 3);
            if (boxed)
            {
                // a list of its own, behind an empty one
                w.Size(size + 4 + 8 + size + info + pad + blocks.Length);
                w.Size(0);
                w.I32(0);
                w.BlockHead(shape.Depth == 16 ? "Lr16" : "Lr32", info);
                w.U16(layers);
            }
            else
            {
                w.Size(size + info + pad + 4 + blocks.Length);
                w.Size(info + pad);
                // the count is negative when the first channel behind the colours is the merged picture's transparency
                w.U16(transparent ? -layers : layers);
            }
            w.Bytes(records.ToArray());
            tail.Zero(pad);
            if (!boxed) tail.I32(0);
            tail.Bytes(blocks.ToArray());
        }
        tail.U16((int)shape.MergedCompression);
        return (w.ToArray(), tail.ToArray());
    }

    /// <summary>256 reds, greens and blues from a palette of colours; what it does not have is black.</summary>
    private static byte[] Table(ReadOnlySpan<byte> palette)
    {
        var table = new byte[768];
        for (int i = 0; i < palette.Length; i++) table[i % 3 * 256 + i / 3] = palette[i];
        return table;
    }

    private static void Record(BigEndian w, PsdLayer l, List<(int Id, int Slot)> channels, long[] lengths)
    {
        w.I32(l.Top); w.I32(l.Left); w.I32(l.Top + l.Height); w.I32(l.Left + l.Width);
        w.U16(channels.Count);
        foreach (var (channel, slot) in channels)
        {
            w.U16(channel);
            w.Size(2 + (slot < 0 ? 0 : lengths[slot]));
        }
        bool group = l.Kind is PsdLayerKind.OpenGroup or PsdLayerKind.ClosedGroup, empty = l.Width == 0;
        w.Text("8BIM");
        // (a group that passes through says so in its block below, and "normal" here)
        w.Text(PsdFormat.BlendKey(l.Blend == PsdBlendMode.PassThrough ? PsdBlendMode.Normal : l.Blend));
        w.U8(l.Opacity);
        w.U8(l.Clipped ? 1 : 0);
        w.U8((l.TransparencyProtected ? 1 : 0) | (l.Visible ? 0 : 2) | 8 | (empty ? 16 : 0));
        w.U8(0);

        var extra = new BigEndian(w.Large);
        byte[] mask = MaskData(l);
        extra.I32(mask.Length);
        extra.Bytes(mask);
        extra.I32(0);     // blending ranges: none
        // the name: one length byte, at most 255 ASCII characters, padded to a multiple of 4 (length byte included)
        extra.Pascal(l.Name);
        extra.Pad(4);
        void Own(string key, byte[] data)
        {
            if (l.Blocks.All(b => b.Key != key)) extra.Block(key, data, 2);
        }
        // the Unicode name: the count and UTF-16 code units, padded to 4
        var name = new BigEndian(w.Large);
        name.I32(l.Name.Length);
        foreach (char c in l.Name) name.U16(c);
        name.Pad(4);
        Own("luni", name.ToArray());
        if (l.Kind != PsdLayerKind.Layer)
        {
            var end = new BigEndian(w.Large);
            end.I32((int)l.Kind);
            if (group)
            {
                end.Text("8BIM");
                end.Text(PsdFormat.BlendKey(l.Blend));
                end.I32(0);
            }
            Own("lsct", end.ToArray());
        }
        if (l.Id is { } id) Own("lyid", new[] { (byte)(id >> 24), (byte)(id >> 16), (byte)(id >> 8), (byte)id });
        if (l.FillOpacity != 255) Own("iOpa", new byte[] { l.FillOpacity, 0, 0, 0 });
        foreach (var b in l.Blocks) extra.Block(b.Key, b.Data, 2);
        w.I32(extra.Length);
        w.Bytes(extra.ToArray());
    }

    /// <summary>A layer's mask: rectangle, value outside, flags; the same of the joined mask in another order; density and feather; padded to 4.</summary>
    private static byte[] MaskData(PsdLayer l)
    {
        if (l.Mask is not { Info: var m }) return Array.Empty<byte>();
        var w = new BigEndian(false);
        int said = (m.Density != null ? 1 : 0) | (m.Feather != null ? 2 : 0) | (m.VectorDensity != null ? 4 : 0) | (m.VectorFeather != null ? 8 : 0);
        void Rectangle(PsdMaskInfo i) { w.I32(i.Top); w.I32(i.Left); w.I32(i.Top + i.Height); w.I32(i.Left + i.Width); }
        static int Flags(PsdMaskInfo i) => (i.RelativeToLayer ? 1 : 0) | (i.Disabled ? 2 : 0) | (i.Inverted ? 4 : 0) | (i.Rendered ? 8 : 0);
        Rectangle(m);
        w.U8(m.DefaultValue);
        w.U8(Flags(m) | (said != 0 ? 16 : 0));
        if (l.JoinedMask is { Info: var joined })
        {
            w.U8(Flags(joined));
            w.U8(joined.DefaultValue);
            Rectangle(joined);
        }
        if (said != 0) w.U8(said);
        if (m.Density is { } density) w.U8(density);
        if (m.Feather is { } feather) w.I64(BitConverter.DoubleToInt64Bits(feather));
        if (m.VectorDensity is { } vectorDensity) w.U8(vectorDensity);
        if (m.VectorFeather is { } vectorFeather) w.I64(BitConverter.DoubleToInt64Bits(vectorFeather));
        w.Pad(4);
        return w.ToArray();
    }

    /// <summary>The image resources: what the document says in numbers and names, and those given as they are.</summary>
    private static byte[] BuildResources(PsdDocument document)
    {
        var w = new BigEndian(false);
        void Write(int id, string name, byte[] data)
        {
            w.Text("8BIM");
            w.U16(id);
            w.Pascal(name);
            w.Pad(2);
            w.I32(data.Length);
            w.Bytes(data);
            w.Pad(2);
        }
        void Own(int id, byte[]? data)
        {
            if (data != null && document.Resources.All(r => r.Id != id)) Write(id, "", data);
        }
        byte[] Bytes(Action<BigEndian> fill)
        {
            var b = new BigEndian(false);
            fill(b);
            return b.ToArray();
        }

        int dpi = (int)Math.Min(int.MaxValue, Math.Round(document.DotsPerInch * 65536));
        Own(1005, Bytes(b => { for (int k = 0; k < 2; k++) { b.I32(dpi); b.U16(1); b.U16(1); } }));
        // the channels behind the colours: names, numbers (0 is transparency), and how they show
        bool transparent = document.Composite is { HasAlpha: true };
        if (transparent || document.Channels.Count > 0)
        {
            var names = document.Channels.Select(c => c.Name).ToList();
            if (transparent) names.Insert(0, "Transparency");
            Own(1006, Bytes(b => names.ForEach(b.Pascal)));
            Own(1045, Bytes(b => names.ForEach(n => { b.I32(n.Length + 1); foreach (char c in n) b.U16(c); b.U16(0); })));
            Own(1053, Bytes(b => { for (int k = 0; k < names.Count; k++) b.I32(transparent ? k : k + 1); }));
            Own(1077, Bytes(b =>
            {
                b.I32(1);
                if (transparent) { b.U16(0); b.U16(65535); b.Zero(6); b.U16(100); b.U8(1); }
                foreach (var c in document.Channels)
                {
                    b.U16(c.ColorSpace);
                    for (int k = 0; k < 4; k++) b.U16(k < c.Color.Count ? c.Color[k] : 0);
                    b.U16(c.Opacity);
                    b.U8((int)c.Kind);
                }
            }));
        }
        if (document.ColorMode == PsdColorMode.Indexed)
        {
            Own(1046, Bytes(b => b.U16(document.Palette.Length / 3)));
            if (document.TransparentIndex is { } index) Own(1047, Bytes(b => b.U16(index)));
        }
        Own(1039, document.IccProfile);
        Own(1058, document.Exif);
        Own(1060, document.Xmp);
        foreach (var r in document.Resources) Write(r.Id, r.Name, r.Data);
        return w.ToArray();
    }

    /// <summary>A growing big-endian byte writer (file metadata).</summary>
    private sealed class BigEndian(bool large)
    {
        private readonly List<byte> _b = new();
        /// <summary>For a PSB, in which some lengths have 8 bytes.</summary>
        public bool Large => large;
        public int Length => _b.Count;
        public byte[] ToArray() => _b.ToArray();
        public void U8(int v) => _b.Add((byte)v);
        public void U16(int v) { _b.Add((byte)(v >> 8)); _b.Add((byte)v); }
        public void I32(int v) { U16(v >> 16); U16(v); }
        public void I64(long v) { I32((int)(v >> 32)); I32((int)v); }
        public void Zero(int n) { for (int i = 0; i < n; i++) _b.Add(0); }
        public void Text(string s) { foreach (char c in s) _b.Add((byte)c); }
        public void Bytes(byte[] bytes) => _b.AddRange(bytes);
        public void Pad(int to) { while (_b.Count % to != 0) _b.Add(0); }

        /// <summary>A length that has 4 bytes in a PSD and 8 in a PSB.</summary>
        public void Size(long v)
        {
            if (large) I64(v);
            else I32(Checked(v, "The layers"));
        }

        /// <summary>A name as one length byte and at most 255 ASCII characters; others become question marks.</summary>
        public void Pascal(string s)
        {
            int n = Math.Min(255, s.Length);
            U8(n);
            for (int i = 0; i < n; i++) U8(s[i] is >= ' ' and <= '~' ? s[i] : '?');
        }

        /// <summary>Signature, key and length of a block; the wide ones of a PSB with the signature that Photoshop gives them.</summary>
        public void BlockHead(string key, long length)
        {
            bool wide = large && PsdFile.Wide.Contains(key);
            Text(wide && key is not ("Lr16" or "LMsk") ? "8B64" : "8BIM");
            Text(key);
            if (wide) I64(length);
            else I32(Checked(length, $"Block {key}"));
        }

        /// <summary>A block. A layer's is made even, and its length says so; one of the document has its true length and is padded to 4 behind it.</summary>
        public void Block(string key, byte[] data, int padding)
        {
            int pad = -data.Length & (padding - 1);
            BlockHead(key, padding == 2 ? data.Length + pad : data.Length);
            Bytes(data);
            Zero(pad);
        }
    }
}

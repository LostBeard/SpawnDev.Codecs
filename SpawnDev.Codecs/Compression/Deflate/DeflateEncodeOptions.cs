// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Every setting of zlib's compressor (deflateInit2, deflateSetDictionary, deflateTune, deflateSetHeader), for DeflateEncoderGpu.

using System.Text;

namespace SpawnDev.Codecs.Compression;

/// <summary>What is written around the DEFLATE data.</summary>
public enum DeflateContainer
{
    /// <summary>zlib (RFC 1950): two bytes before, an Adler-32 behind.</summary>
    Zlib,
    /// <summary>Nothing (RFC 1951), as in ZIP files.</summary>
    Raw,
    /// <summary>gzip (RFC 1952): a header, a CRC-32 and the length.</summary>
    GZip,
}

/// <summary>zlib's strategies.</summary>
public enum DeflateStrategy
{
    /// <summary>For any data (Z_DEFAULT_STRATEGY).</summary>
    Default,
    /// <summary>For data of small, somewhat random values, such as filtered pictures: matches of 3 to 5 bytes are not used from level 4 on (Z_FILTERED).</summary>
    Filtered,
    /// <summary>Huffman codes only, no matches (Z_HUFFMAN_ONLY).</summary>
    HuffmanOnly,
    /// <summary>Only runs of one byte are matches (Z_RLE).</summary>
    Rle,
    /// <summary>The format's fixed codes, no codes of the data's own (Z_FIXED).</summary>
    Fixed,
}

/// <summary>zlib's deflateTune: the four limits of the search that a level stands for.</summary>
/// <param name="Good">From a match of this length on, the search for a better one behind it takes a quarter of the steps.</param>
/// <param name="Lazy">Levels 4 to 9: from a match of this length on, no better one is looked for. Levels 1 to 3: the inside of longer matches is not remembered.</param>
/// <param name="Nice">A match of this length ends the search.</param>
/// <param name="Chain">Most earlier places a search looks at (0 = all of them).</param>
public readonly record struct DeflateSearchLimits(int Good, int Lazy, int Nice, int Chain);

/// <summary>The fields of a gzip header.</summary>
public sealed record GZipHeader
{
    /// <summary>The data is probably text.</summary>
    public bool Text { get; init; }
    /// <summary>When the file was changed last, in seconds since 1970 (0 = not known).</summary>
    public uint Time { get; init; }
    /// <summary>The system it was written on: 0 FAT, 3 Unix, 7 Macintosh, 10 or 11 NTFS, 255 not known.</summary>
    public byte OperatingSystem { get; init; } = 255;
    /// <summary>Extra fields (at most 65535 bytes, each with its own id and length); null = none.</summary>
    public byte[]? Extra { get; init; }
    /// <summary>The file's name (Latin-1); null = none.</summary>
    public string? Name { get; init; }
    /// <summary>A comment (Latin-1); null = none.</summary>
    public string? Comment { get; init; }
    /// <summary>A checksum of the header itself.</summary>
    public bool HeaderChecksum { get; init; }
}

/// <summary>Settings of <see cref="DeflateEncoderGpu"/>. The files are those zlib 1.3.1 writes with the same settings.</summary>
public sealed record DeflateEncodeOptions
{
    /// <summary>0 = stored, 1 = fastest for a CPU ... 9 = smallest; zlib's default is 6. Levels 4 to 9 suit a GPU better than 1 to 3 (see the documentation).</summary>
    public int Level { get; init; } = 6;
    /// <summary>What kind of data it is.</summary>
    public DeflateStrategy Strategy { get; init; } = DeflateStrategy.Default;
    /// <summary>8 to 15: matches reach back up to 2 to this power bytes. As in zlib, 8 means 9, and only with <see cref="DeflateContainer.Zlib"/>.</summary>
    public int WindowBits { get; init; } = 15;
    /// <summary>1 to 9: the size of the hash table and of the blocks (zlib's memLevel).</summary>
    public int MemoryLevel { get; init; } = 8;
    /// <summary>zlib, gzip or nothing around the data.</summary>
    public DeflateContainer Container { get; init; } = DeflateContainer.Zlib;
    /// <summary>Data the reader has as well: matches may reach into its end. Not with gzip. Null = none.</summary>
    public byte[]? Dictionary { get; init; }
    /// <summary>Other limits than the level's own; null = the level's.</summary>
    public DeflateSearchLimits? SearchLimits { get; init; }
    /// <summary>The header of a gzip file; null = no name, no time, system not known.</summary>
    public GZipHeader? Header { get; init; }

    /// <summary>zlib's window: 8 bits are 9.</summary>
    internal int EffectiveWindowBits => Math.Max(WindowBits, 9);

    /// <summary>Symbols of a full block.</summary>
    internal int SymbolsPerBlock => (1 << (MemoryLevel + 6)) - 1;

    /// <summary>The limits a level stands for (zlib's configuration_table).</summary>
    internal static DeflateSearchLimits LimitsOf(int level) => level switch
    {
        1 => new(4, 4, 8, 4),
        2 => new(4, 5, 16, 8),
        3 => new(4, 6, 32, 32),
        4 => new(4, 4, 16, 16),
        5 => new(8, 16, 32, 32),
        6 => new(8, 16, 128, 128),
        7 => new(8, 32, 128, 256),
        8 => new(32, 128, 258, 1024),
        9 => new(32, 258, 258, 4096),
        _ => default,
    };

    internal void Validate()
    {
        if (Level is < 0 or > 9) throw new ArgumentOutOfRangeException(nameof(Level), "Level must be 0..9.");
        if (!Enum.IsDefined(Strategy)) throw new ArgumentOutOfRangeException(nameof(Strategy));
        if (!Enum.IsDefined(Container)) throw new ArgumentOutOfRangeException(nameof(Container));
        if (WindowBits is < 8 or > 15) throw new ArgumentOutOfRangeException(nameof(WindowBits), "WindowBits must be 8..15.");
        if (WindowBits == 8 && Container != DeflateContainer.Zlib) throw new ArgumentOutOfRangeException(nameof(WindowBits), "zlib has 8 bits only with its own container.");
        if (MemoryLevel is < 1 or > 9) throw new ArgumentOutOfRangeException(nameof(MemoryLevel), "MemoryLevel must be 1..9.");
        if (SearchLimits is { } t && (t.Good < 0 || t.Lazy < 0 || t.Nice < 0 || t.Chain < 0)) throw new ArgumentOutOfRangeException(nameof(SearchLimits));
        if (Dictionary is { Length: > 0 } && Container == DeflateContainer.GZip) throw new ArgumentException("gzip files have no preset dictionary.", nameof(Dictionary));
        if (Header is { } h)
        {
            if (Container != DeflateContainer.GZip) throw new ArgumentException("Only gzip files have a header.", nameof(Header));
            if (h.Extra is { Length: > 65535 }) throw new ArgumentOutOfRangeException(nameof(Header), "The extra fields may have 65535 bytes.");
            CheckText(h.Name);
            CheckText(h.Comment);
        }
    }

    private static void CheckText(string? s)
    {
        if (s == null) return;
        foreach (char c in s)
            if (c == 0 || c > 255) throw new ArgumentException("Names and comments of gzip files are Latin-1 text without zero characters.", nameof(Header));
    }

    /// <summary>The bytes before the data (small; checksums of the dictionary and the header included).</summary>
    internal byte[] BuildHeader()
    {
        var b = new List<byte>();
        bool fast = Strategy >= DeflateStrategy.HuffmanOnly || Level < 2;
        if (Container == DeflateContainer.Zlib)
        {
            int flags = fast ? 0 : Level < 6 ? 1 : Level == 6 ? 2 : 3;
            int header = (8 + ((EffectiveWindowBits - 8) << 4)) << 8 | flags << 6;
            bool dictionary = Dictionary is { Length: > 0 };
            if (dictionary) header |= 0x20;
            header += 31 - header % 31;
            b.Add((byte)(header >> 8));
            b.Add((byte)header);
            if (dictionary)
            {
                uint id = Adler32(Dictionary);
                b.Add((byte)(id >> 24));
                b.Add((byte)(id >> 16));
                b.Add((byte)(id >> 8));
                b.Add((byte)id);
            }
        }
        else if (Container == DeflateContainer.GZip)
        {
            var h = Header ?? new GZipHeader();
            b.AddRange(new byte[] { 31, 139, 8 });
            b.Add((byte)((h.Text ? 1 : 0) | (h.HeaderChecksum ? 2 : 0) | (h.Extra != null ? 4 : 0) | (h.Name != null ? 8 : 0) | (h.Comment != null ? 16 : 0)));
            for (int i = 0; i < 4; i++) b.Add((byte)(h.Time >> (8 * i)));
            b.Add((byte)(Level == 9 ? 2 : fast ? 4 : 0));
            b.Add(h.OperatingSystem);
            if (h.Extra != null)
            {
                b.Add((byte)h.Extra.Length);
                b.Add((byte)(h.Extra.Length >> 8));
                b.AddRange(h.Extra);
            }
            foreach (var text in new[] { h.Name, h.Comment })
            {
                if (text == null) continue;
                b.AddRange(Encoding.Latin1.GetBytes(text));
                b.Add(0);
            }
            if (h.HeaderChecksum)
            {
                uint crc = Images.Png.PngChunkWriter.Crc32(b.ToArray());
                b.Add((byte)crc);
                b.Add((byte)(crc >> 8));
            }
        }
        return b.ToArray();
    }

    /// <summary>Bytes behind the data.</summary>
    internal int TrailerBytes => Container switch { DeflateContainer.Zlib => 4, DeflateContainer.GZip => 8, _ => 0 };

    /// <summary>Adler-32 of a dictionary (small, and on the host already).</summary>
    internal static uint Adler32(ReadOnlySpan<byte> data)
    {
        uint a = 1, b = 0;
        foreach (byte x in data)
        {
            a = (a + x) % 65521;
            b = (b + a) % 65521;
        }
        return b << 16 | a;
    }
}

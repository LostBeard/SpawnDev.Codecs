// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Compression.Lz4;

/// <summary>The largest block of an LZ4 frame (the numbers are the frame format's).</summary>
public enum Lz4BlockSize
{
    /// <summary>64 KB: the most blocks side by side, so the fastest on an accelerator.</summary>
    Max64KB = 4,
    /// <summary>256 KB.</summary>
    Max256KB = 5,
    /// <summary>1 MB.</summary>
    Max1MB = 6,
    /// <summary>4 MB.</summary>
    Max4MB = 7,
}

/// <summary>Options of <see cref="Lz4FrameCompressorGpu"/>'s frames: everything liblz4 1.10 lets a frame's writer choose.</summary>
public sealed record Lz4FrameOptions
{
    /// <summary>
    /// liblz4's compression level. 0 and 1: the fast compressor, with <see cref="Acceleration"/>. 2: a little denser. 3 to 9: a search that takes ever more steps.
    /// 10 to 12: the smallest files, which look for the cheapest way through the data. All are read equally fast.
    /// </summary>
    public int Level { get; init; }
    /// <summary>liblz4 acceleration at levels 0 and 1 (1 = compression level 0; level -n = acceleration n + 1). 1..65537.</summary>
    public int Acceleration { get; init; } = 1;
    /// <summary>The largest block. As in liblz4, input that fits into a smaller one gets the smaller one.</summary>
    public Lz4BlockSize MaxBlockSize { get; init; } = Lz4BlockSize.Max64KB;
    /// <summary>
    /// Blocks may refer to the 64 KB before them (liblz4's own default). Smaller files, above all with small blocks, but a decoder has to read them one after the other.
    /// </summary>
    public bool LinkedBlocks { get; init; }
    /// <summary>Levels 10 to 12: choices that decode faster, for slightly larger files (liblz4's favorDecSpeed).</summary>
    public bool FavorDecompressionSpeed { get; init; }
    /// <summary>Write the uncompressed size into the frame header (liblz4 / python-lz4 default: true; never for empty input).</summary>
    public bool StoreContentSize { get; init; } = true;
    /// <summary>XXH32 of each stored block after it.</summary>
    public bool BlockChecksum { get; init; }
    /// <summary>XXH32 of the whole input after the end mark (a serial pass over the input).</summary>
    public bool ContentChecksum { get; init; }
    /// <summary>
    /// Data that the blocks may refer to, as if they came before each of them (of linked blocks: before the first one). It makes small inputs that have much in common with it much
    /// smaller; a decoder needs the same. The last 64 KB count. As liblz4 with an LZ4F_CDict.
    /// </summary>
    public ReadOnlyMemory<byte> Dictionary { get; init; }
    /// <summary>A number for the dictionary that goes into the frame header, so that a decoder knows which one it needs. 0: none.</summary>
    public uint DictionaryId { get; init; }

    /// <summary>Throws for a setting that is out of range.</summary>
    internal void Validate()
    {
        if (Level < 0 || Level > 12) throw new ArgumentOutOfRangeException(nameof(Level), Level, "Level must be 0..12.");
        if (Acceleration < 1 || Acceleration > 65537) throw new ArgumentOutOfRangeException(nameof(Acceleration), Acceleration, "Acceleration must be 1..65537.");
        if (!Enum.IsDefined(MaxBlockSize)) throw new ArgumentOutOfRangeException(nameof(MaxBlockSize), MaxBlockSize, "Not a block size of the LZ4 frame format.");
    }

    /// <summary>1 &lt;&lt; this many bytes: the size of the "block" of input without a frame.</summary>
    internal const int PlainShift = 30;

    /// <summary>The block size's number for <paramref name="length"/> bytes: the smallest that holds them all, or the largest allowed one.</summary>
    internal int BlockSizeId(int length)
    {
        int id = (int)Lz4BlockSize.Max64KB;
        while (id < (int)MaxBlockSize && length > 1 << (8 + 2 * id)) id++;
        return id;
    }
}

/// <summary>Options of <see cref="Lz4FrameCompressorGpu"/>'s blocks without a frame.</summary>
public sealed record Lz4BlockOptions
{
    /// <inheritdoc cref="Lz4FrameOptions.Level"/>
    public int Level { get; init; }
    /// <inheritdoc cref="Lz4FrameOptions.Acceleration"/>
    public int Acceleration { get; init; } = 1;
    /// <inheritdoc cref="Lz4FrameOptions.FavorDecompressionSpeed"/>
    public bool FavorDecompressionSpeed { get; init; }
    /// <summary>
    /// Data that the block may refer to, as if they came before it; a decoder needs the same. The last 64 KB count. As liblz4 after LZ4_loadDictSlow (levels 0 and 1) or LZ4_loadDictHC.
    /// </summary>
    public ReadOnlyMemory<byte> Dictionary { get; init; }

    /// <summary>The same settings as those of a frame, checked.</summary>
    internal Lz4FrameOptions Checked()
    {
        var o = new Lz4FrameOptions { Level = Level, Acceleration = Acceleration, FavorDecompressionSpeed = FavorDecompressionSpeed, Dictionary = Dictionary };
        o.Validate();
        return o;
    }
}

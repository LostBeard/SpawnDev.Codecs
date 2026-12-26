// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Compression.Lz4;

/// <summary>Options of <see cref="Lz4FrameDecompressorGpu"/>.</summary>
public sealed record Lz4DecodeOptions
{
    /// <summary>The dictionary that the data were compressed with; its last 64 KB count. All frames of the input get the same one.</summary>
    public ReadOnlyMemory<byte> Dictionary { get; init; }
    /// <summary>The dictionary's number: a frame that names another one is refused. Null: frames may name any.</summary>
    public uint? DictionaryId { get; init; }
}

/// <summary>What the header of an LZ4 frame says (<see cref="Lz4FrameDecompressorGpu.ReadFrameInfo"/>).</summary>
public sealed record Lz4FrameInfo
{
    /// <summary>The largest block. Not for <see cref="Legacy"/> frames, whose blocks hold up to 8 MB.</summary>
    public Lz4BlockSize MaxBlockSize { get; init; } = Lz4BlockSize.Max64KB;
    /// <summary>Blocks may refer to those before them.</summary>
    public bool LinkedBlocks { get; init; }
    /// <summary>Each block has a checksum.</summary>
    public bool BlockChecksum { get; init; }
    /// <summary>The content has a checksum.</summary>
    public bool ContentChecksum { get; init; }
    /// <summary>The size of the content, if the frame says it.</summary>
    public ulong? ContentSize { get; init; }
    /// <summary>The number of the dictionary that is needed, if the frame names one.</summary>
    public uint? DictionaryId { get; init; }
    /// <summary>The old format of the first LZ4 programs, which has no header.</summary>
    public bool Legacy { get; init; }
    /// <summary>Where the frame begins (behind skippable frames), and where its first block does.</summary>
    public int Offset { get; init; }
    /// <inheritdoc cref="Offset"/>
    public int FirstBlockOffset { get; init; }
}

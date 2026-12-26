// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Compression;

/// <summary>Slots of the ints that DeflateEncoderGpu's kernels share: the settings, written by the host, and the state of the stream.</summary>
internal static class DeflateMeta
{
    /// <summary>Settings: where the input starts (behind the dictionary) and ends.</summary>
    public const int Start = 0, End = 1;
    /// <summary>Settings: the window in bytes, the bits of the hash.</summary>
    public const int WindowSize = 2, HashBits = 3;
    /// <summary>Settings: steps of a search and of a short one (0 = no limit), the length that ends a search, the length that makes the next search a short one.</summary>
    public const int Chain = 4, ShortChain = 5, Nice = 6, Good = 7;
    /// <summary>Settings: the length from which on no better match is looked for (0: never, every match is taken as it is found).</summary>
    public const int Lazy = 8;
    /// <summary>Settings: 1 = matches of up to 5 bytes are dropped; 1 = matches of 3 bytes from far away are dropped (levels 4 to 9); 1 = no matches at all.</summary>
    public const int Filtered = 9, DropFar = 10, NoMatches = 11;
    /// <summary>Settings: symbols of a full block; 1 = the format's codes only.</summary>
    public const int SymbolsPerBlock = 12, FixedCodes = 13;
    /// <summary>Settings: zlib reads on when fewer bytes than this are ahead; 1 = it writes a block one position behind the start of the block's last symbol, 0 = at its end or start.</summary>
    public const int FillBelow = 14, Late = 15;
    /// <summary>Settings, levels 1 to 3: the inside of a match is remembered up to this length.</summary>
    public const int InsertLimit = 16;
    /// <summary>Settings: the container (<see cref="DeflateContainer"/>).</summary>
    public const int Container = 17;

    /// <summary>
    /// State: where the next symbol starts, and which of the two matches there is pending (1 = the short search's); at levels 1 to 3 whether the inside of the match before it is remembered.
    /// </summary>
    public const int Position = 20, Kind = 21;
    /// <summary>State: symbols of the wave and its last one.</summary>
    public const int Symbols = 22, LastSymbol = 23;
    /// <summary>State: bytes written, and the bits behind them that do not fill a byte yet.</summary>
    public const int OutPosition = 24, PendingBits = 25, Pending = 26;
    /// <summary>State: bits of the batch of blocks, the pending ones included.</summary>
    public const int EndBit = 27;
    /// <summary>State: the checksum of the input.</summary>
    public const int Checksum = 28;
    /// <summary>State: bytes of the whole file, once it is finished.</summary>
    public const int Total = 29;
    /// <summary>State: where one thread goes on that parses alone, and which match is pending there.</summary>
    public const int SerialPosition = 30, SerialKind = 31;

    public const int Size = 32;
}

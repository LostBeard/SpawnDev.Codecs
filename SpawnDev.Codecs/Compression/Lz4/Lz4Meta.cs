// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Compression.Lz4;

/// <summary>
/// Places in the ints that all kernels of a call of <see cref="Lz4FrameCompressorGpu"/> share: the frame's settings and its running position, and for
/// <see cref="Lz4BlockEncoder"/> what a level means.
/// </summary>
internal static class Lz4Meta
{
    /// <summary>Input bytes; blocks; <see cref="FlagContentSize"/> and the others; acceleration.</summary>
    public const int Length = 0, Blocks = 1, Flags = 2, Acceleration = 3;
    /// <summary>Where the next block goes; blocks that did not finish (a bug guard); bytes of the header; bytes of the frame.</summary>
    public const int Position = 4, Unfinished = 5, Header = 6, Total = 7;
    /// <summary>State of the content checksum (<see cref="Xxh32Gpu.StateInts"/>).</summary>
    public const int Checksum = 8;
    /// <summary>The block size's number in the header.</summary>
    public const int BlockId = 13;
    /// <summary>Positions before this one are in no chain (a dictionary that is shorter than 64 KB); 1 = one block without a frame, which goes on from wave to wave.</summary>
    public const int First = 14, Plain = 15;

    /// <summary>A block has 1 &lt;&lt; this many bytes; a segment (what one thread takes on) as well.</summary>
    public const int BlockShift = 16, SegmentShift = 17;
    /// <summary>1: blocks refer to those before them.</summary>
    public const int Linked = 18;
    /// <summary>Levels from 3 on: candidates a search looks at; from 10 on: the length that is taken without looking further.</summary>
    public const int Attempts = 19, Sufficient = 20;
    /// <summary>1: the cheapest way through the data (levels 10 to 12); 1: no search left out (level 12); 1: runs of one byte are recognized (levels 9 to 12).</summary>
    public const int Optimal = 21, Full = 22, Pattern = 23;
    /// <summary>Places for sequences that a segment has.</summary>
    public const int SlotsPerSegment = 24;
    /// <summary>Entries of a segment's table (levels 0 to 2); 1 = level 2; 1 = the fast levels' rule for when a block does not shrink.</summary>
    public const int TableSize = 25, Middle = 26, FastRule = 27;

    /// <summary>
    /// Bytes of the dictionary (0: none); 1 = it is used as in a frame, where LZ4 looks into a dictionary of its own for blocks of up to <see cref="SmallBlock"/> bytes; where the last
    /// positions of the dictionary's hashes are behind the wave's links; its number for the header.
    /// </summary>
    public const int Dictionary = 28, Context = 29, DictionaryHeads = 31, DictionaryId = 32;
    /// <summary>A block without a frame: the input up to here is written already (0 in a frame). And the literals of this wave end here.</summary>
    public const int Written = 30, Until = 33;
    /// <summary>A block without a frame: where the table of the repeats behind the wave is, behind the links and the dictionary's last positions (an int for each distance).</summary>
    public const int Far = 34;

    public const int Size = 36;

    public const int FlagContentSize = 1, FlagBlockChecksum = 2, FlagContentChecksum = 4, FlagLinked = 8, FlagDictionaryId = 16;

    /// <summary>
    /// Signals: the last round in which a segment was not finished; the last pass that changed where LZ4 gives a block up; the wave's first stored block; its sequences;
    /// the new <see cref="Written"/>.
    /// </summary>
    public const int Active = 0, Changed = 1, FirstStored = 2, Sequences = 3, WrittenTo = 4, SignalInts = 5;

    /// <summary>Bytes of a block for which LZ4 leaves the dictionary where it is, instead of taking it into the block's own tables.</summary>
    public const int SmallBlock = 4096;

    /// <summary>The farthest match, and LZ4's limits at the end of a block.</summary>
    public const int MaxDistance = 65535, LastLiterals = 5, MatchFindLimit = 12, MinMatch = 4;
}

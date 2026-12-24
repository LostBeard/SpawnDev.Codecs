// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What the kernels of the GDeflate compressor have in common: the settings of a call, the state of a tile, and the small functions of the format.

using ILGPU;

namespace SpawnDev.Codecs.Compression.GDeflate;

internal static class GDeflateMeta
{
    /// <summary>Bytes of a tile. Nothing refers to another tile.</summary>
    public const int TileBits = 16, Tile = 1 << TileBits;

    // ------------------------------------------------------------------ the settings of a call (ints)

    public const int Length = 0, Tiles = 1, Depth = 2, Nice = 3, Lazy = 4, Passes = 5, Pool = 6, Hash3Bits = 7, Plain = 8, OutPosition = 9, Failed = 10;
    public const int JobInts = 12;
    /// <summary>Values of <see cref="Plain"/> when no matches are looked for and a tile is one block: stored, or codes for its bytes.</summary>
    public const int PlainStored = 1, PlainCodes = 2;

    // ------------------------------------------------------------------ signals: only atomic operations
    /// <summary>
    /// The last round that left something to do; the most hashes of a tile; the matches that a tile needs room for, if there was too little; the most blocks of a tile; then each
    /// tile's matches so far.
    /// </summary>
    public const int Unfinished = 0, MostBuckets = 1, Needed = 2, MostBlocks = 3, Used = 4;

    // ------------------------------------------------------------------ the state of a tile (ints)

    public const int Phase = 0, Position = 1, Tokens = 2, Blocks = 3, OutLength = 4, Block = 5, Pass = 6, NextObservation = 7, Entries = 8, NewCount = 9, OldCount = 10;
    /// <summary>What a block has been made of lately, and before: eight kinds of literals, short matches, long matches.</summary>
    public const int New = 12, Old = New + Kinds, Kinds = 10;
    /// <summary>Where each block begins: byte and token; and behind the last one the end of both.</summary>
    public const int Starts = 32, MaxBlocks = 14;
    /// <summary>Prices in 1/8 bit: of the literals, of the 29 length symbols and the 32 distance symbols with their extra bits.</summary>
    public const int LiteralPrice = 64, LengthPrice = LiteralPrice + 256, DistancePrice = LengthPrice + 29;

    /// <summary>The path through a tile is found by a thread for each segment.</summary>
    public const int SegmentBits = 9, Segment = 1 << SegmentBits, Segments = Tile / Segment;
    /// <summary>
    /// Of each segment: has it to run; the last position behind it that it read; the price of its first position, now and as the other segments know it; its lowest price
    /// and where that is, now and as the others know it; the path's first position in it; and the path's symbols in it, later their first token.
    /// </summary>
    public const int Dirty = 384, High = Dirty + Segments, Base = High + Segments, OldBase = Base + Segments, Low = OldBase + Segments, LowAt = Low + Segments,
        OldLow = LowAt + Segments, OldLowAt = OldLow + Segments, Entry = OldLowAt + Segments, Count = Entry + Segments;
    public const int StateInts = Count + Segments;

    public const int Walking = 0, OnPath = 1, Done = 2;

    // ------------------------------------------------------------------ the codes of a block (ints)

    public const int LiteralSymbols = 288, DistanceSymbols = 32, PreSymbols = 19;
    /// <summary>Kind (0 stored, 1 fixed codes, 2 own codes), numbers of lengths in the header, and the codes: bits | length &lt;&lt; 16. Items: symbol | extra bits &lt;&lt; 5.</summary>
    public const int Kind = 0, LiteralLengths = 1, DistanceLengths = 2, PreLengths = 3, Items = 4, LiteralCode = 5, DistanceCode = LiteralCode + LiteralSymbols,
        PreCode = DistanceCode + DistanceSymbols, Item = PreCode + PreSymbols;
    public const int CodeInts = Item + LiteralSymbols + DistanceSymbols;

    /// <summary>Bytes of a tile of the input.</summary>
    public static int TileLength(ArrayView<int> job, int tile)
    {
        int n = job[Length] - (tile << TileBits);
        if (n > Tile) n = Tile;
        return n;
    }

    /// <summary>Slot (0..28) of a match's length. The last one has 16 extra bits and counts from 3; the reference takes it from 258 on.</summary>
    public static int LengthSlot(int length) => length >= 258 ? 28 : DeflateGpu.LengthSymbol(length) - 257;

    /// <summary>Extra bits of a length slot.</summary>
    public static int LengthExtra(int slot) => slot < 8 ? 0 : slot < 28 ? (slot >> 2) - 1 : 16;

    /// <summary>Extra bits of a distance slot.</summary>
    public static int DistanceExtra(int slot) => slot < 4 ? 0 : (slot >> 1) - 1;

    /// <summary>What the bytes at two places have in common, if the first <paramref name="known"/> are the same and <paramref name="most"/> are enough.</summary>
    public static int Common(ArrayView<byte> data, int a, int b, int known, int most)
    {
        int length = known;
        bool same = length < most;
        while (same)
        {
            same = data[a + length] == data[b + length];
            if (same)
            {
                length++;
                same = length < most;
            }
        }
        return length;
    }

    public static uint Read24(ArrayView<byte> d, int at) => d[at] | ((uint)d[at + 1] << 8) | ((uint)d[at + 2] << 16);

    public static uint Read32(ArrayView<byte> d, int at) => Read24(d, at) | ((uint)d[at + 3] << 24);

    /// <summary>A thread for each int.</summary>
    public static void FillKernel(Index1D i, ArrayView<int> values, int value) => values[i.X] = value;
}

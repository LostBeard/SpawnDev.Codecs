// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder, a quantizer and loop filter levels for each superblock of 64x64 (AV1 spec 5.11.35 .. 5.11.38: delta_q, delta_lf), and the steps of a block's own quantizer.
//
// Every quantizer index has its steps, and the worth of a bit at it, in a table behind the tables, wherever these are bound (Av1QuantizerSteps.StepsAt). A block's index is in its mode
// info (Av1Mi.QIndex): its superblock's, and what its segment (Av1Segments.cs) adds. A kernel that chooses for a block takes that index's steps (OfBlock) and goes on as it does in a
// frame with one quantizer.
//
// A superblock says by how much its values differ from those of the one before it in the tile, with its first block; one that is a single skipped block of 64x64 says nothing and keeps
// them. SettleKernel follows that, before the loop filter runs and the symbols are written: behind what the superblocks want, _constants has what decoders hold.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>
/// A quantizer and loop filter levels for each superblock of 64x64 pixels of an AV1 picture. Unlike the eight kinds of <see cref="Av1Segments"/> each superblock has values of its own;
/// both can be used together.
/// </summary>
public sealed class Av1SuperblockOptions
{
    /// <summary>
    /// What is added to the frame's quantizer index in each superblock (<c>((width + 63) / 64) * ((height + 63) / 64)</c>, in raster order), on the encoder's accelerator: rounded to a
    /// multiple of <see cref="QuantizerStep"/>, the sum kept in 1 .. 255. It must live while frames are encoded and may change between them. Null: nothing.
    /// For a video file (<see cref="VideoFileEncodeOptions.Av1Superblocks"/>): one picture's for every frame, or those of each frame, one after the other.
    /// </summary>
    public ArrayView1D<int, Stride1D.Dense>? Quantizer { get; init; }

    /// <summary>
    /// What is added to the frame's loop filter levels in each superblock, as <see cref="Quantizer"/> (a multiple of <see cref="FilterStep"/>, -63 .. 63); with
    /// <see cref="FilterLevelsApart"/> four for each: luma's vertical edges, its horizontal ones, U, V. Null: nothing, or what <see cref="FilterFollowsQuantizer"/> says.
    /// </summary>
    public ArrayView1D<int, Stride1D.Dense>? FilterLevel { get; init; }

    /// <summary><see cref="FilterLevel"/> has four values for each superblock.</summary>
    public bool FilterLevelsApart { get; init; }

    /// <summary>Without <see cref="FilterLevel"/>: a superblock's filter level changes by a quarter of what its quantizer index does.</summary>
    public bool FilterFollowsQuantizer { get; init; }

    /// <summary>The quantizers of a frame's superblocks are multiples of this apart: 1, 2, 4 or 8. A larger one takes fewer bits to say.</summary>
    public int QuantizerStep { get; init; } = 4;

    /// <summary>The same for the loop filter's levels.</summary>
    public int FilterStep { get; init; } = 2;

    /// <summary>The superblocks of a picture.</summary>
    public static int Count(int width, int height) => checked((width + 63) / 64 * ((height + 63) / 64));

    internal void Check()
    {
        if (QuantizerStep is not (1 or 2 or 4 or 8)) throw new ArgumentOutOfRangeException(nameof(QuantizerStep), "The step of the superblocks' quantizers is 1, 2, 4 or 8.");
        if (FilterStep is not (1 or 2 or 4 or 8)) throw new ArgumentOutOfRangeException(nameof(FilterStep), "The step of the superblocks' filter levels is 1, 2, 4 or 8.");
        if (FilterLevelsApart & FilterLevel == null) throw new ArgumentException("Av1SuperblockOptions.FilterLevelsApart says what FilterLevel has; there is none.");
        if (FilterFollowsQuantizer & FilterLevel != null) throw new ArgumentException("The superblocks' filter levels follow their quantizers (FilterFollowsQuantizer), or are given (FilterLevel).");
    }

    /// <summary>Checks that the views have the values of a picture of <paramref name="count"/> superblocks from superblock <paramref name="start"/> on.</summary>
    internal void CheckLength(int count, int start)
    {
        if (start < 0 || Quantizer is { } q && q.Length - start < count || FilterLevel is { } f && f.Length / (FilterLevelsApart ? 4 : 1) - start < count)
            throw new ArgumentException($"Av1SuperblockOptions has fewer values than the picture's {count} superblocks.");
    }

    /// <summary>What a frame's header says of them.</summary>
    internal Av1FrameSuperblocks InHeader => new(QuantizerStep, FilterLevel != null | FilterFollowsQuantizer ? FilterStep : 0, FilterLevelsApart);
}

/// <summary>
/// A frame's superblocks as its header has them: the step of their quantizers (0: they have none), that of their filter levels (0: none), and whether these are four each.
/// </summary>
internal readonly record struct Av1FrameSuperblocks(int QuantizerStep, int FilterStep, bool FilterLevelsApart);

/// <summary>What <see cref="Av1SuperblockKernels.PlaceKernel"/> is launched with.</summary>
public struct Av1SuperblockArgs
{
    /// <summary>Where a frame's values start in the quantizers (-1: there are none) and in the filter levels.</summary>
    public int QuantizersFrom, LevelsFrom;
    /// <summary>The filter levels of a superblock: 0 none, 1, 4, or -1: they follow the quantizer.</summary>
    public int Levels;
    /// <summary>log2 of the steps, the frame's quantizer index, and where the values go.</summary>
    public int QuantizerStep, FilterStep, BaseQIndex, At;
}

/// <summary>A block's own quantizer: where the steps of every quantizer index are, and how kernels take them.</summary>
internal static class Av1QuantizerSteps
{
    /// <summary>
    /// Where they are behind the tables, and how many ints: for each quantizer index the DC and AC steps of Y, U and V, the worth of a bit of U and of V (as in
    /// <see cref="Av1FrameSeqEncodeParams"/>), and lambda for inter and for intra blocks.
    /// </summary>
    public const int StepsAt = Av1Tables.Total, StepInts = 10, Length = 256 * StepInts;

    /// <summary>
    /// The launch arguments with the quantizer's steps, and the worth of a bit, of a block whose mode info says <paramref name="qIndex"/>. A lambda of 0 stays: it says that there is none.
    /// </summary>
    internal static Av1ResidualArgs OfBlock(Av1ResidualArgs args, ArrayView<int> tab, int qIndex, bool intra)
    {
        if ((args.P.SegmentMapAt | args.P.SuperblocksAt) != 0)
        {
            int at = StepsAt + qIndex * StepInts;
            args.QDc = tab[at]; args.QAc = tab[at + 1];
            args.P.UDc = tab[at + 2]; args.P.UAc = tab[at + 3]; args.P.VDc = tab[at + 4]; args.P.VAc = tab[at + 5];
            args.P.UWorth = tab[at + 6]; args.P.VWorth = tab[at + 7];
            if (args.Lambda != 0) args.Lambda = tab[at + (intra ? 9 : 8)];
        }
        return args;
    }

    /// <summary>The same for blocks of 32x32 and 64x64.</summary>
    internal static Av1LargeTransformArgs OfBlock(Av1LargeTransformArgs args, ArrayView<int> tab, int qIndex)
    {
        if ((args.P.SegmentMapAt | args.P.SuperblocksAt) != 0)
        {
            int at = StepsAt + qIndex * StepInts;
            args.QDc = tab[at]; args.QAc = tab[at + 1];
            args.P.UDc = tab[at + 2]; args.P.UAc = tab[at + 3]; args.P.VDc = tab[at + 4]; args.P.VAc = tab[at + 5];
            args.P.UWorth = tab[at + 6]; args.P.VWorth = tab[at + 7];
            args.Lambda = tab[at + 8];
        }
        return args;
    }

    /// <summary>
    /// The quantizer index of a block of <paramref name="segment"/> (get_qindex): its superblock's, or the frame's, and what the segment adds.
    /// </summary>
    internal static int IndexOf(ArrayView<int> constants, Av1FrameSeqEncodeParams p, int miRow, int miCol, int segment)
    {
        int index = p.BaseQIndex;
        if (p.SuperblocksAt != 0) index = constants[p.SuperblocksAt + Av1SuperblockKernels.At(p, miRow, miCol) * Av1SuperblockKernels.Ints];
        if (p.SegmentMapAt != 0) index += constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegFeatureData + segment * 8];
        return index < 0 ? 0 : index > 255 ? 255 : index;
    }

    /// <summary>Thread = a mode info cell: the segment of its 16x16 position, what that gives its block (<see cref="Av1SegmentKernels.Rule"/>), and the quantizer index of the blocks there.</summary>
    public static void CellsKernel(Index1D i, ArrayView<int> constants, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, segment = 0;
        if (p.SegmentMapAt != 0) segment = constants[p.SegmentMapAt + (row >> 2) * Av1InterEncodeKernels.Cols16(p) + (col >> 2)] & 7;
        mi[i * Av1Mi.Stride + Av1Mi.Segment] = segment;
        if (p.SegmentMapAt != 0 & mi[i * Av1Mi.Stride + Av1Mi.RefFrame] > 0)
        {
            int given = Av1SegmentKernels.GivenReference(constants, segment, out bool still);
            mi[i * Av1Mi.Stride + Av1SegmentKernels.Rule] = still ? Av1SegmentKernels.StandsStill : given >= 0 ? Av1SegmentKernels.Given : 0;
        }
        mi[i * Av1Mi.Stride + Av1Mi.QIndex] = IndexOf(constants, p, row, col, segment);
    }
}

internal static class Av1SuperblockKernels
{
    /// <summary>The ints of a superblock at <see cref="Av1FrameSeqEncodeParams.SuperblocksAt"/>: its quantizer index and its filter levels, as <see cref="Av1Mi.DeltaLf"/> has them.</summary>
    public const int Ints = 2;

    private static int Columns(Av1FrameSeqEncodeParams p) => (p.FrameMiCols + 15) >> 4;

    /// <summary>The superblock of a mode info cell.</summary>
    internal static int At(Av1FrameSeqEncodeParams p, int miRow, int miCol) => (miRow >> 4) * Columns(p) + (miCol >> 4);

    /// <summary>Where the values are that a decoder holds after each superblock, behind what the superblocks want.</summary>
    internal static int HeldAt(Av1FrameSeqEncodeParams p) => p.SuperblocksAt + Columns(p) * ((p.FrameMiRows + 15) >> 4) * Ints;

    /// <summary>Thread = a superblock: its quantizer index and filter levels, as far from the frame's as whole steps go.</summary>
    public static void PlaceKernel(Index1D i, ArrayView<int> quantizers, ArrayView<int> levels, ArrayView<int> constants, Av1SuperblockArgs a)
    {
        int asked = a.QuantizersFrom >= 0 ? quantizers[a.QuantizersFrom + i] : 0;
        int steps = Whole(asked, a.QuantizerStep, 255), most = (255 - a.BaseQIndex) >> a.QuantizerStep, least = -((a.BaseQIndex - 1) >> a.QuantizerStep);
        int difference = (steps < least ? least : steps > most ? most : steps) << a.QuantizerStep, packed = 0;
        for (int k = 0; k < (a.Levels == 4 ? 4 : 1); k++)
        {
            int level = a.Levels > 0 ? levels[a.LevelsFrom + i * a.Levels + k] : a.Levels < 0 ? difference / 4 : 0, whole = Whole(level, a.FilterStep, 63), end = 63 >> a.FilterStep;
            whole = (whole < -end ? -end : whole > end ? end : whole) << a.FilterStep;
            packed |= a.Levels == 4 ? (whole & 255) << (k << 3) : whole;
        }
        constants[a.At + i * Ints] = a.BaseQIndex + difference;
        constants[a.At + i * Ints + 1] = packed;
    }

    /// <summary>The nearest number of steps of 1 &lt;&lt; <paramref name="log2"/>, for values of up to <paramref name="most"/>.</summary>
    private static int Whole(int value, int log2, int most) => ((value < -most ? -most : value > most ? most : value) + ((1 << log2) >> 1)) >> log2;

    /// <summary>
    /// Thread = a tile, once its blocks have their sizes and skip flags: what a decoder holds after each of its superblocks. One that is a single skipped block says nothing.
    /// </summary>
    public static void SettleKernel(Index1D g, ArrayView<int> constants, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        var tile = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        int held = HeldAt(p), index = p.BaseQIndex, levels = 0;
        for (int row = tile.TileMiRowStart; row < tile.TileMiRowEnd; row += 16)
            for (int col = tile.TileMiColStart; col < tile.TileMiColEnd; col += 16)
            {
                int superblock = At(p, row, col) * Ints, cell = (row * p.FrameMiCols + col) * Av1Mi.Stride;
                if (mi[cell + Av1Mi.BSize] - 1 != Av1InterEncodeKernels.Block64x64 | mi[cell + Av1Mi.Skip] == 0)
                {
                    index = constants[p.SuperblocksAt + superblock];
                    levels = constants[p.SuperblocksAt + superblock + 1];
                }
                constants[held + superblock] = index;
                constants[held + superblock + 1] = levels;
            }
    }

    /// <summary>Thread = a mode info cell: the filter levels its superblock holds.</summary>
    public static void LevelsKernel(Index1D i, ArrayView<int> constants, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        mi[i * Av1Mi.Stride + Av1Mi.DeltaLf] = constants[HeldAt(p) + At(p, row, col) * Ints + 1];
    }

    /// <summary>
    /// What value <paramref name="k"/> of the superblock at a cell differs by from the one before it in the tile, in steps: 0 its quantizer index, 1 .. 4 its filter levels.
    /// <paramref name="p"/>: the tile's parameters.
    /// </summary>
    internal static int Difference(ArrayView<int> constants, Av1FrameSeqEncodeParams p, int miRow, int miCol, int k)
    {
        int held = HeldAt(p), own = held + At(p, miRow, miCol) * Ints + (k == 0 ? 0 : 1), before = -1;
        if (miCol > p.TileMiColStart) before = own - Ints;
        else if (miRow > p.TileMiRowStart) before = held + At(p, miRow - 1, p.TileMiColEnd - 1) * Ints + (k == 0 ? 0 : 1);
        int now = constants[own], last = before >= 0 ? constants[before] : k == 0 ? p.BaseQIndex : 0;
        if (k > 0 & constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.DeltaLfMulti] != 0)
        {
            int at = (k - 1) << 3;
            now = (now << (24 - at)) >> 24;
            last = (last << (24 - at)) >> 24;
        }
        return (now - last) / constants[Av1InterEncodeKernels.MetaAt + (k == 0 ? Av1FrameMeta.DeltaQRes : Av1FrameMeta.DeltaLfRes)];
    }
}

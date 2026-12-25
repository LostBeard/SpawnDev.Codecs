// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder, segments (AV1 spec 5.9.14, 7.12.2): up to eight kinds of blocks in a picture, each with a quantizer and loop filter levels of its own. Which 16x16 position is of
// which kind is the caller's map, or follows from how busy the picture is there. VP9's are in Video/Vp9/Vp9Segments.cs; the kernels that fill a map are the same.
//
// The map of a frame is behind the tables in the encoder's constants (Av1FrameSeqEncodeParams.SegmentMapAt), and each block's segment in its mode info. The quantizer's steps and
// the worth of a bit in each segment are behind the tables, wherever these are bound (Av1SegmentKernels.StepsAt), so a kernel that chooses for a block takes its segment's
// (OfSegment) and goes on as it does without segments.
//
// A block that is skipped says nothing of its segment, unless a feature of the frame asks for it before the skip flag (AV1: any but quantizer and filter levels): it has the one a
// decoder predicts from its neighbours. SettleKernel gives it that one, before the loop filter and the next blocks' predictions look at it.

using System.Linq;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp8;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>
/// Up to eight segments of an AV1 picture, each with its own quantizer and loop filter levels: a region of interest (<see cref="Map"/>), or adaptive quantization by how busy the
/// picture is (no map). Each list has a value for each segment; 0, or a list that ends before it: as the frame has it.
/// </summary>
public sealed class Av1Segments
{
    /// <summary>The number of segments there can be.</summary>
    public const int Count = 8;

    /// <summary>
    /// What is added to the frame's quantizer index in each segment (-255 .. 255; the sum is kept in 1 .. 255). A lossless frame (quantizer 0) has no segments.
    /// </summary>
    public int[] Quantizer { get; init; } = Array.Empty<int>();

    /// <summary>
    /// What is added to the frame's loop filter levels in each segment (-63 .. 63; the sum is kept in 0 .. 63). A frame that is not filtered at all is not, whatever stands here. Where
    /// all eight segments are used, a block without coefficients can have the levels of the segment next to it.
    /// </summary>
    public int[] FilterLevel { get; init; } = Array.Empty<int>();

    /// <summary>The same for chroma alone. Null: as <see cref="FilterLevel"/>.</summary>
    public int[]? ChromaFilterLevel { get; init; }

    /// <summary>
    /// The segment (0 .. 7) of each 16x16 position of the picture (<c>((width + 15) / 16) * ((height + 15) / 16)</c>), a byte each in raster order, on the encoder's accelerator;
    /// it must live while frames are encoded and may change between them. No block reaches over two segments, so a map with large areas costs less than a ragged one.
    /// Null: by activity, one octave of it a segment: 0 the flattest .. 7 the busiest, the frame's mean between 3 and 4; a block of 32x32 or 64x64 has that of its mean.
    /// For a video file (<see cref="VideoFileEncodeOptions.Av1Segments"/>): one picture's map for every frame, or a map for each frame, one after the other.
    /// </summary>
    public ArrayView1D<byte, Stride1D.Dense>? Map { get; init; }

    /// <summary>Adaptive quantization: by how many octaves a segment's quantizer step changes for an octave of activity.</summary>
    internal double? StepPerOctave { get; init; }

    /// <summary>
    /// Adaptive quantization: flat parts of the picture, where errors show, get a finer quantizer than the frame's, busy ones a coarser: for each doubling of the activity
    /// the step grows by a factor of 2^<paramref name="strength"/>.
    /// </summary>
    public static Av1Segments AdaptiveQuantization(double strength = 1 / 6.0) => strength is > 0 and <= 1 ? new Av1Segments { StepPerOctave = strength }
        : throw new ArgumentOutOfRangeException(nameof(strength), "The strength of adaptive quantization is above 0, up to 1.");

    /// <summary>
    /// The segments of a frame of <paramref name="baseQIndex"/>, of which <paramref name="positions"/> has how much of the picture each covers. Null: every block of it is as the frame.
    /// </summary>
    internal Av1FrameSegments? Of(int baseQIndex, int bitDepth, bool monochrome, int[] positions)
    {
        var features = new Av1FrameSegments(new int[Count], new int[Count * Decoder.Av1FrameHeader.SegLvlMax]);
        void Set(int segment, int feature, int value)
        {
            features.Mask[segment] |= 1 << feature;
            features.Data[segment * Decoder.Av1FrameHeader.SegLvlMax + feature] = value;
        }
        for (int s = 0; s < Count; s++)
        {
            if (positions[s] == 0) continue;
            int wanted = StepPerOctave is { } strength ? NearestStep(Av1DequantTables.AcQuantQtx(baseQIndex, 0, bitDepth) * Math.Pow(2, strength * (s - 3.5)), bitDepth)
                : baseQIndex + At(Quantizer, s);
            int quantizer = Math.Clamp(wanted, 1, 255) - baseQIndex, luma = At(FilterLevel, s), chroma = monochrome ? 0 : At(ChromaFilterLevel ?? FilterLevel, s);
            if (quantizer != 0) Set(s, Quantizers, quantizer);
            for (int k = 0; k < 4; k++)   // vertical and horizontal edges of luma, U, V
                if ((k < 2 ? luma : chroma) is var level && level != 0) Set(s, Quantizers + 1 + k, level);
        }
        if (features.Mask.All(m => m == 0)) return null;
        // the filter's levels are for every block of a segment, also those without coefficients, which say theirs only where a segment has a feature of the later kind: one that nobody uses can
        int unused = Array.IndexOf(positions, 0);
        if (features.Mask.Any(m => m >> 1 != 0) && unused >= 0) Set(unused, ReferenceFeature, 0);
        // a decoder takes the last segment with a feature for the last there is
        int highest = Array.FindLastIndex(positions, n => n != 0);
        if (features.Last < highest) Set(highest, Quantizers, 0);
        return features;
    }

    private const int Quantizers = 0, ReferenceFeature = 5;   // SEG_LVL_ALT_Q (then the four of the filter), SEG_LVL_REF_FRAME

    private static int At(int[] values, int segment) => segment < values.Length ? values[segment] : 0;

    /// <summary>The quantizer index (1 .. 255) whose AC step is nearest to <paramref name="step"/>.</summary>
    private static int NearestStep(double step, int bitDepth) => Enumerable.Range(1, 255).MinBy(q => Math.Abs(Av1DequantTables.AcQuantQtx(q, 0, bitDepth) - step));

    internal void Check()
    {
        if (Quantizer is null || FilterLevel is null || Quantizer.Length > Count || FilterLevel.Length > Count || ChromaFilterLevel?.Length > Count)
            throw new ArgumentException("AV1 has eight segments: at most eight quantizers and filter levels.");
        if (Quantizer.Any(q => q is > 255 or < -255)) throw new ArgumentOutOfRangeException(nameof(Quantizer), "A segment's quantizer is -255 .. 255 more than the frame's.");
        if (FilterLevel.Concat(ChromaFilterLevel ?? Array.Empty<int>()).Any(l => l is > 63 or < -63))
            throw new ArgumentOutOfRangeException(nameof(FilterLevel), "A segment's loop filter level is -63 .. 63 more than the frame's.");
    }
}

/// <summary>A frame's segments as its header has them: the features of each, a bit each in <paramref name="Mask"/>, and their values, eight a segment.</summary>
internal sealed record Av1FrameSegments(int[] Mask, int[] Data)
{
    /// <summary>The last segment there is (LastActiveSegId).</summary>
    public int Last => Array.FindLastIndex(Mask, m => m != 0);

    /// <summary>Every block says its segment, before its skip flag (SegIdPreSkip); else those that are not skipped say it after it.</summary>
    public bool BeforeSkip => Mask.Any(m => m >> 5 != 0);

    /// <summary>The quantizer index of a segment in a frame of <paramref name="baseQIndex"/>, as decoders derive it (get_qindex).</summary>
    public int QuantizerIndex(int segment, int baseQIndex) => Math.Clamp(baseQIndex + Data[segment * Decoder.Av1FrameHeader.SegLvlMax], 0, 255);

    /// <summary>Whether a decoder that has these has <paramref name="other"/>.</summary>
    public bool Same(Av1FrameSegments? other) => other != null && Mask.AsSpan().SequenceEqual(other.Mask) && Data.AsSpan().SequenceEqual(other.Data);
}

internal static class Av1SegmentKernels
{
    /// <summary>
    /// Where the segments' steps are behind the tables, and how many ints: for each segment the DC and AC steps of Y, U and V, the worth of a bit of U and of V (as in
    /// <see cref="Av1FrameSeqEncodeParams"/>), and lambda for inter and for intra blocks.
    /// </summary>
    public const int StepsAt = Av1Tables.Total, StepInts = 10, Length = Av1Segments.Count * StepInts;

    /// <summary>The launch arguments with the quantizer's steps, and the worth of a bit, of a block's <paramref name="segment"/>. A lambda of 0 stays: it says that there is none.</summary>
    internal static Av1ResidualArgs OfSegment(Av1ResidualArgs args, ArrayView<int> tab, int segment, bool intra)
    {
        if (args.P.SegmentMapAt != 0)
        {
            int at = StepsAt + segment * StepInts;
            args.QDc = tab[at]; args.QAc = tab[at + 1];
            args.P.UDc = tab[at + 2]; args.P.UAc = tab[at + 3]; args.P.VDc = tab[at + 4]; args.P.VAc = tab[at + 5];
            args.P.UWorth = tab[at + 6]; args.P.VWorth = tab[at + 7];
            if (args.Lambda != 0) args.Lambda = tab[at + (intra ? 9 : 8)];
        }
        return args;
    }

    /// <summary>The same for blocks of 32x32 and 64x64.</summary>
    internal static Av1LargeTransformArgs OfSegment(Av1LargeTransformArgs args, ArrayView<int> tab, int segment)
    {
        if (args.P.SegmentMapAt != 0)
        {
            int at = StepsAt + segment * StepInts;
            args.QDc = tab[at]; args.QAc = tab[at + 1];
            args.P.UDc = tab[at + 2]; args.P.UAc = tab[at + 3]; args.P.VDc = tab[at + 4]; args.P.VAc = tab[at + 5];
            args.P.UWorth = tab[at + 6]; args.P.VWorth = tab[at + 7];
            args.Lambda = tab[at + 8];
        }
        return args;
    }

    /// <summary>
    /// Thread = a 16x16 position: its activity, as <see cref="Vp8InterEncodeKernels.ActivityKernel"/>'s: log2 of the source luma's squared deviation from its mean (plus 1), in 1/16
    /// octaves. At the picture's edge that of the pixels inside, for as many as a whole position has.
    /// </summary>
    public static void ActivityKernel(Index1D i, ArrayView<int> src, ArrayView<int> activity, Av1FrameSeqEncodeParams p)
    {
        int cols16 = Av1InterEncodeKernels.Cols16(p), row = i / cols16, col = i - row * cols16;
        int wide = p.Width - col * 16, high = p.Height - row * 16, at = p.YPlaneOff + row * 16 * p.Width + col * 16;
        if (wide > 16) wide = 16;
        if (high > 16) high = 16;
        uint sum = 0, squares = 0, pixels = (uint)(wide * high);
        for (int y = 0; y < high; y++)
            for (int x = 0; x < wide; x++)
            {
                uint v = (uint)(src[at + y * p.Width + x] >> (p.BitDepth - 8));   // 8 bits of them say how busy it is
                sum += v;
                squares += v * v;
            }
        // times the pixels: at most (256 x 255)^2, which 32 bits hold; its quotient is at most 256 x 255^2 / 4
        uint deviation = squares * pixels - sum * sum;
        activity[i] = Vp8InterEncodeKernels.SixteenthOctaves((int)(deviation / pixels * 256 / pixels) + 1);
    }

    /// <summary>
    /// Thread = a 16x16 position: how many have each segment, a block of any size (the map at <paramref name="at"/> of <paramref name="constants"/>: Vp9SegmentKernels.PlaceKernel's
    /// or ByActivityKernel's).
    /// </summary>
    public static void CountKernel(Index1D i, ArrayView<int> constants, ArrayView<int> counts, int at)
    {
        int entry = constants[at + i];
        for (int level = 0; level < 3; level++) Atomic.Add(ref counts[(entry >> (3 * level)) & 7], 1);
    }

    /// <summary>Thread = a mode info cell: its 16x16 position's segment.</summary>
    public static void CellsKernel(Index1D i, ArrayView<int> constants, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols;
        mi[i * Av1Mi.Stride + Av1Mi.Segment] = constants[p.SegmentMapAt + (row >> 2) * Av1InterEncodeKernels.Cols16(p) + (col >> 2)] & 7;
    }

    /// <summary>
    /// The segment a decoder predicts for the block whose mode info is at <paramref name="own"/> (av1_get_spatial_seg_pred), and the context its own is coded in: by the blocks above
    /// and to the left, and between them, where the tile has them.
    /// </summary>
    internal static int Predicted(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int own, bool up, bool left, out int context)
    {
        int row = p.FrameMiCols * Av1Mi.Stride;
        int above = up ? mi[own - row + Av1Mi.Segment] : -1, before = left ? mi[own - Av1Mi.Stride + Av1Mi.Segment] : -1;
        int corner = up & left ? mi[own - row - Av1Mi.Stride + Av1Mi.Segment] : -1;
        context = corner < 0 ? 0 : corner == above & corner == before ? 2 : corner == above | corner == before | above == before ? 1 : 0;
        return above < 0 ? (before < 0 ? 0 : before) : before < 0 ? above : corner == above ? above : before;
    }

    /// <summary>
    /// The symbol that says <paramref name="segment"/> where <paramref name="predicted"/> is expected (neg_interleave): 0 for it, then its neighbours by turns; <paramref name="count"/>:
    /// the segments there are.
    /// </summary>
    internal static int Coded(int segment, int predicted, int count)
    {
        int d = segment - predicted, distance = d < 0 ? -d : d, turns = d > 0 ? 2 * d - 1 : -2 * d;
        bool low = 2 * predicted < count;   // the end that is nearer
        int within = low ? predicted : count - 1 - predicted;
        return distance <= within ? turns : low ? segment : count - 1 - segment;
    }

    /// <summary>
    /// Thread = a tile, once its blocks have their sizes and skip flags: the blocks that are skipped get the segment a decoder predicts for them, in the order of their first cells, which
    /// comes after those of the cells they are predicted from.
    /// </summary>
    public static void SettleKernel(Index1D g, ArrayView<int> mi, Av1FrameSeqEncodeParams p)
    {
        var tile = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        for (int row = tile.TileMiRowStart; row < tile.TileMiRowEnd; row++)
            for (int col = tile.TileMiColStart; col < tile.TileMiColEnd; col++)
            {
                int cell = (row * p.FrameMiCols + col) * Av1Mi.Stride;
                if (mi[cell + Av1Mi.Skip] != 0)
                {
                    int w4 = 1, h4 = 1;
                    if (mi[cell + Av1Mi.BSize] - 1 >= Av1InterEncodeKernels.Block8x8) Av1InterEncodeKernels.SizeOf(mi[cell + Av1Mi.BSize] - 1, out w4, out h4);
                    int first = ((row & -h4) * p.FrameMiCols + (col & -w4)) * Av1Mi.Stride;
                    mi[cell + Av1Mi.Segment] = first == cell ? Predicted(mi, p, cell, row > tile.TileMiRowStart, col > tile.TileMiColStart, out _) : mi[first + Av1Mi.Segment];
                }
            }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder, segments (AV1 spec 5.9.14, 7.12.2): up to eight kinds of blocks in a picture, each with a quantizer and loop filter levels of its own. Which 16x16 position is of
// which kind is the caller's map, or follows from how busy the picture is there. VP9's are in Video/Vp9/Vp9Segments.cs; the kernels that fill a map are the same.
//
// The map of a frame is behind the tables in the encoder's constants (Av1FrameSeqEncodeParams.SegmentMapAt), and each block's segment and quantizer index in its mode info. How kernels
// take that quantizer: Av1Superblocks.cs.
//
// A block that is skipped says nothing of its segment, unless a feature of the frame asks for it before the skip flag (AV1: any but quantizer and filter levels): it has the one a
// decoder predicts from its neighbours. SettleKernel gives it that one, before the loop filter and the next blocks' predictions look at it.
//
// A frame that goes on from another can code its map against that one's (Av1SegmentMap): every block first says whether it has the segment the last map has there, or, where all of
// them have, the frame says so once. LastMapKernel, PriceKernel and CodingKernel find the cheapest way; KeepKernel keeps the map a decoder then has.

using System.Linq;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp8;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>What the blocks of an AV1 segment predict from.</summary>
public enum Av1SegmentReference
{
    /// <summary>Nothing outside the picture: intra blocks.</summary>
    Intra = 0,
    /// <summary>LAST_FRAME: the frame before.</summary>
    Last = 1,
    /// <summary>GOLDEN_FRAME: an older frame. The one before, where the stream or the frame has no older one.</summary>
    Golden = 4,
    /// <summary>ALTREF_FRAME: a later frame that was coded ahead as a hidden one (<see cref="VideoFileEncodeOptions.AltRefInterval"/>). The one before, where there is none.</summary>
    AltRef = 7,
}

/// <summary>
/// Up to eight segments of an AV1 picture, each with its own quantizer, loop filter levels and reference: a region of interest (<see cref="Map"/>), or adaptive quantization by how busy the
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

    /// <summary>What each segment's blocks predict from, in frames that can predict from others. Null, or a list that ends before the segment: what suits each block.</summary>
    public Av1SegmentReference?[] Reference { get; init; } = Array.Empty<Av1SegmentReference?>();

    /// <summary>
    /// True: the segment stands still. In frames that can predict from others its blocks repeat what their reference (<see cref="Reference"/>, else the frame before) has at the same place,
    /// whatever the source shows, for next to no bytes. With a <see cref="FilterLevel"/> that comes to 0 they repeat it exactly, but for the pixels next to other segments, and where loop
    /// restoration changes them.
    /// </summary>
    public bool[] Still { get; init; } = Array.Empty<bool>();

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
    /// <paramref name="named"/>: the name the frame has for the slot of a reference; null: it cannot predict from others.
    /// </summary>
    internal Av1FrameSegments? Of(int baseQIndex, int bitDepth, bool monochrome, int[] positions, Func<int, int>? named)
    {
        var features = new Av1FrameSegments(new int[Count], new int[Count * Decoder.Av1FrameHeader.SegLvlMax]);
        void Set(int segment, int feature, int value)
        {
            features.Mask[segment] |= 1 << feature;
            features.Data[segment * Decoder.Av1FrameHeader.SegLvlMax + feature] = value;
        }
        bool rules = false, still = false, intra = false;
        for (int s = 0; s < Count; s++)
        {
            if (positions[s] == 0) continue;
            if (named != null)
            {
                if (s < Reference.Length && Reference[s] is { } wantedReference)
                {
                    int name = wantedReference == Av1SegmentReference.Intra ? 0 : named((int)wantedReference);
                    Set(s, ReferenceFeature, name);
                    rules = true;
                    intra |= name == 0;
                }
                if (s < Still.Length && Still[s])
                {
                    Set(s, SkipFeature, 0);   // without coefficients, and
                    Set(s, GlobalFeature, 0);   // without a vector
                    rules = still = true;
                }
            }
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
        if (features.Mask.Any(m => m >> 1 != 0) && !rules && unused >= 0) Set(unused, ReferenceFeature, 0);
        // a decoder takes the last segment with a feature for the last there is
        int highest = Array.FindLastIndex(positions, n => n != 0);
        if (features.Last < highest) Set(highest, Quantizers, 0);
        return features with { Rules = rules, Still = still, Intra = intra };
    }

    private const int Quantizers = 0, ReferenceFeature = 5, SkipFeature = 6, GlobalFeature = 7;   // SEG_LVL_ALT_Q (then the four of the filter), SEG_LVL_REF_FRAME, _SKIP, _GLOBALMV

    private static int At(int[] values, int segment) => segment < values.Length ? values[segment] : 0;

    /// <summary>The quantizer index (1 .. 255) whose AC step is nearest to <paramref name="step"/>.</summary>
    private static int NearestStep(double step, int bitDepth) => Enumerable.Range(1, 255).MinBy(q => Math.Abs(Av1DequantTables.AcQuantQtx(q, 0, bitDepth) - step));

    internal void Check()
    {
        if (Quantizer is null || FilterLevel is null || Reference is null || Still is null || Quantizer.Length > Count || FilterLevel.Length > Count || ChromaFilterLevel?.Length > Count
            || Reference.Length > Count || Still.Length > Count)
            throw new ArgumentException("AV1 has eight segments: at most eight quantizers, filter levels, references and stills.");
        for (int s = 0; s < Reference.Length; s++)
        {
            if (Reference[s] is not (null or Av1SegmentReference.Intra or Av1SegmentReference.Last or Av1SegmentReference.Golden or Av1SegmentReference.AltRef))
                throw new ArgumentOutOfRangeException(nameof(Reference), "A segment's reference is Intra, Last, Golden or AltRef.");
            if (Reference[s] == Av1SegmentReference.Intra && s < Still.Length && Still[s]) throw new ArgumentException("A segment that stands still repeats a reference: its Reference cannot be Intra.");
        }
        if (Quantizer.Any(q => q is > 255 or < -255)) throw new ArgumentOutOfRangeException(nameof(Quantizer), "A segment's quantizer is -255 .. 255 more than the frame's.");
        if (FilterLevel.Concat(ChromaFilterLevel ?? Array.Empty<int>()).Any(l => l is > 63 or < -63))
            throw new ArgumentOutOfRangeException(nameof(FilterLevel), "A segment's loop filter level is -63 .. 63 more than the frame's.");
    }
}

/// <summary>A frame's segments as its header has them: the features of each, a bit each in <paramref name="Mask"/>, and their values, eight a segment.</summary>
internal sealed record Av1FrameSegments(int[] Mask, int[] Data)
{
    /// <summary>Blocks of a segment have a given reference or stand still; some stand still; some are given to be intra blocks.</summary>
    public bool Rules { get; init; }
    /// <summary><inheritdoc cref="Rules"/></summary>
    public bool Still { get; init; }
    /// <summary><inheritdoc cref="Rules"/></summary>
    public bool Intra { get; init; }

    /// <summary>The last segment there is (LastActiveSegId).</summary>
    public int Last => Array.FindLastIndex(Mask, m => m != 0);

    /// <summary>Every block says its segment, before its skip flag (SegIdPreSkip); else those that are not skipped say it after it.</summary>
    public bool BeforeSkip => Mask.Any(m => m >> 5 != 0);

    /// <summary>The quantizer index of a segment in a frame of <paramref name="baseQIndex"/>, as decoders derive it (get_qindex).</summary>
    public int QuantizerIndex(int segment, int baseQIndex) => Math.Clamp(baseQIndex + Data[segment * Decoder.Av1FrameHeader.SegLvlMax], 0, 255);

    /// <summary>Whether a decoder that has these has <paramref name="other"/>.</summary>
    public bool Same(Av1FrameSegments? other) => other != null && Mask.AsSpan().SequenceEqual(other.Mask) && Data.AsSpan().SequenceEqual(other.Data);
}

/// <summary>How a frame codes its segments' map.</summary>
internal enum Av1SegmentMap
{
    /// <summary>Every block's segment, by its neighbours'.</summary>
    Alone = 0,
    /// <summary>First whether it is the one that the last map has there (segmentation_temporal_update).</summary>
    AgainstLast = 1,
    /// <summary>Not at all: it is the last frame's (no segmentation_update_map).</summary>
    AsLast = 2,
}

internal static class Av1SegmentKernels
{
    /// <summary>
    /// Mode info field of an inter block's cells: 0, or its segment gives its reference (<see cref="Given"/>), and it does not move and has no coefficients (<see cref="StandsStill"/>). For the
    /// choices between the motion search and the symbols. (use_intrabc for decoders, which inter frames never have.)
    /// </summary>
    internal const int Rule = Av1Mi.IntraBc, Given = 1, StandsStill = 2;

    private const int Never = 1 << 28;   // a cost that no block has

    /// <summary>
    /// The reference the segment <paramref name="segment"/> of the frame gives its blocks (0: none, intra blocks), -1: it gives none. <paramref name="still"/>: they stand still. From the
    /// frame meta in <paramref name="constants"/>.
    /// </summary>
    internal static int GivenReference(ArrayView<int> constants, int segment, out bool still)
    {
        int mask = constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegFeatureMask + segment] >> 5;
        still = (mask & 2) != 0;
        return (mask & 1) != 0 ? constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegFeatureData + segment * 8 + 5] : still ? Av1InterEncodeKernels.LastFrame : -1;
    }

    /// <summary>
    /// After the search in the reference <paramref name="reference"/>, before the choice among them: thread = a 16x16 position, or with <paramref name="size"/> 8 an 8x8 unit. Where its
    /// segment gives another reference, this one costs more than any; where the segment stands still, the vector is 0. <paramref name="reference"/> -1: before the choice between inter
    /// and intra blocks: where a reference is given, no intra block is cheaper, and where intra blocks are, every one is.
    /// </summary>
    public static void RuleKernel(Index1D i, ArrayView<int> constants, ArrayView<int> mvs, ArrayView<int> costs, Av1FrameSeqEncodeParams p, int size, int reference)
    {
        int cols = size == 8 ? p.FrameMiCols >> 1 : Av1InterEncodeKernels.Cols16(p), row = i / cols, col = i - row * cols, position = i;
        if (size == 8) position = (row >> 1) * Av1InterEncodeKernels.Cols16(p) + (col >> 1);
        int given = GivenReference(constants, constants[p.SegmentMapAt + position] & 7, out bool still);
        if (given < 0) return;
        if (reference < 0 ? given == 0 : given != reference) costs[i] = Never;
        else if (still | reference < 0)
        {
            if (still & reference >= 0) mvs[i] = 0;
            costs[i] = 0;
        }
    }

    /// <summary>
    /// The coding's state: how many blocks have another segment than the last map lets expect, of those that say theirs; what the map costs by itself and against the last one, in 1/32 bit;
    /// an <see cref="Av1SegmentMap"/>.
    /// </summary>
    public const int Others = 0, PriceAlone = 1, PriceAgainst = 2, Coding = 3, StateInts = 4;

    /// <summary>
    /// Mode info field of every cell of a block, where the last map is looked at: seg_id_predicted in bit 1, and the segment that map has for the block from bit 2 on. Bit 0 is
    /// <see cref="Av1WarpKernels.MayWarp"/>'s.
    /// </summary>
    internal const int OfLast = Av1Mi.SegPredicted, Expected = 2, LastShift = 2;

    /// <summary>
    /// Thread = a mode-info cell; that of a block's corner looks what the last map (<paramref name="kept"/> from <paramref name="from"/> on, an int a cell) has for the block: the smallest
    /// segment of its cells (get_segment_id), to <see cref="OfLast"/>. <paramref name="everyBlock"/> 1: skipped blocks say their segment too.
    /// </summary>
    public static void LastMapKernel(Index1D i, ArrayView<int> mi, ArrayView<int> kept, ArrayView<int> state, Av1FrameSeqEncodeParams p, int from, int everyBlock)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, own = i * Av1Mi.Stride;
        Av1InterEncodeKernels.UnitsOf(mi[own + Av1Mi.BSize] - 1, out int w4, out int h4);
        if (((row & (h4 - 1)) | (col & (w4 - 1))) != 0) return;
        if (w4 > p.FrameMiCols - col) w4 = p.FrameMiCols - col;
        if (h4 > p.FrameMiRows - row) h4 = p.FrameMiRows - row;
        int least = Av1Segments.Count;
        for (int r = 0; r < h4; r++)
            for (int c = 0; c < w4; c++)
            {
                int segment = kept[from + i + r * p.FrameMiCols + c];
                if (segment < least) least = segment;
            }
        bool says = everyBlock != 0 | mi[own + Av1Mi.Skip] == 0, expected = says & least == mi[own + Av1Mi.Segment];
        if (says & !expected) Atomic.Add(ref state[Others], 1);
        for (int r = 0; r < h4; r++)
            for (int c = 0; c < w4; c++) mi[own + (r * p.FrameMiCols + c) * Av1Mi.Stride + OfLast] = (expected ? Expected : 0) | (least << LastShift);
    }

    /// <summary>seg_id_predicted's context: how many of the blocks above and to the left have the segment the last map has for them.</summary>
    internal static int ExpectedContext(ArrayView<int> mi, Av1FrameSeqEncodeParams p, int own, bool up, bool left)
        => (up ? (mi[own - p.FrameMiCols * Av1Mi.Stride + OfLast] >> 1) & 1 : 0) + (left ? (mi[own - Av1Mi.Stride + OfLast] >> 1) & 1 : 0);

    /// <summary>
    /// Thread = a mode-info cell; that of a block's corner adds up what its segment costs, by its neighbours' and by the last map, with the probabilities the frame starts from. After
    /// <see cref="LastMapKernel"/> and <see cref="SettleKernel"/>. <paramref name="count"/>: the segments there are.
    /// </summary>
    public static void PriceKernel(Index1D i, ArrayView<int> mi, ArrayView<int> prices, ArrayView<int> state, Av1FrameSeqEncodeParams p, int everyBlock, int count)
    {
        int row = i / p.FrameMiCols, col = i - row * p.FrameMiCols, own = i * Av1Mi.Stride;
        Av1InterEncodeKernels.UnitsOf(mi[own + Av1Mi.BSize] - 1, out int w4, out int h4);
        if (((row & (h4 - 1)) | (col & (w4 - 1))) != 0 | (everyBlock == 0 & mi[own + Av1Mi.Skip] != 0)) return;
        int tileRows = p.TileHeightSb * 16, tileCols = p.TileWidthSb * 16;
        bool up = row % tileRows != 0, left = col % tileCols != 0;
        int predicted = Predicted(mi, p, own, up, left, out int context), expected = (mi[own + OfLast] >> 1) & 1;
        int alone = Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(Coded(mi[own + Av1Mi.Segment], predicted, count), Av1ContextLayout.SegSpatialPredSegCdf + context * 9, 8));
        int against = Av1SymbolPrice.Of(prices, Av1SymbolStreamGpu.NamedEntry(expected, Av1ContextLayout.SegPredCdf + ExpectedContext(mi, p, own, up, left) * 3, 2)) + (expected != 0 ? 0 : alone);
        Atomic.Add(ref state[PriceAlone], (alone + 8) >> 4);
        Atomic.Add(ref state[PriceAgainst], (against + 8) >> 4);
    }

    /// <summary>One thread: how the map is coded, to <paramref name="state"/> and to the frame meta in <paramref name="constants"/>, where the symbols' kernels look.</summary>
    public static void CodingKernel(Index1D i, ArrayView<int> state, ArrayView<int> constants)
    {
        int coding = state[Others] == 0 ? (int)Av1SegmentMap.AsLast : state[PriceAgainst] < state[PriceAlone] ? (int)Av1SegmentMap.AgainstLast : (int)Av1SegmentMap.Alone;
        state[Coding] = coding;
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegUpdateMap] = coding == (int)Av1SegmentMap.AsLast ? 0 : 1;
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegTemporalUpdate] = coding == (int)Av1SegmentMap.AgainstLast ? 1 : 0;
    }

    /// <summary>
    /// Thread = a mode-info cell: the map a decoder has of the finished frame, to <paramref name="kept"/> from <paramref name="to"/> on. <paramref name="from"/>: where the last one is that
    /// it was compared with (-1: with none); a frame that says nothing of its map has that one.
    /// </summary>
    public static void KeepKernel(Index1D i, ArrayView<int> mi, ArrayView<int> kept, ArrayView<int> state, int from, int to)
        => kept[to + i] = from >= 0 & state[Coding] == (int)Av1SegmentMap.AsLast ? kept[(from < 0 ? to : from) + i] : mi[i * Av1Mi.Stride + Av1Mi.Segment];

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
    /// comes after those of the cells they are predicted from. <paramref name="compared"/> 1: after <see cref="LastMapKernel"/>; if every block that says its segment has the last map's, no
    /// block will say it, and the skipped ones have the last map's too.
    /// </summary>
    public static void SettleKernel(Index1D g, ArrayView<int> mi, ArrayView<int> state, Av1FrameSeqEncodeParams p, int compared)
    {
        bool asLast = compared != 0 & state[Others] == 0;
        var tile = Av1FrameSequentialEncodeKernel.TileParams(p, g);
        for (int row = tile.TileMiRowStart; row < tile.TileMiRowEnd; row++)
            for (int col = tile.TileMiColStart; col < tile.TileMiColEnd; col++)
            {
                int cell = (row * p.FrameMiCols + col) * Av1Mi.Stride;
                if (mi[cell + Av1Mi.Skip] != 0)
                {
                    Av1InterEncodeKernels.UnitsOf(mi[cell + Av1Mi.BSize] - 1, out int w4, out int h4);
                    int first = ((row & -h4) * p.FrameMiCols + (col & -w4)) * Av1Mi.Stride;
                    mi[cell + Av1Mi.Segment] = asLast ? mi[cell + OfLast] >> LastShift : first == cell ? Predicted(mi, p, cell, row > tile.TileMiRowStart, col > tile.TileMiColStart, out _) : mi[first + Av1Mi.Segment];
                }
            }
    }
}

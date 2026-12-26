// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, segments (Plans/PLAN-VP9-Encoder-Inter-Frames.md, S7): up to eight kinds of blocks in a picture, each with a quantizer, a loop filter level, a reference
// or stillness of its own. Which 16x16 position is of which kind is the caller's map, or follows from how busy the picture is there.
//
// The map of a frame is behind the grid in the mode info buffer (Vp9IArg.SegmentMap), so every kernel that writes a block's record finds its segment there, and every later
// one in the record. There is room for two maps: a decoder keeps the last one, and the next frame's can be coded against it.
//
// A block has one segment. In a caller's map only positions of the same segment become one block. By activity the segment depends on the block's size: that of the mean
// activity of the 16x16 position, or of the 32x32 or 64x64 area. Real pictures change by octaves from one position to the next; blocks that had to keep to such a map would
// hardly ever be larger than 16x16. What an area costs in several segments and in one is compared by what a bit is worth in each (Vp9InterEncodeKernels.Exchange).

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>What the blocks of a VP9 segment predict from.</summary>
public enum Vp9SegmentReference
{
    /// <summary>Nothing outside the picture: intra blocks.</summary>
    Intra = 0,
    /// <summary>LAST: the frame before.</summary>
    Last = 1,
    /// <summary>GOLDEN: an older frame.</summary>
    Golden = 2,
    /// <summary>ALTREF: another older frame, or a later one that was coded ahead as a hidden frame.</summary>
    AltRef = 3,
}

/// <summary>
/// Up to eight segments of a VP9 picture, each with its own quantizer, loop filter level and reference: a region of interest (<see cref="Map"/>), or adaptive quantization
/// by how busy the picture is (no map). Each list has a value for each segment, null (or a list that ends before it): as the frame has it.
/// </summary>
public sealed class Vp9Segments
{
    /// <summary>The number of segments there can be.</summary>
    public const int Count = 8;

    /// <summary>The values of <see cref="Quantizer"/> and <see cref="FilterLevel"/> replace the frame's (true), or are added to them (false).</summary>
    public bool Absolute { get; init; }

    /// <summary>Each segment's quantizer index (0 .. 255), or what is added to the frame's (-255 .. 255; the sum is kept in 0 .. 255). Lossless frames (quantizer 0) take no notice of it.</summary>
    public int?[] Quantizer { get; init; } = Array.Empty<int?>();

    /// <summary>Each segment's loop filter level (0 .. 63), or what is added to the frame's (-63 .. 63). A frame that is not filtered (level 0) is not, whatever stands here.</summary>
    public int?[] FilterLevel { get; init; } = Array.Empty<int?>();

    /// <summary>What each segment's blocks predict from, in frames that can predict from others.</summary>
    public Vp9SegmentReference?[] Reference { get; init; } = Array.Empty<Vp9SegmentReference?>();

    /// <summary>
    /// True: the segment stands still. In frames that can predict from others its blocks repeat what their reference (<see cref="Reference"/>, else LAST) has at the same place,
    /// whatever the source shows, for next to no bytes. With a <see cref="FilterLevel"/> that comes to 0 they repeat it exactly, but for the pixels next to other segments.
    /// </summary>
    public bool[] Still { get; init; } = Array.Empty<bool>();

    /// <summary>
    /// The segment (0 .. 7) of each 16x16 position of the picture (<c>((width + 15) / 16) * ((height + 15) / 16)</c>), a byte each in raster order, on the encoder's accelerator;
    /// it must live while frames are encoded and may change between them. No block reaches over two segments, so a map with large areas costs less than a ragged one.
    /// Null: by activity, one octave of it a segment: 0 the flattest .. 7 the busiest, the frame's mean between 3 and 4; a block of 32x32 or 64x64 has that of its mean.
    /// For a video file (<see cref="VideoFileEncodeOptions.Vp9Segments"/>): one picture's map for every frame, or a map for each frame, one after the other.
    /// </summary>
    public ArrayView1D<byte, Stride1D.Dense>? Map { get; init; }

    /// <summary>Adaptive quantization: by how many octaves a segment's quantizer step changes for an octave of activity.</summary>
    internal double? StepPerOctave { get; init; }

    /// <summary>
    /// Adaptive quantization: flat parts of the picture, where errors show, get a finer quantizer than the frame's, busy ones a coarser: for each doubling of the activity
    /// the step grows by a factor of 2^<paramref name="strength"/>. The loop filter's level goes with each segment's step.
    /// </summary>
    public static Vp9Segments AdaptiveQuantization(double strength = 1 / 6.0) => strength is > 0 and <= 1 ? new Vp9Segments { StepPerOctave = strength }
        : throw new ArgumentOutOfRangeException(nameof(strength), "The strength of adaptive quantization is above 0, up to 1.");

    private static T? At<T>(T?[] values, int segment) where T : struct => segment < values.Length ? values[segment] : null;

    /// <summary>The features of a frame of <paramref name="baseQIndex"/> with samples of <paramref name="bitDepth"/> bits. <paramref name="intra"/>: it cannot predict from others.</summary>
    internal Vp9SegmentationInfo Features(int baseQIndex, bool intra, int bitDepth)
    {
        var mask = new int[Count];
        var data = new int[Count, 4];
        for (int s = 0; s < Count; s++)
        {
            void Set(int feature, int value)
            {
                mask[s] |= 1 << feature;
                data[s, feature] = value;
            }
            int? quantizer = At(Quantizer, s), filter = At(FilterLevel, s);
            if (StepPerOctave is { } strength && baseQIndex != 0)
            {
                int own = NearestStep(Vp9Dequantizer.AcQuant(baseQIndex, 0, bitDepth) * Math.Pow(2, strength * (s - 3.5)), bitDepth);
                quantizer = own - baseQIndex;
                filter = Vp9EncoderLoopFilterGpu.GuessLevel(own, false, bitDepth) - Vp9EncoderLoopFilterGpu.GuessLevel(baseQIndex, false, bitDepth);
            }
            if (quantizer is { } q && baseQIndex != 0 && (Absolute || q != 0)) Set(Vp9ParseKernels.SegLvlAltQ, q);
            if (filter is { } level && (Absolute || level != 0)) Set(Vp9ParseKernels.SegLvlAltLf, level);
            if (!intra && At(Reference, s) is { } reference) Set(Vp9ParseKernels.SegLvlRefFrame, (int)reference);
            if (!intra && s < Still.Length && Still[s]) Set(Vp9ParseKernels.SegLvlSkip, 0);
        }
        return new(true, true, true, false, Absolute, Unchanged(7), Unchanged(3), mask, data);
    }

    /// <summary>The quantizer index (1 .. 255) whose luma AC step is nearest to <paramref name="step"/>.</summary>
    private static int NearestStep(double step, int bitDepth)
    {
        int best = 1;
        for (int q = 2; q <= 255; q++)
            if (Math.Abs(Vp9Dequantizer.AcQuant(q, 0, bitDepth) - step) < Math.Abs(Vp9Dequantizer.AcQuant(best, 0, bitDepth) - step)) best = q;
        return best;
    }

    /// <summary>The quantizer index of <paramref name="segment"/> in a frame of <paramref name="baseQIndex"/>, as decoders derive it (vp9_get_qindex).</summary>
    internal static int QuantizerIndex(Vp9SegmentationInfo s, int segment, int baseQIndex)
    {
        if (!s.Enabled || !Has(s, segment, Vp9ParseKernels.SegLvlAltQ)) return baseQIndex;
        int data = s.FeatureData[segment, Vp9ParseKernels.SegLvlAltQ];
        return Math.Clamp(s.AbsDelta ? data : baseQIndex + data, 0, 255);
    }

    internal static bool Has(Vp9SegmentationInfo s, int segment, int feature) => (s.FeatureMask[segment] >> feature & 1) != 0;

    /// <summary>Whether a decoder that holds the features of <paramref name="held"/> has those of <paramref name="now"/>.</summary>
    internal static bool SameFeatures(Vp9SegmentationInfo? held, Vp9SegmentationInfo now) => held != null && held.AbsDelta == now.AbsDelta && held.FeatureMask.AsSpan().SequenceEqual(now.FeatureMask)
        && held.FeatureData.Cast<int>().SequenceEqual(now.FeatureData.Cast<int>());

    private static byte[] Unchanged(int count)
    {
        var p = new byte[count];
        Array.Fill(p, (byte)255);
        return p;
    }

    /// <summary>
    /// How the frame's map is coded in the fewest bits (vp9_choose_segmap_coding_method): not at all where it is the one a decoder has, each block's segment on its own, or first
    /// whether it is the one the last map predicts. <paramref name="counts"/>: <see cref="Vp9SegmentKernels.CodingKernel"/>'s; <paramref name="held"/>: a decoder has a last map.
    /// </summary>
    internal static Vp9SegmentationInfo Coding(Vp9SegmentationInfo features, int[] counts, bool held)
    {
        byte[] tree = Unchanged(7), others = Unchanged(7), flags = Unchanged(3);
        if (held && counts[Vp9SegmentKernels.Changed] == 0) return features with { UpdateMap = false, TemporalUpdate = false, TreeProbs = tree, PredProbs = flags };
        double alone = Tree(Vp9SegmentKernels.Ids, tree), predicted = double.PositiveInfinity;
        if (held)
        {
            predicted = Tree(Vp9SegmentKernels.OtherIds, others);
            for (int c = 0; c < 3; c++) predicted += Bool(counts[Vp9SegmentKernels.Flags + 2 * c], counts[Vp9SegmentKernels.Flags + 2 * c + 1], out flags[c]);
        }
        bool temporal = predicted < alone;
        return features with { UpdateMap = true, TemporalUpdate = temporal, TreeProbs = temporal ? others : tree, PredProbs = temporal ? flags : Unchanged(3) };

        // the segment tree: 0..3 or 4..7, then 0..1 or 2..3 (4..5 or 6..7), then one or the other
        double Tree(int at, byte[] probs)
        {
            int Sum(int from, int count) => counts.AsSpan(at + from, count).ToArray().Sum();
            double bits = Bool(Sum(0, 4), Sum(4, 4), out probs[0]);
            for (int half = 0; half < 2; half++) bits += Bool(Sum(4 * half, 2), Sum(4 * half + 2, 2), out probs[1 + half]);
            for (int pair = 0; pair < 4; pair++) bits += Bool(Sum(2 * pair, 1), Sum(2 * pair + 1, 1), out probs[3 + pair]);
            return bits;
        }

        // the best probability for so many zeros and ones, and what they and it cost; 255 costs one bit in the header, any other nine
        static double Bool(int zeros, int ones, out byte probability)
        {
            double Bits(int p) => -zeros * Math.Log2(p / 256.0) - ones * Math.Log2(1 - p / 256.0);
            int all = zeros + ones, best = all == 0 ? 255 : Math.Clamp((int)((256L * zeros + all / 2) / all), 1, 255);
            double given = Bits(best) + 9, left = Bits(255) + 1;
            probability = given < left ? (byte)best : (byte)255;
            return Math.Min(given, left);
        }
    }

    internal void Check()
    {
        if (Quantizer is null || FilterLevel is null || Reference is null || Still is null || Quantizer.Length > Count || FilterLevel.Length > Count || Reference.Length > Count || Still.Length > Count)
            throw new ArgumentException("VP9 has eight segments: at most eight quantizers, filter levels, references and stills.");
        if (Quantizer.Any(q => q is > 255 || q < (Absolute ? 0 : -255))) throw new ArgumentOutOfRangeException(nameof(Quantizer), "A segment's quantizer is 0 .. 255 (Absolute), or -255 .. 255 more than the frame's.");
        if (FilterLevel.Any(l => l is > 63 || l < (Absolute ? 0 : -63))) throw new ArgumentOutOfRangeException(nameof(FilterLevel), "A segment's loop filter level is 0 .. 63 (Absolute), or -63 .. 63 more than the frame's.");
        for (int s = 0; s < Reference.Length; s++)
        {
            if (Reference[s] is < Vp9SegmentReference.Intra or > Vp9SegmentReference.AltRef) throw new ArgumentOutOfRangeException(nameof(Reference), "A segment's reference is Intra, Last, Golden or AltRef.");
            if (Reference[s] == Vp9SegmentReference.Intra && s < Still.Length && Still[s]) throw new ArgumentException("A segment that stands still repeats a reference: its Reference cannot be Intra.");
        }
    }
}

internal static class Vp9SegmentKernels
{
    /// <summary>
    /// What <see cref="CodingKernel"/> counts: the blocks of each segment (8); by the contexts of the prediction flag how often the last map predicts another segment and the
    /// right one (3 x 2); the blocks of each segment where it does not (8); the blocks with a position whose segment is another than in the last map.
    /// </summary>
    public const int Ids = 0, Flags = 8, OtherIds = 14, Changed = 22, Counts = 23;

    /// <summary>
    /// Thread = a 16x16 position: its activity into <paramref name="activity"/>, as <see cref="Vp8InterEncodeKernels.ActivityKernel"/>'s: log2 of the source luma's squared
    /// deviation from its mean (plus 1), in 1/16 octaves. At the picture's edge that of the pixels inside, for as many as a whole position has.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ActivityKernel(Index1D index, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> activity) =>
        Activity<Vp9Bits8>(index, src, a, activity);

    /// <summary><see cref="ActivityKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Activity<TB>(Index1D index, ArrayView<byte> src, ArrayView<int> a, ArrayView<int> activity) where TB : struct, IVp9Bits
    {
        int leaf = index, cols16 = (a[Vp9RArg.MiCols] + 1) >> 1, row = leaf / cols16, col = leaf - row * cols16;
        int wide = a[Vp9MArg.Width] - col * 16, high = a[Vp9MArg.Height] - row * 16, at = a[Vp9IArg.SrcY] + row * 16 * a[Vp9MArg.Stride] + col * 16;
        if (wide > 16) wide = 16;
        if (high > 16) high = 16;
        uint sum = 0, squares = 0, pixels = (uint)(wide * high);
        for (int y = 0; y < high; y++)
            for (int x = 0; x < wide; x++)
            {
                uint p = (uint)(default(TB).Get(src, at + y * a[Vp9MArg.Stride] + x) >> (a[Vp9RArg.BitDepth] - 8));   // 8 bits of them say how busy it is
                sum += p;
                squares += p * p;
            }
        // times the pixels: at most (256 x 255)^2, which 32 bits hold; its quotient is at most 256 x 255^2 / 4
        uint deviation = squares * pixels - sum * sum;
        activity[leaf] = Vp8InterEncodeKernels.SixteenthOctaves((int)(deviation / pixels * 256 / pixels) + 1);
    }

    /// <summary>
    /// A position's entry in the map while the frame is made: 3 bits for blocks up to 16x16, 3 for those of 32x32 and its halves, 3 for those of 64x64 and its halves (all the same
    /// in a caller's map); then this bit where a block may join positions of several segments. <see cref="Vp9InterEncodeKernels.SegmentOf"/> reads it.
    /// </summary>
    public const int Joins = 1 << 9;

    /// <summary>
    /// Thread = a 16x16 position: its segments by activity to <paramref name="mi"/>[<paramref name="at"/> + position], its own and those of the areas it is in, by the mean of
    /// their positions. <paramref name="activity"/>[<paramref name="positions"/>]: the frame's mean, from which each segment is an octave wide.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ByActivityKernel(Index1D index, ArrayView<int> activity, ArrayView<int> mi, int positions, int columns, int at)
    {
        int leaf = index, row = leaf / columns, col = leaf - row * columns, rows = positions / columns, entry = Joins;
        for (int level = 0; level < 3; level++)
        {
            int firstRow = row >> level << level, firstCol = col >> level << level, endRow = firstRow + (1 << level), endCol = firstCol + (1 << level), sum = 0;
            if (endRow > rows) endRow = rows;
            if (endCol > columns) endCol = columns;
            for (int r = firstRow; r < endRow; r++)
                for (int c = firstCol; c < endCol; c++) sum += activity[r * columns + c];
            int segment = ((sum / ((endRow - firstRow) * (endCol - firstCol)) - activity[positions]) >> 4) + 4;
            if (segment < 0) segment = 0;
            if (segment > 7) segment = 7;
            entry |= segment << (3 * level);
        }
        mi[at + leaf] = entry;
    }

    /// <summary>
    /// Thread = a 16x16 position, once every block has its size: the map at <paramref name="at"/> gets the segment of the block that is there, which decoders keep for the next frame.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SettleKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, int at)
    {
        int leaf = index, miCols = a[Vp9RArg.MiCols], cols16 = (miCols + 1) >> 1, row = leaf / cols16, col = leaf - row * cols16;
        int rec = mi[a[Vp9RArg.GridOffset] + row * 2 * miCols + col * 2];
        mi[at + leaf] = mi[rec * Vp9Mi.Stride + Vp9Mi.SegmentId];
    }

    /// <summary>Thread = a 16x16 position: its segment from the caller's <paramref name="map"/>, from <paramref name="from"/> on, to <paramref name="mi"/>[<paramref name="at"/> + position].</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PlaceKernel(Index1D index, ArrayView<byte> map, ArrayView<int> mi, int from, int at)
    {
        int leaf = index;
        mi[at + leaf] = (map[from + leaf] & 7) * 0b001_001_001;
    }

    /// <summary>
    /// Thread = an 8x8 unit, once every block has its size; two launches. <paramref name="phase"/> 0: whether the segment of the block that starts there is the one decoders
    /// predict from the last map, which starts at <paramref name="last"/> of <paramref name="mi"/> (the smallest number in the block's place, dec_get_segment_id; -1: there is
    /// none), into its record, and the counts that do not depend on the blocks around. 1: those of the prediction flag, whose contexts are the flags above and left.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CodingKernel(Index1D index, ArrayView<int> a, ArrayView<int> mi, ArrayView<int> t, ArrayView<int> counts, int last, int phase)
    {
        int rec = index, miCols = a[Vp9RArg.MiCols], miRows = a[Vp9RArg.MiRows], grid = a[Vp9RArg.GridOffset];
        bool starts = mi[grid + rec] == rec;
        if (!starts) return;
        int miRow = rec / miCols, miCol = rec - miRow * miCols, b = rec * Vp9Mi.Stride, bsize = mi[b + Vp9Mi.SbType], segment = mi[b + Vp9Mi.SegmentId];
        if (phase == 0)
        {
            int smallest = 8, others = 0;
            if (last >= 0)
            {
                int endRow = miRow + t[Vp9T.Num8x8BlocksHighLookup + bsize], endCol = miCol + t[Vp9T.Num8x8BlocksWideLookup + bsize], cols16 = (miCols + 1) >> 1;
                if (endRow > miRows) endRow = miRows;
                if (endCol > miCols) endCol = miCols;
                for (int r = miRow >> 1; r * 2 < endRow; r++)
                    for (int c = miCol >> 1; c * 2 < endCol; c++)
                    {
                        int before = mi[last + r * cols16 + c] & 7;
                        if (before < smallest) smallest = before;
                        if (before != segment) others++;
                    }
            }
            mi[b + Vp9Mi.SegIdPredicted] = smallest == segment ? 1 : 0;
            Atomic.Add(ref counts[Ids + segment], 1);
            if (others > 0) Atomic.Add(ref counts[Changed], 1);
        }
        else
        {
            int tileMiCol = Vp9ReconKernels.TileColStart(miCol, miCols, a[Vp9RArg.Log2TileCols]), above = -1, left = -1;
            if (miRow != 0) above = mi[grid + rec - miCols];
            if (miCol > tileMiCol) left = mi[grid + rec - 1];
            int right = mi[b + Vp9Mi.SegIdPredicted];
            Atomic.Add(ref counts[Flags + 2 * Vp9ParseContexts.SegIdPredContext(mi, above, left) + right], 1);
            if (right == 0) Atomic.Add(ref counts[OtherIds + segment], 1);
        }
    }
}

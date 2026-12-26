// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP8 inter frame encoder (Plans/PLAN-Encoders-Full-Coverage.md, Step 3, V1), 100% GPU-resident: the host allocates,
// dispatches and reads back one length. It keeps the decoder's per-macroblock state (Vp8MbRecord / Vp8MvRecord) and the
// decoder's frame layout (Vp8FrameLayout), writes the bitstream from that state with the decoder's tables and near-vector
// rule, and makes its reconstruction with the decoder's own prediction kernel, so a decoder shows what the encoder holds.
//
//   V1a  EncodeRepeatFrameAsync: a frame that repeats its reference (every macroblock ZEROMV on LAST, no coefficients)
//   V1b  EncodeFrameAsync: motion search (Vp9MotionSearchKernels' pyramid on the macroblock grid, then half / quarter pixels
//        on the decoder's prediction)
//   V1c  the residual: the decoder's prediction, then the DCT / Walsh transform and quantizer of the key frame encoder
//        (ResidualKernel), the tokens, and the reconstruction by the decoder's own inter pass (Vp8FullReconKernel)
//   V2a  intra macroblocks in inter frames: after the inter macroblocks' reconstruction, wavefront diagonal by diagonal,
//        each macroblock's four 16x16 and four chroma modes are scored (D + lambda R of the quantized residual) against its
//        inter cost; the cheaper is kept (IntraCommitKernel), the decoder's intra pass reconstructs the diagonal
//   V2b  B_PRED: the sixteen 4x4 sub-blocks, each in the best of the ten modes, reconstructed in order on the frame (the
//        decoder's BuildEdges / Predict4x4 / IdctAdd), against the best 16x16 mode
//   V2c  EncodeKeyFrameAsync: key frames from this encoder (every macroblock intra by the same search, the key frame syntax)
//   V3   the loop filter: each candidate level filters a copy of the reconstruction with the decoder's own filter
//        (Vp8FullLoopFilterKernel), the one closest to the source (squared error, luma and chroma) is signalled and
//        applied: the next frame predicts from the filtered picture, as the decoder's does
//
//   V4a  the frame's own coefficient probabilities (CountTokensKernel, ChooseProbsKernel), every choice priced with the bitstream's contexts
//   V4b  the vector of least D + lambda R among the searched, near and zero ones (CandidateKernel .. CommitKernel), SPLITMV (SplitSearchKernel)
//   V4c  golden and alt-ref references      V4d  segments (Vp8Segments)      V4e  1 to 8 token partitions (TokenKernel)
//
// Buffers: _frames holds four Vp8FrameLayout frames (LAST, golden, alt-ref, the frame being made; the references move by slot),
// _source the macroblock-aligned source in the same layout.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>
/// Up to four segments of a VP8 picture's macroblocks, each with its own quantizer and loop filter level (RFC 6386 section 9.3): a region of interest
/// (<see cref="Map"/>), or adaptive quantization by the macroblocks' activity (no map).
/// </summary>
public sealed class Vp8Segments
{
    /// <summary>The values below replace the frame's quantizer index and filter level (true), or are added to them (false).</summary>
    public bool Absolute { get; init; }

    /// <summary>Each segment's quantizer index (0 .. 127), or what is added to the frame's (-127 .. 127; the sum is kept in 0 .. 127).</summary>
    public int[] Quantizer { get; init; } = new int[4];

    /// <summary>Each segment's loop filter level (0 .. 63), or what is added to the frame's (-63 .. 63). A frame level of 0 filters nothing, whatever stands here.</summary>
    public int[] FilterLevel { get; init; } = new int[4];

    /// <summary>
    /// The segment (0 .. 3) of each macroblock, a byte each in raster order, on the encoder's accelerator; it must live while frames are encoded and may
    /// change between them. Null: by activity (0 flat .. 3 busy, against the frame's mean). For a video file (<see cref="VideoFileEncodeOptions.Vp8Segments"/>):
    /// one picture's map for every frame, or a map for each frame, one after the other.
    /// </summary>
    public ArrayView1D<byte, Stride1D.Dense>? Map { get; init; }

    /// <summary>
    /// Adaptive quantization: flat macroblocks, where errors show, get a finer quantizer than the frame's, busy ones a coarser:
    /// <paramref name="perOctave"/> quantizer indices an octave of activity (5 is a sixth of a doubling of the step).
    /// </summary>
    public static Vp8Segments AdaptiveQuantization(int perOctave = 5) => new() { Quantizer = new[] { -3 * perOctave, -perOctave, perOctave, 3 * perOctave } };

    /// <summary>The quantizer index of <paramref name="segment"/> in a frame of <paramref name="frameIndex"/>, as a decoder derives it.</summary>
    internal int QuantizerIndex(int segment, int frameIndex) => Math.Clamp(Absolute ? Quantizer[segment] : frameIndex + Quantizer[segment], 0, 127);

    internal void Check()
    {
        if (Quantizer is not { Length: 4 } || FilterLevel is not { Length: 4 }) throw new ArgumentException("VP8 has four segments: four quantizers, four filter levels.");
        for (int s = 0; s < 4; s++)
            if (Quantizer[s] > 127 || Quantizer[s] < (Absolute ? 0 : -127) || FilterLevel[s] > 63 || FilterLevel[s] < (Absolute ? 0 : -63))
                throw new ArgumentOutOfRangeException(nameof(Quantizer), $"Segment {s}: quantizer {Quantizer[s]}, filter level {FilterLevel[s]}.");
    }
}

/// <summary>
/// How a VP8 stream's loop filter works (RFC 6386 sections 9.3, 9.6, 15). The level is not here: the encoder takes the one closest to the source for each
/// frame, by trying it with these settings.
/// </summary>
public sealed class Vp8FilterOptions
{
    /// <summary>The simple filter: luma only, two pixels at each edge; faster to decode. False, the default: the normal filter.</summary>
    public bool Simple { get; init; }

    /// <summary>0 (the default) .. 7: the higher, the less an edge between textured blocks is filtered.</summary>
    public int Sharpness { get; init; }

    /// <summary>What is added to a macroblock's level by its reference: intra, last, golden, alt-ref (-63 .. 63). Null: nothing.</summary>
    public int[]? ReferenceDeltas { get; init; }

    /// <summary>What is added by its mode: intra with sixteen 4x4 modes, zero vector, another vector, split (-63 .. 63). Null: nothing.</summary>
    public int[]? ModeDeltas { get; init; }

    internal bool HasDeltas => (ReferenceDeltas ?? ModeDeltas) != null;

    internal void Check()
    {
        if (Sharpness is < 0 or > 7) throw new ArgumentOutOfRangeException(nameof(Sharpness), "The VP8 loop filter's sharpness is 0 .. 7.");
        foreach (var deltas in new[] { ReferenceDeltas, ModeDeltas })
            if (deltas != null && (deltas.Length != 4 || deltas.Any(d => d is < -63 or > 63)))
                throw new ArgumentException("The VP8 loop filter has four reference and four mode deltas, each -63 .. 63.");
    }
}

/// <summary>
/// What is added to a VP8 frame's quantizer index for each kind of coefficient (-15 .. 15; RFC 6386 section 9.6); luma AC has the index itself. "Y2" is the
/// block of a macroblock's sixteen luma DCs.
/// </summary>
public readonly record struct Vp8QuantizerDeltas(int Y1Dc = 0, int Y2Dc = 0, int Y2Ac = 0, int UvDc = 0, int UvAc = 0)
{
    internal int[] ToArray() => new[] { Y1Dc, Y2Dc, Y2Ac, UvDc, UvAc };

    internal void Check()
    {
        if (ToArray().Any(d => d is < -15 or > 15)) throw new ArgumentOutOfRangeException(nameof(Vp8QuantizerDeltas), "VP8 quantizer deltas are -15 .. 15.");
    }
}

/// <summary>What a VP8 inter frame copies to golden or alt-ref before it takes their places itself (RFC 6386 section 9.7).</summary>
internal enum Vp8ReferenceCopy
{
    /// <summary>Nothing: the frame that is there stays.</summary>
    None = 0,
    /// <summary>The last frame (as it was before this one).</summary>
    Last = 1,
    /// <summary>The other one of the two: alt-ref to golden, golden to alt-ref.</summary>
    Other = 2,
}

/// <summary>
/// What a VP8 frame does with the three frames a decoder keeps and with its probabilities, and whether it is shown (RFC 6386 sections 9.1, 9.7, 9.10, 9.11).
/// A key frame becomes all three; only <see cref="Show"/> and <see cref="KeepProbabilities"/> count for it.
/// </summary>
internal sealed class Vp8FrameOptions
{
    /// <summary>False: a decoder shows nothing for this frame; later frames can predict from it.</summary>
    public bool Show { get; init; } = true;

    /// <summary>Whether the frame becomes the last frame (true, the default), golden, alt-ref.</summary>
    public bool RefreshLast { get; init; } = true;

    /// <inheritdoc cref="RefreshLast"/>
    public bool RefreshGolden { get; init; }

    /// <inheritdoc cref="RefreshLast"/>
    public bool RefreshAltRef { get; init; }

    /// <summary>What golden becomes where the frame does not refresh it.</summary>
    public Vp8ReferenceCopy CopyToGolden { get; init; }

    /// <summary>What alt-ref becomes where the frame does not refresh it.</summary>
    public Vp8ReferenceCopy CopyToAltRef { get; init; }

    /// <summary>
    /// Vectors on golden point the other way in time than those on the last frame (golden is a later picture): a neighbour's vector is turned round before
    /// it predicts one on a reference of another sign bias.
    /// </summary>
    public bool GoldenSignBias { get; init; }

    /// <summary>As <see cref="GoldenSignBias"/>, for alt-ref: a later picture's hidden frame.</summary>
    public bool AltRefSignBias { get; init; }

    /// <summary>False: the probabilities this frame updates are its own; the next frame starts from those before it.</summary>
    public bool KeepProbabilities { get; init; } = true;

    internal void Check()
    {
        if ((RefreshGolden && CopyToGolden != Vp8ReferenceCopy.None) || (RefreshAltRef && CopyToAltRef != Vp8ReferenceCopy.None))
            throw new ArgumentException("A VP8 frame that refreshes golden or alt-ref cannot copy another frame to it.");
        // libvpx copies to alt-ref first, so golden would get alt-ref's new frame; other decoders take the old one
        if (CopyToGolden == Vp8ReferenceCopy.Other && CopyToAltRef != Vp8ReferenceCopy.None)
            throw new ArgumentException("VP8 decoders disagree on a frame that copies alt-ref to golden and another frame to alt-ref.");
    }
}

/// <summary>
/// What a VP8 key frame tells a player and does not change the decoded picture (RFC 6386 sections 9.1, 9.2).
/// </summary>
internal sealed class Vp8KeyFrameHeader
{
    /// <summary>How much larger than coded the picture should be shown: 0 as coded, 1 by 5/4, 2 by 5/3, 3 by 2.</summary>
    public int HorizontalScale { get; init; }

    /// <inheritdoc cref="HorizontalScale"/>
    public int VerticalScale { get; init; }

    /// <summary>The colour space bit: false is the only defined one (BT.601); true is reserved.</summary>
    public bool ReservedColorSpace { get; init; }

    /// <summary>The clamping type: true promises a decoder that no value of the pictures ever needs clamping to 0 .. 255. This encoder does not check that.</summary>
    public bool NoClampingNeeded { get; init; }

    private static readonly (int Coded, int Shown)[] Scales = [(1, 1), (4, 5), (3, 5), (1, 2)];

    /// <summary>The size to show <paramref name="coded"/> pixels at with a scale (0 .. 3).</summary>
    internal static int Shown(int coded, int scale) => (int)((long)coded * Scales[scale].Shown / Scales[scale].Coded);

    /// <summary>The header that asks for <paramref name="shown"/> of pictures of <paramref name="width"/> x <paramref name="height"/>, coded as large as libvpx's scaling modes make them;
    /// null: they are as large, or VP8 has no such scale.</summary>
    internal static Vp8KeyFrameHeader? For(int width, int height, (int Width, int Height)? shown)
    {
        static int Of(int coded, int full) => System.Array.FindIndex(Scales, s => ((long)full * s.Coded + s.Shown - 1) / s.Shown == coded);
        if (shown is not var (w, h)) return null;
        int across = Of(width, w), down = Of(height, h);
        return across < 0 || down < 0 || across + down == 0 ? null : new() { HorizontalScale = across, VerticalScale = down };
    }

    internal void Check()
    {
        if (HorizontalScale is < 0 or > 3 || VerticalScale is < 0 or > 3) throw new ArgumentOutOfRangeException(nameof(HorizontalScale), "A VP8 key frame's scales are 0 .. 3.");
    }
}

/// <summary>VP8 inter frames on the accelerator (see the file header). Internal while the encoder grows (V1 .. V5).</summary>
internal sealed class Vp8InterFrameEncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<short>, int, int, int, int, int> _header = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<short>, int, int, int> _modes = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>> _countModes = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<short>, int> _modeProbs = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int> _firstPartition = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _frameHead = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int> _copyBytes = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int, int, int> _tokens = null!;
    private Action<Index1D, ArrayView<long>> _allIntra = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int> _loopFilter = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int> _rowSse = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _pick = null!;
    /// <summary>The loop filter levels tried per frame (0: off).</summary>
    private static readonly int[] FilterLevels = { 0, 4, 8, 12, 16, 20, 28, 36, 48, 63 };
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>,
        int, int, int> _residual = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int> _candidates = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        int, int, int, int> _codeCandidates = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>,
        int, int, int, int> _price = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        int, int, int, int> _commit = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int, int, int> _splitSearch = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
        int, int, int, int, int> _intraBlocks = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
        ArrayView<byte>, ArrayView<int>, int, int, int, int, int> _bPredSearch = null!;
    private readonly int _bPredLanes;
    private Action<Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>,
        int, int, int, int> _intraPrice = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
        int, int, int, int> _intraCommit = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<int>, int, int, int> _recon = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _zeroMv = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>,
        int, int, int, int, int, int> _refine = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _predict = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int> _downsample = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _fullPel = null!;
    private readonly PlanePadKernel _pad;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _tables;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _itab, _outLen, _levels, _cost, _counts;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<int>, int> _countTokens = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _chooseProbs = null!;
    private readonly Action<Index1D, ArrayView<byte>> _resetProbsKernel;
    // the next frame's coefficient probabilities start from the defaults (after SetReference: the key frame reset the decoder's)
    private bool _resetProbs = true;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _recs, _scratch, _out, _frames, _source, _stage, _half, _quarter;
    private int _p1At;
    private MemoryBuffer1D<int, Stride1D.Dense>? _mvs, _fullMvs, _meta, _searchArgs;
    private MemoryBuffer1D<short, Stride1D.Dense>? _coeffs, _decisions;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _trial;
    private MemoryBuffer1D<long, Stride1D.Dense>? _costs;
    private MemoryBuffer1D<int, Stride1D.Dense>? _q, _cands;
    private MemoryBuffer1D<int, Stride1D.Dense>? _lfMeta, _sums;
    private int _metaQ = -1;   // the quantizer index whose dequantizers _meta holds
    private int _width, _height, _mbCols, _mbRows, _halfW, _halfH, _quarterW, _quarterH;
    private long _frameBytes;
    // which of the frames in _frames LAST, golden and alt-ref are (several can be the same one); the frame being coded takes another
    private int _refSlot, _goldenSlot, _altSlot;
    private int _codedSlot;        // the frame coded last, a reference or not
    private const int FrameSlots = 4;
    private int _sinceGolden;      // inter frames since golden was refreshed
    /// <summary>Inter frames keep what <see cref="UndoFrame"/> needs (two small copies before each); off by default.</summary>
    internal bool KeepUndo { get; set; }
    // before the last inter frame: the probabilities with their flags and estimate, then the segment map sent last; and the fields. Null: nothing to undo
    private MemoryBuffer1D<byte, Stride1D.Dense>? _undoBytes;
    private (int Ref, int Golden, int Alt, int Coded, int SinceGolden, bool SegmentRestart, bool FilterRestart, bool ResetProbs)? _undo;
    private const int UndoProbs = Vp8InterEncodeKernels.TablesTotal - Vp8InterEncodeKernels.ProbsAt;
    private bool _hasReference;

    /// <summary>Intra macroblocks in inter frames (V2a; on by default).</summary>
    internal bool IntraMacroblocks = true;

    /// <summary>B_PRED among the intra choices (V2b; on by default). Read when the quantizer's factors are uploaded: set it before a frame of a new quantizer.</summary>
    internal bool BPredMacroblocks
    {
        get => _bPred;
        set { if (_bPred != value) { _bPred = value; _metaQ = -1; } }
    }
    private bool _bPred = true;

    /// <summary>SPLITMV among the inter choices (V4b; on by default). Read when the quantizer's factors are uploaded, as <see cref="BPredMacroblocks"/>.</summary>
    internal bool SplitMacroblocks
    {
        get => _split;
        set { if (_split != value) { _split = value; _metaQ = -1; } }
    }
    private bool _split = true;

    /// <summary>
    /// Golden and alt-ref references (V4c; on by default): golden is the key frame, then every <see cref="GoldenInterval"/>-th inter frame;
    /// alt-ref the golden frame before it. Off: every macroblock on LAST, golden and alt-ref stay the key frame.
    /// </summary>
    internal bool GoldenReferences = true;

    /// <summary>
    /// Inter frames update the probabilities of their intra modes and motion vectors where that saves bits (on by default). Off: the defaults stay,
    /// for the decoder and for the decisions' prices.
    /// </summary>
    internal bool ModeProbabilityUpdates = true;

    /// <summary>Inter frames from one golden refresh to the next (libvpx's one-pass default is 7).</summary>
    internal int GoldenInterval = 7;

    /// <summary>
    /// What the frames from the next one on do with the references and the probabilities, and whether they are shown. Null, the default: shown, the
    /// probabilities kept, the references by <see cref="GoldenReferences"/>.
    /// </summary>
    internal Vp8FrameOptions? Frame
    {
        get => _frame;
        set { value?.Check(); _frame = value; }
    }
    private Vp8FrameOptions? _frame;
    private static readonly Vp8FrameOptions PlainFrame = new(), GoldenFrame = new() { RefreshGolden = true, CopyToAltRef = Vp8ReferenceCopy.Other };

    /// <summary>What key frames tell a player (null, the default: nothing).</summary>
    internal Vp8KeyFrameHeader? KeyFrameHeader
    {
        get => _keyFrameHeader;
        set { value?.Check(); _keyFrameHeader = value; }
    }
    private Vp8KeyFrameHeader? _keyFrameHeader;
    // the probabilities before a frame that does not keep its own: the coefficients', then the modes' and vectors'
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _savedProbs;

    /// <summary>
    /// Segments of macroblocks with their own quantizer and loop filter level (V4d; null, the default: none). A new object is sent with the next
    /// frame; a <see cref="Vp8Segments.Map"/> whose bytes change is noticed by the frame itself.
    /// </summary>
    internal Vp8Segments? Segments
    {
        get => _segments;
        set { value?.Check(); _segments = value; _metaQ = -1; _segmentRestart = true; }
    }
    private Vp8Segments? _segments;
    /// <summary>Where the next frame's map starts in <see cref="Vp8Segments.Map"/>: clips with a map for each frame.</summary>
    internal int SegmentMapStart;
    private bool _segmentRestart = true;   // the next frame sends the segments' data and map: the decoder does not hold them
    private MemoryBuffer1D<byte, Stride1D.Dense>? _segmentMap;
    private MemoryBuffer1D<int, Stride1D.Dense>? _activity;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int> _segment = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int> _activityKernel = null!;
    private Action<Index1D, ArrayView<int>, int> _meanActivity = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, int> _activityMap = null!;

    /// <summary>The loop filter's settings (null, the default: the normal filter, sharpness 0, no deltas); a new object applies from the next frame on.</summary>
    internal Vp8FilterOptions? Filter
    {
        get => _filter;
        set { value?.Check(); _filter = value; _metaQ = -1; _filterRestart = true; }
    }
    private Vp8FilterOptions? _filter;
    private bool _filterRestart = true;   // the next frame sends the filter deltas: the decoder does not hold them

    /// <summary>
    /// The stream's version (0, the default, .. 3): the six-tap filter for vectors between pixels, or the bilinear one (1 .. 3), in version 3 with chroma
    /// vectors at full pixels. Versions 1 and 3 have the simple loop filter unless <see cref="Filter"/> says otherwise (as libvpx sets them up). Set it before a key frame.
    /// </summary>
    internal Vp8Version Version
    {
        get => _version;
        set { _version = CheckVersion(value); _metaQ = -1; }
    }
    private Vp8Version _version;
    private int Taps => _version == 0 ? Vp8FullIntTables.SixTap : Vp8FullIntTables.Bilinear;

    internal static Vp8Version CheckVersion(Vp8Version version)
        => (int)version is >= 0 and <= 3 ? version : throw new ArgumentOutOfRangeException(nameof(version), "VP8 streams have version 0, 1, 2 or 3.");

    /// <summary>What is added to the quantizer index by kind of coefficient.</summary>
    internal Vp8QuantizerDeltas QuantizerDeltas
    {
        get => _quantizerDeltas;
        set { value.Check(); _quantizerDeltas = value; _metaQ = -1; }
    }
    private Vp8QuantizerDeltas _quantizerDeltas;

    /// <summary>Whether the last frame sent a segment map (false: no segments, or the decoder keeps the one it has).</summary>
    public bool LastSegmentMapSent { get; private set; }

    /// <summary>
    /// The token partitions of a frame (V4e): 1, 2, 4 or 8, each written by its own thread here and read by one in a decoder; 0, the default: by the
    /// picture's size (<see cref="Log2Partitions"/>), because every partition costs a frame about seven bytes.
    /// </summary>
    internal int TokenPartitions
    {
        get => _tokenPartitions;
        set => _tokenPartitions = value is 0 or 1 or 2 or 4 or 8 ? value : throw new ArgumentOutOfRangeException(nameof(value), "VP8 frames have 1, 2, 4 or 8 token partitions (0: by size).");
    }
    private int _tokenPartitions;

    /// <summary>log2 of the token partitions: as asked, else 8 from 1280x720 on, 4 from 640x480 on, 1 under that.</summary>
    private int Log2Partitions()
    {
        int mbs = _mbCols * _mbRows;
        int parts = _tokenPartitions != 0 ? _tokenPartitions : mbs >= 3600 ? 8 : mbs >= 1200 ? 4 : 1;
        return System.Numerics.BitOperations.Log2((uint)parts);
    }

    /// <summary>The scratch bytes of each of 2^<paramref name="log2Parts"/> token partitions: its rows at their longest, a multiple of 256.</summary>
    private static int PartitionBytes(int mbCols, int mbRows, int log2Parts)
        => (TokenCapacity(((mbRows + (1 << log2Parts) - 1) >> log2Parts) * mbCols) + 255) & ~255;

    /// <summary>What a bit weighs against a sum of absolute differences in the vector searches: 2 .. 14 over the quantizers, as libvpx's sad_per_bit16lut.</summary>
    private static int SadPerBit(int qIndex) => 2 + Vp8Quantizer.Y1Ac(qIndex) / 13;

    /// <summary>The intra decision's lambda in inter frames as a divisor of the squared luma AC step (lambda = y1Ac^2 / IntraLambdaDivisor).</summary>
    internal int IntraLambdaDivisor = 16;

    /// <summary>
    /// Key frames' lambda divisor (every macroblock intra: lambda only picks the modes). Measured 2026-12-21 (CUDA, the V2c test):
    /// 16 cost 834x470 q70 striped 0.19 luma MAE against the DC-only key encoder for 40 % fewer bytes; 32 is fewer bytes AND less
    /// error everywhere (93179 B / MAE 5.55 vs 142296 / 5.89). Inter frames stay at 16: 32 there turns too many macroblocks intra
    /// (834x470: 350 intra, 9005 B vs 7449 inter only).
    /// </summary>
    internal int KeyLambdaDivisor = 32;
    private readonly int[] _y1Ac = new int[4];   // each segment's luma AC step

    /// <summary>The intra macroblocks the last inter frame coded.</summary>
    public int LastIntraMacroblocks { get; private set; }

    /// <summary>The SPLITMV macroblocks the last inter frame coded.</summary>
    public int LastSplitMacroblocks { get; private set; }

    /// <summary>Those of them on golden or alt-ref.</summary>
    public int LastOtherSplitMacroblocks { get; private set; }

    /// <summary>The macroblocks the last inter frame predicted from golden, and from alt-ref.</summary>
    public int LastGoldenMacroblocks { get; private set; }

    /// <inheritdoc cref="LastGoldenMacroblocks"/>
    public int LastAltRefMacroblocks { get; private set; }

    /// <summary>The loop filter level the last inter frame chose (0: none).</summary>
    public int LastFilterLevel { get; private set; }

    /// <summary>An encoder on <paramref name="accelerator"/>. Its kernels load with the first frame, or in <see cref="WarmUpAsync"/>.</summary>
    public Vp8InterFrameEncoderGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _levels = accelerator.Allocate1D(FilterLevels);
        // a power of two that holds a step's tries, side by side on a GPU. The CPU backends run whole groups on their threads: there one lane does
        // every try without waiting for others (Wasm with 32 lanes: 1.2 to 1.5 times the encoder's time before the split)
        _bPredLanes = accelerator.AcceleratorType is AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity ? 1 : 32;
        while (_bPredLanes > accelerator.MaxNumThreadsPerGroup) _bPredLanes >>= 1;
        _pad = new PlanePadKernel(accelerator);
        // the decoder's tables, the block coder's constants, the frame's coefficient probabilities (the defaults to start) and their
        // update flags (Vp8InterEncodeKernels.ProbsAt / FlagsAt): one buffer, the kernels' binding counts stay
        var full = Vp8FullTables.Build();
        var tables = new byte[Vp8InterEncodeKernels.TablesTotal];
        Array.Copy(full, tables, full.Length);
        var consts = Vp8CoefBlockEncoderGpu.BuildConstsBuffer();
        Array.Copy(consts, 0, tables, Vp8FullTables.Total, consts.Length);
        Array.Copy(full, Vp8FullTables.DefaultCoef, tables, Vp8InterEncodeKernels.ProbsAt, 1056);
        Array.Copy(full, Vp8FullTables.DefaultCoef, tables, Vp8InterEncodeKernels.EstAt, 1056);
        _tables = accelerator.Allocate1D(tables);
        _savedProbs = accelerator.Allocate1D<byte>(1056 + Vp8InterEncodeKernels.ModeSlots);
        // vp8_prob_cost: a bool of probability p / 256 costs -log2(p / 256) bits, in 1/256 bits
        var cost = new int[256];
        for (int p = 1; p < 256; p++) cost[p] = (int)Math.Round(-Math.Log2(p / 256.0) * 256);
        _cost = accelerator.Allocate1D(cost);
        _counts = accelerator.Allocate1D<int>(Vp8InterEncodeKernels.CountsTotal);
        _resetProbsKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>>(Vp8InterEncodeKernels.ResetProbsKernel);
        _itab = accelerator.Allocate1D(Vp8FullIntTables.Build());
        _outLen = accelerator.Allocate1D<int>(Vp8InterEncodeKernels.OutLenInts);
    }

    private Task? _kernelsLoad;

    /// <summary>Loads the kernels ahead of the first frame (nothing to do once they are loaded).</summary>
    public Task WarmUpAsync() => EnsureKernelsAsync();

    /// <summary>
    /// Loads the kernels once, started together: the browser builds their pipelines side by side. (Not here: what
    /// <see cref="SetReference"/> launches, loaded by the constructor.)
    /// </summary>
    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = LoadKernelsAsync();
        return _kernelsLoad;
    }

    private Task LoadKernelsAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => _header = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<short>, int, int, int, int, int>(Vp8InterEncodeKernels.HeaderKernel),
            async () => _modes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<short>,
                int, int, int>(Vp8InterEncodeKernels.ModesKernel),
            async () => _countModes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>>(Vp8InterEncodeKernels.CountModesKernel),
            async () => _modeProbs = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<short>, int>(Vp8InterEncodeKernels.ModeProbsKernel),
            async () => _firstPartition = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int>(Vp8InterEncodeKernels.FirstPartitionKernel),
            async () => _frameHead = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(Vp8InterEncodeKernels.FrameHeadKernel),
            async () => _copyBytes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int>(Vp8InterEncodeKernels.CopyBytesKernel),
            async () => _tokens = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>,
                int, int, int, int, int, int, int, int>(Vp8InterEncodeKernels.TokenKernel),
            async () => _allIntra = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>>(Vp8InterEncodeKernels.AllIntraKernel),
            async () => _loopFilter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
                ArrayView<int>, int, int>(Vp8FullLoopFilterKernel.LoopFilterKernel),
            async () => _rowSse = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int>(Vp8InterEncodeKernels.RowSseKernel),
            async () => _pick = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8InterEncodeKernels.PickLevelKernel),
            async () => _segment = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int>(Vp8InterEncodeKernels.SegmentKernel),
            async () => _activityKernel = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int>(Vp8InterEncodeKernels.ActivityKernel),
            async () => _meanActivity = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(Vp8InterEncodeKernels.MeanActivityKernel),
            async () => _activityMap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, int>(Vp8InterEncodeKernels.ActivityMapKernel),
            async () => _residual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>,
                ArrayView<long>, ArrayView<int>, int, int, int>(Vp8InterEncodeKernels.ResidualKernel),
            async () => _splitSearch = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int, int, int>(Vp8InterEncodeKernels.SplitSearchKernel),
            async () => _candidates = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int>(Vp8InterEncodeKernels.CandidateKernel),
            async () => _codeCandidates = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, int, int, int, int>(Vp8InterEncodeKernels.CodeCandidateKernel),
            async () => _price = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
                ArrayView<byte>, ArrayView<int>, int, int, int, int>(Vp8InterEncodeKernels.PriceKernel),
            async () => _commit = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<long>,
                ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(Vp8InterEncodeKernels.CommitKernel),
            async () => _intraBlocks = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>,
                ArrayView<int>, int, int, int, int, int>(Vp8InterEncodeKernels.IntraBlockKernel),
            async () =>
            {
                // explicitly grouped: loaded for the group size it is launched with, or its first launch would build another pipeline
                var group = new KernelSpecialization(_bPredLanes, null);
                await Task.Yield();
                _bPredSearch = a.LoadStreamKernel<ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
                    ArrayView<byte>, ArrayView<int>, int, int, int, int, int>(Vp8InterEncodeKernels.BPredKernel, group);
                if (a is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web)
                    await web.PrecompileAsync(new Action<ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
                    ArrayView<byte>, ArrayView<int>, int, int, int, int, int>(Vp8InterEncodeKernels.BPredKernel), group);
            },
            async () => _intraPrice = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>,
                ArrayView<byte>, ArrayView<int>, int, int, int, int>(Vp8InterEncodeKernels.IntraPriceKernel),
            async () => _intraCommit = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<byte>, ArrayView<int>, ArrayView<long>, ArrayView<int>,
                ArrayView<int>, int, int, int, int>(Vp8InterEncodeKernels.IntraCommitKernel),
            async () => _recon = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<short>,
                ArrayView<int>, int, int, int>(Vp8FullReconKernel.ReconKernel),
            async () => _zeroMv = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(Vp8InterEncodeKernels.ZeroMvKernel),
            async () => _refine = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<byte>,
                ArrayView<int>, int, int, int, int, int, int>(Vp8InterEncodeKernels.RefineKernel),
            async () => _predict = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                int, int, int, int>(Vp8FullInterKernel.InterPredictKernel),
            async () => _downsample = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int>(Vp9MotionSearchKernels.DownsampleKernel),
            async () => _fullPel = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
                ArrayView<int>, ArrayView<int>>(Vp9MotionSearchKernels.FullPelKernel),
            async () => _countTokens = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<short>, ArrayView<int>, int>(Vp8InterEncodeKernels.CountTokensKernel),
            async () => _chooseProbs = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(Vp8InterEncodeKernels.ChooseProbsKernel));
    }

    /// <summary>
    /// The largest inter frame this encoder writes for a <paramref name="width"/> x <paramref name="height"/> picture: the frame
    /// tag, the header (its 1056 coefficient update flags and the rest), every macroblock's mode info at its longest (two 11-bit
    /// vector components and the mode bits), the token partition.
    /// </summary>
    public static int GetMaxEncodedSize(int width, int height)
    {
        int mbs = ((width + 15) >> 4) * ((height + 15) >> 4);
        return 10 + FirstPartitionCapacity(mbs) + TokenCapacity(mbs);
    }

    // the header: 1056 update flags and values of up to 2 bytes each, the rest; a macroblock at its longest: SPLITMV in sixteen partitions,
    // each three sub_mv_ref bits and two long vector components (a bool costs at most 8 bits, on the default tables 13 bytes a
    // partition), longer than B_PRED's sixteen modes. The token partition follows in the same buffer: too small a bound here and
    // it would be written over the header's end
    private static int FirstPartitionCapacity(int mbs) => 4096 + mbs * 240;
    // a coded macroblock: 25 blocks of 16 tokens, the longest (DCT_CAT6) under 3 bytes each; the rest: up to eight partitions' ends and sizes
    private static int TokenCapacity(int mbs) => 256 + mbs * 25 * 16 * 3;

    /// <summary>
    /// The reference for the next inter frame: the reconstruction of the key frame <paramref name="key"/> encoded last (before
    /// cropping), which is what a decoder holds after it.
    /// </summary>
    public void SetReference(Vp8KeyframeEncoderGpu key)
    {
        int workW = key.ReconWorkWidth, workH = key.ReconWorkHeight;
        if (workW <= 0) throw new InvalidOperationException("The key frame encoder has not encoded a frame.");
        if (_frames == null || workW != _mbCols * 16 || workH != _mbRows * 16)
            throw new InvalidOperationException("Call SetReference after Prepare: encode the inter frames at the key frame's size (EncodeFrameAsync prepares).");
        SetAllReferences(_refSlot);
        _segmentRestart = _filterRestart = true;   // another encoder's key frame: the decoder has no segments and filter deltas of ours
        long refAt = _refSlot * _frameBytes;
        var f = _frames.View;
        _pad.Run(key.ReconYView, 0, workW, workW, workH, f.SubView(refAt, (long)workW * workH), workW, workH);
        _pad.Run(key.ReconUView, 0, workW / 2, workW / 2, workH / 2, f.SubView(refAt + Vp8FrameLayout.UOffset(_mbCols, _mbRows), (long)workW / 2 * (workH / 2)), workW / 2, workH / 2);
        _pad.Run(key.ReconVView, 0, workW / 2, workW / 2, workH / 2, f.SubView(refAt + Vp8FrameLayout.VOffset(_mbCols, _mbRows), (long)workW / 2 * (workH / 2)), workW / 2, workH / 2);
        _hasReference = true;
        ResetProbabilities();
    }

    /// <summary>What a key frame leaves: LAST, golden and alt-ref are all the frame in <paramref name="slot"/>.</summary>
    private void SetAllReferences(int slot)
    {
        _refSlot = _goldenSlot = _altSlot = _codedSlot = slot;
        _sinceGolden = 0;
        _undo = null;
    }

    /// <summary>A slot of _frames that holds no reference.</summary>
    private int FreeSlot()
    {
        for (int s = 0; s < FrameSlots; s++)
            if (s != _refSlot && s != _goldenSlot && s != _altSlot) return s;
        throw new InvalidOperationException("No free frame slot.");   // three references and one more: never
    }

    /// <summary>
    /// The probabilities back to the defaults (the decoder's after a key frame): the coefficients' base and estimate, the modes' and vectors', on the
    /// accelerator, before any decision of the next frame reads them (so a stream never depends on what the encoder coded before).
    /// </summary>
    private void ResetProbabilities()
    {
        _resetProbsKernel(new Index1D(1056), _tables.View);
        _resetProbs = true;
    }

    /// <summary>
    /// Readies the encoder for <paramref name="width"/> x <paramref name="height"/> frames (buffers kept while the size stays).
    /// Call before <see cref="SetReference"/>.
    /// </summary>
    public void Prepare(int width, int height)
    {
        if (width < 1 || height < 1 || width > 16383 || height > 16383) throw new ArgumentOutOfRangeException(nameof(width), "VP8 pictures are 1 .. 16383 pixels a side.");
        if (_recs != null && width == _width && height == _height) return;
        Release();
        _width = width; _height = height;
        _mbCols = (width + 15) >> 4; _mbRows = (height + 15) >> 4;
        int mbs = _mbCols * _mbRows, w = _mbCols * 16, h = _mbRows * 16;
        _frameBytes = Vp8FrameLayout.FrameBytes(_mbCols, _mbRows);
        _recs = _acc.Allocate1D<byte>((long)mbs * (Vp8MbRecord.Size + 1));   // the records, then the segment map sent last
        _recs.View.MemSetToZero();
        _segmentMap = _acc.Allocate1D<byte>(mbs);
        _activity = _acc.Allocate1D<int>(mbs + 1L);
        _segmentRestart = true;
        _mvs = _acc.Allocate1D<int>((long)mbs * (Vp8MvRecord.Stride + Vp8InterEncodeKernels.SplitStride + Vp8InterEncodeKernels.ReferenceStride));   // the records, the split search's vectors, the other references'
        _fullMvs = _acc.Allocate1D<int>(mbs);
        // a diagonal has at most a row count of macroblocks. The frame's levels, the intra trials' for each of them, the inter candidates'
        const int candidates = Vp8InterEncodeKernels.Candidate.Count;
        _coeffs = _acc.Allocate1D<short>(((long)mbs + (long)_mbRows * candidates) * Vp8FullTokenKernel.CoeffsPerMb + (_mbRows + 1L) * Vp8InterEncodeKernels.IntraScratch);
        // the macroblocks' costs, then a diagonal's inter candidates', then its intra trials'; the same two in _cands
        _costs = _acc.Allocate1D<long>(Vp8InterEncodeKernels.IntraTrial.LongsAt(_mbCols, _mbRows, _mbRows));
        _cands = _acc.Allocate1D<int>(Vp8InterEncodeKernels.IntraTrial.IntsAt(_mbRows, _mbRows));
        _q = _acc.Allocate1D<int>(Vp8InterEncodeKernels.QArg.Count);
        _trial = _acc.Allocate1D<byte>(_frameBytes);
        _sums = _acc.Allocate1D<int>((long)FilterLevels.Length * SseRows);
        _p1At = (FirstPartitionCapacity(mbs) + 255) & ~255;
        long tokenBytes = 0;   // whichever partition count a frame has
        for (int log2 = 0; log2 <= 3; log2++) tokenBytes = Math.Max(tokenBytes, (long)PartitionBytes(_mbCols, _mbRows, log2) << log2);
        _scratch = _acc.Allocate1D<byte>(_p1At + tokenBytes);
        _decisions = _acc.Allocate1D<short>(Vp8DecisionList.Length(mbs));
        _out = _acc.Allocate1D<byte>(GetMaxEncodedSize(width, height));
        _frames = _acc.Allocate1D<byte>(FrameSlots * _frameBytes);
        _frames.View.MemSetToZero();
        _source = _acc.Allocate1D<byte>(_frameBytes);
        _stage = _acc.Allocate1D<byte>((long)width * height + 2L * ((width + 1) >> 1) * ((height + 1) >> 1));
        _halfW = (w + 1) >> 1; _halfH = (h + 1) >> 1;
        _quarterW = (_halfW + 1) >> 1; _quarterH = (_halfH + 1) >> 1;
        _half = _acc.Allocate1D<byte>(2L * _halfW * _halfH);
        _quarter = _acc.Allocate1D<byte>(2L * _quarterW * _quarterH);
        // the prediction kernel's meta block: the macroblock grid, no error (the rest: EnsureDequantizers)
        var meta = new int[Vp8FullMeta.Size];
        meta[Vp8FullMeta.MbCols] = _mbCols; meta[Vp8FullMeta.MbRows] = _mbRows;
        _meta = _acc.Allocate1D(meta);
        _lfMeta = _acc.Allocate1D(meta);   // the trial filter's: as the frame's, its level per candidate
        _metaQ = -1;
        SetAllReferences(0);
        _hasReference = false;
        ResetProbabilities();   // a new stream: also where another encoder makes its key frame
    }

    /// <summary>
    /// An inter frame that shows its reference again (every macroblock ZEROMV on the last frame, no coefficients), for a
    /// <paramref name="width"/> x <paramref name="height"/> stream at quantizer index <paramref name="qIndex"/> (0 .. 127; it
    /// only sets the frame's quantizer: nothing is quantized).
    /// </summary>
    public async Task<byte[]> EncodeRepeatFrameAsync(int width, int height, int qIndex)
    {
        if (qIndex < 0 || qIndex > 127) throw new ArgumentOutOfRangeException(nameof(qIndex), "VP8 quantizer indices are 0 .. 127.");
        Prepare(width, height);
        await EnsureKernelsAsync();
        _zeroMv(new Index1D(_mbCols * _mbRows), _recs!.View, _mvs!.View);
        EnsureDequantizers(qIndex);
        StartFrame(PlainFrame);
        // no segments either: the next frame that has them sends them again
        SetSegmentHeader(enabled: false);
        _segmentRestart = true;
        _meta!.View.SubView(Vp8InterEncodeKernels.MetaFilterRestart, 1).CopyFromCPU(new[] { 0 });
        // no loop filter: the decoder must show the reference as it is (filtering it again would change it)
        _meta.View.SubView(Vp8FullMeta.FilterLevel, 1).CopyFromCPU(new[] { 0 });
        return await WriteFrameAsync(qIndex, PlainFrame);
    }

    /// <summary>
    /// An inter frame of the host planes <paramref name="y"/>, <paramref name="u"/>, <paramref name="v"/> (tight, I420) predicted
    /// from the reference (<see cref="SetReference"/> or <see cref="EncodeKeyFrameAsync(ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, int, int, int)"/>, then each frame this encoder made). Its
    /// reconstruction becomes the next frame's reference.
    /// </summary>
    public async Task<byte[]> EncodeFrameAsync(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int qIndex)
    {
        CheckFrame(width, height, qIndex, inter: true);
        await EnsureKernelsAsync();
        int length = await EncodeInterAsync(UploadSource(y, u, v, width, height), qIndex, _out!.View);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// <see cref="EncodeFrameAsync(ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, int, int, int)"/> of planes on the
    /// accelerator (tight I420: width x height luma, half-size chroma) into <paramref name="output"/> (at least
    /// <see cref="GetMaxEncodedSize"/> bytes); returns the frame's length. No picture data crosses to the host.
    /// </summary>
    public async Task<int> EncodeFrameAsync(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        CheckFrame(width, height, qIndex, inter: true);
        if (output.Length < GetMaxEncodedSize(width, height)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        await EnsureKernelsAsync();
        return await EncodeInterAsync(PadSource(y, u, v, width, height), qIndex, output);
    }

    /// <summary>The checks of every entry point; prepares the buffers for the size.</summary>
    private void CheckFrame(int width, int height, int qIndex, bool inter)
    {
        if (qIndex < 0 || qIndex > 127) throw new ArgumentOutOfRangeException(nameof(qIndex), "VP8 quantizer indices are 0 .. 127.");
        Prepare(width, height);
        if (inter && !_hasReference) throw new InvalidOperationException("No reference: call SetReference with the key frame encoder, or EncodeKeyFrameAsync, first.");
    }

    /// <summary>
    /// The motion search on the frame in <paramref name="slot"/>, as <paramref name="reference"/> 0 LAST (it writes the macroblocks' records), 1 golden,
    /// 2 alt-ref: its luma's pyramid (the source's is there), coarse to fine, then half / quarter pixels on the decoder's prediction.
    /// </summary>
    private async Task SearchReferenceAsync(ArrayView1D<byte, Stride1D.Dense> src, int slot, int reference, int lengthCost, LaunchPacer pacer)
    {
        int w = _mbCols * 16, h = _mbRows * 16, mbs = _mbCols * _mbRows;
        int half = _halfW * _halfH, quarter = _quarterW * _quarterH;
        long at = slot * _frameBytes;
        var luma = _frames!.View.SubView(at, (long)w * h);
        _downsample(new Index1D(half), luma, _half!.View, 0, w, w, h, half, _halfW);
        _downsample(new Index1D(quarter), _half.View, _quarter!.View, half, _halfW, _halfW, _halfH, quarter, _quarterW);
        _fullPel(new Index1D(mbs), _quarter.View, _half.View, src, luma, _searchArgs!.View, _fullMvs!.View);
        await pacer.LaunchedAsync();
        _refine(new Index1D(mbs), _frames.View, _itab.View, src, _fullMvs.View, _recs!.View, _mvs!.View, (int)at, _mbCols, _mbRows, lengthCost, reference, Taps);
        await pacer.LaunchedAsync();
    }

    /// <summary>The inter frame of the padded source <paramref name="src"/> into <paramref name="output"/>; its length.</summary>
    private async Task<int> EncodeInterAsync(ArrayView1D<byte, Stride1D.Dense> src, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        int w = _mbCols * 16, h = _mbRows * 16;
        _undo = null;
        (int, int, int, int, int, bool, bool, bool)? before = null;
        if (KeepUndo)
        {
            int mbs = _mbCols * _mbRows;
            _undoBytes ??= _acc.Allocate1D<byte>(UndoProbs + (long)mbs);
            _copyBytes(new Index1D(UndoProbs), _tables.View, _undoBytes.View, Vp8InterEncodeKernels.ProbsAt, 0);
            _copyBytes(new Index1D(mbs), _recs!.View, _undoBytes.View, mbs * Vp8MbRecord.Size, UndoProbs);
            before = (_refSlot, _goldenSlot, _altSlot, _codedSlot, _sinceGolden, _segmentRestart, _filterRestart, _resetProbs);
        }

        // motion search: the pyramid of source and reference luma (each level: source, then reference), coarse to fine
        EnsureSearchArgs(qIndex);
        long refAt = _refSlot * _frameBytes;
        int half = _halfW * _halfH, quarter = _quarterW * _quarterH;
        _downsample(new Index1D(half), src, _half!.View, 0, w, w, h, 0, _halfW);
        _downsample(new Index1D(quarter), _half.View, _quarter!.View, 0, _halfW, _halfW, _halfH, 0, _quarterW);
        int lengthCost = 1 + Vp8Quantizer.Y1Ac(qIndex) / 32;
        // golden and alt-ref where they are another picture than LAST (and than each other)
        bool golden = GoldenReferences && _goldenSlot != _refSlot, alt = GoldenReferences && _altSlot != _refSlot && _altSlot != _goldenSlot;
        // launches over the whole picture: a submission each
        var searchPacer = new LaunchPacer(_acc, flushEvery: 1, waitEvery: 4);
        int goldenAt = golden ? (int)(_goldenSlot * _frameBytes) : -1, altAt = alt ? (int)(_altSlot * _frameBytes) : -1;
        if (golden) await SearchReferenceAsync(src, _goldenSlot, 1, lengthCost, searchPacer);
        if (alt) await SearchReferenceAsync(src, _altSlot, 2, lengthCost, searchPacer);
        await SearchReferenceAsync(src, _refSlot, 0, lengthCost, searchPacer);
        if (SplitMacroblocks)
            for (int sub = 0; sub < 2; sub++)   // the 8x8 quadrants, then the 4x4 sub-blocks from their vectors
            {
                _splitSearch(new Index1D(_mbCols * _mbRows * (sub == 0 ? 4 : 16)), _frames!.View, _itab.View, src, _mvs!.View, (int)refAt, goldenAt, altAt, _mbCols, _mbRows,
                    SadPerBit(qIndex), sub, Taps);
                await searchPacer.LaunchedAsync();
            }

        // the decoder's prediction into the other frame (it becomes the reference), then the residual against it
        EnsureDequantizers(qIndex);
        SetKeyFrame(false);
        PlaceSegments(src, keyFrame: false);
        int curSlot = FreeSlot();
        int curAt = (int)(curSlot * _frameBytes);
        _predict(new Index1D((int)(Vp8FrameLayout.LumaSize(_mbCols, _mbRows) + 2 * Vp8FrameLayout.ChromaSize(_mbCols, _mbRows))),
            _frames!.View, _recs!.View, _mvs!.View, _meta!.View, _itab.View, curAt, (int)refAt, (int)refAt, (int)refAt);
        // the residual, then the decisions' token prices: the probabilities this residual chooses (an estimate; the final ones follow
        // the intra decisions)
        _residual(new Index1D(_mbCols * _mbRows), _frames.View, src, _coeffs!.View, _recs.View, _costs!.View, _q!.View, curAt, _mbCols, _mbRows);
        ChooseProbabilities(reset: false, estimate: true);
        // diagonal by diagonal: the inter choice, the intra choice, the decoder's own reconstruction
        var cur = _frames.View.SubView(curAt, _frameBytes);
        _q.View.SubView(Vp8InterEncodeKernels.QArg.CurBase, 2).CopyFromCPU(new[] { curAt, (int)refAt });
        _q.View.SubView(Vp8InterEncodeKernels.QArg.GoldenBase, 2).CopyFromCPU(new[] { goldenAt, altAt });
        var frame = _frame ?? (GoldenReferences && ++_sinceGolden >= GoldenInterval ? GoldenFrame : PlainFrame);
        StartFrame(frame);
        await WavePassesAsync(src, cur, curAt, inter: true);
        int length = await FinishFrameAsync(src, cur, curSlot, qIndex, keyFrame: false, frame, output);
        // as the decoder (libvpx swap_frame_buffers): the copies, then this frame
        int last = _refSlot, golden0 = _goldenSlot, alt0 = _altSlot;
        if (frame.CopyToAltRef != Vp8ReferenceCopy.None) _altSlot = frame.CopyToAltRef == Vp8ReferenceCopy.Last ? last : golden0;
        if (frame.CopyToGolden != Vp8ReferenceCopy.None) _goldenSlot = frame.CopyToGolden == Vp8ReferenceCopy.Last ? last : alt0;
        if (frame.RefreshGolden) { _goldenSlot = curSlot; _sinceGolden = 0; }
        if (frame.RefreshAltRef) _altSlot = curSlot;
        if (frame.RefreshLast) _refSlot = curSlot;
        _undo = before;
        return length;
    }

    /// <summary>
    /// Forgets the last inter frame (<see cref="KeepUndo"/>): the next one is coded from the references, the probabilities and the segment map that one
    /// was coded from. Once per frame; not for a key frame, which can be coded again as it is.
    /// </summary>
    internal void UndoFrame()
    {
        if (_undo is not { } undo) throw new InvalidOperationException("No inter frame to undo (KeepUndo).");
        _undo = null;
        // the frame's own slot was free: what the references hold is untouched
        (_refSlot, _goldenSlot, _altSlot, _codedSlot, _sinceGolden, _segmentRestart, _filterRestart, _resetProbs) = undo;
        int mbs = _mbCols * _mbRows;
        _copyBytes(new Index1D(UndoProbs), _undoBytes!.View, _tables.View, 0, Vp8InterEncodeKernels.ProbsAt);
        _copyBytes(new Index1D(mbs), _undoBytes.View, _recs!.View, UndoProbs, mbs * Vp8MbRecord.Size);
    }

    /// <summary>Each macroblock's segment into its record: the caller's map, or one by the activity of the source <paramref name="src"/>; the header's segment fields.</summary>
    private void PlaceSegments(ArrayView1D<byte, Stride1D.Dense> src, bool keyFrame)
    {
        var segments = _segments;
        if (segments == null) { SetSegmentHeader(enabled: false); return; }
        int mbs = _mbCols * _mbRows;
        ArrayView<byte> map;
        int mapStart = 0;
        if (segments.Map is { } given)
        {
            mapStart = SegmentMapStart;
            if (given.Length < (long)mapStart + mbs) throw new ArgumentException($"The segment map has {given.Length} bytes; this picture's {mbs} macroblocks start at {mapStart}.");
            map = given;
        }
        else
        {
            _activityKernel(new Index1D(mbs), src, _activity!.View, _mbCols);
            _meanActivity(new Index1D(1), _activity.View, mbs);
            _activityMap(new Index1D(mbs), _activity.View, _segmentMap!.View, mbs);
            map = _segmentMap.View;
        }
        _segment(new Index1D(mbs), _recs!.View, map, mapStart);
        SetSegmentHeader(enabled: true, restart: keyFrame || _segmentRestart);
        _segmentRestart = false;
    }

    /// <summary>The meta block's segment switches: on or off for this frame, and whether it sends the segments' data and map anew.</summary>
    private void SetSegmentHeader(bool enabled, bool restart = false)
    {
        var on = new[] { enabled ? 1 : 0 };
        _meta!.View.SubView(Vp8FullMeta.SegEnabled, 1).CopyFromCPU(on);
        _lfMeta!.View.SubView(Vp8FullMeta.SegEnabled, 1).CopyFromCPU(on);
        _meta.View.SubView(Vp8InterEncodeKernels.MetaSegmentRestart, 1).CopyFromCPU(new[] { enabled && restart ? 1 : 0 });
    }

    /// <summary>The header's fields of <paramref name="frame"/>, and of a key frame what it tells a player; the sign biases for the decisions. After EnsureDequantizers.</summary>
    private void StartFrame(Vp8FrameOptions frame)
    {
        static int Bit(bool b) => b ? 1 : 0;
        int signGolden = Bit(frame.GoldenSignBias), signAlt = Bit(frame.AltRefSignBias);
        // SignBiasGolden, SignBiasAlt, RefreshGolden, RefreshAlt, CopyToGolden, CopyToAlt, RefreshLast, RefreshEntropy
        _meta!.View.SubView(Vp8FullMeta.SignBiasGolden, 8).CopyFromCPU(new[] { signGolden, signAlt, Bit(frame.RefreshGolden), Bit(frame.RefreshAltRef),
            (int)frame.CopyToGolden, (int)frame.CopyToAltRef, Bit(frame.RefreshLast), Bit(frame.KeepProbabilities) });
        var key = _keyFrameHeader;
        _meta.View.SubView(Vp8InterEncodeKernels.MetaShow, 3).CopyFromCPU(new[] { Bit(frame.Show),   // MetaShow, MetaKeyBits, MetaScale
            key == null ? 0 : Bit(key.ReservedColorSpace) | Bit(key.NoClampingNeeded) << 1, key == null ? 0 : key.HorizontalScale | key.VerticalScale << 2 });
        _q!.View.SubView(Vp8InterEncodeKernels.QArg.SignBias, 1).CopyFromCPU(new[] { signGolden | signAlt << 1 });
    }

    /// <summary>
    /// A key frame of the host planes (tight, I420): every macroblock intra, each in its best 16x16 or B_PRED and chroma mode by
    /// rate-distortion on the decoder's own predictors (IntraCommitKernel, every inter cost "infinite"), the loop filter, the key frame
    /// syntax (start code, size, kf mode trees with the sub-block mode contexts). Its reconstruction is the next inter frame's
    /// reference: no Vp8KeyframeEncoderGpu needed.
    /// </summary>
    public async Task<byte[]> EncodeKeyFrameAsync(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int qIndex)
    {
        CheckFrame(width, height, qIndex, inter: false);
        await EnsureKernelsAsync();
        int length = await EncodeKeyAsync(UploadSource(y, u, v, width, height), qIndex, _out!.View);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// <see cref="EncodeKeyFrameAsync(ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, ReadOnlyMemory{byte}, int, int, int)"/> of planes on
    /// the accelerator (tight I420) into <paramref name="output"/> (at least <see cref="GetMaxEncodedSize"/> bytes); returns its length.
    /// </summary>
    public async Task<int> EncodeKeyFrameAsync(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        CheckFrame(width, height, qIndex, inter: false);
        if (output.Length < GetMaxEncodedSize(width, height)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        await EnsureKernelsAsync();
        return await EncodeKeyAsync(PadSource(y, u, v, width, height), qIndex, output);
    }

    /// <summary>The key frame of the padded source <paramref name="src"/> into <paramref name="output"/>; its length.</summary>
    private async Task<int> EncodeKeyAsync(ArrayView1D<byte, Stride1D.Dense> src, int qIndex, ArrayView1D<byte, Stride1D.Dense> output)
    {
        ResetProbabilities();
        EnsureDequantizers(qIndex);
        SetKeyFrame(true);
        int curSlot = FreeSlot();
        int curAt = (int)(curSlot * _frameBytes);
        var cur = _frames!.View.SubView(curAt, _frameBytes);
        _recs!.View.MemSetToZero();
        _mvs!.View.MemSetToZero();
        PlaceSegments(src, keyFrame: true);
        _allIntra(new Index1D(_mbCols * _mbRows), _costs!.View);
        var frame = _frame ?? PlainFrame;
        StartFrame(frame);
        await WavePassesAsync(src, cur, curAt, inter: false);
        int length = await FinishFrameAsync(src, cur, curSlot, qIndex, keyFrame: true, frame, output);
        SetAllReferences(curSlot);
        _hasReference = true;
        return length;
    }

    /// <summary>The host planes uploaded once each (a terminal host source) and padded to the macroblock grid in _source.</summary>
    private ArrayView1D<byte, Stride1D.Dense> UploadSource(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height)
    {
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        if (y.Length < width * height || u.Length < cw * ch || v.Length < cw * ch) throw new ArgumentException("A plane is too short.");
        int yLen = width * height, cLen = cw * ch;
        var stage = _stage!.View;
        DeviceTransfer.Upload(stage.SubView(0, yLen), y.Span.Slice(0, yLen));
        DeviceTransfer.Upload(stage.SubView(yLen, cLen), u.Span.Slice(0, cLen));
        DeviceTransfer.Upload(stage.SubView(yLen + cLen, cLen), v.Span.Slice(0, cLen));
        return PadSource(stage.SubView(0, yLen), stage.SubView(yLen, cLen), stage.SubView(yLen + cLen, cLen), width, height);
    }

    /// <summary>Tight I420 planes on the accelerator padded to the macroblock grid in _source (Vp8FrameLayout); returns it.</summary>
    private ArrayView1D<byte, Stride1D.Dense> PadSource(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height)
    {
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        if (y.Length < (long)width * height || u.Length < (long)cw * ch || v.Length < (long)cw * ch) throw new ArgumentException("A plane is too short.");
        int w = _mbCols * 16, h = _mbRows * 16;
        var src = _source!.View;
        _pad.Run(y, 0, width, width, height, src.SubView(0, (long)w * h), w, h);
        _pad.Run(u, 0, cw, cw, ch, src.SubView(Vp8FrameLayout.UOffset(_mbCols, _mbRows), (long)w / 2 * (h / 2)), w / 2, h / 2);
        _pad.Run(v, 0, cw, cw, ch, src.SubView(Vp8FrameLayout.VOffset(_mbCols, _mbRows), (long)w / 2 * (h / 2)), w / 2, h / 2);
        return src;
    }

    /// <summary>
    /// The macroblocks' decisions and reconstruction, diagonal by diagonal (each sees its left, above and above-right neighbours
    /// finished): in an inter frame the inter choice (four launches: CandidateKernel ..), then the intra choice against its cost (IntraBlockKernel ..), then the decoder's inter and
    /// intra passes on that diagonal.
    /// </summary>
    private async Task WavePassesAsync(ArrayView1D<byte, Stride1D.Dense> src, ArrayView1D<byte, Stride1D.Dense> cur, int curAt, bool inter)
    {
        var pacer = WavePacer();
        long lumaBytes = Vp8FrameLayout.LumaSize(_mbCols, _mbRows), chromaBytes = Vp8FrameLayout.ChromaSize(_mbCols, _mbRows);
        long uAt = Vp8FrameLayout.UOffset(_mbCols, _mbRows), vAt = Vp8FrameLayout.VOffset(_mbCols, _mbRows);
        int diagonals = _mbCols + Vp8FullMeta.WaveRowWeight * (_mbRows - 1);
        for (int d = 0; d < diagonals; d++)
        {
            Vp8FullKeyframeDecoderGpu.GetWaveRows(d, _mbCols, _mbRows, out int rowLo, out int count);
            if (count <= 0) continue;
            if (inter)
            {
                const int candidates = Vp8InterEncodeKernels.Candidate.Count;
                _candidates(new Index1D(count * 3), _frames!.View, src, _coeffs!.View, _recs!.View, _mvs!.View, _cands!.View, _q!.View, _tables.View, _cost.View, _itab.View,
                    _mbCols, _mbRows, d, rowLo);
                await pacer.LaunchedAsync();
                _codeCandidates(new Index1D(count * candidates * 24), _frames.View, src, _coeffs.View, _recs.View, _cands.View, _q.View, _itab.View, _mbCols, _mbRows, d, rowLo);
                await pacer.LaunchedAsync();
                _price(new Index1D(count * candidates), _coeffs.View, _recs.View, _costs!.View, _cands.View, _q.View, _tables.View, _cost.View, _mbCols, _mbRows, d, rowLo);
                await pacer.LaunchedAsync();
                _commit(new Index1D(count * 25), _frames.View, _coeffs.View, _recs.View, _mvs.View, _costs.View, _cands.View, _q.View, _itab.View, _mbCols, _mbRows, d, rowLo);
                await pacer.LaunchedAsync();
            }
            if (!inter || IntraMacroblocks)
            {
                const int modes = Vp8InterEncodeKernels.IntraTrial.Modes;
                _intraBlocks(new Index1D(count * modes * 24), _frames!.View, src, _coeffs!.View, _recs!.View, _cands!.View, _q!.View, curAt, _mbCols, _mbRows, d, rowLo);
                await pacer.LaunchedAsync();
                if (BPredMacroblocks)
                {
                    _bPredSearch(new KernelConfig(count, _bPredLanes), _frames.View, src, _coeffs.View, _recs.View, _costs!.View, _cands.View, _q.View, _tables.View, _cost.View,
                        curAt, _mbCols, _mbRows, d, rowLo);
                    await pacer.LaunchedAsync();
                }
                _intraPrice(new Index1D(count * modes * 2), _coeffs.View, _recs.View, _costs!.View, _cands.View, _q.View, _tables.View, _cost.View, _mbCols, _mbRows, d, rowLo);
                await pacer.LaunchedAsync();
                _intraCommit(new Index1D(count * 25), _coeffs.View, _recs.View, _mvs!.View, _costs.View, _cands.View, _q.View, _mbCols, _mbRows, d, rowLo);
                await pacer.LaunchedAsync();
            }
            if (inter)
            {
                _recon(new Index1D(count), cur.SubView(0, lumaBytes), cur.SubView(uAt, chromaBytes), cur.SubView(vAt, chromaBytes),
                    _recs!.View, _coeffs!.View, _meta!.View, d, rowLo, 2);
                await pacer.LaunchedAsync();
            }
            if (!inter || IntraMacroblocks)
            {
                _recon(new Index1D(count), cur.SubView(0, lumaBytes), cur.SubView(uAt, chromaBytes), cur.SubView(vAt, chromaBytes),
                    _recs!.View, _coeffs!.View, _meta!.View, d, rowLo, 0);
                await pacer.LaunchedAsync();
            }
        }
    }

    /// <summary>The pacer of the launches over one diagonal: a thread a macroblock (or a block of one), so each is much shorter than a few ms.</summary>
    private LaunchPacer WavePacer() => new(_acc, LaunchPacer.FlushEvery, 2 * LaunchPacer.WaitEvery);

    /// <summary>The loop filter search and application, the bitstream, the frame's diagnostics.</summary>
    private async Task<int> FinishFrameAsync(ArrayView1D<byte, Stride1D.Dense> src, ArrayView1D<byte, Stride1D.Dense> cur, int curSlot, int qIndex, bool keyFrame,
        Vp8FrameOptions frame, ArrayView1D<byte, Stride1D.Dense> output)
    {
        // every candidate level on a copy, the closest to the source chosen (into _meta), then applied
        var trial = _trial!.View;
        var pacer = WavePacer();
        for (int c = 0; c < FilterLevels.Length; c++)
        {
            cur.CopyTo(trial);
            _lfMeta!.View.SubView(Vp8FullMeta.FilterLevel, 1).CopyFromCPU(new[] { FilterLevels[c] });
            await FilterAsync(trial, _lfMeta.View, pacer);
            _rowSse(new Index1D(SseRows), trial, src, _sums!.View, 0, c * SseRows, _mbCols, _mbRows, _width, _height);
        }
        _pick(new Index1D(1), _sums!.View, _levels.View, _meta!.View, FilterLevels.Length, SseRows);
        await FilterAsync(cur, _meta.View, pacer);
        int packet = await WriteFrameIntoAsync(qIndex, keyFrame, frame, output);
        var levelAndIntra = await _meta.View.CopyToHostAsync();
        LastFilterLevel = levelAndIntra[Vp8FullMeta.FilterLevel];
        LastIntraMacroblocks = levelAndIntra[Vp8InterEncodeKernels.MetaIntraCount];
        LastSplitMacroblocks = levelAndIntra[Vp8InterEncodeKernels.MetaSplitCount];
        LastOtherSplitMacroblocks = levelAndIntra[Vp8InterEncodeKernels.MetaOtherSplitCount];
        LastGoldenMacroblocks = levelAndIntra[Vp8InterEncodeKernels.MetaGoldenCount];
        LastAltRefMacroblocks = levelAndIntra[Vp8InterEncodeKernels.MetaAltCount];
        LastSegmentMapSent = levelAndIntra[Vp8InterEncodeKernels.MetaSegmentMapSent] != 0;
        _codedSlot = curSlot;
        return packet;
    }

    /// <summary>
    /// The frame type: the loop filter's thresholds (both meta blocks) and the intra decision's lambda depend on it; and whether the frame sends the filter's
    /// deltas: a key frame puts the decoder's back to 0.
    /// </summary>
    private void SetKeyFrame(bool key)
    {
        var v = new[] { key ? 1 : 0 };
        _meta!.View.SubView(Vp8FullMeta.KeyFrame, 1).CopyFromCPU(v);
        _lfMeta!.View.SubView(Vp8FullMeta.KeyFrame, 1).CopyFromCPU(v);
        _q!.View.SubView(Vp8InterEncodeKernels.QArg.KeyFrame, 1).CopyFromCPU(v);
        _meta.View.SubView(Vp8InterEncodeKernels.MetaFilterRestart, 1).CopyFromCPU(new[] { key || _filterRestart ? 1 : 0 });
        _filterRestart = false;
        var lambda = new int[4];
        for (int s = 0; s < 4; s++) lambda[s] = Math.Max(1, _y1Ac[s] * _y1Ac[s] / (key ? KeyLambdaDivisor : IntraLambdaDivisor));
        _q!.View.SubView(Vp8InterEncodeKernels.QArg.Lambda, 4).CopyFromCPU(lambda);
    }

    /// <summary>The reconstruction of the frame coded last, cropped to the picture: Y, U, V tightly packed (diagnostics / tests).</summary>
    public async Task<byte[]> ReadReconAsync()
    {
        if (_frames == null) throw new InvalidOperationException("No frame has been encoded.");
        var all = await _frames.View.SubView(_codedSlot * _frameBytes, _frameBytes).CopyToHostAsync();
        int w = _mbCols * 16, cwAligned = _mbCols * 8;
        int cw = (_width + 1) >> 1, ch = (_height + 1) >> 1;
        var outp = new byte[_width * _height + 2 * cw * ch];
        for (int r = 0; r < _height; r++) Array.Copy(all, r * w, outp, r * _width, _width);
        long uAt = Vp8FrameLayout.UOffset(_mbCols, _mbRows), vAt = Vp8FrameLayout.VOffset(_mbCols, _mbRows);
        for (int r = 0; r < ch; r++)
        {
            Array.Copy(all, uAt + r * cwAligned, outp, _width * _height + r * cw, cw);
            Array.Copy(all, vAt + r * cwAligned, outp, _width * _height + cw * ch + r * cw, cw);
        }
        return outp;
    }

    /// <summary>The motion search's arguments (Vp9MArg: its mode-info units are 8x8 blocks; the macroblock-aligned picture).</summary>
    private void EnsureSearchArgs(int qIndex)
    {
        int w = _mbCols * 16, h = _mbRows * 16;
        var a = new int[Vp9MArg.Count];
        a[Vp9RArg.MiCols] = w >> 3; a[Vp9RArg.MiRows] = h >> 3;
        a[Vp9MArg.Width] = w; a[Vp9MArg.Height] = h; a[Vp9MArg.Stride] = w;
        a[Vp9MArg.HalfW] = _halfW; a[Vp9MArg.HalfH] = _halfH; a[Vp9MArg.QuarterW] = _quarterW; a[Vp9MArg.QuarterH] = _quarterH;
        a[Vp9MArg.LengthCost] = 1 + Vp8Quantizer.Y1Ac(qIndex) / 32;   // as the VP9 encoder: a bit is worth about one step
        _searchArgs?.Dispose();
        _searchArgs = _acc.Allocate1D(a);
    }

    /// <summary>The rows RowSseKernel scores: the picture's luma rows, then its U and V rows.</summary>
    private int SseRows => _height + 2 * ((_height + 1) >> 1);

    /// <summary>The decoder's loop filter on the Vp8FrameLayout frame <paramref name="frame"/> at the level in <paramref name="meta"/> (0: nothing), diagonal by diagonal.</summary>
    private async Task FilterAsync(ArrayView1D<byte, Stride1D.Dense> frame, ArrayView1D<int, Stride1D.Dense> meta, LaunchPacer pacer)
    {
        long lumaBytes = Vp8FrameLayout.LumaSize(_mbCols, _mbRows), chromaBytes = Vp8FrameLayout.ChromaSize(_mbCols, _mbRows);
        var y = frame.SubView(0, lumaBytes);
        var u = frame.SubView(Vp8FrameLayout.UOffset(_mbCols, _mbRows), chromaBytes);
        var v = frame.SubView(Vp8FrameLayout.VOffset(_mbCols, _mbRows), chromaBytes);
        int diagonals = _mbCols + Vp8FullMeta.WaveRowWeight * (_mbRows - 1);
        for (int d = 0; d < diagonals; d++)
        {
            Vp8FullKeyframeDecoderGpu.GetWaveRows(d, _mbCols, _mbRows, out int rowLo, out int count);
            if (count <= 0) continue;   // a single-column picture has no macroblock on odd diagonals
            _loopFilter(new Index1D(count), y, u, v, _recs!.View, meta, d, rowLo);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>
    /// Each segment's dequantizers at the frame's quantizer index <paramref name="qIndex"/> in the meta block the reconstruction reads (without
    /// segments: all four the frame's), the segments' header values, the coders' factors in _q.
    /// </summary>
    private void EnsureDequantizers(int qIndex)
    {
        if (_metaQ == qIndex) return;
        var meta = new int[Vp8FullMeta.Size];
        var q = new int[Vp8InterEncodeKernels.QArg.Count];
        meta[Vp8FullMeta.MbCols] = _mbCols; meta[Vp8FullMeta.MbRows] = _mbRows;
        meta[Vp8InterEncodeKernels.MetaWidth] = _width; meta[Vp8InterEncodeKernels.MetaHeight] = _height;
        meta[Vp8FullMeta.SegAbs] = _segments is { Absolute: true } ? 1 : 0;
        meta[Vp8InterEncodeKernels.MetaVersion] = (int)_version;
        meta[Vp8FullMeta.McFilter] = _version == 0 ? 0 : 1;
        meta[Vp8FullMeta.FullPixel] = (int)_version == 3 ? 1 : 0;
        q[Vp8InterEncodeKernels.QArg.Taps] = Taps;
        q[Vp8InterEncodeKernels.QArg.FullMask] = (int)_version == 3 ? ~7 : ~0;
        meta[Vp8FullMeta.FilterType] = _filter?.Simple ?? (int)_version is 1 or 3 ? 1 : 0;
        meta[Vp8FullMeta.Sharpness] = _filter?.Sharpness ?? 0;
        meta[Vp8FullMeta.LfDeltaEnabled] = _filter is { HasDeltas: true } ? 1 : 0;
        for (int k = 0; k < 4; k++)
        {
            meta[Vp8FullMeta.RefLfDelta + k] = _filter?.ReferenceDeltas?[k] ?? 0;
            meta[Vp8FullMeta.ModeLfDelta + k] = _filter?.ModeDeltas?[k] ?? 0;
        }
        var deltas = _quantizerDeltas;
        deltas.ToArray().CopyTo(meta, Vp8InterEncodeKernels.MetaQuantizerDeltas);
        for (int s = 0; s < 4; s++)
        {
            int index = _segments?.QuantizerIndex(s, qIndex) ?? qIndex;
            meta[Vp8FullMeta.SegQ + s] = _segments?.Quantizer[s] ?? 0;
            meta[Vp8FullMeta.SegLf + s] = _segments?.FilterLevel[s] ?? 0;
            int d = Vp8FullMeta.Dequant + s * 6;
            q[Vp8InterEncodeKernels.QArg.Y1Dc + s] = meta[d + 0] = Vp8Quantizer.Y1Dc(index, deltas.Y1Dc);
            q[Vp8InterEncodeKernels.QArg.Y1Ac + s] = meta[d + 1] = Vp8Quantizer.Y1Ac(index);
            q[Vp8InterEncodeKernels.QArg.Y2Dc + s] = meta[d + 2] = Vp8Quantizer.Y2Dc(index, deltas.Y2Dc);
            q[Vp8InterEncodeKernels.QArg.Y2Ac + s] = meta[d + 3] = Vp8Quantizer.Y2Ac(index, deltas.Y2Ac);
            q[Vp8InterEncodeKernels.QArg.UvDc + s] = meta[d + 4] = Vp8Quantizer.UvDc(index, deltas.UvDc);
            q[Vp8InterEncodeKernels.QArg.UvAc + s] = meta[d + 5] = Vp8Quantizer.UvAc(index, deltas.UvAc);
            q[Vp8InterEncodeKernels.QArg.SadPerBit + s] = SadPerBit(index);
            _y1Ac[s] = Vp8Quantizer.Y1Ac(index);   // SetKeyFrame makes the lambdas of them, per frame type
        }
        _meta!.View.CopyFromCPU(meta);
        _lfMeta!.View.CopyFromCPU(meta);
        q[Vp8InterEncodeKernels.QArg.BPred] = BPredMacroblocks ? 1 : 0;
        q[Vp8InterEncodeKernels.QArg.Split] = SplitMacroblocks ? 1 : 0;
        _q!.View.CopyFromCPU(q);
        _metaQ = qIndex;
    }

    /// <summary>The frame of the records in _recs / _mvs, read back as the packet.</summary>
    private async Task<byte[]> WriteFrameAsync(int qIndex, Vp8FrameOptions frame)
    {
        int length = await WriteFrameIntoAsync(qIndex, keyFrame: false, frame, _out!.View);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// The coefficient probabilities the levels in _coeffs ask for, from the defaults (<paramref name="reset"/>) or the last frame's: the
    /// frame's own and their update flags, or (<paramref name="estimate"/>) only what the decisions price tokens with.
    /// </summary>
    private void ChooseProbabilities(bool reset, bool estimate)
    {
        _counts.View.MemSetToZero();
        _countTokens(new Index1D(_mbCols * _mbRows), _tables.View, _recs!.View, _coeffs!.View, _counts.View, _mbCols);
        _chooseProbs(new Index1D(1056), _tables.View, _counts.View, _cost.View, reset ? 1 : 0, estimate ? 1 : 0);
    }

    /// <summary>The frame of the records in _recs / _mvs into <paramref name="output"/>; its length (the one scalar read back).</summary>
    private async Task<int> WriteFrameIntoAsync(int qIndex, bool keyFrame, Vp8FrameOptions frame, ArrayView1D<byte, Stride1D.Dense> output)
    {
        const int coefProbs = 1056;
        if (!frame.KeepProbabilities)
        {
            _copyBytes(new Index1D(coefProbs), _tables.View, _savedProbs.View, Vp8InterEncodeKernels.ProbsAt, 0);
            _copyBytes(new Index1D(Vp8InterEncodeKernels.ModeSlots), _tables.View, _savedProbs.View, Vp8InterEncodeKernels.ModeProbsAt, coefProbs);
        }
        // the coefficient probabilities this frame updates (from the defaults after a key frame), then the frame; the flags'
        // probabilities are counted by HeaderKernel
        ChooseProbabilities(reset: keyFrame || _resetProbs, estimate: false);
        _resetProbs = false;
        int log2Parts = Log2Partitions(), partBytes = PartitionBytes(_mbCols, _mbRows, log2Parts);
        _header(new Index1D(1), _tables.View, _recs.View, _meta!.View, _decisions!.View, _mbCols, _mbRows, qIndex, keyFrame ? 1 : 0, log2Parts);
        _modes(new Index1D(_mbCols * _mbRows), _tables.View, _recs.View, _mvs!.View, _meta.View, _decisions.View, _mbCols, _mbRows, keyFrame ? 1 : 0);
        if (!keyFrame)
        {
            // the modes' and vectors' probabilities from the decisions just made (ChooseProbabilities cleared the counts)
            _countModes(new Index1D(_mbCols * _mbRows), _decisions.View, _counts.View);
            _modeProbs(new Index1D(1), _tables.View, _counts.View, _cost.View, _decisions.View, ModeProbabilityUpdates ? 1 : 0);
        }
        // the bool encoders, a thread each, so many macroblocks a launch
        var pacer = new LaunchPacer(_acc);
        int parts = 1 << log2Parts, mbs = _mbCols * _mbRows;
        int own = ((_mbRows + parts - 1) >> log2Parts) * _mbCols, step = MbsPerLaunchOverride ?? Vp8InterEncodeKernels.MbsPerLaunch;   // the first partition has the most rows
        for (int at = 0; at < own; at += step)
        {
            _tokens(new Index1D(parts), _tables.View, _recs.View, _coeffs!.View, _scratch!.View, _outLen.View, _mbCols, _mbRows, log2Parts, _p1At, partBytes,
                at, step, at + step >= own ? 1 : 0);
            await pacer.LaunchedAsync();
        }
        int regions = MbsPerLaunchOverride ?? Vp8InterEncodeKernels.RegionsPerLaunch;
        for (int at = 0; at <= mbs; at += regions)
        {
            _firstPartition(new Index1D(1), _tables.View, _decisions.View, _scratch!.View, _outLen.View, mbs, _p1At, at, regions, at + regions > mbs ? 1 : 0);
            await pacer.LaunchedAsync();
        }
        if (!frame.KeepProbabilities)   // coded: back to those before it, as the decoder
        {
            _copyBytes(new Index1D(coefProbs), _savedProbs.View, _tables.View, 0, Vp8InterEncodeKernels.ProbsAt);
            _copyBytes(new Index1D(Vp8InterEncodeKernels.ModeSlots), _savedProbs.View, _tables.View, coefProbs, Vp8InterEncodeKernels.ModeProbsAt);
        }
        _frameHead(new Index1D(1), output, _outLen.View, _meta.View, keyFrame ? 1 : 0, log2Parts);
        // the partitions to their places: their lengths are all the host reads
        var lengths = await _outLen.View.SubView(0, Vp8InterEncodeKernels.Lengths).CopyToHostAsync();
        int to = Vp8InterEncodeKernels.HeadBytes(keyFrame);
        _copyBytes(new Index1D(lengths[0]), _scratch!.View, output, 0, to);
        to += lengths[0] + 3 * (parts - 1);
        for (int p = 0; p < parts; p++)
        {
            _copyBytes(new Index1D(lengths[1 + p]), _scratch.View, output, _p1At + p * partBytes, to);
            to += lengths[1 + p];
        }
        return to;
    }

    /// <summary>Tests only: the macroblocks (and decision list regions) a launch of the bool encoders codes.</summary>
    internal static int? MbsPerLaunchOverride;

    private void Release()
    {
        _segmentMap?.Dispose(); _activity?.Dispose(); _undoBytes?.Dispose();
        _segmentMap = null; _activity = null; _undoBytes = null;
        _recs?.Dispose(); _mvs?.Dispose(); _fullMvs?.Dispose(); _scratch?.Dispose(); _out?.Dispose();
        _coeffs?.Dispose(); _decisions?.Dispose(); _trial?.Dispose(); _lfMeta?.Dispose(); _sums?.Dispose(); _costs?.Dispose(); _q?.Dispose(); _cands?.Dispose();
        _coeffs = null; _decisions = null; _trial = null; _lfMeta = null; _sums = null; _costs = null; _q = null; _cands = null;
        _frames?.Dispose(); _source?.Dispose(); _stage?.Dispose(); _half?.Dispose(); _quarter?.Dispose(); _meta?.Dispose(); _searchArgs?.Dispose();
        _recs = _scratch = _out = _frames = _source = _stage = _half = _quarter = null;
        _mvs = _fullMvs = _meta = _searchArgs = null;
    }

    /// <summary>Frees the accelerator buffers.</summary>
    public void Dispose()
    {
        Release();
        _pad.Dispose();
        _savedProbs.Dispose();
        _tables.Dispose();
        _itab.Dispose();
        _levels.Dispose();
        _cost.Dispose();
        _counts.Dispose();
        _outLen.Dispose();
    }
}

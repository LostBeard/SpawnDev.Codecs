// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 inter frame encoder, host side (pure coordinator): allocation, constant uploads, dispatch order, one read back of the
// temporal unit. The work is in the VP9 encoder's motion search, Av1InterEncodeKernels (mode info, residual, symbols), the
// decoder's inter prediction kernel and the key frame encoder's residual coding, range coder pass and OBU assembly. Milestone
// M4 (Plans/PLAN-Encoders-Full-Coverage.md): sub-pixel motion, the neighbours' vectors, the residual, intra blocks. Used by
// VideoFileEncoderGpu, which places the key frames.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Encodes AV1 inter frames that follow a key frame of <see cref="Av1KeyframeEncoderGpu"/> (see the file header).</summary>
internal sealed partial class Av1InterFrameEncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    /// <summary>The accelerator it was made for.</summary>
    internal Accelerator Device => _acc;
    private Av1ObuAssembleKernel _obu = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _modeInfo = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int> _downsample = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _fullPel = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _predict = null!;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>> _toSamples;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, int, int, int> _luma = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams> _pack = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int> _symbolize = null!, _symbolizeLossless = null!, _symbolizeRectangles = null!, _symbolizeSplit = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _chooseLossless = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _losslessResidual = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _reconstructLossless = null!;
    private Action<Index1D, ArrayView<int>, int> _fill = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>,
        Av1ResidualArgs> _residual = null!, _typedResidual = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs> _chooseTypes = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int> _takePlane = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
        Av1ResidualArgs> _intraResidual = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, Av1ResidualArgs> _choosePalettes = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int> _intra = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _skip = null!;
    private Av1LoopFilterGpu? _filter;
    private Av1CdefGpu? _cdef;
    private Av1RestorationGpu? _restoration;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, int, int, int> _refine = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _unitMotion = null!;
    private Action<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int, int> _merge = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _takeWhole;
    private MemoryBuffer1D<int, Stride1D.Dense>? _whole;   // the prediction of blocks that others were merged to, where a reference is scaled
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _split = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _chooseReference;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int, int, int>? _choosePair;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _pairInfo;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>? _halves;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int> _mode = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _applyModes = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>? _chooseVectors;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _applyVectors;
    private Action<Index1D, ArrayView<int>, ArrayView<int>>? _countSkipModes;
    // segments
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int>? _placeSegments;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _segmentActivity;
    private Action<Index1D, ArrayView<int>, int>? _meanActivity;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>? _segmentsByActivity;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int>? _countSegments;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>? _segmentRule;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _dropStill;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _settleSegments;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>? _lastMap, _priceMap;
    private Action<Index1D, ArrayView<int>, ArrayView<int>>? _codeMap;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _keepMap;
    private MemoryBuffer1D<int, Stride1D.Dense>? _activity, _segmentCounts, _mapState;
    // the map of the frame in every slot that has segments, where its probabilities are (ContextPlace); which places have one of a frame of this size; where the one is that the frame's
    // is compared with (-1: none); how it is coded, once it is known; whether _constants have a frame's that was compared
    private MemoryBuffer1D<int, Stride1D.Dense>? _keptMaps;
    private readonly bool[] _hasMap = new bool[8];
    private readonly Av1GlobalModels?[] _keptModels = new Av1GlobalModels?[8];   // of the frames whose probabilities are kept, in the same places
    private int _mapFrom = -1;
    private Task<int[]>? _mapCoding;
    private bool _mapCoded;
    private int _segmentMapAt;   // in _constants
    // superblocks with quantizers and filter levels of their own; the steps of every quantizer index, for them and for segments
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1SuperblockArgs>? _placeSuperblocks;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _settleSuperblocks, _superblockLevels, _blockQuantizers;
    private int _superblocksAt;   // in _constants
    private (int Bits, Av1QuantizerDeltas Deltas, int Inter, int Intra) _stepsFor;   // what the tables' copies have the steps of
    /// <summary>Where the prices are in <c>_intraTables</c>: behind the tables and the quantizers' steps.</summary>
    private const int IntraPricesAt = Av1QuantizerSteps.StepsAt + Av1QuantizerSteps.Length;

    /// <summary>The segments of the last frame, or of the one that is being coded; null: it has none.</summary>
    internal Av1FrameSegments? LastSegments { get; private set; }

    /// <summary>Segments of the picture with quantizers, loop filter levels and references of their own. Null: none. May change between frames.</summary>
    internal Av1Segments? Segments;

    /// <summary>How the last frame's map of segments was coded.</summary>
    internal Av1SegmentMap LastSegmentMap { get; private set; }

    /// <summary>A frame's map of segments may be coded against that of the frame it goes on from, where that takes fewer bits.</summary>
    internal bool MapsAgainstLast = true;

    /// <summary>Where the next frame's part of <see cref="Av1Segments.Map"/> starts.</summary>
    internal int SegmentMapStart;

    /// <summary>What each superblock adds to the frame's quantizer and filter levels. Null: nothing. May change between frames.</summary>
    internal Av1SuperblockOptions? Superblocks;

    /// <summary>The next frame's first superblock in the values of <see cref="Superblocks"/>.</summary>
    internal int SuperblockStart;

    /// <summary>What the last frame's header says of its superblocks, or that of the one that is being coded.</summary>
    internal Av1FrameSuperblocks LastSuperblocks { get; private set; }
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _filterErrors = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int> _chooseFilter = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _applyFilter = null!;

    /// <summary>Tests only: false leaves the motion at whole pixels (what sub-pixel motion gains is measured against it).</summary>
    internal bool SubPixelMotion = true;

    /// <summary>Motion vectors with eighths of a pixel (allow_high_precision_mv) in frames of a quantizer index below <see cref="HighPrecisionLimit"/>.</summary>
    internal bool HighPrecisionVectors { get; set; }

    /// <summary>With <see cref="HighPrecisionVectors"/>: the quantizer index from which vectors have quarters again. 128 is libaom's.</summary>
    internal int HighPrecisionLimit = 128;

    /// <summary>
    /// Every inter block has the interpolation filter that costs least, the usual one, a smoother or a sharper one (is_filter_switchable), by the difference it leaves to the
    /// source and its symbol's price. A frame whose blocks all have the same says so in its header. Set it before the first inter frame.
    /// </summary>
    internal bool InterpolationFilters { get; set; }

    /// <summary>With <see cref="InterpolationFilters"/>: a block has a filter for each direction (enable_dual_filter), of the nine pairs the one that costs least. Set it before the first frame.</summary>
    internal bool DualFilters { get; set; }
    private bool UsesDualFilters => DualFilters & !KeyFramesOnly;

    /// <summary>Tests only: the interpolation filter of every block, in the frame's header: 0 the usual one, 1 smooth, 2 sharp, 3 bilinear. null: as <see cref="InterpolationFilters"/> says.</summary>
    internal int? FrameFilter { get; init; }

    /// <summary>With <see cref="InterpolationFilters"/>: a bit is worth the AC step over this of difference (samples).</summary>
    internal double FilterCostDivisor = 32;

    /// <summary>
    /// Inter blocks may predict from an older frame than the last, too: what comes back into the picture is there already. It is the key frame, then every
    /// <see cref="OlderInterval"/>-th shown frame, under the name GOLDEN_FRAME. It takes a motion search of its own, for 16x16 positions and 8x8 blocks; the searches' costs
    /// decide. Set it before the first frame.
    /// </summary>
    internal bool OlderReference { get; set; }

    /// <summary>With <see cref="OlderReference"/>: the inter frames from one older reference to the next.</summary>
    internal int OlderInterval = 8;

    /// <summary>
    /// With <see cref="OlderReference"/>: the key frame, whose quality is the best, keeps a slot of its own when a later frame has become the older reference. Frames that nothing is coded ahead of
    /// predict from it too, under the name ALTREF_FRAME, which a frame ahead has otherwise. A motion search more for those frames. Not with temporal layers. Set it before the first frame.
    /// </summary>
    internal bool KeyReference { get; set; }

    /// <summary>
    /// With <see cref="ToolPrices"/>, where a frame has two references beside the last: every block of the last frame is asked for the second of them as well, alone and with
    /// <see cref="CompoundPrediction"/> in a pair, by its real cost. Otherwise only the difference decides about that one, and no pair has it.
    /// </summary>
    internal bool AskEveryReference { get; set; }

    /// <summary>With <see cref="OlderReference"/>: how much closer, in quantizer steps (the AC step) of luma difference, a block of the older frame has to be than one of the last.</summary>
    internal double OlderSteps = 0.5;

    /// <summary>
    /// With <see cref="OlderReference"/> or <see cref="FramesAhead"/>: a block can also have two references, the mean of what they show with the vectors found in each: the noise of the two
    /// and the coding errors partly cancel out. They are the last frame and the one ahead, while no frame is ahead the last and the older one.
    /// </summary>
    internal bool CompoundPrediction { get; set; }

    /// <summary>
    /// How many frames can be coded ahead of their turn and wait (<see cref="CodeAhead"/>, <see cref="ShowAhead"/>): those shown before them predict from both sides, under the name
    /// ALTREF_FRAME for the nearest. Each takes a slot. Set it before the first frame.
    /// </summary>
    internal int FramesAhead { get; set; }

    /// <summary>
    /// The next frame is coded ahead of its turn, which comes after this many others that are still to be shown; null: it is shown now. It is hidden, in the temporal unit of the shown one
    /// after it, and what it returns goes before that one's bytes. It predicts from what is there already.
    /// </summary>
    internal int? CodeAhead { get; set; }

    /// <summary>
    /// With <see cref="FramesAhead"/> or <see cref="EarlierVectors"/>: every frame says when it is shown. Vectors predicted from a neighbour's into the other direction are then mirrored, and one flag can say all of a block that
    /// is the mean of both sides without coefficients (skip_mode). Set it before the first frame.
    /// </summary>
    internal bool OrderHints { get; set; } = true;
    private bool UsesOrderHints => OrderHints & (FramesAhead > 0 | EarlierVectors & AdaptProbabilities & !ErrorResilient & !FrameParallel) & !KeyFramesOnly;

    /// <summary>
    /// With <see cref="OrderHints"/>: a block can also take the vector that a block of an earlier frame had, carried on to this frame, or say its own as what it differs from that
    /// (use_ref_frame_mvs, Av1MotionField): what moves goes on moving. Costs no search. Not with fixed probabilities, whose frames depend on nothing but pictures. Set it before the first
    /// frame. 2 % fewer bytes at the same quality for foreman.
    /// </summary>
    internal bool EarlierVectors { get; set; }
    private bool UsesEarlierVectors => EarlierVectors & UsesOrderHints & AdaptProbabilities & !ErrorResilient & !FrameParallel;

    /// <summary>
    /// With <see cref="CompoundPrediction"/> and <see cref="OrderHints"/>: a block of two references is their mean, or has more of the nearer one, by how far away they are (enable_jnt_comp),
    /// whatever is closer: a fade between two frames changes by a part of the way. Set it before the first frame.
    /// </summary>
    internal bool DistanceWeights { get; set; }
    private bool UsesDistanceWeights => DistanceWeights & UsesOrderHints;

    /// <summary>With <see cref="DistanceWeights"/>: how much closer, in quantizer steps (the AC step) of luma difference, the weighted two have to be than their mean, which skip_mode can say.</summary>
    internal double WeightSteps = 0.25;

    /// <summary>
    /// With <see cref="CompoundPrediction"/>: a mask can divide a block between its two references, along one of sixteen edges or by how far they are apart (Av1MaskKernels; enable_masked_compound):
    /// something that moves before something else is in the last frame, and what was behind it in the other. Also for blocks that had one reference. Not in lossless frames. Set it before the first
    /// frame. Not measured yet.
    /// </summary>
    internal bool MaskedCompound { get; set; }
    private bool UsesMasks => MaskedCompound & CompoundPrediction & (OlderReference | FramesAhead > 0) & !KeyFramesOnly;

    /// <summary>With <see cref="MaskedCompound"/>: a bit is worth the AC step over this of difference (samples), and a block that had one reference pays so many bits for the second and its vector.</summary>
    internal double MaskCostDivisor = 32;
    internal int MaskPairBits = 14;

    /// <summary>
    /// The choices between vectors, references, block shapes and intra blocks go by the differences that an 8x8 Hadamard transform leaves, not by those of the pixels: nearer to what the residual costs.
    /// Set it before the first frame.
    /// </summary>
    internal bool TransformedCosts { get; set; }

    /// <summary>With <see cref="TransformedCosts"/>: what a bit is worth in those choices, by what it is worth without.</summary>
    internal double TransformedSteps = 1;

    /// <summary>With <see cref="CompoundPrediction"/>: how much closer, in quantizer steps (the AC step) of luma difference, a block of two references has to be than one of either.</summary>
    internal double CompoundSteps = 0.5;

    /// <summary>
    /// Inter blocks with one reference choose their vectors again, once every block has its place: between the one the search found, those the blocks around them have and none, by what the residual then
    /// leaves and costs and by the real price of the vector (Av1VectorChoiceKernels). The search itself takes one price for every vector that no neighbour has. Not in lossless frames. Files have it:
    /// beside the options below, foreman's film is 4.1 and news' 0.9 points smaller by it.
    /// </summary>
    internal bool VectorPrices { get; set; }

    /// <summary>
    /// With <see cref="VectorPrices"/>: the bits another vector has to save before a block takes it. The blocks around it predict their own vectors from the one it has, which its price does not know.
    /// </summary>
    internal double VectorStayBits = 3;

    /// <summary>
    /// Whether an inter block has the other reference or both (<see cref="OlderReference"/>, <see cref="CompoundPrediction"/>), a mask between them (<see cref="MaskedCompound"/>), is warped
    /// (<see cref="WarpedMotion"/>) or overlaps its neighbours (<see cref="OverlappedBlocks"/>) goes by what its residual then leaves and costs and by the real prices of its symbols
    /// (Av1AlternativeKernels), not by the difference of the prediction and one number for each tool. What the motion search chose is where it starts from. Not in lossless frames. Not measured yet.
    /// </summary>
    internal bool ToolPrices { get; set; }

    /// <summary>With <see cref="ToolPrices"/>: the bits an alternative has to save before a block takes it, as <see cref="VectorStayBits"/> for vectors.</summary>
    internal double ToolStayBits = 3;

    /// <summary>With <see cref="VectorPrices"/>: how often each block chooses; its neighbours have chosen in between.</summary>
    internal int VectorRounds = 2;

    /// <summary>
    /// With <see cref="SmallBlocks"/>: whether a 16x16 position is one inter block, four of 8x8 or, with <see cref="RectangularBlocks"/>, two of 16x8 or 8x16, goes by what the residual of each
    /// then leaves and costs and by the prices of the vectors (Av1BlockShapeKernels), not by the differences of the prediction and <see cref="SplitSteps"/> and <see cref="HalvesSteps"/>.
    /// Positions with a block of two references still do. Not in lossless frames. Files have it: foreman's film is 7.8 % smaller by it, 10.4 % with <see cref="RectangularBlocks"/>.
    /// </summary>
    internal bool ShapePrices { get; set; }

    /// <summary>With <see cref="SmallBlocks"/>: inter blocks of 16x8 and 8x16 too (with 4:2:2 of 16x8 alone). Not in lossless frames.</summary>
    internal bool RectangularBlocks { get; set; }

    /// <summary>
    /// Where a frame's time goes, in milliseconds: when it is set, the encoder waits for the accelerator after each group of passes, which it does not do otherwise, and adds up what each took
    /// (diagnostics).
    /// </summary>
    internal Dictionary<string, double>? PassTimes;
    private long _passStart;

    /// <summary>With <see cref="PassTimes"/>: everything since the last call was <paramref name="passes"/>; null: nothing was.</summary>
    private async Task TimeAsync(string? passes)
    {
        if (PassTimes == null) return;
        await _acc.SynchronizeAsync();
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (passes != null) PassTimes[passes] = PassTimes.GetValueOrDefault(passes) + (now - _passStart) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _passStart = now;
    }

    /// <summary>With <see cref="RectangularBlocks"/> and <see cref="ShapePrices"/>: a 16x16 position may also be one of those and two of 8x8 (with 4:2:2 beside one of 16x8 alone).</summary>
    internal bool InterThrees { get; set; }

    /// <summary>
    /// With <see cref="SmallBlocks"/>: inter blocks of 8x4, 4x8 and 4x4 where one of 8x8 is, and of 16x4 and 4x16 where a 16x16 position is, each with a vector of its own, where that costs less by
    /// what they leave and by the prices of all they say (Av1NarrowBlockKernels). With 4:2:2 none higher than wide. The last choice among the inter blocks; none overlaps its neighbours, is warped or
    /// has two references. Not in lossless frames.
    /// </summary>
    internal bool NarrowBlocks { get; set; }

    /// <summary>
    /// With <see cref="ToolPrices"/>: a frame can say how the whole picture moves against a reference, a camera that turns, comes closer or pans, and blocks that cost less by it are warped that way
    /// and say no vector (Av1GlobalMotion). Found from the vectors of the motion search. Not in lossless frames, with references of another size or with segments that have rules of their own.
    /// </summary>
    internal bool GlobalMotion { get; set; }

    /// <summary>With <see cref="GlobalMotion"/>: the movement may also be sheared or stretched one way (AFFINE: six numbers), not only turned, scaled and shifted (ROTZOOM: four).</summary>
    internal bool AffineModels;

    /// <summary>With <see cref="NarrowBlocks"/>: the bits a division has to save.</summary>
    internal double NarrowStayBits;

    /// <summary>With <see cref="RectangularBlocks"/>: how much closer, in quantizer steps (the AC step) of luma difference, two of them have to be than what the position is without.</summary>
    internal double HalvesSteps = 0.75;

    /// <summary>
    /// Inter blocks of one reference may overlap those above and to the left of them (OBMC): next to an edge, what the neighbour's vector shows is blended in. Not in lossless frames.
    /// </summary>
    internal bool OverlappedBlocks { get; set; }

    /// <summary>With <see cref="OverlappedBlocks"/>: how much closer, in quantizer steps (the AC step) of the difference in all planes, a block has to be that way.</summary>
    internal double OverlapSteps = 0.25;

    /// <summary>
    /// Inter blocks of one reference may be warped: turned, zoomed or sheared as their own vector and their neighbours' say together (Av1WarpKernels; warped motion). Before
    /// <see cref="OverlappedBlocks"/>, which is for the others. Not in lossless frames nor with fixed probabilities (<see cref="AdaptProbabilities"/>). Set it before the first frame. Not measured yet.
    /// </summary>
    internal bool WarpedMotion { get; set; }
    private bool UsesWarpedMotion => WarpedMotion & AdaptProbabilities & !ErrorResilient & !KeyFramesOnly & (Format.SuperResolution == 0 | Format.Resizes);   // (no block is warped from a reference of another size)

    /// <summary>With <see cref="WarpedMotion"/>: how much closer, in quantizer steps (the AC step) of the difference in all planes, a block has to be that way.</summary>
    internal double WarpSteps = 0.25;

    /// <summary>
    /// Inter blocks choose their transform type, of the sixteen that AV1 has (twelve for 16x16; larger blocks have the DCT): where what the prediction leaves over lies along an edge of
    /// the block, or is a few pixels, another type than the DCT has fewer levels. Not for lossless frames, which have none.
    /// </summary>
    internal bool TransformTypes { get; set; }

    /// <summary>
    /// Inter blocks up to 16x16 may have four luma transforms, each of which may again be four, where that costs less than one as large as the block (Av1TransformSplitKernels; tx_mode_select). With
    /// <see cref="TransformTypes"/> the smaller ones have the DCT. Not for lossless frames, whose transforms are all 4x4. 0.7 and 2.6 % fewer bytes for foreman and mobile.
    /// </summary>
    internal bool SplitTransforms { get; set; }

    /// <summary>
    /// Intra blocks try every transform type that their size allows on the prediction they chose, not only the one that goes with their mode and the DCT: none at all is good for single pixels and
    /// text, also over a palette. Five types, and with <see cref="TransformTypes"/> seven for blocks of 8x8 and 4x4, then in key frames too. Not for lossless frames. Needs <see cref="IntraModes"/>.
    /// </summary>
    internal bool IntraTypes { get; set; }

    /// <summary>What the last inter frame's header says of its vectors and references (diagnostics); the frame meta in <c>_constants</c> has the vectors' part.</summary>
    internal Av1InterSyntax LastSyntax { get; private set; }

    /// <summary>Tests only: false codes new picture content as inter blocks with a residual (what intra blocks gain is measured against it).</summary>
    internal bool IntraBlocks = true;

    /// <summary>Tests only: false predicts every intra block in DC (what the other intra modes gain is measured against it).</summary>
    internal bool IntraModes = true;

    /// <summary>With <see cref="IntraModes"/>: the directions from below left (past 180 degrees) too, where their pixels are there when the block's turn comes. Until 2026-12-25 no block had them.</summary>
    internal bool BelowLeft = true;

    /// <summary>
    /// With real prices (<see cref="IntraPrices"/>): intra blocks keep a level only where it lowers the error by more than its bits are worth, and end where that is best
    /// (<see cref="Av1InterEncodeKernels.Trim"/>, with the intra lambda); off, every coefficient that does not round to zero is coded. <see cref="InterTrim"/>: inter blocks, with
    /// <see cref="DropLambdaDivisor"/>'s lambda, before whole transform blocks are left out. Films have the second; the first is for still pictures (AvifEncoderGpu).
    /// </summary>
    internal bool IntraTrim, InterTrim;

    /// <summary>
    /// With <see cref="ToolPrices"/> and <see cref="VectorPrices"/>, in frames with a second reference: the vectors and filters are chosen once more behind the choice of references, which gives blocks
    /// vectors that were only searched, and has changed their neighbours. Not in frames with warped blocks. Against libaom, 17 frames with hidden ones: foreman 0.6 to 1.2 points closer, news -0.1 to 0.4; without hidden ones foreman 1.5, bbb 0.6, news and mobile -0.1 (2026-12-25).
    /// </summary>
    internal bool VectorsAgain;

    /// <summary>
    /// With <see cref="ToolPrices"/>: the two vectors of a block with two references are chosen among those it has and those its modes take from the blocks around it, by their real price
    /// (Av1PairVectorKernels): where such a block is proposed, and again behind all choices. Against libaom, 17 frames with hidden ones: foreman 1.8 and 3.9 points closer, news 1.6 and 2.0 (one frame ahead, three; 2026-12-25).
    /// </summary>
    internal bool PairVectors;

    /// <summary>With <see cref="ToolPrices"/>: a block that the difference gave the second reference alone is asked, too, whether the last frame or both would cost less.
    /// Beside <see cref="JointVectors"/> 0.2 to 0.4 points on foreman and news, one frame ahead or three; without it nothing (2026-12-25).</summary>
    internal bool AskEveryStart;

    /// <summary>With <see cref="PairVectors"/>: where a block of two references is proposed its two vectors are searched together, by the mean of both predictions (Av1PairVectorKernels.SearchKernel).
    /// Against libaom, 17 frames with hidden ones: foreman 0.7 and 1.3 points closer, news 0.9 and 0.4 (one frame ahead, three; 2026-12-25).</summary>
    internal bool JointVectors;

    /// <summary>Tests only: false leaves chroma from luma out of the intra modes (what it gains is measured against it).</summary>
    internal bool ChromaFromLuma = true;

    /// <summary>
    /// A 16x16 position can be four 8x8 blocks: in inter frames each with its own motion vector, where that is closer to the source (the edge of something
    /// that moves); intra blocks, key frames' too, each with its own modes, where that costs less. Two real clips: 8.6 and 4.0 % fewer bytes at the
    /// same luma PSNR (Bench_Av1InterFrameEncoder_RateDistortionAgainstLibaom, 2026-12-23; so are the numbers of the tools below).
    /// </summary>
    internal bool SmallBlocks;

    /// <summary>
    /// The quantizer's dead zone (<see cref="Av1ForwardQuantizerGpu.DeadZone"/>) of inter and of intra blocks; here round to nearest, files have
    /// 80 / 48 for inter blocks, with <see cref="DropLambdaDivisor"/>. Two real clips, with the block sizes below, bytes at the same luma PSNR against round to nearest's -8.9 and -4.1 %: inter 86 / 42
    /// -11.8 and -10.6 %, 100 / 48 -11.4 and -10.9 %, 116 / 48 -8.2 and -9.5 %. Intra blocks lose with any: 80 / 50 -8.1 and -3.5 %, 100 / 48 -6.1 and -0.3 %.
    /// </summary>
    internal int InterDeadZone = Av1ForwardQuantizerGpu.RoundToNearest, IntraDeadZone = Av1ForwardQuantizerGpu.RoundToNearest;

    /// <summary>Inter blocks choose among the vector stack's first entries (ref_mv_idx: NEWMV codes its vector against one of three, NEARMV is one of three), not only its first ones.</summary>
    internal bool EveryPredictor = true;

    /// <summary>
    /// Inter blocks leave a transform block's coefficients out where they lower the error by less than their bits are worth, the AC step squared over this
    /// a bit (transform units; libaom's own is about a tenth of it). 0: every coefficient that does not round to zero is coded.
    /// Files have 10, with <see cref="ShapePrices"/> and trimmed levels; without those 16 was better than 8. With the files' tools of then, two real clips, bytes at the same luma PSNR against the encoder's first tools (2026-12-23): neither -9.9 and -5.9 %; a dead
    /// zone of 100 / 48 alone -12.5 and -12.7 %; 16 alone -14.4 and -10.8 %; 16 with 80 / 48 -16.9 and -14.0 %, with 86 / 42 -14.9 and -14.2 %, with 100 / 48 -13.2 and -13.6 %.
    /// </summary>
    internal int DropLambdaDivisor;

    /// <summary>
    /// Inter frames: four blocks of one vector without coefficients become one, up to 64x64: the same prediction in fewer bits. (The loop filter then has
    /// no edges inside it.) 0.3 and 0.1 % fewer bytes.
    /// </summary>
    internal bool LargeBlocks;

    /// <summary>
    /// Two blocks side by side of one vector where the four are not alike: with <see cref="LargeTransforms"/> they become one of 32x16, 16x32, 64x32 or 32x64 with a transform of its size (with
    /// 4:2:2 only wider than high, and with that and 4:4:4 no larger than 32x32), with <see cref="LargeBlocks"/> one without coefficients, where the area costs less that way
    /// (Av1LargePartitionKernels). Not with references of another size.
    /// </summary>
    internal bool LargeRectangles { get; set; }

    /// <summary>
    /// With <see cref="LargeTransforms"/>: a block of 32x32 or 64x64 (with <see cref="LargeRectangles"/> also half of one) may have the motion of one of its quarters where these are not alike, chosen
    /// by what it really costs (Av1LargeMotionKernels). Not with references of another size.
    /// </summary>
    internal bool LargeVectors { get; set; }

    /// <summary>
    /// With <see cref="LargeVectors"/>: an area of 32x32 or 64x64 may be four strips, 32x8, 8x32, 64x16 or 16x64 (with 4:2:2 only wider than high, and with that and 4:4:4 only of 32x32), each with a
    /// motion of a block that is there and a transform of its size, where that costs less than all that is there (Av1LargeTransformKernels.StripsKernel). Not with references of another size.
    /// </summary>
    internal bool LargeStrips { get; set; }

    /// <summary>1, or 2 where an area of 32x32 or 64x64 is also weighed as blocks higher than wide, which have samples and levels of their own.</summary>
    private int LargeShapes => LargeRectangles | (LargeStrips & LargeVectors) ? 2 : 1;

    /// <summary><see cref="LargeRectangles"/>: how many bits less an area must cost with them, without coefficients and with them.</summary>
    internal int RectangleMergeMargin { get; set; }

    /// <inheritdoc cref="RectangleMergeMargin"/>
    internal int RectangleMargin { get; set; }

    /// <summary>
    /// Inter frames, with <see cref="LargeBlocks"/>: blocks of 32x32 and 64x64 with coefficients too, of transforms as large, where that is worth more for its
    /// bits than the four quarters' own (Av1LargeTransformKernels). 0.7 and 0.8 % fewer bytes.
    /// </summary>
    internal bool LargeTransforms;

    /// <summary>Tests only: while set, every block that <see cref="LargeTransforms"/> chooses adds what the choice weighed (<see cref="Av1LargeTransformKernels.Choice"/>).</summary>
    internal List<int[]>? LargeChoices;

    /// <summary>
    /// Tests only: while set, a frame adds the entries of its symbols (Av1SymbolStreamGpu), a list a tile in the stream's order, and before them, as the first
    /// list, the CDFs its tiles start from (Av1ContextLayout).
    /// </summary>
    internal List<List<int>>? TileSymbols;

    /// <summary>Tests only: while set, an inter frame adds the luma of its prediction and that before the filters (8-bit samples).</summary>
    internal List<(string Step, byte[] Luma)>? LumaSteps;

    private async Task KeepLumaAsync(string step)
    {
        int[] samples = await Frame.SubView(0, (long)_p.ReconWidth * _p.Height).CopyToHostAsync();
        var luma = new byte[_p.Width * _p.Height];
        for (int k = 0; k < luma.Length; k++) luma[k] = (byte)samples[k / _p.Width * _p.ReconWidth + k % _p.Width];
        LumaSteps!.Add((step, luma));
    }

    /// <summary>With <see cref="SmallBlocks"/>: how much closer, in quantizer steps (the AC step) of luma difference, four blocks have to be than one.</summary>
    internal double SplitSteps = 2;

    /// <summary>With <see cref="SmallBlocks"/>: the bits four intra blocks are taken to code more than one, before their modes and coefficients (partitions, skip flags, DC modes).</summary>
    internal int IntraSplitBits = 12;

    /// <summary>
    /// The intra decision's lambda as a divisor of the squared AC step (lambda = qAc^2 / IntraLambdaDivisor, the transform's units).
    /// Measured on key frames against the DC-only Av1KeyframeEncoderGpu (Diag_Av1InterFrameEncoder_KeyFrameAblation, AV1_KF_LAMBDAS,
    /// 2026-12-20, CUDA, filters on): 32 is fewer bytes AND less error than DC on both pictures (352x288 q100 smooth 13132 B / MAE
    /// 1.060 vs 15279 / 1.070; q60 striped 19498 / 0.797 vs 23003 / 0.805); 16 had 2 % fewer bytes but more error than DC.
    /// With real prices (<see cref="IntraPrices"/>) it is 32 too: the slope of a single block's error over its real bits is about qAc^2 / 11, but the frames predicted
    /// from a block inherit its error. Two real clips of 8 frames, 8x8 blocks, bytes at equal PSNR against the flat prices without 8x8 blocks (2026-12-23):
    /// 11: -8.6 / -3.6 %, 16: -9.0 / -4.4, 22: -8.6 / -4.9, 32: -9.0 / -5.4, flat prices -8.6 / -4.0; a key frame by itself is best at 22 (-9.9 / -4.7; 32: -8.8 / -4.0).
    /// </summary>
    internal int IntraLambdaDivisor = DefaultIntraLambdaDivisor;
    internal const int DefaultIntraLambdaDivisor = 32;

    private int IntraLambda(int qAc) => (int)Math.Min(int.MaxValue, (long)qAc * qAc / IntraLambdaDivisor);

    private bool PricesIntra => IntraPrices | ((Palette | Intra4x4 | IntraRectangles | IntraStrips) & IntraModes);

    /// <summary>Tests only: the loop filter level of luma and chroma of every frame; null: the encoder picks them (0: no filter).</summary>
    internal int? LoopFilterLevel;

    /// <summary>Tests only: a frame's four levels, whatever suits it best.</summary>
    internal Func<int, Av1FilterLevels>? LoopFilterLevels;

    /// <summary>The loop filter's sharpness and deltas. Null: sharpness 0, no deltas.</summary>
    internal Av1FilterOptions? Filter;

    /// <summary>What is added to a frame's quantizer index for luma DC and for chroma. The default: nothing.</summary>
    internal Av1QuantizerDeltas QuantizerDeltas;

    /// <summary>The frames have quantizer matrices. Null: every coefficient has its plane's step.</summary>
    internal Av1QuantizerMatrices? Matrices;

    /// <summary>The inter blocks' residual comes from the pass that knows transform types, which alone knows matrices.</summary>
    private bool TypedResiduals => TransformTypes | Matrices != null | Segments != null | Superblocks != null;

    /// <summary>The loop filter gets levels of its own for each direction of edges, for U and for V: how many times it looks closer (<see cref="Av1LoopFilterGpu.Rounds"/>).</summary>
    internal int FilterLevelRounds;

    /// <summary>The loop filter levels of the last frame (diagnostics).</summary>
    internal Av1FilterLevels LastFilterLevels { get; private set; }

    /// <summary>
    /// CDEF after the loop filter, strengths by squared error. The stream's sequence header must enable CDEF too (the key frame
    /// encoder's <see cref="Av1KeyframeEncoderGpu.Cdef"/>): every frame header then codes CDEF's parameters.
    /// </summary>
    internal bool Cdef { get; set; }

    /// <summary>
    /// Filter intra: DC_PRED luma blocks may predict with one of its five recursive filters. The stream's sequence header enables it (this encoder's key
    /// frames do): leave it off for inter frames after a key frame of <see cref="Av1KeyframeEncoderGpu"/>, whose sequence header does not.
    /// </summary>
    internal bool FilterIntra { get; init; }

    /// <summary>The intra edge filter: directional modes predict from smoothed (small blocks: doubled) neighbours. For a stream as <see cref="FilterIntra"/>.</summary>
    internal bool IntraEdgeFilter { get; init; }

    /// <summary>Loop restoration after CDEF: a Wiener or self-guided filter per unit of the frame, by squared error and bits. For a stream as <see cref="FilterIntra"/>.</summary>
    internal bool Restoration { get; init; }

    /// <summary>
    /// Palettes for intra blocks: two to eight colours and which of them each pixel has (Av1PaletteKernels), for screen content. For a stream as
    /// <see cref="FilterIntra"/>. Every DC_PRED block then says whether it has one, and camera pictures still gain: 1.1 and 0 % fewer bytes, their key frames 4.1 and 0.4 %.
    /// </summary>
    internal bool Palette { get; init; }

    /// <summary>
    /// The intra modes, their angles, filters and transform types at their real prices, from the probabilities the frame starts with, instead of about 2 bits for
    /// every mode but DC, and coefficients by the block's size and its last one (<see cref="Av1InterEncodeKernels.RdCost"/>). Palettes always have it. With
    /// 8x8 blocks 0.4 and 1.5 % fewer bytes, key frames by themselves 3.1 and 5.3 %.
    /// </summary>
    internal bool IntraPrices { get; init; }

    /// <summary>
    /// Four 4x4 blocks where an 8x8 intra block is one: each has a luma mode of its own, chroma is coded once. For the 8x8 blocks of <see cref="SmallBlocks"/> and
    /// of the picture's edge, with <see cref="IntraModes"/>; it takes the modes at their real prices, as <see cref="IntraPrices"/>. 1.4 and
    /// 0.8 % fewer bytes (12 frames), key frames by themselves 7.4 and 1.5 %, for 2 to 11 % of a frame's time (Velocity).
    /// </summary>
    internal bool Intra4x4 { get; init; }

    /// <summary>
    /// Two intra blocks of 16x8 or of 8x16 (with 4:2:2 of 16x8 alone) where one of 16x16 or four of 8x8 are, with <see cref="SmallBlocks"/> and <see cref="IntraModes"/>; it takes the modes at
    /// their real prices, as <see cref="IntraPrices"/>. They have no palettes. Not in lossless frames. libaom's key frames are 1.4 to 2.5 % smaller for all its rectangles, ours 1.0 to 2.1 % for these.
    /// </summary>
    internal bool IntraRectangles { get; set; }

    /// <summary>
    /// The luma of an intra block of 8x8 to 16x16 may have four transforms of half its size, or sixteen of a quarter (two and eight in one of 16x8 or 8x16), each predicted from the ones before it
    /// and of a type of its own, where that costs less than one. With <see cref="SplitTransforms"/>, <see cref="IntraModes"/>, IntraTrim and prices.
    /// </summary>
    internal bool IntraDepths { get; set; }

    /// <summary>
    /// How many modes of an intra block's luma are tried in full, with every transform type and, with <see cref="IntraDepths"/>, with smaller transforms, after the one that is the cheapest in one
    /// transform of its usual type; 0 to 8. With <see cref="IntraModes"/>, IntraTrim and prices.
    /// </summary>
    internal int IntraRunners { get; set; }

    /// <summary>
    /// Intra blocks of 16x4 and 4x16, four where a block of 16x16 is, and of 8x4 and 4x8, two where one of 8x8 is, with <see cref="SmallBlocks"/> and <see cref="IntraModes"/>; it takes the modes at
    /// their real prices, as <see cref="IntraPrices"/>. With 4:2:2 only those wider than high. They have no palettes. Not in lossless frames.
    /// </summary>
    internal bool IntraStrips { get; set; }

    /// <summary>
    /// Three intra blocks where one of 16x16 is: one of 16x8 with two of 8x8 below or above it, or one of 8x16 with two beside it (with 4:2:2 only the former). Of the four ways the one whose blocks
    /// cost the least in the other partitions is tried. With <see cref="IntraRectangles"/>.
    /// </summary>
    internal bool IntraThrees { get; set; }

    /// <summary>Whether the blocks of the frame say their transforms' sizes (tx_mode_select).</summary>
    private bool SaysSizes(bool keyFrame) => keyFrame ? _p.BaseQIndex > 0 & UsesDepths : LastSyntax.SelectTransforms;
    private bool UsesDepths => IntraDepths & SplitTransforms & IntraModes & PricesIntra & IntraTrim;

    /// <summary>Whether a key frame's blocks say their transforms' sizes: some have smaller ones.</summary>
    private bool _keyFrameSizes;

    /// <summary>
    /// With <see cref="Intra4x4"/> or <see cref="IntraStrips"/>: a wave of intra blocks is six launches, one for each size and 8x8 block (eight with <see cref="IntraRectangles"/>, fourteen with
    /// <see cref="IntraStrips"/>), instead of one: shorter ones, the same choice.
    /// </summary>
    internal bool IntraStepByStep { get; init; }

    /// <summary>With <see cref="Restoration"/>: a luma unit's width and height, 64, 128 or 256 pixels. 0: 128, 256 above 640x480, until measured.</summary>
    internal int RestorationUnitSize { get; init; }

    /// <summary>With <see cref="Restoration"/>: the self-guided filter tries all sixteen parameter sets instead of seven: no gain (+0.2 and -0.1 %) for a third more time.</summary>
    internal bool EveryRestorationSet;

    /// <summary>
    /// Probabilities that adapt: every tile's follow its symbols, and an inter frame starts from where its reference's first tile ended. Off: every frame
    /// has the default ones and is coded on its own (error resilient).
    /// </summary>
    internal bool AdaptProbabilities { get; init; }

    /// <summary>
    /// What this encoder's key frames say of the stream's pictures: with or without chroma, their range and colours. A stream begins with a key frame of this
    /// format. Without chroma (<see cref="Av1StreamFormat.Monochrome"/>) the U and V planes are not read and may be empty; the reconstruction's are 128.
    /// </summary>
    internal Av1StreamFormat Format { get; set; }

    /// <summary>
    /// The film grain a player is to add to the next frame, if <see cref="Format"/> says that frames have some; null: none to this one. The encoder takes no notice of it otherwise: its
    /// reconstruction, which later frames are predicted from, has no grain.
    /// </summary>
    internal Av1FilmGrainParams? FilmGrain { get; set; }

    /// <summary>For pictures: there are only key frames, and the kernels of inter frames are not loaded (until this is false again).</summary>
    internal bool KeyFramesOnly { get; set; }

    /// <summary>
    /// Every inter frame can be read without anything of the frames before it but their pictures (error_resilient_mode): a lost one costs those after it no more than its picture. Its
    /// probabilities start anew, and there are neither vectors of earlier frames nor warps. Set it before the first frame.
    /// </summary>
    internal bool ErrorResilient { get; set; }

    /// <summary>
    /// No frame keeps the probabilities it ends with, and none predicts vectors from another's (disable_frame_end_update_cdf): a decoder can read several at once. Set it before the first frame.
    /// </summary>
    internal bool FrameParallel { get; set; }

    /// <summary>
    /// With temporal layers (<see cref="Av1StreamFormat.TemporalLayers"/>): that of the next frame, 0 for the lowest. It refers to frames of its own layer and those below alone, and no frame refers to
    /// one of the highest. A key frame, an intra-only frame and a switch frame are of layer 0.
    /// </summary>
    internal int TemporalLayer { get; set; }

    private int Layers => KeyFramesOnly ? 1 : Math.Max(1, Format.TemporalLayers);

    /// <summary>The next inter frames are switch frames (<see cref="Av1BetweenKind.Switch"/>), until it is false again. An intra-only frame has a method of its own.</summary>
    internal bool SwitchFrame { get; set; }

    /// <summary>
    /// In a stream whose frames can have several sizes (<see cref="Av1StreamFormat.Resizes"/>): 9 to 16, only 8 / this of the next frames' width and height is coded (libaom's resize-denominator);
    /// 0: all of it. The pictures come in one size; players show all as large (<see cref="RenderSize"/>). The tile grid is that of what is coded.
    /// </summary>
    internal int Resize { get; set; }

    /// <summary>The size of what is coded of a picture of <paramref name="width"/> x <paramref name="height"/> now: for the tile grid.</summary>
    internal (int Width, int Height) CodedSize(int width, int height)
        => (Av1SuperResolutionGpu.CodedWidth(Av1SuperResolutionGpu.CodedWidth(width, Resize), Format.SuperResolution), Av1SuperResolutionGpu.CodedWidth(height, Resize));

    /// <summary>The size the pictures are to be shown at, as every frame header says it (render_size); null: their own.</summary>
    internal (int Width, int Height)? RenderSize { get; set; }

    /// <summary>The probabilities of the last frame (diagnostics).</summary>
    internal Av1Probabilities LastProbabilities { get; private set; }

    /// <summary>What the stream's sequence header must enable for this encoder's frames.</summary>
    internal Av1SequenceTools Tools => (FilterIntra ? Av1SequenceTools.FilterIntra : 0) | (IntraEdgeFilter ? Av1SequenceTools.EdgeFilter : 0) |
        (Restoration ? Av1SequenceTools.Restoration : 0) | (Palette ? Av1SequenceTools.Palette : 0) |
        (UsesOrderHints ? Av1SequenceTools.OrderHints : 0) | (UsesDualFilters ? Av1SequenceTools.DualFilters : 0) |
        (UsesDistanceWeights ? Av1SequenceTools.DistanceWeights : 0) | (UsesWarpedMotion ? Av1SequenceTools.WarpedMotion : 0) |
        (UsesMasks ? Av1SequenceTools.MaskedCompound : 0) | (UsesEarlierVectors ? Av1SequenceTools.EarlierVectors : 0) |
        (QuantizerDeltas.Separate ? Av1SequenceTools.SeparateChroma : 0);

    /// <summary>The last frame's loop restoration (diagnostics).</summary>
    internal Av1RestorationChoice LastRestoration { get; private set; }

    /// <summary>With <see cref="Cdef"/>: the most strength sets a frame has, 1, 2, 4 or 8. With more than one every 64x64 unit says which it takes, where that is worth its bits.</summary>
    internal int CdefSets
    {
        get => _cdefSets;
        set => _cdefSets = value is 1 or 2 or 4 or 8 ? value : throw new ArgumentOutOfRangeException(nameof(value), "A frame has 1, 2, 4 or 8 CDEF strength sets.");
    }
    private int _cdefSets = 1;
    private int _cdefBits;   // what _constants say

    /// <summary>Tests only: the CDEF strengths of every frame (one set); null: the encoder picks them.</summary>
    internal Av1CdefChoice? CdefStrengths;

    /// <summary>The CDEF parameters of the last frame (null: <see cref="Cdef"/> off; diagnostics).</summary>
    internal Av1CdefChoice? LastCdef { get; private set; }

    /// <summary>The 16x16 positions the last frame coded as intra blocks (diagnostics).</summary>
    internal int LastIntraPositions { get; private set; }
    private Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int> _rangeCode = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _startContexts = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _resetCounters = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _keepContext = null!;
    // the tiles' probabilities, and those the last frame ended with (its first tile's), which the next inter frame may continue
    private MemoryBuffer1D<int, Stride1D.Dense>? _contexts;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _keptContexts;   // a place for each slot (with one slot two that take turns)
    private const int ContextStride = (Av1ContextLayout.Size + 63) & ~63;   // where WebGPU can bind a view
    // what UndoFrame goes back to; null: nothing to undo
    private References? _undo;
    private int _symbolizeGroup, _symbolizeLosslessGroup, _symbolizeRectanglesGroup, _symbolizeSplitGroup, _rangeCodeGroup;
    // LargeTransforms (Av1LargeTransformKernels)
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs> _candidates = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs> _largeResidual = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int> _transform = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs> _choose = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1LargeTransformArgs, int> _price = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs> _place = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs> _candidateLevels = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs> _records = null!, _keep = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _inverse = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs> _largeReconstruct = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int> _coefficients = null!;
    private int _coefficientsGroup;
    private MemoryBuffer1D<int, Stride1D.Dense>? _cosines;
    // per picture size: the frame's prediction, the samples being transformed (two halves), the blocks' records, the decoder's transform records and scratch
    private MemoryBuffer1D<int, Stride1D.Dense>? _prediction, _largeWork, _largeBlocks, _largeRecords, _inverseScratch;
    private int _levelsAt;
    private MemoryBuffer1D<int, Stride1D.Dense>? _prices, _gains, _paletteScratch;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> _dropGains = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1ResidualArgs> _dropChoose = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _dropApply = null!;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _priceLevels, _intraLevels;
    // SplitTransforms' own passes, and its forms of the others
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs> _chooseSplits = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs> _splitResidual = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _splitSkip = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1ResidualArgs> _splitDropChoose = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1LargeTransformArgs, int> _splitPrice = null!;

    /// <summary>Threads of a launch that prices coefficients (Av1LargeTransformKernels.PriceKernel, Av1DropKernels.ChooseKernel); each has its own scratch.</summary>
    private const int PriceWave = 8192;
    private readonly MemoryBuffer1D<ushort, Stride1D.Dense> _constsUshort;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _constsByte;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _outLen, _intraCount;
    // what a frame's passes count, read while the passes after them run: one buffer each, for a copy that is not awaited yet must not meet another one or a kernel that writes
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _filterCount, _pairCount, _overlapCount, _warpCount, _maskCount, _skipModeCount, _vectorCount, _pairVectorCount, _shapeCount, _splitCount, _alternativeCount, _narrowCount;
    private MemoryBuffer1D<int, Stride1D.Dense>? _narrow;   // how each area is divided (Av1NarrowBlockKernels.Ints)
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>? _chooseNarrow;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _applyNarrow;
    private MemoryBuffer1D<int, Stride1D.Dense>? _keptInfo;   // the mode info before an alternative, then what the blocks cost (Av1AlternativeKernels)
    private MemoryBuffer1D<int, Stride1D.Dense>? _shapes;   // Av1BlockShapeKernels' vectors
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>? _chooseShapes;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _applyShapes;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _intraTables;   // those tables, then _prices: one binding for the intra pass, which has no more to spare
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;   // the decoder's, for the prediction (a binding of its own)

    // per picture size and tile grid
    private ((int, int, int, int, int, int) Size, (bool, int, ChromaSampling, bool, bool, int, bool, bool, bool, bool, bool, bool, int, bool) Stream) _key;   // (no picture is 0 wide)
    private bool _neutralChroma;   // still to set: the chroma of a stream that has none
    private Av1FrameSeqEncodeParams _p;
    private int _tileStride, _scratchIntLen, _intraScratchAt, _intraThreads;
    private Av1TileLayout _tiles;
    private MemoryBuffer1D<int, Stride1D.Dense>? _constants, _mi, _scratchInt, _tileOff;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _tile, _out;
    // the framing (headers) of the last frame: on the accelerator, and here to see whether the next one differs
    private MemoryBuffer1D<byte, Stride1D.Dense>? _blob;
    private byte[] _framing = Array.Empty<byte>();
    private (int Num, int Den) _frameRate = (30, 1);
    private MemoryBuffer1D<long, Stride1D.Dense>? _tileLen;
    // the references (reconstructions) and the frame being predicted, int samples. With one reference, the last frame, the two swap per frame. With more, _reference has a slot for each and
    // one more, _slotInts apart, which are the stream's own (Av1FrameSlots); a finished frame is copied to the free one, and nothing that UndoFrame needs is lost
    private MemoryBuffer1D<int, Stride1D.Dense>? _reference, _frame;
    private int _frameInts, _slotInts, _slotCount = 1, _mostAhead;   // the last two, _keepsOlder and _keepsKey: the options when the buffers were made
    private bool _keepsOlder, _keepsKey;
    private bool KeepsKey => KeyReference & OlderReference & !KeyFramesOnly & Layers == 1;

    /// <summary>
    /// Which slot is which reference: the last frame's, the older one's (the last frame's where there is none), those of the frames ahead, the nearest first; how many frames the older one
    /// is behind the last; where the last frame's probabilities are kept (-1: nowhere); whether the temporal unit has no shown frame yet; when each slot's frame is shown, counted from the
    /// key frame, and the next one; the film grain each slot's frame has; when the references of each slot's frame were shown, by name (null: a key frame);
    /// the segments' features of each slot's frame; with temporal layers, the slot of the last frame of each but the highest;
    /// the key frame's, where it is kept (<see cref="KeyReference"/>; -1: it is not).
    /// </summary>
    private readonly record struct References(int Last, int Older, int[] Ahead, int SinceOlder, int Context, bool Open, int[] Hints, int Next, Av1FilmGrainParams?[] Grains, int[]?[] Before,
        Av1FrameSegments?[] Segments, int[]? Layers = null, int Key = -1)
    {
        /// <summary>One frame is every reference.</summary>
        public static References One(int context, Av1FilmGrainParams? grain = null, Av1FrameSegments? segments = null, int layers = 1)
            => new(0, 0, System.Array.Empty<int>(), 0, context, false, new int[8], 1, Enumerable.Repeat(grain, 8).ToArray(), new int[]?[8], Enumerable.Repeat(segments, 8).ToArray(), layers > 1 ? new int[layers - 1] : null);
        /// <summary>The slot of a reference by its name (1: LAST_FRAME to 7: ALTREF_FRAME), as the frames' headers have it.</summary>
        public int Named(int name) => name == Av1InterEncodeKernels.OlderFrame ? Older : name == Av1InterEncodeKernels.AheadFrame ? Third : Last;
        /// <summary>The slot ALTREF_FRAME names: the nearest frame ahead, else the key frame that is kept, else the last frame.</summary>
        public int Third => Ahead.Length > 0 ? Ahead[0] : Key >= 0 ? Key : Last;
        /// <summary>
        /// The frame in <paramref name="slot"/> is every reference of the frames after it, and in every slot of a decoder but <paramref name="left"/> (-1: in all): an intra-only frame or a
        /// switch frame, which these were the references of.
        /// </summary>
        public References WithEvery(int slot, int left, int hint, Av1FilmGrainParams? grain, Av1FrameSegments? segments, bool intra, int context)
        {
            var at = WithFrame(slot, hint, grain, segments);
            if (intra) at.Before[slot] = null;
            for (int k = 0; k < 8; k++)
                if (k != left) (at.Hints[k], at.Grains[k], at.Before[k], at.Segments[k]) = (hint, grain, at.Before[slot], segments);
            return at with { Last = slot, Older = slot, Ahead = System.Array.Empty<int>(), SinceOlder = 0, Context = context, Open = false, Next = hint + 1, Layers = at.Layers?.Select(_ => slot).ToArray(), Key = at.Key >= 0 ? slot : -1 };
        }
        /// <summary>What a frame of temporal layer <paramref name="layer"/> can refer to: the last frame of its layer and those below, and with <paramref name="older"/> the one before that among them.</summary>
        public References OfLayer(int layer, bool older, bool contexts)
        {
            if (Layers == null) return this;
            var hints = Hints;
            var slots = Layers.Take(layer + 1).Distinct().OrderByDescending(slot => hints[slot]).ToArray();
            return this with { Last = slots[0], Older = older & slots.Length > 1 ? slots[1] : slots[0], Context = contexts ? slots[0] : -1 };
        }
        /// <summary>The inter frame in <paramref name="slot"/>, which these were the references of, is shown at <paramref name="hint"/> with <paramref name="grain"/> and <paramref name="segments"/>.</summary>
        public References WithFrame(int slot, int hint, Av1FilmGrainParams? grain, Av1FrameSegments? segments)
        {
            var before = (int[]?[])Before.Clone();
            before[slot] = new int[8];
            for (int name = 1; name < 8; name++) before[slot]![name] = Hints[Named(name)];
            var hints = (int[])Hints.Clone();
            hints[slot] = hint;
            var grains = (Av1FilmGrainParams?[])Grains.Clone();
            grains[slot] = grain;
            var features = (Av1FrameSegments?[])Segments.Clone();
            features[slot] = segments;
            return this with { Hints = hints, Grains = grains, Before = before, Segments = features };
        }
    }
    private References _references = References.One(-1);
    /// <summary>Each layer doubles how far the lowest one's frames are apart, and they must stay within <see cref="Av1OrderHints.Reach"/>.</summary>
    internal const int MostTemporalLayers = 6;
    private const string StillWaiting = "A frame that was coded ahead has not been shown yet (ShowAhead).";
    private int _lastSlot;   // of the last coded or shown frame
    private int _hint;       // when the frame being coded is shown
    private bool _hints, _mirrored;   // whether the stream has order hints; whether _constants say that ALTREF_FRAME is ahead
    private readonly int[] _placed = new int[8];   // the slot of each name in _meta
    private bool _weights;   // whether the stream has DistanceWeights
    private readonly int[] _distances = new int[8];   // with them or _earlier: when each name's frame is shown, in _constants and _meta
    // EarlierVectors: whether the stream has them; where _constants have the motion field and the numbers of its projections, and what these are; the vectors of the frame in every slot, kept
    // where its probabilities are (ContextPlace)
    private bool _earlier;
    private int _fieldAt, _passesAt, _keptVectorInts;
    private int[] _passes = System.Array.Empty<int>();
    private MemoryBuffer1D<int, Stride1D.Dense>? _keptVectors;
    // all here is as large as what is coded: _source, _frame and _reference. _wide, with Format.SuperResolution: the picture and its reconstruction as wide as they are shown. _sized, with that
    // or Format.Resizes: the references as large as they are shown, which frames are predicted from; _reference then has them in the frame's size, for the choices. _picture, with Resize: the
    // picture as it came in
    private Av1SuperResolutionGpu? _wide;
    private Av1SizedReferencesGpu? _sized;
    private Av1PlaneScalerGpu? _scaler;
    private MemoryBuffer1D<int, Stride1D.Dense>? _picture;
    private Av1FrameSeqEncodeParams _pictureLayout;
    private bool _scaled;   // the frame that is coded predicts from a reference of another size
    private readonly bool[] _hasVectors = new bool[8];   // the slots whose frames' vectors are in _keptVectors
    private Av1FrameSeqEncodeParams Shown => _wide?.P ?? _p;
    private ArrayView1D<int, Stride1D.Dense> Slot(int slot) => _reference!.View.SubView((long)slot * _slotInts, _frameInts);
    private ArrayView1D<int, Stride1D.Dense> Frame => _frame!.View.SubView(0, _frameInts);
    // the search in the older reference and that in the nearest one ahead, or the key frame that is kept (References.Third): vectors and costs of the 16x16 positions and the 8x8 units
    private MemoryBuffer1D<int, Stride1D.Dense>? _lastMvs, _lastMvs8;   // AskEveryStart: the vectors into the last frame before another reference takes their place
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _otherVectors;
    private MemoryBuffer1D<int, Stride1D.Dense>? _olderMvs, _olderCosts, _olderMvs8, _olderCosts8, _aheadMvs, _aheadCosts, _aheadMvs8, _aheadCosts8;
    private bool _hasReference;
    private MemoryBuffer1D<int, Stride1D.Dense>? _meta, _noMask, _mvs, _mvsNext, _costs, _searchArgs, _modes, _modeScratch;
    // a value per 8x8 unit (SmallBlocks)
    private MemoryBuffer1D<int, Stride1D.Dense>? _mvs8, _mvs8Next, _costs8;
    // InterpolationFilters: a value per 8x8 unit; of the errors, one for each filter
    private MemoryBuffer1D<int, Stride1D.Dense>? _filters, _filtersNext, _filterDifferences;
    private MemoryBuffer1D<int, Stride1D.Dense>? _source;   // Y, U, V, tightly packed
    private MemoryBuffer1D<byte, Stride1D.Dense>? _sourceLuma, _referenceLuma, _half, _quarter;
    private readonly StageBuffer<byte> _hostPlanes;         // planes from the host on their way to it
    private int _halfW, _halfH, _quarterW, _quarterH;
    // the residual pass: coefficients and contexts per tile (the key frame transform pass's layout), and a wave's scratch
    // 16x16 positions a launch (about 5 KB of scratch each); more than any diagonal has (65536 / 16)
    private const int ResidualWave = 4096;

    /// <summary>Blocks of a launch that chooses palettes: a fifth of them 16x16, each at most seven palettes of 256 pixels.</summary>
    private const int PaletteWave = 1024;

    /// <summary>16x16 positions a launch of a lossless frame's passes: 27 KB of scratch each.</summary>
    private const int LosslessWave = 1024;
    private MemoryBuffer1D<int, Stride1D.Dense>? _losslessScratch;
    private MemoryBuffer1D<int, Stride1D.Dense>? _coefs, _xfInt;
    private MemoryBuffer1D<short, Stride1D.Dense>? _xfShort;
    private int _coefStride;
    // the symbol pass, grow only: the threads' symbol slots, then their scratch
    private MemoryBuffer1D<int, Stride1D.Dense>? _sym;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _levels;

    /// <summary>An encoder on <paramref name="accelerator"/>. Its kernels load with the first frame, or in <see cref="WarmUpAsync"/>.</summary>
    public Av1InterFrameEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _acc = accelerator;
        _toSamples = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(Av1InterEncodeKernels.ToSamplesKernel);
        _constsUshort = accelerator.Allocate1D(Av1KeyframeConstantsGpu.BuildUshortConstsBuffer());
        _constsByte = accelerator.Allocate1D(Av1KeyframeConstantsGpu.BuildByteConstsBuffer());
        _outLen = accelerator.Allocate1D<int>(1);
        _hostPlanes = new StageBuffer<byte>(accelerator);
        _keptContexts = accelerator.Allocate1D<int>(8L * ContextStride);
        _intraCount = accelerator.Allocate1D<int>(1);
        _filterCount = accelerator.Allocate1D<int>(Av1InterEncodeKernels.SwitchableFilter);
        _pairCount = accelerator.Allocate1D<int>(1);
        _overlapCount = accelerator.Allocate1D<int>(1);
        _warpCount = accelerator.Allocate1D<int>(1);
        _maskCount = accelerator.Allocate1D<int>(2);
        _alternativeCount = accelerator.Allocate1D<int>(2 * Av1AlternativeKernels.Kinds);
        _skipModeCount = accelerator.Allocate1D<int>(1);
        _pairVectorCount = accelerator.Allocate1D<int>(1);
        _vectorCount = accelerator.Allocate1D<int>(1);
        _shapeCount = accelerator.Allocate1D<int>(Av1BlockShapeKernels.Shapes);
        _narrowCount = accelerator.Allocate1D<int>(Av1NarrowBlockKernels.Kinds);
        _splitCount = accelerator.Allocate1D<int>(Av1TransformSplitKernels.Counts);
        var tables = new int[Av1TableData.Data.Length + Av1QuantizerSteps.Length];   // the steps of every quantizer index behind them
        Av1TableData.Data.CopyTo(tables, 0);
        _tables = accelerator.Allocate1D(tables);
        var intraTables = new int[IntraPricesAt + Av1LargeTransformKernels.PricesLength];
        Av1TableData.Data.CopyTo(intraTables, 0);
        _intraTables = accelerator.Allocate1D(intraTables);
    }

    private Task? _kernelsLoad, _interLoad, _losslessLoad, _squaresLoad, _rectanglesLoad, _typesLoad, _splitsLoad, _depthsLoad;

    /// <summary>Loads the kernels ahead of the first frame (nothing to do once they are loaded); those of <see cref="Cdef"/> if it is on.</summary>
    public Task WarmUpAsync() => EnsureKernelsAsync();

    /// <summary>
    /// Loads the kernels once, started together: the browser builds their pipelines side by side. (Not here: what
    /// <see cref="SetReference"/> launches, loaded by the constructor.)
    /// </summary>
    private async Task EnsureKernelsAsync(bool lossless = false)
    {
        static bool Again(Task? load) => load == null || load.IsFaulted || load.IsCanceled;
        await Av1Support.RequireAsync(_acc);
        if (Again(_kernelsLoad)) _kernelsLoad = LoadKernelsAsync();
        if (lossless && Again(_losslessLoad)) _losslessLoad = LoadLosslessAsync();
        bool rectangles = WritesRectangles & !lossless, squares = !WritesRectangles & !lossless;
        if (rectangles && Again(_rectanglesLoad)) _rectanglesLoad = LoadRectanglesAsync();
        if (squares && Again(_squaresLoad)) _squaresLoad = LoadSquaresAsync();
        await _kernelsLoad!;
        if (UsesLargeIntra & !lossless) await LoadLargeIntraAsync();   // loaded already, unless the options changed since (AVIF layers, then a picture without)
        if (lossless) await _losslessLoad!;
        if (rectangles) await _rectanglesLoad!;
        if (squares) await _squaresLoad!;
        if (UsesDepths & !lossless)
        {
            if (Again(_depthsLoad)) _depthsLoad = LoadDepthsAsync();
            await _depthsLoad!;
        }
        if (KeyFramesOnly) return;
        bool splits = SplitTransforms & !lossless, types = TransformTypes & !lossless;
        if (types && Again(_typesLoad)) _typesLoad = LoadTypesAsync();
        if (splits && Again(_splitsLoad)) _splitsLoad = LoadSplitsAsync();
        if (Again(_interLoad)) _interLoad = LoadInterAsync();   // (key frames came first)
        await _interLoad!;
        if (splits) await _splitsLoad!;
        if (types) await _typesLoad!;
        if (!lossless) await LoadResidualsAsync();   // loaded already, unless the options changed since
    }

    /// <summary>The passes for the inter blocks' residual that the options use, but for <see cref="LoadSplitsAsync"/>'s.</summary>
    private async Task LoadResidualsAsync()
    {
        bool loaded = (TypedResiduals ? _typedResidual : _residual) != null & (_dropChoose != null | DropLambdaDivisor == 0) & (_price != null | !LargeTransforms);
        if (SplitTransforms | loaded) return;
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => { if (TypedResiduals) await LoadTypedResidualAsync(); else await LoadPlainResidualAsync(); },
            async () => { if (DropLambdaDivisor > 0) await LoadDropChoiceAsync(); },
            async () => { if (LargeTransforms) await LoadLargePriceAsync(); });
    }

    private Task LoadKernelsAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => _obu = await Av1ObuAssembleKernel.CreateAsync(a),
            async () => _filter ??= await Av1LoopFilterGpu.CreateAsync(a),
            async () => _startContexts = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Av1InterEncodeKernels.StartContextsKernel),
            async () => _keepContext = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Av1InterEncodeKernels.KeepContextKernel),
            async () => _resetCounters = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Av1ReconKernels.ResetCdfCountersKernel),
            async () => { if (Cdef) _cdef ??= await Av1CdefGpu.CreateAsync(a); },
            async () => { if (Restoration) _restoration ??= await Av1RestorationGpu.CreateAsync(a); },
            async () => _modeInfo = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ModeInfoKernel),
            async () => _takePlane = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int>(Av1InterEncodeKernels.SourceKernel),
            async () => _pack = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.PackKernel),
            async () => _intraResidual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>,
                Av1ResidualArgs>(Av1InterEncodeKernels.IntraResidualKernel),
            async () => { if (UsesLargeIntra) await LoadLargeIntraAsync(); },
            async () => _skip = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.SkipKernel),
            async () => _fill = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(Av1InterEncodeKernels.FillKernel),
            async () => { if (!KeyFramesOnly) await (_interLoad = LoadInterAsync()); },
            async () =>
            {
                if (Palette)
                    _choosePalettes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                        ArrayView<short>, Av1ResidualArgs>(Av1PaletteKernels.ChooseKernel);
            },
            async () =>
            {
                _rangeCode = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.RangeCodeKernel);
                a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.RangeCodeKernel, out var info);   // the same kernel again, from the accelerator's cache: for its group size
                _rangeCodeGroup = info?.MinGroupSize ?? 1;
            });
    }

    /// <summary>What only lossless frames use.</summary>
    private Task LoadLosslessAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => _chooseLossless = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1ResidualArgs>(Av1LosslessKernels.ChooseKernel),
            async () => _losslessResidual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1ResidualArgs>(Av1LosslessKernels.ResidualKernel),
            async () => _reconstructLossless = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1LosslessKernels.ReconstructKernel),
            async () =>
            {
                _symbolizeLossless = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
                    ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeLosslessKernel);
                a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
                    ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeLosslessKernel, out var info);   // from the accelerator's cache: for its group size
                _symbolizeLosslessGroup = info?.MinGroupSize ?? 1;
            });
    }

    /// <summary>What <see cref="TransformTypes"/> uses, with <see cref="LoadRectanglesAsync"/>'s.</summary>
    private Task LoadTypesAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => _chooseTypes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>(Av1TransformTypeKernels.ChooseKernel),
            async () => { if (!SplitTransforms) await LoadTypedResidualAsync(); });
    }

    /// <summary>The inter blocks' residual with the DCT alone. This and the next three: not with <see cref="SplitTransforms"/>, which has passes of its own.</summary>
    private async Task LoadPlainResidualAsync()
        => _residual ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs>(Av1InterEncodeKernels.ResidualKernel);

    /// <summary>The inter blocks' residual with <see cref="TransformTypes"/>.</summary>
    private async Task LoadTypedResidualAsync()
        => _typedResidual ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs>(Av1InterEncodeKernels.TypedResidualKernel);

    /// <summary>Which inter blocks' coefficients are left out.</summary>
    private async Task LoadDropChoiceAsync()
        => _dropChoose ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1ResidualArgs>(Av1DropKernels.ChooseKernel);

    /// <summary>What the larger transforms cost.</summary>
    private async Task LoadLargePriceAsync()
        => _price ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1LargeTransformArgs, int>(Av1LargeTransformKernels.PriceKernel);

    /// <summary>The choice between one block and four by differences: without <see cref="ShapePrices"/>, and in lossless frames.</summary>
    private async Task LoadPositionSplitAsync()
        => _split ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.SplitKernel);

    /// <summary>What <see cref="SplitTransforms"/> uses.</summary>
    private Task LoadSplitsAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => _chooseSplits = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>(Av1TransformSplitKernels.ChooseKernel),
            async () => _splitResidual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<int>,
                ArrayView<int>, Av1ResidualArgs>(Av1TransformSplitKernels.ResidualKernel),
            async () => _splitSkip ??= await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1TransformSplitKernels.SkipKernel),
            async () =>
            {
                if (DropLambdaDivisor > 0)
                    _splitDropChoose = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                        ArrayView<byte>, Av1ResidualArgs>(Av1DropKernels.ChooseSplitKernel);
            },
            async () =>
            {
                if (LargeTransforms)
                    _splitPrice = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                        ArrayView<byte>, Av1LargeTransformArgs, int>(Av1LargeTransformKernels.PriceSplitKernel);
            },
            LoadSplitSymbolsAsync);
    }

    /// <summary>What the key frames of <see cref="IntraDepths"/> use.</summary>
    private Task LoadDepthsAsync()
        => KernelLoadBatch.TogetherAsync(_acc,
            async () => _splitSkip ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1TransformSplitKernels.SkipKernel),
            LoadSplitSymbolsAsync);

    private async Task LoadSplitSymbolsAsync()
    {
        if (_symbolizeSplit != null) return;
        var a = _acc;
        _symbolizeSplit = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeSplitKernel);
        a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeSplitKernel, out var info);   // from the accelerator's cache: for its group size
        _symbolizeSplitGroup = info?.MinGroupSize ?? 1;
    }

    /// <summary>Which pass writes the symbols of lossy frames without <see cref="SplitTransforms"/>: the one that knows transforms of two to one, or else the smaller one. An encoder loads one.</summary>
    private bool WritesRectangles => Format.Chroma == ChromaSampling.Yuv422 | TransformTypes | (RectangularBlocks | NarrowBlocks & SmallBlocks) & !KeyFramesOnly | IntraRectangles | IntraStrips;

    /// <summary>What writes the symbols where every transform is a square.</summary>
    private async Task LoadSquaresAsync()
    {
        var a = _acc;
        _symbolize = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeKernel);
        a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeKernel, out var info);   // the same kernel again, from the accelerator's cache: for its group size
        _symbolizeGroup = info?.MinGroupSize ?? 1;
    }

    /// <summary>What writes the symbols where transforms may be two to one (<see cref="WritesRectangles"/>).</summary>
    private async Task LoadRectanglesAsync()
    {
        var a = _acc;
        _symbolizeRectangles = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeRectanglesKernel);
        a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int>(Av1InterEncodeKernels.SymbolizeRectanglesKernel, out var info);   // from the accelerator's cache: for its group size
        _symbolizeRectanglesGroup = info?.MinGroupSize ?? 1;
    }

    /// <summary>What only inter frames use.</summary>
    private Task LoadInterAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => { if (LargeTransforms) await LoadLargeTransformsAsync(); },
            async () => { if (DropLambdaDivisor > 0) await LoadDropAsync(); },
            async () => await LoadResidualsAsync(),
            async () => { if (SmallBlocks & !ShapePrices) await LoadPositionSplitAsync(); },
            async () => { if (SmallBlocks & ShapePrices) await LoadShapesAsync(); },
            async () => { if (VectorPrices) await LoadVectorChoiceAsync(); },
            async () => { if (NarrowBlocks & SmallBlocks) await LoadNarrowAsync(); },
            async () => _unitMotion = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.UnitMotionKernel),
            async () => _merge = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1InterEncodeKernels.MergeKernel),
            async () => _downsample = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int>(Vp9MotionSearchKernels.DownsampleKernel),
            async () => _fullPel = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
                ArrayView<int>, ArrayView<int>>(Vp9MotionSearchKernels.FullPelKernel),
            async () => _predict = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, int>(Av1InterPred.InterPredKernel),
            async () => _luma = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, int, int, int>(Av1InterEncodeKernels.LumaKernel),
            async () => _intra = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int, int>(TransformedCosts ? Av1InterEncodeKernels.IntraTransformedKernel : Av1InterEncodeKernels.IntraKernel),
            async () => _refine = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int>(TransformedCosts ? Av1InterEncodeKernels.RefineTransformedKernel : Av1InterEncodeKernels.RefineKernel),
            async () => _mode = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int, int>(Av1InterEncodeKernels.ModeKernel),
            async () => _applyModes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ApplyModesKernel),
            async () => { if (OlderReference | FramesAhead > 0) await LoadReferenceChoiceAsync(); },
            async () => { if ((OlderReference | FramesAhead > 0) & (CompoundPrediction | ToolPrices)) await LoadPairsAsync(); },
            async () => { if (ToolPrices) await LoadAlternativesAsync(); },
            async () => { if (UsesOrderHints & CompoundPrediction) await LoadSkipModesAsync(); },
            async () => { if (RectangularBlocks & !ShapePrices) await LoadHalvesAsync(); },
            async () => { if (OverlappedBlocks | UsesWarpedMotion) await LoadOverlapAsync(); },
            async () => { if (UsesWarpedMotion) await LoadWarpsAsync(); },
            async () => { if (UsesMasks) await LoadMasksAsync(); },
            async () => { if (UsesEarlierVectors) await LoadEarlierVectorsAsync(); },
            async () => { if (InterpolationFilters | FrameFilter != null) await LoadFiltersAsync(); });
    }

    private async Task LoadSkipModesAsync() => _countSkipModes ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Av1InterEncodeKernels.CountSkipModesKernel);

    private async Task LoadReferenceChoiceAsync() => _chooseReference ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
        Av1InterEncodeKernels.ReferenceKernel);

    private Action<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams>? _allowOverlap;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _chooseOverlap;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _selectOverlap;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _projectVectors;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, Av1FrameSeqEncodeParams, int>? _keepVectors;

    private Task LoadEarlierVectorsAsync()
    {
        var a = _acc;
        return _projectVectors != null & _keepVectors != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _projectVectors = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Av1ReconKernels.ProjectMotionFieldKernel),
            async () => _keepVectors = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, Av1FrameSeqEncodeParams, int>(Av1MotionField.KeepKernel));
    }

    /// <summary>
    /// <see cref="EarlierVectors"/>: the motion field of the frame to come, to <c>_constants</c>, from the vectors of the references <paramref name="at"/> names; false: there is none, as right
    /// behind a key frame. After the wait for the frame before, whose projections had their numbers in the same place.
    /// </summary>
    private bool ProjectVectors(References at)
    {
        if (!_earlier) return false;
        // a decoder can carry on the vectors of every inter frame of which as many blocks are coded as of this one
        bool Usable(int slot) => at.Before[slot] != null && (_sized == null || (_sized[slot].MiCols, _sized[slot].MiRows) == (_p.FrameMiCols, _p.FrameMiRows));
        var passes = Av1MotionField.Passes(_hint, at.Named, name => at.Hints[at.Named(name)], slot => new(true, Usable(slot), at.Hints[slot], at.Before[slot] ?? new int[8]), (a, b) => a - b);
        if (passes.Count == 0) return false;
        if (_sized != null && passes.Any(pass => !_hasVectors[pass.Slot])) return false;   // they went when the size changed, and it changed back since
        int[] numbers = passes.SelectMany(pass => pass.Pass).ToArray();
        if (!numbers.AsSpan().SequenceEqual(_passes)) _constants!.View.SubView(_passesAt, numbers.Length).CopyFromCPU(numbers);
        _passes = numbers;
        int field = Av1MotionField.FieldInts(_p.FrameMiRows, _p.FrameMiCols);
        _fill(new Index1D(field), _constants!.View.SubView(_fieldAt, field), Av1Mv.Invalid);
        for (int k = 0; k < passes.Count; k++)
            _projectVectors!(new Index1D(1), _constants.View, _tables.View, _keptVectors!.View, (_slotCount == 1 ? at.Context : passes[k].Slot) * _keptVectorInts, _passesAt + k * Av1MotionField.PassInts);
        return true;
    }

    /// <summary><see cref="EarlierVectors"/>: the vectors of the frame whose blocks are all settled, for the frames behind it. It takes the slot <paramref name="target"/>.</summary>
    private void KeepVectors(int target)
    {
        if (!_earlier) return;
        _keepVectors!(new Index1D(_p.FrameMiCols * _p.FrameMiRows / 4), _mi!.View, _keptVectors!.View, ContextPlace(target) * _keptVectorInts, _p, _mirrored ? 1 : 0);
        _hasVectors[target] = true;
    }

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>? _warpModels;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _chooseWarp;

    private Task LoadWarpsAsync()
    {
        var a = _acc;
        return _warpModels != null & _chooseWarp != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _warpModels = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1WarpKernels.ModelKernel),
            async () => _chooseWarp = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int>(Av1WarpKernels.ChooseKernel));
    }

    /// <summary>
    /// The blocks that are warped, to the mode info, and their prediction to <c>_frame</c>, which has the plain one of every block; the task has how many there are. After the vectors and
    /// filters of all blocks are settled, before <see cref="ChooseOverlapAsync"/>: a neighbour that overlaps a warped block sees its vector with the usual filter.
    /// </summary>
    private async Task<Task<int[]>> ChooseWarpsAsync(int qAc)
    {
        await LoadOverlapAsync();
        await LoadWarpsAsync();
        var plain = (_prediction ??= _acc.Allocate1D<int>(_frameInts)).View;
        plain.CopyFrom(Frame);
        var units = new Index1D(_p.FrameMiCols * _p.FrameMiRows / 4);
        _warpModels!(units, _meta!.View, _mi!.View, _tables.View, _p, 1, LastSyntax.Filter == Av1InterEncodeKernels.SwitchableFilter ? 1 : 0);
        for (int plane = 0; plane < 3; plane++) Predict(plane);
        _warpCount.View.MemSetToZero();
        _chooseWarp!(units, _source!.View, plain, _frame!.View, _mi.View, _warpCount.View, _p, (int)(qAc * WarpSteps));
        var count = _warpCount.CopyToHostAsync();
        _selectOverlap!(new Index1D(_frameInts), plain, _frame.View, _mi.View, _p);
        return count;
    }

    private Task LoadOverlapAsync()
    {
        var a = _acc;
        return _allowOverlap != null & _chooseOverlap != null & _selectOverlap != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _allowOverlap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1OverlapKernels.AllowKernel),
            async () => _chooseOverlap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int>(Av1OverlapKernels.ChooseKernel),
            async () => _selectOverlap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1OverlapKernels.SelectKernel));
    }

    /// <summary>
    /// The blocks that overlap their neighbours, to the mode info, and their prediction to <c>_frame</c>, which has the plain one of every block; the task has how many there are. After the
    /// vectors and filters of all blocks are settled.
    /// </summary>
    private async Task<Task<int[]>> ChooseOverlapAsync(int qAc)
    {
        await LoadOverlapAsync();
        var plain = (_prediction ??= _acc.Allocate1D<int>(_frameInts)).View;
        plain.CopyFrom(Frame);
        _allowOverlap!(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi!.View, _p);
        for (int plane = 0; plane < 3; plane++) Predict(plane);
        _overlapCount.View.MemSetToZero();
        _chooseOverlap!(new Index1D(_p.FrameMiCols * _p.FrameMiRows / 4), _source!.View, plain, _frame!.View, _mi.View, _overlapCount.View, _p, (int)(qAc * OverlapSteps));
        var count = _overlapCount.CopyToHostAsync();
        _selectOverlap!(new Index1D(_frameInts), plain, _frame.View, _mi.View, _p);
        return count;
    }

    private Action<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int>? _proposeAlternative;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>? _priceAlternative;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>? _decideAlternative;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _restoreAlternative;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>? _choosePairVectors;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _applyPairVectors;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs>? _searchPairs;

    private Action<Index1D, ArrayView<int>>? _warpedFilters;

    private Task LoadPairVectorsAsync()
    {
        var a = _acc;
        return _applyPairVectors != null & _choosePairVectors != null & (_searchPairs != null | !JointVectors) ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _choosePairVectors = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>(Av1PairVectorKernels.ChooseKernel),
            async () => _applyPairVectors = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1PairVectorKernels.ApplyKernel),
            async () => { if (JointVectors) _searchPairs = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1ResidualArgs>(Av1PairVectorKernels.SearchKernel); });
    }

    /// <summary>
    /// The vectors of the blocks with two references to the mode info (<see cref="PairVectors"/>). <c>_keptInfo</c> starts with what the neighbours are. <paramref name="colour"/>: whose turn it is
    /// (Av1PairVectorKernels.EveryBlock: all); <paramref name="margin"/>: the bits others have to save.
    /// </summary>
    private async Task ChoosePairVectorsAsync(LaunchPacer pacer, int qDc, int qAc, int colour, double margin)
    {
        int cells = _p.FrameMiCols * _p.FrameMiRows, units = cells / 4, wave = PriceThreads(units);
        for (int at = 0; at < units; at += wave)
        {
            _choosePairVectors!(new Index1D(Math.Min(wave, units - at)), _reference!.View, _constants!.View, _source!.View, _prices!.View, _mi!.View, _keptInfo!.View, _xfInt!.View, _xfShort!.View,
                _priceLevels!.View, new Av1ResidualArgs(_p, at, _coefStride, colour, 0, (InterTrim ? Av1VectorChoiceKernels.WithTrim : 0) | (EveryPredictor ? 3 : 1), qDc, qAc, DropLambda(qAc), InterDeadZone,
                    (int)Math.Round(margin * 512)));
            await pacer.LaunchedAsync();
        }
        _applyPairVectors!(new Index1D(cells), _mi!.View, _keptInfo!.View, _pairVectorCount.View, _p);
        await pacer.LaunchedAsync();
    }

    /// <summary>The two vectors of every block with two references searched together, to the mode info (<see cref="JointVectors"/>).</summary>
    private async Task SearchPairsAsync(LaunchPacer pacer)
    {
        int cells = _p.FrameMiCols * _p.FrameMiRows, units = cells / 4, wave = PriceThreads(units);
        for (int at = 0; at < units; at += wave)
        {
            _searchPairs!(new Index1D(Math.Min(wave, units - at)), _reference!.View, _constants!.View, _source!.View, _mi!.View, _keptInfo!.View, _xfInt!.View, new Av1ResidualArgs(_p, at, _coefStride, -1, 0, 0, 0, 0, 0, 0));
            await pacer.LaunchedAsync();
        }
        _applyPairVectors!(new Index1D(cells), _mi!.View, _keptInfo!.View, _pairVectorCount.View, _p);
        await pacer.LaunchedAsync();
    }

    /// <summary>How often a block of the last inter frame took other two vectors than it had (<see cref="PairVectors"/>; diagnostics).</summary>
    internal async Task<int> CountPairVectorChoicesAsync() => (await _pairVectorCount.CopyToHostAsync())[0];

    private Task LoadAlternativesAsync()
    {
        var a = _acc;
        return _proposeAlternative != null & _priceAlternative != null & _decideAlternative != null & _restoreAlternative != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _proposeAlternative = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int>(Av1AlternativeKernels.ProposeKernel),
            async () => _priceAlternative = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>(Av1AlternativeKernels.CostKernel),
            async () => _decideAlternative = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int, int>(Av1AlternativeKernels.DecideKernel),
            async () => _restoreAlternative = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams>(Av1AlternativeKernels.RestoreKernel));
    }

    /// <summary>
    /// Every tool a block of the frame may have, weighed by its real cost against what the block is (<see cref="ToolPrices"/>): to the mode info, and the prediction to <c>_frame</c>, which has
    /// that of every block. The task has <see cref="Av1AlternativeKernels.DecideKernel"/>'s counts. After the vectors and filters of all blocks and <see cref="StartPrices"/>;
    /// <paramref name="second"/>: the second reference, where the frame has one (<paramref name="references"/>), <paramref name="pairs"/>: a block may have both; <paramref name="another"/>: there is one
    /// more, which the blocks are asked for too (<see cref="AskEveryReference"/>).
    /// </summary>
    private async Task<Task<int[]>> ChooseAlternativesAsync(LaunchPacer pacer, int qDc, int qAc, bool references, bool pairs, int second, bool another)
    {
        _alternativeCount.View.MemSetToZero();
        var kinds = new List<int>();
        if (references) kinds.AddRange(pairs ? [Av1AlternativeKernels.Both, Av1AlternativeKernels.Other, Av1AlternativeKernels.FirstOfTwo, Av1AlternativeKernels.SecondOfTwo] : [Av1AlternativeKernels.Other]);
        int ofSecond = kinds.Count, further = second == Av1InterEncodeKernels.AheadFrame ? Av1InterEncodeKernels.OlderFrame : Av1InterEncodeKernels.AheadFrame;   // the reference beside the last and the second
        if (another) kinds.AddRange(kinds.ToArray());   // the same for that one
        int ofBoth = kinds.Count;
        if (pairs & UsesMasks) kinds.Add(Av1AlternativeKernels.Mask);
        if (_p.GlobalModels != 0) kinds.Add(Av1AlternativeKernels.Global);
        if (LastSyntax.Warps) kinds.Add(Av1AlternativeKernels.Warp);
        if (OverlappedBlocks) kinds.Add(Av1AlternativeKernels.Overlap);
        if (kinds.Count == 0) return _alternativeCount.CopyToHostAsync();
        await LoadAlternativesAsync();
        if (PairVectors & pairs) { await LoadPairVectorsAsync(); _pairVectorCount.View.MemSetToZero(); }
        if (kinds.Contains(Av1AlternativeKernels.Mask)) await LoadMasksAsync();
        if (kinds.Contains(Av1AlternativeKernels.Warp)) await LoadWarpsAsync();
        if (kinds.Contains(Av1AlternativeKernels.Overlap)) await LoadOverlapAsync();
        int cells = _p.FrameMiCols * _p.FrameMiRows, units = cells / 4, ownFilters = LastSyntax.Filter == Av1InterEncodeKernels.SwitchableFilter ? 1 : 0;
        int wave = PriceThreads(units);
        var plain = (_prediction ??= _acc.Allocate1D<int>(_frameInts)).View;
        var info = _mi!.View.SubView(0, (long)cells * Av1Mi.Stride);
        var keptAndCosts = (_keptInfo ??= _acc.Allocate1D<int>(info.Length + Av1AlternativeKernels.CostInts(units))).View;
        var kept = keptAndCosts.SubView(0, info.Length);

        async Task PriceAsync(int which)
        {
            for (int at = 0; at < units; at += wave)
            {
                _priceAlternative!(new Index1D(Math.Min(wave, units - at)), _source!.View, _frame!.View, _constants!.View, _prices!.View, _mi.View, keptAndCosts, _xfInt!.View,
                    _xfShort.View, _priceLevels!.View, new Av1ResidualArgs(_p, at, _coefStride, -1, 0, which | (InterTrim ? Av1AlternativeKernels.WithTrim : 0) | (EveryPredictor ? 3 : 1), qDc, qAc, DropLambda(qAc), InterDeadZone));
                await pacer.LaunchedAsync();
            }
        }
        kept.CopyFrom(info);
        await PriceAsync(0);
        for (int k = 0; k < kinds.Count; k++)
        {
            int kind = kinds[k], with = k >= ofSecond & k < ofBoth ? further : second;
            if (another & (k == ofSecond | k == ofBoth))   // the vectors into the further reference, then again those into the second, which the masks ask for
            {
                _otherVectors ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.LastVectorKernel);
                bool toThird = (k == ofSecond ? further : second) == Av1InterEncodeKernels.AheadFrame;
                _otherVectors(new Index1D(cells), _mi.View, _mvs!.View, (toThird ? _aheadMvs : _olderMvs)!.View, (toThird ? _aheadMvs8 : _olderMvs8)!.View, _p, Av1InterEncodeKernels.LastFrame);
                if (AskEveryStart & k == ofSecond) _otherVectors(new Index1D(cells), _mi.View, _mvs.View, _lastMvs!.View, (_lastMvs8 ??= _acc.Allocate1D<int>(_mvs8!.Length)).View, _p, further);
            }
            if (k > 0) kept.CopyFrom(info);
            plain.CopyFrom(Frame);
            if (kind == Av1AlternativeKernels.Mask)
                _chooseMask!(new Index1D(units), _reference!.View, _meta!.View, _tables.View, _prices!.View, _source!.View, _mi.View, _maskCount.View, _p, second,
                    Math.Max(1, (int)(qAc * 512 / MaskCostDivisor)), 0, 1);
            else if (kind == Av1AlternativeKernels.Warp) _warpModels!(new Index1D(units), _meta!.View, _mi.View, _tables.View, _p, 1, ownFilters);
            else if (kind == Av1AlternativeKernels.Global) _proposeGlobal!(new Index1D(cells), _mi.View, _constants!.View, _p, ownFilters);
            else if (kind == Av1AlternativeKernels.Overlap) _allowOverlap!(new Index1D(cells), _mi.View, _p);
            else _proposeAlternative!(new Index1D(cells), _mi.View, _p, kind, with, ownFilters | (AskEveryStart ? Av1AlternativeKernels.EveryStart : 0));
            await pacer.LaunchedAsync();
            if (PairVectors & JointVectors & kind == Av1AlternativeKernels.Both) await SearchPairsAsync(pacer);
            if (PairVectors & kind == Av1AlternativeKernels.Both) await ChoosePairVectorsAsync(pacer, qDc, qAc, Av1PairVectorKernels.EveryBlock, 0);   // the neighbours are what they were
            for (int plane = 0; plane < 3; plane++) Predict(plane);
            await PriceAsync(Av1AlternativeKernels.OfAlternative);
            _decideAlternative!(new Index1D(units), _mi.View, keptAndCosts, _modes!.View, _alternativeCount.View, _p, kind, (int)Math.Min(int.MaxValue, DropLambda(qAc) * ToolStayBits));
            _restoreAlternative!(new Index1D(_frameInts), plain, _frame!.View, _mi.View, _modes.View, _p);
            await pacer.LaunchedAsync();
        }
        return _alternativeCount.CopyToHostAsync();
    }

    /// <summary>
    /// With <see cref="ToolPrices"/>: how many blocks of the last inter frame took each of Av1AlternativeKernels' alternatives, without the picture's own movement
    /// (<see cref="CountGlobalBlocksAsync"/>; diagnostics).
    /// </summary>
    internal async Task<int[]> CountAlternativesAsync() => (await _alternativeCount.CopyToHostAsync()).Where((_, k) => (k & 1) == 0).Take(Av1AlternativeKernels.Global).ToArray();

    /// <summary>With <see cref="GlobalMotion"/>: how many blocks of the last inter frame moved as the picture does (diagnostics).</summary>
    internal async Task<int> CountGlobalBlocksAsync() => (await _alternativeCount.CopyToHostAsync())[2 * Av1AlternativeKernels.Global];

    private MemoryBuffer1D<int, Stride1D.Dense>? _globalWork;   // each reference's model, then the sums of the rows of positions (Av1GlobalMotionKernels)
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int>? _globalRows;
    private Action<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int, int>? _solveGlobal;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _proposeGlobal, _settleGlobal;

    private Task LoadGlobalAsync()
    {
        var a = _acc;
        return _settleGlobal != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _globalRows = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int>(Av1GlobalMotionKernels.RowsKernel),
            async () => _solveGlobal = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int, int>(Av1GlobalMotionKernels.SolveKernel),
            async () => _proposeGlobal = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1GlobalMotionKernels.ProposeKernel),
            async () => _settleGlobal = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1GlobalMotionKernels.SettleKernel));
    }

    /// <summary>
    /// How the picture moves against each of its references (<see cref="GlobalMotion"/>), from the vectors of their searches, to the frame's meta and its syntax; not <paramref name="allowed"/>: not at
    /// all. After the last search, before anything is chosen by it.
    /// </summary>
    private async Task FindGlobalMotionAsync(bool allowed, bool older, bool ahead)
    {
        var models = Av1GlobalModels.None;
        if (allowed)
        {
            await LoadGlobalAsync();
            const int most = 3;   // references
            int rows = (_p.FrameMiRows + 3) >> 2, rowsAt = most * Av1GlobalMotionKernels.ResultInts;
            _globalWork ??= _acc.Allocate1D<int>(rowsAt + (long)rows * Av1GlobalMotionKernels.RowInts);
            var searched = new List<(int Name, MemoryBuffer1D<int, Stride1D.Dense> Vectors)> { (Av1InterEncodeKernels.LastFrame, _mvs!) };
            if (older) searched.Add((Av1InterEncodeKernels.OlderFrame, _olderMvs!));
            if (ahead) searched.Add((Av1InterEncodeKernels.AheadFrame, _aheadMvs!));
            for (int k = 0; k < searched.Count; k++)
                for (int round = 0; round < Av1GlobalMotionKernels.Rounds; round++)
                {
                    _globalRows!(new Index1D(rows), searched[k].Vectors.View, _globalWork.View, _p, k * Av1GlobalMotionKernels.ResultInts, rowsAt, round);
                    _solveGlobal!(new Index1D(1), _globalWork.View, _p, k * Av1GlobalMotionKernels.ResultInts, rowsAt, round, AffineModels ? 1 : 0);
                }
            models = Av1GlobalModels.Of(searched.Select(s => s.Name).ToArray(), await _globalWork.View.SubView(0, rowsAt).CopyToHostAsync());
        }
        await PlaceModelsAsync(models);
    }

    /// <summary>The picture's movement against its references to the frame meta, for the vectors and the prediction, and to the frame's syntax.</summary>
    private async Task PlaceModelsAsync(Av1GlobalModels models)
    {
        if ((models.Mask | _p.GlobalModels) != 0)
        {
            await _acc.SynchronizeAsync();   // (kernels that read the last ones)
            int[] header = models.Header(), warps = models.Warps();
            foreach (var buffer in new[] { _constants!, _meta! })
            {
                buffer.View.SubView(Av1FrameMeta.GmType, header.Length).CopyFromCPU(header);   // (the constants have the frame meta first: Av1InterEncodeKernels.MetaAt)
                buffer.View.SubView(Av1FrameMeta.GmWarp, warps.Length).CopyFromCPU(warps);
            }
        }
        _p.GlobalModels = models.Mask;
        SetSyntax(LastSyntax with { Models = models.Mask == 0 ? null : models, ModelsBefore = Continues(keyFrame: false) ? _keptModels[_references.Context] : null });
    }

    /// <summary>The vectors and filters of the blocks that move as the picture does, after blocks were merged or filters chosen.</summary>
    private void SettleGlobalBlocks()
    {
        if (_p.GlobalModels != 0)
            _settleGlobal!(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi!.View, _constants!.View, _p, LastSyntax.Filter == Av1InterEncodeKernels.SwitchableFilter ? 1 : 0);
    }

    private async Task LoadHalvesAsync()
        => _halves ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(TransformedCosts ? Av1InterEncodeKernels.HalvesTransformedKernel : Av1InterEncodeKernels.HalvesKernel);

    private Task LoadVectorChoiceAsync()
    {
        var a = _acc;
        return _applyVectors != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _chooseVectors = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>(Av1VectorChoiceKernels.ChooseKernel),
            async () => _applyVectors = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1VectorChoiceKernels.ApplyKernel));
    }

    private Task LoadNarrowAsync()
    {
        var a = _acc;
        return _applyNarrow != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _chooseNarrow = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>(Av1NarrowBlockKernels.ChooseKernel),
            async () => _applyNarrow = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1NarrowBlockKernels.ApplyKernel));
    }

    private Task LoadShapesAsync()
    {
        var a = _acc;
        return _applyShapes != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _chooseShapes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<short>, ArrayView<byte>, Av1ResidualArgs>(Av1BlockShapeKernels.ChooseKernel),
            async () => _applyShapes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int>(Av1BlockShapeKernels.ApplyKernel));
    }

    private Task LoadPairsAsync()
    {
        var a = _acc;
        return _pairInfo != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _choosePair = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int, int, int>(TransformedCosts ? Av1InterEncodeKernels.PairTransformedKernel : Av1InterEncodeKernels.PairKernel),
            async () => _pairInfo = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.PairInfoKernel));
    }

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int, int, int>? _chooseMask;

    private async Task LoadMasksAsync()
        => _chooseMask ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
            Av1FrameSeqEncodeParams, int, int, int, int>(Av1MaskKernels.ChooseKernel);

    /// <summary>The blocks that a mask divides between two references, to the mode info; the task has how many there are, and how many of them had one. After the filters, before the prediction.</summary>
    private async Task<Task<int[]>> ChooseMasksAsync(int qAc, int second)
    {
        await LoadMasksAsync();
        _maskCount.View.MemSetToZero();
        _chooseMask!(new Index1D(_p.FrameMiCols * _p.FrameMiRows / 4), _reference!.View, _meta!.View, _tables.View, _prices!.View, _source!.View, _mi!.View, _maskCount.View, _p, second,
            Math.Max(1, (int)(qAc * 512 / MaskCostDivisor)), MaskPairBits, 0);
        return _maskCount.CopyToHostAsync();
    }

    private Task LoadFiltersAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => _filterErrors = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.FilterErrorKernel),
            async () => _chooseFilter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams, int, int>(Av1InterEncodeKernels.ChooseFilterKernel),
            async () => _applyFilter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.ApplyFilterKernel));
    }

    private Task LoadDropAsync()
    {
        var a = _acc;
        return KernelLoadBatch.TogetherAsync(a,
            async () => _dropGains = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1FrameSeqEncodeParams>(Av1DropKernels.GainsKernel),
            async () => _dropApply = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1ResidualArgs>(Av1DropKernels.ApplyKernel));
    }

    private Task LoadLargeTransformsAsync()
    {
        var a = _acc;
        _cosines ??= a.Allocate1D(Av1LargeTransformKernels.Cosines());
        return KernelLoadBatch.TogetherAsync(a,
            async () => _candidates = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeTransformKernels.CandidatesKernel),
            async () => _largeResidual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1LargeTransformArgs>(Av1LargeTransformKernels.ResidualKernel),
            async () => _transform = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int>(Av1LargeTransformKernels.TransformKernel),
            async () => _candidateLevels = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeTransformKernels.LevelsKernel),
            async () => _choose = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1LargeTransformArgs>(Av1LargeTransformKernels.ChooseKernel),
            async () => _keep = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeTransformKernels.KeepKernel),
            async () => _place = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeTransformKernels.PlaceKernel),
            async () => _records = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeTransformKernels.RecordsKernel),
            LoadInverseAsync,
            async () => _largeReconstruct = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                Av1LargeTransformArgs>(Av1LargeTransformKernels.ReconstructKernel),
            LoadCoefficientsAsync);
    }

    /// <summary>
    /// Takes a key frame's reconstruction (<see cref="Av1KeyframeEncoderGpu.ReconView"/> of the same picture size, quantizer and
    /// tile grid) as the reference of the next frame.
    /// </summary>
    public void SetReference(ArrayView1D<byte, Stride1D.Dense> recon, int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        if (Format.SuperResolution != 0 | Format.Resizes) throw new InvalidOperationException("Where frames have several sizes the key frames come from this encoder.");
        Prepare(width, height, baseQIndex, tiles);
        if (recon.Length != _frameInts) throw new ArgumentException("The reconstruction has another layout than this picture size.", nameof(recon));
        _toSamples(new Index1D(checked((int)recon.Length)), recon, Slot(0));
        _hasReference = true;
        _references = References.One(-1, layers: Layers) with { Key = _keepsKey ? 0 : -1 };   // that encoder keeps no probabilities with its frames
        _lastSlot = 0;
        _undo = null;
    }

    /// <summary>
    /// The temporal unit (Temporal Delimiter + Frame OBU) of an inter frame: a sub-pixel motion vector per 16x16 or 8x8 block, found on
    /// the luma, and the residual. The planes are 4:2:0, or as <see cref="Format"/> says, tightly packed; samples of more than 8 bits (<see cref="Format"/>) take two bytes, the low one
    /// first. The frame's reconstruction becomes the next frame's reference.
    /// </summary>
    public async Task<byte[]> EncodeFrameAsync(
        ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        await StartAsync(width, height, baseQIndex, tiles);
        TakePlanes(y, u, v);
        int length = await EncodeSourceAsync(baseQIndex, tiles, _out!.View, 100);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// The same for planes on the accelerator, into <paramref name="output"/> (at least
    /// <see cref="Av1KeyframeEncoderGpu.GetMaxEncodedSize"/> bytes) on the accelerator; returns the temporal unit's length. 0, with
    /// nothing encoded and the reference kept: more than <paramref name="maxIntraPercent"/> percent of the picture is new (a scene
    /// cut), which the caller codes better as a key frame.
    /// </summary>
    public async Task<int> EncodeFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int baseQIndex, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output, int maxIntraPercent = 100)
    {
        await StartAsync(width, height, baseQIndex, tiles);
        if (output.Length < Av1KeyframeEncoderGpu.MaxEncodedSize(width, height, Format.Chroma)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        TakePlanes(y, u, v);
        return await EncodeSourceAsync(baseQIndex, tiles, output, maxIntraPercent);
    }

    /// <summary>Encodes the planes in <c>_source</c> into <paramref name="output"/>; returns the temporal unit's length (0: see <c>maxIntraPercent</c> above).</summary>
    private async Task<int> EncodeSourceAsync(int baseQIndex, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output, int maxIntraPercent)
    {
        if (KeyFramesOnly) throw new InvalidOperationException("This encoder is for key frames only.");
        if (!_hasReference) throw new InvalidOperationException("No reference: call SetReference with the key frame's reconstruction first.");
        await TimeAsync(null);
        int width = _p.Width, height = _p.Height;
        SourcePyramid();   // motion search: then in each reference
        _hint = _references.Next + (CodeAhead ?? 0);
        var before = _references;
        if (TemporalLayer < 0 | TemporalLayer >= Layers | SwitchFrame & TemporalLayer > 0) throw new InvalidOperationException($"No frame of layer {TemporalLayer} can be coded here.");
        var known = InReach(before.OfLayer(TemporalLayer, _keepsOlder, AdaptProbabilities), _hint);
        bool kept = Layers == 1 | TemporalLayer < Layers - 1;
        bool older = known.Older != known.Last, ahead = known.Ahead.Length > 0, hidden = CodeAhead != null;
        bool third = ahead || known.Third != known.Last && known.Third != known.Older, pairs = (older | third) & CompoundPrediction;   // the key frame, as long as it is not the older one itself
        if (hidden && known.Ahead.Length >= _mostAhead) throw new InvalidOperationException("As many frames as FramesAhead wait to be shown.");
        int target = FreeSlot(known);
        if (_hints && Math.Max(_hint - known.Hints[known.Last], ahead ? known.Hints[known.Ahead[^1]] - _hint : 0) >= Av1OrderHints.Reach)
            throw new InvalidOperationException($"With OrderHints a frame is coded less than {Av1OrderHints.Reach} frames ahead (CodeAhead).");
        PlaceReferences(known);
        if (SwitchFrame & (hidden | ahead)) throw new InvalidOperationException(StillWaiting);   // it takes every slot
        if (hidden & Layers > 1) throw new InvalidOperationException("With temporal layers no frame is coded ahead.");
        _references = known;
        bool resilient = ErrorResilient | SwitchFrame, mayWarp = UsesWarpedMotion & !resilient & baseQIndex > 0 & !_scaled;
        bool byThird = ahead | !older;   // LAST_FRAME's partner in a block of two references: where nothing is ahead the older one, which is nearer than the key frame (and SkipModeFrame)
        int second = byThird ? Av1InterEncodeKernels.AheadFrame : Av1InterEncodeKernels.OlderFrame;
        SetSyntax(new(HighPrecisionVectors & SubPixelMotion & baseQIndex < HighPrecisionLimit, FrameFilter ?? (InterpolationFilters ? Av1InterEncodeKernels.SwitchableFilter : 0),
            SlotsOf(known, target, hidden) with { Kept = kept, Layer = TemporalLayer }, pairs, TransformTypes & baseQIndex > 0,
            OverlappedBlocks & baseQIndex > 0 | mayWarp, SkipModes: pairs & _hints, SelectTransforms: SplitTransforms & baseQIndex > 0, Warps: mayWarp, EarlierVectors: !resilient && ProjectVectors(known),
            Kind: SwitchFrame ? Av1BetweenKind.Switch : Av1BetweenKind.Inter, Resilient: resilient, OwnProbabilities: FrameParallel, SkipModeWith: pairs & _hints ? second : 0));
        await PlaceQuantizersAsync(Segments, Superblocks, name => known.Named(name) == known.Last ? Av1InterEncodeKernels.LastFrame : name);
        bool rules = LastSegments is { Rules: true }, still = LastSegments is { Still: true };
        if (still) await LoadStillAsync();
        bool mayMove = GlobalMotion & ToolPrices & baseQIndex > 0 & !_scaled & !rules;
        int choiceStep = await ChoiceStepAsync(baseQIndex), newMvCost = choiceStep * 3 / 2;   // as the VP9 encoder's cost of a coded vector
        if (older | third)
        {
            await LoadReferenceChoiceAsync();   // loaded already, unless the options changed since
            if (older)
            {
                SearchMotion(Slot(known.Older), newMvCost);
                if (rules) ApplyRules(Av1InterEncodeKernels.OlderFrame);
                (_mvs, _olderMvs, _costs, _olderCosts) = (_olderMvs, _mvs, _olderCosts, _costs);
                (_mvs8, _olderMvs8, _costs8, _olderCosts8) = (_olderMvs8, _mvs8, _olderCosts8, _costs8);
            }
            if (third)
            {
                SearchMotion(Slot(known.Third), newMvCost);
                if (rules) ApplyRules(Av1InterEncodeKernels.AheadFrame);
                (_mvs, _aheadMvs, _costs, _aheadCosts) = (_aheadMvs, _mvs, _aheadCosts, _costs);
                (_mvs8, _aheadMvs8, _costs8, _aheadCosts8) = (_aheadMvs8, _mvs8, _aheadCosts8, _costs8);
            }
            SearchMotion(Slot(known.Last), newMvCost);
            if (rules) ApplyRules(Av1InterEncodeKernels.LastFrame);
            await FindGlobalMotionAsync(mayMove, older, third);
            if (AskEveryStart & ToolPrices & baseQIndex > 0)
            {
                (_lastMvs ??= _acc.Allocate1D<int>(_mvs!.Length)).View.CopyFrom(_mvs!.View);
                if (SmallBlocks) (_lastMvs8 ??= _acc.Allocate1D<int>(_mvs8!.Length)).View.CopyFrom(_mvs8!.View);
            }
            int bias = (int)(choiceStep * OlderSteps);
            if (pairs)
            {
                await LoadPairsAsync();
                int pairBias = (int)(choiceStep * CompoundSteps), weightBias = _weights ? (int)(choiceStep * WeightSteps) : -1;
                var (otherMvs, otherCosts, otherMvs8, otherCosts8) = byThird ? (_aheadMvs, _aheadCosts, _aheadMvs8, _aheadCosts8) : (_olderMvs, _olderCosts, _olderMvs8, _olderCosts8);
                _choosePair!(new Index1D(checked((int)_mvs!.Length)), _reference!.View, _meta!.View, _tables.View, _source.View, _mvs.View, _costs!.View, otherMvs!.View, otherCosts!.View,
                    _p, pairBias, bias, 16, second, weightBias);
                if (SmallBlocks)
                    _choosePair(new Index1D(checked((int)_mvs8!.Length)), _reference.View, _meta.View, _tables.View, _source.View, _mvs8.View, _costs8!.View, otherMvs8!.View, otherCosts8!.View,
                        _p, pairBias, bias, 8, second, weightBias);
            }
            void Choose(ArrayView1D<int, Stride1D.Dense> mvs, ArrayView1D<int, Stride1D.Dense> costs, ArrayView1D<int, Stride1D.Dense> mvs8, ArrayView1D<int, Stride1D.Dense> costs8, int mark)
            {
                _chooseReference!(new Index1D(checked((int)_mvs!.Length)), _mvs.View, _costs!.View, mvs, costs, bias, mark);
                if (SmallBlocks) _chooseReference(new Index1D(checked((int)_mvs8!.Length)), _mvs8.View, _costs8!.View, mvs8, costs8, bias, mark);
            }
            if (older) Choose(_olderMvs!.View, _olderCosts!.View, _olderMvs8!.View, _olderCosts8!.View, Av1InterEncodeKernels.OlderMark);
            if (third) Choose(_aheadMvs!.View, _aheadCosts!.View, _aheadMvs8!.View, _aheadCosts8!.View, Av1InterEncodeKernels.AheadMark);
        }
        else
        {
            SearchMotion(Slot(known.Last), newMvCost);
            if (rules) ApplyRules(Av1InterEncodeKernels.LastFrame);
            await FindGlobalMotionAsync(mayMove, false, false);
        }
        await TimeAsync("motion search");
        // the quantizer's steps (the frame's base_q_idx: a frame parameter, as the key frame encoder's)
        int qDc = DcStep(baseQIndex), qAc = AcStep(baseQIndex);
        bool shapes = SmallBlocks & ShapePrices & baseQIndex > 0;
        if (shapes) await ChooseShapesAsync(qDc, qAc, (int)(choiceStep * SplitSteps));
        else if (SmallBlocks)
        {
            await LoadPositionSplitAsync();
            _split(new Index1D(checked((int)_mvs!.Length)), _mvs.View, _costs!.View, _mvs8!.View, _costs8!.View, _p, (int)(choiceStep * SplitSteps));
        }
        if (SmallBlocks & RectangularBlocks & baseQIndex > 0 & !shapes)
        {
            await LoadHalvesAsync();
            _halves!(new Index1D(checked((int)_mvs!.Length)), _reference!.View, _meta!.View, _tables.View, _source.View, _mvs.View, _costs!.View, _mvs8!.View, _mvs8Next!.View, _p,
                (int)(choiceStep * HalvesSteps), newMvCost);
            (_mvs8, _mvs8Next) = (_mvs8Next, _mvs8);
        }

        await TimeAsync("shapes");
        // where the picture is new: intra blocks
        _undo = null;
        LastIntraPositions = 0;
        if (rules) _segmentRule!(new Index1D(checked((int)_mvs!.Length)), _constants!.View, _mvs.View, _costs!.View, _p, 16, -1);
        if (IntraBlocks | LastSegments is { Intra: true })
        {
            _intraCount.View.MemSetToZero();
            _intra(new Index1D(checked((int)_mvs!.Length)), _source.View, _mvs.View, _costs!.View, _intraCount.View, _p, newMvCost, IntraModes ? 1 : 0);
            LastIntraPositions = (await _intraCount.CopyToHostAsync())[0];
            if (100L * LastIntraPositions > (long)maxIntraPercent * _mvs.Length) return 0;
        }

        // the decoder's own prediction of every inter block, then the residual on it: this frame's reconstruction
        PlaceBlocks();
        Task<int[]>? pairCount = null;
        bool byPrice = ToolPrices & baseQIndex > 0;
        if (pairs | (byPrice & (older | third)))
        {
            await LoadPairsAsync();
            _pairCount.View.MemSetToZero();
            _pairInfo!(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi!.View, _mvs.View, _mvs8!.View, (byThird ? _aheadMvs : _olderMvs)!.View, (byThird ? _aheadMvs8 : _olderMvs8)!.View,
                _pairCount.View, _p, second);
            pairCount = _pairCount.CopyToHostAsync();
            if (AskEveryStart & byPrice)
            {
                _otherVectors ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1InterEncodeKernels.LastVectorKernel);
                _otherVectors(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi!.View, _mvs.View, _lastMvs!.View, (_lastMvs8 ??= _acc.Allocate1D<int>(_mvs8!.Length)).View, _p, second);
            }
        }
        StartPrices();
        if (VectorPrices & baseQIndex > 0) await ChooseVectorsAsync(qDc, qAc);
        await TimeAsync("vectors by price");
        var filtersUsed = InterpolationFilters | FrameFilter != null ? ChooseFilters(qAc) : null;
        await TimeAsync("filters of blocks");
        var maskCount = pairs & UsesMasks & baseQIndex > 0 & !byPrice ? await ChooseMasksAsync(qAc, second) : null;
        for (int plane = 0; plane < 3; plane++) Predict(plane);
        await TimeAsync("prediction, masks");
        var alternativeCount = byPrice ? await ChooseAlternativesAsync(new LaunchPacer(_acc), qDc, qAc, older | third, pairs, second, AskEveryReference & older & third) : null;
        await TimeAsync("alternatives");
        bool again = VectorsAgain & VectorPrices & !LastSyntax.Warps;   // (a warped block's model comes from its neighbours' vectors, and its own)
        if ((again | PairVectors & pairs) & byPrice & (older | third))
        {
            if (again) await ChooseVectorsAsync(qDc, qAc);
            if (PairVectors & pairs)
            {
                var pacer = new LaunchPacer(_acc);
                var info = _mi!.View.SubView(0, (long)_p.FrameMiCols * _p.FrameMiRows * Av1Mi.Stride);
                for (int turn = 0; turn < 2; turn++)
                {
                    _keptInfo!.View.SubView(0, info.Length).CopyFrom(info);
                    await ChoosePairVectorsAsync(pacer, qDc, qAc, turn, VectorStayBits);
                }
            }
            if (filtersUsed != null)
            {
                await filtersUsed;
                filtersUsed = ChooseFilters(qAc);
                if (LastSyntax.Warps)
                {
                    _warpedFilters ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(Av1PairVectorKernels.WarpedFilterKernel);
                    _warpedFilters(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _mi!.View);
                }
                SettleGlobalBlocks();
            }
            for (int plane = 0; plane < 3; plane++) Predict(plane);
        }
        await TimeAsync("vectors again, pairs");
        var warpCount = LastSyntax.Warps & !byPrice ? await ChooseWarpsAsync(qAc) : null;
        var overlapCount = OverlappedBlocks & baseQIndex > 0 & !byPrice ? await ChooseOverlapAsync(qAc) : null;
        // no block is moved as the picture is: then it need not be said, and GLOBALMV is a zero vector's again
        if (_p.GlobalModels != 0 && (await alternativeCount!)[2 * Av1AlternativeKernels.Global] == 0) await PlaceModelsAsync(Av1GlobalModels.None);
        var narrowCount = _p.Narrow != 0 & baseQIndex > 0 ? await DivideBlocksAsync(qDc, qAc) : null;
        await TimeAsync("narrow blocks");
        Task<int[]>? splitCount = null;
        if (baseQIndex == 0) await CodeLosslessAsync();
        else
        {
            bool drop = DropLambdaDivisor > 0;
            if (LargeTransforms | drop | still | _scaled) (_prediction ??= _acc.Allocate1D<int>(_frameInts)).View.CopyFrom(Frame);
            if (LumaSteps != null) await KeepLumaAsync("the prediction");
            int positions = checked((int)_mvs!.Length), wave = Math.Min(ResidualWave, positions);
            var pacer = new LaunchPacer(_acc);
            if (LastSyntax.AllTypes) await ChooseTypesAsync(pacer, qDc, qAc);
            if (LastSyntax.SelectTransforms) await ChooseSplitsAsync(pacer, qDc, qAc);
            await TimeAsync("transform types and sizes");
            var residual = LastSyntax.SelectTransforms ? _splitResidual : LastSyntax.AllTypes | TypedResiduals ? _typedResidual : _residual;
            for (int at = 0; at < positions; at += wave)
            {
                residual(new Index1D(Math.Min(wave, positions - at)), _source.View, _frame!.View, _coefs!.View,
                    _xfInt!.View, _xfShort!.View, _tables.View, _mi!.View,
                    new Av1ResidualArgs(_p, at, _coefStride, -1, _intraScratchAt, 0, qDc, qAc, InterTrim ? DropLambda(qAc) : 0, InterDeadZone));
                await pacer.LaunchedAsync();
            }
            if (drop) await DropResidualsAsync(pacer, qAc);
            else if (still) DropStill();
            await TimeAsync("residual");
            if (LargeTransforms) await CodeLargeBlocksAsync(pacer, qDc, qAc);   // before the intra blocks, which predict from this
            await TimeAsync("large blocks");
            if (LargeBlocks & _scaled)
            {
                FindSkipped();
                for (int log2 = 1; log2 <= 3; log2++) Merge(log2);
                await PredictMergedAsync(pacer);
            }
            if (LastIntraPositions > 0) await ReconstructIntraAsync(pacer, qDc, qAc);
            FindSkipped();
            if (LastSyntax.SelectTransforms) splitCount = _splitCount.CopyToHostAsync();
        }
        await TimeAsync("intra blocks");
        await DecideModesAsync();   // before the filter, which knows the blocks' sizes
        await TimeAsync("merging, modes");
        SettleQuantizers();
        if (LumaSteps != null) await KeepLumaAsync("before the filters");
        await FilterAsync();
        await TimeAsync("frame filters");
        int warps = warpCount != null ? (await warpCount)[0] : 0, newPairs = maskCount != null ? (await maskCount)[1] : 0, overlaps = overlapCount != null ? (await overlapCount)[0] : 0;
        int changed = warps + newPairs + (narrowCount != null ? (await narrowCount).Sum() : 0);
        if (alternativeCount != null)
        {
            int[] taken = await alternativeCount;
            warps = taken[2 * Av1AlternativeKernels.Warp];
            overlaps = taken[2 * Av1AlternativeKernels.Overlap];
            for (int kind = 0; kind < Av1AlternativeKernels.Kinds; kind++)
            {
                changed += taken[2 * kind];
                newPairs += taken[2 * kind + 1];   // fewer than none, where blocks of two references have one now
            }
        }
        if (filtersUsed != null & FrameFilter == null)
        {
            // one filter in the whole frame: its header says it, and no block. Where every block says its own, warped ones have the usual one, and so do those that
            // did not move before they had another reference or a second one, or were divided, or do not since
            int[] used = await filtersUsed!;
            int one = Math.Max(0, Array.FindIndex(used, n => n != 0));
            if (used.Count(n => n != 0) < 2 & (one == 0 | changed == 0)) SetSyntax(LastSyntax with { Filter = one });
        }

        if (pairCount != null && (await pairCount)[0] + newPairs == 0) SetSyntax(LastSyntax with { Pairs = false });   // no block says anything
        if (LastSyntax.Overlaps) SetSyntax(LastSyntax with { Overlaps = overlaps + warps > 0, Warps = warps > 0 });
        if (LastSyntax.Warps) _warpModels!(new Index1D(_p.FrameMiCols * _p.FrameMiRows / 4), _meta!.View, _mi!.View, _tables.View, _p, 0, 0);   // which blocks say one of three modes, now that all sizes are settled
        if (splitCount != null && (await splitCount).Sum() == 0) SetSyntax(LastSyntax with { SelectTransforms = false });

        KeepVectors(target);
        KeepSegments(target);
        _keptModels[ContextPlace(target)] = LastSyntax.Models;
        await TimeAsync("header, kept vectors");
        int length = await EncodeSymbolsAsync(width, height, tiles, output, target);
        await TimeAsync("bytes together");
        _undo = before;
        KeepFrame(target);
        _lastSlot = target;
        var after = known.WithFrame(target, _hint, FilmGrain, LastSegments);
        if (hidden) _references = after with { Ahead = known.Ahead.Prepend(target).ToArray(), Open = true };
        else if (SwitchFrame) _references = known.WithEvery(target, -1, _hint, FilmGrain, LastSegments, intra: false, AdaptProbabilities ? ContextPlace(target) : -1);
        else if (!kept) _references = before with { Next = _hint + 1 };
        else if (Layers > 1)
        {
            var layers = (int[])known.Layers!.Clone();
            layers[TemporalLayer] = target;
            _references = after with { Next = _hint + 1, Layers = layers };
        }
        else TakeLast(after with { Next = _hint + 1 }, target, AdaptProbabilities ? ContextPlace(target) : -1);
        return length;
    }

    /// <summary>The frame just coded, which is finished, to <paramref name="target"/>.</summary>
    private void KeepFrame(int target)
    {
        if (_sized != null)
        {
            _sized.Keep(target, _wide?.Frame ?? Frame, Shown, RenderSize ?? (_wide?.P.Width ?? _p.Width, _p.Height), _p.FrameMiCols, _p.FrameMiRows);
            if (KeyFramesOnly) return;
            if (_wide != null) _scaler!.Planes(_wide.Frame, _wide.P, true, Slot(target), _p, true);   // also the even chroma of a stream that has none
            else Slot(target).CopyFrom(Frame);
        }
        else if (_slotCount == 1) (_reference, _frame) = (_frame, _reference);
        else Slot(target).CopyFrom(Frame);
    }

    private static IEnumerable<int> SlotsIn(References at) => new[] { at.Last, at.Older, at.Key >= 0 ? at.Key : at.Last }.Concat(at.Ahead).Concat(at.Layers ?? System.Array.Empty<int>()).Distinct();

    /// <summary>Whether the frame that is coded predicts from a reference of another size.</summary>
    private bool AnyScaled(References at) => _sized != null && Enumerable.Range(1, 7).Any(name => _sized.Scaled(at.Named(name), _p.Width, _p.Height));

    /// <summary>The name of the first reference that is as large as the frame, and to be shown as large (0: none).</summary>
    private int SizeOf(References at)
        => _sized == null ? 0 : Enumerable.Range(1, 7).FirstOrDefault(name => _sized[at.Named(name)] is var r && (r.Layout.Width, r.Layout.Height) == (Shown.Width, Shown.Height)
            && r.Render == (RenderSize ?? (Shown.Width, Shown.Height)));

    /// <summary>The shown frame in <paramref name="slot"/> is the last one from now on, and the older reference when it is time for the next.</summary>
    private void TakeLast(References at, int slot, int context)
    {
        bool becomesOlder = !_keepsOlder | at.SinceOlder + 1 >= OlderInterval;
        _references = at with { Last = slot, Older = becomesOlder ? slot : at.Older, SinceOlder = becomesOlder ? 0 : at.SinceOlder + 1, Context = context, Open = false };
    }

    /// <summary>
    /// <paramref name="at"/> for the frame shown at <paramref name="hint"/>: without the older reference where order hints cannot say how far back it is (repeated frames count, but do not
    /// renew it). The next shown frame leaves a new one. The key frame that far back is given up.
    /// </summary>
    private References InReach(References at, int hint)
    {
        if (_hints && hint - at.Hints[at.Older] >= Av1OrderHints.Reach) at = at with { Older = at.Last };
        return _hints && at.Key >= 0 && hint - at.Hints[at.Key] >= Av1OrderHints.Reach ? at with { Key = -1 } : at;
    }

    /// <summary>A slot that is no reference: the only one, or one of <c>_slotCount</c>, which has one more than there can be references.</summary>
    private int FreeSlot(References at)
    {
        int slot = 0;
        while (_slotCount > 1 && (slot == at.Last || slot == at.Older || slot == at.Key || at.Ahead.Contains(slot) || at.Layers?.Contains(slot) == true)) slot++;
        return slot;
    }

    private static Av1FrameSlots SlotsOf(References at, int target, bool hidden) => new(at.Last, at.Older, at.Third, target, hidden, at.Open);

    /// <summary>Where the probabilities are kept that a frame in <paramref name="slot"/> ends with.</summary>
    private int ContextPlace(int slot) => _slotCount > 1 ? slot : _references.Context == 0 ? 1 : 0;

    /// <summary>The references' planes to the frame meta that the predictions read.</summary>
    private void PlaceReferences(References at)
    {
        _scaled = AnyScaled(at);
        bool distances = _weights | _earlier;
        if (_slotCount == 1 & !distances) return;
        bool mirrored = _hints & at.Ahead.Length > 0;
        if (mirrored != _mirrored) _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.RefSignBias + Av1InterEncodeKernels.AheadFrame, 1), mirrored ? 1 : 0);
        _mirrored = mirrored;
        foreach (var (name, slot) in new[] { (1, at.Last), (Av1InterEncodeKernels.OlderFrame, at.Older), (Av1InterEncodeKernels.AheadFrame, at.Third) })
        {
            // counted from the frame being coded, whose own is 0: the kernels ask for distances only
            int distance = Av1OrderHints.Coded(at.Hints[slot] - _hint);
            if (distances && _distances[name] != distance)
            {
                foreach (var buffer in new[] { _constants!, _meta! }) _fill(new Index1D(1), buffer.View.SubView(Av1FrameMeta.RefOrderHint + name, 1), distance);
                _distances[name] = distance;
            }
            if (_slotCount == 1 || _placed[name] == slot) continue;
            for (int plane = 0; plane < 3; plane++)
            {
                int planeAt = slot * _slotInts + (plane == 0 ? 0 : plane == 1 ? _p.ReconUOff : _p.ReconVOff);
                foreach (var buffer in new[] { _constants!, _meta! }) _fill(new Index1D(1), buffer.View.SubView(Av1FrameMeta.RefPlaneAt + name * 3 + plane, 1), planeAt);
            }
            _placed[name] = slot;
        }
    }

    /// <summary>A new stream begins: nothing of the last one is a reference, and what of it was still to be shown is given up.</summary>
    internal void Restart()
    {
        _references = References.One(-1);
        _lastSlot = 0;
        _undo = null;
        _hasReference = false;
        CodeAhead = null;
    }

    /// <summary>
    /// The nearest frame that was coded ahead (<see cref="CodeAhead"/>) is shown now: what the stream says for it, a few bytes. It is the last frame for those after it.
    /// </summary>
    internal byte[] ShowAhead()
    {
        var at = _references;
        if (at.Ahead.Length == 0) throw new InvalidOperationException("No frame was coded ahead.");
        int slot = at.Ahead[0];
        byte[] unit = Av1KeyframeFraming.BuildShowExistingFrame(slot, at.Open);
        _undo = null;
        _lastSlot = slot;
        TakeLast(at with { Ahead = at.Ahead[1..], Next = at.Hints[slot] + 1 }, slot, AdaptProbabilities ? slot : -1);
        return unit;
    }

    /// <summary>The source's luma in bytes, and at half and at quarter size: before <see cref="SearchMotion"/>.</summary>
    private void SourcePyramid()
    {
        int width = _p.Width, height = _p.Height;
        _luma(new Index1D(width * height), _source!.View, _sourceLuma!.View, width, width, _p.BitDepth - 8);
        _downsample(new Index1D(_halfW * _halfH), _sourceLuma.View, _half!.View, 0, width, width, height, 0, _halfW);
        _downsample(new Index1D(_quarterW * _quarterH), _half.View, _quarter!.View, 0, _halfW, _halfW, _halfH, 0, _quarterW);
    }

    /// <summary>
    /// The vectors of the 16x16 positions, and with <see cref="SmallBlocks"/> and <paramref name="units"/> of the 8x8 units, into <paramref name="reference"/>, a
    /// frame in the reference's layout: to <c>_mvs</c> and <c>_mvs8</c>, their costs to <c>_costs</c> and <c>_costs8</c>. After <see cref="SourcePyramid"/> (source, then reference, in each
    /// level's buffer); coarse to fine, in bytes, the samples' upper eight bits.
    /// </summary>
    private void SearchMotion(ArrayView1D<int, Stride1D.Dense> reference, int newMvCost, bool units = true)
    {
        int width = _p.Width, height = _p.Height, half = _halfW * _halfH, quarter = _quarterW * _quarterH;
        _luma(new Index1D(width * height), reference, _referenceLuma!.View, width, _p.ReconWidth, _p.BitDepth - 8);
        _downsample(new Index1D(half), _referenceLuma.View, _half!.View, 0, width, width, height, half, _halfW);
        // the quarter level reads the half level's buffer and writes its own
        _downsample(new Index1D(quarter), _half.View, _quarter!.View, half, _halfW, _halfW, _halfH, quarter, _quarterW);
        _fullPel(new Index1D(checked((int)_mvs!.Length)), _quarter.View, _half.View, _sourceLuma!.View, _referenceLuma.View, _searchArgs!.View, _mvs.View);

        // half pixels, quarter pixels and eighths, then the neighbours' vectors, each pass from the last one's result
        foreach (int pass in SubPixelPasses()) RefinePositions(reference, pass, newMvCost);
        for (int pass = Av1InterEncodeKernels.RefineMerge; pass < Av1InterEncodeKernels.RefinePasses; pass++) RefinePositions(reference, pass, newMvCost);
        if (!SmallBlocks | !units) return;
        // the 8x8 units' own vectors: from the positions around (a distance of two units), then whole pixels and their parts, then the units around
        _unitMotion(new Index1D(checked((int)_mvs8!.Length)), _mvs.View, _mvs8.View, _p);
        RefineUnits(reference, Av1InterEncodeKernels.RefineMerge + 1, newMvCost);
        RefineUnits(reference, Av1InterEncodeKernels.RefineWhole, newMvCost);
        foreach (int pass in SubPixelPasses()) RefineUnits(reference, pass, newMvCost);
        RefineUnits(reference, Av1InterEncodeKernels.RefineMerge + 2, newMvCost);
    }

    /// <summary>The decoder's own prediction of a plane's inter blocks, with the vectors, sizes and filters in the mode info, to <c>_frame</c>.</summary>
    private void Predict(int plane, MemoryBuffer1D<int, Stride1D.Dense>? to = null) => Predict(plane, (to ?? _frame!).View, _mi!.View);

    /// <summary>The same with other blocks (<paramref name="mi"/>), to another place.</summary>
    private void Predict(int plane, ArrayView<int> to, ArrayView<int> mi)
    {
        // (where nothing is scaled, those in the frame's size are the same, and _meta has the models of the warped blocks behind it)
        if (_scaled) _sized!.PlaceReferences(_meta!.View, _slotInts);
        var (references, meta) = _scaled ? (_sized!.References, _sized.Meta) : (_reference!.View, _meta!.View);
        _predict(new Index1D((_p.ReconWidth >> Av1InterEncodeKernels.SsX(_p, plane)) * (_p.ReconHeight >> Av1InterEncodeKernels.SsY(_p, plane))), to, references, meta, mi, _tables.View, _noMask!.View, plane);
    }

    /// <summary>
    /// A lossless frame's blocks (Av1LosslessKernels): each position's choice among its inter blocks, whose prediction is in <c>_frame</c>, and intra ones; what
    /// they leave over; and the reconstruction, which is the source. No block waits for another. After <see cref="StartPrices"/>.
    /// </summary>
    private async Task CodeLosslessAsync(bool keyFrame = false)
    {
        int positions = checked((int)_mvs!.Length), wave = Math.Min(LosslessWave, positions);
        bool palettes = Palette & IntraModes;
        int modes = Av1InterEncodeKernels.Lossless | (ChromaFromLuma ? Av1InterEncodeKernels.WithCfl : 0) | (FilterIntra ? Av1InterEncodeKernels.WithFilterIntra : 0)
            | (IntraEdgeFilter ? Av1InterEncodeKernels.WithEdgeFilter : 0) | (palettes ? Av1InterEncodeKernels.WithPalette : 0) | (keyFrame ? Av1InterEncodeKernels.KeyFrame : 0)
            | (Intra4x4 ? Av1InterEncodeKernels.WithIntra4x4 : 0);
        Av1ResidualArgs Arguments(int at) => new(_p, at, _coefStride, -1, 0, modes, 0, 0, 0, 0, pricesAt: IntraPricesAt);
        var pacer = new LaunchPacer(_acc);
        _intraTables.View.SubView(IntraPricesAt, _prices!.Length).CopyFrom(_prices.View);
        if (palettes) await ChoosePalettesAsync(pacer, 0, 0, splitBits: 1);
        _losslessScratch ??= _acc.Allocate1D<int>((long)wave * Av1LosslessKernels.ScratchInts);
        for (int at = 0; at < positions; at += wave)
        {
            _chooseLossless(new Index1D(Math.Min(wave, positions - at)), _source!.View, _frame!.View, _intraTables.View, _mi!.View, _losslessScratch.View, Arguments(at));
            await pacer.LaunchedAsync();
        }
        // four 8x8 blocks that were one of 16x16 have chroma of 4x4, for which the filters are shorter: predicted again as the blocks are now
        if (!keyFrame & _p.Monochrome == 0 & _p.FullChroma == 0)
            for (int plane = 1; plane < 3; plane++) Predict(plane);
        for (int at = 0; at < positions; at += wave)
        {
            _losslessResidual(new Index1D(Math.Min(wave, positions - at)), _source!.View, _frame!.View, _tables.View, _mi!.View, _coefs!.View, _losslessScratch.View, Arguments(at));
            await pacer.LaunchedAsync();
        }
        _reconstructLossless(new Index1D(_frameInts), _source!.View, _frame!.View, _p);
    }

    /// <summary>What the frame's header says of its vectors, also for the kernels that choose, price and code them.</summary>
    private void SetSyntax(Av1InterSyntax syntax)
    {
        if (syntax.HighPrecision != LastSyntax.HighPrecision)
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowHp, 1), syntax.HighPrecision ? 1 : 0);
        if (syntax.Pairs != LastSyntax.Pairs)
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.ReferenceMode, 1), syntax.Pairs ? 2 : 0);
        if ((syntax.SkipModes ? syntax.SkipModeWith : 0) != (LastSyntax.SkipModes ? LastSyntax.SkipModeWith : 0))
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SkipModeFlag, 1), syntax.SkipModes ? syntax.SkipModeWith : 0);
        if (syntax.Overlaps != LastSyntax.Overlaps)
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SwitchableMotionMode, 1), syntax.Overlaps ? 1 : 0);
        if (syntax.Warps != LastSyntax.Warps)
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowWarpedMotion, 1), syntax.Warps ? 1 : 0);
        if (syntax.EarlierVectors != LastSyntax.EarlierVectors)
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowRefFrameMvs, 1), syntax.EarlierVectors ? 1 : 0);
        if (syntax.Filter != LastSyntax.Filter)
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.InterpFilterFrame, 1), syntax.Filter);
        _p.AllTypes = syntax.AllTypes ? 1 : 0;
        LastSyntax = syntax;
    }

    /// <summary>The passes of <see cref="Av1InterEncodeKernels.RefineKernel"/> below whole pixels.</summary>
    private IEnumerable<int> SubPixelPasses()
    {
        if (!SubPixelMotion) yield break;
        yield return Av1InterEncodeKernels.RefineHalf;
        yield return Av1InterEncodeKernels.RefineQuarter;
        if (LastSyntax.HighPrecision) yield return Av1InterEncodeKernels.RefineEighth;
    }

    /// <summary>A refinement pass over the 16x16 positions' vectors.</summary>
    private void RefinePositions(ArrayView1D<int, Stride1D.Dense> reference, int pass, int newMvCost)
    {
        _refine(new Index1D(checked((int)_mvs!.Length)), reference, _meta!.View, _tables.View, _source!.View, _mvs.View, _mvsNext!.View, _costs!.View, _p, pass, newMvCost, 16);
        (_mvs, _mvsNext) = (_mvsNext, _mvs);
    }

    /// <summary>A refinement pass over the 8x8 units' vectors.</summary>
    private void RefineUnits(ArrayView1D<int, Stride1D.Dense> reference, int pass, int newMvCost)
    {
        _refine(new Index1D(checked((int)_mvs8!.Length)), reference, _meta!.View, _tables.View, _source!.View, _mvs8.View, _mvs8Next!.View, _costs8!.View, _p, pass, newMvCost, 8);
        (_mvs8, _mvs8Next) = (_mvs8Next, _mvs8);
    }

    /// <summary>The inter blocks' interpolation filters to the mode info; the task has how many blocks that move have each, both directions together. After <see cref="StartPrices"/>.</summary>
    private Task<int[]> ChooseFilters(int qAc)
    {
        int cells = _p.FrameMiCols * _p.FrameMiRows, units = cells / 4;
        _filters ??= _acc.Allocate1D<int>(units);
        _fill(new Index1D(units), _filters.View, FrameFilter * 0x10001 ?? Av1InterEncodeKernels.NoFilters);   // the latter: none has one yet
        if (FrameFilter == null)
        {
            _filtersNext ??= _acc.Allocate1D<int>(units);
            int candidates = UsesDualFilters ? Av1InterEncodeKernels.FilterPairs : Av1InterEncodeKernels.BlockFilters;
            _filterDifferences ??= _acc.Allocate1D<int>((long)units * candidates);
            _filterErrors(new Index1D(checked(units * candidates)), _reference!.View, _meta!.View, _tables.View, _source!.View, _mi!.View, _filterDifferences.View, _p);
            int bitCost = Math.Max(1, (int)(qAc * 512 / FilterCostDivisor));
            for (int pass = 0; pass < 3; pass++)
            {
                _chooseFilter(new Index1D(units), _filterDifferences.View, _prices!.View, _mi.View, _filters!.View, _filtersNext!.View, _p, bitCost, candidates);
                (_filters, _filtersNext) = (_filtersNext, _filters);
            }
        }
        _filterCount.View.MemSetToZero();
        _applyFilter(new Index1D(cells), _mi!.View, _filters!.View, _filterCount.View, _p);
        return _filterCount.CopyToHostAsync();
    }

    /// <summary>
    /// Forgets the last inter frame: the next one is coded from the reference and the probabilities that one was coded from. Once per frame; not for a
    /// key frame, which can be coded again as it is.
    /// </summary>
    internal void UndoFrame()
    {
        if (_undo is not { } undo) throw new InvalidOperationException("No inter frame to undo.");
        _undo = null;
        if (_slotCount == 1) (_reference, _frame) = (_frame, _reference);
        _references = undo;
        _lastSlot = undo.Last;
    }

    /// <summary>Every block's best palettes: they need no neighbour. <paramref name="splitBits"/> above 0: a position's 16x16 block and its four of 8x8.</summary>
    private async Task ChoosePalettesAsync(LaunchPacer pacer, int qDc, int qAc, int splitBits)
    {
        int blocks = checked((int)_mvs!.Length * Av1PaletteKernels.Blocks), threads = checked((int)(_paletteScratch!.Length / Av1PaletteKernels.ScratchInts));
        for (int at = 0; at < blocks; at += threads)
        {
            _choosePalettes(new Index1D(Math.Min(threads, blocks - at)), _source!.View, _mi!.View, _tables.View, _prices!.View, _paletteScratch.View, _xfShort!.View,
                new Av1ResidualArgs(_p, at, _coefStride, -1, 0, IntraTrim ? Av1InterEncodeKernels.WithTrim : 0, qDc, qAc, IntraLambda(qAc), IntraDeadZone, splitBits));
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>The intra blocks, wave by wave (2 * row + column of a tile, all tiles at once): each predicts from the blocks above, to its left and above right.</summary>
    private async Task ReconstructIntraAsync(LaunchPacer pacer, int qDc, int qAc, bool keyFrame = false)
    {
        int cols16 = Av1InterEncodeKernels.IntraTile(_p, out int rows16), tileCount = _p.TileCols * _p.TileRows;
        bool palettes = Palette & IntraModes, prices = PricesIntra;
        if (prices) _intraTables.View.SubView(IntraPricesAt, _prices!.Length).CopyFrom(_prices.View);
        if (palettes) await ChoosePalettesAsync(pacer, qDc, qAc, SmallBlocks ? IntraSplitBits : 0);   // before the waves
        bool below8 = Intra4x4 & IntraModes, halves = IntraRectangles & IntraModes & SmallBlocks, strips = IntraStrips & IntraModes & SmallBlocks & prices;
        // the inter blocks' skip flags, which the prices of the intra blocks next to them ask for
        if (below8 | halves | strips) FindSkipped(keyFrame);
        int modes = !IntraModes ? 0 : Av1InterEncodeKernels.EveryMode | (ChromaFromLuma ? Av1InterEncodeKernels.WithCfl : 0)
            | (FilterIntra ? Av1InterEncodeKernels.WithFilterIntra : 0) | (IntraEdgeFilter ? Av1InterEncodeKernels.WithEdgeFilter : 0)
            | (palettes ? Av1InterEncodeKernels.WithPalette : 0) | (prices ? Av1InterEncodeKernels.WithPrices : 0) | (keyFrame ? Av1InterEncodeKernels.KeyFrame : 0)
            | (below8 ? Av1InterEncodeKernels.WithIntra4x4 : 0) | (IntraTypes ? Av1InterEncodeKernels.WithTypes : 0)
            | (PricesIntra & IntraTrim ? Math.Clamp(IntraRunners, 0, Av1InterEncodeKernels.MostRunners) << Av1InterEncodeKernels.RunnersShift : 0)
            | (strips ? Av1InterEncodeKernels.WithIntraStrips : 0) | (halves & IntraThrees ? Av1InterEncodeKernels.WithIntraThrees : 0)
            | (UsesDepths & SaysSizes(keyFrame) ? Av1InterEncodeKernels.WithDepths : 0) | (BelowLeft ? Av1InterEncodeKernels.WithBelowLeft : 0) | (prices & IntraTrim ? Av1InterEncodeKernels.WithTrim : 0) | (halves ? Av1InterEncodeKernels.WithIntraHalves : 0);
        // with blocks of 32x32 the waves go by those: each one's four positions, then whether it is one block instead
        bool large = keyFrame & UsesLargeIntra;
        int cols = cols16, rows = rows16, threads = _intraThreads;
        if (large)
        {
            AllocateLargeIntra();
            modes |= Av1InterEncodeKernels.WithLarge;
            (cols, rows, threads) = ((cols + 1) / 2, (rows + 1) / 2, _largeIntraWave);
        }
        for (int d = 0; d < 2 * (rows - 1) + cols; d++)
        {
            int positions = Av1InterEncodeKernels.IntraWaveCount(d, cols, rows) * tileCount;   // (a tile of one column has none in every other wave)
            for (int at = 0; at < positions; at += threads)
            {
                int count = Math.Min(threads, positions - at);
                var args = new Av1ResidualArgs(_p, at, _coefStride, d, _intraScratchAt, modes, qDc, qAc, IntraLambda(qAc), IntraDeadZone, SmallBlocks ? IntraSplitBits : 0, IntraPricesAt)
                { CostsAt = _intraScratchAt + _intraThreads * Av1InterEncodeKernels.IntraScratchInts };
                for (args.Quarter = large ? 1 : 0; args.Quarter < (large ? 5 : 1); args.Quarter++)
                    for (int step = 0, next; step < Av1InterEncodeKernels.IntraSteps; step = next)
                    {
                        // step by step: the 16x16 block, both kinds of halves, the strips, each 8x8 block as one and in two, in two and in four, two of the three blocks, the third and the choice
                        args.FirstStep = step;
                        args.LastStep = !((below8 | strips) & IntraStepByStep) ? Av1InterEncodeKernels.IntraSteps : step == 0 ? 1
                            : Math.Min(step + (step < Av1InterEncodeKernels.FirstQuarter | strips ? 2 : 4), Av1InterEncodeKernels.IntraSteps);
                        next = args.LastStep;
                        if (next == 1 & !halves) next = Av1InterEncodeKernels.FirstStrips;
                        if (next == Av1InterEncodeKernels.FirstStrips & !strips) next = Av1InterEncodeKernels.FirstQuarter;
                        _intraResidual(new Index1D(count), _source!.View, _frame!.View, _coefs!.View, _xfInt!.View, _xfShort!.View, _intraTables.View, _mi!.View, _intraLevels!.View,
                            args);
                        await pacer.LaunchedAsync();
                    }
                if (large) await ChooseLargeIntraAsync(pacer, args, count);
            }
        }
    }

    /// <summary>
    /// A key frame's temporal unit (Temporal Delimiter, Sequence Header and Frame OBU; the level the frame fits at
    /// <paramref name="frameRateNum"/> / <paramref name="frameRateDen"/> frames per second, as Av1KeyframeEncoderGpu signals it) of
    /// planes on the accelerator, into <paramref name="output"/> (at least <see cref="Av1KeyframeEncoderGpu.GetMaxEncodedSize"/> bytes);
    /// returns its length. Every block is intra and has every intra mode, with the loop filter and, with <see cref="Cdef"/>, CDEF. Its
    /// reconstruction becomes the next inter frame's reference. The sequence header is the one this encoder's inter frames assume.
    /// </summary>
    public async Task<int> EncodeKeyFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int baseQIndex, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output, int frameRateNum = 30, int frameRateDen = 1)
    {
        await StartAsync(width, height, baseQIndex, tiles, keyFrame: true);
        if (output.Length < Av1KeyframeEncoderGpu.MaxEncodedSize(width, height, Format.Chroma)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        TakePlanes(y, u, v);
        return await EncodeKeySourceAsync(tiles, output, frameRateNum, frameRateDen);
    }

    /// <summary><see cref="EncodeKeyFrameAsync(ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense}, int, int, int, Av1TileLayout, ArrayView1D{byte, Stride1D.Dense}, int, int)"/> of host planes: the temporal unit.</summary>
    public async Task<byte[]> EncodeKeyFrameAsync(
        ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int baseQIndex, Av1TileLayout tiles,
        int frameRateNum = 30, int frameRateDen = 1)
    {
        await StartAsync(width, height, baseQIndex, tiles, keyFrame: true);
        TakePlanes(y, u, v);
        int length = await EncodeKeySourceAsync(tiles, _out!.View, frameRateNum, frameRateDen);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>
    /// The temporal delimiters and sequence headers a key frame of this encoder can begin with, for every level it may signal, and the frame sizes they allow: it takes the first that allows its own.
    /// For who writes one sequence header for many frames.
    /// </summary>
    internal List<Av1KeyframeFraming.LevelCandidate> KeyFrameHeaders(int width, int height, Av1TileLayout tiles, int frameRateNum, int frameRateDen)
        => Av1KeyframeFraming.BuildLevelCandidates(width, height, tiles, frameRateNum, frameRateDen, Cdef, Tools, Format);

    /// <summary>
    /// The planes on the accelerator as an intra-only frame between key frames: no block is predicted from another frame, and no later frame from one before it, while what the stream's key
    /// frame began goes on. Returns the temporal unit's length.
    /// </summary>
    internal async Task<int> EncodeIntraOnlyFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v,
        int width, int height, int baseQIndex, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output)
    {
        await StartAsync(width, height, baseQIndex, tiles);
        if (output.Length < Av1KeyframeEncoderGpu.MaxEncodedSize(width, height, Format.Chroma)) throw new ArgumentException("output is shorter than GetMaxEncodedSize.", nameof(output));
        TakePlanes(y, u, v);
        return await EncodeKeySourceAsync(tiles, output, _frameRate.Num, _frameRate.Den, intraOnly: true);
    }

    /// <summary><see cref="EncodeIntraOnlyFrameAsync(ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense}, int, int, int, Av1TileLayout, ArrayView1D{byte, Stride1D.Dense})"/> of host planes.</summary>
    internal async Task<byte[]> EncodeIntraOnlyFrameAsync(
        ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v, int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        await StartAsync(width, height, baseQIndex, tiles);
        TakePlanes(y, u, v);
        int length = await EncodeKeySourceAsync(tiles, _out!.View, _frameRate.Num, _frameRate.Den, intraOnly: true);
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    private bool _intraOnly;   // of the frame that is coded as a key frame is: it is none

    /// <summary>The frame starts with the probabilities its last reference ended with.</summary>
    private bool Continues(bool keyFrame) => AdaptProbabilities && !keyFrame && _references.Context >= 0 && !LastSyntax.Resilient && !FrameParallel;

    /// <summary>
    /// Encodes the planes in <c>_source</c> as a key frame, or <paramref name="intraOnly"/> as one between key frames, into <paramref name="output"/>; returns the temporal unit's length.
    /// </summary>
    private async Task<int> EncodeKeySourceAsync(Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output, int frameRateNum, int frameRateDen, bool intraOnly = false)
    {
        if (_references.Ahead.Length > 0) throw new InvalidOperationException(StillWaiting);
        if (intraOnly & !_hasReference) throw new InvalidOperationException("A stream begins with a key frame.");
        _frameRate = (frameRateNum, frameRateDen);
        _undo = null;
        _intraOnly = intraOnly;
        int target = 0;
        var known = _references;
        if (intraOnly)
        {
            _hint = known.Next;
            target = FreeSlot(known);
            SetSyntax(new(Slots: SlotsOf(known, target, hidden: false), AllTypes: IntraTypes & TransformTypes & _p.BaseQIndex > 0, Kind: Av1BetweenKind.IntraOnly, Resilient: ErrorResilient,
                OwnProbabilities: FrameParallel));
        }
        _p.AllTypes = IntraTypes & TransformTypes & _p.BaseQIndex > 0 ? 1 : 0;   // a key frame's header says the reduced sets, unless its blocks choose from all
        _fill(new Index1D(checked((int)_mvs!.Length)), _mvs.View, Av1InterEncodeKernels.IntraBlock);
        LastIntraPositions = checked((int)_mvs.Length);
        await PlaceQuantizersAsync(Segments, Superblocks);
        PlaceBlocks();   // every block intra (DC so far) and skipped so far
        bool lossless = _p.BaseQIndex == 0;
        _keyFrameSizes = false;
        if (PricesIntra | lossless) StartPrices(keyFrame: true);
        await TimeAsync(null);
        if (lossless) await CodeLosslessAsync(keyFrame: true);
        else
        {
            await ReconstructIntraAsync(new LaunchPacer(_acc), DcStep(_p.BaseQIndex), AcStep(_p.BaseQIndex), keyFrame: true);
            FindSkipped(keyFrame: true);
            _keyFrameSizes = SaysSizes(keyFrame: true) && (await _splitCount.CopyToHostAsync()).Sum() > 0;
            SettleQuantizers(keyFrame: true);
        }
        await TimeAsync("intra blocks");
        await FilterAsync(keyFrame: true);
        await TimeAsync("frame filters");
        KeepSegments(target);
        _keptModels[ContextPlace(target)] = null;
        int length = await EncodeSymbolsAsync(_p.Width, _p.Height, tiles, output, target, keyFrame: true);
        KeepFrame(target);
        _hasReference = true;
        int context = AdaptProbabilities ? ContextPlace(target) : -1;
        _references = intraOnly ? known.WithEvery(target, Av1KeyframeFraming.SlotLeft(target), _hint, FilmGrain, LastSegments, intra: true, context)
            : References.One(context, FilmGrain, LastSegments, Layers) with { Key = _keepsKey ? 0 : -1 };   // a key frame takes every slot
        if (intraOnly) _undo = known;
        _intraOnly = false;
        _lastSlot = target;
        return length;
    }

    /// <summary>The loop filter on the reconstruction in <c>_frame</c>, at the levels <see cref="LastFilterLevels"/> then has. Lossless frames have no filter of any kind.</summary>
    private async Task FilterAsync(bool keyFrame = false)
    {
        if (_p.BaseQIndex == 0)
        {
            LastFilterLevels = default;
            LastCdef = Cdef ? Av1CdefChoice.Off(0) : null;   // the sequence has it, this frame does not
            LastRestoration = default;
            if (Restoration) _restoration!.Clear(_constants!.View);
            return;   // (no super-resolution either)
        }
        _filter!.Rounds = FilterLevelRounds;
        LastFilterLevels = LoopFilterLevels is { } set ? set(_p.BaseQIndex) with { Options = Filter } : LoopFilterLevel is int level ? Av1FilterLevels.Of(level, level, Filter)
            : await _filter.PickAsync(Frame, _source!.View, _mi!.View, _meta!.View, _tables.View, _p, keyFrame, Filter);
        await _filter.ApplyAsync(Frame, _mi!.View, _meta!.View, _tables.View, _p, LastFilterLevels);
        LastCdef = null;
        LastRestoration = default;
        if (Restoration)
        {
            _wide?.Upscale(Frame, _tables.View);
            _restoration!.KeepDeblocked(_wide?.Frame ?? Frame);
        }
        if (Cdef)
        {
            _cdef ??= await Av1CdefGpu.CreateAsync(_acc);
            _cdef.MarkUnits(_mi.View, _p, keyFrame: false);
            LastCdef = CdefStrengths ?? (CdefSets > 1 ? await _cdef.PickSetsAsync(Frame, _source!.View, _mi.View, _meta.View, _p, CdefSets, AcStep(_p.BaseQIndex))
                : await _cdef.PickAsync(Frame, _source!.View, _mi.View, _meta.View, _p));
            await _cdef.ApplyAsync(Frame, _mi.View, _meta.View, _p, LastCdef.Value);
        }
        _wide?.Upscale(Frame, _tables.View);
        if (Restoration)
        {
            LastRestoration = await _restoration!.RunAsync(_wide?.Frame ?? Frame, _wide?.Source ?? _source!.View, _wide?.Constants ?? _constants!.View, _tables.View, Shown, AcStep(_p.BaseQIndex),
                UnitSize(Shown), EveryRestorationSet);
            _wide?.TakeUnits(_constants!.View);
        }
    }

    /// <summary>The width of a luma restoration unit of the picture <paramref name="shown"/>. With super-resolution a superblock can be 128 pixels of it, and at most one unit is to begin in each.</summary>
    private int UnitSize(Av1FrameSeqEncodeParams shown)
        => Av1RestorationEncodeKernels.UnitSize(shown, Format.SuperResolution != 0 & RestorationUnitSize == 64 ? 128 : RestorationUnitSize);

    /// <summary>A slot among the frame's references whose frame has the same film grain but for its seed (-1: none): three bits instead of all parameters.</summary>
    private int GrainFrom()
    {
        if (!Format.FilmGrain || FilmGrain is not { ApplyGrain: true } grain) return -1;
        foreach (int slot in new[] { LastSyntax.Slots.Last, LastSyntax.Slots.Older, LastSyntax.Slots.Ahead })
            if (_references.Grains[slot] is { } other && Av1FilmGrainSyntax.Same(grain, other)) return slot;
        return -1;
    }

    /// <summary>
    /// The framing blob of the frame just coded: its headers with the last frame's filters and probabilities; a key frame's with the level candidates and
    /// their Sequence Header OBUs. One buffer: whoever calls has waited for the frame before.
    /// </summary>
    private (ArrayView1D<byte, Stride1D.Dense> Blob, int BOffset, int BLen) Framing(bool keyFrame)
    {
        int bOffset, bLen;
        byte[] framing = keyFrame
            ? Av1KeyframeFraming.BuildFramingBlob(Shown.Width, _p.Height, _p.BaseQIndex, _tiles, _frameRate.Num, _frameRate.Den, out bOffset, out bLen,
                LastFilterLevels, LastCdef, Tools, LastRestoration, LastProbabilities, Format, _p.AllTypes != 0, FilmGrain, new(QuantizerDeltas, Matrices, LastSegments, Superblocks: LastSuperblocks), RenderSize, FrameParallel, Largest, _keyFrameSizes)
            : Av1KeyframeFraming.BuildInterFramingBlob(Shown.Width, _p.Height, _p.BaseQIndex, _tiles, out bOffset, out bLen,
                LastFilterLevels, LastCdef, Tools, LastRestoration, LastProbabilities, Format, _intraOnly ? LastSyntax with { SelectTransforms = _keyFrameSizes } : LastSyntax,
                new(_hint, _references.Hints), FilmGrain, GrainFrom(), new(QuantizerDeltas, Matrices, LastSegments, LastSegments != null && LastSegments.Same(_references.Segments[LastSyntax.Slots.Last]), LastSuperblocks, LastSegmentMap), RenderSize, Largest,
                _intraOnly ? 0 : SizeOf(_references));
        if (_blob == null || _blob.Length < framing.Length)
        {
            _blob?.Dispose();
            _blob = null;
            _blob = _acc.Allocate1D<byte>(Math.Max(framing.Length, 2048));
            _framing = Array.Empty<byte>();
        }
        if (!framing.AsSpan().SequenceEqual(_framing)) DeviceTransfer.Upload(_blob.View.SubView(0, framing.Length), framing);
        _framing = framing;
        return (_blob.View, bOffset, bLen);
    }

    /// <summary>The size of the stream's pictures, which its frames can be smaller than; null: all are as large.</summary>
    private (int Width, int Height)? Largest => Format.Resizes ? (_pictureLayout.Width, _pictureLayout.Height) : null;

    /// <summary>The last frame's reconstruction: Y, U, V planes cropped to the picture, tightly packed; above 8 bits two bytes a sample (diagnostics). As large as the frame is coded (<see cref="Resize"/>).</summary>
    public async Task<byte[]> ReadReconAsync()
    {
        if (!_hasReference) throw new InvalidOperationException("No frame has been encoded.");
        await EnsureKernelsAsync();   // SetReference alone loads none
        var p = _sized?[_lastSlot].Layout ?? _p;
        int length = (p.Width * p.Height + 2 * p.ChromaWidth * p.ChromaHeight) * (p.BitDepth > 8 ? 2 : 1);
        using var packed = _acc.Allocate1D<byte>(length);
        _pack(new Index1D(length), _sized?.Slot(_lastSlot) ?? Slot(_lastSlot), packed.View, p);
        return await packed.View.CopyToHostAsync();
    }

    /// <summary>The last frame's mode info cells (Av1Mi).</summary>
    internal Task<int[]> ReadModeInfoAsync()
        => (_mi ?? throw new InvalidOperationException("No frame has been encoded.")).View.SubView(0, (long)_p.FrameMiCols * _p.FrameMiRows * Av1Mi.Stride).CopyToHostAsync();

    /// <summary>
    /// The last frame's palettes (diagnostics): luma's by their colours, two to eight; chroma's; the 16x16 and the 8x8 blocks that have one; the luma ones with a
    /// colour of the palette above them or to their left in the superblock.
    /// </summary>
    internal async Task<int[]> CountPalettesAsync()
    {
        var n = new int[11];
        if (!Palette) return n;
        int[] mi = await _mi!.View.CopyToHostAsync();
        int cols = _p.FrameMiCols;
        for (int cell = 0; cell < cols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride, sizes = mi[m + Av1Mi.PaletteSize], row = cell / cols, col = cell % cols;
            if (sizes == 0 || mi[m + Av1Mi.Origin] != ((row << 16) | col)) continue;
            if ((sizes & 255) != 0) n[(sizes & 255) - 2]++;
            if (sizes >> 8 != 0) n[7]++;
            n[mi[m + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.Block16x16 ? 8 : 9]++;
            int[] own = Av1PaletteKernels.LumaColors(mi, _p, m);
            if ((row & 15) != 0 && own.Intersect(Av1PaletteKernels.LumaColors(mi, _p, m - cols * Av1Mi.Stride)).Any()
                || (col & 15) != 0 && own.Intersect(Av1PaletteKernels.LumaColors(mi, _p, m - Av1Mi.Stride)).Any()) n[10]++;
        }
        return n;
    }

    /// <summary>The 4x4 cells of the last frame whose chroma is predicted from luma (UV_CFL_PRED; diagnostics).</summary>
    internal async Task<int> CountCflCellsAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        int n = 0;
        for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
            if (mi[m + Av1Mi.RefFrame] == 0 && mi[m + Av1Mi.UvMode] == 13) n++;
        return n;
    }

    /// <summary>The blocks of the last frame by size: 8x8, 16x16, 32x32, 64x64, each with those twice as high or wide (diagnostics; not those with a side of 4).</summary>
    internal async Task<int[]> CountBlocksAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[4];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
            if (mi[cell * Av1Mi.Stride + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols))
                if (mi[cell * Av1Mi.Stride + Av1Mi.BSize] - 1 is >= Av1InterEncodeKernels.Block8x8 and < Av1InterEncodeKernels.Block4x16) n[(mi[cell * Av1Mi.Stride + Av1Mi.BSize] - 1) / 3 - 1]++;
        return n;
    }

    /// <summary>The blocks of the last frame whose NEWMV or NEARMV takes the stack's first, second or third entry for it (ref_mv_idx; diagnostics).</summary>
    internal async Task<int[]> CountPredictorsAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[3];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride;
            if (mi[m + Av1Mi.RefFrame] > 0 && mi[m + Av1Mi.YMode] is Av1InterEncodeKernels.NearMvMode or Av1InterEncodeKernels.NewMvMode
                && mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols))
                n[mi[m + Av1Mi.RefMvIdx]]++;
        }
        return n;
    }

    /// <summary>The blocks of the last frame that move and say their filters, by both: three times the vertical one plus the horizontal one (diagnostics).</summary>
    internal async Task<int[]> CountFilterPairsAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[Av1InterEncodeKernels.FilterPairs];
        if (LastSyntax.Filter != Av1InterEncodeKernels.SwitchableFilter) return n;
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride, filters = mi[m + Av1Mi.InterpFilter];
            if (mi[m + Av1Mi.RefFrame] <= 0 || (mi[m + Av1Mi.Mv0] | mi[m + Av1Mi.Mv1]) == 0 || mi[m + Av1Mi.Origin] != ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols)) continue;
            n[(filters & 0xFFFF) * Av1InterEncodeKernels.BlockFilters + (filters >> 16)]++;
        }
        return n;
    }

    /// <summary>
    /// The blocks of the last frame that move, by the vertical interpolation filter they have (the usual one, smooth, sharp, bilinear), then those whose vector has an eighth of a
    /// pixel and those with a filter of their own in the stream (diagnostics).
    /// </summary>
    internal async Task<int[]> CountFiltersAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[6];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride, mv = mi[m + Av1Mi.Mv0] | mi[m + Av1Mi.Mv1];
            if (mi[m + Av1Mi.RefFrame] <= 0 || mv == 0 || mi[m + Av1Mi.Origin] != ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols)) continue;
            n[mi[m + Av1Mi.InterpFilter] & 0xFFFF]++;
            if (((Av1Mv.Row(mv) | Av1Mv.Col(mv)) & 1) != 0) n[4]++;
            if (LastSyntax.Filter == Av1InterEncodeKernels.SwitchableFilter) n[5]++;
        }
        return n;
    }

    /// <summary>The blocks of the last frame that predict from the frame before it, those that predict from the older reference, and how many of these are 8x8; those that predict from two, and how many of these are 8x8; those that predict from the frame ahead alone, and how many of these are 8x8 (diagnostics).</summary>
    internal async Task<int[]> CountReferencesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[7];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride, reference = mi[m + Av1Mi.RefFrame], kind = mi[m + Av1Mi.RefFrame1] > 0 ? 3 : reference == Av1InterEncodeKernels.OlderFrame ? 1 : reference == Av1InterEncodeKernels.AheadFrame ? 5 : 0;
            if (reference <= 0 || mi[m + Av1Mi.Origin] != ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols)) continue;
            n[kind]++;
            if (kind > 0 && mi[m + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.Block8x8) n[kind + 1]++;
        }
        return n;
    }

    /// <summary>How many 64x64 units of the last frame say that they take each of its CDEF strength sets; empty with one set, which nothing is said of (diagnostics).</summary>
    internal async Task<int[]> CountCdefSetsAsync()
    {
        if (LastCdef is not { Bits: > 0 } cdef) return System.Array.Empty<int>();
        int[] mi = await ReadModeInfoAsync();
        var units = new int[cdef.Sets.Length];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int code = mi[cell * Av1Mi.Stride + Av1Mi.CdefCode];
            if (code != 0) units[code - 1]++;
        }
        return units;
    }

    /// <summary>The last frame's blocks of two references that are weighted by how far away these are (diagnostics).</summary>
    internal async Task<int> CountWeightedAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        int blocks = 0;
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride;
            if (mi[m + Av1Mi.RefFrame1] > 0 && mi[m + Av1Mi.CompIdx] == 0 && mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols)) blocks++;
        }
        return blocks;
    }

    /// <summary>With <see cref="MaskedCompound"/>: the last frame's blocks with a mask by difference, and those with a wedge (diagnostics).</summary>
    internal async Task<int[]> CountMasksAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[2];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride;
            if (mi[m + Av1Mi.RefFrame1] > 0 && mi[m + Av1Mi.CompIdx] == Av1MaskKernels.Masked && mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols))
                n[(mi[m + Av1Mi.CompType] & 15) == Av1MaskKernels.Wedge ? 1 : 0]++;
        }
        return n;
    }

    /// <summary>The last frame's blocks that skip_mode says all of, and the 8x8 units in them (diagnostics).</summary>
    internal async Task<(int Blocks, int Units)> CountSkipModesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        int blocks = 0, cells = 0;
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride;
            if (mi[m + Av1Mi.SkipMode] == 0) continue;
            cells++;
            if (mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols)) blocks++;
        }
        return (blocks, cells / 4);
    }

    /// <summary>The last frame's blocks of 16x8 and of 8x16, and how many of both have coefficients (diagnostics).</summary>
    internal async Task<int[]> CountHalvesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[3];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride, size = mi[m + Av1Mi.BSize] - 1;
            if (size is not (Av1InterEncodeKernels.Block16x8 or Av1InterEncodeKernels.Block8x16) || mi[m + Av1Mi.Origin] != ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols)) continue;
            n[size == Av1InterEncodeKernels.Block16x8 ? 0 : 1]++;
            if (mi[m + Av1Mi.Skip] == 0) n[2]++;
        }
        return n;
    }

    /// <summary>With <see cref="OverlappedBlocks"/>: the last frame's blocks that overlap their neighbours, those of 16x16 and smaller ones (diagnostics).</summary>
    internal Task<int[]> CountOverlapsAsync() => CountMotionModesAsync(1);

    /// <summary>With <see cref="WarpedMotion"/>: the last frame's warped blocks, those of 16x16 and smaller ones (diagnostics).</summary>
    internal Task<int[]> CountWarpsAsync() => CountMotionModesAsync(Av1WarpKernels.Warped);

    private async Task<int[]> CountMotionModesAsync(int mode)
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[2];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride;
            if (mi[m + Av1Mi.MotionMode] == mode && mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols))
                n[mi[m + Av1Mi.BSize] - 1 >= Av1InterEncodeKernels.Block16x16 ? 0 : 1]++;
        }
        return n;
    }

    /// <summary>With <see cref="TransformTypes"/>: the last frame's inter blocks of 8x8 and 16x16 with coefficients by their transform type, the decoder's TX_TYPE (diagnostics).</summary>
    internal async Task<int[]> CountTransformTypesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[16];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride, size = mi[m + Av1Mi.BSize] - 1;
            if (mi[m + Av1Mi.RefFrame] > 0 && mi[m + Av1Mi.Skip] == 0 && size <= Av1InterEncodeKernels.Block16x16 && mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols))
                n[mi[m + Av1Mi.TxType]]++;
        }
        return n;
    }

    /// <summary>The last frame's intra blocks with coefficients, by luma's transform type, the decoder's TX_TYPE (diagnostics; one without luma levels counts as what it chose).</summary>
    internal async Task<int[]> CountIntraTypesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[16];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride;
            if (mi[m + Av1Mi.RefFrame] == 0 && mi[m + Av1Mi.Skip] == 0 && mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols)) n[mi[m + Av1Mi.TxType]]++;
        }
        return n;
    }

    /// <summary>The blocks of the last frame with coefficients, by size as <see cref="CountBlocksAsync"/> (diagnostics).</summary>
    internal async Task<int[]> CountCodedBlocksAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[4];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
            if (mi[cell * Av1Mi.Stride + Av1Mi.Skip] == 0 && mi[cell * Av1Mi.Stride + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | cell % _p.FrameMiCols))
                if (mi[cell * Av1Mi.Stride + Av1Mi.BSize] - 1 is >= Av1InterEncodeKernels.Block8x8 and < Av1InterEncodeKernels.Block4x16) n[(mi[cell * Av1Mi.Stride + Av1Mi.BSize] - 1) / 3 - 1]++;
        return n;
    }

    /// <summary>
    /// The 16x16 positions of the last frame that lie inside the picture and so can be one block: inter ones that are, that are 8x8 blocks, intra ones that
    /// are, that are 8x8 blocks (diagnostics).
    /// </summary>
    internal async Task<int[]> CountPositionsAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[4];
        for (int row = 0; row + 2 < _p.FrameMiRows; row += 4)
            for (int col = 0; col + 2 < _p.FrameMiCols; col += 4)
            {
                int m = (row * _p.FrameMiCols + col) * Av1Mi.Stride;
                n[(mi[m + Av1Mi.RefFrame] == 0 ? 2 : 0) + (mi[m + Av1Mi.BSize] - 1 == Av1InterEncodeKernels.Block16x16 ? 0 : 1)]++;
            }
        return n;
    }

    /// <summary>
    /// The intra 8x8 positions of the last frame that are one block and those that are four 4x4 blocks; of these: chroma from luma, one that filters, the last block
    /// skipped and coded, next to an inter block, to a larger intra block, and cut off from a 16x16 position by the picture's edge (diagnostics).
    /// </summary>
    internal async Task<int[]> CountIntra4x4Async()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[9];
        for (int row = 0; row < _p.FrameMiRows; row += 2)
            for (int col = 0; col < _p.FrameMiCols; col += 2)
            {
                int At(int r, int c) => (r * _p.FrameMiCols + c) * Av1Mi.Stride;
                int m = At(row, col), last = At(row + 1, col + 1), size = mi[m + Av1Mi.BSize] - 1;
                if (mi[m + Av1Mi.RefFrame] != 0 || size > Av1InterEncodeKernels.Block8x8) continue;
                n[size == Av1InterEncodeKernels.Block8x8 ? 0 : 1]++;
                if (size == Av1InterEncodeKernels.Block8x8) continue;
                if (mi[last + Av1Mi.UvMode] == 13) n[2]++;
                for (int k = 0; k < 4; k++) if ((mi[At(row + (k >> 1), col + (k & 1)) + Av1Mi.FilterIntra] & 1) != 0) { n[3]++; break; }
                n[mi[last + Av1Mi.Skip] != 0 ? 4 : 5]++;
                foreach (int beside in new[] { row > 0 ? At(row - 1, col) : -1, col > 0 ? At(row, col - 1) : -1 })
                {
                    if (beside < 0) continue;
                    if (mi[beside + Av1Mi.RefFrame] > 0) n[6]++;
                    else if (mi[beside + Av1Mi.BSize] - 1 > Av1InterEncodeKernels.Block8x8) n[7]++;
                }
                if ((row & ~3) + 2 >= _p.FrameMiRows || (col & ~3) + 2 >= _p.FrameMiCols) n[8]++;
            }
        return n;
    }

    /// <summary>
    /// The intra blocks of 16x8 and of 8x16 of the last frame, and how many of both have chroma from luma, filter, go by an angle, are skipped, are next to an inter block (diagnostics).
    /// </summary>
    internal async Task<int[]> CountIntraRectanglesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[7];
        for (int m = 0, row = 0; row < _p.FrameMiRows; row++)
            for (int col = 0; col < _p.FrameMiCols; col++, m += Av1Mi.Stride)
            {
                int size = mi[m + Av1Mi.BSize] - 1, mode = mi[m + Av1Mi.YMode];
                if (mi[m + Av1Mi.RefFrame] != 0 || size is not (Av1InterEncodeKernels.Block16x8 or Av1InterEncodeKernels.Block8x16) || mi[m + Av1Mi.Origin] != ((row << 16) | col)) continue;
                n[size == Av1InterEncodeKernels.Block16x8 ? 0 : 1]++;
                if (_p.Monochrome == 0 & mi[m + Av1Mi.UvMode] == 13) n[2]++;
                if ((mi[m + Av1Mi.FilterIntra] & 1) != 0) n[3]++;
                if (mode is >= 1 and <= 8) n[4]++;
                if (mi[m + Av1Mi.Skip] != 0) n[5]++;
                if ((row > 0 && mi[m - _p.FrameMiCols * Av1Mi.Stride + Av1Mi.RefFrame] > 0) || (col > 0 && mi[m - Av1Mi.Stride + Av1Mi.RefFrame] > 0)) n[6]++;
            }
        return n;
    }

    /// <summary>
    /// The intra blocks of 16x4, 4x16, 8x4 and 4x8 of the last frame, and how many of all these have chroma from luma, filter, go by an angle, have smaller transforms (diagnostics).
    /// </summary>
    internal async Task<int[]> CountIntraStripsAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[8];
        for (int m = 0, row = 0; row < _p.FrameMiRows; row++)
            for (int col = 0; col < _p.FrameMiCols; col++, m += Av1Mi.Stride)
            {
                int size = mi[m + Av1Mi.BSize] - 1;
                int kind = size switch { Av1InterEncodeKernels.Block16x4 => 0, Av1InterEncodeKernels.Block4x16 => 1, Av1InterEncodeKernels.Block8x4 => 2, Av1InterEncodeKernels.Block4x8 => 3, _ => -1 };
                if (mi[m + Av1Mi.RefFrame] != 0 || kind < 0 || mi[m + Av1Mi.Origin] != ((row << 16) | col)) continue;
                n[kind]++;
                if (_p.Monochrome == 0 && Av1InterEncodeKernels.HasChroma(_p, size, row, col) && mi[m + Av1Mi.UvMode] == 13) n[4]++;
                if ((mi[m + Av1Mi.FilterIntra] & 1) != 0) n[5]++;
                if (mi[m + Av1Mi.YMode] is >= 1 and <= 8) n[6]++;
                if (mi[m + Av1Mi.InterTxSize] != Av1LargeTransformKernels.TxOf(kind == 0 ? 16 : kind == 2 ? 8 : 4, kind == 1 ? 16 : kind == 3 ? 8 : 4)) n[7]++;
            }
        return n;
    }

    /// <summary>The intra 16x16 positions of the last frame in three blocks: with the large one below, above, on the right and on the left of the others (diagnostics).</summary>
    internal async Task<int[]> CountIntraThreesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[4];
        for (int row = 0; row < _p.FrameMiRows; row += 4)
            for (int col = 0; col < _p.FrameMiCols; col += 4)
            {
                int m = (row * _p.FrameMiCols + col) * Av1Mi.Stride, partition = mi[m + Av1Mi.Partition];
                if (mi[m + Av1Mi.RefFrame] == 0 && partition != 0) n[partition - Av1InterEncodeKernels.PartitionHorizontalA]++;
            }
        return n;
    }

    /// <summary>
    /// The intra blocks of 32x32 of the last frame, and how many of them have DC prediction, go by an angle, are smooth or Paeth, have chroma that goes by an angle, have levels, have none (diagnostics).
    /// </summary>
    internal async Task<int[]> CountLargeIntraAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[7];
        for (int m = 0, row = 0; row < _p.FrameMiRows; row++)
            for (int col = 0; col < _p.FrameMiCols; col++, m += Av1Mi.Stride)
            {
                int mode = mi[m + Av1Mi.YMode];
                if (mi[m + Av1Mi.RefFrame] != 0 || mi[m + Av1Mi.BSize] - 1 != Av1InterEncodeKernels.Block32x32 || mi[m + Av1Mi.Origin] != ((row << 16) | col)) continue;
                n[0]++;
                n[mode == 0 ? 1 : mode <= 8 ? 2 : 3]++;
                if (_p.Monochrome == 0 && mi[m + Av1Mi.UvMode] is >= 1 and <= 8) n[4]++;
                n[mi[m + Av1Mi.Skip] == 0 ? 5 : 6]++;
            }
        return n;
    }

    /// <summary>The intra blocks of the last frame of 32x16, 16x32, 32x8 and 8x32, then how many of all of them have levels and how many have none (diagnostics).</summary>
    internal async Task<int[]> CountLargeIntraShapesAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[6];
        for (int m = 0, row = 0; row < _p.FrameMiRows; row++)
            for (int col = 0; col < _p.FrameMiCols; col++, m += Av1Mi.Stride)
            {
                int kind = (mi[m + Av1Mi.BSize] - 1) switch { 8 => 0, 7 => 1, 19 => 2, 18 => 3, _ => -1 };
                if (kind < 0 || mi[m + Av1Mi.RefFrame] != 0 || mi[m + Av1Mi.Origin] != ((row << 16) | col)) continue;
                n[kind]++;
                n[mi[m + Av1Mi.Skip] == 0 ? 4 : 5]++;
            }
        return n;
    }

    /// <summary>The 4x4 cells of the last frame whose luma is predicted from above, from both sides, straight (90 or 180 degrees), from below left, by angle (diagnostics).</summary>
    internal async Task<int[]> CountDirectionalCellsAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[4];
        for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
        {
            int mode = mi[m + Av1Mi.YMode];
            if (mi[m + Av1Mi.RefFrame] != 0 || mode < 1 || mode > 8) continue;
            int angle = Av1TableData.Data[Av1Tables.ModeToAngleMap + mode] + ((mi[m + Av1Mi.AngleDelta] & 15) - 3) * 3;
            n[angle == 90 || angle == 180 ? 2 : angle < 90 ? 0 : angle > 180 ? 3 : 1]++;
        }
        return n;
    }

    /// <summary>The 4x4 cells of the last frame whose luma a filter intra mode predicts, by mode (FILTER_DC, V, H, D157, PAETH; diagnostics).</summary>
    internal async Task<int[]> CountFilterIntraCellsAsync()
    {
        int[] mi = await ReadModeInfoAsync();
        var n = new int[5];
        for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
            if (mi[m + Av1Mi.RefFrame] == 0 && mi[m + Av1Mi.YMode] == 0 && (mi[m + Av1Mi.FilterIntra] & 1) != 0) n[mi[m + Av1Mi.FilterIntra] >> 1]++;
        return n;
    }

    /// <summary>The last frame's restoration units that luma and chroma filter with Wiener and self-guided filters (diagnostics).</summary>
    internal async Task<int[]> CountRestorationUnitsAsync()
    {
        var n = new int[4];
        if (!LastRestoration.Any) return n;
        int[] c = await _constants!.View.CopyToHostAsync();
        for (int plane = 0; plane < 3; plane++)
            for (int u = 0; u < c[Av1FrameMeta.LrUnitCols + plane] * c[Av1FrameMeta.LrUnitRows + plane]; u++)
            {
                int type = c[c[Av1FrameMeta.LrUnitsAt + plane] + u * Av1LrUnit.Stride + Av1LrUnit.Type];
                if (type != 0) n[(plane == 0 ? 0 : 2) + type - 1]++;
            }
        return n;
    }

    /// <summary>The last frame's restoration units by the self-guided parameter set they have (diagnostics).</summary>
    internal async Task<int[]> CountRestorationSetsAsync()
    {
        var n = new int[16];
        if (!LastRestoration.Any) return n;
        int[] c = await _constants!.View.CopyToHostAsync();
        for (int plane = 0; plane < 3; plane++)
            for (int u = 0; u < c[Av1FrameMeta.LrUnitCols + plane] * c[Av1FrameMeta.LrUnitRows + plane]; u++)
            {
                int unit = c[Av1FrameMeta.LrUnitsAt + plane] + u * Av1LrUnit.Stride;
                if (c[unit + Av1LrUnit.Type] == 2) n[c[unit + Av1LrUnit.Ep]]++;
            }
        return n;
    }

    /// <summary>
    /// The last frame's motion vectors, one per 16x16 position in raster order (Av1InterEncodeKernels.IntraBlock: intra; AcrossBlocks, TallBlocks: two halves; SplitBlock: 8x8 blocks with their
    /// own; ReferenceOf: the reference a vector is into; diagnostics).
    /// </summary>
    public async Task<int[]> ReadMotionAsync() => await (_mvs ?? throw new InvalidOperationException("No frame has been encoded.")).View.CopyToHostAsync();

    /// <summary>
    /// The temporal unit (Temporal Delimiter + Frame OBU) of an inter frame that shows its reference (slot 0: the last frame
    /// coded) again, for a <paramref name="width"/> x <paramref name="height"/> stream coded with the tile grid
    /// <paramref name="tiles"/> and <paramref name="baseQIndex"/>.
    /// </summary>
    public async Task<byte[]> EncodeRepeatFrameAsync(int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        if (KeyFramesOnly) throw new InvalidOperationException("This encoder is for key frames only.");
        if (Format.SuperResolution != 0 | Format.Resizes) throw new InvalidOperationException("A repeated frame would be coded in another size than the one it repeats.");
        if (Layers > 1) throw new InvalidOperationException("A repeated frame takes its reference's place, which can be of a lower layer.");
        await StartAsync(width, height, baseQIndex, tiles);
        _mvs!.View.MemSetToZero();
        _hint = _references.Next;
        _references = InReach(_references, _hint);
        SetSyntax(new(Slots: SlotsOf(_references, _references.Last, hidden: false)));
        PlaceReferences(_references);
        await PlaceModelsAsync(Av1GlobalModels.None);
        await PlaceQuantizersAsync(null, null);
        PlaceBlocks();   // every block skipped
        StartPrices();
        await DecideModesAsync();
        LastFilterLevels = default;
        LastCdef = Cdef ? Av1CdefChoice.Off(baseQIndex) : null;   // every block skipped: no unit is filtered
        LastRestoration = default;
        if (Restoration) _restoration!.Clear(_constants!.View);
        KeepVectors(_references.Last);
        _keptModels[ContextPlace(_references.Last)] = null;
        int length = await EncodeSymbolsAsync(width, height, tiles, _out!.View, _references.Last);
        _references = _references.WithFrame(_references.Last, _hint, FilmGrain, null) with { Context = AdaptProbabilities ? ContextPlace(_references.Last) : -1, Open = false, Next = _hint + 1 };
        _lastSlot = _references.Last;
        _undo = null;
        return await _out.View.SubView(0, length).CopyToHostAsync();
    }

    /// <summary>The mode-info grid of the vectors in <c>_mvs</c>, every block skipped so far.</summary>
    private void PlaceBlocks()
    {
        var cells = new Index1D(_p.FrameMiCols * _p.FrameMiRows);
        _modeInfo(cells, _mi!.View, _mvs!.View, _mvs8!.View, _p);
        if ((_p.SegmentMapAt | _p.SuperblocksAt) != 0) _blockQuantizers!(cells, _constants!.View, _mi.View, _p);
    }

    /// <summary>
    /// The quantizers of the frame's blocks where they are not all the frame's: its <paramref name="segments"/>, its <paramref name="superblocks"/>, and the steps of every quantizer index.
    /// <paramref name="named"/>: how the frame calls the slot of a reference (null: it predicts from none).
    /// </summary>
    private async Task PlaceQuantizersAsync(Av1Segments? segments, Av1SuperblockOptions? superblocks, Func<int, int>? named = null)
    {
        await PlaceSegmentsAsync(segments, named);
        await PlaceSuperblocksAsync(superblocks);
        if ((_p.SegmentMapAt | _p.SuperblocksAt) == 0) return;
        _blockQuantizers ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1QuantizerSteps.CellsKernel);
        var now = (Format.BitDepth, QuantizerDeltas, DropLambdaDivisor, IntraLambdaDivisor);
        if (now == _stepsFor) return;
        var of = _p;
        var steps = new int[Av1QuantizerSteps.Length];
        for (int index = 0; index < 256; index++)
        {
            int ac = AcStep(index);
            ChromaSteps(ref of, index, QuantizerDeltas);
            new[] { Av1DequantTables.DcQuantQtx(index, QuantizerDeltas.YDc, Format.BitDepth), ac, of.UDc, of.UAc, of.VDc, of.VAc, of.UWorth, of.VWorth, DropLambda(ac), IntraLambda(ac) }
                .CopyTo(steps, index * Av1QuantizerSteps.StepInts);
        }
        await _acc.SynchronizeAsync();   // (what was launched before may still read the last ones)
        foreach (var (buffer, tables) in new[] { (_tables, 0), (_intraTables, 0), (_constants!, Av1InterEncodeKernels.TabAt) })
            buffer.View.SubView(tables + Av1QuantizerSteps.StepsAt, steps.Length).CopyFromCPU(steps);
        _stepsFor = now;
    }

    /// <summary>What each superblock of the frame wants, to <c>_constants</c>; null, or a lossless frame: they have the frame's quantizer and filter levels.</summary>
    private async Task PlaceSuperblocksAsync(Av1SuperblockOptions? superblocks)
    {
        var now = superblocks == null || _p.BaseQIndex == 0 ? default : superblocks.InHeader;
        _p.SuperblocksAt = now.QuantizerStep == 0 ? 0 : _superblocksAt;
        if (now.QuantizerStep != 0)
        {
            if (_settleSuperblocks == null)
            {
                var a = _acc;
                await KernelLoadBatch.TogetherAsync(a,
                    async () => _placeSuperblocks = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1SuperblockArgs>(Av1SuperblockKernels.PlaceKernel),
                    async () => _superblockLevels = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1SuperblockKernels.LevelsKernel),
                    async () => _settleSuperblocks = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1SuperblockKernels.SettleKernel));
            }
            int count = ((_p.FrameMiCols + 15) >> 4) * ((_p.FrameMiRows + 15) >> 4);
            superblocks!.CheckLength(count, SuperblockStart);
            // (a view of its own for what is not there: a kernel's arguments must not be parts of one buffer)
            _placeSuperblocks!(new Index1D(count), superblocks.Quantizer ?? _tables.View, superblocks.FilterLevel ?? _intraTables.View, _constants!.View, new Av1SuperblockArgs
            {
                QuantizersFrom = superblocks.Quantizer != null ? SuperblockStart : -1,
                Levels = superblocks.FilterLevel != null ? superblocks.FilterLevelsApart ? 4 : 1 : superblocks.FilterFollowsQuantizer ? -1 : 0,
                LevelsFrom = superblocks.FilterLevelsApart ? checked(SuperblockStart * 4) : SuperblockStart,
                QuantizerStep = System.Numerics.BitOperations.Log2((uint)superblocks.QuantizerStep), FilterStep = System.Numerics.BitOperations.Log2((uint)superblocks.FilterStep),
                BaseQIndex = _p.BaseQIndex, At = _superblocksAt,
            });
        }
        if (now == LastSuperblocks) return;
        foreach (var (buffer, at) in new[] { (_constants!, Av1InterEncodeKernels.MetaAt), (_meta!, 0) })
            foreach (var (slot, value) in new[] { (Av1FrameMeta.DeltaQPresent, now.QuantizerStep != 0 ? 1 : 0), (Av1FrameMeta.DeltaQRes, now.QuantizerStep), (Av1FrameMeta.DeltaLfPresent, now.FilterStep != 0 ? 1 : 0),
                         (Av1FrameMeta.DeltaLfRes, now.FilterStep), (Av1FrameMeta.DeltaLfMulti, now.FilterLevelsApart ? 1 : 0) })
                _fill(new Index1D(1), buffer.View.SubView(at + slot, 1), value);
        LastSuperblocks = now;
    }

    /// <summary>
    /// The frame's segments: which 16x16 position is of which, to <c>_constants</c>, and what each has, to wherever kernels look for it. None of it (null, a lossless frame, or a map whose
    /// segments are all as the frame): the frame's header says so.
    /// </summary>
    private async Task PlaceSegmentsAsync(Av1Segments? segments, Func<int, int>? named)
    {
        Av1FrameSegments? now = null;
        if (segments != null & _p.BaseQIndex > 0)
        {
            await LoadSegmentsAsync();
            int positions = checked((int)_mvs!.Length), columns = Av1InterEncodeKernels.Cols16(_p);
            if (segments!.Map is { } map)
            {
                if (SegmentMapStart < 0 || map.Length - SegmentMapStart < positions) throw new ArgumentException($"Av1Segments.Map is shorter than the picture's {positions} positions of 16x16.");
                _placeSegments!(new Index1D(positions), map, _constants!.View, SegmentMapStart, _segmentMapAt);
            }
            else
            {
                if (_activity == null || _activity.Length < positions + 1)
                {
                    _activity?.Dispose();
                    _activity = _acc.Allocate1D<int>(positions + 1);
                }
                _segmentActivity!(new Index1D(positions), _source!.View, _activity.View, _p);
                _meanActivity!(new Index1D(1), _activity.View, positions);
                _segmentsByActivity!(new Index1D(positions), _activity.View, _constants!.View, positions, columns, _segmentMapAt);
            }
            _segmentCounts!.View.MemSetToZero();
            _countSegments!(new Index1D(positions), _constants.View, _segmentCounts.View, _segmentMapAt);
            now = segments.Of(_p.BaseQIndex, Format.BitDepth, Format.Monochrome, await _segmentCounts.CopyToHostAsync(), named);   // (nothing is on its way that reads what the next lines write)
        }
        _p.SegmentMapAt = now == null ? 0 : _segmentMapAt;
        _p.SegmentsApart = now == null ? 0 : segments!.Map != null | now.Rules ? 1 : now.BeforeSkip ? 2 : 0;
        if (now != null)
        {
            if (!now.Same(LastSegments))
            {
                var meta = new int[Av1FrameMeta.SegFeatureData + now.Data.Length - Av1FrameMeta.SegEnabled];
                meta[0] = 1;
                meta[Av1FrameMeta.SegUpdateMap - Av1FrameMeta.SegEnabled] = 1;
                meta[Av1FrameMeta.SegIdPreSkip - Av1FrameMeta.SegEnabled] = now.BeforeSkip ? 1 : 0;
                meta[Av1FrameMeta.LastActiveSegId - Av1FrameMeta.SegEnabled] = now.Last;
                now.Mask.CopyTo(meta, Av1FrameMeta.SegFeatureMask - Av1FrameMeta.SegEnabled);
                now.Data.CopyTo(meta, Av1FrameMeta.SegFeatureData - Av1FrameMeta.SegEnabled);
                _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegEnabled, meta.Length).CopyFromCPU(meta);
                _meta!.View.SubView(Av1FrameMeta.SegEnabled, meta.Length).CopyFromCPU(meta);
            }
        }
        else if (LastSegments != null)
        {
            _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegEnabled, 1), 0);
            _fill(new Index1D(1), _meta!.View.SubView(Av1FrameMeta.SegEnabled, 1), 0);
        }
        LastSegments = now;
    }

    /// <summary>What the frame's segments give their blocks, to what the search in the reference <paramref name="name"/> found, before the references are chosen.</summary>
    private void ApplyRules(int name)
    {
        _segmentRule!(new Index1D(checked((int)_mvs!.Length)), _constants!.View, _mvs.View, _costs!.View, _p, 16, name);
        if (SmallBlocks) _segmentRule(new Index1D(checked((int)_mvs8!.Length)), _constants.View, _mvs8.View, _costs8!.View, _p, 8, name);
    }

    private async Task LoadStillAsync()
    {
        if (DropLambdaDivisor > 0 | _dropStill != null) return;
        await LoadDropAsync();
        _dropStill = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1DropKernels.StillKernel);
    }

    /// <summary>The blocks of segments that stand still are their prediction, in a frame that leaves no other coefficients out (<see cref="DropResidualsAsync"/> does it too).</summary>
    private void DropStill()
    {
        int blocks = BlockStarts;
        _gains ??= _acc.Allocate1D<int>(blocks * 3L);
        _dropStill!(new Index1D(blocks), _mi!.View, _gains.View, _p);
        _dropApply(new Index1D(blocks * 3), _prediction!.View, _frame!.View, _coefs!.View, _mi.View, _gains.View, new Av1ResidualArgs(_p, 0, _coefStride, -1, 0, 0, 0, 0, 0, 0));
    }

    /// <summary>
    /// What a decoder has for skipped blocks, which do not say it: the segment it predicts, the quantizer and filter levels of the superblock before. Once all blocks have their sizes and
    /// skip flags, before the loop filter.
    /// </summary>
    private void SettleQuantizers(bool keyFrame = false)
    {
        if (_p.SuperblocksAt != 0)
        {
            _settleSuperblocks!(new Index1D(_tiles.TileCount), _constants!.View, _mi!.View, _p);
            if (LastSuperblocks.FilterStep != 0) _superblockLevels!(new Index1D(_p.FrameMiCols * _p.FrameMiRows), _constants.View, _mi.View, _p);
        }
        _mapFrom = -1;
        _mapCoding = null;
        if (LastSegments is not { } segments) return;
        int cells = _p.FrameMiCols * _p.FrameMiRows, everyBlock = segments.BeforeSkip ? 1 : 0;
        if (MapsAgainstLast && Continues(keyFrame) && _hasMap[_references.Context] && _references.Segments[LastSyntax.Slots.Last] != null) _mapFrom = _references.Context * cells;
        bool compared = _mapFrom >= 0;
        if (compared)
        {
            _mapState!.View.MemSetToZero();
            _lastMap!(new Index1D(cells), _mi!.View, _keptMaps!.View, _mapState.View, _p, _mapFrom, everyBlock);
        }
        if (everyBlock == 0) _settleSegments!(new Index1D(_tiles.TileCount), _mi!.View, _mapState!.View, _p, compared ? 1 : 0);
        if (compared)
        {
            StartPrices();
            _priceMap!(new Index1D(cells), _mi!.View, _prices!.View, _mapState!.View, _p, everyBlock, segments.Last + 1);
            _codeMap!(new Index1D(1), _mapState.View, _constants!.View);
            _mapCoding = _mapState.CopyToHostAsync();
        }
        else SayWholeMap();
        _mapCoded = compared;
    }

    /// <summary>Until it is known how the frame's map of segments is coded best, it is all there, whatever the last frame's was.</summary>
    private void SayWholeMap()
    {
        if (!_mapCoded) return;
        _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegUpdateMap, 1), 1);
        _fill(new Index1D(1), _constants.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SegTemporalUpdate, 1), 0);
        _mapCoded = false;
    }

    /// <summary>The map of the frame's segments as a decoder has it, for the frames that go on from it. It takes the slot <paramref name="target"/>.</summary>
    private void KeepSegments(int target)
    {
        if (LastSegments == null | !AdaptProbabilities) return;   // (without its probabilities no frame goes on from it)
        int cells = _p.FrameMiCols * _p.FrameMiRows, place = ContextPlace(target);
        _keptMaps ??= _acc.Allocate1D<int>((long)Math.Max(2, _slotCount) * cells);
        _keepMap!(new Index1D(cells), _mi!.View, _keptMaps.View, _mapState!.View, _mapFrom, place * cells);
        _hasMap[place] = true;
    }

    private async Task LoadSegmentsAsync()
    {
        if (_settleSegments != null) return;
        _segmentCounts ??= _acc.Allocate1D<int>(Av1Segments.Count);
        _mapState ??= _acc.Allocate1D<int>(Av1SegmentKernels.StateInts);
        _mapState.View.MemSetToZero();
        var a = _acc;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _placeSegments = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int>(Vp9.Vp9SegmentKernels.PlaceKernel),
            async () => _segmentActivity = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1SegmentKernels.ActivityKernel),
            async () => _meanActivity = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(Vp8.Vp8InterEncodeKernels.MeanActivityKernel),
            async () => _segmentsByActivity = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(Vp9.Vp9SegmentKernels.ByActivityKernel),
            async () => _countSegments = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Av1SegmentKernels.CountKernel),
            async () => _segmentRule = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1SegmentKernels.RuleKernel),
            async () => _lastMap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1SegmentKernels.LastMapKernel),
            async () => _priceMap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1SegmentKernels.PriceKernel),
            async () => _codeMap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Av1SegmentKernels.CodingKernel),
            async () => _keepMap = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Av1SegmentKernels.KeepKernel),
            async () => _settleSegments = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1SegmentKernels.SettleKernel));
    }

    /// <summary>Four blocks of one vector without coefficients become one of 8 &lt;&lt; <paramref name="log2"/> pixels.</summary>
    private void Merge(int log2)
    {
        int positions = _p.FrameMiCols / (2 << log2) * (_p.FrameMiRows / (2 << log2));
        if (positions > 0) _merge(new Index1D(positions), _mi!.View, _p, log2, _scaled ? 1 : 0);
    }

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>? _proposeRectangles;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>? _applyRectangles;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>? _divide, _strips;

    private Task LoadLargeRectanglesAsync()
    {
        var a = _acc;
        return _applyRectangles != null ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(a,
            async () => _divide = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeTransformKernels.DivideKernel),
            async () => _proposeRectangles = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1LargePartitionKernels.ProposeKernel),
            async () => _applyRectangles = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1LargePartitionKernels.ApplyKernel));
    }

    /// <summary>Of four blocks that are not alike, two that are become one (<see cref="LargeRectangles"/>): of 32x32, then of 64x64, whose squares may be what no area of 32x32 is divided into.</summary>
    private async Task MergeRectanglesAsync()
    {
        await LoadLargeRectanglesAsync();
        for (int log2 = 2; log2 <= 3; log2++)
        {
            int areas = _p.FrameMiCols / (2 << log2) * (_p.FrameMiRows / (2 << log2));
            if (areas == 0) continue;
            _proposeRectangles!(new Index1D(areas), _tables.View, _prices!.View, _mi!.View, _modes!.View, _p, log2, RectangleMergeMargin * 512);
            _applyRectangles!(new Index1D(areas), _mi.View, _modes.View, _p, log2);
        }
    }

    /// <summary>With <see cref="LargeRectangles"/>: how the areas of the last frame are divided (Av1LargePartitionKernels.Count; diagnostics).</summary>
    internal async Task<int[]> CountLargePartitionsAsync() => Av1LargePartitionKernels.Count(await ReadModeInfoAsync(), _p);

    /// <summary>With <see cref="LargeStrips"/>: the last frame's blocks of 32x8, 8x32, 64x16 and 16x64 (diagnostics).</summary>
    internal async Task<int[]> CountLargeStripsAsync()
    {
        int[] mi = await ReadModeInfoAsync(), n = new int[4];
        for (int cell = 0; cell < _p.FrameMiCols * _p.FrameMiRows; cell++)
        {
            int m = cell * Av1Mi.Stride, kind = mi[m + Av1Mi.BSize] - 1 - Av1LargePartitionKernels.StripOf(2);
            if (kind >= 0 && mi[m + Av1Mi.Origin] == ((cell / _p.FrameMiCols << 16) | (cell % _p.FrameMiCols))) n[kind ^ 1]++;
        }
        return n;
    }

    /// <summary>
    /// After blocks were merged: where a reference is scaled, the larger ones' own prediction (Av1InterEncodeKernels.WholeKernel). Before the intra blocks, which are predicted from this.
    /// </summary>
    private async Task PredictMergedAsync(LaunchPacer pacer)
    {
        if (!_scaled) return;
        _whole ??= _acc.Allocate1D<int>(_frameInts);
        for (int plane = 0; plane < 3; plane++) Predict(plane, _whole);
        _takeWhole!(new Index1D(_frameInts), _mi!.View, _whole.View, _prediction!.View, _frame!.View, _p);
        await pacer.LaunchedAsync();
    }

    /// <summary>The inter blocks of 32x32, then of 64x64, that are cheaper with transforms of that size than as four (<see cref="LargeTransforms"/>).</summary>
    private async Task CodeLargeBlocksAsync(LaunchPacer pacer, int qDc, int qAc)
    {
        var cells = new Index1D(_p.FrameMiCols * _p.FrameMiRows);
        int units = Av1LargeTransformKernels.Units(_p), half = units * Av1LargeTransformKernels.UnitIntsOf(_p);
        bool rectangles = LargeRectangles & !_scaled, motions = LargeVectors & !_scaled, strips = LargeStrips & motions;
        if (rectangles) await LoadLargeRectanglesAsync();
        if (motions) await StartLargeMotionsAsync();
        FindSkipped();
        if (LargeBlocks) Merge(1);
        await PredictMergedAsync(pacer);
        for (int log2 = 2; log2 <= Av1LargeTransformKernels.LargestLog2(_p); log2++)
            for (int step = strips ? -1 : 0; step <= (rectangles ? 1 : 0); step++)   // four strips, while every motion is still there; four squares as one; then where they stay four, two of them
            {
                int halves = step < 0 ? 2 : step;
                var a = new Av1LargeTransformArgs
                {
                    P = _p, Log2 = log2, CoefStride = _coefStride, LevelsAt = _levelsAt, Half = half, Kept = LargeShapes * half, QDc = qDc, QAc = qAc, DeadZone = InterDeadZone,
                    Lambda = DropLambda(qAc), Scaled = _scaled ? 1 : 0, Halves = halves, Margin = RectangleMargin * 512,
                    Motions = motions ? EveryPredictor ? 3 : 1 : 0, Trial = motions ? _trialInts : 0,
                };
                var samples = new Index1D(Av1LargeTransformKernels.Samples(a));
                if (motions & halves != 1) await PricePositionsAsync(pacer);   // (two of four squares become one where the four stay: nothing changes there)
                await WeighLargeAsync(pacer, a);
                if (halves == 2) _strips!(new Index1D(Av1LargeTransformKernels.Blocks(a) >> 3), _tables.View, _prices!.View, _mi!.View, _largeBlocks!.View, _positionPrices!.View, a);
                else if (halves != 0) _divide!(new Index1D(Av1LargeTransformKernels.Blocks(a) >> 2), _tables.View, _prices!.View, _mi!.View, _largeBlocks!.View, motions ? _positionPrices!.View : _tables.View, a);
                else if (LargeChoices != null)
                {
                    int[] weighed = await _largeBlocks!.View.CopyToHostAsync();
                    for (int block = 0; block < units * 4; block += log2 == 3 ? 4 : 1)
                        if (Av1LargeTransformKernels.Choice(weighed, block) is { } choice) LargeChoices.Add(choice);
                }
                if (motions)
                {
                    _takeMotion!(cells, _mi!.View, _trialMi!.View, _largeBlocks!.View, _largeMotionCount!.View, a);
                    _takePrediction!(samples, _prediction!.View, _trial!.View, _largeBlocks.View, a);
                }
                _keep(samples, _coefs!.View, _largeBlocks!.View, a);
                _place(cells, _mi!.View, _coefs.View, _largeBlocks.View, a);
                if (LargeBlocks & halves == 0) Merge(log2);
                await PredictMergedAsync(pacer);
                _largeReconstruct(samples, _prediction!.View, _frame!.View, _largeBlocks.View, _largeWork!.View, a);
                await pacer.LaunchedAsync();
            }
    }

    // LargeVectors: the mode info and the prediction of the blocks that are weighed, those across, then those higher than wide
    // and the blocks as they are with their modes, and what each 16x16 position costs
    private MemoryBuffer1D<int, Stride1D.Dense>? _trialMi, _trial, _motionScratch, _largeMotionCount, _settledMi, _positionPrices;
    private int _trialInts;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int>? _proposeMotion;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int>? _motionError;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int>? _modePrices;
    private Action<Index1D, ArrayView<int>, ArrayView<int>>? _copyInfo;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>? _slotPrices;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>? _takeMotion;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>? _takePrediction;

    /// <summary>The last frame's blocks with the motion of one of their quarters that were not alike: of 32x32, of 64x64, of half of 32x32, of half of 64x64 (diagnostics).</summary>
    internal async Task<int[]> CountLargeMotionsAsync() => _largeMotionCount == null ? new int[4] : (await _largeMotionCount.CopyToHostAsync()).Take(4).ToArray();

    private async Task StartLargeMotionsAsync()
    {
        var a = _acc;
        if (_takePrediction == null)
            await KernelLoadBatch.TogetherAsync(a,
                async () => _proposeMotion = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int>(Av1LargeMotionKernels.ProposeKernel),
                async () => _motionError = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int>(Av1LargeMotionKernels.ErrorKernel),
                async () => _modePrices = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs, int>(
                    Av1LargeMotionKernels.ModePriceKernel),
                async () => _copyInfo = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Av1LargeMotionKernels.CopyKernel),
                async () => _slotPrices = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int, int>(Av1LargeMotionKernels.SlotPriceKernel),
                async () => _takeMotion = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeMotionKernels.TakeKernel),
                async () => _takePrediction = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeMotionKernels.TakePredictionKernel));
        if (LargeStrips)
            _strips ??= await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1LargeTransformArgs>(Av1LargeTransformKernels.StripsKernel);
        int grids = LargeShapes, info = _p.FrameMiCols * _p.FrameMiRows * Av1Mi.Stride;
        _trialInts = (_frameInts + 63) & ~63;   // both parts are bound by themselves
        if (_trial == null || _trial.Length < (long)grids * _trialInts)
        {
            _trial?.Dispose();
            _trial = a.Allocate1D<int>((long)grids * _trialInts);
        }
        if (_trialMi == null || _trialMi.Length < (long)grids * info)
        {
            _trialMi?.Dispose();
            _trialMi = a.Allocate1D<int>((long)grids * info);
        }
        if (_settledMi == null || _settledMi.Length < info)
        {
            _settledMi?.Dispose();
            _settledMi = a.Allocate1D<int>(info);
        }
        int positions = _p.FrameMiCols * _p.FrameMiRows / 4 * Av1LargeMotionKernels.PositionInts;   // (more than there are)
        if (_positionPrices == null || _positionPrices.Length < positions)
        {
            _positionPrices?.Dispose();
            _positionPrices = a.Allocate1D<int>(positions);
        }
        _motionScratch ??= a.Allocate1D<int>((long)MotionWave * Av1InterEncodeKernels.LocInts);
        _largeMotionCount ??= a.Allocate1D<int>(6);
        _largeMotionCount.View.MemSetToZero();
    }

    /// <summary>The most threads of a launch that looks for vector stacks for large blocks.</summary>
    private const int MotionWave = 8192;

    /// <summary>What every 16x16 position costs as it is now (Av1LargeMotionKernels.SlotPriceKernel).</summary>
    private async Task PricePositionsAsync(LaunchPacer pacer)
    {
        var cells = new Index1D(_p.FrameMiCols * _p.FrameMiRows);
        _copyInfo!(cells, _mi!.View, _settledMi!.View);
        await ChooseModesAsync(pacer, _settledMi.View);
        SayWholeMap();
        var symbols = PrepareSymbols(keyFrame: false);
        for (int w = 0; w < symbols.Slots; w += symbols.Wave)
        {
            await SymbolizeWaveAsync(pacer, symbols, _settledMi.View, w, keyFrame: false);
            _slotPrices!(new Index1D(symbols.Threads), _prices!.View, _settledMi.View, _sym!.View, _positionPrices!.View, _p, symbols.Wave, w);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>The candidates with the best of the motions they may have, their prediction, and what they say besides coefficients.</summary>
    private async Task TryMotionsAsync(LaunchPacer pacer, Av1LargeTransformArgs a, int blocks)
    {
        int cells = _p.FrameMiCols * _p.FrameMiRows, grids = a.Halves != 0 ? 2 : 1, motions = Av1LargeMotionKernels.Most(a);
        for (int k = 0; k <= motions; k++)
        {
            _proposeMotion!(new Index1D(cells * grids), _mi!.View, _largeBlocks!.View, _trialMi!.View, a, k < motions ? k : -1);
            for (int grid = 0; grid < grids; grid++)
                for (int plane = 0; plane < 3; plane++)
                    Predict(plane, _trial!.View.SubView((long)grid * _trialInts, _frameInts), _trialMi.View.SubView((long)grid * cells * Av1Mi.Stride, (long)cells * Av1Mi.Stride));
            await pacer.LaunchedAsync();
            if (k == motions) break;
            for (int first = 0; first < blocks; first += MotionWave)
            {
                _modePrices!(new Index1D(Math.Min(MotionWave, blocks - first)), _constants!.View, _prices!.View, _settledMi!.View, _trialMi!.View, _largeBlocks!.View, _motionScratch!.View, _positionPrices!.View, a, first);
                await pacer.LaunchedAsync();
            }
            _motionError!(new Index1D(blocks), _tables.View, _source!.View, _trial!.View, _largeBlocks.View, a, k);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>The candidates of a size with their levels, what they and the blocks they would replace cost, and the choice.</summary>
    private async Task WeighLargeAsync(LaunchPacer pacer, Av1LargeTransformArgs a)
    {
        int blocks = Av1LargeTransformKernels.Blocks(a), planes = blocks * 3, priced = blocks * Av1LargeTransformKernels.Priced(a), wave = (int)Math.Min(priced, _priceLevels!.Length / Av1FrameSequentialEncodeKernel.LevelsLength);
        var samples = new Index1D(Av1LargeTransformKernels.Samples(a));
        var price = LastSyntax.SelectTransforms ? _splitPrice : _price;
        _candidates(new Index1D(blocks), _mi!.View, _constants!.View, _largeBlocks!.View, a);
        if (a.Motions != 0) await TryMotionsAsync(pacer, a, blocks);
        var prediction = a.Motions != 0 ? _trial! : _prediction!;
        _largeResidual(samples, _source!.View, prediction.View, _largeBlocks.View, _largeWork!.View, a);
        for (int pass = 0; pass < 2; pass++)
        {
            _transform(samples, _largeWork.View, _cosines!.View, _largeBlocks.View, a, pass);
            await pacer.LaunchedAsync();
        }
        _candidateLevels(samples, _tables.View, _coefs!.View, _largeBlocks.View, _largeWork.View, a);
        for (int first = 0; first < priced; first += wave)
        {
            price(new Index1D(Math.Min(wave, priced - first)), _tables.View, _prices!.View, _mi.View, _coefs.View, _largeBlocks.View, _priceLevels!.View, a, first);
            await pacer.LaunchedAsync();
        }
        // what a decoder would show of every candidate: the choice is made on it
        _records(new Index1D(planes), _largeBlocks.View, _largeRecords!.View, a);
        _inverse(new Index1D(Math.Min(planes, Av1ReconKernels.ItxThreads)), _largeRecords.View, _largeWork.View, _tables.View, _inverseScratch!.View, planes, _p.BitDepth);
        await pacer.LaunchedAsync();
        _choose(new Index1D(blocks), _tables.View, _source.View, prediction.View, _frame!.View, _coefs.View, _largeBlocks.View, _largeWork.View, a);
        await pacer.LaunchedAsync();
    }

    /// <summary>The inter blocks' modes, each the cheapest that gives its vector.</summary>
    private async Task ChooseModesAsync(LaunchPacer pacer, ArrayView<int> mi)
    {
        int cells = _p.FrameMiCols * _p.FrameMiRows, units = cells / 4, wave = checked((int)(_modeScratch!.Length / Av1InterEncodeKernels.LocInts));
        for (int at = 0; at < units; at += wave)
        {
            _mode(new Index1D(Math.Min(wave, units - at)), _constants!.View, _prices!.View, mi, _modes!.View, _modeScratch.View, _p, at, EveryPredictor ? 3 : 1);
            await pacer.LaunchedAsync();
        }
        _applyModes(new Index1D(cells), mi, _modes!.View, _p);
    }

    /// <summary>
    /// The inter blocks' modes, each the cheapest that gives its vector, once the frame is coded: before it, blocks of one vector without coefficients
    /// become larger ones (<see cref="LargeBlocks"/>), whose neighbours are others.
    /// </summary>
    private async Task DecideModesAsync()
    {
        int cells = _p.FrameMiCols * _p.FrameMiRows;
        if (LargeBlocks & !_scaled)   // (else they are already: the picture depends on it)
        {
            for (int log2 = 1; log2 <= 3; log2++) Merge(log2);
            if (LargeRectangles) await MergeRectanglesAsync();
        }
        SettleGlobalBlocks();
        await ChooseModesAsync(new LaunchPacer(_acc), _mi!.View);
        if (!LastSyntax.SkipModes) return;
        // without such a block the header says that there is none, and no block says anything
        await LoadSkipModesAsync();
        _skipModeCount.View.MemSetToZero();
        _countSkipModes!(new Index1D(cells), _mi.View, _skipModeCount.View);
        if ((await _skipModeCount.CopyToHostAsync())[0] == 0) SetSyntax(LastSyntax with { SkipModes = false, SkipModeWith = 0 });
    }

    /// <summary>The probabilities this frame starts from to <c>_prices</c>, and the buffers of the passes that price symbols.</summary>
    private void StartPrices(bool keyFrame = false)
    {
        if (_prices == null)
        {
            _prices = _acc.Allocate1D<int>(Av1LargeTransformKernels.PricesLength);
            _prices.View.SubView(Av1ContextLayout.Size, Av1LargeTransformKernels.PricesLength - Av1ContextLayout.Size).CopyFromCPU(Av1LargeTransformKernels.Prices());
        }
        // a 64x64 unit has 64 blocks of 8x8 (256 of 4x4, where there are such) and 60 planes of large blocks and their quarters
        if (LargeTransforms | DropLambdaDivisor > 0 | TransformTypes | SplitTransforms | ShapePrices | VectorPrices | ToolPrices | NarrowBlocks) _priceLevels ??= _acc.Allocate1D<byte>(Math.Min(PriceWave, Av1LargeTransformKernels.Units(_p) * (NarrowBlocks ? 256L : 64L)) * Av1FrameSequentialEncodeKernel.LevelsLength);
        var (cdfs, cdfsAt) = StartingCdfs(Continues(keyFrame));
        _startContexts(new Index1D(Av1ContextLayout.Size), _prices.View, cdfs, cdfsAt);
    }

    /// <summary>The shapes of the 16x16 positions, with the vectors of their blocks, to <c>_mvs</c> and <c>_mvs8</c> (<see cref="ShapePrices"/>). After the motion search.</summary>
    private async Task ChooseShapesAsync(int qDc, int qAc, int splitBias)
    {
        await LoadShapesAsync();
        StartPrices();
        int units = checked((int)_mvs8!.Length), positions = checked((int)_mvs!.Length);
        int wave = (int)Math.Min(positions, Math.Min(_xfShort!.Length / Av1FrameSequentialEncodeKernel.XfShortLength, _priceLevels!.Length / Av1FrameSequentialEncodeKernel.LevelsLength));
        _shapes ??= _acc.Allocate1D<int>(Av1BlockShapeKernels.Length(units, positions));
        _shapes.View.SubView(0, units).CopyFrom(_mvs8.View);
        _shapes.View.SubView(Av1BlockShapeKernels.PositionsAt(units), positions).CopyFrom(_mvs.View);
        _shapeCount.View.MemSetToZero();
        var pacer = new LaunchPacer(_acc);
        int modes = (RectangularBlocks ? Av1BlockShapeKernels.WithHalves : 0) | (InterThrees ? Av1BlockShapeKernels.WithThrees : 0) | (InterTrim ? Av1BlockShapeKernels.WithTrim : 0);
        for (int at = 0; at < positions; at += wave)
        {
            _chooseShapes!(new Index1D(Math.Min(wave, positions - at)), _reference!.View, _constants!.View, _source!.View, _prices!.View, _shapes.View, _xfInt!.View, _xfShort.View, _priceLevels.View,
                new Av1ResidualArgs(_p, at, _coefStride, -1, 0, modes, qDc, qAc, DropLambda(qAc), InterDeadZone));
            await pacer.LaunchedAsync();
        }
        _applyShapes!(new Index1D(positions), _mvs.View, _costs!.View, _mvs8.View, _costs8!.View, _shapes.View, _shapeCount.View, _p, splitBias);
    }

    /// <summary>
    /// The last inter frame's 16x16 positions of one block, of four, of two across and of two beside each other, then of three with the large one below, above, on the right and on the left
    /// (<see cref="ShapePrices"/>; diagnostics).
    /// </summary>
    internal async Task<int[]> CountShapesAsync() => await _shapeCount.CopyToHostAsync();

    /// <summary>How many of <paramref name="units"/> threads have room in the transform's and the levels' buffers at once.</summary>
    private int PriceThreads(int units)
        => (int)Math.Min(units, Math.Min(_xfShort!.Length / Av1FrameSequentialEncodeKernel.XfShortLength, _priceLevels!.Length / Av1FrameSequentialEncodeKernel.LevelsLength));

    /// <summary>The inter blocks' vectors in the mode info by their real prices (<see cref="VectorPrices"/>). After <see cref="PlaceBlocks"/> and <see cref="StartPrices"/>, before anything looks at the vectors.</summary>
    private async Task ChooseVectorsAsync(int qDc, int qAc)
    {
        await LoadVectorChoiceAsync();
        int cells = _p.FrameMiCols * _p.FrameMiRows, units = cells / 4, wave = PriceThreads(units);
        var pacer = new LaunchPacer(_acc);
        _vectorCount.View.MemSetToZero();
        for (int turn = 0; turn < 2 * VectorRounds; turn++)
        {
            for (int at = 0; at < units; at += wave)
            {
                _chooseVectors!(new Index1D(Math.Min(wave, units - at)), _reference!.View, _constants!.View, _source!.View, _prices!.View, _mi!.View, _modes!.View, _xfInt!.View, _xfShort.View, _priceLevels!.View,
                    new Av1ResidualArgs(_p, at, _coefStride, turn & 1, 0, (InterTrim ? Av1VectorChoiceKernels.WithTrim : 0) | (EveryPredictor ? 3 : 1), qDc, qAc, DropLambda(qAc), InterDeadZone, (int)Math.Round(VectorStayBits * 512)));
                await pacer.LaunchedAsync();
            }
            _applyVectors!(new Index1D(cells), _mi!.View, _modes!.View, _vectorCount.View, _p);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>
    /// The inter blocks that are divided into some of 4 pixels in width or height, to the mode info, and the prediction of all as they are then to <c>_frame</c> (<see cref="NarrowBlocks"/>); the task
    /// has how many there are of each kind. The last of the choices among the inter blocks, before what they leave over is coded.
    /// </summary>
    private async Task<Task<int[]>> DivideBlocksAsync(int qDc, int qAc)
    {
        await LoadNarrowAsync();
        int cells = _p.FrameMiCols * _p.FrameMiRows;
        _narrow ??= _acc.Allocate1D<int>(cells / 4 * (long)Av1NarrowBlockKernels.Ints);
        _narrowCount.View.MemSetToZero();
        var pacer = new LaunchPacer(_acc);
        for (int log2 = 0; log2 < 2; log2++)
        {
            int size4 = 2 << log2, areas = _p.FrameMiCols / size4 * (_p.FrameMiRows / size4), wave = PriceThreads(areas);
            for (int at = 0; at < areas; at += wave)
            {
                _chooseNarrow!(new Index1D(Math.Min(wave, areas - at)), _reference!.View, _constants!.View, _source!.View, _prices!.View, _mi!.View, _narrow.View, _xfInt!.View, _xfShort!.View, _priceLevels!.View,
                    new Av1ResidualArgs(_p, at, _coefStride, log2, 0, (InterTrim ? Av1NarrowBlockKernels.WithTrim : 0) | (EveryPredictor ? 3 : 1), qDc, qAc, DropLambda(qAc), InterDeadZone, (int)Math.Round(NarrowStayBits * 512)));
                await pacer.LaunchedAsync();
            }
            if (areas > 0) _applyNarrow!(new Index1D(cells), _mi!.View, _narrow.View, _narrowCount.View, _p, log2);
        }
        for (int plane = 0; plane < 3; plane++) Predict(plane);
        return _narrowCount.CopyToHostAsync();
    }

    /// <summary>The last inter frame's blocks of 8x4, 4x8, 4x4, 16x4 and 4x16 (<see cref="NarrowBlocks"/>; diagnostics).</summary>
    internal async Task<int[]> CountNarrowBlocksAsync() => await _narrowCount.CopyToHostAsync();

    /// <summary>How many places the inter blocks of the frame may start at (Av1DropKernels.Locate).</summary>
    private int BlockStarts => checked((int)_mvs!.Length << Av1InterEncodeKernels.StartsLog2(_p));

    /// <summary>How often a block of the last inter frame took another vector than it had (<see cref="VectorPrices"/>; diagnostics).</summary>
    internal async Task<int> CountVectorChoicesAsync() => (await _vectorCount.CopyToHostAsync())[0];

    /// <summary>The inter blocks' transform types to the mode info (Av1TransformTypeKernels). After <see cref="StartPrices"/>; <c>_frame</c> has the prediction.</summary>
    private async Task ChooseTypesAsync(LaunchPacer pacer, int qDc, int qAc)
    {
        int blocks = BlockStarts, wave = (int)Math.Min(blocks, Math.Min(_xfShort!.Length / Av1FrameSequentialEncodeKernel.XfShortLength, _priceLevels!.Length / Av1FrameSequentialEncodeKernel.LevelsLength));
        for (int at = 0; at < blocks; at += wave)
        {
            _chooseTypes(new Index1D(Math.Min(wave, blocks - at)), _source!.View, _frame!.View, _tables.View, _prices!.View, _mi!.View, _xfInt!.View, _xfShort.View, _priceLevels.View,
                new Av1ResidualArgs(_p, at, _coefStride, -1, 0, InterTrim ? Av1TransformTypeKernels.WithTrim : 0, qDc, qAc, DropLambda(qAc), InterDeadZone));
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>The inter blocks' transform sizes to the mode info (<see cref="SplitTransforms"/>). After <see cref="ChooseTypesAsync"/>; <c>_frame</c> has the prediction.</summary>
    private async Task ChooseSplitsAsync(LaunchPacer pacer, int qDc, int qAc)
    {
        int blocks = BlockStarts, wave = (int)Math.Min(blocks, Math.Min(_xfShort!.Length / Av1FrameSequentialEncodeKernel.XfShortLength, _priceLevels!.Length / Av1FrameSequentialEncodeKernel.LevelsLength));
        for (int at = 0; at < blocks; at += wave)
        {
            _chooseSplits(new Index1D(Math.Min(wave, blocks - at)), _source!.View, _frame!.View, _tables.View, _prices!.View, _mi!.View, _xfInt!.View, _xfShort.View, _priceLevels.View,
                new Av1ResidualArgs(_p, at, _coefStride, -1, 0, InterTrim ? Av1TransformSplitKernels.WithTrim : 0, qDc, qAc, DropLambda(qAc), InterDeadZone));
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>The last inter frame's 8x8 units of larger blocks with a luma transform of their own, and those with four (<see cref="SplitTransforms"/>; diagnostics).</summary>
    internal async Task<int[]> CountSplitsAsync() => (await _splitCount.CopyToHostAsync())[..2];

    /// <summary>The last frame's intra blocks with luma transforms of half their size, and of a quarter (<see cref="IntraDepths"/>; diagnostics).</summary>
    internal async Task<int[]> CountIntraDepthsAsync() => (await _splitCount.CopyToHostAsync())[2..];

    /// <summary>The blocks' skip flags to the mode info, from the coefficients that are there now.</summary>
    private void FindSkipped(bool keyFrame = false)
    {
        var cells = new Index1D(_p.FrameMiCols * _p.FrameMiRows);
        if (!SaysSizes(keyFrame))
        {
            _skip(cells, _mi!.View, _coefs!.View, _p, _coefStride);
            return;
        }
        _splitCount.View.MemSetToZero();
        _splitSkip(cells, _mi!.View, _coefs!.View, _splitCount.View, _p, _coefStride);
    }

    /// <summary>What a bit of a transform block's symbols is worth, in the squared error of its coefficients.</summary>
    private int DropLambda(int qAc) => (int)Math.Clamp((long)qAc * qAc / (DropLambdaDivisor == 0 ? 16 : DropLambdaDivisor), 1, int.MaxValue);

    /// <summary>Leaves out the inter blocks' coefficients that are not worth their bits (Av1DropKernels).</summary>
    private async Task DropResidualsAsync(LaunchPacer pacer, int qAc)
    {
        int blocks = BlockStarts;
        _gains ??= _acc.Allocate1D<int>(blocks * 3L);
        _dropGains(new Index1D(blocks * 3), _source!.View, _prediction!.View, _frame!.View, _mi!.View, _gains.View, _p);
        int lambda = DropLambda(qAc), wave = (int)Math.Min(blocks, _priceLevels!.Length / Av1FrameSequentialEncodeKernel.LevelsLength);
        var choose = LastSyntax.SelectTransforms ? _splitDropChoose : _dropChoose;
        for (int at = 0; at < blocks; at += wave)
        {
            choose(new Index1D(Math.Min(wave, blocks - at)), _tables.View, _prices!.View, _coefs!.View, _mi.View, _gains.View, _priceLevels!.View,
                new Av1ResidualArgs(_p, at, _coefStride, -1, 0, 0, 0, 0, lambda, 0));
            await pacer.LaunchedAsync();
        }
        _dropApply(new Index1D(blocks * 3), _prediction.View, _frame.View, _coefs!.View, _mi.View, _gains.View, new Av1ResidualArgs(_p, 0, _coefStride, -1, 0, 0, 0, 0, lambda, 0));
    }

    /// <summary>The CDFs a frame starts from: those kept of the frame before, or the defaults for its quantizer; and where they start in their buffer.</summary>
    private (ArrayView<int> Cdfs, int At) StartingCdfs(bool continued) => continued ? (_keptContexts.View, _references.Context * ContextStride) : (_constants!.View, Av1InterEncodeKernels.CtxAt);

    /// <summary>How a frame's symbols are written: <see cref="Wave"/> slots of every tile at once, <see cref="Threads"/> in all, of the <see cref="Slots"/> of the largest one.</summary>
    private readonly record struct SymbolWaves(int Slots, int Wave, int Threads, Av1FrameBatchStrides Strides, SerialThreadPlacement Placement, SerialThreadPlacement LargePlacement, bool Larges);

    private SymbolWaves PrepareSymbols(bool keyFrame)
    {
        int tileCount = _p.TileCols * _p.TileRows;
        var (sbCols, sbRows) = Av1FrameSequentialEncodeKernel.LargestTileSb(_p);
        int slots = sbCols * sbRows * 16, wave = Av1FrameSequentialEncodeKernel.GetWaveSlots(tileCount, slots), threads = checked(tileCount * wave);
        EnsureSymbolBuffers(threads);
        var placement = SerialThreadPlacement.Create(_acc, SymbolizerOf(keyFrame).Group, threads);
        bool larges = (keyFrame ? UsesLargeIntra : LargeTransforms) & _p.BaseQIndex != 0;
        return new(slots, wave, threads, new Av1FrameBatchStrides { TileStride = _tileStride, ScratchIntStride = _scratchIntLen, WaveSlots = wave, CoefStride = _coefStride }, placement,
            larges ? SerialThreadPlacement.Create(_acc, _coefficientsGroup, threads) : placement, larges);
    }

    private (Action<Index1D, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, Av1FrameSeqEncodeParams, Av1FrameBatchStrides, int, int> Run,
        int Group) SymbolizerOf(bool keyFrame)
        => _p.BaseQIndex == 0 ? (_symbolizeLossless, _symbolizeLosslessGroup) : (keyFrame ? _keyFrameSizes : LastSyntax.SelectTransforms) ? (_symbolizeSplit, _symbolizeSplitGroup)
            : WritesRectangles ? (_symbolizeRectangles, _symbolizeRectanglesGroup) : (_symbolize, _symbolizeGroup);

    /// <summary>The symbols of the slots from <paramref name="first"/> on, of the blocks in <paramref name="mi"/>.</summary>
    private async Task SymbolizeWaveAsync(LaunchPacer pacer, SymbolWaves symbols, ArrayView<int> mi, int first, bool keyFrame)
    {
        var strides = symbols.Strides;
        strides.Placement = symbols.Placement;
        SymbolizerOf(keyFrame).Run(new Index1D(checked((int)symbols.Placement.Extent)), _constsByte.View, _constsUshort.View, _constants!.View, mi, _coefs!.View, _sym!.View, _levels!.View, _p, strides, first,
            keyFrame ? 1 : 0);
        await pacer.LaunchedAsync();
        if (!symbols.Larges) return;
        strides.Placement = symbols.LargePlacement;
        _coefficients(new Index1D(checked((int)symbols.LargePlacement.Extent)), _tables.View, mi, _coefs.View, _sym.View, _levels.View, _p, strides, first, _levelsAt);
        await pacer.LaunchedAsync();
    }

    /// <summary>The temporal unit of the frame whose mode info is in <c>_mi</c> and whose coefficients are in <c>_coefs</c>. Its probabilities are kept for <paramref name="target"/>, the slot it takes.</summary>
    private async Task<int> EncodeSymbolsAsync(int width, int height, Av1TileLayout tiles, ArrayView1D<byte, Stride1D.Dense> output, int target, bool keyFrame = false)
    {
        _tile!.View.MemSetToZero();
        _tileLen!.View.MemSetToZero();
        _scratchInt!.View.MemSetToZero();
        int cdefBits = LastCdef?.Bits ?? 0;
        if (cdefBits != _cdefBits) _fill(new Index1D(1), _constants!.View.SubView(Av1InterEncodeKernels.MetaAt + Av1FrameMeta.CdefBits, 1), cdefBits);
        _cdefBits = cdefBits;

        int tileCount = tiles.TileCount;
        var symbols = PrepareSymbols(keyFrame);
        int slots = symbols.Slots, wave = symbols.Wave, threads = symbols.Threads;
        var strides = symbols.Strides;
        var tilePlacement = SerialThreadPlacement.Create(_acc, _rangeCodeGroup, tileCount);
        var pacer = new LaunchPacer(_acc);
        LastProbabilities = !AdaptProbabilities ? Av1Probabilities.Fixed : Continues(keyFrame) ? Av1Probabilities.Continued : Av1Probabilities.Adapted;
        var (cdfs, cdfsAt) = StartingCdfs(LastProbabilities == Av1Probabilities.Continued);
        _startContexts(new Index1D(checked((int)_contexts!.Length)), _contexts.View, cdfs, cdfsAt);
        if (TileSymbols != null)
        {
            TileSymbols.Add((await _contexts.View.SubView(0, Av1ContextLayout.Size).CopyToHostAsync()).ToList());
            for (int tile = 0; tile < tileCount; tile++) TileSymbols.Add(new List<int>());
        }
        for (int w = 0; w < slots; w += wave)
        {
            await SymbolizeWaveAsync(pacer, symbols, _mi!.View, w, keyFrame);
            if (TileSymbols != null)
            {
                int[] entries = await _sym!.View.CopyToHostAsync();
                int slotInts = Av1SymbolStreamGpu.SlotIntsOf(_p);
                for (int t = 0; t < threads; t++)
                    TileSymbols[TileSymbols.Count - tileCount + t / wave].AddRange(entries.AsSpan(t * slotInts + 1, entries[t * slotInts]).ToArray());
            }
            await TimeAsync("symbols");
            strides.Placement = tilePlacement;
            _rangeCode(new Index1D(checked((int)tilePlacement.Extent)), _tile.View, _tileLen.View, _sym!.View, _scratchInt.View, _contexts.View, _p, strides, w,
                AdaptProbabilities ? 1 : 0);
            await pacer.LaunchedAsync();
            await TimeAsync("range coder");
        }

        int cap = Av1KeyframeEncoderGpu.MaxEncodedSize(width, height, Format.Chroma);
        LastSegmentMap = LastSegments != null & _mapCoding != null ? (Av1SegmentMap)(await _mapCoding!)[Av1SegmentKernels.Coding] : Av1SegmentMap.Alone;
        var (blob, bOffset, bLen) = Framing(keyFrame && !_intraOnly);
        _obu.Run(blob, _tile.View, _tileLen.View, _tileOff!.View, output, _outLen.View, bOffset, bLen, tileCount, _tileStride, cap);
        if (AdaptProbabilities)
        {
            // the CDFs of the tile the header names (context_update_tile_id), with every adaptation counter back at 0 (av1_reset_cdf_symbol_counters)
            var kept = _keptContexts.View.SubView(ContextPlace(target) * (long)ContextStride, Av1ContextLayout.Size);
            _keepContext(new Index1D(Av1ContextLayout.Size), _contexts!.View, kept, _tileOff.View, Av1ObuAssembleKernel.KeptTileAt(tileCount));
            _resetCounters(new Index1D(Av1TableData.Data[Av1Tables.CdfCounters]), kept, _tables.View);
        }
        await _acc.SynchronizeAsync();
        return (await _outLen.CopyToHostAsync())[0];
    }

    /// <summary>The buffers and kernels for a picture.</summary>
    private async Task StartAsync(int width, int height, int baseQIndex, Av1TileLayout tiles, bool keyFrame = false)
    {
        // a frame of another size than the last one, in the middle of a stream: its references go on
        var (key, _, _) = KeyOf(width, height, baseQIndex, tiles);
        bool goesOn = _sized != null & _hasReference & !keyFrame & key.Size != _key.Size & key.Stream == _key.Stream;
        if (goesOn)
        {
            if (_references.Ahead.Length > 0) throw new InvalidOperationException(StillWaiting);
            await _acc.SynchronizeAsync();   // before the buffers go
        }
        Prepare(width, height, baseQIndex, tiles, goesOn);
        await EnsureKernelsAsync(lossless: baseQIndex == 0);
        if (_wide != null) await _wide.LoadAsync();
        if (_sized != null)
        {
            await _sized.LoadAsync();
            await _scaler!.LoadAsync();
            _takeWhole ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1InterEncodeKernels.WholeKernel);
        }
        if (_earlier) await LoadEarlierVectorsAsync();   // loaded already, unless the options changed since
        FillNeutralChroma();
        if (_sized == null) return;
        if (goesOn)
            foreach (int slot in SlotsIn(_references)) _scaler!.Planes(_sized.Slot(slot), _sized[slot].Layout, true, Slot(slot), _p, true);
        _sized.Begin(_p.Width, _p.Height);
    }

    private void FillNeutralChroma()
    {
        if (!_neutralChroma) return;
        // a stream without chroma: its planes are 128 (of 8 bits) and its blocks' chroma has no coefficients, once and for all, as no pass changes either
        // (every filter leaves an even plane as it is)
        int luma = _p.ReconUOff, chroma = _frameInts - luma, uvLen = _p.ChromaWidth * _p.ChromaHeight, neutral = 1 << (_p.BitDepth - 1);
        _fill(new Index1D(chroma), _frame!.View.SubView(luma, chroma), neutral);
        _fill(new Index1D(chroma), _reference!.View.SubView(luma, chroma), neutral);
        _fill(new Index1D(2 * uvLen), _source!.View.SubView(_p.UPlaneOff, 2 * uvLen), neutral);
        if (_wide != null) _fill(new Index1D(2 * _wide.P.ChromaWidth * _wide.P.ChromaHeight), _wide.Source.SubView(_wide.P.UPlaneOff, 2 * _wide.P.ChromaWidth * _wide.P.ChromaHeight), neutral);
        _coefs!.View.MemSetToZero();
        _neutralChroma = false;
    }

    /// <summary>The picture's planes on the accelerator to <c>_source</c>; of a stream without chroma only the luma.</summary>
    private void TakePlanes(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v)
    {
        var (source, p) = Incoming();
        int yLen = p.Width * p.Height, uvLen = Format.Monochrome ? 0 : p.ChromaWidth * p.ChromaHeight;
        int size = p.BitDepth > 8 ? 2 : 1, most = (1 << p.BitDepth) - 1;
        if (y.Length < (long)yLen * size || u.Length < (long)uvLen * size || v.Length < (long)uvLen * size) throw new ArgumentException("A plane is too short.");
        _takePlane(new Index1D(yLen), y, source, p.YPlaneOff, most);
        if (uvLen > 0)
        {
            _takePlane(new Index1D(uvLen), u, source, p.UPlaneOff, most);
            _takePlane(new Index1D(uvLen), v, source, p.VPlaneOff, most);
        }
        ShrinkIncoming();
    }

    /// <summary>Where a picture goes, and how it is laid out there.</summary>
    private (ArrayView1D<int, Stride1D.Dense> Planes, Av1FrameSeqEncodeParams Layout) Incoming()
        => _picture != null ? (_picture.View, _pictureLayout) : _wide != null ? (_wide.Source, _wide.P) : (_source!.View, _p);

    /// <summary>The picture in the size in which it is coded.</summary>
    private void ShrinkIncoming()
    {
        int planes = Format.Monochrome ? 1 : 3;
        if (_picture != null) _scaler!.Planes(_picture.View, _pictureLayout, false, _wide?.Source ?? _source!.View, Shown, false, planes);
        if (_wide != null) _scaler!.Planes(_wide.Source, _wide.P, false, _source!.View, _p, false, planes);
    }

    /// <summary><see cref="TakePlanes(ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense})"/> of host planes.</summary>
    private void TakePlanes(ReadOnlyMemory<byte> y, ReadOnlyMemory<byte> u, ReadOnlyMemory<byte> v)
    {
        var (source, p) = Incoming();
        int yLen = p.Width * p.Height, uvLen = Format.Monochrome ? 0 : p.ChromaWidth * p.ChromaHeight;
        int size = p.BitDepth > 8 ? 2 : 1, most = (1 << p.BitDepth) - 1, all = checked((yLen + 2 * uvLen) * size);
        if (y.Length < (long)yLen * size || u.Length < (long)uvLen * size || v.Length < (long)uvLen * size) throw new ArgumentException("A plane is too short.");
        // (the frame before is finished, so nothing reads what this replaces)
        var planes = _hostPlanes.Ensure(all);
        DeviceTransfer.Upload(planes.SubView(0, yLen * size), y.Span.Slice(0, yLen * size));
        if (uvLen > 0)
        {
            DeviceTransfer.Upload(planes.SubView(yLen * size, uvLen * size), u.Span.Slice(0, uvLen * size));
            DeviceTransfer.Upload(planes.SubView((yLen + uvLen) * size, uvLen * size), v.Span.Slice(0, uvLen * size));
        }
        _takePlane(new Index1D(yLen + 2 * uvLen), planes, source, 0, most);
        ShrinkIncoming();
    }

    /// <summary>What a frame's buffers are made for: its size, and all else of the stream; with the sizes that the picture is shown at and coded in. Throws for what cannot be coded.</summary>
    private (((int, int, int, int, int, int) Size, (bool, int, ChromaSampling, bool, bool, int, bool, bool, bool, bool, bool, bool, int, bool) Stream) Key, (int Width, int Height) Shown, (int Width, int Height) Coded)
        KeyOf(int width, int height, int baseQIndex, Av1TileLayout tiles)
    {
        if (Format.ExtraBits is not (0 or 2 or 4)) throw new ArgumentOutOfRangeException(nameof(Format), "AV1 samples have 8, 10 or 12 bits.");
        if (Format.Chroma == ChromaSampling.Yuv440) throw new ArgumentException("AV1 has no 4:4:0.", nameof(Format));
        if (Format.Monochrome & Format.Chroma != ChromaSampling.Yuv420) throw new ArgumentException("A stream without chroma has no other format of it.", nameof(Format));
        if (baseQIndex is < 0 or > 255) throw new ArgumentOutOfRangeException(nameof(baseQIndex), "baseQIndex is 0 (lossless) to 255.");
        int superResolution = Format.SuperResolution;
        if (superResolution is not 0 and (<= Av1SuperResolutionGpu.Eighths or > Av1SuperResolutionGpu.Most)) throw new ArgumentOutOfRangeException(nameof(Format), "Super-resolution codes 8/9 to 8/16 of the width.");
        if (Resize is not 0 and (<= Av1SuperResolutionGpu.Eighths or > Av1SuperResolutionGpu.Most)) throw new ArgumentOutOfRangeException(nameof(Resize), "8/9 to 8/16 of the width and height can be coded.");
        if (Resize != 0 & !Format.Resizes) throw new InvalidOperationException("The stream's format does not say that its frames have several sizes.");
        if (superResolution != 0 & baseQIndex == 0) throw new ArgumentOutOfRangeException(nameof(baseQIndex), "A lossless frame (0) is coded in its whole width: not with super-resolution.");
        var shown = (Width: Av1SuperResolutionGpu.CodedWidth(width, Resize), Height: Av1SuperResolutionGpu.CodedWidth(height, Resize));
        var coded = CodedSize(width, height);
        if (superResolution != 0 & coded.Width < 16 | Resize != 0 & Math.Min(coded.Width, coded.Height) < 16) throw new ArgumentOutOfRangeException(nameof(width), "16 pixels of the width (and, with Resize, of the height) are coded at least.");
        if (Format.Resizes & (2 * coded.Width < width | 2 * coded.Height < height)) throw new ArgumentException("Resize and super-resolution together leave half of the width at least: no reference may be more than twice as wide as a frame.");
        return (((width, height, Resize, superResolution, tiles.TileColsLog2, tiles.TileRowsLog2), (Format.Monochrome, Format.BitDepth, Format.Chroma, OlderReference, KeepsKey, FramesAhead, UsesOrderHints, UsesDualFilters, UsesDistanceWeights, UsesWarpedMotion, UsesMasks, UsesEarlierVectors, Layers, Format.Resizes)),
            shown, coded);
    }

    /// <summary>The buffers for a frame like this, or nothing where they are there already. <paramref name="goesOn"/>: the references stay (<see cref="_sized"/>), the frame has another size only.</summary>
    private void Prepare(int width, int height, int baseQIndex, Av1TileLayout tiles, bool goesOn = false)
    {
        var (key, shownSize, coded) = KeyOf(width, height, baseQIndex, tiles);
        int superResolution = Format.SuperResolution;
        if (key == _key)
        {
            ChangeQuantizer(baseQIndex);
            SetChromaSteps();
            return;
        }
        if (_references.Ahead.Length > 0) throw new InvalidOperationException(StillWaiting);
        DisposeFrameBuffers(goesOn);
        var picture = (Width: width, Height: height);
        (width, height) = coded;
        _p = Av1KeyframeEncoderGpu.BuildParams(width, height, baseQIndex, tiles, out _scratchIntLen);
        _p.Monochrome = Format.Monochrome ? 1 : 0;
        if (Format.Chroma != ChromaSampling.Yuv420)
        {
            int ssx = Format.Chroma.SubsamplingX();
            _p.FullChroma = 1 - ssx;
            _p.HalfChroma = ssx;
            _p.ChromaWidth = (width + ssx) >> ssx; _p.ChromaHeight = height;
            _p.VPlaneOff = _p.UPlaneOff + _p.ChromaWidth * height;
            _p.ReconVOff = _p.ReconUOff + (_p.ReconUOff >> ssx);
        }
        _p.BitDepth = Format.BitDepth;
        _p.Narrow = NarrowBlocks & SmallBlocks & !KeyFramesOnly ? 1 : 0;
        _neutralChroma = Format.Monochrome;
        _tileStride = Av1KeyframeEncoderGpu.TileCapacity(tiles, Format.Chroma);
        int tileCount = tiles.TileCount;
        int[] constants = Av1InterEncodeKernels.BuildConstants(_p);
        _frameInts = checked((int)((long)_p.ReconWidth * _p.ReconHeight * Format.Chroma.MacroblockSamples() / 256));
        (_keepsOlder, _mostAhead) = KeyFramesOnly ? (false, 0) : (OlderReference, FramesAhead);
        _keepsKey = KeepsKey;
        int references = Math.Max(1 + (_keepsOlder ? 1 : 0) + (_keepsKey ? 1 : 0) + _mostAhead, Layers > 1 ? Math.Max(2, Layers - 1) : 1);   // (with layers a frame that nobody refers to must not take the only slot)
        if (Layers > MostTemporalLayers) throw new ArgumentOutOfRangeException(nameof(Format), $"At most {MostTemporalLayers} temporal layers.");
        if (references > 7 | _mostAhead < 0) throw new ArgumentOutOfRangeException(nameof(FramesAhead), "AV1 has eight reference slots: at most five frames ahead with an older reference, four with the key frame as well, six without either.");
        bool sized = superResolution != 0 | Format.Resizes;
        _slotCount = references == 1 & (!sized | KeyFramesOnly) ? 1 : references + 1;   // (the only reference changes places with the frame, unless that can have another size)
        _slotInts = _slotCount == 1 ? _frameInts : (_frameInts + 63) & ~63;   // where WebGPU can bind a view
        System.Array.Clear(_placed);
        System.Array.Clear(_hasVectors);
        System.Array.Clear(_hasMap);
        System.Array.Clear(_keptModels);
        _mapCoded = false;
        _hints = UsesOrderHints;
        _weights = UsesDistanceWeights;
        _earlier = UsesEarlierVectors;
        System.Array.Clear(_distances);
        _mirrored = false;
        _cdefBits = 0;
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.EnableFilterIntra] = FilterIntra ? 1 : 0;
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.AllowScreenContentTools] = Palette ? 1 : 0;
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.EnableDualFilter] = UsesDualFilters ? 1 : 0;
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.EnableMaskedCompound] = UsesMasks ? 1 : 0;
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.EnableDistWtd] = _weights ? 1 : 0;
        if (_weights | _earlier)
        {
            constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.EnableOrderHint] = 1;
            constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.OrderHintBits] = Av1OrderHints.Bits;
        }
        var shown = superResolution == 0 ? _p : Av1SizedReferencesGpu.Layout(_p, shownSize.Width, shownSize.Height);
        if (sized)
        {
            _pictureLayout = Av1SizedReferencesGpu.Layout(_p, picture.Width, picture.Height);
            (_scaler ??= new Av1PlaneScalerGpu(_acc)).Restart(Format.Resizes ? _pictureLayout.UPlaneOff : 0);
            _sized ??= new Av1SizedReferencesGpu(_acc, _pictureLayout, _slotCount);
            if (Resize != 0) _picture = _acc.Allocate1D<int>(_pictureLayout.VPlaneOff + _pictureLayout.ChromaWidth * _pictureLayout.ChromaHeight);
        }
        if (superResolution != 0)
        {
            constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.UseSuperres] = 1;
            constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.SuperresDenom] = superResolution;
            constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.UpscaledWidth] = shownSize.Width;
        }
        int unitsAt = constants.Length;
        if (Restoration) constants = Av1RestorationEncodeKernels.AddUnits(constants, shown, UnitSize(shown));
        if (superResolution != 0) _wide = new Av1SuperResolutionGpu(_acc, _p, shown, constants, unitsAt, constants.Length);
        _segmentMapAt = constants.Length;   // the segments of the 16x16 positions
        System.Array.Resize(ref constants, constants.Length + Av1InterEncodeKernels.Cols16(_p) * ((_p.FrameMiRows + 3) >> 2));
        LastSegments = null;
        _superblocksAt = constants.Length;   // what the superblocks want, then what decoders hold after each
        System.Array.Resize(ref constants, constants.Length + 2 * Av1SuperblockKernels.Ints * ((_p.FrameMiCols + 15) >> 4) * ((_p.FrameMiRows + 15) >> 4));
        LastSuperblocks = default;
        _stepsFor = default;
        _fieldAt = constants.Length;   // the motion field, then the numbers of its projections
        _passesAt = _fieldAt + Av1MotionField.FieldInts(_p.FrameMiRows, _p.FrameMiCols);
        _passes = System.Array.Empty<int>();
        constants[Av1InterEncodeKernels.MetaAt + Av1FrameMeta.TplAt] = _fieldAt - Av1InterEncodeKernels.MetaAt;
        _constants = _acc.Allocate1D<int>(_earlier ? _passesAt + Av1MotionField.MostPasses * Av1MotionField.PassInts : constants.Length);
        _constants.View.SubView(0, constants.Length).CopyFromCPU(constants);
        if (_earlier)
        {
            _keptVectorInts = _p.FrameMiCols * _p.FrameMiRows / 4 * 2;
            _keptVectors = _acc.Allocate1D<int>((long)Math.Max(2, _slotCount) * _keptVectorInts);
        }
        LastSyntax = default;   // what they say
        int[] meta = constants.AsSpan(Av1InterEncodeKernels.MetaAt, Av1FrameMeta.Size).ToArray();
        meta[Av1FrameMeta.WarpAt] = Av1FrameMeta.Size;   // the models of the blocks that are warped, behind it
        _meta = _acc.Allocate1D<int>(Av1FrameMeta.Size + (UsesWarpedMotion ? (long)_p.FrameMiCols * _p.FrameMiRows * Av1Warp.WarpInts : 0));
        _meta.View.SubView(0, Av1FrameMeta.Size).CopyFromCPU(meta);
        _reference = _acc.Allocate1D<int>((long)_slotCount * _slotInts);
        _frame = _acc.Allocate1D<int>(_frameInts);
        _noMask = _acc.Allocate1D<int>(UsesMasks ? _p.ReconUOff : 1);   // the masks by difference, which the luma pass of the prediction leaves for chroma's
        _mvs = _acc.Allocate1D<int>((long)Av1InterEncodeKernels.Cols16(_p) * ((_p.FrameMiRows + 3) >> 2));
        _mvsNext = _acc.Allocate1D<int>(_mvs.Length);
        _costs = _acc.Allocate1D<int>(_mvs.Length);
        int units = _p.FrameMiCols * _p.FrameMiRows / 4;   // 8x8 units
        _modes = _acc.Allocate1D<int>(4L * units);   // a block's at its first cell
        _mvs8 = _acc.Allocate1D<int>(units);
        _mvs8Next = _acc.Allocate1D<int>(units);
        _costs8 = _acc.Allocate1D<int>(units);
        if (_keepsOlder)
        {
            _olderMvs = _acc.Allocate1D<int>(_mvs.Length);
            _olderCosts = _acc.Allocate1D<int>(_mvs.Length);
            _olderMvs8 = _acc.Allocate1D<int>(units);
            _olderCosts8 = _acc.Allocate1D<int>(units);
        }
        if (_mostAhead > 0 | _keepsKey)
        {
            _aheadMvs = _acc.Allocate1D<int>(_mvs.Length);
            _aheadCosts = _acc.Allocate1D<int>(_mvs.Length);
            _aheadMvs8 = _acc.Allocate1D<int>(units);
            _aheadCosts8 = _acc.Allocate1D<int>(units);
        }
        _modeScratch = _acc.Allocate1D<int>((long)Math.Min(units, 1 << 16) * Av1InterEncodeKernels.LocInts);
        _halfW = (width + 1) >> 1; _halfH = (height + 1) >> 1;
        _quarterW = (_halfW + 1) >> 1; _quarterH = (_halfH + 1) >> 1;
        _source = _acc.Allocate1D<int>(checked(width * height + 2 * _p.ChromaWidth * _p.ChromaHeight));
        _sourceLuma = _acc.Allocate1D<byte>(width * height);
        _referenceLuma = _acc.Allocate1D<byte>(width * height);
        _half = _acc.Allocate1D<byte>(2L * _halfW * _halfH);
        _quarter = _acc.Allocate1D<byte>(2L * _quarterW * _quarterH);
        var (sbCols, sbRows) = Av1FrameSequentialEncodeKernel.LargestTileSb(_p);
        _coefStride = checked(sbCols * sbRows * 16 * Av1FrameSequentialEncodeKernel.SlotIntsOf(_p));
        _levelsAt = checked(tileCount * _coefStride);
        int largeInts = LargeTransforms | UsesLargeIntra ? checked(Av1LargeTransformKernels.Units(_p) * Av1LargeTransformKernels.UnitIntsOf(_p)) : 0;
        int shapes = LargeTransforms ? LargeShapes : 1;   // halves and strips of an area lie both ways
        // the chosen large blocks' levels, those higher than wide behind the others, then the inter candidates'
        _coefs = _acc.Allocate1D<int>(_levelsAt + Math.Max((LargeTransforms ? 2L : 1L) * shapes, UsesLargeIntraShapes ? 2L : 1L) * largeInts);
        if (LargeTransforms)
        {
            int blocks = Av1LargeTransformKernels.Units(_p) * 4, records = blocks * 3 * (shapes > 1 ? Av1LargeTransformKernels.RecordsAnArea : 1);
            _largeWork = _acc.Allocate1D<int>(2L * shapes * largeInts);
            _largeBlocks = _acc.Allocate1D<int>(blocks * Av1LargeTransformKernels.RecordsAnArea * Av1LargeTransformKernels.BlockInts);
            _largeRecords = _acc.Allocate1D<int>(records * Av1TxRec.Stride);
            _inverseScratch = _acc.Allocate1D<int>((long)Math.Min(records, Av1ReconKernels.ItxThreads) * Av1Itx.ScratchInts);
        }
        long wave = Math.Min(ResidualWave, _mvs.Length);
        // after the waves' transform scratch, the decoder intra predictor's scratch of each thread of an intra wave (in every tile at most a
        // column of positions, or every other one of a row)
        _intraScratchAt = checked((int)(wave * Av1FrameSequentialEncodeKernel.XfIntLength));
        int tileCols16 = Av1InterEncodeKernels.IntraTile(_p, out int tileRows16);
        _intraThreads = (int)Math.Min(wave, (long)tileCount * Math.Min(tileRows16, (tileCols16 + 1) / 2));
        _intraLevels = _acc.Allocate1D<byte>((long)_intraThreads * Av1FrameSequentialEncodeKernel.LevelsLength);
        _xfInt = _acc.Allocate1D<int>(_intraScratchAt + (long)_intraThreads * (Av1InterEncodeKernels.IntraScratchInts + 4 * 2));   // (then what the four positions of a 32x32 block cost)
        _xfShort = _acc.Allocate1D<short>(wave * Av1FrameSequentialEncodeKernel.XfShortLength);
        // the search's arguments (its mode-info units are 8x8 blocks)
        var a = new int[Vp9MArg.Count];
        a[Vp9RArg.MiCols] = (width + 7) >> 3; a[Vp9RArg.MiRows] = (height + 7) >> 3;
        a[Vp9MArg.Width] = width; a[Vp9MArg.Height] = height; a[Vp9MArg.Stride] = width;
        a[Vp9MArg.HalfW] = _halfW; a[Vp9MArg.HalfH] = _halfH; a[Vp9MArg.QuarterW] = _quarterW; a[Vp9MArg.QuarterH] = _quarterH;
        a[Vp9MArg.LengthCost] = LengthCost(baseQIndex);   // as the VP9 encoder: a bit is worth about one step
        _searchArgs = _acc.Allocate1D(a);
        _tiles = tiles;
        // behind the cells: every position's palettes
        _mi = _acc.Allocate1D<int>(checked(_p.FrameMiCols * _p.FrameMiRows * Av1Mi.Stride + (Palette ? (int)_mvs.Length * Av1PaletteKernels.PositionInts : 0)));
        if (Palette)
            _paletteScratch = _acc.Allocate1D<int>(Math.Min(PaletteWave, wave) * Av1PaletteKernels.ScratchInts);   // as many threads as _xfShort has room for
        _scratchInt = _acc.Allocate1D<int>((long)tileCount * _scratchIntLen);
        _tileOff = _acc.Allocate1D<int>(Av1ObuAssembleKernel.OffsetsLength(tileCount));
        _tile = _acc.Allocate1D<byte>((long)tileCount * _tileStride);
        _tileLen = _acc.Allocate1D<long>(tileCount);
        _contexts = _acc.Allocate1D<int>((long)tileCount * Av1ContextLayout.Size);
        _out = _acc.Allocate1D<byte>(Av1KeyframeEncoderGpu.MaxEncodedSize(width, height, Format.Chroma));
        _key = key;
        SetChromaSteps();
    }

    /// <summary>The motion search's cost of a vector's length at a quantizer.</summary>
    private static int LengthCost(int baseQIndex) => 1 + Av1DequantTables.AcLookup8[baseQIndex] / 32;   // of the bytes it compares

    /// <summary>The quantizer's steps at a quantizer index, for the stream's bits a sample.</summary>
    private int DcStep(int baseQIndex) => Av1DequantTables.DcQuantQtx(baseQIndex, baseQIndex == 0 ? 0 : QuantizerDeltas.YDc, Format.BitDepth);

    /// <summary>The steps of U and V at the frame's quantizer index, and what a bit is worth there: the squared error it may cost goes with the square of the step.</summary>
    private void SetChromaSteps()
    {
        ChromaSteps(ref _p, _p.BaseQIndex, _p.BaseQIndex == 0 ? default : QuantizerDeltas);
        _p.Matrices = new Av1PlaneQuantizers(QuantizerDeltas, Matrices).LevelsAt(_p.BaseQIndex) is { } m ? (15 - m.Y) | (15 - m.U) << 4 | (15 - m.V) << 8 : 0;
    }

    private void ChromaSteps(ref Av1FrameSeqEncodeParams p, int index, Av1QuantizerDeltas d)
    {
        int bits = Format.BitDepth;
        p.UDc = Av1DequantTables.DcQuantQtx(index, d.UDc, bits); p.UAc = Av1DequantTables.AcQuantQtx(index, d.UAc, bits);
        p.VDc = Av1DequantTables.DcQuantQtx(index, d.VDc ?? d.UDc, bits); p.VAc = Av1DequantTables.AcQuantQtx(index, d.VAc ?? d.UAc, bits);
        long luma = (long)AcStep(index) * AcStep(index);
        p.UWorth = (int)Math.Max(1, (256L * p.UAc * p.UAc + luma / 2) / luma);
        p.VWorth = (int)Math.Max(1, (256L * p.VAc * p.VAc + luma / 2) / luma);
    }

    private int AcStep(int baseQIndex) => Av1DequantTables.AcQuantQtx(baseQIndex, 0, Format.BitDepth);

    /// <summary>
    /// The next frame's quantizer; the reference stays. It is in the parameters every launch gets and in the headers. What else depends on it: the motion
    /// search's cost of a vector, and among the constants the default coefficient CDFs, which come in four ranges of it.
    /// </summary>
    private void ChangeQuantizer(int baseQIndex)
    {
        if (baseQIndex == _p.BaseQIndex) return;
        int from = Av1DefaultContext.QContext(_p.BaseQIndex), to = Av1DefaultContext.QContext(baseQIndex);
        _p.BaseQIndex = baseQIndex;
        if (from != to)
            _constants!.View.SubView(Av1InterEncodeKernels.CtxAt, Av1ContextLayout.Size).CopyFromCPU(
                Array.ConvertAll(Av1DefaultContext.All[(to * Av1ContextLayout.Size)..((to + 1) * Av1ContextLayout.Size)], c => (int)c));
        _searchArgs!.View.SubView(Vp9MArg.LengthCost, 1).CopyFromCPU(new[] { LengthCost(baseQIndex) });
    }

    private void EnsureSymbolBuffers(int threads)
    {
        long symbols = (long)threads * (Av1SymbolStreamGpu.SlotIntsOf(_p) + Av1InterEncodeKernels.SymbolLocInts);
        if (_levels != null && _levels.Length >= (long)threads * Av1FrameSequentialEncodeKernel.LevelsLength && _sym!.Length >= symbols) return;
        _sym?.Dispose(); _levels?.Dispose();
        _sym = _acc.Allocate1D<int>(symbols);
        _levels = _acc.Allocate1D<byte>((long)threads * Av1FrameSequentialEncodeKernel.LevelsLength);
    }

    /// <param name="goesOn">The stream's references stay, those of <see cref="_sized"/>.</param>
    private void DisposeFrameBuffers(bool goesOn = false)
    {
        _constants?.Dispose(); _mi?.Dispose(); _scratchInt?.Dispose(); _tileOff?.Dispose();
        _tile?.Dispose(); _out?.Dispose(); _tileLen?.Dispose(); _contexts?.Dispose();
        _constants = _mi = _scratchInt = _tileOff = null;
        _tile = _out = null;
        _tileLen = null;
        _contexts = null;
        _undo = null;
        if (!goesOn)
        {
            _references = References.One(-1);
            _lastSlot = 0;
            _hasReference = false;
            _sized?.Dispose();
            _sized = null;
        }
        _wide?.Dispose(); _picture?.Dispose(); _whole?.Dispose();
        _wide = null; _picture = null; _whole = null;
        _reference?.Dispose(); _frame?.Dispose(); _meta?.Dispose(); _noMask?.Dispose(); _mvs?.Dispose(); _searchArgs?.Dispose();
        _shapes?.Dispose(); _keptInfo?.Dispose(); _narrow?.Dispose(); _globalWork?.Dispose();
        _shapes = _keptInfo = _narrow = _globalWork = null;
        _keptVectors?.Dispose(); _keptVectors = null;
        _keptMaps?.Dispose(); _keptMaps = null;
        _mvsNext?.Dispose(); _costs?.Dispose(); _mvs8?.Dispose(); _mvs8Next?.Dispose(); _costs8?.Dispose(); _modes?.Dispose(); _modeScratch?.Dispose();
        _source?.Dispose(); _sourceLuma?.Dispose(); _referenceLuma?.Dispose(); _half?.Dispose(); _quarter?.Dispose();
        _reference = _frame = _meta = _noMask = _mvs = _mvsNext = _costs = _mvs8 = _mvs8Next = _costs8 = _searchArgs = _modes = _modeScratch = null;
        DisposeSmoothing();
        DisposeLargeIntra();
        _olderMvs?.Dispose(); _olderCosts?.Dispose(); _olderMvs8?.Dispose(); _olderCosts8?.Dispose();
        _aheadMvs?.Dispose(); _aheadCosts?.Dispose(); _aheadMvs8?.Dispose(); _aheadCosts8?.Dispose(); _lastMvs?.Dispose(); _lastMvs8?.Dispose();
        _lastMvs = _lastMvs8 = null;
        _olderMvs = _olderCosts = _olderMvs8 = _olderCosts8 = _aheadMvs = _aheadCosts = _aheadMvs8 = _aheadCosts8 = null;
        _filters?.Dispose(); _filtersNext?.Dispose(); _filterDifferences?.Dispose();
        _filters = _filtersNext = _filterDifferences = null;
        _coefs?.Dispose(); _xfInt?.Dispose(); _xfShort?.Dispose(); _intraLevels?.Dispose();
        _trialMi?.Dispose(); _trial?.Dispose(); _settledMi?.Dispose(); _positionPrices?.Dispose(); _motionScratch?.Dispose(); _largeMotionCount?.Dispose();
        _prediction?.Dispose(); _largeWork?.Dispose(); _largeBlocks?.Dispose(); _largeRecords?.Dispose(); _inverseScratch?.Dispose(); _priceLevels?.Dispose(); _gains?.Dispose(); _paletteScratch?.Dispose();
        _losslessScratch?.Dispose();
        _priceLevels = null;
        _gains = _paletteScratch = _losslessScratch = null;
        _prediction = _largeWork = _largeBlocks = _largeRecords = _inverseScratch = null;
        _coefs = _xfInt = null; _xfShort = null; _intraLevels = null;
        _source = null;
        _sourceLuma = _referenceLuma = _half = _quarter = null;
        _key = default;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        DisposeFrameBuffers();
        _scaler?.Dispose();
        _sym?.Dispose(); _levels?.Dispose();
        _activity?.Dispose(); _segmentCounts?.Dispose(); _mapState?.Dispose(); _pairVectorCount.Dispose(); _shapeCount.Dispose(); _narrowCount.Dispose(); _splitCount.Dispose(); _warpCount.Dispose(); _maskCount.Dispose(); _alternativeCount.Dispose(); _hostPlanes.Dispose(); _constsUshort.Dispose(); _constsByte.Dispose(); _outLen.Dispose(); _blob?.Dispose(); _cosines?.Dispose(); _prices?.Dispose(); _intraTables.Dispose(); _keptContexts.Dispose(); _intraCount.Dispose(); _filterCount.Dispose(); _pairCount.Dispose(); _overlapCount.Dispose(); _skipModeCount.Dispose(); _vectorCount.Dispose(); _filter?.Dispose(); _cdef?.Dispose(); _restoration?.Dispose(); _tables.Dispose();
    }
}
